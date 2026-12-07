"""PPO over Tichu self-play, on all four decisions a seat makes."""
from __future__ import annotations

import contextlib
import copy
import multiprocessing as mp
import os
import random
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from tqdm.auto import tqdm

from tichubot import checkpoints
from tichubot.eval.simulate import (
    BUILTIN_ACTORS,
    BUILTIN_CALLERS,
    BUILTIN_SCHUPFERS,
    Agent,
    duel,
    load_head,
    model_actor,
    model_caller,
    model_schupfer,
    report,
)
from tichubot.game.tensor_engine import arange
from tichubot.tpu import (compiles_per_shape, init_compile_cache, manual_seed,
                           mark_step, randperm, set_matmul_precision)
from tichubot.rl.iql import resolve_device, zero_output_layer
from tichubot.env.env import (
    KINDS,
    RESERVED_MEMBERS,
    Heads,
    PolicyActor,
    BaselineActor,
    advantages,
    assign_opponents,
    binary_dist,
    explained_variance,
    monte_carlo,
    parse_pool,
    play_dist,
    quotas,
    replay_baseline,
    rollout,
    schupf_head_dist,
    state_values,
)
from tichubot.env import distributed
from tichubot.env.formats import FORMATS, get_format
from tichubot.env import pool as ppo_pool
from tichubot.rl.models.model_type import (
    BUNDLES,
    DEFAULT_BUNDLE,
    Dtype,
    bundle as model_bundle,
    grad_scaler,
    require_supported,
)
from tichubot.rl.ppo.probe import (
    OFF as NO_PROBE,
    PROBE_CHOICES,
    resolve_probe,
)
from tichubot.env.tensor_env import (
    PAD_DEVICES,
    HeadActor,
    MixActor,
    SplitActor,
    TensorDriver,
)
from tichubot.rl.ppo.tensor_ppo import TensorStream, iteration_records
from tichubot.rl.models.perfect_information_critic import (
    PERFECT_INFORMATION_CRITIC_STATE_DIM,
)
from tichubot.game.state import STATE_DIM

CKPT_DIR = Path("checkpoints")

# The repo-wide clip; BC measured median 5.9 and p99 ~30 on this policy.
GRAD_CLIP = 100


# ----------------------------------------------------------------- the loss

def autocast(device, amp: str):
    """``torch.autocast`` in *amp*, or a null context when it is off.

    The other way to compute in a half dtype, and the complement of a half
    bundle rather than a variant of it.  A bundle puts the dtype in the
    *parameters*; this leaves them float32 and puts it in the *arithmetic*, so
    the matmuls and the activations are half and the optimiser still steps in
    float32.  Which matters more than it sounds: at ``lr_policy`` 1e-5 a
    bfloat16 weight of 0.05 does not move at all, because the representable
    values there are 2e-4 apart — 50 AdamW steps leave 8% of a half bundle's
    parameters touched against 100% of a float32 one's.  The memory is in the
    activations either way; 26 M parameters is 106 MB of the ~13 GB a wave holds.

    float16 is refused rather than half-supported: it would need a live
    ``GradScaler``, and :func:`~tichubot.rl.models.model_type.grad_scaler`
    hands back a disabled one because under a half *bundle* there is no float32
    master copy to unscale into.  Wiring the other case is a change to that
    function and not to this one.
    """
    if not amp:
        return contextlib.nullcontext()
    dtype = Dtype(amp)
    if dtype is not Dtype.BF16:
        raise SystemExit(
            f"amp: {amp} needs a live GradScaler, which grad_scaler() does not "
            f"build; run amp: bf16, or put the dtype in the weights with a "
            f"{amp} bundle")
    return torch.autocast(torch.device(device).type, dtype=dtype.torch,
                          cache_enabled=False)


def ppo_loss(logp, logp_old, adv, entropy, clip=0.2, ent_coef=0.01, weight=None):
    """Clipped surrogate plus an entropy bonus, with the health diagnostics.

    The same function serves all four heads: the only thing they disagree about
    is how ``logp`` was produced, which is :mod:`env`'s business.

    The four diagnostics come back as **0-dim tensors, not floats**.  Reading
    them here is what makes a minibatch a synchronisation point

    *weight* is ``[B]`` and is what a bucketed stream needs: the rows
    :meth:`~tichubot.rl.ppo.tensor_ppo.TensorStream.pad_to` invented are
    duplicates of a real record, so they have to be multiplied out of the
    surrogate and out of all four diagnostics rather than counted twice.  None
    is the unpadded case and every mean below is the plain one.
    """
    ratio = (logp - logp_old).exp()
    surrogate = torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    loss = -_wmean(surrogate, weight) - ent_coef * _wmean(entropy, weight)
    with torch.no_grad():
        stats = {
            "loss": loss.detach(),
            # Schulman's k3 estimator: unbiased, never negative, and far less
            # noisy per batch than the mean log-ratio — which matters because
            # this is the number you actually watch to know PPO is still sane.
            "kl": _wmean((ratio - 1) - (logp - logp_old), weight),
            "clipfrac": _wmean(((ratio - 1).abs() > clip).float(), weight),
            "entropy": _wmean(entropy, weight),
        }
    return loss, stats


# ------------------------------------------------------------- head updates

def _pack(kind, steps, device):
    """The whole record stream as device tensors, stacked once.
    """
    obs = torch.from_numpy(np.stack([s.obs for s in steps])).to(device)
    if kind == "play":
        counts = torch.tensor([len(s.cand) for s in steps], device=device)
        return obs, {
            "cand_feats": torch.from_numpy(
                np.concatenate([s.cand for s in steps])).to(device),
            "counts": counts,
            # Where each step's candidate block starts in the packed table, so a
            # minibatch can gather its own rows back out.
            "starts": counts.cumsum(0) - counts,
            "taken": torch.tensor([int(s.taken) for s in steps], device=device),
        }
    if kind == "schupf":
        picks = np.stack([s.taken for s in steps])
        return obs, {"taken": torch.from_numpy(picks).long().to(device)}
    return obs, {"taken": torch.tensor([float(s.taken) for s in steps], device=device)}


def _minibatch(kind, obs_all, packed, sel):
    """Cut the packed stream down to the steps *sel* names, in *sel*'s order."""
    obs = obs_all[sel]
    if kind != "play":
        return obs, {"taken": packed["taken"][sel]}

    # Repacked exactly as the rollout packed it — same seg/counts ruler the BC
    # loader uses, so the taken index still points at the played move.
    counts = packed["counts"][sel]
    seg = torch.repeat_interleave(torch.arange(sel.numel(), device=sel.device), counts)
    within = torch.arange(seg.numel(), device=sel.device) - (counts.cumsum(0) - counts)[seg]
    rows = packed["starts"][sel][seg] + within
    return obs, {
        "cand_feats": packed["cand_feats"][rows],
        "seg": seg,
        "counts": counts,
        "taken": packed["taken"][sel],
    }


class PyStream:
    """The Python path's records, stacked once and gathered per minibatch.
    """

    def __init__(self, kind, steps, adv, device="cpu", assign=None):
        self.kind = kind
        self.steps = steps
        self.device = device
        self.advantages = torch.as_tensor(np.asarray(adv), device=device,
                                          dtype=torch.float32)
        self.logp_rollout = torch.tensor([s.logp for s in steps], device=device)
        # Which pool member each record's round was played against, the column
        # ``tensor_ppo.Records`` carries for the same reason.
        self.opp = torch.tensor(
            [0 if assign is None else int(assign[s.round]) for s in steps],
            device=device, dtype=torch.int8)
        self.obs_all, self.packed = _pack(kind, steps, device)

    def __len__(self):
        return len(self.steps)

    def minibatch(self, sel):
        return _minibatch(self.kind, self.obs_all, self.packed, sel)


def _rescore(kind, head, obs, extra):
    """log pi(a|s) and the entropy under the *current* weights, for the ratio.

    ``pad_blocks`` is how many trailing states the packed minibatch invented to
    reach a bucket -- see :meth:`TensorStream._play_padded`.  They are dropped
    here, before the loss, so the sink never enters the surrogate or the entropy
    mean; it is its own segment, so nothing real shared a softmax with it and no
    gradient reaches back through the cut.
    """
    if kind == "play":
        _, logp, entropy = play_dist(head, obs, extra["cand_feats"], extra["seg"],
                                     extra["counts"], extra["taken"])
        pad = extra.get("pad_blocks", 0)
        if pad:
            logp, entropy = logp[:-pad], entropy[:-pad]
    elif kind == "schupf":
        _, logp, entropy = schupf_head_dist(head, obs, extra["taken"])
    else:
        _, logp, entropy = binary_dist(head, obs, extra["taken"])
    return logp, entropy


@torch.no_grad()
def _prescore(kind, head, stream, chunk=1024, static=False, weight=None):
    """``(logp, summed entropy)`` over the whole stream, under the acting weights.

    Both numbers have to be taken before the first minibatch moves the head

    *static* rounds the short last chunk back up to ``chunk`` by repeating its
    first row, so every pass here is one of the same two shapes the update
    itself uses rather than a third that moves with the record count.  Only the
    real prefix is read back out of either column, so the repeats cost a few
    forwards and change nothing.

    *weight* zeroes the rows a bucketed stream invented, so the entropy sum is
    over the records alone; the log-probability column keeps them, because the
    update gathers it by row and a minibatch may well draw one.
    """
    n = len(stream)
    logp = torch.empty(n, device=stream.device)
    total = torch.zeros((), device=stream.device)
    index = arange(n, stream.device)
    for start in range(0, n, chunk):
        sel = index[start : start + chunk]
        take = sel.numel()
        if static and take < chunk:
            sel = torch.cat([sel, sel[:1].expand(chunk - take)])
        obs, extra = stream.minibatch(sel)
        scored, entropy = _rescore(kind, head, obs, extra)
        logp[start : start + take] = scored[:take]
        ent = entropy[:take]
        total = total + (ent.sum() if weight is None
                         else (ent * weight[start : start + take]).sum())
        mark_step()
    return logp, total


def entropy_coefs(init) -> dict:
    """``{kind: ent_coef}`` from one number or from a per-head mapping."""
    if not isinstance(init, dict):
        return {kind: float(init) for kind in KINDS}
    wrong = set(init) ^ set(KINDS)
    if wrong:
        raise ValueError("ent_coef as a mapping must name every head exactly "
                         f"once; {sorted(wrong)} is wrong")
    return {kind: float(init[kind]) for kind in KINDS}


class EntropyFloor:
    """Per-head ``ent_coef``, tuned to hold the rollout entropy at a target.

    ``enabled`` false is the other path: the coefficients *init* names are what
    every iteration uses, and nothing here ever moves them.
    """

    STEP_CAP = 0.5

    def __init__(self, fraction, lr=0.1, init=0.01, bounds=(1e-4, 1.0), *,
                 enabled=True):
        self.enabled = bool(enabled) and bool(fraction)
        self.fraction = fraction
        self.lr = lr
        self.bounds = bounds
        self.coef = entropy_coefs(init)
        self.target: dict[str, float] = {}

    def observe(self, kind: str, entropy: float) -> None:
        """One iteration's measured entropy; sets the target on the first."""
        if not self.enabled or not np.isfinite(entropy):
            return
        if kind not in self.target:
            self.target[kind] = self.fraction * entropy
            return
        target = self.target[kind]
        if target <= 0.0:
            return
        step = np.clip(self.lr * (target - entropy) / target,
                       -self.STEP_CAP, self.STEP_CAP)
        lo, hi = self.bounds
        self.coef[kind] = float(np.clip(self.coef[kind] * np.exp(step), lo, hi))

    def state_dict(self) -> dict:
        return {"fraction": self.fraction,
                "coef": dict(self.coef), "target": dict(self.target)}

    def load_state_dict(self, state: dict) -> None:
        """Restore :meth:`state_dict`; anything absent keeps its fresh value.

        A floor that is off keeps the coefficients it was built with: the point
        of setting them by hand is that a resume does not overwrite them.
        """
        if not self.enabled:
            return
        for kind, coef in state.get("coef", {}).items():
            if kind in self.coef:
                self.coef[kind] = float(coef)
        if state.get("fraction") != self.fraction:
            return
        for kind, target in state.get("target", {}).items():
            if kind in KINDS:
                self.target[kind] = float(target)


def _schedule(n, minibatch, dist, static=False, *, record_count=None):
    """``(minibatches per epoch, records across every rank)``.

    *static* drops the short last minibatch of each epoch instead of running it.
    Its length moves with the record count, which on a device that compiles per
    shape is a fresh program every iteration for the sake of under one minibatch
    in a hundred thousand records -- the same trade
    :meth:`~tichubot.env.distributed.Dist.min_int` already makes across ranks.
    """
    # Schedule padded rows, but count only real records on every rank.
    records = n if record_count is None else record_count
    if not n:
        return dist.min_int(0), dist.sum_int(records)
    # ``max(..., 1)`` because dropping the tail must never come to dropping the
    # *only* minibatch: a head with fewer records than one is a degenerate case
    # (a very small ``--rounds-per-iter``), and skipping its whole update for a
    # compile is the wrong way round.
    per_epoch = max(n // minibatch, 1) if static else -(-n // minibatch)
    return dist.min_int(per_epoch), dist.sum_int(records)


#: How much of a head's stream one bucket step is worth, as a right shift: 3 is
#: an eighth.  The step is what a *crossing* costs in recompiles and what the
#: rounding wastes in forwards, and the two pull opposite ways -- see
#: :func:`_bucket`.
BUCKET_SHIFT = 3


def _bucket(n, minibatch, static=False):
    """*n* up to a whole number of minibatches, on a device that compiles per shape.

    ``RECORD_PAD`` buckets the *iteration's* record count, but
    :meth:`~tichubot.rl.ppo.tensor_ppo.Records.rows_of` then cuts that padded
    stream up by kind and those counts are raw -- so every tensor shaped by one
    head's ``n`` (the prescore buffer, the advantage column it is normalised
    over, the ``randperm`` an epoch draws, and therefore every gather the
    minibatch loop makes out of them) is a shape the compiler has never seen,
    once per head per iteration, for the whole run.

    Rounding **up** rather than down is the choice that costs compute instead of
    data.  Down would have to throw records away to move a boundary, and the two
    trade against each other at a fixed rate -- what an iteration gives up is
    half a step, what a step buys is a proportionally rarer crossing -- so
    fewer compiles is bought in records, one for one.  Up pays in wasted
    forwards over rows that are weighted out of the loss instead, which is what
    ``RECORD_PAD`` and ``CAND_PAD`` already do and costs the run nothing it
    learns from.

    The step is a fraction of the stream, not a constant, and a power of two of
    minibatches.  A constant is mild on the play head, which holds hundreds of
    minibatches, and absurd on tichu, which holds tens -- there a step sized for
    the play head would invent more rows than there are records.  A power of two
    means the ladder only moves when a stream roughly doubles, so the record
    count can drift all run without walking the update onto a new program.
    """
    if not static or n <= 0:
        return n
    blocks = max(n // minibatch, 1)             # minibatches the stream is worth
    steps = max(blocks >> BUCKET_SHIFT, 1)      # ...an eighth of them
    steps = 1 << (steps.bit_length() - 1)       # ...down to a power of two
    step = steps * minibatch
    return -(-n // step) * step


def _bucketed(stream, minibatch, static):
    """*stream* padded out to its bucket, or itself when it is already there.

    Done through the stream rather than by padding what it hands back: every
    column there is an ``index_select`` over the row list, so padding the *rows*
    makes the gather itself the bucketed shape, while padding its result would
    leave a full-length gather at the moving size in front of it -- which is the
    size this is trying to pin.

    A stream with no ``pad_to`` is the Python path's, which is not the one that
    compiles per shape; it is handed back untouched.
    """
    n = _bucket(len(stream), minibatch, static)
    if n <= len(stream):
        return stream
    pad_to = getattr(stream, "pad_to", None)
    return stream if pad_to is None else pad_to(n)


def _wmean(x, weight):
    """``x.mean()``, or its weighted form where some rows are padding.

    ``weight`` None is every run off a device that compiles per shape, and takes
    the same ``mean`` those runs always took -- which is what keeps them bit for
    bit what they were.
    """
    if weight is None:
        return x.mean()
    return (x * weight).sum() / weight.sum().clamp(min=1.0)


class _Strata:
    """One stream's records split by pool member, ready to be dealt per epoch.
    """

    __slots__ = ("device", "rows", "quota")

    def __init__(self, opp, shares, minibatch):
        opp = opp.long()
        self.device = opp.device
        # ``+ 0`` for the same reason as in tensor_env._ask_opening: a stable
        # argsort is XLA's two-output sort and the index is that node's second
        # output, so the slice below is handed the *pair* and aborts inside
        # libtpu ("Expected an array shape.  Got (s64[N], s64[N])").
        order = torch.argsort(opp, stable=True) + 0
        counts = torch.bincount(opp, minlength=len(shares)).tolist()
        live = [member for member, n in enumerate(counts) if n]

        scale = sum(shares[member] for member in live)
        quota = dict(zip(live, quotas(minibatch,
                                      [shares[member] / scale for member in live])))
        for member in live:
            if not quota[member] and max(quota.values()) > 1:
                quota[max(quota, key=quota.get)] -= 1
                quota[member] = 1

        starts = [sum(counts[:member]) for member in range(len(counts))]
        self.rows = [order[starts[m] : starts[m] + counts[m]]
                     for m in live if quota[m]]
        self.quota = [quota[m] for m in live if quota[m]]

    def perm(self, per_epoch: int) -> torch.Tensor:
        """An epoch's order, every ``minibatch``-sized slice holding the opponent mix.
        """
        blocks = []
        for rows, quota in zip(self.rows, self.quota):
            need = per_epoch * quota
            draws = [rows[randperm(rows.numel(), self.device)]
                     for _ in range(-(-need // rows.numel()))]
            blocks.append(torch.cat(draws)[:need].view(per_epoch, quota))
        if not blocks:
            return torch.zeros(0, dtype=torch.long, device=self.device)
        # One row per minibatch, members side by side, then read out step by step.
        return torch.cat(blocks, dim=1).flatten()


def _strata(stream_opp, shares, minibatch):
    """A :class:`_Strata` when a pool is in play, None otherwise.

    None is what keeps an existing run bit-identical to what it was before pools:
    the epoch below stays ``torch.randperm`` and every record is seen exactly once.
    """
    if shares is None or stream_opp is None or len(shares) < 2:
        return None
    return _Strata(stream_opp, shares, minibatch)


def _stratified_perm(opp, shares, per_epoch, minibatch):
    """:meth:`_Strata.perm` in one call, for the tests and for reading."""
    return _Strata(opp, shares, minibatch).perm(per_epoch)


def _normalise(a, total, dist, weight=None):
    """``(unit-variance advantages, the raw scale)``, over every rank's records.

    Normalised per head, not globally across heads

    *weight* zeroes the rows a bucketed stream invented, and *total* is the
    count of the ones that are real -- so the mean and the spread are the ones
    the records alone give, whatever the stream was rounded up to.  The invented
    rows are still normalised by them, which costs nothing: the loss multiplies
    them out again.
    """
    if total <= 1:
        return a, torch.zeros((), device=a.device)
    if not dist.enabled:
        if weight is None:
            std = a.std()
            return (a - a.mean()) / (std + 1e-8), std
        mean = _wmean(a, weight)
        std = (((a - mean) ** 2 * weight).sum()
               / max(total - 1, 1)).clamp(min=0.0).sqrt()
        return (a - mean) / (std + 1e-8), std

    stat = dist.sum_(torch.stack([a.sum(), (a * a).sum()]) if weight is None
                     else torch.stack([(a * weight).sum(),
                                       (a * a * weight).sum()]))
    mean = stat[0] / total
    var = (stat[1] - total * mean * mean) / (total - 1)
    std = var.clamp(min=0.0).sqrt()
    return (a - mean) / (std + 1e-8), std


def update_head(kind, head, opt, stream, epochs=4, minibatch=1024,
                clip=0.2, ent_coef=0.01, *, scaler=None, dist=None,
                probe=None, shares=None):
    """Epochs of the clipped surrogate over one head's record stream."""
    dist = dist if dist is not None else distributed.Dist()
    probe = probe if probe is not None else NO_PROBE
    scaler = scaler if scaler is not None else grad_scaler(head.model_type.dtype)
    static = getattr(stream, "static", None)
    if static is None:
        static = compiles_per_shape(stream.device)
    # Bucketed once, on the stream's own row list, so that every column read out
    # of it below is already the bucketed shape rather than a full-length gather
    # that is then padded -- the gather is the op that would carry the moving
    # size into the graph.
    real = len(stream)
    stream = _bucketed(stream, minibatch, static)
    n = len(stream)
    weight = getattr(stream, "weight", None)
    per_epoch, total = _schedule(n, minibatch, dist, static, record_count=real)
    if not per_epoch:
        return {}
    scored = head

    a, adv_std = _normalise(stream.advantages, total, dist, weight)
    logp_old, entropy_sum = _prescore(kind, scored, stream, minibatch, static,
                                      weight)
    # How far the rollout's own log-probability sits from the rescore that
    # replaced it as the denominator.  Zero would mean the two halves agree bit
    # for bit; what it actually reports is the size of the layout and device
    # difference between them, and it belongs in the log because a dtype policy
    # that ever made it large would otherwise go unnoticed — which is exactly
    # what a half-dtype model type is, so this is the number that says the head is
    # still reproducing, in its declared dtype, the policy it was trained in.
    drift = _wmean((logp_old - stream.logp_rollout).abs(), weight)

    totals: dict[str, torch.Tensor] = {}
    # The gradient norm before the clip, and how often the clip actually bit.
    # Both device tensors, summed here and read in the one host sync below --
    # `GRAD_CLIP` is a constant nobody retunes, so the only way to know whether
    # it is a safety net or a permanent leash is to log the number it acts on.
    grad_sum = torch.zeros((), device=stream.device)
    clipped = torch.zeros((), device=stream.device)
    batches = 0
    strata = _strata(getattr(stream, "opp", None), shares, minibatch)
    for _ in range(epochs):
        perm = (randperm(n, stream.device) if strata is None
                else strata.perm(per_epoch))
        for step in range(per_epoch):
            if kind == "play":
                probe.minibatch()
            sel = perm[step * minibatch : (step + 1) * minibatch]
            obs, extra = stream.minibatch(sel)
            logp, entropy = _rescore(kind, scored, obs, extra)
            loss, stats = ppo_loss(logp, logp_old[sel], a[sel], entropy, clip,
                                   ent_coef,
                                   None if weight is None else weight[sel])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            dist.average_grads(head)
            # After the reduction, so the clip is taken on the gradient that is
            # actually about to be applied, and before the step for the obvious
            # reason.  The unscale has to precede both: GRAD_CLIP is a norm in
            # real units, not in scaled ones.
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP)
            grad_sum = grad_sum + norm.float()
            clipped = clipped + (norm > GRAD_CLIP).float()
            scaler.step(opt)
            scaler.update()
            # Off XLA a no-op.  There it is what makes the unit of compilation
            # one minibatch: nothing below reads to the host until every epoch
            # is over, so without it the whole nest is a single graph.
            mark_step()
            for key, value in stats.items():
                totals[key] = value if key not in totals else totals[key] + value
            batches += 1

    keys = list(totals)
    packed = dist.sum_(torch.stack(
        [totals[key] / batches for key in keys]
        + [adv_std, drift, grad_sum / batches, clipped / batches, entropy_sum]
    ).float())
    with probe.sync(f"update:{kind}"):
        host = packed.tolist()
    means = [value / dist.world for value in host[: len(keys) + 4]]
    return (dict(zip(keys, means))
            | {"n": total, "entropy0": host[-1] / total,
               "adv_std": means[len(keys)], "ent_coef": ent_coef,
               "logp_drift": means[len(keys) + 1],
               "grad_norm": means[len(keys) + 2],
               "grad_clipped": means[len(keys) + 3]})


def _critic_loss(pred, target, weight):
    """Mean squared error, over the rows *weight* keeps.

    ``mse_loss`` unweighted, unchanged, so a run without a padded stream is the
    one it always was -- and because it is the call that would *complain* if the
    critic's output ever stopped being ``[B]``, where the weighted line below
    would silently broadcast it into a square.  Hence the ``view_as``.
    """
    if weight is None:
        return torch.nn.functional.mse_loss(pred, target)
    err = (pred - target.view_as(pred)) ** 2
    return (err * weight.view_as(pred)).sum() / weight.sum().clamp(min=1.0)


def _target_std(target, weight):
    """``target.std(unbiased=False)`` over the rows *weight* keeps."""
    if weight is None:
        return target.std(unbiased=False)
    n = weight.sum().clamp(min=1.0)
    mean = (target * weight).sum() / n
    return (((target - mean) ** 2 * weight).sum() / n).sqrt()


def update_critic(critic, opt, pstates, returns, epochs=2, minibatch=1024, *,
                  scaler=None, dist=None, probe=None,
                  opp=None, shares=None, valid=None):
    """Fit V to the GAE returns.  Every recorded step is a sample, whatever head made it.

    *valid* is ``[N]`` bool and is what a padded record stream needs: the heads
    filter the invented rows out by ``kind``, but this reads the stream whole,
    so the rows have to be weighted out of the loss instead.  None is the
    unpadded case and every sample counts, which is what every run that is not
    on a TPU takes.
    """
    dist = dist if dist is not None else distributed.Dist()
    probe = probe if probe is not None else NO_PROBE
    scaler = scaler if scaler is not None else grad_scaler(critic.model_type.dtype)
    static = compiles_per_shape(pstates.device)
    n = int(pstates.shape[0])
    per_epoch, _ = _schedule(n, minibatch, dist, static)
    if not per_epoch:
        return {}
    target = torch.as_tensor(returns, device=pstates.device, dtype=torch.float32)
    weight = (None if valid is None else
              valid.to(device=pstates.device, dtype=torch.float32))
    scored = critic

    total = torch.zeros((), device=pstates.device)
    grad_sum = torch.zeros((), device=pstates.device)
    clipped = torch.zeros((), device=pstates.device)
    batches = 0
    strata = _strata(opp, shares, minibatch)
    for _ in range(epochs):
        perm = (randperm(n, pstates.device) if strata is None
                else strata.perm(per_epoch))
        for step in range(per_epoch):
            sel = perm[step * minibatch : (step + 1) * minibatch]
            loss = _critic_loss(scored(pstates[sel]), target[sel],
                                None if weight is None else weight[sel])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            dist.average_grads(critic)
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(critic.parameters(), GRAD_CLIP)
            grad_sum = grad_sum + norm.float()
            clipped = clipped + (norm > GRAD_CLIP).float()
            scaler.step(opt)
            scaler.update()
            mark_step()
            total = total + loss.detach()
            batches += 1

    packed = torch.stack([total / batches, _target_std(target, weight),
                          grad_sum / batches, clipped / batches]).float()
    dist.sum_(packed).div_(dist.world)
    with probe.sync("update:critic"):
        loss_mean, target_std, grad_norm, grad_clipped = packed.tolist()
    return {"loss": loss_mean, "target_std": target_std,
            "grad_norm": grad_norm, "grad_clipped": grad_clipped}


# ------------------------------------------------------------------- wiring

def build_heads(model: str = DEFAULT_BUNDLE) -> Heads:
    """The four play-side networks *model* declares, cold.

    No widths here any more, and no constants either.  Each head is whatever its
    :class:`~tichubot.rl.models.model_type.ModelType` says it is, built by the
    file that implements it — see ``rl/models/model_type.py`` for why that
    direction is the point.
    """
    types = model_bundle(model)
    return Heads(**{kind: types[kind].build() for kind in KINDS})


def load_heads(paths: dict, device="cpu", model: str = DEFAULT_BUNDLE) -> Heads:
    """Warm start each head from its own checkpoint; an empty path means cold.

    The load is strict: a checkpoint that exists and is not this model type
    raises rather than being reshaped to fit or quietly converted.  See
    :func:`~tichubot.eval.simulate.load_head`.
    """
    types = model_bundle(model)
    built = {kind: (load_head(types[kind].build, paths[kind]) if paths.get(kind)
                    else types[kind].build())
             for kind in KINDS}
    return Heads(**{k: v.to(device) for k, v in built.items()})


def agent_from(heads: Heads, threshold=0.5) -> Agent:
    """The four heads as a greedy ``simulate.Agent``, for evaluation."""
    return Agent(
        play=model_actor(heads.play),
        schupf=model_schupfer(heads.schupf),
        tichu=model_caller(heads.tichu, threshold),
        grand=model_caller(heads.grand, threshold, pre_round=True),
    )


def eval_agent(heads: Heads, on_cpu: bool = False) -> Agent:
    """:func:`agent_from` for the periodic duel, off the device when it must be.

    ``duel`` runs the *Python* engine -- one decision per seat per turn, with a
    few hundred rounds in flight -- and ``simulate.model_actor`` follows the
    weights to whatever device they sit on.  That is merely slow on a card and
    is a wall on a TPU, where each of those little forwards is a shape XLA has
    not compiled yet.  So there the six networks are copied to the host first,
    which costs milliseconds and happens once every ``--eval-every``.

    *on_cpu* false hands back the live heads exactly as before, which is what
    every CUDA, XPU and CPU run takes.
    """
    if not on_cpu:
        return agent_from(heads)
    frozen = freeze_heads(heads).modules()
    return agent_from(Heads(**{name: module.to("cpu")
                               for name, module in frozen.items()}))


def _critics(critic, critic2) -> dict:
    """The critics this run actually holds; *critic2* is None when it has none."""
    return {"critic": critic} | ({} if critic2 is None else {"critic2": critic2})


def save_heads(heads: Heads, critic, critic2, prefix: str, tag) -> None:
    """One bare state_dict per network, so ``eval/simulate.py`` can read them all."""
    checkpoints.save_state_dicts(
        _critics(critic, critic2) | heads.modules(), prefix, tag, CKPT_DIR)


def save_train_state(opts, opt_critic, opt_critic2, floor: EntropyFloor,
                     prefix: str, tag) -> None:
    """Everything a resume needs that is not a weight, in one file."""
    state = {"format": 1,
             "opts": {name: opt.state_dict()
                      for name, opt in (_critics(opt_critic, opt_critic2)
                                        | opts).items()},
             "floor": floor.state_dict()}
    checkpoints.save_train_state(state, prefix, tag, CKPT_DIR)


def load_train_state(path: str, opts, opt_critic, opt_critic2,
                     floor: EntropyFloor) -> bool:
    """Read :func:`save_train_state` back into live objects; False if there is none."""
    state = checkpoints.load_train_state(path)
    if state is None:
        return False
    saved = state.get("opts", {})
    for name, opt in (_critics(opt_critic, opt_critic2) | opts).items():
        current = opt.state_dict()
        groups = saved.get(name, {}).get("param_groups")
        if groups is None:
            print(f"!! {path} has no {name} optimiser state - fresh moments")
            continue
        if ([len(g["params"]) for g in groups]
                != [len(g["params"]) for g in current["param_groups"]]):
            print(f"!! {path}: the saved {name} optimiser does not fit this "
                  f"network - fresh moments")
            continue
        # The live param groups, so this run's own --lr wins
        opt.load_state_dict({"state": saved[name].get("state", {}),
                             "param_groups": current["param_groups"]})
    floor.load_state_dict(state.get("floor", {}))
    return True


# ------------------------------------------------------- naming what it writes

# ``<prefix>_r<run>_<iters>_<head>.pt``.  Moved to checkpoints.py; re-exported
# here since callers (including the tests) read them off this module.
SAVED = checkpoints.SAVED
REQUIRED = checkpoints.REQUIRED
OPT_STATE = checkpoints.OPT_STATE
COLD_START = checkpoints.COLD_START
run_stem = checkpoints.run_stem
parse_run = checkpoints.parse_run


def saved_runs(prefix: str, directory: Path | None = None) -> dict[tuple, set]:
    """``{(run, iters): {names present}}`` over everything *prefix* has written."""
    return checkpoints.saved_runs(prefix, CKPT_DIR if directory is None else directory)


def latest_checkpoint(prefix: str, directory: Path | None = None) -> str | None:
    """The stem of the highest-numbered *complete* save, or None if there is none.
    """
    return checkpoints.latest_checkpoint(prefix, CKPT_DIR if directory is None else directory)


def next_run(prefix: str, directory: Path | None = None) -> int:
    """The first run number *prefix* has not used."""
    return checkpoints.next_run(prefix, CKPT_DIR if directory is None else directory)


def resolve_start(args) -> tuple[dict, str, int]:
    """``(warm-start paths, checkpoint prefix, iteration to count from)``
    """
    paths = {"play": args.policy, "tichu": args.tichu, "grand": args.grand,
             "schupf": args.schupf, "critic": args.critic,
             "critic2": args.critic2, "opt": ""}
    return checkpoints.resolve_start(paths, args.resume, args.prefix, CKPT_DIR)


def start_banner(paths: dict, prefix: str, start_iter: int, iters: int,
                 eval_every: int, opponent_spec: str = "",
                 pool_spec: str = "") -> str:
    """Every network this run starts from, and the name the next save will take.
    """
    first = start_iter + min(eval_every, iters)
    width = max(len(name) for name in [*paths, "opponent", "next save"])
    lines = [f"run {prefix}: iterations {start_iter + 1}-{start_iter + iters}, "
             f"saving every {eval_every}"]
    for name, path in paths.items():
        cold = COLD_START.get(name, "cold (untrained)")
        # load_head warns about this too, but only after four other lines have
        # scrolled past, and a warm start that quietly did not happen is the one
        # thing that invalidates a whole run.
        missing = "   (not on disk)" if path and not Path(path).exists() else ""
        lines.append(f"  {name:<{width}} <- {path or cold}{missing}")
    if opponent_spec:
        lines.append(f"  {'opponent':<{width}} <- {opponent_spec}   (seats 1 and 3)")
    for name, share in parse_pool(pool_spec):
        lines.append(f"  {'pool':<{width}} <- {name}   "
                     f"({share:.0%} of deals, seats 1 and 3)")
    names = ",".join(paths)
    lines.append(f"  {'next save':<{width}} -> {CKPT_DIR / f'{prefix}_{first}_'}"
                 f"{{{names}}}.pt")
    return "\n".join(lines)


def freeze_heads(heads: Heads, into: Heads | None = None) -> Heads:
    """A non-learning copy of *heads*, for the seats the learner is not training.
    """
    if into is None:
        frozen = copy.deepcopy(heads)
        for module in frozen.modules().values():
            module.eval().requires_grad_(False)
        return frozen
    frozen = into.modules()
    for name, module in heads.modules().items():
        frozen[name].load_state_dict(module.state_dict())
        frozen[name].eval().requires_grad_(False)
    return into


def freeze(heads: Heads, device="cpu", fmt=None) -> PolicyActor:
    """:func:`freeze_heads` behind the Python path's actor interface."""
    return PolicyActor(freeze_heads(heads), device, record=False, fmt=fmt)


def resolve_opponent(spec: str, device="cpu", env_kind="python", fmt=None):
    """A frozen side for seats 1 and 3, or None for four-seat self-play.
    The rule actors are not compatible with --env tensor
    """
    if not spec:
        return None
    if spec in BUILTIN_ACTORS:
        if env_kind == "tensor":
            raise ValueError(
                f"--opponent {spec} is a Python decision tree and does not "
                "vectorise; run it under --env python, or use a saved stem")
        return BaselineActor(Agent(play=BUILTIN_ACTORS[spec],
                                   schupf=BUILTIN_SCHUPFERS[spec],
                                   tichu=BUILTIN_CALLERS[spec],
                                   grand=BUILTIN_CALLERS[spec]))
    frozen = freeze_heads(load_heads(checkpoints.run_paths(spec, KINDS), device))
    return (frozen if env_kind == "tensor"
            else PolicyActor(frozen, device, record=False, fmt=fmt))


@dataclass
class OpponentPool:
    """The frozen policies ``--opponent-pool`` seats opposite the learner.
    """

    names: tuple
    shares: tuple
    members: list

    def __len__(self) -> int:
        return len(self.members)


def _pool_member(name: str, device="cpu", env_kind="python",
                 snapshot: Heads | None = None, start: Heads | None = None):
    """One ``--opponent-pool`` entry as the frozen policy it names."""
    if name == "snapshot":
        return snapshot
    if name == "start":
        return start
    if name in BUILTIN_ACTORS:
        if env_kind == "tensor":
            raise ValueError(
                f"--opponent-pool member {name} is a Python decision tree and "
                "does not vectorise; run it under --env python, or name a saved "
                "stem instead")
        return BaselineActor(Agent(play=BUILTIN_ACTORS[name],
                                   schupf=BUILTIN_SCHUPFERS[name],
                                   tichu=BUILTIN_CALLERS[name],
                                   grand=BUILTIN_CALLERS[name]))
    return freeze_heads(load_heads(checkpoints.run_paths(name, KINDS), device))


def resolve_pool(spec: str, device="cpu", env_kind="python", *,
                 snapshot: Heads | None = None, start: Heads | None = None):
    """``--opponent-pool`` as an :class:`OpponentPool`, or None when it is empty."""
    members = parse_pool(spec)
    if not members:
        return None
    held = {"snapshot": snapshot, "start": start}
    for name, _ in members:
        if name in RESERVED_MEMBERS and held[name] is None:
            raise ValueError(
                f"--opponent-pool names {name!r}, which this run does not hold")
    return OpponentPool(
        names=tuple(name for name, _ in members),
        shares=tuple(share for _, share in members),
        members=[_pool_member(name, device, env_kind, snapshot, start)
                 for name, _ in members])


def _tensor_side(member, greedy):
    """A pool member behind the tensor path's actor interface."""
    if not isinstance(member, Heads):
        raise ValueError(
            "--env tensor needs every pool member to be a set of networks; "
            f"{type(member).__name__} is not one")
    return HeadActor(member, greedy=greedy)


def _python_side(member, device, greedy, fmt=None):
    """A pool member behind the Python path's actor interface."""
    if isinstance(member, Heads):
        return PolicyActor(member, device, record=False, greedy=greedy, fmt=fmt)
    return member


# ------------------------------------------------------------------ the loop

#: What one iteration of collection owes the update, whichever environment ran.
#: Both paths reduce to this, and everything below it is shared
@dataclass
class Iteration:
    rounds: int
    ev: float
    tichu_rate: float
    grand_rate: float
    pstates: torch.Tensor          # [N, 403] the perfect critic's samples
    returns: torch.Tensor          # [N] its targets, the lambda-return under V1
    streams: dict                  # kind -> PyStream | TensorStream
    #: [N, 245] the imperfect critic's samples, and the two halves of its target:
    #: V1 at the same record, and that seat-episode's centred terminal return.
    istates: torch.Tensor | None = None
    v1: torch.Tensor | None = None
    mc: torch.Tensor | None = None
    #: The imperfect critic's explained variance, against the same MC return.
    ev2: float = float("nan")
    #: Records across every rank, once :func:`_reduced` has asked
    records_total: int | None = None
    #: Seat-episodes the tensor recorder threw away for overflowing a buffer.
    dropped: int = 0
    #: ``[N]`` alongside *pstates*: which pool member each critic sample's round
    #: was played against, so the critic's minibatches can be stratified the same
    #: way the heads' are.
    opp: torch.Tensor | None = None
    #: Graphs held, replayed and missed under ``--graphs``, or None without it.
    captured: dict | None = None
    #: ``[N]`` bool alongside *pstates*: which rows are records rather than the
    #: tail a static-shape run rounded the stream up with.  None means every row
    #: is one, which is every run that is not on a TPU.  The four head streams
    #: never see the padding -- ``Records.rows_of`` filters it by ``kind`` -- so
    #: this exists for the critics, which read the stream whole.
    valid: torch.Tensor | None = None

    @property
    def n_records(self) -> int:
        if self.records_total is not None:
            return self.records_total
        return sum(len(stream) for stream in self.streams.values())


def _reduced(data: Iteration, dist) -> Iteration:
    """*data*'s counters as the whole iteration's rather than this rank's."""
    if not dist.enabled:
        return data
    rounds = max(data.rounds, 1)
    packed = torch.tensor(
        [float(data.rounds), float(data.n_records), data.tichu_rate * rounds,
         data.grand_rate * rounds, data.ev, data.ev2], device=dist.comm_device)
    dist.sum_(packed)
    total, records, calls, grands, ev, ev2 = packed.tolist()
    return replace(data, rounds=int(total), ev=ev / dist.world,
                   ev2=ev2 / dist.world,
                   tichu_rate=calls / max(total, 1.0),
                   grand_rate=grands / max(total, 1.0),
                   records_total=int(records))


def collect(heads, seeds, parallel, opponent, device, greedy=False,
            opponents=None, assign=None, fmt=None):
    """Play *seeds* in waves of ``parallel``, one actor throughout."""
    learner = PolicyActor(heads, device, greedy=greedy, fmt=fmt)
    outcomes: dict[int, tuple] = {}
    done = 0
    while done < len(seeds):
        wave = seeds[done : done + parallel]
        _, finished = rollout(
            learner, wave, opponent, round_offset=done, opponents=opponents,
            assign=None if assign is None else assign[done : done + len(wave)])
        outcomes.update(finished)
        done += len(wave)
    return learner.steps, outcomes


def collect_python(heads, critic, critic2, seeds, *, parallel, opponent, pool=None, workers=0,
                   snapshot=None, gamma=1.0, lam=0.8, replays=1, device="cpu",
                   greedy=False, opponent_pool=None, assign=None,
                   fmt=None) -> Iteration:
    """One iteration through ``env.round_generator`` — the oracle path."""
    if pool is not None:
        # The workers were told the format once, by the initialiser.
        steps, outcomes = ppo_pool.collect(pool, workers, heads, seeds,
                                           parallel, snapshot)
    else:
        other, opponents = opponent, None
        if opponent_pool is not None:
            # A pool subsumes the single opponent: every seat 1 and 3 belongs to
            # whichever member the round drew, and there is nothing left for
            # `other` to answer.
            other = None
            opponents = [_python_side(member, device, greedy, fmt)
                         for member in opponent_pool.members]
        elif other is None and snapshot is not None:
            other = PolicyActor(snapshot, device, record=False, greedy=greedy,
                                fmt=fmt)
        steps, outcomes = collect(heads, seeds, parallel, other, device, greedy,
                                  opponents=opponents, assign=assign, fmt=fmt)

    # Sorted into ``(round, seat, step)`` order, which is what the tensor path's
    # padded buffers give for free
    steps = sorted(steps, key=lambda step: (step.round, step.seat))

    base = replay_baseline(seeds, outcomes) if replays > 1 else None
    # Two scans, never mixed: the perfect critic bootstraps its own lambda-return
    # target, the imperfect one bootstraps the advantage the heads see.  Without
    # critic2 there is one scan and the heads read the perfect critic directly.
    values = state_values(critic, steps, device)
    adv, ret = advantages(steps, outcomes, values, gamma, lam, base)
    values2 = None
    if critic2 is not None:
        values2 = state_values(critic2, steps, device, field="istate")
        adv, _ = advantages(steps, outcomes, values2, gamma, lam, base)

    rounds = max(len(outcomes), 1)
    streams = {}
    for kind in KINDS:
        sel = [i for i, step in enumerate(steps) if step.kind == kind]
        streams[kind] = PyStream(kind, [steps[i] for i in sel], adv[sel], device,
                                 assign=assign)
    # The critic's samples are `steps` in order, so its labels are too.
    opp = (None if assign is None else
           torch.tensor([int(assign[s.round]) for s in steps], device=device,
                        dtype=torch.int8))
    return Iteration(
        rounds=len(outcomes),
        ev=explained_variance(values, steps, outcomes, base),
        tichu_rate=sum(sum(t.tichu_calls) for t, _ in outcomes.values()) / rounds,
        grand_rate=sum(sum(t.grand_tichu_calls) for t, _ in outcomes.values()) / rounds,
        ev2=(float("nan") if values2 is None
             else explained_variance(values2, steps, outcomes, base)),
        pstates=(torch.from_numpy(np.stack([s.pstate for s in steps])).to(device)
                 if steps else torch.zeros(0, PERFECT_INFORMATION_CRITIC_STATE_DIM,
                                           device=device)),
        returns=torch.as_tensor(ret, device=device),
        istates=(None if critic2 is None else
                 (torch.from_numpy(np.stack([s.istate for s in steps])).to(device)
                  if steps else torch.zeros(0, STATE_DIM, device=device))),
        v1=None if critic2 is None else torch.as_tensor(values, device=device),
        mc=(None if critic2 is None else
            torch.as_tensor(monte_carlo(steps, outcomes, base), device=device)),
        streams=streams,
        opp=opp,
    )


def collect_tensor(heads, critic, critic2, seeds, *, parallel, opponent=None, snapshot=None,
                   gamma=1.0, lam=0.8, replays=1, device="cpu",
                   greedy=False, graphs=False,
                   deal="cpu", probe=None, drivers=None,
                   opponent_pool=None, assign=None, fmt=None) -> Iteration:
    """One iteration through :class:`~tichubot.rl.ppo.tensor_env.TensorDriver`.

    ``--parallel`` is the device batch here

    Nothing here decides a dtype.  Every network arrives already built in the one
    its :class:`~tichubot.rl.models.model_type.ModelType` declares — the two
    sides' four heads, a frozen opponent, and the critic's pass over the recorded
    states in ``iteration_records`` — and each casts its own edges back to float32,
    so this function sees float32 whatever the parameters are made of.

    *drivers* is a dict the caller owns, and it is there for ``--graphs``
    """
    probe = probe if probe is not None else NO_PROBE
    other = opponent if opponent is not None else snapshot
    actor = HeadActor(heads, greedy=greedy)
    if opponent_pool is not None:
        actor = MixActor(actor, [_tensor_side(member, greedy)
                                 for member in opponent_pool.members])
    elif other is not None:
        actor = SplitActor(actor, HeadActor(other, greedy=greedy))
    seats = (0, 2) if actor.opponent_seats else (0, 1, 2, 3)
    n_sides = len(actor.sides)
    want = (seats, torch.device(device), bool(graphs), deal, n_sides)
    driver = None if drivers is None else drivers.get("tensor")
    if driver is None or (driver.record_seats, driver.device, driver.graphs,
                          driver.deal, driver.n_sides) != want:
        driver = TensorDriver(actor, device=device, graphs=graphs, deal=deal,
                              record_seats=seats, probe=probe)
        if drivers is not None:
            drivers["tensor"] = driver
    else:
        driver.retarget(actor)
        driver.probe = probe

    waves = []
    for start in range(0, len(seeds), parallel):
        chunk = seeds[start : start + parallel]
        waves.append(driver.run(
            chunk, None if assign is None else assign[start : start + len(chunk)]))
    #profiler
    probe.drain(device)
    with probe.phase("records"):
        records, ev, ev2 = iteration_records(
            waves, critic, critic2, torch.as_tensor(seeds, dtype=torch.int64),
            gamma=gamma, lam=lam, replays=replays,
            assign=None if assign is None else torch.as_tensor(assign,
                                                               dtype=torch.int64),
            fmt=fmt)

    rounds = max(len(seeds), 1)
    with probe.sync("wave_counts"):
        calls = sum(float(w.state.tichu_calls.sum()) for w in waves)
        grands = sum(float(w.state.grand_calls.sum()) for w in waves)
    return Iteration(
        rounds=len(seeds),
        ev=ev,
        ev2=ev2,
        tichu_rate=calls / rounds,
        grand_rate=grands / rounds,
        dropped=sum(w.dropped for w in waves),
        captured=driver.graph_stats(),
        pstates=records.pstate,
        returns=records.ret,
        istates=records.obs,
        v1=records.v1,
        mc=records.mc,
        streams={kind: TensorStream(kind, records) for kind in KINDS},
        opp=None if assign is None else records.opp,
        valid=records.kind >= 0,
    )


def _grad(stats: dict, sep: str = ", ") -> str:
    """``|g| <norm> (<share> clipped)`` for a head or critic's stats, or "".

    Empty when the update did not run, so a critic-warmup line stays the line it
    was.  Both numbers are means over the iteration's minibatches: the norm is
    the one measured *before* ``GRAD_CLIP``, which is the only version of it
    that says anything, and the share is how much of the iteration that clip
    actually rewrote.
    """
    if "grad_norm" not in stats:
        return ""
    return (f"{sep}|g| {stats['grad_norm']:.2f} "
            f"({stats['grad_clipped']:.0%} clipped)")


def _headline(result) -> str:
    """The first four lines of a report: rounds, points, margin +- s.e., record."""
    return "\n".join(report(result).splitlines()[:4])


def train_ppo(heads, critic, critic2, opts, opt_critic, opt_critic2, iters, *,
              parallel=1024,
              rounds_per_iter=2048, opponent_spec="", pool_spec="",
              workers=-1, snapshot_every=10,
              gamma=1.0, lam=0.8, clip=0.2, ent_coef=0.01, entropy_floor=True,
              entropy_target=0.7, ent_lr=0.1,
              epochs=4, critic_epochs=2, critic2_blend=0.1,
              minibatch=1024, replays=1,
              critic_warmup=2, device="cpu", seed=0, eval_every=10, eval_games=300,
              prefix="ppo", start_iter=0, opt_state="", env_kind="python",
              greedy=False, graphs=False, deal="cpu", dist=None,
              probe=None, fmt=None, amp="", stop=None):
    """The run: collect, fit both critics, tilt the four heads, checkpoint.

    *critic* is the perfect-information one, fitted to its own lambda-return;
    *critic2* reads the seat's own 245-dim state and is fitted to *critic*'s
    output at the same records, blended ``critic2_blend`` of the way towards the
    real terminal return so it cannot inherit an arbitrarily wrong teacher.  The
    four heads see advantages built from *critic2* alone.  *critic2* None is the
    other path: no imperfect critic, and the heads read *critic* directly.
    *ent_coef* is one number or a ``{kind: value}`` mapping; under
    *entropy_floor* it is only where the controller starts, and without it the
    coefficients stay exactly there.
    *pool_spec* is ``--opponent-pool``
    *env_kind* picks the environment
    *fmt* is the output format the two environments encode their trace into
    *greedy* replaces every sample in collection with its argmax
    *probe* is the profiler
    *dist* is the process group when the run is spread over more than one card.
    *amp* runs the whole iteration under ``torch.autocast``; see :func:`autocast`.
    *stop* is ``(it, dist) -> bool``, asked on every rank after each iteration; True ends the run.
    """
    dist = dist if dist is not None else distributed.Dist()
    probe = probe if probe is not None else NO_PROBE
    fmt = get_format(fmt)
    rng = random.Random(seed)
    modules = heads.modules()
    snapshot = None
    drivers: dict = {}
    floor = EntropyFloor(entropy_target, ent_lr, ent_coef,
                         enabled=entropy_floor)
    resumed = load_train_state(opt_state, opts, opt_critic, opt_critic2, floor)
    if resumed and dist.is_main:
        coefs = "  ".join(f"{kind} {floor.coef[kind]:.4f}" for kind in KINDS)
        targets = "  ".join(f"{kind} {value:.4f}"
                            for kind, value in floor.target.items())
        print(f"optimiser state <- {opt_state}\n  ent_coef  {coefs}\n"
              + (f"  targets   {targets or 'read at the first policy iteration'}"
                 if floor.enabled else
                 "  targets   (entropy floor off - the coefficients are held)"))
    tensor_env_path = env_kind == "tensor"
    # One scaler per network, taken from that network's own declared dtype: a
    # bundle may put the critic in float32 and the play head in float16, and only
    # the second wants a live scaler.
    scalers = {kind: grad_scaler(modules[kind].model_type.dtype) for kind in KINDS} | {
        "critic": grad_scaler(critic.model_type.dtype)}
    if critic2 is not None:
        scalers["critic2"] = grad_scaler(critic2.model_type.dtype)
    
    # The Python evaluation engine wants the weights on the host wherever a
    # per-decision forward would be a compile; see :func:`eval_agent`.
    eval_on_cpu = compiles_per_shape(device)
    reference = freeze_heads(heads)
    ref_agent = eval_agent(reference, eval_on_cpu)

    pool_members = parse_pool(pool_spec)
    if pool_members and opponent_spec:
        raise ValueError(
            "--opponent-pool and --opponent both name who sits in seats 1 and 3; "
            "put the single opponent in the pool instead")
    if any(name == "snapshot" for name, _ in pool_members):
        snapshot = freeze_heads(heads)
    opponent_pool = resolve_pool(pool_spec, device, env_kind,
                                 snapshot=snapshot, start=reference)
    shares = None if opponent_pool is None else opponent_pool.shares

    # After every network exists, so cold inits stay identical across ranks;
    # per rank, so their sampling noise is not.
    manual_seed(seed + dist.rank, device)

    pbar = tqdm(range(iters), desc="ppo", disable=not dist.is_main)

    workers = 0 if tensor_env_path else ppo_pool.worker_count(workers)
    if opponent_pool is not None and workers:
        raise ValueError(
            "--opponent-pool needs the collector to hold every member's weights, "
            "and the worker pool ships exactly one snapshot per task; run it with "
            "--workers 0, or under --env tensor where --workers is meaningless")
    # Built once for the whole run
    pool = (mp.Pool(workers, initializer=ppo_pool.init_worker,
                    initargs=(opponent_spec, fmt.name))
            if workers else None)
    # The in-process path still needs the opponent resolved here; the workers
    # each build their own from the same spec.
    opponent = (None if pool else
                resolve_opponent(opponent_spec, device, env_kind, fmt))

    try:
        for it in pbar:
            # One autocast region per iteration, so the rollout and the update
            # that rescores it run the same arithmetic and `logp_drift` stays a
            # property of the weights rather than of the dtype.  The cast cache is
            # off on purpose: it would hold a half copy of every weight across the
            # optimiser steps below and hand the next epoch the one from before them.
            with autocast(device, amp):
                probe.start_iteration(it)
                for module in modules.values():
                    module.train()
                critic.train()
                if critic2 is not None:
                    critic2.train()

                #frozen checkpoint every fex iters as opponent
                refreshing = (snapshot is not None
                              or (not opponent_spec and opponent_pool is None))
                if snapshot_every and refreshing and it % snapshot_every == 0:
                    snapshot = freeze_heads(heads, into=snapshot)

                deals = max(rounds_per_iter // max(replays, 1), 1)
                drawn = [rng.randrange(2**31) for _ in range(deals)]

                members = (assign_opponents(deals, opponent_pool.shares, rng)
                           if opponent_pool is not None else None)
                mine = None if members is None else members[dist.rank::dist.world]
                seeds, assign = [], None if mine is None else []
                for i, deal_seed in enumerate(drawn[dist.rank::dist.world]):
                    seeds += [deal_seed] * max(replays, 1)
                    if mine is not None:
                        assign += [mine[i]] * max(replays, 1)

                with probe.phase("collect"):
                    if tensor_env_path:
                        data = collect_tensor(
                            heads, critic, critic2, seeds, parallel=parallel, opponent=opponent,
                            snapshot=snapshot, gamma=gamma, lam=lam, replays=replays,
                            device=device, greedy=greedy, graphs=graphs,
                            deal=deal, probe=probe,
                            drivers=drivers, opponent_pool=opponent_pool,
                            assign=assign, fmt=fmt)
                    else:
                        data = collect_python(
                            heads, critic, critic2, seeds, parallel=parallel, opponent=opponent,
                            pool=pool, workers=workers,
                            snapshot=snapshot,
                            gamma=gamma, lam=lam, replays=replays, device=device,
                            greedy=greedy, opponent_pool=opponent_pool,
                            assign=assign, fmt=fmt)

                with probe.phase("critic"):
                    cstats = update_critic(critic, opt_critic, data.pstates, data.returns,
                                           critic_epochs, minibatch,
                                           scaler=scalers["critic"], dist=dist,
                                           probe=probe,
                                           opp=data.opp, shares=shares,
                                           valid=data.valid)
                c2stats = {}
                if critic2 is not None:
                    with probe.phase("critic2"):
                        # The Rao-Blackwellised target: V1 at the same record, which is
                        # E[R | s] with none of the return's residual noise left in it,
                        # anchored by `critic2_blend` of the return itself.
                        target2 = ((1.0 - critic2_blend) * data.v1
                                   + critic2_blend * data.mc)
                        c2stats = update_critic(critic2, opt_critic2, data.istates,
                                                target2, critic_epochs, minibatch,
                                                scaler=scalers["critic2"], dist=dist,
                                                probe=probe,
                                                opp=data.opp, shares=shares,
                                                valid=data.valid)
                hstats = {}
                with probe.phase("heads"):
                    if it >= critic_warmup:
                        for kind in KINDS:
                            hstats[kind] = update_head(
                                kind, modules[kind], opts[kind], data.streams[kind],
                                epochs, minibatch, clip, floor.coef[kind],
                                scaler=scalers[kind], dist=dist,
                                probe=probe, shares=shares)
                        
                            if hstats[kind]:
                                floor.observe(kind, hstats[kind]["entropy0"])

                data = _reduced(data, dist)
                rounds = max(data.rounds, 1)
                play_stats = hstats.get("play") or {}
                pbar.set_postfix(ev=f"{data.ev:.3f}",
                                 **({} if critic2 is None
                                    else {"ev2": f"{data.ev2:.3f}"}),
                                 steps=data.n_records,
                                 H=f"{play_stats.get('entropy0', float('nan')):.3f}",
                                 tichu=f"{data.tichu_rate:.2f}",
                                 grand=f"{data.grand_rate:.2f}")

                if ((it + 1) % eval_every == 0 or it + 1 == iters) and dist.is_main:
                    with probe.phase("eval"):
                        step = start_iter + it + 1
                        second = ("" if critic2 is None else
                                  f"- critic2 {c2stats.get('loss', 0):.5f} "
                                  f"ev {data.ev2:+.3f} "
                                  f"(target sd {c2stats.get('target_std', 0):.3f}"
                                  f"{_grad(c2stats)}) ")
                        pbar.write(f"\niter {step} - {data.n_records} decisions over "
                                   f"{rounds} rounds ({deals} deals x {max(replays, 1)}) "
                                   f"- critic1 {cstats.get('loss', 0):.5f} ev {data.ev:+.3f} "
                                   f"(target sd {cstats.get('target_std', 0):.3f}"
                                   f"{_grad(cstats)}) "
                                   f"{second}- "
                                   f"calls/round tichu {data.tichu_rate:.2f} "
                                   f"grand {data.grand_rate:.2f}"
                                   + (f" - dropped {data.dropped} seat-episodes"
                                      if data.dropped else "")
                                   + (f" - graphs {data.captured}" if data.captured else ""))
                        for kind in KINDS:
                            s = hstats.get(kind)
                            pbar.write(f"  {kind:<7}" + ("  (critic warmup)" if not s else
                                       f"n {s['n']:>6}  kl {s['kl']:+.5f}  clip {s['clipfrac']:.3f}  "
                                       f"H {s['entropy0']:.4f}"
                                       + (f"/{floor.target.get(kind, float('nan')):.4f}"
                                          if floor.enabled else "")
                                       + f"  ent_coef {s['ent_coef']:.4f}  adv_sd {s['adv_std']:.4f}  "
                                       f"dlogp {s['logp_drift']:.2e}"
                                       + _grad(s, sep="  ")))
                        pbar.write(report(duel(eval_agent(heads, eval_on_cpu), ref_agent,
                                               n_games=eval_games, labels=("now", "start"))))
                        save_heads(heads, critic, critic2, prefix, step)
                        save_train_state(opts, opt_critic, opt_critic2, floor,
                                         prefix, step)
                probe.end_iteration(data.rounds)
                if probe.on and ((it + 1) % eval_every == 0
                                 or it + 1 == iters):
                    if dist.is_main:
                        pbar.write(probe.render())
                    probe.dump(CKPT_DIR / f"probe_{prefix}_rank{dist.rank}.json")
            if stop is not None and stop(it, dist):
                break
    finally:
        if pool:
            pool.terminate()
        pbar.close()


# --------------------------------------------------------------------- config

CONFIG_PATH = Path(__file__).with_name("ppo.yaml")
#: Ranks of the Kaggle v5e-8 run that one Colab chip stands in for.
KAGGLE_RANKS = 8


def load_config(path: Path = CONFIG_PATH) -> SimpleNamespace:
    """The run's settings, read from :data:`CONFIG_PATH` in place of CLI flags."""
    with open(path) as f:
        raw = yaml.safe_load(f)

    if raw["model"] not in BUNDLES:
        raise ValueError(f"{path}: model {raw['model']!r} is not one of {sorted(BUNDLES)}")
    if raw["format"] not in FORMATS:
        raise ValueError(
            f"{path}: format {raw['format']!r} is not one of {sorted(FORMATS)}")
    if raw["env"] not in ("python", "tensor"):
        raise ValueError(f"{path}: env must be 'python' or 'tensor', not {raw['env']!r}")
    if raw["deal"] not in ("cpu", "device"):
        raise ValueError(f"{path}: deal must be 'cpu' or 'device', not {raw['deal']!r}")
    if raw["probe"] not in PROBE_CHOICES:
        raise ValueError(f"{path}: probe must be one of {PROBE_CHOICES}, not {raw['probe']!r}")
    raw["amp"] = str(raw.get("amp", "") or "")
    if raw["amp"] and raw["amp"] not in {d.value for d in Dtype}:
        raise ValueError(f"{path}: amp must be '' or one of "
                         f"{sorted(d.value for d in Dtype)}, not {raw['amp']!r}")

    raw["use_critic2"] = bool(raw.get("use_critic2", True))
    raw["debug"] = bool(raw.get("debug", False))
    raw["colab"] = (bool(raw.get("colab", False))
                    or os.environ.get("TICHU_COLAB", "") not in ("", "0"))
    if raw["colab"]:
        # One chip carries one Kaggle rank's share: parallel is per rank already.
        raw["rounds_per_iter"] = max(raw["rounds_per_iter"] // KAGGLE_RANKS, 1)
    raw["entropy_floor"] = bool(raw.get("entropy_floor", True))
    try:
        entropy_coefs(raw["ent_coef"])
    except (ValueError, TypeError) as err:
        raise ValueError(f"{path}: ent_coef: {err}") from None
    for kind in ("policy", "tichu", "grand", "schupf", "critic", "critic2"):
        raw[kind] = checkpoints.ckpt_arg(raw[kind])
    if raw["seed"] is None:
        raw["seed"] = random.randint(0, 2**32 - 1)

    return SimpleNamespace(env_kind=raw.pop("env"), **raw)


import tichubot.rl.ppo.sync_debug
from torch.distributed.elastic.multiprocessing.errors import record


# torchrun only reports a rank's traceback through the error file this writes.
@record
def main(args=None, stop=None):
    args = load_config() if args is None else args
    root = os.environ.get("TICHU_XLA_CACHE") or (
        str(Path.home() / ".cache" / "tichu_xla") if args.colab else "")
    # Before setup(): the cache must be set before the runtime opens.  Rank 0 writes for all.
    cache = init_compile_cache(root, readonly=os.environ.get("RANK", "0") != "0") if root else None
    if os.environ.get("RANK", "0") == "0":
        print(f"compile cache {cache or 'off'}", flush=True)
    if args.colab:
        print(f"colab mode: rounds_per_iter {args.rounds_per_iter} (one of "
              f"{KAGGLE_RANKS} ranks)", flush=True)
    dist = distributed.setup()
    try:
        #with tichubot.rl.ppo.sync_debug.sync_debug_mode("warn"):
        #    _run(args, dist)
        #tichubot.rl.ppo.sync_debug.report()
        if args.debug:
            from tichubot.rl.ppo import tpu_debug
            tpu_debug.run(args, dist)
        else:
            _run(args, dist, stop)
    finally:
        distributed.shutdown()


def _run(args, dist, stop=None) -> None:
    device = dist.device(resolve_device(args.device))
    kind = torch.device(device).type

    
    if kind != "cpu":
        torch.set_num_threads(1)

    matmul = set_matmul_precision("highest") if kind == "xla" else ""

    graphs = bool(args.graphs)
    if kind == "xla" and args.env_kind == "tensor" and not graphs:
        # Not a preference on a TPU.  XLA compiles a fresh program for every
        # shape it meets and a tick has half a dozen data-dependent sizes, so
        # without the bucket ladder the run recompiles on every tick for ever.
        # Nothing is *captured* there -- `_backend` returns None off
        # GRAPH_DEVICES -- so what this buys is the padding alone.
        graphs = True
        if dist.is_main:
            print("graphs: forced on - XLA compiles per shape, so the tick's "
                  "sizes have to be padded to a bucket ladder")
    if graphs and (args.env_kind != "tensor" or kind not in PAD_DEVICES):
        raise SystemExit(
            f"graphs needs env tensor on one of {PAD_DEVICES}; "
            f"this is env {args.env_kind} on {device}")

    resolved = resolve_start(args) if dist.is_main else None
    paths, prefix, start_iter = dist.broadcast_object(resolved)

    # A resume names every network the save holds; one written without the
    # imperfect critic (or with `use_critic2: false`) simply runs without it.
    use_critic2 = bool(args.use_critic2)
    lost = use_critic2 and bool(paths["critic2"]) and not Path(paths["critic2"]).exists()
    use_critic2 = use_critic2 and not lost
    banner_paths = ({name: path for name, path in paths.items() if name != "critic2"}
                    if not use_critic2 else paths)
    if dist.is_main:
        print(start_banner(banner_paths, prefix, start_iter, args.iters,
                           args.eval_every, args.opponent, args.opponent_pool))
        if lost:
            print(f"!! {paths['critic2']} not found - running without it")
        print("critics: perfect -> imperfect -> policy" if use_critic2
              else "critics: perfect -> policy")

    types = model_bundle(args.model)
    # Before anything is built: a declared dtype the card would only emulate is
    # slower than the float32 it replaces, and the run should say so now rather
    # than be mysteriously slow for a week.
    for model_type in types.values():
        require_supported(model_type.dtype, device)

    amp = str(getattr(args, "amp", "") or "")
    if amp:
        half = sorted({model_type.dtype.value for model_type in types.values()
                       if model_type.dtype is not Dtype.FP32})
        if half:
            # The two are alternatives, not layers.  autocast exists to run a
            # float32-parameter network's matmuls in a half dtype; against half
            # parameters there is nothing left for it to cast down, and asking
            # for both is a sign somebody expected it to buy something twice.
            raise SystemExit(
                f"amp: {amp} against a bundle already in {'/'.join(half)}: "
                f"autocast puts the dtype in the arithmetic and a bundle puts "
                f"it in the weights.  Pick one - model {args.model} as it is, "
                f"or a float32 bundle under amp")
        require_supported(Dtype(amp), device)
        if args.env_kind == "python" and args.workers != 0:
            # An autocast region is thread-local and does not cross a fork, so
            # the workers would roll out in float32 while the update rescores in
            # half - a drift the run would read as a policy change.
            raise SystemExit(
                "amp needs the rollout and the update in one process; run "
                "env: tensor, or workers: 0")

    heads = load_heads(paths, device, args.model)

    if dist.is_main:
        dtypes = {model_type.dtype.value for model_type in types.values()}
        print(f"device: {device}  env: {args.env_kind}"
              f"{f'  deal: {args.deal}' if args.env_kind == 'tensor' else ''}"
              f"  model: {args.model} ({'/'.join(sorted(dtypes))})"
              f"  format: {args.format}"
              f"{'  graphs: on' if graphs else ''}"
              f"{f'  amp: {amp}' if amp else ''}"
              f"{f'  matmul: {matmul}' if matmul else ''}"
              f"{f'  ranks: {dist.world}' if dist.enabled else ''}")
        if kind == "xla" and not matmul:
            # The default lowering is a single bfloat16 pass, which is the very
            # thing rl/models/action_scoring.py measures the play head failing
            # under.  HeadActor._check_precision still has the last word.
            print("!! this torch_xla has no set_mat_mul_precision - float32 "
                  "matmuls will run as a single bfloat16 pass")

    probe = resolve_probe(
        args.probe, device, dist, env=args.env_kind, parallel=args.parallel,
        rounds_per_iter=args.rounds_per_iter, model=args.model,
        graphs=graphs, deal=args.deal)
    if dist.is_main and probe.on:
        print(f"probe: {probe.level}  -> "
              f"{CKPT_DIR / f'probe_{prefix}_rank*.json'}")

    def build_critic(name):
        """The named critic, warm started where there is a file to start from.

        Zeroed rather than default-initialised whenever there is not — including
        when the path is set but absent, which is what a resume from a save
        written before the second critic looks like.  A default scalar head over
        a 512-wide layer emits values of order 1 against rewards of +-0.25.
        """
        path = paths[name]
        warm = bool(path) and Path(path).exists()
        built = load_head(types[name].build, path) if warm else types[name].build()
        if not warm:
            zero_output_layer(built.net)
        return built.to(device)

    critic = build_critic("critic")
    critic2 = build_critic("critic2") if use_critic2 else None

    fused = kind in ("cuda", "xpu")
    opts = {kind: torch.optim.AdamW(
                heads.modules()[kind].parameters(),
                lr=args.lr_policy if kind == "play" else args.lr_head,
                fused=fused, weight_decay=1e-4)
            for kind in KINDS}

    train_ppo(
        heads, critic, critic2, opts,
        torch.optim.AdamW(critic.parameters(), lr=args.lr_critic, fused=fused,
                          weight_decay=1e-4),
        None if critic2 is None else
        torch.optim.AdamW(critic2.parameters(), lr=args.lr_critic2, fused=fused,
                          weight_decay=1e-4),
        iters=args.iters, parallel=args.parallel,
        rounds_per_iter=args.rounds_per_iter, replays=args.replays,
        opponent_spec=args.opponent, pool_spec=args.opponent_pool,
        workers=args.workers,
        snapshot_every=args.snapshot_every,
        gamma=args.gamma, lam=args.lam, clip=args.clip, ent_coef=args.ent_coef,
        entropy_floor=args.entropy_floor,
        entropy_target=args.entropy_target, ent_lr=args.ent_lr,
        epochs=args.epochs, critic_epochs=args.critic_epochs,
        critic2_blend=args.critic2_blend,
        minibatch=args.minibatch,
        critic_warmup=max(args.critic_warmup, args.eval_every) if args.critic_only
                      else args.critic_warmup,
        device=device, seed=args.seed,
        eval_every=args.eval_every, eval_games=args.eval_games, prefix=prefix,
        start_iter=start_iter, opt_state=paths["opt"],
        env_kind=args.env_kind, graphs=graphs, deal=args.deal,
        dist=dist, probe=probe, fmt=args.format, amp=amp, stop=stop,
    )


if __name__ == "__main__":
    main()
