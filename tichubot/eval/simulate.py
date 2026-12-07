"""Play whole Tichu rounds with randomized deals to evaluate a trained model.

The model sits in one team, an opponent actor in the other, and the round is
played out on the real engine through the same interface training data was
recorded with (``enumerate_legal_actions`` -> ``play``/``player_pass``).  The
driver is the one from ``tests/test_game_invariants.py`` with the invariant
assertions dropped and the random choice replaced by an actor callable.

    python -m tichubot.eval.simulate iql bc --games 200

The two sides are positional and interchangeable: each is either a model — a
name from ``checkpoints/models.py``, a run (below), any checkpoint filename or
stem in that folder, or a path — or the built-in actor ``rule``.  Left plays right; the record is from the left's side.

    python -m tichubot.eval.simulate                # bc vs rule, the default
    python -m tichubot.eval.simulate ppo bc         # the newest ppo run
    python -m tichubot.eval.simulate ppo_200 ppo_400
    python -m tichubot.eval.simulate bc_1_loss_0.5720 rule
    python -m tichubot.eval.simulate --list         # what is available on disk

A seat makes three more decisions than the play policy covers — the grand tichu
on its first eight cards, the exchange, and a tichu at any turn before it plays
its first card.  Each side picks these up from its play policy rather than
having to be told: a *run* — the four heads ``rl.ppo`` saves together, named by
their shared stem (``ppo_400``, or bare ``ppo`` for the highest-numbered one) —
brings its own, a built-in actor brings its baselines, and anything else gets
the supervised heads ``scripts/train_aux_bc.py`` wrote.  So

    python -m tichubot.eval.simulate ppo bc

is ppo_400's four heads against bc plus aux_schupf/aux_tichu/aux_grand_tichu.
Any of the three can still be overridden per side, ``rule`` included:

    python -m tichubot.eval.simulate bc bc --schupf-a rule --tichu-a ppo_400_tichu

The heads are fed the same encodings ``data.preprocess.aux_decisions`` recorded
them under, which is why the pre-round ones go through ``pre_round_tichu`` /
``pre_round_state`` rather than being built here.

A side may also be spelled ``mcts:<run>``, which is that run's heads with a
search on top instead of a single forward -- the belief and the trees in
``tichubot.mcts``, whose settings come from the ``mcts:`` block of
``simulate.yaml``.  It is the same run in every other respect: the three aux
heads, the label and the report all resolve from ``<run>``.  What it is not is
cheap.  One decision is a whole pipeline of sampled deals, a replay of the
round under each and a few hundred playouts, so it runs in **seconds per
move** where a policy runs in microseconds; ``games: 2`` is a match, ``games:
5000`` is a week.  Which is why it does not run at every turn: ``unseen_below``
holds it back until the hidden pool is small and ``top_prob_below`` until the
policy is unsure, and the report says what share of turns that came out as.

Every model loaded here lands on whatever accelerator the box has — see
:func:`resolve_device` — with ``--device cpu`` to override.

The rounds are played in lockstep, not one after another: ``--parallel`` of them
are advanced together so that every model call answers a whole batch of
decisions at once (:func:`_play_rounds`).  The nets are small enough that a
single-decision forward is almost entirely launch overhead, so this is worth
more than an order of magnitude on an accelerator and a few times over on the
CPU.  It changes nothing about the answer — the policies are greedy and the
rounds are independent — and ``--parallel 1`` gives back the round-at-a-time
behaviour.  The driver is ``rl.ppo.env.round_generator``, which is
:func:`play_round` written as a coroutine and pinned to it by
``tests/test_ppo.py``.

Every model side is also probed while it plays (:class:`PolicyProbe`) and the
numbers land under the match statistics: the softmax entropy of the play head
over the legal moves it was choosing between, the srank of its penultimate
activations, the weight norms, and how much of the layer is alive.  Those are
the three things that go quiet when an RL run is dying — the policy collapsing
onto one move, the features collapsing onto a low-dimensional subspace, and the
weights walking off — and none of them show up in the win rate until much later.
``--probe-rows 0`` skips the activation pool (and with it the srank) if the SVD
is not wanted.
"""
import math
import random
import textwrap
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import numpy as np
import torch
import yaml

from tichubot import checkpoints
from tichubot.tpu import xla_available
from tichubot.actions.encode import canonical_to_vector
from tichubot.actions.enumerate import enumerate_legal_actions
from tichubot.data.preprocess import pre_round_state, pre_round_tichu
from tichubot.data.schema import ACTION_DIM
from tichubot.eval.rule_actor import never_call, rule_actor, rule_schupf
from tichubot.game.cards import CARD_ORDER, ORDER, card_rank
from tichubot.game.engine import Tichu
from tichubot.game.state import STATE_DIM, get_state
from tichubot.rl.models.action_scoring import ScorerStack
from tichubot.rl.models.model_type import (
    ModelType,
    build as model_type_build,
    bundle,
    detect_type,
)
from tichubot.rl.models.schupfen import (
    SCHUPF_FEATURE_IDX,
    Schupfer,
    schupf_choose,
)
from tichubot.rl.models.tichu_calling import (
    GrandTichuCaller,
    TichuCaller,
)

STEP_CAP = 600

# How many rounds :func:`duel` keeps in flight at once, and so how wide every
# model call is.  The play head costs ~400us per forward whatever it is given, so
# a batch of one is almost all launch overhead, and the width also sets how many
# lockstep ticks the match takes: halving it doubles the ticks and the per-tick
# Python with them.  Measured on a 2000-round match, ms/round runs 37.4 / 21.7 /
# 13.4 / 9.1 / 7.1 / 6.6 / 6.4 at 32 / 64 / 128 / 256 / 512 / 1024 / 2048, so
# this sits where the curve flattens.  Capped rather than simply "all of them"
# because a live round is ~60 KB of game objects — 512 is ~30 MB, and a big
# --games would otherwise scale that without buying anything.  Nothing about the
# result depends on it; see :func:`_play_rounds`.
PARALLEL_ROUNDS = 512

COMBO_NAMES = {
    1: "single", 2: "pair", 3: "triple", 4: "full_house",
    5: "straight", 6: "pair_straight", 7: "bomb", 8: "straight_flush",
}

CARD_POINTS = {"5": 5, "10": 10, "K": 10, "Dr": 25, "Ph": -25}

GRAND_TICHU_BONUS = 200
TICHU_BONUS = 100

# A side spelled ``mcts:<run>`` is that run searched rather than asked once;
# everything else about it -- the three aux heads, the label, the report -- is
# resolved from ``<run>`` exactly as it would be without the prefix.
MCTS_PREFIX = "mcts:"

# Policies that need no checkpoint, usable anywhere a checkpoint path is.
BUILTIN_ACTORS = {"rule": rule_actor}
BUILTIN_SCHUPFERS = {"rule": rule_schupf}
# The baseline never announces.
BUILTIN_CALLERS = {"rule": never_call}

# The three decisions a play policy does not cover, and the naming/fallback
# scheme rl.ppo and this module share for them — moved to checkpoints.py,
# re-exported here under their original names.
AUX_KINDS = checkpoints.AUX_KINDS
RUN_SUFFIX = checkpoints.RUN_SUFFIX
SUPERVISED_AUX = checkpoints.SUPERVISED_AUX


# ------------------------------------------------------------ batching bridge

_BATCH = None


def _batching():
    """The vectorised round driver and the packed-segment helpers it needs.

    Imported on first use rather than at module scope, because every one of these
    modules imports *this* one: ``rl.ppo.env`` for ``STEP_CAP`` and ``score``,
    ``rl.bc`` and ``rl.iql`` for ``evaluate``/``load_model``.  A top-level import
    here would close the cycle; by the time anything calls this, ``simulate`` is
    fully loaded and it resolves — the same late-binding ``rl.ppo.pool``
    documents for its workers.  Cached because it is on the per-forward path.
    """
    global _BATCH
    if _BATCH is None:
        from tichubot.rl.bc import segment_logsumexp, taken_offsets
        from tichubot.rl.iql import seg_argmax
        from tichubot.env.env import head_input, round_generator
        _BATCH = SimpleNamespace(
            segment_logsumexp=segment_logsumexp, taken_offsets=taken_offsets,
            seg_argmax=seg_argmax, head_input=head_input,
            round_generator=round_generator)
    return _BATCH


# --------------------------------------------------------------------- agents

@dataclass(frozen=True)
class Agent:
    """The four policies one seat plays a round with.

    Only ``play`` is required; the rest default to the rule baseline, so a bare
    actor callable is still a complete agent (see :func:`as_agent`).
    """

    play: Callable                     # (Tichu, seat) -> CanonicalAction
    schupf: Callable = rule_schupf     # (Tichu, seat) -> [to left, to partner, to right]
    tichu: Callable = never_call       # (Tichu, seat) -> bool
    grand: Callable = never_call       # (Tichu, seat) -> bool


def as_agent(actor) -> Agent:
    """An ``Agent`` as given, or a bare play actor wrapped in the baselines."""
    return actor if isinstance(actor, Agent) else Agent(play=actor)


# --------------------------------------------------------------- rl probing

# How many penultimate rows the srank is estimated from.  4096 x 512 floats is
# 8 MB and an SVD of well under a second, and the statistic is flat long before
# that many rows: it is the rank of a 512-wide layer, so a few thousand samples
# is already deep oversampling.
PROBE_ROWS = 4096
# Kumar et al.'s srank cut: the smallest k whose top-k singular values carry
# 1 - delta of the spectrum.  0.01 is theirs, and the number is only comparable
# between runs at a fixed delta.
SRANK_DELTA = 0.01


def _last_linear(model):
    """The layer whose input is the penultimate activation, or None.

    ``modules()`` walks in registration order, so for a ``ScorerStack`` this is
    the scorer's output layer — the state and action encoders are visited first
    — and its input is the representation the whole stack ends up scoring with.
    """
    linears = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    return linears[-1] if linears else None


def weight_stats(model) -> dict:
    """L2 norms of the weights, whole and per sub-module, and the largest entry.

    Nothing to do with the rollout, but this is where a long RL run goes wrong
    quietly: a norm that keeps climbing is usually a policy buying certainty by
    scaling its logits (which the entropy bonus then fights), and one that stops
    moving is a dead update path.  Split per sub-module because on this stack
    they move at very different rates — the scorer is four layers of the six.
    """
    with torch.no_grad():
        params = list(model.parameters())
        if not params:
            return {}
        out = {
            "weight_l2": math.sqrt(sum(float(p.pow(2).sum()) for p in params)),
            "weight_absmax": max(float(p.abs().max()) for p in params),
        }
        for name, child in model.named_children():
            sub = list(child.parameters())
            if sub:
                out[f"w_{name}"] = math.sqrt(sum(float(p.pow(2).sum()) for p in sub))
    return out


class PolicyProbe:
    """RL health statistics gathered off a play head while it plays.

    Two sources.  The *decision* statistics come from the logits the actor
    already computed — the entropy of the softmax over the legal moves, how
    peaked it is, how far the top move is clear of the second.  The actor plays
    the argmax, so this is the distribution PPO would have sampled from rather
    than the one that produced the moves in the match statistics above, which is
    the point: it is the thing the entropy floor in ``rl.ppo`` controls, measured
    on a real opponent instead of on self-play rollouts.

    The *activation* statistics come from a forward pre-hook on the last linear
    layer, whose input is the penultimate representation.  Rows are state-action
    pairs (the scorer runs once per legal move), pooled across the whole run and
    reduced to an srank — the diagnostic from Kumar et al.'s implicit
    under-parameterisation work, where a bootstrapped value/policy loss quietly
    collapses the feature matrix onto a handful of directions and the network
    stops being able to represent anything new.  A srank falling over successive
    checkpoints is the failure; the absolute number means little on its own.

    Constructed per model, kept for the model's life, and ``reset`` between
    matches, so a caller that evaluates every N steps (``rl.bc``) gets one
    reading per evaluation rather than a running average since start-up.
    """

    def __init__(self, model, rows: int = PROBE_ROWS, delta: float = SRANK_DELTA):
        self.model = model
        self.rows = rows
        self.delta = delta
        layer = _last_linear(model)
        self._handle = (layer.register_forward_pre_hook(self._capture)
                        if layer is not None else None)
        self.reset()

    def _capture(self, module, inputs):
        # Only the forward the actor announced with `arm` is kept.  The same
        # model is often mid-training (rl.ppo evaluates the live heads), and
        # those passes must neither enter the pool nor leave a minibatch of
        # activations pinned until the next one.
        if self._armed:
            self._last = inputs[0].detach()
            self._armed = False

    def arm(self) -> None:
        """Keep the activations of the next forward pass through the model."""
        self._armed = True

    def close(self) -> None:
        """Drop the hook.  Not needed on the module's own path — see
        :func:`probe_for`, which keeps it to one hook per model."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def reset(self) -> None:
        self._acc = None       # summed per-decision statistics, on device
        self._act_acc = None   # summed per-decision activation statistics
        self._n = 0            # decisions the model actually chose in
        self._act_n = 0
        self._forced = 0       # turns with a single legal move: no choice made
        self._legal = 0
        self._buf = None       # the reservoir the srank is taken from
        self._filled = 0
        self._seen = 0
        self._alive = None     # units that were positive at least once
        self._last = None
        self._armed = False

    # Kept on the device as running sums and only read out in `summary`: one
    # `.item()` per decision would put a host sync in the middle of every model
    # call, which on an accelerator costs more than the forward pass it follows.

    def forced(self, n: int = 1) -> None:
        """Turns the actor did not run the model for; there was one move.

        One at a time from :func:`model_actor`, and in bulk from :func:`duel`
        when the batched driver is running: that one takes forced moves inside
        the round generator, so they never reach a policy to be counted there.
        """
        self._forced += n

    def observe(self, logits) -> None:
        """One decision's [T] logits over T >= 2 legal moves."""
        n_legal = logits.numel()
        logp = torch.log_softmax(logits, dim=-1)
        p = logp.exp()
        entropy = -(p * logp).sum()
        top2 = logits.topk(2).values
        row = torch.stack([
            entropy,
            # Against log T, so that a hand with forty legal moves and a hand
            # with three are on one scale: 1.0 is uniform, 0.0 is decided.
            entropy / math.log(n_legal),
            p.max(),
            top2[0] - top2[1],
            logits.std(),
        ])
        self._acc = row if self._acc is None else self._acc + row
        self._n += 1
        self._legal += n_legal
        if self._last is not None:
            self._absorb(self._last)
            self._last = None

    def observe_batch(self, logits, seg, counts) -> None:
        """One forward's worth of decisions: packed [N] logits cut by *seg*.

        The same five statistics :meth:`observe` takes, computed segment-wise
        and folded into the running sums in one go — batching the forward pass
        would buy nothing if a Python loop of small tensor ops went back in
        front of it.  Every decision here had T >= 2 legal moves, since the
        batched driver takes the forced ones itself and never asks the policy.
        """
        ops = _batching()
        b = counts.numel()
        n = counts.to(logits.dtype)

        logp = logits - ops.segment_logsumexp(logits, seg, b)[seg]
        p = logp.exp()
        entropy = -logp.new_zeros(b).index_add_(0, seg, p * logp)
        top1 = logits.new_full((b,), float("-inf")).scatter_reduce_(
            0, seg, logits, reduce="amax")
        # topk(2)'s second value on the packed layout: blank out the row each
        # block's argmax sits in and take the max of what is left.  seg_argmax
        # breaks ties toward the first candidate exactly as topk does, so a tied
        # block still reports a margin of zero rather than a spurious gap.
        runner_up = logits.index_fill(
            0, ops.taken_offsets(counts, ops.seg_argmax(logits, seg, counts)),
            float("-inf"))
        top2 = runner_up.new_full((b,), float("-inf")).scatter_reduce_(
            0, seg, runner_up, reduce="amax")
        mean = logits.new_zeros(b).index_add_(0, seg, logits) / n
        var = logits.new_zeros(b).index_add_(0, seg, (logits - mean[seg]).pow(2))
        row = torch.stack([
            entropy.sum(),
            (entropy / n.log()).sum(),
            p.new_zeros(b).scatter_reduce_(0, seg, p, reduce="amax").sum(),
            (top1 - top2).sum(),
            # torch.std is unbiased by default, hence the n-1 here too.
            var.div(n - 1).sqrt().sum(),
        ])
        self._acc = row if self._acc is None else self._acc + row
        self._n += b
        self._legal += int(counts.sum())
        if self._last is not None:
            self._absorb_batch(self._last, seg, counts)
            self._last = None

    def _absorb(self, feats) -> None:
        feats = feats.reshape(-1, feats.shape[-1]).float()
        row = torch.stack([feats.gt(0).float().mean(), feats.pow(2).mean().sqrt()])
        self._act_acc = row if self._act_acc is None else self._act_acc + row
        self._act_n += 1
        if self._alive is None:
            self._alive = torch.zeros(feats.shape[1], dtype=torch.bool,
                                      device=feats.device)
        self._alive |= feats.gt(0).any(0)
        self._pool(feats)

    def _absorb_batch(self, feats, seg, counts) -> None:
        """:meth:`_absorb` over a batch, still averaging per decision.

        The pool is fed the block whole — it is a reservoir either way — but the
        two averages are taken within each decision's own rows before being
        summed, so a decision with forty legal moves counts once and not forty
        times.  That is what the unbatched path did, and keeping it means the
        reported numbers do not shift when the driver changes.
        """
        feats = feats.reshape(-1, feats.shape[-1]).float()
        b, width = counts.numel(), feats.shape[1]
        pos = feats.gt(0)
        n = counts.to(feats.dtype) * width
        row = torch.stack([
            feats.new_zeros(b).index_add_(0, seg, pos.sum(1).to(feats.dtype))
                 .div(n).sum(),
            feats.new_zeros(b).index_add_(0, seg, feats.pow(2).sum(1))
                 .div(n).sqrt().sum(),
        ])
        self._act_acc = row if self._act_acc is None else self._act_acc + row
        self._act_n += b
        if self._alive is None:
            self._alive = torch.zeros(width, dtype=torch.bool, device=feats.device)
        self._alive |= pos.any(0)
        self._pool(feats)

    def _pool(self, feats) -> None:
        if not self.rows:
            return
        if self._buf is None:
            self._buf = feats.new_zeros((self.rows, feats.shape[1]))
        take = min(self.rows - self._filled, feats.shape[0])
        if take:
            self._buf[self._filled : self._filled + take] = feats[:take]
            self._filled += take
        rest = feats[take:]
        if rest.numel():
            # Random replacement rather than a straight prefix: a run's first few
            # deals are all opening leads, and an srank taken off those alone is
            # a statistic about the opening and not about the policy.  Each later
            # row overwrites a random slot with probability rows/seen, which
            # leaves the pool a roughly uniform sample of the whole match.
            slot = torch.randint(0, self._seen + rest.shape[0], (rest.shape[0],),
                                 device=feats.device)
            keep = slot < self.rows
            self._buf[slot[keep]] = rest[keep]
        self._seen += feats.shape[0]

    def _rank_stats(self) -> dict:
        if self._buf is None or self._filled < 2:
            return {}
        feats = self._buf[: self._filled].float().cpu()
        sv = torch.linalg.svdvals(feats)
        carried = sv.cumsum(0) < (1.0 - self.delta) * sv.sum()
        return {
            "act_srank": int(carried.sum()) + 1,
            # The scale-free companion: ||F||_F^2 / sigma_1^2, which unlike the
            # srank moves continuously and so shows a collapse in progress.
            "act_stable_rank": float(sv.pow(2).sum() / sv[0].pow(2).clamp_min(1e-12)),
            "srank_rows": self._filled,
        }

    def summary(self) -> dict:
        """Everything gathered since the last :meth:`reset`, as plain floats."""
        turns = self._n + self._forced
        out = {
            "decisions": self._n,
            "forced_frac": self._forced / turns if turns else 0.0,
            "legal_actions": self._legal / self._n if self._n else 0.0,
        }
        if self._acc is not None:
            entropy, norm, top1, margin, spread = self._acc.div(self._n).tolist()
            out |= {
                "entropy": entropy,
                "entropy_norm": norm,
                # exp(H): the number of moves the policy is effectively still
                # choosing between, which is the readable form of the entropy.
                "eff_actions": math.exp(entropy),
                "top1_prob": top1,
                "logit_margin": margin,
                "logit_std": spread,
            }
        if self._act_acc is not None:
            pos, rms = self._act_acc.div(self._act_n).tolist()
            out |= {
                "act_pos_frac": pos,
                "act_rms": rms,
                # Units that never fired at all: dead ReLUs, permanently.
                "act_alive_frac": float(self._alive.float().mean()),
                "act_dim": int(self._alive.numel()),
            }
        return out | self._rank_stats() | weight_stats(self.model)


def probe_for(model, rows: int = PROBE_ROWS) -> PolicyProbe:
    """The model's probe, created on first ask and reused after.

    One per model rather than one per actor: ``rl.ppo`` builds a fresh greedy
    agent around the same live heads for every evaluation, and a probe per call
    would leave another forward hook on the scorer each time.
    """
    probe = getattr(model, "_policy_probe", None)
    if probe is None:
        probe = PolicyProbe(model, rows=rows)
        model._policy_probe = probe
    return probe


# -------------------------------------------------------------------- actors

def model_actor(model, probe: "PolicyProbe | bool | None" = True):
    """Wrap a ScorerStack as an actor: greedy argmax over the legal actions.

    *probe* True attaches a fresh :class:`PolicyProbe`; pass one to share it, or
    False to skip the instrumentation.  Either way the probe is reachable as
    ``act.probe``, which is how :func:`duel` finds it without the agents having
    to carry it.
    """
    model.eval()
    dev = next(model.parameters()).device  # follow the model; it may be on the GPU
    if probe is True:
        probe = probe_for(model)
    elif probe is False:
        probe = None

    def act(tichu: Tichu, player: int):
        actions = enumerate_legal_actions(tichu, player)
        if len(actions) == 1:
            # Forced move: argmax over one candidate is that candidate, so the
            # state vector, the candidate matrix and the forward pass are all
            # dead work.  Roughly two thirds of decisions in a played-out round
            # are forced (usually a bare pass), which makes this most of the
            # model calls in a self-play run, not a micro-optimisation.
            if probe is not None:
                probe.forced()
            return actions[0]
        state = torch.from_numpy(get_state(tichu, player)).to(dev)
        cand = torch.from_numpy(np.stack([canonical_to_vector(a) for a in actions])).to(dev)
        if probe is not None:
            probe.arm()
        with torch.no_grad():
            logits = model(state, cand)  # seg=None -> one state, [T] logits
        if probe is not None:
            probe.observe(logits)
        return actions[int(logits.argmax())]

    @torch.no_grad()
    def act_batch(decisions):
        """The same greedy pick for a whole batch, in one packed forward pass.

        Forced turns never arrive here — the batched driver takes them itself —
        so every block has T >= 2 candidates.  ``seg_argmax`` breaks ties toward
        the first candidate just as ``argmax`` does above, which is what keeps
        the two paths picking the same move rather than merely an equal-scoring
        one.
        """
        ops = _batching()
        obs = np.stack([ops.head_input("play", d.tichu, d.seat) for d in decisions])
        state = torch.from_numpy(obs).to(dev)
        cand = [np.stack([canonical_to_vector(a) for a in d.actions])
                for d in decisions]
        counts = torch.tensor([len(c) for c in cand], device=dev)
        seg = torch.repeat_interleave(torch.arange(len(cand), device=dev), counts)
        flat = torch.from_numpy(np.concatenate(cand)).to(dev)
        if probe is not None:
            probe.arm()
        logits = model(state, flat, seg)  # seg given -> packed [N] logits
        if probe is not None:
            probe.observe_batch(logits, seg, counts)
        picked = ops.seg_argmax(logits, seg, counts).cpu().numpy()
        return [d.actions[int(i)] for d, i in zip(decisions, picked)]

    act.probe = probe
    act.batch = act_batch
    return act


def model_schupfer(model):
    """Wrap a Schupfer: the greedy left/partner/right pick it was trained for."""
    model.eval()
    dev = next(model.parameters()).device
    idx = torch.from_numpy(SCHUPF_FEATURE_IDX)

    def schupf(tichu: Tichu, player: int):
        # The head reads a 146-dim gather of the full state, applied here exactly
        # as train_aux_bc applies it to the batch.
        state = torch.from_numpy(pre_round_state(tichu, player))[idx].unsqueeze(0).to(dev)
        with torch.no_grad():
            logits = model(state)
        picks = schupf_choose(logits, state)[0]
        return [CARD_ORDER[int(i)] for i in picks]

    @torch.no_grad()
    def schupf_batch(decisions):
        """One forward for the whole batch; ``schupf_choose`` is already [B, 3]."""
        obs = np.stack([_batching().head_input("schupf", d.tichu, d.seat)
                        for d in decisions])
        state = torch.from_numpy(obs).to(dev)
        picks = schupf_choose(model(state), state).cpu().numpy()
        return [[CARD_ORDER[int(i)] for i in row] for row in picks]

    schupf.batch = schupf_batch
    return schupf


def model_caller(model, threshold: float = 0.5, pre_round: bool = False):
    """Wrap a TichuCaller / GrandTichuCaller as a ``(Tichu, seat) -> bool``.

    The heads are trained with BCE, so the decision is a probability cut.  It is
    compared in logit space to keep the boundary exact at the training default of
    0.5 — where the head's own metrics are reported — and *pre_round* selects the
    encoding: the grand tichu is decided before the round starts, the tichu at a
    turn inside it.
    """
    model.eval()
    dev = next(model.parameters()).device
    cut = math.log(threshold / (1.0 - threshold))

    def call(tichu: Tichu, player: int) -> bool:
        vec = pre_round_state(tichu, player) if pre_round else get_state(tichu, player)
        state = torch.from_numpy(vec).unsqueeze(0).to(dev)
        with torch.no_grad():
            logit = model(state)
        return bool(logit.item() > cut)

    @torch.no_grad()
    def call_batch(decisions):
        """One forward for the whole batch, cut in logit space exactly as above."""
        kind = "grand" if pre_round else "tichu"
        obs = np.stack([_batching().head_input(kind, d.tichu, d.seat)
                        for d in decisions])
        logit = model(torch.from_numpy(obs).to(dev))
        return [bool(v) for v in (logit.reshape(-1) > cut).cpu().numpy()]

    call.batch = call_batch
    return call


# ---------------------------------------------------------------------- round

def _new_stats() -> dict:
    # ``forced`` is filled only by the batched driver (rl.ppo.env's generator
    # takes forced moves itself, so the play policy never sees them and cannot
    # count them the way model_actor does).  It feeds the probe's forced_frac
    # and is kept out of the diagnostics table by _fold; play_round leaves it 0.
    return dict(passes=0, plays=0, tricks=0, bombs=0, dog=0, dragon=0,
                phoenix=0, wish=0, grand_call=0, grand_made=0, tichu_call=0,
                tichu_made=0, call_points=0, forced=0, combos=Counter())


def _deal_and_call_grand(agents, hands) -> list[int]:
    """The grand tichu, decided on the first eight cards of each hand.

    Nobody's calls are shown: the log records who called but not in which order,
    so the head was trained with all four slots zero (see ``aux_decisions``).
    """
    gt = pre_round_tichu([h[:8] for h in hands], [0, 0, 0, 0], [0, 0, 0, 0])
    return [int(bool(agents[p].grand(gt, p))) for p in range(4)]


def _schupf(agents, t: Tichu) -> None:
    """Ask all four seats, then apply the exchange.

    Collected before any of it is applied so that every policy sees the same
    pre-exchange hands, which is the position the head was trained on.
    """
    choices = [list(agents[p].schupf(t, p)) for p in range(4)]
    for p, given in enumerate(choices):
        assert len(given) == 3 and len(set(given)) == 3, \
            f"seat {p} schupfed {given}, which is not three distinct cards"
        assert set(given) <= set(t.cards[p]), \
            f"seat {p} schupfed {given}, which it does not all hold"
    t.schupfen(choices)


def _final_stats(tichu: Tichu, finish_order: list[int], stats) -> list[dict]:
    """The announcement columns, read off the finished game.

    Shared by both drivers — :func:`play_round` and the batched path — because
    they are the one part of the per-seat statistics that is a function of the
    final position rather than of anything that happened along the way.
    """
    first_out = finish_order[0] if finish_order else None
    for player in range(4):
        s = stats[player]
        s["grand_call"] = tichu.grand_tichu_calls[player]
        s["tichu_call"] = tichu.tichu_calls[player]
        s["grand_made"] = int(bool(tichu.grand_tichu_calls[player]) and player == first_out)
        s["tichu_made"] = int(bool(tichu.tichu_calls[player]) and player == first_out)
        s["call_points"] = call_bonus(tichu, player, first_out)
    return stats


def play_round(agents, seed: int):
    """Play one round out. Returns (tichu, finish_order, per-seat stats).

    *agents* are four :class:`Agent`s, or four bare play actors to be run with
    the rule baselines for the other three decisions.
    """
    agents = [as_agent(a) for a in agents]
    deck = CARD_ORDER[:]
    random.Random(seed).shuffle(deck)
    hands = [deck[i * 14 : (i + 1) * 14] for i in range(4)]

    # pre_round_tichu seats the "" schupf placeholders get_state needs before the
    # exchange has happened; it reads schupfs[teammate][1] unconditionally.
    t = pre_round_tichu(hands, _deal_and_call_grand(agents, hands), [0, 0, 0, 0])
    _schupf(agents, t)
    # The Mahjong leads, and the exchange decides who holds it.
    t.turn = next(p for p in range(4) if "Ma" in t.cards[p])
    # pre_round_state left trick_owner pointing at whichever seat was encoded
    # last.  Nothing has been led, so put it back to the value a fresh Tichu (and
    # therefore the recorded tichu-call states) carries into the first trick.
    t.trick_owner = 0

    stats = [_new_stats() for _ in range(4)]
    finish_order: list[int] = []
    pending_dragon: int | None = None
    steps = 0

    def collect(player):
        # player_pass awards the whole trick once everyone still in has passed.
        nonlocal pending_dragon
        recipient = pending_dragon if pending_dragon is not None else t.trick_owner
        had_trick = bool(t.trick)
        t.player_pass(player, pending_dragon)
        if had_trick and not t.trick:
            stats[recipient]["tricks"] += 1
            pending_dragon = None

    while len(finish_order) < 3 and steps < STEP_CAP:
        steps += 1
        player = t.turn

        if t.finish[player]:
            t.next_player(False, player)
            continue

        # A tichu may be announced at any turn the seat gets before it plays its
        # first card — including the forced pass below, which is exactly the set
        # of turns preprocess._tichu_turns labelled.  A grand tichu rules it out.
        if (not t.grand_tichu_calls[player] and not t.tichu_calls[player]
                and not t.played_by[player] and agents[player].tichu(t, player)):
            t.call_tichu(player)

        # The trick is back with its owner: everyone else answered or passed, so
        # the owner passes to collect it.
        if t.trick and player == t.trick_owner:
            collect(player)
            continue

        action = agents[player].play(t, player)

        if action.combo_type == 0:
            stats[player]["passes"] += 1
            collect(player)
            continue

        move = [CARD_ORDER[i] for i in action.cards]
        wish = ORDER[action.mahjong_wish] if action.mahjong_wish >= 0 else ""

        s = stats[player]
        s["plays"] += 1
        s["combos"][action.combo_type] += 1
        s["bombs"] += action.combo_type in (7, 8)
        s["dog"] += move == ["Hu"]
        s["dragon"] += move == ["Dr"]
        s["phoenix"] += action.phoenix_role != 0
        s["wish"] += bool(wish)

        # The Dragon give-away is not part of the action, so the harness picks the
        # left opponent.  It only counts while the Dragon is still the top play,
        # hence the reset on every other play.
        pending_dragon = (player + 1) % 4 if move == ["Dr"] else None

        t.play(player, move, wish)

        for seat in range(4):
            if t.finish[seat] and seat not in finish_order:
                finish_order.append(seat)
        if len(finish_order) == 2 and finish_order[0] % 2 == finish_order[1] % 2:
            break  # double victory: the round ends the moment both partners are out

    assert steps < STEP_CAP, f"round {seed} did not finish in {STEP_CAP} steps"
    t.done()

    return t, finish_order, _final_stats(t, finish_order, stats)


def call_bonus(tichu: Tichu, seat: int, first_out: int | None) -> int:
    """The signed announcement bonus for one seat: 0 when it stayed quiet.

    A grand tichu supersedes a tichu rather than adding to it — ``play_round``
    never lets one seat hold both flags, and the engine's own scoring line does
    not either.
    """
    if tichu.grand_tichu_calls[seat]:
        return GRAND_TICHU_BONUS if seat == first_out else -GRAND_TICHU_BONUS
    if tichu.tichu_calls[seat]:
        return TICHU_BONUS if seat == first_out else -TICHU_BONUS
    return 0


def score(tichu: Tichu, finish_order: list[int]) -> tuple[int, int]:
    """Round points as (team 0+2, team 1+3), announcements included.

    The bonuses ride on top of the card points — or on top of the 200 for a
    double victory, where the cards are not counted at all — and go to the team
    of the seat that called, plus if it went out first and minus if it did not.
    """
    if len(finish_order) >= 2 and finish_order[0] % 2 == finish_order[1] % 2:
        team = [200, 0] if finish_order[0] % 2 == 0 else [0, 200]
    else:
        pts = [sum(CARD_POINTS.get(card_rank(c), 0) for c in pile)
               for pile in tichu.won_tricks]
        team = [pts[0] + pts[2], pts[1] + pts[3]]

    first_out = finish_order[0] if finish_order else None
    for seat in range(4):
        team[seat % 2] += call_bonus(tichu, seat, first_out)
    return team[0], team[1]


# ----------------------------------------------------------------- evaluation

def _fold(agg: Counter, stats, seats):
    for p in seats:
        for key, value in stats[p].items():
            if key == "combos":
                for combo_type, n in value.items():
                    agg[f"combo_{COMBO_NAMES[combo_type]}"] += n
            elif key != "forced":
                # Routed to the probe instead — it is already reported there as
                # forced_frac, and it is a property of the policy, not the round.
                agg[key] += value


def _probe_of(agent) -> PolicyProbe | None:
    """The :class:`PolicyProbe` behind a side's play policy, if it has one."""
    return getattr(as_agent(agent).play, "probe", None)


def _double_victory(finish_order: list[int]) -> int | None:
    """The seat parity that took a double victory, or None.

    Read off the finish order rather than off a 200 in the score: with the
    announcement bonuses in, 200 is neither necessary nor sufficient for one.
    """
    if len(finish_order) >= 2 and finish_order[0] % 2 == finish_order[1] % 2:
        return finish_order[0] % 2
    return None


def _policy_batch(fn):
    """*fn*'s batched form, or a loop over the per-decision one.

    A side is not uniformly a model: :func:`aux_specs` falls back to the ``rule``
    baseline for any head that is not on disk, so one seat can field a batched
    play policy next to a Python schupf.  Anything without a ``.batch`` — the
    built-in actors, and any actor a caller wrote by hand — is simply called once
    per decision, which is what those cost anyway.
    """
    batch = getattr(fn, "batch", None)
    if batch is not None:
        return batch
    return lambda decisions: [fn(d.tichu, d.seat) for d in decisions]


def _side_policies(agent) -> dict:
    """One batched callable per decision kind for a side, plus one flag.

    ``wants_log`` says the side holds a policy that needs the round's ply
    history — a search does, since it has to replay the round under each hand
    it hypothesises.  Asked for rather than always kept because it is a list
    per live round on the hot path and nothing else has a use for it.
    """
    agent = as_agent(agent)
    kinds = ("play", "schupf", "tichu", "grand")
    return {kind: _policy_batch(getattr(agent, kind)) for kind in kinds} | {
        "wants_log": any(getattr(getattr(agent, kind), "wants_log", False)
                         for kind in kinds)}


def _play_rounds(sides, jobs, parallel):
    """Play every ``(seed, a_seats)`` job with *parallel* rounds in flight.

    Each tick advances every live round to its next decision, groups those by
    kind and by which side owns the seat, and answers each group with one call —
    so a model side runs a single packed forward per group instead of one tiny
    forward per decision, which is the whole point.  Rounds are driven by
    ``rl.ppo.env.round_generator`` rather than by :func:`play_round`: it is the
    same driver turned into a coroutine, and ``tests/test_ppo.py`` pins the two
    together so this path cannot quietly diverge from the sequential one.

    A finished round is replaced immediately by the next job rather than the
    whole group being played out and a fresh one started.  Rounds end at very
    different lengths — a double victory can end one in a fraction of the turns
    another takes — so running in fixed waves would spend the back half of every
    wave draining down to a handful of rounds, and the batches with it.
    Refilling keeps the width flat until the jobs run out, leaving one short tail
    for the whole match instead of one per wave.

    Yields ``(index into jobs, tichu, finish_order, stats)`` as rounds finish,
    which is neither the order they started in nor the order of *jobs*.
    """
    ops = _batching()
    logged = any(side["wants_log"] for side in sides.values())
    live: dict[int, tuple] = {}     # slot -> (job index, generator, stats)
    pending: dict[int, object] = {}  # slot -> the Decision it is waiting on
    nxt = 0

    def launch(slot) -> None:
        """Put the next job into *slot*, or leave it empty when there are none."""
        nonlocal nxt
        if nxt >= len(jobs):
            return
        stats = [_new_stats() for _ in range(4)]
        gen = ops.round_generator(jobs[nxt][0], stats,
                                  [] if logged else None)
        live[slot] = (nxt, gen, stats)
        # Every round opens on a grand-tichu decision, so this cannot finish.
        pending[slot] = next(gen)
        nxt += 1

    for slot in range(max(1, min(parallel, len(jobs)))):
        launch(slot)

    while live:
        groups = defaultdict(list)
        for slot, decision in pending.items():
            groups[(decision.kind,
                    decision.seat in jobs[live[slot][0]][1])].append(slot)

        choices: dict[int, object] = {}
        for (kind, is_a), slots in groups.items():
            answers = sides[is_a][kind]([pending[s] for s in slots])
            choices.update(zip(slots, answers))

        done = []
        for slot, (job, gen, stats) in live.items():
            try:
                pending[slot] = gen.send(choices[slot])
            except StopIteration as stop:
                done.append((slot, job, stats, *stop.value))

        for slot, job, stats, tichu, finish_order in done:
            del live[slot], pending[slot]
            yield job, tichu, finish_order, _final_stats(tichu, finish_order, stats)
            launch(slot)


def duel(agent_a, agent_b, n_games: int = 50, seed: int = 0,
         labels: tuple[str, str] = ("model", "rule"),
         parallel: int = PARALLEL_ROUNDS) -> dict:
    """Play *n_games* deals twice each, with the teams swapped the second time.

    Swapping removes the deal bias: over one deal a policy can win purely on
    cards, over the same deal from both sides it cannot.  Record is from *a*'s
    point of view.  Each side is an :class:`Agent`, or a bare play actor.

    The rounds are not played one after another: *parallel* of them are kept in
    flight and advanced in lockstep so that every model call is a batch (see
    :func:`_play_rounds`).  The result does not depend on it — the policies are
    greedy and the rounds are independent — but the wall clock does, by more than
    an order of magnitude on an accelerator.  ``parallel=1`` is the old
    round-at-a-time behaviour.
    """
    a, b = labels
    # Zeroed here rather than at construction so that a caller evaluating every
    # N training steps (rl.bc) reads this match and not everything since load.
    probes = {name: _probe_of(agent)
              for name, agent in zip(labels, (agent_a, agent_b))}
    for probe in probes.values():
        if probe is not None:
            probe.reset()
    agg = {a: Counter(), b: Counter()}
    points = {a: 0, b: 0}
    doubles = {a: 0, b: 0}
    wins = losses = ties = 0

    # Both seatings of every deal, deal-major, so job index // 2 is its deal.
    jobs = [(seed + game, a_seats)
            for game in range(n_games) for a_seats in ((0, 2), (1, 3))]
    sides = {True: _side_policies(agent_a), False: _side_policies(agent_b)}
    deal_margin = [0] * n_games
    # The batched driver takes forced moves itself, so the probe cannot see them
    # the way model_actor does; they arrive in the per-seat statistics instead.
    forced = {a: 0, b: 0}

    for job, tichu, finish_order, stats in _play_rounds(sides, jobs, parallel):
        a_seats = jobs[job][1]
        b_seats = [p for p in range(4) if p not in a_seats]
        team02, team13 = score(tichu, finish_order)
        a_pts, b_pts = (team02, team13) if a_seats == (0, 2) else (team13, team02)

        points[a] += a_pts
        points[b] += b_pts
        deal_margin[job // 2] += a_pts - b_pts
        parity = _double_victory(finish_order)
        if parity is not None:
            doubles[a if parity == a_seats[0] % 2 else b] += 1
        wins += a_pts > b_pts
        losses += a_pts < b_pts
        ties += a_pts == b_pts

        _fold(agg[a], stats, a_seats)
        _fold(agg[b], stats, b_seats)
        forced[a] += sum(stats[p]["forced"] for p in a_seats)
        forced[b] += sum(stats[p]["forced"] for p in b_seats)

    # One paired margin per deal, averaged over the two seatings.  The deal is
    # the unit of randomness, and swapping the teams cancels its luck inside the
    # pair — so the spread of *these* is the error bar on the headline number,
    # and it is several times tighter than the spread of the raw round scores.
    margins = [m / 2 for m in deal_margin]
    for name, probe in probes.items():
        if probe is not None:
            probe.forced(forced[name])

    rounds = 2 * n_games
    return {
        "rounds": rounds,
        "labels": labels,
        "points_per_round": {name: points[name] / rounds for name in labels},
        "margin": float(np.mean(margins)) if margins else 0.0,
        "margin_stderr": (float(np.std(margins, ddof=1) / math.sqrt(len(margins)))
                          if len(margins) > 1 else float("nan")),
        "wins": wins, "losses": losses, "ties": ties,
        "double_victories": doubles,
        "diagnostics": {name: dict(counts) for name, counts in agg.items()},
        # None for a side that is a built-in actor: nothing to probe.
        "rl": {name: (probe.summary() if probe is not None else None)
               for name, probe in probes.items()},
    }


def evaluate(model, n_games: int = 50, seed: int = 0, opponent: str = "rule") -> dict:
    """The trained model in one team, a built-in actor in the other."""
    return duel(model_actor(model), BUILTIN_ACTORS[opponent], n_games, seed,
                labels=("model", opponent))


def compare(model_a, model_b, n_games: int = 50, seed: int = 0,
            labels: tuple[str, str] = ("A", "B")) -> dict:
    """Two trained models head to head, same deals, both sides each."""
    return duel(model_actor(model_a), model_actor(model_b), n_games, seed, labels)


# The probe's keys in reading order — the decision block, then the activation
# block, then the weights.  Anything a probe reports that is not named here
# (the per-sub-module weight norms, whose names come from the model) is printed
# after them, sorted.
RL_ROW_ORDER = (
    "decisions", "forced_frac", "legal_actions",
    "entropy", "entropy_norm", "eff_actions", "top1_prob",
    "logit_margin", "logit_std",
    "act_srank", "act_stable_rank", "act_dim", "srank_rows",
    "act_alive_frac", "act_pos_frac", "act_rms",
    "weight_l2", "weight_absmax",
)
RL_COUNT_KEYS = frozenset({"decisions", "act_srank", "act_dim", "srank_rows"})


def _rl_cell(stats: dict | None, key: str) -> str:
    """One column: a count, a rounded float, or a dash for a side with no head."""
    if not stats or key not in stats:
        return f"{'-':>10}"
    fmt = ".0f" if key in RL_COUNT_KEYS else ".3f"
    return f"{stats[key]:>10{fmt}}"


def rl_report(result: dict) -> list[str]:
    """The probe block, or nothing at all when neither side is a model."""
    rl = result.get("rl") or {}
    a, b = result["labels"]
    ra, rb = rl.get(a), rl.get(b)
    if not ra and not rb:
        return []
    named = [key for key in RL_ROW_ORDER if key in (ra or {}) or key in (rb or {})]
    extra = sorted((set(ra or {}) | set(rb or {})) - set(RL_ROW_ORDER))
    lines = ["", f"  {'rl diagnostics':<20}{a:>10}{b:>10}"]
    lines += [f"  {key:<20}{_rl_cell(ra, key)}{_rl_cell(rb, key)}"
              for key in named + extra]
    lines.append("  (over the play head's own decisions; forced turns excluded)")
    return lines


def report(result: dict) -> str:
    rounds = result["rounds"]
    a, b = result["labels"]
    pts = result["points_per_round"]
    lines = [
        f"{rounds} rounds ({rounds // 2} deals, each played from both sides)",
        f"  points/round   {a} {pts[a]:7.1f}   {b} {pts[b]:7.1f}",
        # +- one standard error over the paired per-deal margins.  Printed on
        # the same line as the margin because the margin is meaningless without
        # it: 500 deals still only pins this down to a couple of points.
        f"  margin         {result['margin']:+7.1f} +- {result['margin_stderr']:.1f}"
        f"  ({result['margin'] / max(result['margin_stderr'], 1e-9):+.1f} s.e.)",
        f"  {a} record     {result['wins']}W / {result['losses']}L / {result['ties']}T",
        f"  double wins    {a} {result['double_victories'][a]}   "
        f"{b} {result['double_victories'][b]}",
        "",
        f"  {'':<20}{a:>10}{b:>10}",
    ]
    da, db = result["diagnostics"][a], result["diagnostics"][b]
    for key in sorted(set(da) | set(db)):
        lines.append(f"  {key:<20}{da.get(key, 0) / rounds:>10.2f}{db.get(key, 0) / rounds:>10.2f}")
    lines.append("  (per round, summed over the team's two seats)")
    lines += rl_report(result)
    return "\n".join(lines)


def build_model(model_type: ModelType | None = None) -> ScorerStack:
    """The play head bc.py trains — the checkpoint is a bare state_dict.

    A thin alias for :func:`~tichubot.rl.models.model_type.build` kept because
    half the repo calls it by this name.  The widths are no longer here: they
    live in ``action_scoring.LAYOUTS``, keyed by the shape, so there is one place
    a layout is written down and it is the file that implements it.
    """
    return model_type_build(model_type or bundle()["play"])


# Checked in this order, each the vendor's own runtime: an Intel Arc through
# torch.xpu, then CUDA, then a TPU through torch_xla.  Not written down anywhere
# as a constant device, because the same command has to run on any of the boxes.
ACCELERATORS = ("xpu", "cuda")


def resolve_device(name: str = "auto") -> str:
    """Where the models run: *name* as given, or the best device this box has.

    Asked at load time rather than decided once and stored — ``torch.xpu`` only
    exists on a torch built with it, hence the getattr, and whether a card is
    reachable is a property of the machine, not of the checkpoint.  A named
    device is handed back untouched: ``--device cuda`` where there is no CUDA
    should raise at the first ``.to()`` rather than quietly falling back to the
    CPU, which is the same run two orders of magnitude slower.
    """
    if name and name != "auto":
        return name
    for backend in ACCELERATORS:
        module = getattr(torch, backend, None)
        if module is not None and module.is_available():
            return backend
    # Last, and by import rather than attribute: torch_xla is a separate package
    # and a wheel without it has to behave exactly as it did.
    return "xla" if xla_available() else "cpu"


# *device* None leaves the model where it was built, on the CPU.  That is the
# default because ``rl.ppo`` loads its heads through here and places them
# itself — its rollout workers run on the CPU on purpose (see ``rl.ppo.pool``),
# and one XPU context per worker process is not what any of them want.
# Everything on this module's own path passes one.
load_head = checkpoints.load_head


def load_model(path: str, device: str | None = None) -> ScorerStack:
    return load_head(detect_type("play", path).build, path, device)


def _label_for(spec: str, path: str) -> str:
    """The spec as typed when that is a registry name, else the file's stem."""
    return spec if spec in checkpoints.registry() else Path(path).stem


# ------------------------------------------------------- naming a checkpoint

# ``checkpoint_path``/``_on_disk``/``run_bases``/``latest_run``/``resolve_run``/
# ``aux_specs`` live in checkpoints.py now — the spec-to-path resolution rl.ppo
# needs too — and are re-exported here under their original names.
checkpoint_path = checkpoints.checkpoint_path
_on_disk = checkpoints._on_disk
run_bases = checkpoints.run_bases
_run_number = checkpoints._run_number
latest_run = checkpoints.latest_run
resolve_run = checkpoints.resolve_run


def aux_specs(play_spec: str) -> dict[str, str]:
    """The schupf/tichu/grand specs that come with a play policy.

    A run's own heads when it saved them, a built-in baseline's when the play
    side is one, and the supervised heads otherwise — falling back to ``rule``
    for anything that is not on disk, which is what keeps a fresh clone with no
    checkpoints able to run the harness.
    """
    return checkpoints.aux_specs(base_spec(play_spec), BUILTIN_ACTORS)


def base_spec(spec: str) -> str:
    """*spec* without the ``mcts:`` prefix: the run its heads come from."""
    return spec[len(MCTS_PREFIX):] if spec.startswith(MCTS_PREFIX) else spec


# ---------------------------------------------------------------- resolution

def resolve_actor(spec: str, device: str = "auto", probe_rows: int = PROBE_ROWS,
                  mcts: dict | None = None):
    """(actor, label) for a built-in actor, a run, a registry name or a path.

    The label is the spec as typed when that is already a name and the run's
    stem when it is a run, so the report columns read ``iql``, ``rule`` and
    ``ppo_400`` rather than a loss-suffixed filename.  *device* goes through
    :func:`resolve_device`, so the default is the accelerator; the wrappers in
    ``model_actor`` and friends then follow the weights.  A model side carries a
    :class:`PolicyProbe` sized by *probe_rows*; a built-in actor has nothing to
    probe and its report columns come out as dashes.

    ``mcts:<run>`` is that run with a search on top, configured by *mcts* (the
    fields of :class:`~tichubot.mcts.agent.SearchConfig`, as the ``mcts``
    block of ``simulate.yaml`` gives them) -- including the perfect-information
    critic it truncates with, which ``truncate_min_steps`` turns on and
    ``critic_run`` points somewhere other than the heads' own run.  It carries
    no probe either: the search makes thousands of forward passes per decision
    and the statistics are about the ones a *policy* makes, so it reports
    :meth:`summary` instead.
    """
    if spec in BUILTIN_ACTORS:
        return BUILTIN_ACTORS[spec], spec
    if spec.startswith(MCTS_PREFIX):
        # Imported here and not at module scope because the import goes the
        # other way at load time: mcts -> env.env -> this module.  Same reason
        # and same shape as _batching above.
        from tichubot.mcts.agent import (
            MctsActor, SearchConfig, load_critic, load_heads)
        run = base_spec(spec)
        dev = resolve_device(device)
        heads = load_heads(run, dev)
        cfg = SearchConfig(**(mcts or {}))
        # Loaded only when the search will actually truncate with it, so the
        # common case still reads four files and not five.
        critic = (load_critic(cfg.critic_run or run, dev)
                  if cfg.truncate_min_steps else None)
        return MctsActor(heads, cfg, critic=critic), spec
    dev = resolve_device(device)
    run = resolve_run(spec)
    path = checkpoint_path(f"{run}_play") if run is not None else checkpoint_path(spec)
    model = load_model(path, dev)
    actor = model_actor(model, probe_for(model, probe_rows))
    return actor, run if run is not None else _label_for(spec, path)


def resolve_schupf(spec: str, device: str = "auto"):
    """(schupf policy, label) — a built-in baseline or a trained Schupfer."""
    if spec in BUILTIN_SCHUPFERS:
        return BUILTIN_SCHUPFERS[spec], spec
    path = checkpoint_path(spec)
    model = load_head(detect_type("schupf", path).build, path, resolve_device(device))
    return model_schupfer(model), _label_for(spec, path)


def resolve_caller(spec: str, grand: bool, threshold: float, device: str = "auto"):
    """(call policy, label) — a built-in baseline or a trained caller head.

    *grand* picks both the class and the encoding: the grand tichu is decided
    before the round, on the eight-card hand.
    """
    if spec in BUILTIN_CALLERS:
        return BUILTIN_CALLERS[spec], spec
    path = checkpoint_path(spec)
    model = load_head(detect_type("grand" if grand else "tichu", path).build, path,
                      resolve_device(device))
    return model_caller(model, threshold, pre_round=grand), _label_for(spec, path)


# ------------------------------------------------------------- command line

def checkpoint_listing() -> str:
    """Everything on disk, and what a bare run prefix picks out of it.

    ``checkpoints.table`` only lists the names models.py hands out; the folder
    is usually fuller than that, and all of it is nameable.
    """
    directory = checkpoints.checkpoint_dir()
    files = sorted(path.stem for path in directory.glob("*.pt"))
    lines = [f"{directory}: {len(files)} checkpoints, each usable by stem:"]
    lines += textwrap.wrap(", ".join(files) or "none",
                           width=78, initial_indent="  ", subsequent_indent="  ")
    bases = run_bases()
    if bases:
        lines.append("\nruns (naming one fields all of its heads):")
        lines += textwrap.wrap(", ".join(bases), width=78,
                               initial_indent="  ", subsequent_indent="  ")
        for prefix in sorted({base.rsplit("_", 1)[0] for base in bases
                              if _run_number(base) >= 0}):
            lines.append(f"  {prefix}  ->  {latest_run(prefix)}   (the latest)")
    return "\n".join(lines)


def build_side(args, side: str, play_spec: str) -> tuple[Agent, str, dict]:
    """One side's :class:`Agent`, its label, and the four specs it ended up with.

    The unset ``--schupf-<side>`` / ``--tichu-<side>`` / ``--grand-<side>`` come
    from the play policy (:func:`aux_specs`); the specs are handed back so the
    run can say which heads it actually fielded.
    """
    device = getattr(args, "device", "auto")
    play, label = resolve_actor(play_spec, device,
                                getattr(args, "probe_rows", PROBE_ROWS),
                                getattr(args, "mcts", None))
    defaults = aux_specs(play_spec)
    picked = {kind: getattr(args, f"{kind}_{side}") or defaults[kind]
              for kind in AUX_KINDS}
    schupf, _ = resolve_schupf(picked["schupf"], device)
    tichu, _ = resolve_caller(picked["tichu"], False, args.call_threshold, device)
    grand, _ = resolve_caller(picked["grand"], True, args.call_threshold, device)
    return (Agent(play=play, schupf=schupf, tichu=tichu, grand=grand),
            label, {"play": label} | picked)


CONFIG_PATH = Path(__file__).with_name("simulate.yaml")


def load_config(path: Path = CONFIG_PATH) -> SimpleNamespace:
    """The match's settings, read from :data:`CONFIG_PATH` in place of CLI flags."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    if not 0.0 < raw["call_threshold"] < 1.0:
        raise ValueError(f"{path}: call_threshold must be strictly between 0 and 1")
    return SimpleNamespace(**raw)


def main():
    args = load_config()

    if args.list:
        print(f"built-in actors:    {', '.join(sorted(BUILTIN_ACTORS))}")
        print(f"search:             {MCTS_PREFIX}<run>, e.g. {MCTS_PREFIX}ppo")
        print(f"built-in schupfers: {', '.join(sorted(BUILTIN_SCHUPFERS))}")
        print(f"built-in callers:   {', '.join(sorted(BUILTIN_CALLERS))} "
              f"(neither announces)\n")
        print(checkpoints.table())
        print()
        print(checkpoint_listing())
        return

    try:
        agent_a, label_a, specs_a = build_side(args, "a", args.a)
        agent_b, label_b, specs_b = build_side(args, "b", args.b)
    except ValueError as err:  # a name that is in neither table
        raise SystemExit(str(err))
    if label_a == label_b:
        # duel keys its tallies by label, so the two sides need distinct names.
        label_a, label_b = f"{label_a}-A", f"{label_b}-B"
    # Most of a side is now picked rather than typed, so say what it came out as.
    print(f"device: {resolve_device(args.device)}")
    for side, specs in (("A", specs_a), ("B", specs_b)):
        print(f"side {side}: " + "  ".join(f"{kind} {specs[kind]}"
                                           for kind in ("play",) + AUX_KINDS))
    print()
    print(report(duel(agent_a, agent_b, n_games=args.games, seed=args.seed,
                      labels=(label_a, label_b), parallel=args.parallel)))
    for label, agent in ((label_a, agent_a), (label_b, agent_b)):
        summary = getattr(agent.play, "summary", None)
        if summary is not None:
            print()
            print(f"  {label} search")
            for key, value in summary().items():
                print(f"  {key:<20}{value:>10.3f}")


if __name__ == "__main__":
    main()
