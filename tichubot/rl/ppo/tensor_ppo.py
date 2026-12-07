"""The update's half of the on-device path: rewards, GAE, and the record stream.

Phase 6 of the roadmap, everything between the rollout and ``update_head``.  The
Python path builds its advantage stream out of ``dict`` lookups keyed by
``(round, seat)`` and a per-episode Python loop over ~130 000 recorded steps;
here the same arithmetic is a handful of batched ops and one reverse scan of
``T`` steps over the padded ``[B, 4, T]`` block :mod:`tensor_env` already wrote.

Three things fall out of the padded layout for free:

* **The episode grouping.**  ``(round, seat)`` *is* the first two axes, so the
  ``defaultdict`` that the reference builds to find one seat's decisions is a
  slice, and the reverse scan runs over every episode of every round at once.
* **The terminal step.**  ``t == n_steps - 1`` selects it, which is what puts the
  terminal reward at the right place without a per-episode ``reversed(range(...))``.
* **The stream order.**  Flattening the valid slots row-major gives the records
  in ``(round, seat, step)`` order, which is the canonical order the Python path
  is sorted into as well — so the two paths hand the update the same stream, and
  a differential training run compares like with like.

The candidate blocks stay **packed** through the update, as the roadmap asks:
``cand_off``/``cand_len`` index the flat ``cand_tids``, a minibatch gathers its
own rows out of it by arithmetic, and
:func:`~tichubot.actions.tensor_encode.action_features` regenerates the 90-dim
vectors from the ids and the hand — which the trace carries in its own right, as
``view``.  At minibatch 4096 that is ~52 MB of candidate features per pass, and
the update sees each record ``--epochs`` times.

The states
----------
The driver records a *position* per decision, not an encoding of one, so the
two the update reads are built here — once, over the whole iteration, by the
run's :mod:`~tichubot.env.formats` format.  That is also the order this file
runs in: compact the trace, encode it, score both critics over the ``[N]``
stream, and only then scatter the values back into ``[B, 4, T]`` for the reverse
scan, which is the one thing that still wants the padded block.

Precision
---------
Nothing here reads the log-probability the actor recorded.  ``update_head``
rescores the whole stream under the frozen weights at the top of the update and
uses *that* as PPO's denominator, so a ratio of exactly 1 at the first minibatch
no longer depends on the rollout and the update agreeing to the last bit — which
they cannot, since one scores a padded softmax over ``[R, K]`` and the other a
packed one over the same terms in a different order.  The recorded value stays
as a diagnostic: ``logp_drift`` in the per-head stats is the mean absolute gap
between the two, and it is the number that would grow if a future dtype policy
ever put the two halves on genuinely different footing.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch import Tensor

from tichubot.actions.tensor_encode import action_features
from tichubot.game.tensor_engine import N_SEATS, BatchState, arange
from tichubot.env.env import KINDS, REWARD_SCALE
from tichubot.env.formats import Trace, get_format
from tichubot.env.tensor_env import (
    GRAND,
    PLAY,
    SCHUPF,
    TICHU,
    TRACE_FIELDS,
    Rollout,
    Wave,
)
from tichubot.rl.models.schupfen import SCHUPF_FEATURE_IDX
from tichubot.tpu import compiles_per_shape, mark_step

__all__ = [
    "KIND_CODE", "terminal_rewards", "replay_baseline", "state_values",
    "padded", "advantages", "explained_variance", "cat_rollouts", "Records",
    "valid_rows", "pad_rows", "trace_of", "compact", "TensorStream",
    "CAND_PAD", "PACK_PAD", "RECORD_PAD", "STEP_PAD", "round_up",
]

# ---------------------------------------------------------------- static shapes
#
# A TPU compiles a fresh program for every tensor shape it meets, and four sizes
# here move every iteration: the padded block's step axis ``T``, the record
# stream ``N``, the packed candidate table ``C``, and a play minibatch's own
# packed total.  Each is rounded up to a granularity below, which trades a few
# per cent of wasted rows for a handful of compiled programs instead of one per
# iteration (or, for the last of them, one per *minibatch*).
#
# None of this fires off a device that compiles per shape: every function that
# rounds takes a ``static`` argument defaulting to
# :func:`~tichubot.tpu.compiles_per_shape`, so a CUDA or CPU run is byte for
# byte what it was.  The tests pass it explicitly.

#: ``T``, the ``[B, 4, T]`` block's step axis.  Small, because the reverse GAE
#: scan is a Python loop of exactly this length.
STEP_PAD = 8

#: ``N``, the record stream.  The rows this invents repeat the last real record
#: and are marked ``kind = -1``, which every ``Records.rows_of`` already filters.
RECORD_PAD = 8192

#: ``C``, the packed candidate table.  Padded with -1, which is the id the
#: rollout's own padded candidates already carry.
CAND_PAD = 65536

#: One play minibatch's packed candidate total.  At ``--minibatch 4096`` and a
#: mean of ~6 legal moves this is two or three distinct widths for a whole run.
PACK_PAD = 2048


def round_up(n: int, step: int, cap: int | None = None) -> int:
    """*n* up to the next multiple of *step*, never past *cap*."""
    if step <= 1:
        return n
    out = -(-int(n) // step) * step
    return out if cap is None else min(out, cap)

# ``env.KINDS`` as the int8 codes the recorder writes.
KIND_CODE = {"grand": GRAND, "schupf": SCHUPF, "tichu": TICHU, "play": PLAY}
assert tuple(KIND_CODE) == KINDS


# --------------------------------------------------------------- the reward

def terminal_rewards(state: BatchState) -> Tensor:
    """``[B, 4]`` float32: ``sign * (p02 - p13) / 800``, one per seat-episode.

    :func:`env.terminal_rewards`'s dict, as a column.  The scale is
    ``data/preprocess.py``'s, unchanged, so a PPO critic and an IQL critic are
    still talking about the same numbers.
    """
    points = state.score().to(torch.float32)
    diff = (points[:, 0] - points[:, 1]) / REWARD_SCALE
    sign = torch.tensor([1.0, -1.0, 1.0, -1.0], device=state.device)
    return diff.unsqueeze(1) * sign


def replay_baseline(seeds: Tensor, rewards: Tensor) -> Tensor:
    """``[R, 4]``: the mean outcome of each deal's *other* replays, 0 without any.

    The control variate :func:`env.replay_baseline` builds by hand, as a
    segment sum: rounds sharing a seed are one segment, and a round's own reward
    is subtracted back out so its baseline genuinely leaves it out — which is
    what keeps the gradient unbiased.  Deals played once get a zero row, which is
    what makes ``--replays 1`` a no-op here too.
    """
    _, index = torch.unique(seeds, return_inverse=True)
    groups = int(index.max()) + 1 if index.numel() else 0
    total = rewards.new_zeros((groups, N_SEATS)).index_add_(0, index, rewards)
    played = rewards.new_zeros(groups).index_add_(
        0, index, torch.ones_like(index, dtype=rewards.dtype))

    count = played[index].unsqueeze(1)
    loo = (total[index] - rewards) / (count - 1).clamp(min=1.0)
    return torch.where(count > 1, loo, torch.zeros_like(loo))


# ------------------------------------------------------- values and advantage

@torch.no_grad()
def state_values(critic, states: Tensor, batch: int = 4096) -> Tensor:
    """``[N]``: V of every recorded state, in the packed stream's own order."""
    out = states.new_zeros(states.shape[0], dtype=torch.float32)
    for start in range(0, states.shape[0], batch):
        chunk = states[start : start + batch]
        out[start : start + chunk.shape[0]] = critic(chunk).to(out.dtype)
        # Off XLA this is a no-op; there it is what stops the whole scan over a
        # half-million states becoming one graph.
        mark_step()
    return out


def padded(values: Tensor, rows: Tensor, valid: Tensor) -> Tensor:
    """``[N]`` back into the ``[B, 4, T]`` block the reverse scan runs over.

    Zero in the padding is not a filler, it is load-bearing: the scan below
    reads ``values[t + 1]`` as the next state's value, and past a seat's last
    decision that *is* zero by definition — the terminal state has no value to
    query.
    """
    out = values.new_zeros(valid.numel())
    return out.index_copy_(0, rows, values).view_as(valid)


def advantages(roll: Rollout, reward: Tensor, values: Tensor,
               gamma: float = 1.0, lam: float = 0.8) -> tuple[Tensor, Tensor]:
    """GAE down every seat-episode at once -> ``(adv, ret)``, both ``[B, 4, T]``.

    :func:`env.advantages`, with the Python loop over ~130 000 steps replaced by
    ``T`` batched steps — the reverse scan the roadmap asks for.  The reward is
    terminal-only, so every ``delta`` but the last is ``gamma*V(s') - V(s)`` and
    the last one carries ``reward`` instead; ``t == n_steps - 1`` picks it out.

    *reward* is ``[B, 4]`` and is expected to have the replay baseline already
    subtracted, exactly as the reference subtracts it before it starts scanning,
    so the advantage and the value target it produces are centred on the same
    number.
    """
    valid = roll.valid
    steps = arange(valid.shape[2], valid.device)
    last = steps.view(1, 1, -1) == (roll.n_steps.unsqueeze(2).long() - 1)
    terminal = reward.unsqueeze(2) * last

    # V(s') is the next slot's value, which the padding makes 0 past the end.
    nxt = torch.cat([values[:, :, 1:], values.new_zeros(values.shape[:2] + (1,))], dim=2)
    delta = torch.where(valid, terminal + gamma * nxt - values,
                        torch.zeros_like(values))

    adv = torch.zeros_like(values)
    carry = values.new_zeros(values.shape[:2])
    for t in range(values.shape[2] - 1, -1, -1):
        # Zeroed rather than carried in a padding slot: a seat's scan has to
        # start at its own last decision, not at the block's last column.
        carry = torch.where(valid[:, :, t], delta[:, :, t] + gamma * lam * carry,
                            torch.zeros_like(carry))
        adv[:, :, t] = carry
    return adv, adv + values


def explained_variance(values: Tensor, roll: Rollout, reward: Tensor) -> float:
    """``1 - Var(R - V) / Var(R)`` over the recorded steps, against the MC return.

    Not against the lambda-return the critic helped build — see
    :func:`env.explained_variance` for why that number says nothing.

    Weighted rather than selected, which is what :func:`~tichubot.rl.ppo.ppo.
    update_critic` already does with its ``valid``.  ``x[valid]`` is a boolean
    mask, so its output size depends on the data and moves with the recorded
    step count: on a device that compiles per shape the two reductions below
    were a fresh program every iteration, and the two early returns were host
    reads taken to decide a branch.  This way every shape is the padded block's,
    which :func:`cat_rollouts` already buckets, and the only read left is the
    float this returns.

    The weight is not a detail.  ``values`` is zero in a padding slot, but *mc*
    is the terminal reward broadcast down the whole block and is not — so an
    unweighted variance would quietly fold the padding into both halves.
    """
    valid = roll.valid
    w = valid.to(values.dtype)
    n = w.sum().clamp(min=1.0)
    mc = reward.unsqueeze(2).expand_as(values)

    def spread(x: Tensor) -> Tensor:
        """Population variance of *x* over the rows *w* keeps."""
        mean = (x * w).sum() / n
        return ((x - mean) ** 2 * w).sum() / n

    var = spread(mc)
    # nan for an empty block or a constant return, as the selected form gave.
    # A `where` rather than two `if`s, so neither is a host read; the clamp is
    # what keeps the branch not taken from being a division by zero.
    out = torch.where(var > 0, 1.0 - spread(mc - values) / var.clamp(min=1e-12),
                      torch.full_like(var, float("nan")))
    return float(out)


# ------------------------------------------------------------ waves -> records

def cat_rollouts(rolls: list[Rollout], static: bool | None = None) -> Rollout:
    """Several waves as one ``[R, 4, T]`` block, trimmed to the steps in use.

    An iteration is collected in waves of ``--parallel`` rounds but updated as
    one stream, and the replay baseline in particular has to see every round of
    the iteration — a deal's replays can straddle a wave boundary.  The packed
    candidate table is concatenated too, with each wave's ``cand_off`` shifted by
    the length of everything before it.

    ``T`` comes down to the longest episode actually recorded rather than staying
    at ``steps_per_seat``: the ceiling is a generous one and the padded buffers
    are the largest thing an iteration holds.
    """
    width = max(int(r.n_steps.max()) for r in rolls)
    if static is None:
        static = compiles_per_shape(rolls[0].kind.device)
    if static:
        width = round_up(width, STEP_PAD, rolls[0].kind.shape[2])
    if len(rolls) == 1 and width == rolls[0].kind.shape[2]:
        return rolls[0]

    def cut(name):
        return torch.cat([getattr(r, name)[:, :, :width] for r in rolls])

    offsets, base = [], 0
    for r in rolls:
        offsets.append(base)
        base += r.cand_tids.numel()

    # Every [B, 4, T, ...] column the same way, so a field added to the trace
    # does not have to be added here too.
    special = ("cand_off", "cand_tids", "n_steps")
    out = {f.name: cut(f.name) for f in fields(Rollout) if f.name not in special}
    return Rollout(
        cand_off=torch.cat([r.cand_off[:, :, :width] + off
                            for r, off in zip(rolls, offsets)]),
        cand_tids=torch.cat([r.cand_tids for r in rolls]),
        n_steps=torch.cat([r.n_steps for r in rolls]),
        **out,
    )


@dataclass
class Records:
    """The valid decisions of one iteration, flattened to a stream.

    In ``(round, seat, step)`` order, which is what the row-major flatten of the
    padded block gives and what the Python path is sorted into — so the same
    record is at the same index on both paths, per kind and overall.
    """

    kind: Tensor        # [N] int8
    obs: Tensor         # [N, 245] the output format's seat state
    pstate: Tensor      # [N, 403] the output format's critic state
    #: [N, 56] the hand each decision was made on, straight off the trace.  The
    #: candidate features are regenerated from this and ``cand_tids``, so the
    #: stream does not have to know where a format put the hand — or whether it
    #: put one anywhere at all.
    hand: Tensor
    logp: Tensor        # [N]  as the actor recorded it; a diagnostic, not the ratio
    taken: Tensor       # [N] int32
    schupf: Tensor      # [N, 3] int16
    cand_off: Tensor    # [N] int32
    cand_len: Tensor    # [N] int32
    cand_tids: Tensor   # [C] int32
    adv: Tensor         # [N]  GAE under the imperfect critic — what the heads see
    ret: Tensor         # [N]  the lambda-return under the perfect critic, its target
    #: [N] the perfect critic's own output at this record, which is what the
    #: imperfect critic is fitted to: E[V1(s) | o] = E[R | o] with the return's
    #: residual noise conditioned away before critic2 ever sees it.
    v1: Tensor          # [N]
    #: [N] the centred terminal return of this record's seat-episode, the anchor
    #: ``--critic2-blend`` mixes into that target.
    mc: Tensor          # [N]
    round: Tensor       # [N] int32
    seat: Tensor        # [N] int8
    #: [N] int8: which pool member seats 1 and 3 were played by in this record's
    #: round.  All zero without ``--opponent-pool``, which is the one member a
    #: plain ``--snapshot-every`` run has, so nothing downstream needs to ask
    #: whether a pool is in play before reading it.
    opp: Tensor         # [N] int8

    def __len__(self) -> int:
        return int(self.kind.numel())

    def rows_of(self, kind: str) -> Tensor:
        """The stream positions one head's records sit at, in order."""
        return (self.kind == KIND_CODE[kind]).nonzero(as_tuple=True)[0]

    def order_of(self, kind: str) -> tuple[Tensor, int]:
        """``(every position, this head's first)`` and how many of them are its.

        The static-shape twin of :meth:`rows_of`, and the same row list: a
        *stable* argsort of the mask puts the matching positions at the front in
        ascending order, which is exactly what ``nonzero`` returns, and leaves
        the rest behind them.  So ``order[:n]`` is ``rows_of(kind)``, to the
        element -- what changes is only the shape it arrives in, which is the
        whole stream's and so already bucketed by ``RECORD_PAD``.

        That is the point.  ``nonzero`` has an output size that depends on the
        data, so a device that compiles per shape gets a new program for it and
        for everything that reads it, every head, every iteration.  Here the
        sort's input and output are both the padded stream's length and the only
        thing that moves is ``n``, which is a host integer.

        ``+ 0`` for the reason ``tensor_env._ask_opening`` gives: a stable
        argsort is XLA's two-output sort, and the ``index_select`` this feeds
        would be handed the pair.  The cast is because sorting a bool is not
        something every backend lowers.
        """
        match = self.kind == KIND_CODE[kind]
        order = torch.argsort((~match).to(torch.int8), stable=True) + 0
        return order, int(match.sum())

    def to(self, device) -> "Records":
        return Records(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})


def valid_rows(roll: Rollout) -> Tensor:
    """``[N]``: the flat positions of the recorded slots, in stream order."""
    return roll.valid.flatten().nonzero(as_tuple=True)[0]


def pad_rows(rows: Tensor, pad_to: int) -> tuple[Tensor, int]:
    """``(rows rounded up to a multiple of pad_to, how many are real)``.

    The tail repeats the **last real row**, which is what keeps ``N`` off a
    device that compiles per shape from being a new program every iteration.
    Repeating a real record rather than reaching for an empty slot is
    deliberate: a padding slot holds a zeroed position, and an output format
    asked to encode one could divide by a count that is not there.  The
    duplicate is harmless because nothing ever reads it -- :func:`compact`
    stamps ``kind = -1`` on the tail, which excludes it from every head's stream
    through :meth:`Records.rows_of`, and the critic is handed the same mask.
    """
    n = int(rows.numel())
    if pad_to <= 1 or not n:
        return rows, n
    want = round_up(n, pad_to)
    if want == n:
        return rows, n
    return torch.cat([rows, rows[-1:].expand(want - n)]), n


def trace_of(roll: Rollout, rows: Tensor) -> Trace:
    """Drop the padding off the trace: ``[B, 4, T, ...]`` -> ``[N, ...]``.

    In ``(round, seat, step)`` order, which the row-major flatten gives for
    free and which the Python path sorts itself into — so the same record is at
    the same index on both paths, and an episode is a contiguous run of the
    stream, which is what a format that reads a decision's history needs.
    """
    b, seats, t = roll.valid.shape

    def take(field):
        return field.reshape(b * seats * t, *field.shape[3:]).index_select(0, rows)

    where = arange(b * seats * t, rows.device).index_select(0, rows)
    return Trace(
        seat=(where // t % seats).to(torch.int8),
        round=(where // (seats * t)).to(torch.int32),
        step=(where % t).to(torch.int32),
        **{name: take(getattr(roll, name)) for name in TRACE_FIELDS})


def compact(roll: Rollout, trace: Trace, rows: Tensor, enc, adv: Tensor,
            ret: Tensor, assign: Tensor | None = None, v1: Tensor | None = None,
            mc: Tensor | None = None, n_real: int | None = None,
            cand_pad: int = 0) -> Records:
    """The rest of the stream, alongside the format's own two columns.

    *enc* is what the output format made of *trace*; everything else here is the
    padded block with its padding dropped by the same *rows*.

    *assign* is ``[B]``: the pool member each round was played against.  It rides
    into the stream as a per-record column so the update can stratify its
    minibatches by it — the round a record came from is already computed here, so
    labelling it costs one gather.

    *v1* and *mc* are ``[B, 4, T]`` alongside *adv*: the perfect critic's value at
    each record and that seat-episode's centred terminal return, which together
    make the imperfect critic's target.

    *n_real* is how many of *rows* are records rather than the tail
    :func:`pad_rows` invented; everything past it gets ``kind = -1`` and so is
    invisible to :meth:`Records.rows_of`.  *cand_pad* rounds the packed
    candidate table up the same way, with -1 -- the id the rollout's own padded
    candidates already carry, so nothing downstream learns a new case.
    """
    def take(field, tail=()):
        return field.reshape(-1, *tail).index_select(0, rows)

    opp = (torch.zeros_like(trace.round, dtype=torch.int8) if assign is None else
           assign.to(rows.device, torch.int8).index_select(0, trace.round.long()))
    kind = take(roll.kind)
    if n_real is not None and n_real < int(kind.numel()):
        real = arange(int(kind.numel()), kind.device) < n_real
        kind = torch.where(real, kind, kind.new_full((), -1))
    tids = roll.cand_tids
    if cand_pad > 1:
        want = round_up(int(tids.numel()), cand_pad)
        if want > int(tids.numel()):
            tids = torch.cat([tids, tids.new_full((want - int(tids.numel()),), -1)])
    return Records(
        kind=kind,
        obs=enc.state,
        pstate=enc.pstate,
        hand=trace.view,
        logp=take(roll.logp),
        taken=take(roll.taken),
        schupf=take(roll.schupf, (roll.schupf.shape[-1],)),
        cand_off=take(roll.cand_off),
        cand_len=take(roll.cand_len),
        cand_tids=tids,
        adv=take(adv),
        ret=take(ret),
        v1=take(v1) if v1 is not None else take(torch.zeros_like(adv)),
        mc=take(mc) if mc is not None else take(torch.zeros_like(adv)),
        round=trace.round,
        seat=trace.seat,
        opp=opp,
    )


# ------------------------------------------------------------------ the stream

class TensorStream:
    """One head's records, as ``index_select`` over the packed iteration.

    The tensor path's answer to ``ppo._pack``/``ppo._minibatch``: nothing is
    stacked, nothing crosses to the host, and a minibatch is two gathers and the
    same block arithmetic the packed BC loader uses.  What comes back is exactly
    what ``ppo._rescore`` wants, so both paths run the identical update.
    """

    def __init__(self, kind: str, records: Records, rows: Tensor | None = None,
                 static: bool | None = None):
        self.kind = kind
        self.records = records
        self.device = records.obs.device
        #: Whether a minibatch's packed candidate axis is rounded up to
        #: :data:`PACK_PAD`.  It has to be on a TPU: ``counts.sum()`` moves with
        #: every draw, so without it every single minibatch of every epoch is a
        #: program the compiler has never seen.
        self.static = (compiles_per_shape(self.device) if static is None
                       else bool(static))
        # On the static path the row list is held as the whole stream's order
        # plus a count, and :attr:`rows` is only cut out of it if something
        # actually asks -- which :meth:`pad_to` does not, and so nothing in the
        # update ever sees a tensor the size of this head's raw record count.
        self._order = self._rows = None
        if rows is not None:
            self._rows, held = rows, int(rows.numel())
        elif self.static:
            self._order, held = records.order_of(kind)
        else:
            self._rows = records.rows_of(kind)
            held = int(self._rows.numel())
        self._len = held
        #: How many of :attr:`rows` are records rather than tail :meth:`pad_to`
        #: repeated.  Everything until one does is all of them.
        self.n_real = held
        self._schupf_idx = (
            torch.as_tensor(SCHUPF_FEATURE_IDX, device=self.device, dtype=torch.long)
            if kind == "schupf" else None)

    @property
    def rows(self) -> Tensor:
        """``[n]`` the stream positions this head reads, padding included.

        Cut from :meth:`Records.order_of`'s order on the static path, and only
        when asked: the cut is the one op left that is shaped by the raw record
        count, and the update reaches :meth:`pad_to` before it reaches this.
        """
        if self._rows is None:
            self._rows = self._order[: self._len]
        return self._rows

    def __len__(self) -> int:
        return self._len

    def pad_to(self, n: int) -> "TensorStream":
        """This stream with its row list repeated out to *n*, and the tail marked.

        The row list is what every column here gathers by, so padding *it* is
        what makes those gathers -- and so the prescore buffer, the advantage
        column and the ``randperm`` an epoch draws -- a shape the compiler has
        seen before.  See ``ppo._bucket`` for the size and why it is rounded up
        rather than down: up costs a few per cent of wasted forwards, down would
        cost records.

        The tail repeats the **last real row**, exactly as :func:`pad_rows` does
        for the iteration's whole stream, so every column it produces is a
        well-formed record rather than an empty slot an output format could
        divide by.  It is a duplicate, which is why :attr:`weight` exists: the
        update multiplies it out of the loss and the advantage statistics, so
        nothing here is counted twice.

        Off the order it is a clamp rather than a concatenation, and that is the
        whole reason :meth:`Records.order_of` exists: ``arange(n)`` capped at the
        last real position gathers the prefix and then repeats its final element,
        which is the same row list a concatenation builds -- but the gather reads
        a tensor the padded stream's size and writes one the bucket's, so no
        shape here moves with the record count.  Repeating the last *matching*
        row also matters for its own sake: the order's tail is other heads'
        records, and a tichu row in a play stream carries ``cand_len`` 0, which
        would hand ``segment_logsumexp`` an empty segment.
        """
        held = len(self)
        if n <= held or not held:
            return self
        if self._order is not None:
            take = arange(n, self.device).clamp(max=held - 1)
            rows = self._order.index_select(0, take)
        else:
            rows = torch.cat([self.rows, self.rows[-1:].expand(n - held)])
        out = TensorStream(self.kind, self.records, rows, self.static)
        out.n_real = held
        return out

    @property
    def weight(self) -> Tensor | None:
        """``[n]`` 1.0 for a real row and 0.0 for one :meth:`pad_to` invented.

        None when nothing was invented, which is every run off a device that
        compiles per shape -- and is what keeps those bit-identical, since the
        update's weighted means fall back to plain ones on it.
        """
        held = len(self)
        if self.n_real >= held:
            return None
        return (arange(held, self.device) < self.n_real).to(self.records.adv.dtype)

    @property
    def advantages(self) -> Tensor:
        return self.records.adv.index_select(0, self.rows)

    @property
    def logp_rollout(self) -> Tensor:
        """What the actor recorded, for the ``logp_drift`` diagnostic only."""
        return self.records.logp.index_select(0, self.rows)

    @property
    def opp(self) -> Tensor:
        """``[n]`` int8: the pool member behind each of this head's records."""
        return self.records.opp.index_select(0, self.rows)

    def minibatch(self, sel: Tensor) -> tuple[Tensor, dict]:
        rec = self.records
        rows = self.rows.index_select(0, sel)
        obs = rec.obs.index_select(0, rows)

        if self.kind == "play":
            counts = rec.cand_len.index_select(0, rows).long()
            if self.static:
                return self._play_padded(obs, rows, counts)
            starts = counts.cumsum(0) - counts
            seg = torch.repeat_interleave(
                arange(rows.numel(), self.device), counts)
            # Each selected record contributes one contiguous block of the packed
            # table; `within` is a row's offset inside its own block, which added
            # to that block's start in ``cand_tids`` gives the id to gather.
            within = arange(seg.numel(), self.device) - starts[seg]
            tids = rec.cand_tids.index_select(
                0, rec.cand_off.index_select(0, rows).long()[seg] + within)
            hand = rec.hand.index_select(0, rows).index_select(0, seg)
            feats = action_features(hand, tids)
            return obs, {"cand_feats": feats, "seg": seg, "counts": counts,
                         "taken": rec.taken.index_select(0, rows).long()}

        if self.kind == "schupf":
            # The head reads 146 of the 245 dims the driver stored; that gather
            # is the whole difference between this layout and ``head_input``'s.
            return (obs.index_select(1, self._schupf_idx),
                    {"taken": rec.schupf.index_select(0, rows).long()})

        return obs, {"taken": rec.taken.index_select(0, rows).to(obs.dtype)}

    def _play_padded(self, obs: Tensor, rows: Tensor, counts: Tensor):
        """:meth:`minibatch`'s play branch at a bucketed packed width.

        The same trick the rollout's own padded tick uses -- see
        ``TensorDriver._region_play_cand``.  One **trailing sink state** is
        appended and given every invented candidate, so it centres among its own
        and no real block is touched; ``_rescore`` drops the block again before
        the surrogate ever sees it.  ``seg`` comes off a ``searchsorted`` rather
        than a ``repeat_interleave``, because the second has an output size that
        depends on its input's *values* and is exactly what is being avoided.

        The one host read is ``counts.sum()``, which picks the bucket.  It is a
        scalar, once per minibatch, against the several hundred the rollout's
        ``_Groups`` already makes per wave.
        """
        rec = self.records
        device = self.device
        total = int(counts.sum())
        # +1 so the sink block is never empty: an empty block's offset is the
        # start of whatever follows it, and there is nothing after the last one.
        width = round_up(total + 1, PACK_PAD)

        counts = torch.cat([counts, counts.new_full((1,), width - total)])
        obs = torch.cat([obs, obs[:1]])
        starts = counts.cumsum(0) - counts
        pos = arange(width, device)
        seg = torch.searchsorted(starts + counts, pos, right=True).clamp(
            max=counts.numel() - 1)
        within = pos - starts[seg]

        # The sink block's own offset is arbitrary; the clamp is what keeps the
        # gather it makes a read of the table rather than past the end of it.
        off = torch.cat([rec.cand_off.index_select(0, rows).long(),
                         torch.zeros(1, dtype=torch.long, device=device)])
        tids = rec.cand_tids.index_select(
            0, (off[seg] + within).clamp(max=rec.cand_tids.numel() - 1))
        hand = torch.cat([rec.hand.index_select(0, rows),
                          rec.hand[:1]]).index_select(0, seg)
        taken = torch.cat([rec.taken.index_select(0, rows).long(),
                           torch.zeros(1, dtype=torch.long, device=device)])
        return obs, {"cand_feats": action_features(hand, tids), "seg": seg,
                     "counts": counts, "taken": taken, "pad_blocks": 1}


# ------------------------------------------------------------------- a wave set

def iteration_records(waves: list[Wave], critic, critic2, seeds: Tensor, *,
                      gamma: float = 1.0, lam: float = 0.8,
                      replays: int = 1,
                      assign: Tensor | None = None,
                      fmt=None,
                      static: bool | None = None) -> tuple[Records, float, float]:
    """Everything one iteration's waves owe the update: the stream and both ``ev``.

    The order is the reference's, and it matters: the replay baseline is taken
    off the terminal reward *before* the scan, so the advantage and the value
    target it produces are centred on the same number.

    Two scans, and they are never mixed.  The perfect critic is both baseline and
    bootstrap in its own, which produces the lambda-return it is then fitted to;
    the imperfect critic is both in the policy's, which produces the advantage the
    four heads see.  A hybrid of the two would be silently biased.  *critic2*
    None leaves one scan, and the heads see the perfect critic's advantage.

    *assign* is the iteration's pool assignment, one member per round, in the
    same order as *seeds* — which is the order the waves were cut out of and so
    the order ``cat_rollouts`` puts them back in.

    *static* rounds the three iteration-sized axes up to the granularities at
    the top of this module; None asks the device.  See the note there.
    """
    if static is None:
        static = compiles_per_shape(waves[0].rollout.kind.device)
    roll = cat_rollouts([w.rollout for w in waves], static=static)
    reward = torch.cat([terminal_rewards(w.state) for w in waves])
    if replays > 1:
        reward = reward - replay_baseline(seeds.to(reward.device), reward)

    # The one place the output format runs: every round is over, the padding is
    # gone, and what is left is the whole iteration's decisions in episode order.
    # Both critics read what comes out of it, so nothing downstream of here — the
    # scan, the stream, the update — knows which format it is.
    rows, n_real = pad_rows(valid_rows(roll), RECORD_PAD if static else 0)
    trace = trace_of(roll, rows)
    enc = get_format(fmt).tensor(trace)

    valid = roll.valid
    values = padded(state_values(critic, enc.pstate), rows, valid)
    adv, ret = advantages(roll, reward, values, gamma, lam)
    ev2 = float("nan")
    if critic2 is not None:
        values2 = padded(state_values(critic2, enc.state), rows, valid)
        adv, _ = advantages(roll, reward, values2, gamma, lam)
        ev2 = explained_variance(values2, roll, reward)
    mc = reward.unsqueeze(2).expand_as(values)
    return (compact(roll, trace, rows, enc, adv, ret, assign, v1=values, mc=mc,
                    n_real=n_real, cand_pad=CAND_PAD if static else 0),
            explained_variance(values, roll, reward), ev2)
