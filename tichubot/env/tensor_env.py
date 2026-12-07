"""The batched round driver: ``round_generator`` as a phase register."""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, fields
from typing import Protocol, Sequence

import torch
from torch import Tensor

from tichubot.tpu import STATIC_SHAPE_DEVICES, compiles_per_shape, mark_step
from tichubot.actions.tensor_encode import action_features
from tichubot.actions.tensor_moves import (
    MAX_CANDIDATES,
    Candidates,
    DeviceTable,
    candidate_fields,
    enumerate_moves,
    get_device_table,
    materialise,
)
from tichubot.data.schema import ACTION_DIM, STATE_DIM
from tichubot.eval.simulate import STEP_CAP
from tichubot.game.tensor_engine import (
    N_CARDS,
    N_SEATS,
    BatchState,
    arange,
    deal_hands,
    deal_hands_device,
    hand_masks,
    hand_masks_device,
)
from tichubot.game.tensor_state import (
    encode_pre_round_state,
    encode_state,
)
from tichubot.rl.bc import segment_logsumexp, taken_offsets
from tichubot.env.env import KINDS
from tichubot.rl.models.model_type import Dtype, PrecisionOverflow
from tichubot.rl.ppo.probe import OFF as NO_PROBE
from tichubot.rl.models.schupfen import (
    N_SCHUPF_SLOTS,
    SCHUPF_FEATURE_IDX,
    schupf_choose,
    schupf_dist,
)

__all__ = [
    "PHASES",
    "GRAPH_DEVICES", "PAD_DEVICES",
    "PHASE_SKIP", "PHASE_TICHU", "PHASE_COLLECT", "PHASE_ENUMERATE",
    "PHASE_PLAY", "PHASE_OVER",
    "GRAND", "SCHUPF", "TICHU", "PLAY",
    "TensorActor", "HeadActor", "MixActor", "SplitActor",
    "Position", "position_of", "TRACE_FIELDS", "PlayContext",
    "Rollout", "RolloutOverflow", "TensorDriver",
    "Wave", "rollout", "finish_order",
]

#: Devices whose runtime can *capture* a region and replay it.  ``_backend``
#: returns None off these, which is what makes the padding below run eagerly.
GRAPH_DEVICES = ("cuda", "xpu")

#: Devices where the padding is legal at all.  Two more than can capture, and
#: for opposite reasons: XLA wants it *instead* of capture -- it compiles a fresh
#: program per shape, so a bucket ladder is the difference between one compile
#: per region and one per tick -- and the CPU takes it so the tests can check
#: that the padding is inert somewhere with no accelerator at all.
PAD_DEVICES = GRAPH_DEVICES + ("xla", "cpu")

PHASE_SKIP, PHASE_TICHU, PHASE_COLLECT, PHASE_ENUMERATE, PHASE_PLAY, PHASE_OVER = range(6)
PHASES = ("skip", "tichu", "collect", "enumerate", "play", "over")

GRAND, SCHUPF, TICHU, PLAY = range(4)
assert KINDS == ("grand", "schupf", "tichu", "play")

TICKS_PER_STEP = len(PHASES) - 1

# Decisions one seat can be asked in one round
STEPS_PER_SEAT = 48

# Candidates one round records across all four seats, summed over its decisions
CANDIDATES_PER_ROUND = 1024


# ------------------------------------------------------------------- actors

def _seg_argmax(scores: Tensor, seg: Tensor, counts: Tensor) -> Tensor:
    """``iql.seg_argmax`` without its sync: index of each block's top score"""
    if scores.device.type in STATIC_SHAPE_DEVICES:
        return _seg_argmax_sorted(scores, seg, counts)
    b = counts.numel()
    top = scores.new_full((b,), float("-inf")).scatter_reduce_(
        0, seg, scores, reduce="amax")
    is_max = scores == top[seg]
    rel = torch.arange(scores.numel(), device=scores.device) - taken_offsets(counts, 0)[seg]
    sentinel = rel.new_full(rel.shape, scores.numel())
    picked = rel.new_full((b,), scores.numel()).scatter_reduce_(
        0, seg, torch.where(is_max, rel, sentinel), reduce="amin")
    return torch.minimum(picked, (counts - 1).clamp(min=0).to(picked.dtype))


def _seg_argmax_sorted(scores: Tensor, seg: Tensor, counts: Tensor) -> Tensor:
    """:func:`_seg_argmax` from two stable sorts, with no ``scatter_reduce``.

    For XLA: on a TPU the scatter version returned 0 for every block (the int64
    ``amin``), so every PLAY took its first candidate.  Ties still go to the
    lowest index.
    """
    b, n = counts.numel(), scores.numel()
    if not n:
        return torch.zeros(b, dtype=torch.int64, device=scores.device)
    # ``+ 0``: a stable argsort is a two-output sort, and slicing it aborts libtpu.
    by_score = torch.argsort(scores, descending=True, stable=True) + 0
    order = by_score[torch.argsort(seg[by_score], stable=True) + 0]
    rows = seg.long().clamp(max=b)
    sizes = torch.zeros(b + 1, dtype=torch.int32, device=scores.device).index_add_(
        0, rows, torch.ones_like(rows, dtype=torch.int32))
    start = (sizes.cumsum(0, dtype=torch.int32) - sizes)[:b].long()
    picked = order[start.clamp(max=n - 1)] - start
    return torch.minimum(picked.clamp(min=0), (counts - 1).clamp(min=0).long())


class TensorActor(Protocol):
    """What the driver needs from a policy: four batched decisions
    """

    def grand(self, obs: Tensor, seat: Tensor) -> tuple[Tensor, Tensor]:
        """``[R, 245]`` -> ``([R] bool, [R] logp)``."""

    def schupf(self, obs: Tensor, seat: Tensor) -> tuple[Tensor, Tensor]:
        """``[R, 245]`` -> ``([R, 3] card indices, [R] logp)``."""

    def tichu(self, obs: Tensor, seat: Tensor) -> tuple[Tensor, Tensor]:
        """``[R, 245]`` -> ``([R] bool, [R] logp)``."""

    def play(self, obs: Tensor, cand: Tensor, seg: Tensor, counts: Tensor,
             seat: Tensor) -> tuple[Tensor, Tensor]:
        """``([R, 245], [N, 90], [N] int64, [R] int32)`` -> ``([R], [R])``.

        The candidates are **packed**: row *i* of *cand* belongs to state
        ``seg[i]``, state *r* owns ``counts[r]`` consecutive rows, and the
        returned index names a move inside its own block.
        """


class HeadActor:
    """:class:`~tichubot.rl.ppo.env.Heads` behind the batched interface"""

    def __init__(self, heads, *, greedy: bool = False):
        self.heads = heads
        self.greedy = greedy
        self.nets = dict(heads.modules())
        # The play head's two halves, called separately: the captured path runs
        # them as two regions with two ladders — see ``ScorerStack.encode_state``.
        self._play_state = heads.play.encode_state
        self._play_score = heads.play.score
        #: The float32 copy ``_check_precision`` measures against, built once and
        #: only when there is a question to answer.
        self._exact = None
        # One check per actor, so once per iteration: see `_check_precision`.
        # Two things move on a device that compiles per shape.  A float32 head
        # is no longer exempt -- there "float32" names the storage and not the
        # arithmetic, since torch_xla lowers a float32 matmul to a single
        # bfloat16 pass unless the run asked for better, which is the very
        # failure the check exists for (see ``tpu.set_matmul_precision``).  And
        # a check already passed is remembered on the head rather than forgotten
        # with the actor; :meth:`_remember` says why.
        exempt = (heads.play.model_type.dtype is Dtype.FP32
                  and not _autocasting(heads.play))
        if _static_shapes(heads.play):
            self._checked = bool(getattr(heads.play, "_precision_checked", False))
        else:
            self._checked = exempt

    #: Whether this actor takes its randomness from a buffer the caller draws.
    #: ``--graphs`` needs that: a replayed ``exponential_`` is a replayed *number*,
    #: so the draw has to stay outside the capture and be handed in.
    takes_noise = True

    #: One policy in every seat, so there is nothing to group by and no seat that
    #: belongs to someone else.  Spelled out rather than left to the driver's
    #: ``getattr`` defaults so that a caller assembling an actor — ``ppo``'s
    #: ``collect_tensor`` — can read the same two names off whichever it built.
    opponent_seats: tuple = ()

    @property
    def sides(self) -> tuple:
        return (self,)

    def _binary(self, head, obs: Tensor, noise: Tensor | None) -> tuple[Tensor, Tensor]:
        logits = head(obs).squeeze(-1)
        dist = torch.distributions.Bernoulli(logits=logits, validate_args=False)
        if self.greedy:
            taken = (logits > 0).to(logits.dtype)
        elif noise is None:
            taken = dist.sample()
        else:
            # ``u < sigmoid(logit)`` is the Bernoulli draw, written so the uniform
            # can be drawn anywhere — which for a captured region means outside it.
            taken = (noise < torch.sigmoid(logits)).to(logits.dtype)
        return taken.bool(), dist.log_prob(taken)

    @torch.no_grad()
    def grand(self, obs: Tensor, seat: Tensor,
              noise: Tensor | None = None) -> tuple[Tensor, Tensor]:
        return self._binary(self.nets["grand"], obs, noise)

    @torch.no_grad()
    def tichu(self, obs: Tensor, seat: Tensor,
              noise: Tensor | None = None) -> tuple[Tensor, Tensor]:
        return self._binary(self.nets["tichu"], obs, noise)

    @torch.no_grad()
    def schupf(self, obs: Tensor, seat: Tensor) -> tuple[Tensor, Tensor]:
        """The head reads 146 of the 245 dims; the gather is ``head_input``'s."""
        idx = torch.as_tensor(SCHUPF_FEATURE_IDX, device=obs.device, dtype=torch.long)
        gathered = obs.index_select(1, idx)
        logits = self.nets["schupf"](gathered)
        if self.greedy:
            # ``schupf_choose``'s own path: the three slots stay dependent, so
            # slot k still cannot take a card slots 0..k-1 already did.  Scoring
            # the result is a second call, because the greedy pick returns no
            # log-probability and the recording needs one.
            picks = schupf_choose(logits, gathered)
            return picks, schupf_dist(logits, gathered, picks)[1]
        picks, logp, _ = schupf_dist(logits, gathered)
        return picks, logp

    #: How far the cast policy may sit from the float32 one before the cast is
    #: refused: mean over states of the total-variation distance between the two
    #: distributions over that state's legal moves.  A fraction, and the fraction
    #: it is: how often the two disagree about what to do.
    #:
    #: Measured over one tick of 64 real states.  ``SCORER_V1`` — the only play
    #: head there is, and what every checkpoint holds — scores ~5% under bfloat16
    #: and 50% (all NaN) under float16.  The parameterisation that would pass,
    #: with bounded activations and centred logits, scored 0.19% and 0.023% when
    #: it was measured; it was never trained and is gone, and
    #: ``rl/models/action_scoring.py`` records what a ``SCORER_V2`` would have to
    #: rebuild.  A limit of 1% sits five times below the failure and five times
    #: above what a passing shape would score.
    #:
    #: Total variation rather than the two obvious alternatives, both of which
    #: were tried on those same weights.  Mean |dlogp| is not scale-free — it
    #: reads 1291 nats on the old head and 0.0038 on the new one, but the number
    #: it would have to be compared against grows with however sharp the policy
    #: has become, so no constant is right for both a warm start and iteration
    #: 500.  And the KL, which is the natural thing to reach for, reads *0.0078*
    #: on the old head: a policy that sharp is very nearly one-hot, so a cast
    #: that moves the mode still agrees with it almost everywhere it has any mass
    #: at all.  Neither would have caught the failure this exists for.
    POLICY_LIMIT = 0.01

    def _check_precision(self, obs, cand, seg, counts, logits: Tensor) -> None:
        """Once per actor, confirm the declared dtype reproduces the float32 policy.

        Two ways a half dtype ruins a play head, and the first is the one people
        expect:

        * **Range.**  float16 holds 65504, and the scorer of the parameterisation
          this network shipped in reached ~3e7, so it saturated to ``inf`` and
          then to ``NaN``.  That failure is invisible where it happens — a NaN
          makes every row of a segment miss its own maximum, ``_seg_argmax``
          falls through to its sentinel, and what surfaces a tick later is an
          out-of-bounds gather naming no dtype at all.
        * **Conditioning, which is the one that actually decides it.**  Those
          same logits carried a per-state common-mode offset with a standard
          deviation of ~4e4 — harmless in float32, because a segment softmax is
          shift-invariant and subtracts it — while the *within-block* structure
          the policy is made of is orders of magnitude smaller.  bfloat16 keeps 8
          mantissa bits, so at a magnitude of 1e5 its representable values are
          512 apart and that structure is quantised away.  It never overflowed
          and it was still wrong: a different greedy move on one decision in
          six, and a mean total-variation distance of ~5%.

        Both are properties of ``SCORER_V1``, which is the only play-head shape
        there is; ``rl/models/action_scoring.py`` records the measurements and
        what a ``SCORER_V2`` would have to change to survive a half dtype.  So
        this is the thing that actually refuses one — a comparison and not a
        sanity test, and the reason
        :data:`~tichubot.rl.models.model_type.SUPPORTED` can admit all three
        dtypes for every shape without that being a claim that all three work.

        The reference is a float32 *copy*.  It used to be the unwrapped module,
        which worked while the parameters stayed float32 and autocast only
        touched the forward; now that the dtype reaches the weights, the module
        itself is the half one and a copy is the only float32 left to compare
        against.  Built lazily and kept, so the cost is one deepcopy and one
        extra forward per actor — once per iteration, against hundreds of ticks.
        """
        if self._checked:
            return
        self._checked = True
        if self._exact is None:
            self._exact = self.heads.play.float32_shadow()
        # The shadow is only a float32 reference if it is actually computed in
        # float32, which under an open autocast region it would not be -- the
        # check would compare a half forward against a half forward and pass on
        # everything.  Same reason `tpu.set_matmul_precision` exists.
        with torch.no_grad(), torch.autocast(obs.device.type, enabled=False):
            exact = self._exact(obs, cand, seg)
        blocks = counts.numel()
        p = (exact - segment_logsumexp(exact, seg, blocks)[seg]).exp()
        q = (logits - segment_logsumexp(logits, seg, blocks)[seg]).exp()
        # A NaN block is a total disagreement, not an absent one; without this it
        # would leave the mean NaN and the comparison below false-y for the wrong
        # reason.
        gap = 0.5 * exact.new_zeros(blocks).index_add_(
            0, seg, (p - q).abs()).nan_to_num(nan=1.0)
        apart = float(gap.mean())
        finite = bool(torch.isfinite(logits).all())
        if finite and apart <= self.POLICY_LIMIT:
            self._remember()
            return
        drift = float((logits - exact)[torch.isfinite(logits - exact)]
                      .abs().mean()) if finite else float("nan")
        raise PrecisionOverflow(
            f"model type {self.heads.play.model_type} does not reproduce this "
            f"play head's policy: it and float32 disagree by {apart:.3%} in "
            f"total variation, against a limit of {self.POLICY_LIMIT:.3%}"
            + ("" if finite else ", and some logits are not finite") +
            f" (mean |dlogit| {drift:.4g}).  Computing a play head in half "
            "precision needs bounded activations and logits centred within each "
            "state, so that no per-state offset is left for an 8-bit mantissa to "
            "lose the policy under, and no implemented shape has both.  Run this "
            "on a float32 bundle -- --model v1 -- or add the shape that does.  "
            "See rl/models/action_scoring.py and rl/models/model_type.py")

    def _remember(self) -> None:
        """Record a passing check where running it again would cost a compile.

        Everywhere else this is per actor, and ``collect_tensor`` builds one an
        iteration, so it runs once an iteration -- one Python tick against
        several hundred, which is the price :meth:`_check_precision` calls
        cheap.  On a device that compiles per shape it is neither cheap nor one
        tick: :meth:`TensorDriver._precision_owed` sends that tick down the
        *eager* path, whose sizes are the exact group counts rather than a
        bucket, so the whole tick body is a program the compiler has never seen
        -- compiled again every iteration, into a cache that never stops
        growing and on a card with 16 GB to spend.  So there it is answered once
        for the run.  What it answers is a property of the parameterisation and
        of the silicon, and neither moves between iteration 1 and iteration 500.
        """
        if _static_shapes(self.heads.play):
            self.heads.play._precision_checked = True

    @torch.no_grad()
    def play(self, obs: Tensor, cand: Tensor, seg: Tensor, counts: Tensor,
             seat: Tensor, logits: Tensor | None = None,
             noise: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """``env.play_dist`` without the entropy, which no rollout needs.
        """
        if logits is None:
            logits = self.nets["play"](obs, cand, seg)
        self._check_precision(obs, cand, seg, counts, logits)
        return self.play_pick(logits, seg, counts, noise)

    @torch.no_grad()
    def play_state(self, obs: Tensor) -> Tensor:
        """``[R, 245] -> [R, E]``: the play head's per-*state* half."""
        return self._play_state(obs)

    @torch.no_grad()
    def play_logits(self, z_s: Tensor, cand: Tensor, seg: Tensor,
                    blocks: int) -> Tensor:
        """``[N, 90] -> [N]``: the per-*candidate* half, over an encoded ``z_s``.

        *blocks* is how many rows of *z_s* exist rather than how many hold a real
        state, because the captured path hands this a full-width buffer; the
        padded candidates ride a trailing state of their own and centre among
        themselves.
        """
        return self._play_score(z_s, cand, seg, blocks)

    @torch.no_grad()
    def play_pick(self, logits: Tensor, seg: Tensor, counts: Tensor,
                  noise: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Scores to ``(index within the block, log-probability)``."""
        logp_all = logits - segment_logsumexp(logits, seg, counts.numel())[seg]
        scores = logits
        if not self.greedy:
            # Gumbel-max, as ``play_dist`` draws it: argmax(logit + Gumbel) is an
            # exact categorical draw, and it is the one form of sampling that
            # works on the packed layout unchanged.  With *noise* the variates are
            # the caller's, drawn outside whatever region this is running in.
            scores = logits + (noise if noise is not None
                               else -torch.empty_like(logits).exponential_().log())
        taken = _seg_argmax(scores, seg, counts)
        # Clamped for the padded blocks only: an empty block's offset is the start
        # of whatever follows it, and the block that follows the last one is off
        # the end.  A real block has at least one candidate and is never clamped.
        return taken, logp_all[
            taken_offsets(counts, taken).clamp(max=logits.numel() - 1)]


class MixActor:
    """A learner and a pool of frozen opponents, behind the one actor interface.

    ``--opponent`` and ``--snapshot-every`` freeze a single policy into seats 1
    and 3; ``--opponent-pool`` freezes a *different* one there depending on which
    round is being played.  So which policy owns a row is no longer a property of
    the seat alone — it is the seat *and* the round — and :attr:`assign` is that
    second half, one pool member per round.  Side 0, the learner, is what every
    seat of every round falls back to.

    Nothing here is called during a wave.  The driver reads :attr:`sides`,
    :attr:`opponent_seats` and :attr:`assign`, groups its rows by which side owns
    them, and asks each policy only about its own — in the tick and in the opening
    alike; see :meth:`TensorDriver._ask` and :meth:`TensorDriver._ask_opening`.
    Running a frozen side over rows it does not own was, at ``--parallel 8192``
    and two sides, half of every head forward in the tick and about a third of the
    wave; a pool of four would have made that three quarters.
    """

    def __init__(self, learner: TensorActor, opponents: Sequence[TensorActor],
                 opponent_seats: Sequence[int] = (1, 3),
                 assign: Sequence[int] | None = None):
        self.learner = learner
        self.opponents = tuple(opponents)
        self.seats = tuple(opponent_seats)
        #: One pool member per round, or None for "every round on member 0".
        #: :meth:`TensorDriver.run` takes it per wave as well, which is what a
        #: caller splitting an iteration into waves actually wants; this is the
        #: default for the waves that are not given one.
        self.assign = assign

    @property
    def sides(self) -> tuple:
        """The policies, learner first — the order the driver groups rows in."""
        return (self.learner, *self.opponents)

    @property
    def opponent_seats(self) -> tuple:
        """Seats a pool member answers for; every other seat is the learner's."""
        return self.seats if self.opponents else ()

    @property
    def takes_noise(self) -> bool:
        return all(getattr(side, "takes_noise", False) for side in self.sides)


class SplitActor(MixActor):
    """A :class:`MixActor` holding one opponent, which is the pre-pool spelling.

    Kept because it is what a single frozen snapshot *is*, and because reading
    ``SplitActor(learner, snapshot)`` at the call site says more than a pool of
    one does.
    """

    def __init__(self, learner: TensorActor, opponent: TensorActor,
                 opponent_seats: Sequence[int] = (1, 3)):
        super().__init__(learner, (opponent,), opponent_seats)

    @property
    def opponent(self) -> TensorActor:
        return self.opponents[0]


# ------------------------------------------------------------ the tick's fields

#: What a tick reads off its gathered copy of the state: the two encoders, the
#: tichu head's eligibility test and the play block's hand plane.  The other
#: eight fields — ``won`` and ``trick_cards`` among them, both card planes — are
#: whole-batch business and are never looked at through :meth:`BatchState.select`,
#: so the gather skips them.  Anything added to the tick that needs one has to
#: come here first, and will say so by failing on an empty tensor.
_TICK_FIELDS = (
    "hands", "played", "schupfs", "wish", "grand_calls", "tichu_calls",
    "trick_type", "trick_rank", "trick_len", "trick_owner",
)

# ----------------------------------------------------------------- recording

class RolloutOverflow(RuntimeError):
    """A wave wrote past a preallocated buffer, under ``overflow="raise"``.

    A *decision* is never truncated, for the reason Phase 3 raises on candidate
    overflow: a dropped decision is a hole in one seat's episode that GAE would
    silently close up, and nothing downstream would report it.  What the default
    ``overflow="drop"`` does instead is throw away the whole seat-episode that
    overflowed, which leaves no hole to close up and is counted on the
    :class:`Wave`; ``"raise"`` is for tests and for runs that would rather stop.
    """


#: The trace columns: what a recorded decision keeps of the position it was made
#: at.  Named exactly as :class:`~tichubot.env.formats.Trace` names them, since
#: the packed stream is these same columns with the padding dropped.
TRACE_FIELDS = ("hands", "view", "played", "schupfs", "wish", "grand_calls",
                "tichu_calls", "trick_type", "trick_rank", "trick_len",
                "trick_owner")


@dataclass
class Position:
    """One tick's positions: the trace columns for ``R`` rows, aligned.

    What the recorder is handed in place of the two encoded vectors it used to
    be handed.  Everything here is a gather the tick already made — ``sub`` is
    :meth:`BatchState.select` over the rows at this micro-step — so building one
    costs the seat's own hand plane and nothing else.
    """

    hands: Tensor         # [R, 4, 56] bool
    view: Tensor          # [R, 56] bool, the hand the seat was shown
    played: Tensor        # [R, 4, 56] bool
    schupfs: Tensor       # [R, 4, 3] int8
    wish: Tensor          # [R] int8
    grand_calls: Tensor   # [R, 4] bool
    tichu_calls: Tensor   # [R, 4] bool
    trick_type: Tensor    # [R] int8
    trick_rank: Tensor    # [R] int8
    trick_len: Tensor     # [R] int8
    trick_owner: Tensor   # [R] int8, the seat itself on the pre-round rows

    def slice(self, lo: int, hi: int | None = None) -> "Position":
        """Rows ``lo:hi``, which is a view of every column and costs nothing."""
        return Position(**{name: getattr(self, name)[lo:hi] for name in TRACE_FIELDS})


def position_of(sub: BatchState, turn: Tensor, *, view: Tensor | None = None,
                trick_owner: Tensor | None = None) -> Position:
    """The trace columns of a selected state, for the seats *turn* names.

    *view* overrides the hand the seat is taken to have seen, which only the
    grand tichu needs — it is decided on the first eight cards while the critic
    sees all fourteen.  *trick_owner* overrides the feature the two pre-round
    encodings neutralise, and is the seat itself there.
    """
    return Position(
        hands=sub.hands,
        view=_seat_plane(sub.hands, turn) if view is None else view,
        played=sub.played,
        schupfs=sub.schupfs,
        wish=sub.wish,
        grand_calls=sub.grand_calls,
        tichu_calls=sub.tichu_calls,
        trick_type=sub.trick_type,
        trick_rank=sub.trick_rank,
        trick_len=sub.trick_len,
        trick_owner=sub.trick_owner if trick_owner is None else trick_owner)


@dataclass
class Rollout:
    """Recorded decisions, indexed by ``(round, seat, step)``.

    ``kind`` is -1 in an unused slot, and every other padded field is undefined
    there.  Steps of one ``(round, seat)`` are in temporal order and contiguous
    from 0, which is what makes the reverse GAE scan a slice rather than a sort.

    What is kept per decision is the **position**, not an encoding of it: the
    two card planes, the exchange, the calls and the four trick scalars.  The
    output format turns them into whatever the update reads, once the rounds are
    over — see :mod:`tichubot.env.formats`.  That is a fifth of the bytes the
    245- and 403-dim vectors weighed, and it is what lets a format that needs a
    decision's whole history exist at all.

    Candidates are packed: ``cand_tids[cand_off[b, s, t] : +cand_len[b, s, t]]``
    are the template ids the play decision at that step chose between, and
    ``taken`` indexes *into that block*.
    """

    kind: Tensor        # [B, 4, T] int8, -1 = empty
    logp: Tensor        # [B, 4, T] float32
    taken: Tensor       # [B, 4, T] int32   candidate slot, or the 0/1 call
    schupf: Tensor      # [B, 4, T, 3] int16   a schupf's cards; it has no ``taken``
    # ---- the trace, TRACE_FIELDS in order
    hands: Tensor       # [B, 4, T, 4, 56] bool
    #: [B, 4, T, 56] the hand the seat was shown.  This and ``cand_tids``
    #: regenerate the 90-dim candidate features exactly, which is why they are
    #: not stored; it used to be read off dims 0:56 of the recorded observation,
    #: so the update had to know what the layout put where.
    view: Tensor
    played: Tensor      # [B, 4, T, 4, 56] bool
    schupfs: Tensor     # [B, 4, T, 4, 3] int8
    wish: Tensor        # [B, 4, T] int8
    grand_calls: Tensor # [B, 4, T, 4] bool
    tichu_calls: Tensor # [B, 4, T, 4] bool
    trick_type: Tensor  # [B, 4, T] int8
    trick_rank: Tensor  # [B, 4, T] int8
    trick_len: Tensor   # [B, 4, T] int8
    trick_owner: Tensor # [B, 4, T] int8
    # ---- the packed candidate table
    cand_off: Tensor    # [B, 4, T] int32
    cand_len: Tensor    # [B, 4, T] int32
    cand_tids: Tensor   # [C] int32
    n_steps: Tensor     # [B, 4] int32

    @property
    def valid(self) -> Tensor:
        """``[B, 4, T]`` bool: which slots hold a recorded decision."""
        return self.kind >= 0

    def to(self, device) -> "Rollout":
        return Rollout(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})


class _Recorder:
    """The preallocated buffers, plus the one scatter that fills them.

    Writes are static-shaped: every row of a tick is scattered, and the rows that
    are not recording are aimed at a throwaway slot past the end of the buffer
    rather than selected out.  Overflow is accumulated on device and read once,
    at the end of the wave, so recording costs no sync of its own.

    What is accumulated is a count *per seat-episode* rather than one flag for
    the wave: an episode that lost a decision is the unit :meth:`finish` throws
    away, and telling the two buffers apart is what makes the report say which
    ceiling to raise.
    """

    def __init__(self, b: int, t: int, capacity: int, device: torch.device,
                 keep: int | None = None, strict: bool = False, probe=NO_PROBE):
        """*keep* is how many of the *b* rounds are real ones.

        They differ by exactly the sink round, which the padded tick aims every
        row it does not need at.  Buffering it costs one round in ``b * 4 * T``
        and is what lets a padded write be a plain scatter rather than a mask:
        the episodes it lands in are sliced off in :meth:`finish` along with
        whatever they counted.
        """
        self.b, self.t, self.capacity = b, t, capacity
        self.keep = b if keep is None else keep
        self.strict = strict
        self.probe = probe
        self.dropped = 0
        self.trash = b * N_SEATS * t
        n = self.trash + 1

        def buf(shape, dtype):
            return torch.zeros((n,) + shape, dtype=dtype, device=device)

        self._kind = torch.full((n,), -1, dtype=torch.int8, device=device)
        self._logp = buf((), torch.float32)
        self._taken = buf((), torch.int32)
        # The schupf *action*, three card indices; ``_trace["schupfs"]`` below is
        # the exchange as the position holds it, which is a different thing.
        self._given = torch.full((n, N_SCHUPF_SLOTS), -1, dtype=torch.int16, device=device)
        # The trace, one buffer per column.  Eleven scatters where there used to
        # be two, and the two were a 245-float and a 403-float row: fewer bytes
        # moved, and the 403 is not computed in the tick at all any more.
        self._trace = {
            "hands": buf((N_SEATS, N_CARDS), torch.bool),
            "view": buf((N_CARDS,), torch.bool),
            "played": buf((N_SEATS, N_CARDS), torch.bool),
            "schupfs": buf((N_SEATS, N_SCHUPF_SLOTS), torch.int8),
            "wish": buf((), torch.int8),
            "grand_calls": buf((N_SEATS,), torch.bool),
            "tichu_calls": buf((N_SEATS,), torch.bool),
            "trick_type": buf((), torch.int8),
            "trick_rank": buf((), torch.int8),
            "trick_len": buf((), torch.int8),
            "trick_owner": buf((), torch.int8),
        }
        self._cand_off = buf((), torch.int32)
        self._cand_len = buf((), torch.int32)
        self._cand = torch.full((capacity + 1,), -1, dtype=torch.int32, device=device)
        self._n_steps = torch.zeros(b * N_SEATS, dtype=torch.int32, device=device)
        self._cursor = torch.zeros((), dtype=torch.int32, device=device)
        self._lost_steps = torch.zeros(b * N_SEATS, dtype=torch.int32, device=device)
        self._lost_cands = torch.zeros(b * N_SEATS, dtype=torch.int32, device=device)

    def write(self, kind: int, active: Tensor, rounds: Tensor, seats: Tensor,
              pos: Position, logp: Tensor, taken: Tensor,
              *, schupf: Tensor | None = None,
              tids: Tensor | None = None, count: Tensor | None = None,
              seg: Tensor | None = None, within: Tensor | None = None) -> None:
        """Append one decision per selected row of ``[R, ...]`` payloads.

        *pos* is the position each row was decided at — the trace, not an
        encoding of it; see :class:`Position`.

        The candidates arrive **packed** — *tids* is one flat ``[N]`` column, row
        *i* belonging to state ``seg[i]`` at offset ``within[i]`` inside its own
        block — which is the layout both the tick and the update already speak.
        It used to be the ``[R, width]`` rectangle the enumeration carries, and
        that rectangle was a second data-dependent size to have to round up.
        """
        episode = rounds * N_SEATS + seats
        step = self._n_steps[episode]
        room = active & (step < self.t)
        self._lost_steps.index_add_(0, episode, (active & ~room).to(torch.int32))

        dest = torch.where(room, episode * self.t + step, self.trash).long()
        self._kind.index_copy_(0, dest, torch.full_like(step, kind, dtype=torch.int8))
        for name, column in self._trace.items():
            column.index_copy_(0, dest, getattr(pos, name).to(column.dtype))
        self._logp.index_copy_(0, dest, logp.to(torch.float32))
        self._taken.index_copy_(0, dest, taken.to(torch.int32))
        if schupf is not None:
            self._given.index_copy_(0, dest, schupf.to(torch.int16))
        if tids is not None:
            self._write_candidates(episode, dest, room, tids, count, seg, within)
        self._n_steps.index_add_(0, episode, room.to(torch.int32))

    def _write_candidates(self, episode: Tensor, dest: Tensor, room: Tensor,
                          tids: Tensor, count: Tensor, seg: Tensor,
                          within: Tensor) -> None:
        """Pack this tick's candidate blocks end to end after the cursor."""
        length = torch.where(room, count.to(torch.int32),
                             torch.zeros_like(count, dtype=torch.int32))
        off = self._cursor + length.cumsum(0, dtype=torch.int32) - length
        self._cand_off.index_copy_(0, dest, off)
        self._cand_len.index_copy_(0, dest, length)

        # A padded candidate sits on a trailing state past the last real row, and
        # a candidate of a row that did not record is past that row's length.
        # Both are written to the throwaway slot instead of selected out.
        rows = length.numel()
        state = seg.clamp(max=rows - 1)
        wanted = (seg < rows) & (within < length[state].long())
        at = off[state].long() + within
        # Once the cursor is past the end every later block spills too, so this
        # marks every episode whose candidates are missing, not only the first.
        spill = wanted & (at >= self.capacity)
        lost = torch.zeros(rows, dtype=torch.int32, device=tids.device).index_add_(
            0, state, spill.to(torch.int32))
        self._lost_cands.index_add_(0, episode, (lost > 0).to(torch.int32))
        target = torch.where(wanted & ~spill, at, self.capacity)
        self._cand.scatter_(0, target, tids.to(torch.int32))
        self._cursor.add_(length.sum())

    def finish(self) -> Rollout:
        """The buffers as a :class:`Rollout`, minus any episode that overflowed.

        A seat that wanted a 49th decision, or whose candidate block did not fit,
        has an episode with a hole in it, and a hole is exactly what GAE cannot
        see: the scan would run over the surviving steps as if they were the
        whole round.  So the episode goes, whole — ``kind`` back to -1 and
        ``n_steps`` to 0, which is the same shape the padding already has, and
        every consumer masks by ``valid`` already.  The count is warned about and
        handed up so a run can watch it rather than discover it in a traceback.
        """
        b, s, t = self.keep, N_SEATS, self.t
        # Sliced to the real rounds before anything is counted: the sink round's
        # episodes overflow by design, several hundred times a wave.
        lost_steps = self._lost_steps.view(self.b, s)[:b]
        lost_cands = self._lost_cands.view(self.b, s)[:b]
        bad = (lost_steps + lost_cands) > 0
        # The wave's one transfer, where the overflow flag used to be: the tally
        # and the packed cursor come back in a single copy.
        readback = torch.stack([
            x.to(torch.int64) for x in
            (bad.sum(), (lost_steps > 0).sum(), (lost_cands > 0).sum(),
             lost_steps.sum(), lost_cands.sum(), self._cursor)])
        with self.probe.sync("recorder"):
            dropped, by_step, by_cand, steps_lost, cands_lost, cursor = [
                int(v) for v in readback.tolist()]
        self.dropped = dropped
        if dropped:
            what = (f"{by_step} wanted more than {self.t} steps "
                    f"({steps_lost} decisions), {by_cand} more than "
                    f"{self.capacity} candidates ({cands_lost} decisions)")
            if self.strict:
                raise RolloutOverflow(
                    f"a wave wrote past its buffers: of {b * s} seat-episodes, "
                    f"{what}; raise steps_per_seat / cand_capacity")
            warnings.warn(
                f"dropped {dropped} of {b * s} seat-episodes that wrote past "
                f"their buffers: {what}", RuntimeWarning, stacklevel=2)

        def pad(flat, tail=()):
            return flat[:self.trash].view(self.b, s, t, *tail)[:b]

        kind = pad(self._kind)
        n_steps = self._n_steps.view(self.b, s)[:b]
        if dropped:
            kind = kind.masked_fill(bad.unsqueeze(2), -1)
            n_steps = n_steps.masked_fill(bad, 0)

        trace = {name: pad(column, column.shape[1:])
                 for name, column in self._trace.items()}
        return Rollout(
            kind=kind,
            logp=pad(self._logp),
            taken=pad(self._taken),
            schupf=pad(self._given, (N_SCHUPF_SLOTS,)),
            **trace,
            cand_off=pad(self._cand_off),
            cand_len=pad(self._cand_len),
            # Clamped because the cursor keeps counting past the end: the
            # blocks it counted are not there, and the episodes that wanted them
            # are the ones just dropped.
            cand_tids=self._cand[:min(cursor, self.capacity)].clone(),
            n_steps=n_steps,
        )


# -------------------------------------------------------------------- driver

@dataclass(frozen=True)
class PlayContext:
    """Everything the PLAY micro-step has in hand, for a caller that picks itself.

    A :class:`TensorDriver` built with ``chooser=`` hands one of these to it
    instead of asking the actor, which is the seam a search sits in: the driver
    still enumerates, encodes and applies, and only *which candidate* is
    answered from outside.  Every field here is a value :meth:`TensorDriver._play`
    had already built, so the seam costs one dataclass per tick.

    The candidates are **packed**, as everywhere else on this path: row *i* of
    *tids* / *feats* / *cards* belongs to state ``seg[i]``, state *r* owns
    ``counts[r]`` consecutive rows, and the index a chooser returns names a move
    inside its own block — the same contract :meth:`TensorActor.play` has.
    """

    state: BatchState     # the whole batch, mid-tick
    rows: Tensor          # [R] which rounds of it are at PLAY
    rounds: Tensor        # [R] those rounds' ids, as the recorder numbers them
    turn: Tensor          # [R] the seat to move in each
    obs: Tensor           # [R, 245]
    feats: Tensor         # [N, 90] candidate features
    cards: Tensor         # [N, 56] bool, what each candidate plays
    tids: Tensor          # [N] int32 template ids
    seg: Tensor           # [N] int64, which of the R states each candidate is in
    counts: Tensor        # [R] int32
    groups: "_Groups"
    #: The pick the actor would have made — the whole of what the seam replaced,
    #: so a chooser that wants the policy's own answer for some rows does not
    #: reimplement it.  Returns ``(taken, logp)``.
    ask: object


@dataclass
class Wave:
    """What a batch of rounds leaves behind: the played-out states and the record."""

    state: BatchState
    rollout: Rollout | None
    seeds: tuple[int, ...]
    ticks: int
    #: Seat-episodes the recorder threw away because they overflowed a buffer.
    #: Zero on every wave that fits, which is all but a handful in a long run.
    dropped: int = 0

    def finish_order(self) -> Tensor:
        return finish_order(self.state)

    def score(self) -> Tensor:
        return self.state.score()


def finish_order(state: BatchState) -> Tensor:
    """``[B, 4]`` int8: the seats in the order they went out, -1 padded.

    ``round_generator``'s ``finish_order`` list, read off ``finish_rank`` — which
    is where Phase 2 put it, because a batched round has nowhere to keep a list.
    """
    b = state.batch_size
    seats = torch.arange(N_SEATS, device=state.device, dtype=torch.int8).expand(b, N_SEATS)
    place = torch.where(state.finish_rank >= 0, state.finish_rank.long(),
                        torch.full_like(state.finish_rank, N_SEATS, dtype=torch.long))
    out = torch.full((b, N_SEATS + 1), -1, dtype=torch.int8, device=state.device)
    out.scatter_(1, place, seats)
    return out[:, :N_SEATS]


class TensorDriver:
    """``round_generator`` for B rounds at once.

    One instance is reusable across waves; it holds no per-wave state beyond the
    configuration, and :meth:`run` builds and returns everything else.
    """

    def __init__(
        self,
        actor: TensorActor,
        *,
        device: torch.device | str = "cpu",
        k: int = MAX_CANDIDATES,
        check: bool = False,
        record: bool = True,
        record_seats: Sequence[int] = (0, 1, 2, 3),
        graphs: bool = False,
        graph_budget: int = 12,
        fixed_ladder: bool | None = None,
        steps_per_seat: int = STEPS_PER_SEAT,
        cand_capacity: int | None = None,
        step_cap: int = STEP_CAP,
        overflow: str = "drop",
        deal: str = "cpu",
        chooser=None,
        probe=None,
    ):
        """*k* is the compaction width and *check* whether overflow is verified.

        The default pair is the one that cannot go wrong and does not sync:
        :data:`MAX_CANDIDATES` columns can hold every legal set that exists, so
        there is nothing for a check to catch.  A smaller *k* is a real ceiling
        and is only accepted with *check* on — the check costs a
        device-to-host sync per tick on top of the one :class:`_Groups` makes,
        and the wide default has nothing to catch.

        *k* is only ever a *carry* width now — the padded block that holds a
        round's legal set between its ENUMERATE and its PLAY.  What the play head
        is handed is packed, so a generous *k* costs int32 storage and nothing
        else.

        *overflow* is what a wave does when a seat asks for more than
        ``steps_per_seat`` decisions or the candidate table does not fit.  The
        ceilings are tails, not means, so a long run does meet them: ``"drop"``
        throws away the seat-episodes involved, warns and counts them on the
        :class:`Wave`, and ``"raise"`` stops with :class:`RolloutOverflow`.

        *graphs* rounds every data-dependent size in the tick up to a captured
        bucket and replays the tick as device graphs — see :class:`_TickGraphs`.
        The first wave is played eagerly to measure what the buckets should be,
        and every wave after it replays; *graph_budget* is how many buckets one
        region's ladder may hold, which trades capture time and retained memory
        against how much padding a tick carries.  On a device with no capture the
        padding is still applied and the regions run eagerly — which is what an
        XLA run wants, one shape per region rather than a recompile per tick, and
        is how the CPU tests check that the padding is inert.

        *fixed_ladder* skips that measuring wave and pads to fixed geometric
        ladders from the first wave on; see :func:`_fixed_ladder`.  None means
        "on a device that compiles per shape", where an eager wave is a compile
        per tick.

        *probe* is the run's stopwatch — see
        :mod:`tichubot.rl.ppo.probe`.  The default is the disabled instance, so
        a driver built without one behaves exactly as it did before it existed.

        *chooser* replaces the actor at the PLAY micro-step: it is handed a
        :class:`PlayContext` and returns the ``(taken, logp)`` pair
        :meth:`TensorActor.play` would have.  Everything else about the tick is
        unchanged, which is the point — a search that picks its own moves still
        enumerates, encodes and applies through this driver rather than through
        a second copy of the rules.

        *deal* is which shuffle fills the hands.  ``"cpu"`` is the reference's and
        is the default here because that is what every comparison in ``tests/``
        is written against; ``"device"`` is
        :func:`~tichubot.game.tensor_engine.deal_hands_device`, which a training
        run wants — the Python shuffle is a per-round loop that the card waits
        through at the top of every wave, and at ``--parallel 8192`` that is the
        single largest block of host time left outside the tick.
        """
        if overflow not in ("drop", "raise"):
            raise ValueError(f'overflow must be "drop" or "raise", not {overflow!r}')
        if deal not in ("cpu", "device"):
            raise ValueError(f'deal must be "cpu" or "device", not {deal!r}')
        if k < MAX_CANDIDATES and not check:
            raise ValueError(
                f"k={k} is below MAX_CANDIDATES ({MAX_CANDIDATES}) and so can "
                "overflow; pass check=True to catch it, or leave k at the default")
        if chooser is not None and graphs:
            raise ValueError(
                "a chooser decides on the host and so reads the tick's sizes "
                "back from the device; a sync cannot be captured, so it cannot "
                "be combined with graphs")
        if graphs and check:
            raise ValueError(
                "a checked k costs a device-to-host sync per tick, and a sync "
                "cannot be captured; leave k at MAX_CANDIDATES "
                f"({MAX_CANDIDATES}), which cannot overflow, or drop graphs")
        self.actor = actor
        self.device = torch.device(device)
        self.k = k
        self.check = check
        self.graphs = graphs
        self.graph_budget = graph_budget
        self.fixed_ladder = (compiles_per_shape(self.device) if fixed_ladder is None
                             else bool(fixed_ladder))
        self.record = record
        self.record_seats = tuple(record_seats)
        self.steps_per_seat = steps_per_seat
        self.cand_capacity = cand_capacity
        self.step_cap = step_cap
        self.overflow = overflow
        self.deal = deal
        self.chooser = chooser
        #: Optional ``() -> bool`` asked once a tick, before the tick runs: True
        #: ends the wave where it stands.  The seam a truncating search needs --
        #: see :class:`~tichubot.mcts.search.Search` -- and the one thing that
        #: can hand back a :class:`Wave` whose rounds are not over, so a caller
        #: that sets it must not read ``score()`` for a round it cut short.
        self.halt = None
        self.probe = probe if probe is not None else NO_PROBE
        self.table: DeviceTable = get_device_table(self.device)
        self._keep = torch.zeros(N_SEATS, dtype=torch.bool, device=self.device)
        self._keep[list(self.record_seats)] = True

        # A :class:`MixActor` is unpacked rather than called: the driver groups
        # its rows by which side owns them, so each policy sees only its own.  Any
        # other actor is one side that owns everything.
        self.sides = tuple(getattr(actor, "sides", (actor,)))
        self.n_sides = len(self.sides)
        self.opponent_seats = tuple(getattr(actor, "opponent_seats", ()))
        self._theirs = torch.zeros(N_SEATS, dtype=torch.bool, device=self.device)
        self._theirs[list(self.opponent_seats)] = True
        # Which side holds each round's opponent seats, and how many rows each
        # side owns in the opening.  Both are filled per wave by :meth:`run`.
        self._member: Tensor | None = None
        self._member_rows: list[int] = []

        self._graphs: "_TickGraphs | None" = None
        self._log: "_ShapeLog | None" = None
        self._arena_cache: "_Arena | None" = None
        #: :meth:`run_from`'s own arena, kept across calls.  Separate from
        #: ``_arena_cache`` because that one belongs to a capture and this path
        #: never captures; a driver used for both must not hand one to the other.
        self._resume_cache: "_Arena | None" = None
        self._phase_const: Tensor | None = None
        if graphs and not all(getattr(s, "takes_noise", False) for s in self.sides):
            raise ValueError(
                "graphs need an actor that takes its randomness as an argument: "
                "a replayed draw is a replayed number, so the variates have to "
                "be drawn outside the capture and handed in")

    # ------------------------------------------------- what a capture is bound to

    def retarget(self, actor: TensorActor) -> None:
        """Point at a new actor, usually over the same networks.

        ``collect_tensor`` builds a fresh :class:`HeadActor` every iteration while
        the modules behind it are the ones the optimiser updates *in place*, so a
        capture taken last iteration is still a capture of these weights — and
        keeping the driver across iterations is the only way its capture cost is
        ever amortised.  What is not safe to keep is a capture taken over
        *different tensors*: ``--snapshot-every`` deep-copies the learner into a
        new frozen opponent, which moves every parameter it has.
        :meth:`_weights` is what notices, and :meth:`run` captures again.
        """
        self.actor = actor
        self.sides = tuple(getattr(actor, "sides", (actor,)))
        self.n_sides = len(self.sides)

    def _weights(self) -> tuple:
        """The identity of the networks a capture would be bound to.

        Storage addresses, because an address is what a captured kernel holds.
        An optimiser step writes through them and leaves them where they are; a
        deep copy does not.
        """
        if _backend(self.device) is None:
            return ()
        out = []
        for side in self.sides:
            heads = getattr(side, "heads", None)
            if heads is None:
                return ()
            for module in heads.modules().values():
                out += [p.data_ptr() for p in module.parameters()]
        return tuple(out)

    def graph_stats(self) -> dict | None:
        """Per region: how many graphs are held, how often replayed and missed."""
        return None if self._graphs is None else self._graphs.stats()

    # --------------------------------------------------------- asking a head

    def _spans(self, groups: "_Groups", phase: int, total: int) -> list:
        """``[(lo, hi)]`` per side over the rows :class:`_Groups` grouped by owner.

        The groups are *placed* in side order within a phase, so a side's rows are
        a contiguous run and its span is a prefix sum of the counts that came back
        in the tick's one host read.
        """
        spans, lo = [], 0
        for side in range(self.n_sides):
            hi = lo + groups.side_size(phase, side)
            spans.append((lo, hi))
            lo = hi
        assert lo == total, f"{lo} grouped rows against {total} at phase {phase}"
        return spans

    def _ask(self, name: str, groups: "_Groups", phase: int, obs: Tensor,
             seat: Tensor):
        """One head per side, over rows :class:`_Groups` has grouped by owner.

        With one side that is the whole block and this is a single call; with a
        pool it is one call per member over spans that do not overlap, which is
        the point — the alternative, and what this replaced, is every policy over
        every row and a ``where`` to pick.
        """
        if self.n_sides == 1:
            return getattr(self.sides[0], name)(obs, seat)
        spans = self._spans(groups, phase, seat.numel())
        return _join([getattr(side, name)(obs[lo:hi], seat[lo:hi])
                      for side, (lo, hi) in zip(self.sides, spans) if hi > lo])

    def _ask_play(self, groups: "_Groups", obs: Tensor, feats: Tensor, seg: Tensor,
                  counts: Tensor, seat: Tensor):
        """:meth:`_ask` for the play head, which has a packed axis to cut as well.

        The candidates are packed in row order, so a side's rows own a contiguous
        run of them too, and the cuts are the prefix sums over the per-side packed
        totals — which :class:`_Groups` read off the device in the same copy as
        the row counts.  Each side after the first has its segment ids rebased,
        because its states are numbered from zero again once its own block starts.
        """
        if self.n_sides == 1:
            return self.sides[0].play(obs, feats, seg, counts, seat, logits=None)
        rows = self._spans(groups, PHASE_PLAY, seat.numel())
        cand, start = [], 0
        for side in range(self.n_sides):
            end = start + groups.packed_at(side)
            cand.append((start, end))
            start = end
        return _join([
            side.play(obs[lo:hi], feats[a:b], seg[a:b] - lo, counts[lo:hi],
                      seat[lo:hi],
                      logits=None)
            for side, (lo, hi), (a, b) in zip(self.sides, rows, cand) if hi > lo])

    def _ask_opening(self, name: str, obs: Tensor, seat: Tensor, side: Tensor):
        """One head per side over the opening's ``4B`` rows, gathered and put back.

        The opening is two calls for a whole wave rather than two per tick, so it
        does its own grouping instead of going through :class:`_Groups`: a stable
        argsort of ``4B`` rows twice a wave is nothing, and it is what keeps the
        cost one pass over the rows however many policies the pool holds.  The
        counts come off the host-side assignment, so the sort costs no sync.
        """
        if self.n_sides == 1:
            return getattr(self.sides[0], name)(obs, seat)
        # ``+ 0`` is not idle.  A stable argsort lowers to XLA's two-output sort
        # and the index it hands back is still that node's second output, so
        # anything that asks the tensor for its shape is given the *pair* --
        # ``index_copy_`` below does exactly that and aborts the process inside
        # libtpu ("Expected an array shape.  Got (s64[N], s64[N])").  One
        # ordinary op downstream of the sort is a single-output node again.
        order = torch.argsort(side, stable=True) + 0
        parts, lo = [], 0
        for owner, n in zip(self.sides, self._member_rows):
            if not n:
                continue
            rows = order[lo : lo + n]
            parts.append(getattr(owner, name)(obs.index_select(0, rows),
                                              seat.index_select(0, rows)))
            lo += n
        assert lo == seat.numel(), f"{lo} grouped rows against {seat.numel()}"
        # Back into the driver's row order.  ``order`` says where each grouped row
        # came from, so scattering by it is the exact inverse of the gather.
        return tuple(torch.empty_like(col).index_copy_(0, order, col)
                     for col in _join(parts))

    # ------------------------------------------------------------- the wave

    def run(self, seeds, assign=None) -> Wave:
        """Play every seed to the end, all rounds advancing in lockstep.

        *assign* is one pool member per seed — an index into the opponents the
        :class:`MixActor` was built with — and settles which policy holds seats 1
        and 3 for that round, for the whole round.  None puts every round on
        member 0, which is the only member there is without ``--opponent-pool``
        and is what makes a pool-free wave the wave it always was.
        """
        seeds = tuple(int(s) for s in seeds)
        b = len(seeds)
        probe = self.probe
        weights = self._weights()
        if self.graphs and self.fixed_ladder and self._graphs is None:
            self._capture(b)
            mark_step()
        padded = self._graphs is not None and self._graphs.fits(b, weights)
        # A wave that captures is played eagerly *and measured*, and what it
        # measures is what the capture is built from — so the first wave of a run
        # is one, and nothing is ever played twice to get the ladders.
        #
        # A wave is only *worth* capturing for when there is nothing to replay or
        # when the networks have moved under it.  A wave of another size is not:
        # ``--rounds-per-iter`` need not divide by ``--parallel``, and a short
        # last wave that re-captured would leave the next full one to capture
        # again, for ever.  It runs eagerly and leaves the graphs where they are.
        capture = self.graphs and (
            self._graphs is None
            or (self._graphs.backend is not None
                and self._graphs.weights != weights))
        self._log = _ShapeLog() if capture else None
        sink = 1 if padded else 0
        width = b + sink
        self._member, self._member_rows = self._assignment(
            getattr(self.actor, "assign", None) if assign is None else assign,
            b, width)

        # Dealt once and kept in deck order: the opening needs the first eight
        # cards of each block, which only exist while the deal is still ordered.
        with probe.phase("deal"):
            dealt = (deal_hands_device(seeds, self.device) if self.deal == "device"
                     else deal_hands(seeds))
            hands = _with_sink(self._masks(dealt), sink)
            eight = _with_sink(self._masks(dealt[:, :, :8]), sink)
            arena = self._arena(width, reuse=padded)
            arena.reset(hands, sink)
        rec = self._recorder(width, keep=b)
        rounds = torch.arange(width, device=self.device)

        with probe.phase("opening"):
            self._opening(arena.state, eight, rounds, rec, sink)
        with probe.phase("ticks"):
            ticks = self._play_out(arena, rounds, rec, padded)
        arena.state.done()
        with probe.phase("recorder"):
            roll = None if rec is None else rec.finish()
        # The sink round is dropped here and nowhere else, and by a copy: what a
        # wave hands out must not alias buffers the next wave writes through.
        state = arena.state.select(rounds[:b]) if sink else arena.state
        wave = Wave(state=state, rollout=roll, seeds=seeds, ticks=ticks,
                    dropped=0 if rec is None else rec.dropped)
        if capture:
            with probe.phase("capture"):
                self._capture(b)
        self._log = None
        return wave

    def run_from(self, state: BatchState) -> Wave:
        """Play an already-started round to the end: :meth:`run` without the deal.

        The second half of a wave, handed a position instead of a seed.  Every
        round starts at ``PHASE_SKIP``, which *is* the top of the reference's
        ``while`` loop — ``round_generator`` opens each pass by stepping over a
        seat that is out — so a mid-round state resumed there is the same round
        continuing, not a new one.  Rounds that are already over start at
        ``PHASE_OVER`` and are never touched again.

        No deal, no opening and no sink round: this exists for a search, whose
        positions are past the exchange by construction and which plays a
        different number of rounds every call, so there is nothing for a capture
        to be worth.  The state is copied into the arena rather than adopted,
        which leaves the caller's own batch untouched.

        The arena is **kept between calls** (see :meth:`_resume_arena`), which
        is what makes a search's several waves cost one allocation rather than
        one each -- and means the :class:`Wave` that comes back *aliases* it.
        Read what is wanted off it before calling this again; :meth:`run` copies
        instead, because a training iteration holds every wave it played at
        once and a search holds only the score of the one it just finished.
        """
        b = state.batch_size
        if b == 0:
            raise ValueError("run_from was handed a batch of no rounds")
        arena = self._resume_arena(b)
        for f in fields(BatchState):
            getattr(arena.state, f.name).copy_(getattr(state, f.name))
        arena.phase.copy_(torch.where(arena.state.is_over(),
                                      arena.const[PHASE_OVER],
                                      arena.const[PHASE_SKIP]))
        self._member, self._member_rows = self._assignment(None, b, b)
        self._log = None
        rec = self._recorder(b, keep=b)
        rounds = torch.arange(b, device=self.device)
        with self.probe.phase("ticks"):
            ticks = self._play_out(arena, rounds, rec, padded=False)
        arena.state.done()
        return Wave(state=arena.state,
                    rollout=None if rec is None else rec.finish(),
                    seeds=(), ticks=ticks,
                    dropped=0 if rec is None else rec.dropped)

    def _resume_arena(self, width: int) -> "_Arena":
        """The arena :meth:`run_from` plays in, kept from one call to the next.

        A search runs one of these per wave and several waves per decision, all
        at the same width, so allocating a :class:`BatchState` and a
        ``[width, k]`` carry every time is churn and nothing else -- and at
        ``k = MAX_CANDIDATES`` the carry alone is the largest allocation in the
        wave.

        Only what the tick actually reads is reset.  ``count``, because
        :class:`_Groups` sums it over the rounds at PLAY; ``rows``, though every
        tick refills it anyway.  ``tids`` is left as it is: a stale entry is
        never read, since the packing in :meth:`_play` is bounded by
        ``within < count`` and a round writes its own block at ENUMERATE before
        it can reach PLAY.  The state itself is overwritten field by field by
        the caller.
        """
        arena = self._resume_cache
        if arena is None or arena.width != width:
            arena = self._resume_cache = _Arena(width, self.k, self.device,
                                                self.n_sides)
        else:
            arena.count.zero_()
            arena.rows.fill_(width - 1)
            arena.nxt.zero_()
        return arena

    def _assignment(self, assign, b: int, width: int) -> tuple:
        """``([width] side per round, rows per side in the opening)``.

        A round's *member* indexes the pool; the side index it becomes is one
        more, because side 0 is the learner.  The sink round takes side 0, which
        is inert either way: it is over before the first tick and sits in no
        group from then on.

        The second return is what :meth:`_ask_opening` cuts its ``4B`` rows by.
        Counted here on the host, off the assignment it was handed, because the
        alternative is a ``bincount`` and a read back — a sync the opening does
        not otherwise make.
        """
        pool = self.n_sides - 1
        if assign is None:
            members = [0] * b
        else:
            members = [int(m) for m in assign]
            if len(members) != b:
                raise ValueError(
                    f"assign has {len(members)} entries for {b} rounds")
            if pool and not all(0 <= m < pool for m in members):
                raise ValueError(
                    f"assign names a pool member outside 0..{pool - 1}")
            if not pool and any(members):
                raise ValueError(
                    "assign names a pool member, but this driver's actor has no "
                    "opponents to name")

        side = torch.zeros(width, dtype=torch.int64, device=self.device)
        if pool and b:
            side[:b] = torch.as_tensor(members, dtype=torch.int64).to(
                self.device) + 1

        seats = len(self.opponent_seats)
        rows = [b * (N_SEATS - seats)] + [0] * pool
        for member in members:
            if pool:
                rows[member + 1] += seats
        return side, rows

    def _side_of(self, turn: Tensor) -> Tensor:
        """``[B]`` int64: which policy owns each round's row this tick.

        The seat to move decides *whether* the row is an opponent's; the round
        decides *which* opponent.  Without a pool the second half is a constant 1
        and this is the seat mask it always was.
        """
        seat = turn.long()
        return torch.where(self._theirs[seat], self._member,
                           torch.zeros_like(self._member))

    def _masks(self, dealt) -> Tensor:
        """``[B, 4, 56]`` bool on device, from either shuffle's deck order."""
        if isinstance(dealt, Tensor):
            return hand_masks_device(dealt)
        return torch.from_numpy(hand_masks(dealt)).to(self.device)

    def _arena(self, width: int, reuse: bool) -> "_Arena":
        """The tensors a wave plays in, kept across waves for a captured tick."""
        if not reuse:
            return _Arena(width, self.k, self.device, self.n_sides)
        if self._arena_cache is None or self._arena_cache.width != width:
            self._arena_cache = _Arena(width, self.k, self.device, self.n_sides)
        return self._arena_cache

    def _recorder(self, width: int, keep: int) -> _Recorder | None:
        if not self.record:
            return None
        capacity = (self.cand_capacity if self.cand_capacity is not None
                    else CANDIDATES_PER_ROUND * keep)
        return _Recorder(width, self.steps_per_seat, capacity, self.device,
                         keep=keep, strict=self.overflow == "raise",
                         probe=self.probe)

    def _records(self, seats: Tensor) -> Tensor:
        """``[R]`` bool: which rows belong to a seat this driver is recording."""
        return self._keep[seats.long()]

    # ------------------------------------------------------------ the opening

    def _opening(self, whole: BatchState, eight: Tensor, rounds: Tensor,
                 rec: _Recorder | None, sink: int = 0) -> None:
        """Grand tichu and the exchange: two forward passes of 4B rows.

        Neither decision can see any other seat's — the reference asks the grand
        tichu on a game whose call slots are all zero, and hands all four seats
        the same pre-exchange position to schupf from — so the eight sequential
        yields per round collapse into two batched asks over every seat of every
        round at once.

        Not a capture region: it runs twice per wave against the tick's several
        hundred, and it is the one part of a wave whose shapes are static anyway.

        The sink round is left out of it entirely.  It is dealt nothing, and a
        seat with no cards has no legal schupf — a masked categorical over an
        empty support is all ``-inf``, which is a NaN and not a decision.  Every
        later micro-step meets the sink through a mask; only this one would have
        had to ask it a question.
        """
        b = whole.batch_size - sink
        state = whole.select(rounds[:b]) if sink else whole
        rounds = rounds[:b]
        eight = eight[:b]
        flat_rounds = rounds.repeat_interleave(N_SEATS)
        flat_seats = torch.arange(N_SEATS, device=self.device).repeat(b)
        records = self._records(flat_seats) if rec is not None else None

        # The grand tichu is called on the first eight cards; the critic sees all
        # fourteen, because a perfect-information baseline built from eight is
        # neither perfect nor information.  The trace keeps both: the deal in
        # ``hands`` and the eight in ``view``.
        first_eight = state.clone()
        first_eight.hands = eight
        obs = self._stack(encode_pre_round_state, first_eight)
        # Which policy answers which of the 4B rows: the seat says whether it is
        # an opponent's at all, the round says whose.
        flat_side = torch.where(self._theirs[flat_seats],
                                self._member.index_select(0, flat_rounds),
                                torch.zeros_like(flat_rounds))
        called, logp = self._ask_opening("grand", obs, flat_seats, flat_side)
        if rec is not None:
            rec.write(GRAND, records, flat_rounds, flat_seats,
                      self._opening_position(state, flat_seats,
                                             view=eight.flatten(0, 1)),
                      logp, called.to(torch.int32))
        state.call_grand(called.view(b, N_SEATS))

        # The exchange is decided with every seat's grand call already in the
        # observation, which is the position the schupf head was trained on.
        obs = self._stack(encode_pre_round_state, state)
        given, logp = self._ask_opening("schupf", obs, flat_seats, flat_side)
        if rec is not None:
            rec.write(SCHUPF, records, flat_rounds, flat_seats,
                      self._opening_position(state, flat_seats),
                      logp, torch.zeros_like(logp, dtype=torch.int32),
                      schupf=given)
        state.schupfen(given.view(b, N_SEATS, N_SCHUPF_SLOTS).to(torch.int8))

        state.start_play()
        if sink:
            for f in fields(BatchState):
                getattr(whole, f.name)[:b].copy_(getattr(state, f.name))

    @staticmethod
    def _stack(encode, state: BatchState) -> Tensor:
        """``[4B, D]``: one encoding per seat, round-major and seat-minor."""
        per_seat = [encode(state, seat) for seat in range(N_SEATS)]
        return torch.stack(per_seat, dim=1).flatten(0, 1)

    @staticmethod
    def _opening_position(state: BatchState, seats: Tensor,
                          view: Tensor | None = None) -> Position:
        """The trace of all four seats of every round, in ``_stack``'s order.

        One row per ``(round, seat)``, round-major, so the whole-round columns
        are repeated four times and only ``view`` and ``trick_owner`` vary
        within a round.  ``trick_owner`` is the seat itself: nothing has been
        led, which is exactly what the pre-round encodings neutralise.
        """
        def per_seat(field):
            return field.repeat_interleave(N_SEATS, dim=0)

        hands = per_seat(state.hands)
        return Position(
            hands=hands,
            view=_seat_plane(hands, seats) if view is None else view,
            played=per_seat(state.played),
            schupfs=per_seat(state.schupfs),
            wish=per_seat(state.wish),
            grand_calls=per_seat(state.grand_calls),
            tichu_calls=per_seat(state.tichu_calls),
            trick_type=per_seat(state.trick_type),
            trick_rank=per_seat(state.trick_rank),
            trick_len=per_seat(state.trick_len),
            trick_owner=seats.to(torch.int8))

    # --------------------------------------------------------------- the loop

    def _play_out(self, arena: "_Arena", rounds: Tensor, rec: _Recorder | None,
                  padded: bool) -> int:
        state, phase, width = arena.state, arena.phase, arena.width
        # Every micro-step below moves a selection of rounds to a *constant*
        # phase, and a constant column is not worth allocating and filling seven
        # times a tick for several hundred ticks.  One [6, B] block, and each row
        # is the column one ``where`` wants.  Read-only.
        self._phase_const = arena.const

        # Hoisted: this is the one site entered several hundred times a wave, so
        # the disabled probe should cost a local-variable test and not an
        # attribute lookup through two objects.
        probe, probing = self.probe, self.probe.on
        log = self._log
        halt = self.halt
        for tick in range(TICKS_PER_STEP * self.step_cap):
            if halt is not None and halt():
                return tick
            # One transfer, and it answers two questions at once: whether the last
            # round has ended, and which rounds are at which micro-step with how
            # many candidates between them.
            groups = _Groups(phase, arena.count, self._side_of(state.turn),
                             arena.rows, width - 1, self.n_sides, probe)
            if groups.at(PHASE_OVER) == width:
                return tick
            # Counted after the exit test, so the probe's tick count is the one
            # the :class:`Wave` reports.  The terminating read is still a sync
            # and is still tallied as one.
            if probing:
                probe.tick(tick)
            if log is not None:
                log.add(groups, len(self.sides))
            if (padded and self._graphs.covers(groups, len(self.sides))
                    and not self._precision_owed()):
                self._tick_padded(arena, rounds, rec, groups)
            else:
                phase.copy_(self._tick(state, rounds, rec, phase, arena.tids,
                                       arena.count, groups))
            # A no-op off XLA.  There, it is what keeps the unit of compilation
            # one tick rather than however many accumulate before the next host
            # read forces the issue; see :func:`tichubot.accel.mark_step`.
            mark_step()
        raise RuntimeError(
            f"a wave did not finish in {TICKS_PER_STEP * self.step_cap} ticks; "
            f"the reference caps a round at {self.step_cap} steps")

    def _precision_owed(self) -> bool:
        """Whether a side still owes its once-per-actor dtype comparison.

        :meth:`HeadActor._check_precision` reads two scalars off the device, so
        it cannot live inside a captured region — and it is not a sanity test to
        be skipped for that: it is what confirms the head in front of this run is
        the parameterisation that was measured, whichever checkpoint a warm start
        reached for.  So while one is owed the tick goes back to the eager path,
        which is where the check sits.  It is owed once per actor and
        ``collect_tensor`` builds one per iteration, so this is one Python tick
        an iteration — the cost it always had.
        """
        return any(not getattr(side, "_checked", True) for side in self.sides)

    def _tick(self, state: BatchState, rounds: Tensor, rec: _Recorder | None,
              phase: Tensor, tids: Tensor, count: Tensor, groups: "_Groups"):
        """One micro-step for every round, each at its own point in the body."""
        # Every mask, gather and recorded seat below reads the turn as it stood
        # at the top of the tick.  The micro-steps mutate it — a skip, a collect
        # and a play all move it on — but only for the rounds they select, and a
        # round takes exactly one of them per tick.
        turn = state.turn.long()

        # The two micro-steps that need an observation are ASK_TICHU and PLAY,
        # and a round cannot be at both, so their rows are gathered together and
        # encoded in one call — the halves come back out as slices of the result.
        # Taken off a *copy* of the state made here, before any of this tick's
        # writes, so what a round sees is what the reference has in hand when it
        # reaches that line whatever order the micro-steps below run in.
        rows_t = groups.rows(PHASE_TICHU)
        rows_p = groups.rows(PHASE_PLAY)
        rows_e = groups.rows(PHASE_ENUMERATE)
        nt = rows_t.numel()
        rows_tp = torch.cat([rows_t, rows_p])

        sub = obs = seen = turn_tp = None
        if rows_tp.numel():
            sub = state.select(rows_tp, _TICK_FIELDS)
            turn_tp = turn.index_select(0, rows_tp)
            obs = encode_state(sub, turn_tp)
            # The seat's own hand plane, which the play block needs to build its
            # candidate features and the trace keeps as ``view``.
            seen = _seat_plane(sub.hands, turn_tp)
            # One position for both halves; the two micro-steps below take their
            # own rows out of it by slicing, which is free.
            pos = position_of(sub, turn_tp, view=seen)

        # ---- SKIP_FINISHED.  A seat that is out still comes around in the turn
        # order, and stepping over it goes back to the top of the loop.  This and
        # COLLECT below stay whole-batch: they are [B] and [B, 4] masked writes
        # with no network and no [B, M] plane behind them, so gathering their
        # rows would cost more launches than it saved work.
        at = phase == PHASE_SKIP
        skipping = at & _seat_of(state.finish, turn)
        state.skip_seat(skipping)
        nxt = torch.where(at & ~skipping, self._phase_const[PHASE_TICHU], phase)

        # ---- ASK_TICHU.  Before the collect check, because a seat may announce
        # on the turn it is forced to pass.
        if nt:
            turn_t = turn_tp[:nt]
            eligible = _tichu_eligible(sub.grand_calls[:nt], sub.tichu_calls[:nt],
                                       sub.played[:nt], turn_t)
            answer, logp = self._ask("tichu", groups, PHASE_TICHU, obs[:nt], turn_t)
            state.call_tichu(_spread(eligible & answer, rows_t, state.batch_size))
            if rec is not None:
                rec.write(TICHU, eligible & self._records(turn_t),
                          rounds.index_select(0, rows_t), turn_t,
                          pos.slice(0, nt), logp, answer.to(torch.int32))
        nxt = torch.where(phase == PHASE_TICHU, self._phase_const[PHASE_COLLECT], nxt)

        # ---- COLLECT.  The trick is back with its owner: everyone else has
        # answered or passed, so the owner passing is what awards it.
        at = phase == PHASE_COLLECT
        collecting = at & (state.trick_type != 0) & (turn == state.trick_owner)
        state.player_pass(collecting)
        nxt = torch.where(at, torch.where(collecting, self._phase_const[PHASE_SKIP],
                                          self._phase_const[PHASE_ENUMERATE]), nxt)

        # ---- ENUMERATE.  One [R, M] plane over the rounds that asked for it.
        # It used to be [B, M] for the whole batch every tick, with the rounds
        # that had not asked keeping the answer they already had; the carry still
        # holds that answer, but the plane behind it is now a fifth the size.
        if rows_e.numel():
            self._enumerate(state, rows_e, turn.index_select(0, rows_e), tids, count)
        nxt = torch.where(phase == PHASE_ENUMERATE, self._phase_const[PHASE_PLAY], nxt)

        # ---- PLAY.
        if groups.total:
            self._play(state, rounds, rec, rows_p, turn_tp[nt:], seen[nt:],
                       tids, count, obs[nt:], pos.slice(nt), groups)
        nxt = torch.where(phase == PHASE_PLAY, self._phase_const[PHASE_SKIP], nxt)

        # A round is over the moment three seats are out or both partners are,
        # and only a play can bring that about — which is why reading it here,
        # at the bottom of every tick, *is* the reference's ``while`` condition
        # rather than merely close to it.
        return torch.where(state.is_over(), self._phase_const[PHASE_OVER], nxt)

    def _enumerate(self, state: BatchState, rows: Tensor, turn: Tensor,
                   tids: Tensor, count: Tensor) -> None:
        """The legal set of the rounds at ENUMERATE, into the carry."""
        take = lambda field: field.index_select(0, rows)
        cand = enumerate_moves(_seat_plane(take(state.hands), turn),
                               take(state.trick_type), take(state.trick_rank),
                               take(state.trick_len), take(state.wish),
                               k=self.k, dt=self.table, check=self.check)
        tids.index_copy_(0, rows, cand.tids)
        count.index_copy_(0, rows, cand.count)

    def _play(self, state: BatchState, rounds: Tensor, rec: _Recorder | None,
              rows: Tensor, turn: Tensor, hand: Tensor, tids: Tensor,
              count: Tensor, obs: Tensor, position: Position,
              groups: "_Groups") -> None:
        """Ask for a move, then apply it — a play, or the pass that collects.

        Everything here is over the ``R`` rounds that are at PLAY, and inside
        that the candidates are **packed**: ``N`` rows for ``sum(counts)`` legal
        moves rather than ``R x width``.  Both matter and the second matters
        more — the mean decision offers six moves against a batch maximum in the
        hundreds, so a padded block sends ~96% zero rows through four 512-wide
        layers of ``ScorerStack``.
        """
        b = state.batch_size
        counts = count.index_select(0, rows)
        starts = taken_offsets(counts, 0)
        ends = starts + counts.long()          # or cumsum(counts)
        pos = arange(groups.total, self.device)
        seg = torch.searchsorted(ends, pos, right=True)
        within = pos - starts[seg]
        # Read straight out of the carry rather than through a ``[R, width]``
        # copy of it: the widest legal set in the block was a second
        # data-dependent size, and the rectangle it sized was only ever read one
        # packed row at a time anyway.
        flat_tids = tids.view(-1)[rows[seg] * self.k + within]

        # One hand per candidate rather than per round: the 56-bit mask is the
        # cheapest thing in the tick and ``materialise`` wants them aligned.
        hands = hand.index_select(0, seg)
        cards = materialise(hands, flat_tids, dt=self.table)
        feats = action_features(hands, flat_tids, cards=cards, dt=self.table)
        assert feats.shape[-1] == ACTION_DIM

        if self.chooser is None:
            taken, logp = self._ask_play(groups, obs, feats, seg, counts, turn)
        else:
            taken, logp = self.chooser(PlayContext(
                state=state, rows=rows, rounds=rounds.index_select(0, rows),
                turn=turn, obs=obs, feats=feats, cards=cards, tids=flat_tids,
                seg=seg, counts=counts, groups=groups,
                ask=lambda: self._ask_play(groups, obs, feats, seg, counts, turn)))
        # A forced move is not a decision: with one legal action the reference
        # takes it without yielding, and roughly two thirds of turns are like
        # that.  Pinning the index makes the actor's answer irrelevant there too.
        forced = counts <= 1
        taken = torch.where(forced, torch.zeros_like(taken), taken)
        if rec is not None:
            rec.write(PLAY, self._records(turn) & ~forced,
                      rounds.index_select(0, rows), turn,
                      position, logp, taken.to(torch.int32),
                      tids=flat_tids, count=counts, seg=seg, within=within)

        chose = starts + taken
        move_of = candidate_fields(flat_tids.index_select(0, chose), dt=self.table)

        # combo_type 0 is the pass, and the reference answers it with the same
        # ``collect`` the trick owner reaches above.  The engine's transitions are
        # whole-batch masked writes, so the answers go back up to [B] here.
        passing = move_of["combo_type"] == 0
        state.player_pass(_spread(passing, rows, b))
        state.play(_spread(cards.index_select(0, chose), rows, b),
                   _spread(move_of["combo_type"], rows, b),
                   _spread(move_of["combo_rank"], rows, b),
                   _spread(move_of["combo_length"], rows, b),
                   wish=_spread(move_of["mahjong_wish"].to(torch.int8), rows, b, -1),
                   mask=_spread(~passing, rows, b))

    # ------------------------------------------------------- the padded tick

    def _tick_padded(self, arena: "_Arena", rounds: Tensor,
                     rec: _Recorder | None, groups: "_Groups") -> None:
        """:meth:`_tick` at bucketed sizes, region by region.

        The same five micro-steps in the same order, cut where the sizes are:
        each region is replayed at the first ladder step that holds it, and
        everything a region reads or writes outlives the tick, which is what
        makes a replay legal.  The rows past the real ones point at the sink
        round, so the extra work lands somewhere nobody reads.

        Only three things are left eager.  The two noise draws, because a
        replayed variate is a replayed number.  The recorder, because its buffers
        belong to the wave and an iteration holds every wave's rollout at once.
        And the micro-step order itself, which is Python and always was.
        """
        g = self._graphs
        g.draw()
        g.run("skip", 0, 0)
        for side in range(self.n_sides):
            n = groups.side_size(PHASE_TICHU, side)
            if n:
                g.run("tichu", side, n)
                # Recorded at the bucket too: a real-sized slice is a new shape,
                # i.e. an XLA compile, every tick.  Padded rows are the sink's.
                if rec is not None:
                    self._record_tichu(side, g.bucket("tichu", side, n), groups,
                                       rounds, rec)
                    g.cut()
        g.run("collect", 0, 0)
        for side in range(self.n_sides):
            if groups.side_size(PHASE_ENUMERATE, side):
                g.run("enum", side, groups.side_size(PHASE_ENUMERATE, side))
        for side in range(self.n_sides):
            n, packed = groups.side_size(PHASE_PLAY, side), groups.packed_at(side)
            if not n:
                continue
            g.run("play_state", side, n)
            # A side at PLAY with no candidate between its rounds cannot happen —
            # each of them enumerated last tick and every state has at least the
            # pass — and if it ever did, the eager tick answers it the same way:
            # ``if groups.total`` guards the whole play block there too.
            if packed:
                g.run("play_cand", side, packed)
                if rec is not None:
                    self._record_play(side, g.bucket("play_state", side, n),
                                      g.bucket("play_cand", side, packed),
                                      groups, rounds, rec)
                    g.cut()
                g.run("play_apply", side, n)
        g.run("phase", 0, 0)

    # ---- the regions.  Each takes a bucket and reads nothing else that moves.

    def _region_skip(self, _n: int) -> None:
        arena = self._arena_cache
        state, phase = arena.state, arena.phase
        at = phase == PHASE_SKIP
        skipping = at & _seat_of(state.finish, state.turn.long())
        state.skip_seat(skipping)
        arena.nxt.copy_(torch.where(at & ~skipping, arena.const[PHASE_TICHU], phase))

    def _region_collect(self, _n: int) -> None:
        arena = self._arena_cache
        state, phase = arena.state, arena.phase
        at = phase == PHASE_COLLECT
        collecting = (at & (state.trick_type != 0)
                      & (state.turn.long() == state.trick_owner))
        state.player_pass(collecting)
        arena.nxt.copy_(torch.where(
            at, torch.where(collecting, arena.const[PHASE_SKIP],
                            arena.const[PHASE_ENUMERATE]), arena.nxt))

    def _region_phase(self, _n: int) -> None:
        """The transitions the three row-keyed micro-steps do not make.

        They are ``where``s over disjoint predicates on the register as it stood
        at the top of the tick, so they do not care whether the micro-step they
        belong to ran — which is what lets them all sit here, in the one region
        that runs every tick whatever the buckets are.
        """
        arena = self._arena_cache
        phase, nxt, const = arena.phase, arena.nxt, arena.const
        nxt.copy_(torch.where(phase == PHASE_TICHU, const[PHASE_COLLECT], nxt))
        nxt.copy_(torch.where(phase == PHASE_ENUMERATE, const[PHASE_PLAY], nxt))
        nxt.copy_(torch.where(phase == PHASE_PLAY, const[PHASE_SKIP], nxt))
        phase.copy_(torch.where(arena.state.is_over(), const[PHASE_OVER], nxt))

    def _region_tichu(self, side: int, r: int) -> None:
        arena, buf = self._arena_cache, self._graphs.side(side)
        state = arena.state
        rows = arena.rows[self.n_sides * PHASE_TICHU + side, :r]
        sub = state.select(rows, _TICK_FIELDS)
        turn = state.turn.long().index_select(0, rows)
        obs = encode_state(sub, turn)
        eligible = _tichu_eligible(sub.grand_calls, sub.tichu_calls, sub.played, turn)
        answer, logp = self.sides[side].tichu(obs, turn, noise=buf.t_noise[:r])
        state.call_tichu(_spread(eligible & answer, rows, arena.width))
        buf.t_turn[:r].copy_(turn)
        buf.t_eligible[:r].copy_(eligible)
        buf.t_answer[:r].copy_(answer)
        buf.t_logp[:r].copy_(logp)
        if self.record:
            seen = _seat_plane(sub.hands, turn)
            buf.t_view[:r].copy_(seen)
            _fill_trace(buf.t_trace, position_of(sub, turn, view=seen), r)

    def _region_enum(self, side: int, r: int) -> None:
        arena = self._arena_cache
        rows = arena.rows[self.n_sides * PHASE_ENUMERATE + side, :r]
        turn = arena.state.turn.long().index_select(0, rows)
        self._enumerate(arena.state, rows, turn, arena.tids, arena.count)
        # The sink round carries whatever its empty hand enumerated to, and a
        # padded play row reads its count.  Pinned at zero here, once, so that
        # every padded row owns no candidates and the packing skips it.
        arena.count[-1:].zero_()

    def _region_play_state(self, side: int, r: int) -> None:
        arena, buf = self._arena_cache, self._graphs.side(side)
        state = arena.state
        rows = arena.rows[self.n_sides * PHASE_PLAY + side, :r]
        sub = state.select(rows, _TICK_FIELDS)
        turn = state.turn.long().index_select(0, rows)
        obs = encode_state(sub, turn)
        seen = _seat_plane(sub.hands, turn)
        buf.p_rows[:r].copy_(rows)
        buf.p_turn[:r].copy_(turn)
        buf.p_hand[:r].copy_(seen)
        # Zeroed first: the packed region reads the whole column, and past this
        # bucket it would otherwise still hold a wider tick's counts.
        buf.p_counts.zero_()
        buf.p_counts[:r].copy_(arena.count.index_select(0, rows))
        buf.p_zs[:r].copy_(self.sides[side].play_state(obs))
        if self.record:
            _fill_trace(buf.p_trace, position_of(sub, turn, view=seen), r)

    def _region_play_cand(self, side: int, c: int) -> None:
        arena, buf = self._arena_cache, self._graphs.side(side)
        counts = buf.p_counts
        # The trailing state is where every padded candidate lives.  Sized so the
        # block is never empty, which is what keeps a segment offset in range,
        # and clamped so a total that somehow overran its bucket cannot make the
        # segment bounds run backwards.
        counts[-1:].zero_()
        counts[-1:].copy_((c - counts.sum()).clamp(min=1).reshape(1))
        starts = taken_offsets(counts, 0)
        ends = starts + counts
        pos = arange(c, self.device)
        seg = torch.searchsorted(ends, pos, right=True).clamp(max=counts.numel() - 1)
        within = pos - starts[seg]
        flat = (buf.p_rows[seg] * self.k + within).clamp(max=arena.tids.numel() - 1)
        tids = arena.tids.view(-1)[flat]

        hands = buf.p_hand[seg]
        cards = materialise(hands, tids, dt=self.table)
        feats = action_features(hands, tids, cards=cards, dt=self.table)
        logits = self.sides[side].play_logits(buf.p_zs, feats, seg, counts.numel())
        taken, logp = self.sides[side].play_pick(logits, seg, counts,
                                                 buf.c_noise[:c])
        # The forced pin moves here rather than into the apply region because the
        # recorder reads it, and the recorder runs between the two.
        forced = counts <= 1
        buf.p_forced.copy_(forced)
        buf.p_taken.copy_(torch.where(forced, torch.zeros_like(taken), taken))
        buf.p_logp.copy_(logp)
        buf.p_starts.copy_(starts)
        buf.c_tids[:c].copy_(tids)
        buf.c_cards[:c].copy_(cards)
        buf.c_seg[:c].copy_(seg)
        buf.c_within[:c].copy_(within)

    def _region_play_apply(self, side: int, r: int) -> None:
        arena, buf = self._arena_cache, self._graphs.side(side)
        state, w = arena.state, arena.width
        rows = arena.rows[self.n_sides * PHASE_PLAY + side, :r]
        # A padded row owns no candidate, so its pick is its block's start, which
        # is the trailing state's; the clamp is what keeps that a read of the
        # buffer rather than a read past it.
        chose = (buf.p_starts[:r] + buf.p_taken[:r]).clamp(
            max=buf.c_tids.numel() - 1)
        move_of = candidate_fields(buf.c_tids.index_select(0, chose), dt=self.table)
        passing = move_of["combo_type"] == 0
        state.player_pass(_spread(passing, rows, w))
        state.play(_spread(buf.c_cards.index_select(0, chose), rows, w),
                   _spread(move_of["combo_type"], rows, w),
                   _spread(move_of["combo_rank"], rows, w),
                   _spread(move_of["combo_length"], rows, w),
                   wish=_spread(move_of["mahjong_wish"].to(torch.int8), rows, w, -1),
                   mask=_spread(~passing, rows, w))

    # ---- what the recorder is handed, which is all of it persistent

    def _record_tichu(self, side: int, r: int, groups: "_Groups",
                      rounds: Tensor, rec: _Recorder) -> None:
        buf = self._graphs.side(side)
        turn = buf.t_turn[:r]
        rows = groups.side_rows(PHASE_TICHU, side)[:r]
        rec.write(TICHU, buf.t_eligible[:r] & self._records(turn),
                  rounds.index_select(0, rows), turn,
                  _read_trace(buf.t_trace, r, buf.t_view[:r]),
                  buf.t_logp[:r], buf.t_answer[:r].to(torch.int32))

    def _record_play(self, side: int, r: int, c: int, groups: "_Groups",
                     rounds: Tensor, rec: _Recorder) -> None:
        buf = self._graphs.side(side)
        turn = buf.p_turn[:r]
        rows = groups.side_rows(PHASE_PLAY, side)[:r]
        rec.write(PLAY, self._records(turn) & ~buf.p_forced[:r],
                  rounds.index_select(0, rows), turn,
                  _read_trace(buf.p_trace, r, buf.p_hand[:r]),
                  buf.p_logp[:r], buf.p_taken[:r].to(torch.int32),
                  tids=buf.c_tids[:c], count=buf.p_counts[:r],
                  seg=buf.c_seg[:c], within=buf.c_within[:c])

    # ------------------------------------------------------------- capturing

    def _capture(self, b: int) -> None:
        """Build the ladders the wave just played measured, then take the graphs.

        Everything here happens once, before the second wave: the ladders come
        off the first wave's shape log, the buffers are allocated at the top of
        each one, and the regions are captured over a scratch position that is
        reset before every pass — a capture records which kernels run and where
        they read, never what they read, so the values are free but the *indices*
        still have to be in range.
        """
        graphs = _TickGraphs(self, b, self._log)
        self._arena_cache = graphs.arena
        self._graphs = graphs
        try:
            graphs.capture()
        except Exception:
            self._graphs = None
            raise

class _Groups:
    """Which rounds are at which micro-step, read off the phase register once.

    The tick's only device-to-host transfer, and it replaced two.  Grouping the
    rounds by phase turns the group *sizes* into a row slice per micro-step, and
    every heavy operation in the tick is gathered down to the rows that asked for
    it.

    The bucket key is ``phase * sides + side``, so within a phase the learner's
    rounds come first and each side's rows are a run of their own.  That is what
    lets :meth:`TensorDriver._ask` hand each policy only its own rows instead of
    running every one of them over all the rows; with no opponent there is one
    bucket per phase and nothing else changes.

    *side* is per round rather than per seat, which is what ``--opponent-pool``
    needs: the seat to move says whether an opponent owns the row at all, and the
    round says which opponent it is.

    The rows are **placed rather than sorted**.  A sort would put every bucket in
    one array at an offset that moves from tick to tick, and a captured region
    cannot read a slice whose offset is data — so each bucket instead gets a
    fixed row of a ``[2 * len(PHASES), width]`` buffer, and ``rank`` (a cumsum of
    the bucket indicator, which is the position a stable sort would have given)
    says where in it a round lands.  What is left over is prefilled with the sink
    round, which is what makes a padded row inert.  It is cheaper than the sort
    it replaced as well.

    The packed totals ride along in the same copy: they are wanted in the same
    tick and a second round trip costs more than the numbers do — on this box a
    scalar read back measures ~0.3 ms, a tenth of what the whole tick is trying
    to be.
    """

    __slots__ = ("rows_buf", "sizes", "packed", "total", "n_sides")

    def __init__(self, phase: Tensor, count: Tensor, side: Tensor,
                 rows_buf: Tensor, sink: int, n_sides: int = 2, probe=NO_PROBE):
        n = n_sides * len(PHASES)
        b = phase.numel()
        width = rows_buf.shape[1]
        key = phase.to(torch.int64) * n_sides + side.to(torch.int64)
        kinds = arange(n, phase.device).unsqueeze(1)
        onehot = key.unsqueeze(0) == kinds                      # [n, B]
        sizes = onehot.sum(dim=1, dtype=torch.int64)
        # Where a stable sort would have put each round inside its own bucket.
        # ``dtype`` spelled out because XLA's ``cumsum`` keeps its input's type
        # where eager upcasts a bool to int64, and the ``- 1`` on what comes back
        # is then a subtraction on a mask, which XLA rejects outright.
        rank = (onehot.cumsum(dim=1, dtype=torch.int32) - 1).gather(
            0, key.unsqueeze(0)).squeeze(0)

        # ``count`` is the enumerate carry, so this reads the packed total of the
        # block the rounds now at PLAY are about to be scored on.  Summed per
        # bucket, because each side's share of it is where the packed axis has to
        # be cut.
        playing = torch.where(phase == PHASE_PLAY, count, torch.zeros_like(count))
        packed = torch.zeros(n, dtype=torch.int64, device=phase.device).index_add_(
            0, key, playing.to(torch.int64))

        rows_buf.fill_(sink)
        rows_buf.view(-1).scatter_(0, key * width + rank, arange(b, phase.device))
        self.rows_buf = rows_buf

        with probe.sync("groups"):
            host = torch.cat([sizes, packed]).tolist()   # the tick's one sync
        self.n_sides = n_sides
        self.sizes, self.packed = host[:n], host[n:]
        base = n_sides * PHASE_PLAY
        self.total = sum(self.packed[base : base + n_sides])

    def side_rows(self, phase: int, side: int) -> Tensor:
        """``[R]`` int64: one side's rounds at *phase*, at a fixed address.

        A view of the placement buffer, so the address and the length are both
        constants — which is what a captured region needs and what makes calling
        this at a *bucket* rather than at the real count the whole padding story.
        """
        return self.rows_buf[self.n_sides * phase + side]

    def side_size(self, phase: int, side: int) -> int:
        """How many rounds one side has at *phase*."""
        return self.sizes[self.n_sides * phase + side]

    def packed_at(self, side: int) -> int:
        """One side's packed candidate total over the rounds it has at PLAY."""
        return self.packed[self.n_sides * PHASE_PLAY + side]

    def rows(self, phase: int, size: int | None = None) -> Tensor:
        """``[R]`` int64: the rounds at *phase*, the learner's first.

        Every side, which the placement does not leave contiguous, so this is a
        concatenation — the eager tick's convenience and not the captured one's,
        which asks for one side at a time through :meth:`side_rows`.
        """
        parts = [self.side_rows(phase, side)[: self.side_size(phase, side)]
                 for side in range(self.n_sides)
                 if self.side_size(phase, side)]
        if len(parts) == 1:
            return parts[0]
        if not parts:
            return self.side_rows(phase, 0)[:0]
        return torch.cat(parts)

    def at(self, phase: int) -> int:
        base = self.n_sides * phase
        return sum(self.sizes[base : base + self.n_sides])


# -------------------------------------------------------------- graph capture

def _backend(device: torch.device):
    """``torch.cuda`` or ``torch.xpu`` for a device that captures, else None.

    The two runtimes expose the same three names — a graph type, a ``graph``
    context manager and a pool handle — so everything below is written once.
    XLA is deliberately not among them: it compiles per shape on its own, which
    is why the padding here is worth having there and the replay is not.
    """
    if device.type not in GRAPH_DEVICES:
        return None
    mod = getattr(torch, device.type, None)
    if mod is None or not hasattr(mod, "graph") or not hasattr(mod, "graph_pool_handle"):
        return None
    return mod


def _new_graph(backend):
    for name in ("CUDAGraph", "XPUGraph"):
        cls = getattr(backend, name, None)
        if cls is not None:
            return cls()
    raise RuntimeError(f"{backend.__name__} exposes no graph type to capture into")


def _with_sink(hands: Tensor, sink: int) -> Tensor:
    """The deal plus the sink round, which is dealt nothing.

    An empty hand is what makes the sink inert with no special case anywhere:
    every seat is finished at the first ``_mark_finished``, so the round is over
    before the first tick and sits in no group from then on.
    """
    if not sink:
        return hands
    return torch.cat([hands, hands.new_zeros((sink,) + hands.shape[1:])])


def _tichu_eligible(grand_calls: Tensor, tichu_calls: Tensor, played: Tensor,
                    turn: Tensor) -> Tensor:
    """Seats that may still announce: neither call made, and no card played."""
    return (~_seat_of(grand_calls, turn) & ~_seat_of(tichu_calls, turn)
            & ~_seat_plane(played, turn).any(dim=1))


class _Arena:
    """The tensors a wave plays in, at addresses a capture can bake in.

    Rebuilt per wave on the eager path, exactly as the state used to be, and
    kept for the whole run on the captured one — which is the difference that
    makes a capture legal at all: a wave that allocated its own state would move
    every buffer a recorded kernel holds the address of.
    """

    __slots__ = ("width", "state", "phase", "nxt", "tids", "count", "const", "rows")

    def __init__(self, width: int, k: int, device: torch.device, n_sides: int = 2):
        self.width = width
        self.state = BatchState.from_hands(
            torch.zeros((width, N_SEATS, N_CARDS), dtype=torch.bool, device=device),
            device=device)
        self.phase = torch.zeros(width, dtype=torch.int8, device=device)
        self.nxt = torch.zeros(width, dtype=torch.int8, device=device)
        # The carry: a round's legal set, from the tick it enumerates to the tick
        # it plays.  Padded to *k* because it has to outlive the tick that filled
        # it; what the head is handed is packed out of this a tick later.
        self.tids = torch.full((width, k), -1, dtype=torch.int32, device=device)
        self.count = torch.zeros(width, dtype=torch.int32, device=device)
        self.const = torch.arange(len(PHASES), dtype=torch.int8, device=device
                                  ).unsqueeze(1).expand(-1, width).contiguous()
        self.rows = torch.zeros((n_sides * len(PHASES), width), dtype=torch.int64,
                                device=device)

    def reset(self, hands: Tensor, sink: int) -> None:
        self.state.refill_(hands)
        self.phase.zero_()
        self.nxt.zero_()
        self.tids.fill_(-1)
        self.count.zero_()
        self.rows.fill_(self.width - 1)
        if sink:
            # Pinned rather than discovered: the sink is over from the first tick
            # either way, and starting it there keeps it out of the SKIP group on
            # the one tick it would otherwise have been in.
            self.phase[-1] = PHASE_OVER


class _ShapeLog:
    """Every size one wave's ticks asked for, per region and per side."""

    __slots__ = ("rows", "packed")

    def __init__(self):
        self.rows: dict = {}
        self.packed: dict = {}

    def add(self, groups: "_Groups", sides: int) -> None:
        for side in range(sides):
            for phase in (PHASE_TICHU, PHASE_ENUMERATE, PHASE_PLAY):
                n = groups.side_size(phase, side)
                if n:
                    self.rows.setdefault((phase, side), []).append(n)
            packed = groups.packed_at(side)
            if packed:
                self.packed.setdefault(side, []).append(packed)


def _fixed_ladder(floor: int, top: int) -> tuple:
    """Doubling edges from *floor*, capped by *top*: no wave has to be measured.

    What an XLA run pads to.  The measured ladder needs one eager wave, and on
    XLA an eager wave compiles every tick it plays.
    """
    floor = min(floor, top)
    edges = []
    while floor < top:
        edges.append(floor)
        floor *= 2
    # 2048 below a top of 2049 is a compile for one row.
    if edges and top - edges[-1] < edges[-1] // 4:
        edges.pop()
    return tuple(edges) + (top,)


def _ladder(samples, budget: int, floor: int, top: int) -> tuple:
    """Bucket edges for one region, fitted to the sizes it was asked for.

    Quantiles of what was measured rather than a geometric sweep of what could
    happen, because the sizes a wave asks for are a *band* and not a range: the
    rounds advance in lockstep, so a tick has most of the batch at four or five
    distinct places and the counts move slowly as rounds finish.  A ladder spread
    evenly over ``[1, B]`` would put half its steps where nothing ever lands and
    none where everything does.

    *top* is always the last edge, so a size the measured wave never showed is
    still covered.  For a row count that is the batch itself and the ladder is
    therefore total; for the packed axis it is the observed maximum with a
    margin, above which the region runs eagerly and counts itself.
    """
    floor = min(floor, top)
    xs = sorted(int(x) for x in samples if x > 0)
    if not xs:
        return (top,)
    edges = {top}
    for i in range(1, budget + 1):
        edges.add(max(floor, xs[min(len(xs) - 1, (i * len(xs)) // budget)]))
    return tuple(sorted(e for e in edges if e <= top))


def _trace_buffers(rows: int, device: torch.device) -> dict:
    """A static buffer per trace column for a captured region to write into.

    ``view`` is not among them: the tichu side keeps its own and the play side
    already holds one in ``p_hand``, which the candidate region reads anyway.
    """
    def z(*shape, dtype=torch.float32):
        return torch.zeros((rows,) + shape, dtype=dtype, device=device)

    return {
        "hands": z(N_SEATS, N_CARDS, dtype=torch.bool),
        "played": z(N_SEATS, N_CARDS, dtype=torch.bool),
        "schupfs": z(N_SEATS, N_SCHUPF_SLOTS, dtype=torch.int8),
        "wish": z(dtype=torch.int8),
        "grand_calls": z(N_SEATS, dtype=torch.bool),
        "tichu_calls": z(N_SEATS, dtype=torch.bool),
        "trick_type": z(dtype=torch.int8),
        "trick_rank": z(dtype=torch.int8),
        "trick_len": z(dtype=torch.int8),
        "trick_owner": z(dtype=torch.int8),
    }


def _fill_trace(buffers: dict, pos: Position, r: int) -> None:
    """A region's positions into its static buffers, column by column."""
    for name, buf in buffers.items():
        buf[:r].copy_(getattr(pos, name))


def _read_trace(buffers: dict, r: int, view: Tensor) -> Position:
    """The same buffers back out as the recorder's :class:`Position`."""
    return Position(view=view, **{name: buf[:r] for name, buf in buffers.items()})


class _SideBuffers:
    """One policy's static tick buffers, at the top of its own ladders.

    Every region ends by copying what the next one — or the eager recorder —
    needs into these.  Nothing in a graph's private memory pool is read after
    another graph replays, and that is the whole reason a single pool can be
    shared across a hundred captures whose replay order is decided by the cards.

    The play side's columns are one row longer than the rows they can hold.  That
    last entry is the state every padded candidate is parked on: it owns the
    padding, so no real block is polluted, no segment comes out empty at the end
    of the table, and its ``p_rows`` slot points at the sink round for the one
    gather that reaches it.
    """

    def __init__(self, rows: int, cands: int, emb: int, sink_round: int,
                 device: torch.device, record: bool):
        def z(*shape, dtype=torch.float32):
            return torch.zeros(shape, dtype=dtype, device=device)

        self.t_turn = z(rows, dtype=torch.int64)
        self.t_eligible = z(rows, dtype=torch.bool)
        self.t_answer = z(rows, dtype=torch.bool)
        self.t_logp = z(rows)
        self.t_noise = z(rows)

        self.p_rows = torch.full((rows + 1,), sink_round, dtype=torch.int64,
                                 device=device)
        self.p_turn = z(rows, dtype=torch.int64)
        self.p_hand = z(rows + 1, N_CARDS, dtype=torch.bool)
        self.p_counts = z(rows + 1, dtype=torch.int64)
        self.p_starts = z(rows + 1, dtype=torch.int64)
        self.p_taken = z(rows + 1, dtype=torch.int64)
        self.p_forced = z(rows + 1, dtype=torch.bool)
        self.p_logp = z(rows + 1)
        self.p_zs = z(rows + 1, emb)

        self.c_tids = z(cands, dtype=torch.int32)
        self.c_cards = z(cands, N_CARDS, dtype=torch.bool)
        self.c_seg = z(cands, dtype=torch.int64)
        self.c_within = z(cands, dtype=torch.int64)
        self.c_noise = z(cands)

        # The trace the eager recorder reads between two regions, per micro-step
        # that records one.  ``p_hand`` above is already the play rows' ``view``,
        # so the play side does not carry a second copy of it.  Nothing at all
        # when the driver is not recording, which is what a frozen evaluation
        # run is.
        self.t_trace = _trace_buffers(rows, device) if record else {}
        self.p_trace = _trace_buffers(rows, device) if record else {}
        self.t_view = z(rows if record else 0, N_CARDS, dtype=torch.bool)

    def scratch(self) -> None:
        """Back to a position every region can be run over without a bad index."""
        for name in ("p_counts", "p_starts", "p_taken", "c_seg", "c_within"):
            getattr(self, name).zero_()
        self.c_tids.fill_(-1)


class _Region:
    """One shape-stable piece of the tick, captured once per step of its ladder.

    *fn* takes a single Python int — the bucket — and must read and write only
    tensors that outlive the tick, because that is exactly what a replay does.
    """

    __slots__ = ("name", "fn", "ladder", "graphs", "replays", "missed")

    def __init__(self, name: str, fn, ladder):
        self.name = name
        self.fn = fn
        self.ladder = tuple(ladder)
        self.graphs: dict = {}
        self.replays = 0
        self.missed = 0

    def bucket(self, n: int):
        for step in self.ladder:
            if n <= step:
                return step
        return None

    def run(self, n: int) -> None:
        step = self.bucket(n)
        graph = self.graphs.get(step)
        if graph is None:
            # Either the ladder ran out — a packed total past its top bucket,
            # which is the only size that has one — or this device does not
            # capture at all.  Padded to the bucket where there is one, so the
            # padding is exercised on every path and not only the captured one.
            if step is None:
                self.missed += 1
            self.fn(n if step is None else step)
            return
        self.replays += 1
        graph.replay()


class _TickGraphs:
    """Every captured region of the tick, and the buffers they read and write.

    Built once, from one wave played eagerly and measured.  What it holds is a
    :class:`_Region` per piece of the tick and a ladder per region, so the
    padding a tick carries is bounded by the gap between two neighbouring steps
    and never by the batch.

    The regions and their keys:

    ==================  ==========================  ============================
    region              key                         what it is
    ==================  ==========================  ============================
    ``skip``            none                        the SKIP micro-step
    ``collect``         none                        the COLLECT micro-step
    ``phase``           none                        the register, and ``is_over``
    ``tichu``           rows at TICHU, per side     gather, encode, head, call
    ``enum``            rows at ENUMERATE, side     the legal set into the carry
    ``play_state``      rows at PLAY, per side      gather, encode, ``z_s``
    ``play_cand``       packed total, per side      pack, features, score, pick
    ``play_apply``      rows at PLAY, per side      the move, back onto the state
    ==================  ==========================  ============================

    Two of those are worth saying out loud.  The play block is **two** regions
    and not one because its per-state work and its per-candidate work are sized
    by different numbers; splitting ``ScorerStack`` at ``encode_state`` is what
    lets their ladders add instead of multiply, and the candidate half reads a
    full-width ``z_s`` buffer so it does not depend on the row count at all.  And
    every region is per *side*, because a capture bakes in the parameters it was
    taken over — a cache keyed on shape alone would hand the second policy the
    first one's weights, silently, with every shape it was keyed on right.

    That last point is what ``--opponent-pool`` costs: the graphs held, and the
    seconds spent capturing them, grow linearly in the number of policies.  The
    *buffers* do not, near enough — a member playing a quarter of the batch shows
    a quarter of the row counts, so its ladders fit inside a quarter of the
    widths a single opponent's did.
    """

    #: Passes before a capture.  Three is the usual recipe: the first reaches
    #: whatever is lazily uploaded, and the allocator wants to have settled on
    #: its block sizes before the capture records the addresses of them.
    WARMUP = 3

    #: How far above the widest packed block a wave showed the top bucket sits.
    #: Above it the region runs eagerly, which is correct and merely slower, so
    #: this only has to cover the ordinary drift between one wave and the next.
    PACKED_MARGIN = 1.5

    #: The fixed packed ladder's top, and a spare bucket above it, in widths.
    #: The opening lead packs 35-39x width at b=2048 (42x seen at b=256); no
    #: other tick measured past 3.2x.
    PACKED_TOP = 48
    PACKED_SPARE = 64

    def __init__(self, driver: "TensorDriver", b: int, log: "_ShapeLog | None"):
        self.driver = driver
        self.device = driver.device
        self.backend = _backend(self.device)
        self.b = b
        self.width = b + 1
        self.weights = driver._weights()
        # On XLA a graph is cut only at a mark, so without one per region the tick
        # is one program keyed on every region's bucket at once: the ladders
        # multiply.  Cut after each region and they add.
        self.cut = mark_step if compiles_per_shape(self.device) else _no_cut
        self.arena = _Arena(self.width, driver.k, self.device, driver.n_sides)
        self.sampling = not all(getattr(s, "greedy", False) for s in driver.sides)

        with torch.no_grad():
            emb = int(driver.sides[0].play_state(
                torch.zeros(1, STATE_DIM, device=self.device)).shape[-1])

        budget = driver.graph_budget
        self.regions: dict = {}
        self._sides: list = []
        for side in range(len(driver.sides)):
            if log is None:
                tichu = enum = play = _fixed_ladder(32, self.width)
                packed = _fixed_ladder(64, self.PACKED_TOP * self.width) + (
                    self.PACKED_SPARE * self.width,)
            else:
                tichu = _ladder(log.rows.get((PHASE_TICHU, side), ()), budget, 32,
                                self.width)
                enum = _ladder(log.rows.get((PHASE_ENUMERATE, side), ()), budget,
                               32, self.width)
                play = _ladder(log.rows.get((PHASE_PLAY, side), ()), budget, 32,
                               self.width)
                packed_seen = log.packed.get(side, ())
                top = int(max(packed_seen, default=64) * self.PACKED_MARGIN) + 1
                packed = _ladder(packed_seen, budget, 64, top)

            self._sides.append(_SideBuffers(
                max(tichu[-1], play[-1]), packed[-1], emb, self.width - 1,
                self.device, driver.record))
            self._add("tichu", side, tichu, driver._region_tichu)
            self._add("enum", side, enum, driver._region_enum)
            self._add("play_state", side, play, driver._region_play_state)
            self._add("play_cand", side, packed, driver._region_play_cand)
            self._add("play_apply", side, play, driver._region_play_apply)

        self.regions[("skip", 0)] = _Region("skip", driver._region_skip, (0,))
        self.regions[("collect", 0)] = _Region("collect", driver._region_collect, (0,))
        self.regions[("phase", 0)] = _Region("phase", driver._region_phase, (0,))

    def _add(self, name: str, side: int, ladder, fn) -> None:
        self.regions[(name, side)] = _Region(
            f"{name}[{side}]", lambda n, side=side, fn=fn: fn(side, n), ladder)

    def side(self, index: int) -> _SideBuffers:
        return self._sides[index]

    def fits(self, b: int, weights: tuple) -> bool:
        """Whether these graphs are the ones this wave may replay.

        The weight identity only matters where something was captured: a
        recorded kernel holds the *address* of the parameters it read, so a
        ``--snapshot-every`` deepcopy invalidates it.  Padding holds no address
        at all, so on XLA the same ladders go on being the right ladders however
        often the frozen side is replaced -- and they have to, because refitting
        them moves every bucket edge and every bucket edge is a compile.
        """
        return b == self.b and (self.backend is None or weights == self.weights)

    def run(self, name: str, side: int, n: int) -> None:
        self.regions[(name, side)].run(n)
        self.cut()

    def bucket(self, name: str, side: int, n: int) -> int:
        """The size *n* ran at: its bucket, or *n* itself past the top."""
        return self.regions[(name, side)].bucket(n) or n

    def covers(self, groups: "_Groups", sides: int) -> bool:
        """Whether every size this tick asks for sits on a ladder.

        Only the packed axis can answer no — a row count's ladder tops out at
        the batch and so is total — and when it does, the *whole tick* goes back
        to the eager path rather than the one region that overran.  A region past
        its top would have to write past buffers every other region reads at a
        fixed address, and a tick that cannot be replayed is worth one Python
        tick, not a second implementation of the play block.  It is rare by
        construction: the top bucket is half again the widest block a whole
        wave of the same size showed.
        """
        for side in range(sides):
            n = groups.packed_at(side)
            if n and self.regions[("play_cand", side)].bucket(n) is None:
                self.regions[("play_cand", side)].missed += 1
                return False
        return True

    def draw(self) -> None:
        """This tick's variates, outside every capture.

        A replayed ``exponential_`` is a replayed *number* — the kernel is
        recorded with the offset it was captured at — so a captured Gumbel would
        deal the same draw to the same candidate on every tick of the run.  Each
        side draws its own column rather than sharing one, so two policies acting
        on different states are not coupled through the index they sit at.
        """
        if not self.sampling:
            return
        for buf in self._sides:
            buf.t_noise.uniform_()
            buf.c_noise.exponential_().log_().neg_()

    def stats(self) -> dict:
        held = sum(len(r.graphs) for r in self.regions.values())
        return {"held": held,
                "replays": sum(r.replays for r in self.regions.values()),
                "eager": sum(r.missed for r in self.regions.values())}

    # ------------------------------------------------------------- capturing

    def capture(self) -> None:
        """Take every graph, once, before the second wave of the run."""
        self._prime()
        if self.backend is None:
            if os.environ.get("TICHU_PRECOMPILE") and compiles_per_shape(self.device):
                self._compile_ladders()
            return                    # padding without replay; see ``_Region.run``
        pool = self.backend.graph_pool_handle()
        for region in self.regions.values():
            for step in region.ladder:
                for _ in range(self.WARMUP):
                    self._scratch()
                    self._call(region, step)
                self._scratch()
                self.backend.synchronize()
                graph = _new_graph(self.backend)
                with self.backend.graph(graph, pool=pool):
                    self._call(region, step)
                region.graphs[step] = graph
        self._scratch()

    def _compile_ladders(self) -> None:
        """XLA: compile every laddered region at every step now, for the persistent cache.

        Cut on both sides, as :meth:`run` cuts it, so each is the same program a
        tick would compile when the cards first reach that step.
        """
        for region in self.regions.values():
            if len(region.ladder) < 2:
                continue          # one step: the first tick compiles it anyway
            for step in region.ladder:
                self._scratch()
                mark_step()
                self._call(region, step)
                mark_step()
        self._scratch()
        mark_step()

    def _call(self, region: _Region, step: int) -> None:
        with torch.no_grad():
            region.fn(step)

    def _prime(self) -> None:
        """Everything lazily uploaded, uploaded before anything is captured.

        A capture that grows one of these allocates its backing tensor inside the
        graph's private pool, and the cache would then hand the *next* region a
        pointer into memory some other graph has since been given: silent, and
        only under ``--graphs``.  The row
        :func:`~tichubot.game.tensor_engine.arange` hands out is the one that
        really grows, so it is grown past the widest thing any tick can ask for;
        the rest are ``lru_cache``s that one eager pass over every region fills.
        """
        widest = max([self.width, 1024]
                     + [buf.c_tids.numel() for buf in self._sides])
        arange(widest, self.device)
        get_device_table(self.device)
        for region in self.regions.values():
            self._scratch()
            self._call(region, region.ladder[0])
        self._scratch()

    def _scratch(self) -> None:
        """A position every region can run over without an index going out of range.

        A capture records which kernels run and where they read, never what they
        read, so the *values* here are free.  The indices are not: one gathered
        out of a scratch buffer still has to be in range, or what the capture
        records is a device-side assert.  Zeroed counts and rows that all point
        at the sink round are what guarantee it.
        """
        self.arena.reset(torch.zeros_like(self.arena.state.hands), sink=1)
        for buf in self._sides:
            buf.scratch()

def _no_cut() -> None:
    pass


def _join(parts: list) -> tuple:
    """Every side's answers back into one column each, in the grouped row order."""
    if len(parts) == 1:
        return parts[0]
    return tuple(torch.cat(columns) for columns in zip(*parts))


def _spread(values: Tensor, rows: Tensor, b: int, fill=0) -> Tensor:
    """``[R, ...]`` answers back up to ``[B, ...]``, *fill* everywhere else.

    :class:`~tichubot.game.tensor_engine.BatchState`'s transitions are masked
    whole-batch writes — that is what keeps them free of data-dependent shapes —
    so the rounds a micro-step gathered have to be scattered back before the
    engine will take them.  The fill lands only on rounds the mask discards.
    """
    out = torch.full((b,) + values.shape[1:], fill, dtype=values.dtype,
                     device=values.device)
    return out.index_copy_(0, rows, values)


def _autocasting(module) -> bool:
    """Whether a half autocast region is open over *module*'s device.

    Asked at actor construction, which happens inside the region — see
    ``rl/ppo/ppo.autocast``.  It is the same question a TPU raises and the same
    answer: under autocast a float32 parameter names the storage and not the
    arithmetic, so the play head's declared dtype stops being evidence about
    what actually ran.
    """
    for parameter in module.parameters():
        kind = parameter.device.type
        return (torch.is_autocast_enabled(kind)
                and torch.get_autocast_dtype(kind) is not torch.float32)
    return False


def _static_shapes(module) -> bool:
    """Whether *module*'s parameters live on a device that compiles per shape."""
    for parameter in module.parameters():
        return parameter.device.type in STATIC_SHAPE_DEVICES
    return False


def _seat_of(field: Tensor, seat: Tensor) -> Tensor:
    """``field[b, seat[b]]`` for a ``[B, 4]`` field."""
    return field.gather(1, seat.unsqueeze(1)).squeeze(1)


def _seat_plane(field: Tensor, seat: Tensor) -> Tensor:
    """``field[b, seat[b]]`` for a ``[B, 4, 56]`` field."""
    return field.gather(1, seat.view(-1, 1, 1).expand(-1, 1, field.shape[2])).squeeze(1)


def rollout(actor: TensorActor, seeds, assign=None, **kwargs) -> Wave:
    """One wave, one call — the tensor path's answer to ``env.rollout``."""
    return TensorDriver(actor, **kwargs).run(seeds, assign)
