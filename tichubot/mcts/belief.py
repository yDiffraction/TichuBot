"""How likely each hypothesised deal is, given how the other seats have played.

:mod:`tichubot.mcts.determinize` says which deals are *possible*; this says
which are *likely*.  The question is Bayes' rule with the loaded policy standing
in for the likelihood::

    P(deal | history)  proportional to  P(history | deal) * P(deal)

The prior is uniform over consistent deals, so all the work is in the
likelihood: replay the round under each hypothesis and multiply the probability
the policy assigns to the move each *other* seat actually made.  A hypothesis
that would have made a seat play differently is one that seat probably does not
have.

Three things are worth naming.

**Only the other seats are scored.**  The observer's own decisions are what the
belief is conditioned on, not evidence about the deal.

**Only plays and tichu announcements.**  A hypothesis fixes the hands *after*
the exchange, and neither the grand tichu (decided on eight of fourteen
pre-exchange cards) nor the exchange itself (which would need to know what the
two opponents passed each other, which is never shown) is a function of that.
They are applied and not scored.

**Forced turns score nothing**, and which turns those are depends on the
hypothesis -- a bare pass is forced for a hand with nothing to answer with and a
choice for one that could bomb.  That is the whole reason the log has to carry
the forced plays: the recorders drop them, and here they cannot be dropped in
advance, only recognised per hypothesis.

Two rules constraints fall out of the replay rather than being checked up front,
and both are real information: a seat that **passed under a wish** it could have
satisfied is impossible, because ``_apply_wish_filter`` would not have offered
it the pass, and so is any hypothesis whose legal set does not contain the move
that was made.  Both come out as ``-inf``, and cost nothing extra -- the legal
set had to be enumerated to score the move anyway.

The replay is one batch.  Every public scalar -- whose turn it is, what is on
the trick, who has finished -- is a function of the *action sequence*, which is
the same in every row, so only ``hands`` differs and the loop that drives it is
plain Python reading row zero.  What is batched is everything that depends on
the hand: the enumeration, the encoding and the forward pass.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import Tensor

from tichubot.actions.canonical import CanonicalAction
from tichubot.actions.encode import canonical_to_vector
from tichubot.actions.enumerate import enumerate_legal_actions
from tichubot.actions.tensor_encode import action_features
from tichubot.actions.tensor_moves import (
    MAX_CANDIDATES,
    candidate_fields,
    enumerate_moves,
    get_device_table,
    materialise,
)
from tichubot.data.preprocess import pre_round_tichu
from tichubot.env.tensor_env import _TICK_FIELDS
from tichubot.eval.simulate import STEP_CAP
from tichubot.game.cards import CARD_ORDER, ORDER
from tichubot.game.tensor_engine import CARD_VALUE_NP, N_CARDS, N_SEATS, BatchState
from tichubot.game.state import get_state
from tichubot.game.tensor_state import encode_state
from tichubot.mcts.determinize import Hypotheses, constraints, mask_of, sample_hands
from tichubot.mcts.log import Observation
from tichubot.rl.bc import segment_logsumexp, taken_offsets

__all__ = ["Belief", "weigh", "top_k", "believe", "weigh_python", "root_state",
           "action_key", "heads_device", "N_VALUES"]

N_VALUES = 17

#: Combo types whose *suit* is part of the action's identity, so a move of one
#: is matched on its literal cards rather than on the values it uses.  Singles
#: because the reference enumerates one per card (``engine.py``'s free lead
#: offers G5 and S5 separately), straight-flush bombs because suit is what makes
#: them bombs.  Everywhere else ``get_moves`` collapses suit-equivalent moves
#: onto one representative per rank, and *which* card that is depends on the
#: hand -- so a hypothesis that hands a seat a lower copy of a rank it played
#: would fail an exact comparison for no reason at all.
SUIT_IS_IDENTITY = (1, 8)

#: How many packed candidate rows :class:`_Deferred` holds before it runs what
#: it has.  A whole history at ``n_samples = 2048`` is a few hundred megabytes
#: of candidate features, which is worth two forward passes rather than one.
SCORE_ROWS = 1 << 18

#: What :func:`_view` gathers: a tick's own fields, and ``turn`` -- which the
#: driver keeps beside its gathers and this path reads ``batch_size`` off.
_VIEW_FIELDS = _TICK_FIELDS + ("turn",)


@dataclass
class Belief:
    """Hypothesised deals, with what the history says about each."""

    hands: Tensor        # [n, 4, 56] bool, the current hands
    gifts: Tensor        # [n, 4] int8, see Hypotheses.gifts
    logl: Tensor         # [n] float32, -inf where the history is impossible
    weight: Tensor       # [n] float32, softmax over logl; sums to 1
    #: The replayed position, one round per hypothesis, at the last logged ply.
    #: The two steps the rules settle on their own -- stepping over a seat that
    #: is out, and the owner passing to collect -- are deliberately *not*
    #: applied: :meth:`~tichubot.env.tensor_env.TensorDriver.run_from` opens
    #: with exactly those, so doing them here would do them twice.
    state: BatchState
    #: How many plies contributed a log-probability.
    scored: int = 0

    def __len__(self) -> int:
        return int(self.hands.shape[0])

    @property
    def possible(self) -> Tensor:
        return torch.isfinite(self.logl)


def believe(obs: Observation, heads, *, n_samples: int = 2048,
            n_keep: int = 128, generator=None, device=None) -> Belief:
    """Sample, weigh, keep the best: the whole belief in one call."""
    device = heads_device(heads, device)
    hyp = sample_hands(obs, n_samples, generator=generator, device=device)
    return top_k(weigh(obs, hyp, heads, device=device), n_keep)


def heads_device(heads, device=None):
    """*device*, or wherever the heads are.

    Asked rather than defaulted to the CPU, because everything here hands
    tensors straight to the heads and a mismatch is an error several frames
    later rather than here.
    """
    if device is not None:
        return torch.device(device)
    return next(heads.play.parameters()).device


# ------------------------------------------------------- identifying a move

def _value_counts(cards) -> tuple[int, ...]:
    """``[17]``: how many cards of each value a card-index iterable holds."""
    out = [0] * N_VALUES
    for card in cards:
        out[int(CARD_VALUE_NP[int(card)])] += 1
    return tuple(out)


def action_key(action: CanonicalAction) -> tuple:
    """What identifies a move independently of which hand it came out of.

    The values it consumes and every scalar :class:`CanonicalAction` carries --
    but not the suits, except for the two families where the reference treats
    suit as part of the action (:data:`SUIT_IS_IDENTITY`).

    The point is that the *same* move has to be findable in a legal set
    enumerated from a *different* hand.  ``get_moves`` offers the lowest
    ``CARD_TO_IDX`` copy of each rank, so a pair of fives played out of a hand
    holding two of them and the same pair out of a hand holding three are two
    different card sets and one move; ``engine.canonical_suits`` exists for
    exactly this reason on the recorded-data side.
    """
    cards = tuple(action.cards) if action.combo_type in SUIT_IS_IDENTITY else ()
    return (action.combo_type, action.combo_rank, action.combo_length,
            action.phoenix_role, action.phoenix_substitute_rank,
            action.mahjong_wish, _value_counts(action.cards), cards)


@lru_cache(maxsize=None)
def _value_onehot(device: torch.device) -> Tensor:
    """``[56, 17]`` float32: the matmul behind :func:`_value_counts`, batched."""
    out = torch.zeros(N_CARDS, N_VALUES, device=device)
    out[torch.arange(N_CARDS), torch.from_numpy(CARD_VALUE_NP).long()] = 1.0
    return out


def _candidate_hits(action: CanonicalAction, cards: Tensor, tids: Tensor,
                    table) -> Tensor:
    """``[N]`` bool: which packed candidates *are* the move that was made.

    :func:`action_key`, evaluated over a whole packed candidate block at once.
    """
    fields = candidate_fields(tids, dt=table)
    hit = (tids >= 0)
    for name, want in (("combo_type", action.combo_type),
                       ("combo_rank", action.combo_rank),
                       ("combo_length", action.combo_length),
                       ("phoenix_role", action.phoenix_role),
                       ("phoenix_substitute_rank", action.phoenix_substitute_rank),
                       ("mahjong_wish", action.mahjong_wish)):
        hit &= fields[name] == want
    values = cards.to(torch.float32) @ _value_onehot(cards.device)
    want_values = torch.as_tensor(_value_counts(action.cards),
                                  dtype=torch.float32, device=cards.device)
    hit &= (values == want_values).all(dim=1)
    if action.combo_type in SUIT_IS_IDENTITY:
        hit &= (cards == mask_of(action.cards, cards.device)).all(dim=1)
    return hit


# ---------------------------------------------------------------- the replay

def root_state(obs: Observation, hyp: Hypotheses, device=None) -> BatchState:
    """The position every hypothesis replays from: the top of the first trick.

    A hypothesis is about the hands *now*; the round has to be replayed from
    where it began, and a card leaves a hand only by being played, so a seat's
    post-exchange hand is its hypothesised one plus what it has played.
    """
    con = constraints(obs)
    post = con.post_exchange(hyp.hands.to(device))
    sizes = post.sum(dim=2)
    if int(sizes.min()) != 14 or int(sizes.max()) != 14:
        raise ValueError(
            f"post-exchange hands of {int(sizes.min())}..{int(sizes.max())} "
            "cards; a hypothesis has to account for every card its seat held")

    state = BatchState.from_hands(post, device=device)
    calls = torch.as_tensor([bool(c) for c in obs.root.grand_tichu_calls],
                            dtype=torch.bool, device=state.device)
    state.grand_calls.copy_(calls.expand_as(state.grand_calls))
    # Only the one slot either encoder reads: schupfs[g][1] is what g passed two
    # seats on, which is the card its partner was handed.
    gifts = hyp.gifts.to(state.device)
    for giver in range(N_SEATS):
        state.schupfs[:, giver, 1] = gifts[:, (giver + 2) % N_SEATS]
    state.start_play()
    return state


def weigh(obs: Observation, hyp: Hypotheses, heads, *, device=None,
          k: int = MAX_CANDIDATES, check: bool = True) -> Belief:
    """Replay the log under every hypothesis and score the other seats' moves.

    The walk and the scoring are two passes, not one.  Applying a ply is public
    -- it is the same action in every row -- so the loop below never needs a
    network to advance, and what it does instead is *collect* the states and
    candidate blocks the likelihood will be read off.  One forward for the whole
    history then replaces one per ply, which on a card is the difference between
    forty launches of a few hundred rows and one of a few tens of thousands; see
    :class:`_Deferred`.

    Three other things the loop does not do, each of which it used to:

    * **Read the state a scalar at a time.**  Whose turn it is, what is on the
      trick, who is out and who may still announce are all functions of the
      action sequence and so identical in every row -- and asking for them one
      by one was five device-to-host syncs a step, on top of the duplicate-
      candidate check's sixth.  :func:`_control` asks once and the check is
      accumulated and read at the end.
    * **Score the observer's own plies.**  Their log-probability is not evidence
      about the deal and was thrown away; only *legality* is wanted there, and
      the observer holds the same cards in every hypothesis, so a one-row slice
      answers it for the whole batch.
    * **Carry hypotheses the history has already ruled out.**  A row that is
      dead stays dead, so once enough of them are, the enumeration, the encoding
      and the forward are taken over the survivors instead -- see
      :func:`_survivors`.  The state stays full width, because what comes back
      is numbered in the caller's rows.
    """
    obs.validate()
    _check_opening(obs)
    state = root_state(obs, hyp, heads_device(heads, device))
    n = state.batch_size
    table = get_device_table(state.device)

    alive = torch.ones(n, dtype=torch.bool, device=state.device)
    live: Tensor | None = None          # None is "every row", and costs no gather
    defer = _Deferred(heads, n, state.device, check=check)
    scored = 0

    plies = [ply for ply in obs.log if ply.kind in ("tichu", "play")]
    cursor = 0
    for _ in range(6 * STEP_CAP):
        if cursor == len(plies):
            break
        turn, trick_type, trick_owner, finish, eligible, left = _control(
            state, alive)
        live = _survivors(alive, left, live, n)
        player = turn

        # ---- step over a seat that is out, exactly as the reference's loop
        # opens.  A finished seat still comes around in the turn order.
        if finish[player]:
            state.skip_seat()
            continue

        # ---- the tichu ask, before the collect check: a seat may announce on
        # the turn it is forced to pass, which is why the reference asks here.
        if eligible[player]:
            ply = _expect(plies, cursor, "tichu", player)
            cursor += 1
            announced = bool(ply.action)
            if ply.seat != obs.seat:
                defer.tichu(state, player, announced, alive, live)
                scored += 1
            if announced:
                state.call_tichu()
            # The ask and the play are two plies, and an observation taken at a
            # play decision has the first and not the second.
            if cursor == len(plies):
                break

        # ---- the trick is back with its owner, so the owner passing awards it.
        if trick_type != 0 and player == trick_owner:
            state.player_pass()
            continue

        ply = _expect(plies, cursor, "play", player)
        cursor += 1
        if ply.seat == obs.seat:
            matched = _own_matched(state, player, ply.action, table, k)
        else:
            matched = defer.play(state, player, ply.action, table, k, alive,
                                 live)
            scored += 1
        alive = alive & matched
        _apply(state, player, ply.action)
    else:
        raise RuntimeError(
            f"the log did not replay in {6 * STEP_CAP} steps; {cursor} of "
            f"{len(plies)} plies were consumed")

    _check_arrival(obs, state)
    logl = torch.where(alive, defer.finish(),
                       torch.full((n,), float("-inf"), device=state.device))
    return Belief(hands=hyp.hands.to(state.device),
                  gifts=hyp.gifts.to(state.device), logl=logl,
                  weight=_weights(logl), state=state, scored=scored)


def _control(state: BatchState, alive: Tensor) -> tuple:
    """The public scalars the replay branches on, in one host read.

    Every one of them is a function of the *action sequence*, which is the same
    in every row, so row zero is the whole batch.  The eligibility test is taken
    for all four seats rather than for the seat on turn, because the seat on
    turn is one of the numbers being read -- and the point of this is that there
    is exactly one read.

    How many hypotheses are still possible rides along, which is why
    :func:`_survivors` is asked at the top of a step rather than at the bottom
    of the one before it: a compaction decision one ply late is free, and a
    second transfer to make it on time is not.
    """
    eligible = (~state.grand_calls[0] & ~state.tichu_calls[0]
                & ~state.played[0].any(dim=1))
    head = torch.cat([state.turn[:1].to(torch.int64),
                      state.trick_type[:1].to(torch.int64),
                      state.trick_owner[:1].to(torch.int64),
                      state.finish[0].to(torch.int64),
                      eligible.to(torch.int64),
                      alive.sum().reshape(1).to(torch.int64)]).tolist()
    return head[0], head[1], head[2], head[3:7], head[7:11], head[11]


def _survivors(alive: Tensor, left: int, live: Tensor | None,
               n: int) -> Tensor | None:
    """The rows still possible, or None while nearly all of them are.

    Compacting costs a gather at every later ply and saves the enumeration, the
    encoding and the forward over the rows it drops, so it is worth doing when
    the pool has actually thinned and not merely lost a row.
    """
    width = n if live is None else live.numel()
    if left > width * 3 // 4:
        return live
    return torch.nonzero(alive, as_tuple=False).flatten()


def _check_arrival(obs: Observation, state: BatchState) -> None:
    """The replay has to land on the position the observation describes.

    The public half of it, which is the half a log can be wrong about: the
    played areas and the observer's own hand.  Not the trick or the turn --
    those the replay deliberately leaves one collect short, see
    :attr:`Belief.state`.

    Worth checking because the failure it catches is silent otherwise.  A log
    that stops three plies early replays perfectly well; it just replays to a
    different position than the one the search is about to be asked about, and
    the belief would be a belief about that other position.
    """
    played = torch.stack([mask_of(obs.played(seat), state.device)
                          for seat in range(N_SEATS)])
    if not torch.equal(state.played[0], played):
        missing = int((played ^ state.played[0]).sum())
        raise ValueError(
            f"the log replays to a position whose played area differs from "
            f"the observation's in {missing} cards; the two are not of the "
            "same moment")
    own = mask_of(obs.hand, state.device)
    if not bool((state.hands[:, obs.seat] == own).all()):
        raise ValueError(
            "the log replays to a position where the observer holds different "
            "cards than the observation says it does")


def _check_opening(obs: Observation) -> None:
    """The grand calls the log records are the ones the observation carries."""
    for ply in obs.log:
        if ply.kind == "grand" and bool(ply.action) != bool(
                obs.root.grand_tichu_calls[ply.seat]):
            raise ValueError(
                f"the log has seat {ply.seat} calling grand tichu "
                f"{bool(ply.action)}, the observation has "
                f"{bool(obs.root.grand_tichu_calls[ply.seat])}")


def _expect(plies, cursor: int, kind: str, seat: int):
    """The next ply, which the rules say has to be *kind* from *seat*."""
    if cursor >= len(plies):
        raise ValueError(
            f"the log ends where a {kind} from seat {seat} was due; a replay "
            "needs every ply, the forced ones included")
    ply = plies[cursor]
    if ply.kind != kind or ply.seat != seat:
        raise ValueError(
            f"ply {cursor} is a {ply.kind} from seat {ply.seat}, but the rules "
            f"put a {kind} from seat {seat} there")
    return ply


def _view(state: BatchState, rows: Tensor | None) -> BatchState:
    """The state as the encoders and the move table see it, over *rows*.

    ``None`` is every row and costs nothing, which is the case that holds while
    the history has ruled nothing out.  The gather names the fields a tick reads
    -- the two card planes, the exchange, the calls and the trick scalars, plus
    ``turn`` for :attr:`BatchState.batch_size` to be readable off it -- so the
    two ``[m, 4, 56]`` planes no encoder touches are not copied.
    """
    return state if rows is None else state.select(rows, _VIEW_FIELDS)


def _legal(view: BatchState, seat: int, action: CanonicalAction, table,
           k: int) -> dict:
    """*seat*'s legal set under every row of *view*, and where *action* sits.

    Packed, as everywhere else on this path: one row per candidate of any
    hypothesis, rather than an ``[m, widest]`` rectangle that is mostly padding.
    """
    device = view.device
    m = view.batch_size
    hand = view.hands[:, seat]
    cand = enumerate_moves(hand, view.trick_type, view.trick_rank,
                           view.trick_len, view.wish, k=k, dt=table)
    counts = cand.count
    total = int(counts.sum())
    starts = taken_offsets(counts, 0)
    pos = torch.arange(total, device=device)
    seg = torch.searchsorted(starts + counts.long(), pos, right=True)
    within = pos - starts[seg]
    tids = cand.tids.reshape(-1)[seg * cand.tids.shape[1] + within]

    hands = hand.index_select(0, seg)
    cards = materialise(hands, tids, dt=table)
    hit = _candidate_hits(action, cards, tids, table)
    found = torch.zeros(m, dtype=torch.int32, device=device).index_add_(
        0, seg, hit.to(torch.int32))
    taken = torch.zeros(m, dtype=torch.long, device=device).index_add_(
        0, seg[hit], within[hit])
    return {"total": total, "counts": counts, "starts": starts, "seg": seg,
            "tids": tids, "cards": cards, "hands": hands, "found": found,
            "taken": taken}


def _own_matched(state: BatchState, seat: int, action: CanonicalAction, table,
                 k: int) -> Tensor:
    """``[n]``: whether the observer's own move is legal -- one row says.

    Nothing of the observer's is scored: what it did is what the belief is
    conditioned on, not evidence about the deal.  Only legality is wanted, and
    the observer holds the same cards in every hypothesis while the trick and
    the wish are public, so its legal set does not vary by row and one
    enumeration answers for the whole batch.

    Legality still matters, because it is not vacuous: a hypothesis whose
    *other* hands make the observer's move impossible -- it cannot, but a log
    that is not this observation's can -- comes out as ``-inf`` here rather than
    as a wrong answer later.
    """
    one = torch.zeros(1, dtype=torch.long, device=state.device)
    found = _legal(_view(state, one), seat, action, table, k)["found"]
    return (found > 0).expand(state.batch_size)


class _Deferred:
    """The history's forward passes, run in batches instead of one a ply.

    Collecting costs nothing the replay was not doing anyway -- an encoded state
    and a packed candidate block, both of which the scoring reads -- so this
    pays a few tens of launches over a few hundred rows apiece for one launch
    over a few tens of thousands.  On a card that is most of what a belief costs.

    What is *not* deferred is ``matched``, because the walk branches on it, and
    because the enumeration it comes out of is the same one the scoring reads:
    it is computed once and only its log-probability waits.

    The duplicate-candidate check waits too.  It used to be a ``max`` read back
    per ply -- a device sync each -- and it is accumulated here and read once,
    exactly as the rollout recorder does with its overflow tally.
    """

    __slots__ = ("heads", "n", "device", "check", "logl", "dupes",
                 "_play", "_rows", "_tichu")

    def __init__(self, heads, n: int, device, *, check: bool = True):
        self.heads = heads
        self.n = n
        self.device = device
        self.check = check
        self.logl = torch.zeros(n, dtype=torch.float32, device=device)
        self.dupes = torch.zeros((), dtype=torch.int64, device=device)
        self._play: list = []
        self._tichu: list = []
        self._rows = 0

    # -------------------------------------------------------- collecting

    def play(self, state: BatchState, seat: int, action: CanonicalAction,
             table, k: int, alive: Tensor, live: Tensor | None) -> Tensor:
        """Queue one play ply's score, and answer whether it was possible."""
        view = _view(state, live)
        legal = _legal(view, seat, action, table, k)
        matched = legal["found"] > 0
        if self.check:
            self.dupes += (legal["found"] > 1).sum()
        if legal["total"]:
            # Zero where the hypothesis left the seat no choice: a forced move
            # is not a decision and is not one the recorders would have kept
            # either -- and zero where the move was impossible, which is what
            # makes the hypothesis impossible.  Both come out of this mask
            # rather than out of a branch, because a branch is a host read.
            keep = (matched & (legal["counts"] > 1)
                    & (alive if live is None else alive.index_select(0, live)))
            feats = action_features(legal["hands"], legal["tids"],
                                    cards=legal["cards"], dt=table)
            self._play.append((encode_state(view, _column(view, seat)), feats,
                               legal["seg"],
                               legal["starts"].long() + legal["taken"],
                               keep, live))
            self._rows += legal["total"]
            if self._rows >= SCORE_ROWS:
                self._run_play()
        return _spread(matched, live, self.n)

    def tichu(self, state: BatchState, seat: int, announced: bool,
              alive: Tensor, live: Tensor | None) -> None:
        """Queue one tichu ply's score."""
        view = _view(state, live)
        self._tichu.append((encode_state(view, _column(view, seat)),
                            float(announced),
                            alive if live is None
                            else alive.index_select(0, live), live))

    # ------------------------------------------------------------ running

    def finish(self) -> Tensor:
        """``[n]`` log-likelihoods, everything outstanding run first."""
        self._run_play()
        self._run_tichu()
        if self.check and int(self.dupes):
            raise RuntimeError(
                f"{int(self.dupes)} hypotheses offered the move that was made "
                "more than once; the move table is not supposed to offer the "
                "same action twice")
        return self.logl

    def _run_play(self) -> None:
        if not self._play:
            return
        seg, take, blocks, rows = [], [], 0, 0
        for obs, feats, s, t, _, _ in self._play:
            seg.append(s + blocks)
            take.append(t + rows)
            blocks += int(obs.shape[0])
            rows += int(feats.shape[0])
        seg = torch.cat(seg)
        with torch.no_grad():
            logits = self.heads.play(torch.cat([p[0] for p in self._play]),
                                     torch.cat([p[1] for p in self._play]), seg)
        logp = logits - segment_logsumexp(logits, seg, blocks)[seg]
        picked = logp[torch.cat(take).clamp(max=max(rows - 1, 0))].float()
        self._accumulate(picked, [(p[0].shape[0], p[4], p[5]) for p in self._play])
        self._play.clear()
        self._rows = 0

    def _run_tichu(self) -> None:
        if not self._tichu:
            return
        with torch.no_grad():
            logits = self.heads.tichu(
                torch.cat([t[0] for t in self._tichu])).squeeze(-1)
        target = torch.cat([
            torch.full((int(obs.shape[0]),), announced, dtype=logits.dtype,
                       device=logits.device)
            for obs, announced, _, _ in self._tichu])
        picked = torch.distributions.Bernoulli(
            logits=logits, validate_args=False).log_prob(target).float()
        self._accumulate(picked,
                         [(t[0].shape[0], t[2], t[3]) for t in self._tichu])
        self._tichu.clear()

    def _accumulate(self, picked: Tensor, plies) -> None:
        """One flushed batch's log-probabilities, back onto the right rows.

        The plies are concatenated in the order they were queued, so each owns a
        run of *picked*; a ply taken over survivors puts its run back through the
        index it was gathered by.
        """
        at = 0
        for width, keep, live in plies:
            part = torch.where(keep, picked[at:at + width],
                               torch.zeros_like(picked[at:at + width]))
            if live is None:
                self.logl.add_(part)
            else:
                self.logl.index_add_(0, live, part)
            at += width


def _spread(matched: Tensor, live: Tensor | None, n: int) -> Tensor:
    """A survivors-shaped verdict back at full width, neutral where it is not.

    A row outside *live* is already impossible, so ``True`` there says nothing
    it does not already say: the caller only ever ``and``\\ s this into ``alive``.
    """
    if live is None:
        return matched
    out = torch.ones(n, dtype=torch.bool, device=matched.device)
    return out.index_copy_(0, live, matched)


def _apply(state: BatchState, seat: int, action: CanonicalAction) -> None:
    """The ply, to every row at once: the action is public, the hands are not."""
    n = state.batch_size
    if action.combo_type == 0:
        state.player_pass()
        return

    def full(value, dtype):
        return torch.full((n,), value, dtype=dtype, device=state.device)

    state.play(mask_of(action.cards, state.device).expand(n, N_CARDS),
               full(action.combo_type, torch.int8),
               full(action.combo_rank, torch.int8),
               full(action.combo_length, torch.int8),
               wish=full(action.mahjong_wish, torch.int8))
    if action.dragon_recipient >= 0:
        # The environments never produce one -- they hand the Dragon to the left
        # opponent and say so -- but a log of a real game carries the choice,
        # and it is made when the trick is awarded, not when it is played.
        offset = 1 if action.dragon_recipient == 0 else 3
        state.pending_dragon.fill_((seat + offset) % N_SEATS)


def _column(state: BatchState, seat: int) -> Tensor:
    return torch.full((state.batch_size,), seat, dtype=torch.int64,
                      device=state.device)


def _weights(logl: Tensor) -> Tensor:
    """Softmax over the finite log-likelihoods; all-impossible gives all-zero."""
    if not bool(torch.isfinite(logl).any()):
        return torch.zeros_like(logl)
    return torch.softmax(logl, dim=0)


# -------------------------------------------------------------------- top-k

def top_k(belief: Belief, k: int) -> Belief:
    """The *k* likeliest hypotheses, renormalised among themselves.

    Only possible ones: a hypothesis the history rules out is not the kth best,
    it is not a hypothesis.  Fewer than *k* survivors come back as they are,
    because padding the batch with impossibilities would give them weight.
    """
    finite = torch.isfinite(belief.logl)
    scored = torch.where(finite, belief.logl,
                         torch.full_like(belief.logl, float("-inf")))
    keep = torch.argsort(scored, descending=True)[: min(k, int(finite.sum()))]
    if keep.numel() == 0:
        raise ValueError(
            "every sampled deal is impossible under this log; either the log "
            "is not this observation's, or far more samples are needed")
    logl = belief.logl.index_select(0, keep)
    return Belief(hands=belief.hands.index_select(0, keep),
                  gifts=belief.gifts.index_select(0, keep),
                  logl=logl, weight=_weights(logl),
                  state=belief.state.select(keep), scored=belief.scored)


# -------------------------------------------------------- the CPU reference
#
# Not a second implementation for its own sake.  The batched path above shares
# no line with the Python engine, so a differential test between the two checks
# both -- the same trade ``tests/test_tensor_env.py`` makes between the two
# round drivers, and for the same reason.

def weigh_python(obs: Observation, hyp: Hypotheses, heads) -> Tensor:
    """``[n]`` log-likelihoods, over ``Tichu`` and ``enumerate_legal_actions``."""
    return torch.tensor([_one_python(obs, hyp, heads, row)
                         for row in range(len(hyp))], dtype=torch.float32)


def _one_python(obs: Observation, hyp: Hypotheses, heads, row: int) -> float:
    t = _tichu_from(obs, hyp, row)
    plies = [ply for ply in obs.log if ply.kind in ("tichu", "play")]
    total, cursor, pending = 0.0, 0, None

    for _ in range(6 * STEP_CAP):
        if cursor == len(plies):
            return total
        player = t.turn
        if t.finish[player]:
            t.next_player(False, player)
            continue

        if (not t.grand_tichu_calls[player] and not t.tichu_calls[player]
                and not t.played_by[player]):
            ply = plies[cursor]
            cursor += 1
            announced = bool(ply.action)
            if ply.seat != obs.seat:
                state = torch.from_numpy(get_state(t, player)).unsqueeze(0)
                with torch.no_grad():
                    logit = heads.tichu(state).reshape(())
                total += float(torch.distributions.Bernoulli(
                    logits=logit, validate_args=False
                ).log_prob(torch.tensor(float(announced))))
            if announced:
                t.call_tichu(player)
            if cursor == len(plies):
                return total

        if t.trick and player == t.trick_owner:
            t.player_pass(player, pending)
            if not t.trick:
                pending = None
            continue

        ply = plies[cursor]
        cursor += 1
        action = ply.action
        actions = enumerate_legal_actions(t, player)
        keys = [action_key(a) for a in actions]
        want = action_key(action)
        if want not in keys:
            return float("-inf")
        if keys.count(want) > 1:
            raise RuntimeError(
                f"{keys.count(want)} legal actions answer to {action}")
        if len(actions) > 1 and ply.seat != obs.seat:
            # One state, so no segments: ScorerStack's own single-state path,
            # exactly as ``simulate.model_actor`` calls it.
            state = torch.from_numpy(get_state(t, player))
            cand = torch.from_numpy(
                np.stack([canonical_to_vector(a) for a in actions]))
            with torch.no_grad():
                logits = heads.play(state, cand).reshape(-1)
            total += float(torch.log_softmax(logits, dim=0)[keys.index(want)])

        if action.combo_type == 0:
            t.player_pass(player, pending)
            if not t.trick:
                pending = None
            continue
        # The *literal* cards, not the canonical representative the enumerator
        # offered: what the seat played is public, and a hypothesis that gave it
        # a lower copy of the same rank must keep that copy in hand, or its
        # hands and the public played area stop agreeing.
        move = [CARD_ORDER[i] for i in action.cards]
        pending = (player + 1) % N_SEATS if move == ["Dr"] else None
        t.play(player, move,
               ORDER[action.mahjong_wish] if action.mahjong_wish >= 0 else "")
    raise RuntimeError("the log did not replay in the step cap")


def _tichu_from(obs: Observation, hyp: Hypotheses, row: int):
    """A ``Tichu`` at the top of the first trick, under hypothesis *row*."""
    post = constraints(obs).post_exchange(hyp.hands.cpu())[row]
    hands = [[CARD_ORDER[i] for i in torch.nonzero(post[seat]).flatten().tolist()]
             for seat in range(N_SEATS)]
    t = pre_round_tichu(hands,
                        [int(bool(c)) for c in obs.root.grand_tichu_calls],
                        [0, 0, 0, 0])
    for giver in range(N_SEATS):
        gift = int(hyp.gifts[row, (giver + 2) % N_SEATS])
        t.schupfs[giver][1] = CARD_ORDER[gift] if gift >= 0 else ""
    t.turn = next(p for p in range(N_SEATS) if "Ma" in t.cards[p])
    t.trick_owner = 0
    return t
