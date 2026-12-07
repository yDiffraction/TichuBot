"""One wave of rounds: opening + the phase-register tick as a ``while_loop``,
with actors and a recorder. Port of ``tensor_env.TensorDriver.run``.

Recorded decisions live in ``[B, R, T]`` buffers, ``R`` = number of recorded
seats; each write goes to ``(round, slot, n_steps)`` or to a trash step ``T``.
Candidate template ids go to a per-round buffer ``[B, CPR]``. A seat-episode
that overflows T, CPR or the scorer capacity is dropped and counted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tichubot_jax.actions import moves as M
from tichubot_jax.game import engine as E
from tichubot_jax.game import encode as EN
from tichubot_jax.game.driver import (
    PHASE_COLLECT, PHASE_ENUMERATE, PHASE_OVER, PHASE_PLAY, PHASE_SKIP, PHASE_TICHU,
    HashChooser,
)
from tichubot_jax.game.state import BatchState, from_hands, hand_masks
from tichubot_jax.models import dists as DI
from tichubot_jax.models import nets as N
from tichubot_jax.tables import MAX_CANDIDATES, N_CARDS, N_SEATS

I32, F32 = jnp.int32, jnp.float32
GRAND, SCHUPF, TICHU, PLAY = range(4)


@dataclass(frozen=True)
class WaveConfig:
    record_seats: tuple[int, ...] = (0, 2)
    steps: int = 48                 # T: decisions per seat-episode
    cands_per_round: int = 1024     # CPR
    k: int = MAX_CANDIDATES         # legal-set carry width
    max_ticks: int = 4000

    @property
    def slot_of_seat(self) -> np.ndarray:
        out = np.full(N_SEATS, -1, np.int32)
        for i, s in enumerate(self.record_seats):
            out[s] = i
        return out


# ------------------------------------------------------------------ records

class Position(NamedTuple):
    """The trace columns of one decision (leading dims arbitrary)."""
    hands: Any        # [..., 4, 56] bool
    view: Any         # [..., 56] bool: the hand the seat was shown
    played: Any       # [..., 4, 56] bool
    schupfs: Any      # [..., 4, 3] int32
    wish: Any
    grand_calls: Any  # [..., 4] bool
    tichu_calls: Any
    trick_type: Any
    trick_rank: Any
    trick_len: Any
    trick_owner: Any  # the seat itself on pre-round rows


def position_of(s: BatchState, seat, view=None, trick_owner=None) -> Position:
    return Position(
        hands=s.hands, view=E.gather_seat(s.hands, seat) if view is None else view,
        played=s.played, schupfs=s.schupfs, wish=s.wish, grand_calls=s.grand_calls,
        tichu_calls=s.tichu_calls, trick_type=s.trick_type, trick_rank=s.trick_rank,
        trick_len=s.trick_len,
        trick_owner=s.trick_owner if trick_owner is None else trick_owner)


class Rollout(NamedTuple):
    kind: Any         # [B, R, T] int32, -1 = empty
    logp: Any         # [B, R, T] f32 under the acting policy
    taken: Any        # [B, R, T] int32: candidate index or 0/1 call
    schupf: Any       # [B, R, T, 3] int32
    pos: Position     # each [B, R, T, ...]
    cand_off: Any     # [B, R, T] int32 offset into this round's cand row
    cand_len: Any     # [B, R, T] int32
    cand: Any         # [B, CPR] int32 template ids, -1 padding
    n_steps: Any      # [B, R] int32
    bad: Any          # [B, R] bool: dropped seat-episodes
    cursor: Any       # [B] int32 candidates written per round

    @property
    def valid(self):
        return self.kind >= 0


def _empty_rollout(b, cfg: WaveConfig) -> Rollout:
    r, t = len(cfg.record_seats), cfg.steps + 1        # +1: the trash step
    z = lambda *s, d=I32, v=0: jnp.full((b, r, t, *s), v, d)
    pos = Position(
        hands=z(N_SEATS, N_CARDS, d=jnp.bool_), view=z(N_CARDS, d=jnp.bool_),
        played=z(N_SEATS, N_CARDS, d=jnp.bool_), schupfs=z(N_SEATS, 3, v=-1),
        wish=z(v=-1), grand_calls=z(N_SEATS, d=jnp.bool_),
        tichu_calls=z(N_SEATS, d=jnp.bool_), trick_type=z(), trick_rank=z(),
        trick_len=z(), trick_owner=z())
    return Rollout(kind=z(v=-1), logp=z(d=F32), taken=z(), schupf=z(3, v=-1), pos=pos,
                   cand_off=z(), cand_len=z(),
                   cand=jnp.full((b, cfg.cands_per_round), -1, I32),
                   n_steps=jnp.zeros((b, r), I32), bad=jnp.zeros((b, r), jnp.bool_),
                   cursor=jnp.zeros(b, I32))


def _write(roll: Rollout, cfg: WaveConfig, kind: int, active, seat, pos: Position,
           logp, taken, schupf=None, cand=None) -> Rollout:
    """Append one decision for every row where *active* (and the seat records).

    *cand* = ``(tids [B, K], count [B])`` copies the legal set into the round's
    candidate row.
    """
    if not cfg.record_seats:
        return roll
    b = seat.shape[0]
    rows = jnp.arange(b, dtype=I32)
    slot = jnp.asarray(cfg.slot_of_seat)[seat]
    active = active & (slot >= 0)
    slot = jnp.maximum(slot, 0)
    step = roll.n_steps[rows, slot]
    room = active & (step < cfg.steps)
    bad = _flag(roll.bad, rows, slot, active & ~room)
    at = (rows, slot, jnp.where(room, step, cfg.steps))

    put = lambda buf, v: buf.at[at].set(jnp.asarray(v).astype(buf.dtype))
    new = dict(kind=put(roll.kind, jnp.full(b, kind, I32)), logp=put(roll.logp, logp),
               taken=put(roll.taken, taken),
               pos=Position(*[put(buf, v) for buf, v in zip(roll.pos, pos)]))
    if schupf is not None:
        new["schupf"] = put(roll.schupf, schupf)
    if cand is not None:
        tids, count = cand
        cursor = roll.cursor
        fits = cursor + count <= cfg.cands_per_round
        bad = _flag(bad, rows, slot, room & ~fits)
        length = jnp.where(room & fits, count, 0)
        j = jnp.arange(cfg.cands_per_round, dtype=I32)[None, :] - cursor[:, None]
        inside = (j >= 0) & (j < length[:, None])
        src = jnp.take_along_axis(tids, jnp.clip(j, 0, tids.shape[1] - 1), axis=1)
        new["cand"] = jnp.where(inside, src, roll.cand)
        new["cand_off"] = put(roll.cand_off, cursor)
        new["cand_len"] = put(roll.cand_len, length)
        new["cursor"] = cursor + length
    new["n_steps"] = roll.n_steps.at[rows, slot].add(room.astype(I32))
    new["bad"] = bad
    return roll._replace(**new)


def _flag(bad, rows, slot, x):
    return bad.at[rows, slot].set(bad[rows, slot] | x)


def finish(roll: Rollout) -> Rollout:
    """Drop the trash step and every dropped seat-episode."""
    cut = lambda x: x[:, :, :-1]
    return roll._replace(
        kind=jnp.where(roll.bad[..., None], -1, cut(roll.kind)), logp=cut(roll.logp),
        taken=cut(roll.taken), schupf=cut(roll.schupf), pos=jax.tree.map(cut, roll.pos),
        cand_off=cut(roll.cand_off), cand_len=cut(roll.cand_len),
        n_steps=jnp.where(roll.bad, 0, roll.n_steps))


# ------------------------------------------------------------------ actors

class Ctx(NamedTuple):
    """What a decision sees. Fields a given call does not use may be None."""
    key: Any
    seeds: Any
    side: Any         # [B] or [B, 4] side per row/seat
    obs: Any          # [B, 245] or [B, 4, 245]
    hands: Any        # [B, 56] the seat's hand (or [B, 4, 56])
    seat: Any = None
    plies: Any = None
    tids: Any = None
    count: Any = None
    rows: Any = None  # [B] bool: rows asking


@jax.tree_util.register_pytree_node_class
class PolicyActor:
    """``S`` stacked param sets (side 0 = learner) behind the four decisions.

    *params* is ``{head: pytree}`` with a leading ``[S]`` axis on every leaf.
    *ladder* is the candidate capacities the scorer may run at, ascending.
    """

    def __init__(self, params, *, normed=True, cd=jnp.bfloat16, greedy=False,
                 ladder=(512, 2048, 8192, 98304)):
        self.params, self.normed, self.cd = params, normed, cd
        self.greedy, self.ladder = greedy, tuple(int(c) for c in ladder)

    def tree_flatten(self):
        return (self.params,), (self.normed, self.cd, self.greedy, self.ladder)

    @classmethod
    def tree_unflatten(cls, aux, children):
        normed, cd, greedy, ladder = aux
        return cls(children[0], normed=normed, cd=cd, greedy=greedy, ladder=ladder)

    @property
    def n_sides(self) -> int:
        return jax.tree.leaves(self.params["play"])[0].shape[0]

    def _per_side(self, head, fn, x):
        """``fn(params_s, x)`` for every side, stacked ``[S, ...]``."""
        return jax.vmap(lambda p: fn(p, x))(self.params[head])

    @staticmethod
    def _select(per_side, side):
        """Pick ``per_side[side[...], ...]`` (side shaped like the row dims)."""
        idx = side[None, ..., None] if per_side.ndim > side.ndim + 1 else side[None]
        return jnp.take_along_axis(per_side, idx, axis=0)[0]

    def _binary(self, head, ctx):
        logits = self._per_side(head, lambda p, x: N.scalar(p, x, self.cd), ctx.obs)
        logits = self._select(logits, ctx.side)
        return DI.binary_sample(ctx.key, logits, self.greedy)

    def grand(self, ctx):
        return self._binary("grand", ctx)

    def tichu(self, ctx):
        return self._binary("tichu", ctx)

    def schupf(self, ctx):
        logits = self._per_side("schupf", lambda p, x: N.schupf_logits(p, x, self.cd), ctx.obs)
        logits = self._select(logits, ctx.side)                  # [B, 4, 168]
        b = logits.shape[0]
        picks, logp = DI.schupf_sample(ctx.key, logits.reshape(b * N_SEATS, -1),
                                       ctx.hands.reshape(b * N_SEATS, -1), self.greedy)
        return picks.reshape(b, N_SEATS, 3), logp.reshape(b, N_SEATS)

    def play(self, ctx):
        """``(taken [B], logp [B], overflow [B], rung)`` for rows at PLAY."""
        s = self.n_sides
        count = jnp.where(ctx.rows & (ctx.count > 1), ctx.count, 0)
        counts = jnp.where(ctx.side[None, :] == jnp.arange(s, dtype=I32)[:, None],
                           count[None, :], 0)                    # [S, B]
        need = counts.sum(axis=1).max()
        ladder = jnp.asarray(self.ladder, I32)
        rung = jnp.minimum(jnp.searchsorted(ladder, need), len(self.ladder) - 1)
        z = self._per_side("play", lambda p, x: N.encode_state(p, x, self.cd), ctx.obs)
        keys = jax.random.split(ctx.key, s)

        def branch(c):
            # A Python loop, not vmap: checkify cannot check batched scatters.
            def run(counts, z, keys):
                outs = [self._score_side(jax.tree.map(lambda a: a[i], self.params["play"]),
                                         counts[i], z[i], keys[i], c=c, ctx=ctx)
                        for i in range(s)]
                return tuple(jnp.stack(x) for x in zip(*outs))
            return run

        taken, logp, over = jax.lax.switch(rung, [branch(c) for c in self.ladder],
                                           counts, z, keys)
        pick = lambda x: self._select(x, ctx.side)
        return pick(taken), pick(logp), pick(over), rung

    def _score_side(self, params, counts, z, key, *, c, ctx):
        b, k = ctx.tids.shape
        ends = jnp.cumsum(counts)
        offsets = ends - counts
        pos = jnp.arange(c, dtype=I32)
        seg = jnp.searchsorted(ends, pos, side="right").astype(I32)
        valid = pos < ends[-1]
        seg = jnp.where(valid, seg, b)
        row = jnp.minimum(seg, b - 1)
        within = jnp.clip(pos - offsets[row], 0, k - 1)
        tid = jnp.where(valid, ctx.tids[row, within], 0)[:, None]
        hand = ctx.hands[row]
        cards = M.materialise(hand, tid)
        feats = M.action_features(hand, tid, cards)[:, 0]
        logits = N.score_packed(params, z, feats, seg, b, self.normed, self.cd)
        taken, logp = DI.play_sample(key, logits, seg, offsets, b, self.greedy)
        taken = jnp.clip(taken, 0, jnp.maximum(counts - 1, 0))
        logp = jnp.where(counts > 0, logp, 0.0)
        return taken, logp, (counts > 0) & (ends > c)


@jax.tree_util.register_pytree_node_class
class HashActor:
    """:class:`~tichubot_jax.game.driver.HashChooser` as an actor (logp 0)."""

    def __init__(self, chooser=None):
        self.chooser = chooser or HashChooser()

    def tree_flatten(self):
        return (), (self.chooser,)

    @classmethod
    def tree_unflatten(cls, aux, _):
        return cls(aux[0])

    def grand(self, ctx):
        c = self.chooser.grand(ctx.seeds, ctx.hands)
        return c, jnp.zeros(c.shape, F32)

    def schupf(self, ctx):
        p = self.chooser.schupf(ctx.seeds, ctx.hands)
        return p, jnp.zeros(p.shape[:2], F32)

    def tichu(self, ctx):
        c = self.chooser.tichu(ctx.seeds, ctx.seat, ctx.plies)
        return c, jnp.zeros(c.shape, F32)

    def play(self, ctx):
        cards = M.materialise(ctx.hands, ctx.tids)
        wish = M.candidate_fields(ctx.tids)["mahjong_wish"]
        taken = self.chooser.play(ctx.seeds, ctx.plies, cards, wish, ctx.tids >= 0)
        b = taken.shape[0]
        return taken, jnp.zeros(b, F32), jnp.zeros(b, jnp.bool_), jnp.int32(0)


# -------------------------------------------------------------------- wave

class Carry(NamedTuple):
    state: BatchState
    phase: Any
    tids: Any
    count: Any
    plies: Any
    tick: Any
    key: Any
    roll: Rollout
    rungs: Any        # [len(ladder)] ticks per scorer rung
    overflow: Any     # scalar: rows the scorer could not fit


class Wave(NamedTuple):
    state: BatchState     # after done()
    rollout: Rollout
    ticks: Any
    rungs: Any            # ticks per scorer rung
    overflow: Any         # rows the scorer or the legal-set carry could not fit


def opening(actor, state: BatchState, dealt, seeds, side, key, roll, cfg):
    """Grand calls on eight cards, the exchange, the Mahjong leads; recorded."""
    b = state.batch_size
    eight = hand_masks(dealt[:, :, :8])
    kg, ks = jax.random.split(key)

    def per_seat(fn, st):
        return jnp.stack([fn(st, s) for s in range(N_SEATS)], axis=1)

    obs = per_seat(EN.encode_pre_round_state, state._replace(hands=eight))
    called, logp = actor.grand(Ctx(kg, seeds, side, obs, eight))
    for s in range(N_SEATS):
        seat = jnp.full(b, s, I32)
        pos = position_of(state, seat, view=eight[:, s], trick_owner=seat)
        roll = _write(roll, cfg, GRAND, jnp.ones(b, jnp.bool_), seat, pos,
                      logp[:, s], called[:, s])
    state = E.call_grand(state, called)

    obs = per_seat(EN.encode_pre_round_state, state)
    picks, logp = actor.schupf(Ctx(ks, seeds, side, obs, state.hands))
    for s in range(N_SEATS):
        seat = jnp.full(b, s, I32)
        pos = position_of(state, seat, trick_owner=seat)
        roll = _write(roll, cfg, SCHUPF, jnp.ones(b, jnp.bool_), seat, pos,
                      logp[:, s], jnp.zeros(b, I32), schupf=picks[:, s])
    state = E.schupfen(state, picks)
    return E.start_play(state), roll


def tick(actor, c: Carry, seeds, side_of, cfg: WaveConfig) -> Carry:
    state, phase = c.state, c.phase
    b = state.batch_size
    rows = jnp.arange(b, dtype=I32)
    turn = state.turn
    side = side_of[rows, turn]
    key, kt, kp = jax.random.split(c.key, 3)
    pre = state
    obs = EN.encode_state(pre, turn)
    hand = E.gather_seat(pre.hands, turn)
    pos = position_of(pre, turn, view=hand)

    at = phase == PHASE_SKIP
    skipping = at & E.gather_seat(state.finish, turn)
    nxt = jnp.where(at & ~skipping, PHASE_TICHU, phase)
    state = E.skip_seat(state, skipping)

    at = phase == PHASE_TICHU
    eligible = (at & ~E.gather_seat(pre.grand_calls, turn)
                & ~E.gather_seat(pre.tichu_calls, turn)
                & ~E.gather_seat(pre.played, turn).any(axis=1))
    answer, logp = actor.tichu(Ctx(kt, seeds, side, obs, hand, seat=turn, plies=c.plies))
    called = eligible & answer
    state = E.call_tichu(state, called)
    roll = _write(c.roll, cfg, TICHU, eligible, turn, pos, logp, called)
    nxt = jnp.where(at, PHASE_COLLECT, nxt)

    at = phase == PHASE_COLLECT
    collecting = at & (pre.trick_type != 0) & (turn == pre.trick_owner)
    state = E.player_pass(state, collecting)
    nxt = jnp.where(at, jnp.where(collecting, PHASE_SKIP, PHASE_ENUMERATE), nxt)

    at = phase == PHASE_ENUMERATE
    ids, cnt = M.enumerate_moves(hand, pre.trick_type, pre.trick_rank, pre.trick_len,
                                 pre.wish, cfg.k)
    tids = jnp.where(at[:, None], ids, c.tids)
    count = jnp.where(at, cnt, c.count)
    legal_over = at & (cnt > cfg.k)
    nxt = jnp.where(at, PHASE_PLAY, nxt)

    at = phase == PHASE_PLAY
    taken, logp, over, rung = actor.play(Ctx(kp, seeds, side, obs, hand, seat=turn,
                                             plies=c.plies, tids=c.tids, count=c.count,
                                             rows=at))
    forced = c.count <= 1
    taken = jnp.where(forced, 0, taken)
    roll = _write(roll, cfg, PLAY, at & ~forced, turn, pos, logp, taken,
                  cand=(c.tids, c.count))
    slot = jnp.asarray(cfg.slot_of_seat)[turn]
    if cfg.record_seats:
        lost = ((at & over) | legal_over) & (slot >= 0)
        roll = roll._replace(bad=_flag(roll.bad, rows, jnp.maximum(slot, 0), lost))
    tid = jnp.take_along_axis(c.tids, taken[:, None], axis=1)
    chosen = M.materialise(hand, tid)[:, 0]
    f = {k: v[:, 0] for k, v in M.candidate_fields(tid).items()}
    passing = at & (f["combo_type"] == 0)
    state = E.player_pass(state, passing)
    state = E.play(state, chosen, f["combo_type"], f["combo_rank"], f["combo_length"],
                   wish=f["mahjong_wish"], mask=at & ~passing)
    plies = c.plies + at.astype(I32)
    nxt = jnp.where(at, PHASE_SKIP, nxt)
    nxt = jnp.where(E.is_over(state), PHASE_OVER, nxt)

    any_play = at.any()
    rungs = c.rungs.at[rung].add(any_play.astype(I32))
    return Carry(state, nxt, tids, count, plies, c.tick + 1, key, roll, rungs,
                 c.overflow + (at & over).sum(dtype=I32) + legal_over.sum(dtype=I32))


def run_wave(actor, dealt, seeds, side_of, key, cfg: WaveConfig) -> Wave:
    """Play one wave to the end. *dealt* ``[B, 4, 14]``; *side_of* ``[B, 4]``
    which actor side plays each seat. Jit with ``cfg`` static."""
    b = dealt.shape[0]
    state = from_hands(hand_masks(dealt))
    roll = _empty_rollout(b, cfg)
    ko, kl = jax.random.split(key)
    state, roll = opening(actor, state, dealt, seeds, side_of, ko, roll, cfg)
    n_rungs = len(getattr(actor, "ladder", (0,)))
    c = Carry(state, jnp.where(E.is_over(state), PHASE_OVER, PHASE_SKIP).astype(I32),
              jnp.full((b, cfg.k), -1, I32), jnp.zeros(b, I32), jnp.zeros(b, I32),
              jnp.int32(0), kl, roll, jnp.zeros(n_rungs, I32), jnp.int32(0))

    def cond(c):
        return (c.phase != PHASE_OVER).any() & (c.tick < cfg.max_ticks)

    c = jax.lax.while_loop(cond, lambda c: tick(actor, c, seeds, side_of, cfg), c)
    # Rounds still running at max_ticks are dropped whole.
    unfinished = c.phase != PHASE_OVER
    roll = c.roll._replace(bad=c.roll.bad | unfinished[:, None])
    return Wave(E.done(c.state), finish(roll), c.tick, c.rungs, c.overflow)


# ------------------------------------------------------------ encoding (v1)

def encode_records(pos: Position, seat):
    """Format v1: ``(state [N, 245], pstate [N, 403])`` from recorded positions.

    The seat's own hand in the 245 view is the one it was shown (eight cards on
    the grand decision); the critic sees the whole deal.
    """
    st = from_hands(pos.hands)._replace(
        played=pos.played, schupfs=pos.schupfs, wish=pos.wish,
        grand_calls=pos.grand_calls, tichu_calls=pos.tichu_calls,
        trick_type=pos.trick_type, trick_rank=pos.trick_rank,
        trick_len=pos.trick_len, trick_owner=pos.trick_owner, turn=seat)
    pstate = EN.encode_perfect_state(st, seat)
    own = jnp.arange(N_SEATS, dtype=I32)[None, :, None] == seat[:, None, None]
    shown = jnp.where(own, pos.view[:, None, :], pos.hands)
    return EN.encode_state(st._replace(hands=shown), seat), pstate
