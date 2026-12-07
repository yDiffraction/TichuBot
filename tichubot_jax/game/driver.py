"""Closed-loop round driver: the tensor_env phase register as a ``while_loop``.

One micro-step per round per tick (skip / tichu / collect / enumerate / play),
so rounds at different points of ``round_generator`` share every op. Choices
come from a :class:`Chooser`; :class:`HashChooser` is the deterministic one the
differential tests use (its picks depend on the action, not candidate order, so
the Python oracle can reproduce them).
"""
from __future__ import annotations

from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np

from tichubot_jax.actions import moves as M
from tichubot_jax.game import engine as E
from tichubot_jax.game.state import BatchState, _GOLDEN, _MIX_A, _MIX_B, hand_masks, mix32
from tichubot_jax.tables import N_CARDS, N_SEATS, MAX_CANDIDATES

PHASE_SKIP, PHASE_TICHU, PHASE_COLLECT, PHASE_ENUMERATE, PHASE_PLAY, PHASE_OVER = range(6)
I32 = jnp.int32
U32 = jnp.uint32


class Chooser(Protocol):
    def grand(self, seeds, hands8) -> jax.Array: ...            # [B, 4] bool
    def schupf(self, seeds, hands) -> jax.Array: ...            # [B, 4, 3] int32
    def tichu(self, seeds, seat, plies) -> jax.Array: ...       # [B] bool
    def play(self, seeds, plies, cards, wish, valid) -> jax.Array: ...  # [B] int32


# ------------------------------------------------------- deterministic chooser

def _u32(x):
    return np.uint32(x)


def _np_mix32(h):
    h = np.asarray(h, np.uint32)
    with np.errstate(over="ignore"):
        h = h ^ (h >> np.uint32(15))
        h = h * _MIX_A
        h = h ^ (h >> np.uint32(12))
        h = h * _MIX_B
        return h ^ (h >> np.uint32(15))


with np.errstate(over="ignore"):
    CARD_HASH = _np_mix32(np.arange(N_CARDS, dtype=np.uint32) * _GOLDEN + _u32(1))


class HashChooser:
    """Seeded, order-independent choices. Same formulas in numpy for the oracle."""

    def __init__(self, p_grand: float = 0.15, p_tichu: float = 0.1):
        self.t_grand = _u32(int(p_grand * 2**32))
        self.t_tichu = _u32(int(p_tichu * 2**32))

    @staticmethod
    def _base(seeds, salt):
        return mix32(seeds.astype(U32) * _GOLDEN ^ _u32(salt))

    def grand(self, seeds, hands8):
        seat = jnp.arange(N_SEATS, dtype=U32)
        h = mix32(self._base(seeds, 11)[:, None] ^ (seat * _MIX_A))
        return h < self.t_grand

    def schupf(self, seeds, hands):
        seat = jnp.arange(N_SEATS, dtype=U32)[None, :, None]
        h = mix32(self._base(seeds, 12)[:, None, None] ^ (seat * _MIX_B)
                  ^ jnp.asarray(CARD_HASH)[None, None, :])
        h = jnp.where(hands, h, jnp.uint32(0xFFFFFFFF))
        order = jnp.argsort(h, axis=2, stable=True)
        return order[:, :, :3].astype(I32)

    def tichu(self, seeds, seat, plies):
        h = mix32(self._base(seeds, 13) ^ (plies.astype(U32) * _u32(4) + seat.astype(U32)))
        return h < self.t_tichu

    def play(self, seeds, plies, cards, wish, valid):
        k1, k2 = self.keys(self._base(seeds, 14), plies, cards, wish)
        big = jnp.uint32(0xFFFFFFFF)
        k1 = jnp.where(valid, k1, big)
        best = k1.min(axis=1, keepdims=True)
        k2 = jnp.where(valid & (k1 == best), k2, big)
        return jnp.argmin(k2, axis=1).astype(I32)

    @staticmethod
    def keys(base, plies, cards, wish):
        """Two uint32 keys per candidate; the pick is the lexicographic min."""
        card_term = (cards.astype(U32) * jnp.asarray(CARD_HASH)).sum(axis=-1, dtype=U32)
        wish_term = mix32((wish + 2).astype(U32) * _MIX_B)
        b = mix32(base ^ mix32(plies.astype(U32) + _u32(0x1234)))[:, None]
        k1 = mix32(b ^ card_term ^ wish_term)
        k2 = mix32(k1 ^ (card_term * _u32(3)) ^ _u32(0x5BD1E995))
        return k1, k2


# ------------------------------------------------------------------ the driver

class Trace(NamedTuple):
    """Per-round play log: one entry per PLAY micro-step (forced included)."""
    seat: jax.Array        # [B, P] int32, -1 unused
    cards: jax.Array       # [B, P, 56] bool
    wish: jax.Array        # [B, P] int32
    count: jax.Array       # [B, P] int32 legal moves offered
    tichu_ply: jax.Array   # [B, 4] int32 ply at which each seat called, -1


class Carry(NamedTuple):
    state: BatchState
    phase: jax.Array
    tids: jax.Array
    count: jax.Array
    plies: jax.Array
    overflow: jax.Array
    tick: jax.Array
    trace: Trace


def opening(state: BatchState, seeds, dealt, chooser) -> BatchState:
    """Grand calls on the first eight cards, the exchange, the Mahjong leads."""
    state = E.call_grand(state, chooser.grand(seeds, hand_masks(dealt[:, :, :8])))
    state = E.schupfen(state, chooser.schupf(seeds, state.hands))
    return E.start_play(state)


def _seat_plane(hands, seat):
    return E.gather_seat(hands, seat)


def tick(c: Carry, seeds, chooser, k: int) -> Carry:
    state, phase = c.state, c.phase
    b = state.batch_size
    turn = state.turn

    at = phase == PHASE_SKIP
    skipping = at & E.gather_seat(state.finish, turn)
    nxt = jnp.where(at & ~skipping, PHASE_TICHU, phase)
    # Encoders/legal sets read the state before any of this tick's writes.
    pre = state
    state = E.skip_seat(state, skipping)

    at = phase == PHASE_TICHU
    eligible = (at & ~E.gather_seat(pre.grand_calls, turn) & ~E.gather_seat(pre.tichu_calls, turn)
                & ~E.gather_seat(pre.played, turn).any(axis=1))
    called = eligible & chooser.tichu(seeds, turn, c.plies)
    state = E.call_tichu(state, called)
    tichu_ply = jnp.where(E.seat_onehot(turn) & called[:, None], c.plies[:, None],
                          c.trace.tichu_ply)
    nxt = jnp.where(at, PHASE_COLLECT, nxt)

    at = phase == PHASE_COLLECT
    collecting = at & (pre.trick_type != 0) & (turn == pre.trick_owner)
    state = E.player_pass(state, collecting)
    nxt = jnp.where(at, jnp.where(collecting, PHASE_SKIP, PHASE_ENUMERATE), nxt)

    at = phase == PHASE_ENUMERATE
    hand = _seat_plane(pre.hands, turn)
    ids, cnt = M.enumerate_moves(hand, pre.trick_type, pre.trick_rank, pre.trick_len,
                                 pre.wish, k)
    tids = jnp.where(at[:, None], ids, c.tids)
    count = jnp.where(at, cnt, c.count)
    overflow = c.overflow | (at & (cnt > k))
    nxt = jnp.where(at, PHASE_PLAY, nxt)

    at = phase == PHASE_PLAY
    cards = M.materialise(hand, c.tids)                              # [B, K, 56]
    fields = M.candidate_fields(c.tids)
    valid = c.tids >= 0
    taken = chooser.play(seeds, c.plies, cards, fields["mahjong_wish"], valid)
    taken = jnp.where(c.count <= 1, 0, taken)
    pick = lambda x: jnp.take_along_axis(x, taken.reshape((b, 1) + (1,) * (x.ndim - 2)),
                                         axis=1)[:, 0]
    chosen = pick(cards)
    f = {name: pick(v) for name, v in fields.items()}
    passing = at & (f["combo_type"] == 0)
    state = E.player_pass(state, passing)
    state = E.play(state, chosen, f["combo_type"], f["combo_rank"], f["combo_length"],
                   wish=f["mahjong_wish"], mask=at & ~passing)
    tr = c.trace
    slot = at[:, None] & (jnp.arange(tr.seat.shape[1], dtype=I32) == c.plies[:, None])
    trace = Trace(
        seat=jnp.where(slot, turn[:, None], tr.seat),
        cards=jnp.where(slot[..., None], chosen[:, None, :], tr.cards),
        wish=jnp.where(slot, f["mahjong_wish"][:, None], tr.wish),
        count=jnp.where(slot, c.count[:, None], tr.count),
        tichu_ply=tichu_ply,
    )
    plies = c.plies + at.astype(I32)
    nxt = jnp.where(at, PHASE_SKIP, nxt)

    nxt = jnp.where(E.is_over(state), PHASE_OVER, nxt)
    return Carry(state, nxt, tids, count, plies, overflow, c.tick + 1, trace)


def run_rounds(state: BatchState, seeds, chooser, *, k: int = MAX_CANDIDATES,
               max_plies: int = 256, max_ticks: int = 6000) -> Carry:
    """Play every round to the end (from right after :func:`opening`).

    Returns the final carry; ``done()`` has *not* been applied.
    """
    b = state.batch_size
    trace = Trace(
        seat=jnp.full((b, max_plies), -1, I32),
        cards=jnp.zeros((b, max_plies, N_CARDS), jnp.bool_),
        wish=jnp.full((b, max_plies), -1, I32),
        count=jnp.zeros((b, max_plies), I32),
        tichu_ply=jnp.full((b, N_SEATS), -1, I32),
    )
    c = Carry(state, jnp.where(E.is_over(state), PHASE_OVER, PHASE_SKIP).astype(I32),
              jnp.full((b, k), -1, I32), jnp.zeros(b, I32), jnp.zeros(b, I32),
              jnp.zeros(b, jnp.bool_), jnp.int32(0), trace)

    def cond(c):
        return (c.phase != PHASE_OVER).any() & (c.tick < max_ticks)

    return jax.lax.while_loop(cond, lambda c: tick(c, seeds, chooser, k), c)
