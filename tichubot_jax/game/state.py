"""BatchState pytree and dealing.

Layout mirrors ``tichubot.game.tensor_engine.BatchState``; every scalar column
is int32 rather than int8 so strict promotion never needs a cast.

    hands / played / won   [B, 4, 56] bool
    trick_cards            [B, 56]    bool
    trick_type/rank/len    [B] int32  trick_rank is the resolved rank
    trick_owner, turn      [B] int32
    pass_counter           [B] int32
    wish                   [B] int32  ORDER index 1..14, -1 = none
    pending_dragon         [B] int32  seat, -1 = none
    finish                 [B, 4] bool
    finish_rank            [B, 4] int32  -1 = still in
    n_finished             [B] int32
    grand_calls/tichu_calls [B, 4] bool
    schupfs                [B, 4, 3] int32  card seat i passes to (i+1+j)%4, -1
"""
from __future__ import annotations

import random
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tichubot.game.cards import CARD_ORDER
from tichubot_jax.tables import HAND_SIZE, N_CARDS, N_SEATS


class BatchState(NamedTuple):
    hands: jax.Array
    played: jax.Array
    won: jax.Array
    trick_cards: jax.Array
    trick_type: jax.Array
    trick_rank: jax.Array
    trick_len: jax.Array
    trick_owner: jax.Array
    turn: jax.Array
    pass_counter: jax.Array
    wish: jax.Array
    pending_dragon: jax.Array
    finish: jax.Array
    finish_rank: jax.Array
    n_finished: jax.Array
    grand_calls: jax.Array
    tichu_calls: jax.Array
    schupfs: jax.Array

    @property
    def batch_size(self) -> int:
        return self.turn.shape[0]


def from_hands(hands) -> BatchState:
    """The starting position for a ``[B, 4, 56]`` bool deal."""
    hands = jnp.asarray(hands, dtype=jnp.bool_)
    b = hands.shape[0]
    zb = lambda *s: jnp.zeros((b, *s), jnp.bool_)
    zi = lambda *s: jnp.zeros((b, *s), jnp.int32)
    neg = lambda *s: jnp.full((b, *s), -1, jnp.int32)
    return BatchState(
        hands=hands, played=zb(N_SEATS, N_CARDS), won=zb(N_SEATS, N_CARDS),
        trick_cards=zb(N_CARDS), trick_type=zi(), trick_rank=zi(), trick_len=zi(),
        trick_owner=zi(), turn=zi(), pass_counter=zi(), wish=neg(),
        pending_dragon=neg(), finish=zb(N_SEATS), finish_rank=neg(N_SEATS),
        n_finished=zi(), grand_calls=zb(N_SEATS), tichu_calls=zb(N_SEATS),
        schupfs=neg(N_SEATS, 3),
    )


def hand_masks(dealt) -> jax.Array:
    """``[B, 4, n]`` card indices -> ``[B, 4, 56]`` bool."""
    dealt = jnp.asarray(dealt, jnp.int32)
    return (dealt[..., None] == jnp.arange(N_CARDS, dtype=jnp.int32)).any(axis=2)


# ------------------------------------------------------------------ dealing

def deal_hands_host(seeds) -> np.ndarray:
    """``[B, 4, 14]`` int32: ``random.Random(seed).shuffle`` — the reference deal."""
    seeds = list(seeds)
    out = np.zeros((len(seeds), N_SEATS, HAND_SIZE), np.int32)
    idx = {c: i for i, c in enumerate(CARD_ORDER)}
    for row, seed in enumerate(seeds):
        deck = CARD_ORDER[:]
        random.Random(int(seed)).shuffle(deck)
        out[row] = np.array([idx[c] for c in deck]).reshape(N_SEATS, HAND_SIZE)
    return out


_MIX_A = np.uint32(0x2C1B3C6D)
_MIX_B = np.uint32(0x297A2D39)
_GOLDEN = np.uint32(0x9E3779B1)
_LOW31 = np.uint32(0x7FFFFFFF)


def mix32(h: jax.Array) -> jax.Array:
    """32-bit avalanche round on uint32 (wrapping multiply, logical shifts)."""
    h = h ^ (h >> 15)
    h = h * _MIX_A
    h = h ^ (h >> 12)
    h = h * _MIX_B
    return h ^ (h >> 15)


def deal_hands(seeds) -> jax.Array:
    """``[B, 4, 14]`` int32: ``tensor_engine.deal_hands_device`` without int64.

    The torch key is ``(hi & 0x7FFFFFFF) << 31 | (lo & 0x7FFFFFFF)`` argsorted
    stably; a stable two-key sort on the two 31-bit halves is the same order.
    """
    seeds = jnp.asarray(seeds).astype(jnp.uint32)
    key = seeds[:, None]
    idx = jnp.arange(N_CARDS, dtype=jnp.uint32)[None, :]
    lo = mix32(key ^ (idx * _GOLDEN)) & _LOW31
    hi = mix32(key ^ (idx * _GOLDEN + _MIX_A)) & _LOW31
    order = jnp.broadcast_to(jnp.arange(N_CARDS, dtype=jnp.int32), lo.shape)
    _, _, order = jax.lax.sort((hi, lo, order), dimension=1, num_keys=2, is_stable=True)
    return order.reshape(-1, N_SEATS, HAND_SIZE)
