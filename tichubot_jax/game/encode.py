"""Observation encoders: ``get_state`` (245) and the 403-dim critic view.

Port of ``tichubot.game.tensor_state``; bit-exact up to float32 division.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from tichubot.game.state import PERFECT_STATE_DIM, STATE_DIM
from tichubot_jax.tables import (
    AVAIL_SPAN,
    CARD_VALUE,
    N_COMBO_TYPES,
    N_SEATS,
    N_VALUES,
    N_WISH,
    PH_VALUE,
    REGULAR,
    STRAIGHT_ELIGIBLE,
    WINDOW_LEN,
    WINDOWS,
)
from tichubot_jax.actions.moves import value_counts
from tichubot_jax.game.state import BatchState

F32 = jnp.float32


def _seat(seat, b: int) -> jax.Array:
    return jnp.broadcast_to(jnp.asarray(seat, jnp.int32), (b,))


def relative(field: jax.Array, seat: jax.Array) -> jax.Array:
    """Reorder a ``[B, 4, ...]`` field into self, +1, +2, +3."""
    idx = (seat[:, None] + jnp.arange(N_SEATS, dtype=jnp.int32)) % N_SEATS
    idx = idx.reshape(idx.shape + (1,) * (field.ndim - 2))
    return jnp.take_along_axis(field, idx, axis=1)


def _combo_availability(counts):
    present = (counts > 0).astype(F32)
    missing = WINDOW_LEN - present @ jnp.asarray(WINDOWS).T
    window_ok = (missing <= present[:, PH_VALUE:PH_VALUE + 1]).astype(F32)
    reachable = (window_ok @ jnp.asarray(AVAIL_SPAN).T) > 0
    regular = jnp.asarray(REGULAR)
    can_straight = reachable & jnp.asarray(STRAIGHT_ELIGIBLE) & (counts > 0)
    can_bomb = regular & (counts >= 4)
    flags = jnp.stack([can_straight, regular & (counts >= 2),
                       regular & (counts >= 3), can_bomb], axis=2)
    return flags.astype(F32).reshape(counts.shape[0], -1), can_bomb.sum(1).astype(F32)


def _wish_hot(wish):
    return (jnp.arange(N_WISH, dtype=jnp.int32) == (wish - 1)[:, None]).astype(F32)


def _schupf_block(state: BatchState, seat):
    card = relative(state.schupfs, seat)[:, 2, 1]
    value = jnp.where(card >= 0, jnp.asarray(CARD_VALUE)[jnp.maximum(card, 0)], 0)
    return (value.astype(F32) / (N_VALUES - 1))[:, None]


def _trick_block(state: BatchState):
    hot = (state.trick_type[:, None] == jnp.arange(N_COMBO_TYPES, dtype=jnp.int32))
    return jnp.concatenate([
        hot.astype(F32),
        state.trick_rank.astype(F32)[:, None] / 15.0,
        state.trick_len.astype(F32)[:, None] / 14.0,
    ], axis=1)


def _relative_owner(state: BatchState, seat, trick_owner):
    owner = state.trick_owner if trick_owner is None else _seat(trick_owner, seat.shape[0])
    return (((seat - owner) % N_SEATS).astype(F32) / 3.0)[:, None]


def encode_state(state: BatchState, seat, *, trick_owner=None) -> jax.Array:
    """``[B, 245]`` float32: ``get_state`` per round. *seat* ``[B]`` or int."""
    seat = _seat(seat, state.batch_size)
    hands = relative(state.hands, seat)
    played = relative(state.played, seat)
    own = hands[:, 0]
    counts = value_counts(own)
    opp_played = value_counts(played[:, 1:])
    avail, bombs = _combo_availability(counts)
    grand = relative(state.grand_calls, seat)
    tichu = relative(state.tichu_calls, seat)
    calls = jnp.where(grand, 1.0, jnp.where(tichu, 0.5, 0.0)).astype(F32)
    out = jnp.concatenate([
        own.astype(F32),
        counts * 0.25,
        _schupf_block(state, seat),
        (opp_played * 0.25).reshape(-1, 3 * N_VALUES),
        played[:, 1:].sum(2).astype(F32) / 14.0,
        played[:, 0].sum(1).astype(F32)[:, None] / 14.0,
        _relative_owner(state, seat, trick_owner),
        _wish_hot(state.wish),
        calls,
        opp_played.sum(1) * 0.25,
        avail,
        (bombs / 3.0)[:, None],
        _trick_block(state),
    ], axis=1)
    assert out.shape[1] == STATE_DIM
    return out


def encode_perfect_state(state: BatchState, seat, *, trick_owner=None) -> jax.Array:
    """``[B, 403]`` float32: ``get_perfect_information_state`` per round."""
    seat = _seat(seat, state.batch_size)
    hands = relative(state.hands, seat)
    played = relative(state.played, seat)
    hand_counts = value_counts(hands)
    opp_played = value_counts(played[:, 1:])
    avail, _ = _combo_availability(hand_counts[:, 0])
    out = jnp.concatenate([
        hands.astype(F32).reshape(-1, N_SEATS * 56),
        _schupf_block(state, seat),
        (opp_played * 0.25).reshape(-1, 3 * N_VALUES),
        played[:, 1:].sum(2).astype(F32) / 14.0,
        played[:, 0].sum(1).astype(F32)[:, None] / 14.0,
        _relative_owner(state, seat, trick_owner),
        _wish_hot(state.wish),
        relative(state.tichu_calls, seat).astype(F32),
        relative(state.grand_calls, seat).astype(F32),
        opp_played.sum(1) * 0.25,
        avail,
        (hand_counts >= 4).sum(2).astype(F32) / 3.0,
        _trick_block(state),
    ], axis=1)
    assert out.shape[1] == PERFECT_STATE_DIM
    return out


def encode_pre_round_state(state: BatchState, seat) -> jax.Array:
    """:func:`encode_state` with the trick-owner feature neutralised."""
    seat = _seat(seat, state.batch_size)
    return encode_state(state, seat, trick_owner=seat)


def encode_pre_round_perfect_state(state: BatchState, seat) -> jax.Array:
    seat = _seat(seat, state.batch_size)
    return encode_perfect_state(state, seat, trick_owner=seat)
