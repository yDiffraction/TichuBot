"""Legal moves: ``tensor_moves`` as pure functions over the dense move table.

Pipeline (order is load-bearing, as in the torch port): afford -> monochrome
straights -> beat the trick -> wish filter -> pass. Then :func:`compact` gives
``[B, K]`` template ids (ascending, -1 padding) and a ``[B]`` count; overflow
(count > K) is reported, never raised.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from tichubot.actions import table as T
from tichubot_jax.tables import (
    CARD_VALUE,
    N_CARDS,
    N_LEVELS,
    N_SUITS,
    N_VALUES,
    PASS_ID,
    VALUE_FACTOR,
    moves,
)

F32 = jnp.float32


def _c(x, dtype=None):
    return jnp.asarray(x, dtype=dtype)


def value_counts(hands: jax.Array) -> jax.Array:
    """``[..., 56]`` bool -> ``[..., 17]`` float32 counts."""
    return hands.astype(F32) @ _c(VALUE_FACTOR)


def _copy_index(hands: jax.Array) -> jax.Array:
    """``[B, 56]`` int32: each card's rank among the held copies of its value."""
    return (hands.astype(F32) @ _c(moves().lower_same_value)).astype(jnp.int32)


def _afford(hands, counts):
    mt = moves()
    levels = jnp.arange(N_LEVELS, dtype=F32)
    x = (counts[:, :, None] >= levels).astype(F32).reshape(counts.shape[0], -1)
    ok = (x @ _c(mt.y_t)) == N_VALUES
    sub = (hands.astype(F32) @ _c(mt.card_mask_t)) == _c(mt.card_mask_pop)
    ok = jnp.where(_c(mt.needs_card_mask), sub, ok)
    return ok.at[:, PASS_ID].set(False)


def _monochrome(hands, counts, ok):
    mt = moves()
    b = hands.shape[0]
    first = (hands & (_copy_index(hands) == 0)).astype(F32)
    by_suit = (first @ _c(mt.suit_factor)).reshape(b * N_SUITS, N_VALUES)
    covered = (by_suit @ _c(mt.mono_window_t)).reshape(b, N_SUITS, -1)
    mono = (covered == _c(mt.mono_len)).any(axis=1)
    has_second = ((counts >= 2).astype(F32) @ _c(mt.mono_window_t)) > 0
    swapped = _c(mt.variant_swapped)
    rule = jnp.where(swapped, ok & mono & has_second, ok & ~mono)
    return jnp.where(_c(mt.is_mono_row), rule, ok)


def _beats(ok, trick_type, trick_rank, trick_len):
    mt = moves()
    rules = _c(mt.beat_by_move)[trick_type]                          # [B, M]
    higher = _c(mt.beat_rank2)[None, :] > (2 * trick_rank)[:, None]
    length = _c(mt.combo_length)[None, :]
    want = trick_len[:, None]
    same_len = length == want
    allow = ((rules == T.BEAT_ALWAYS)
             | ((rules == T.BEAT_HIGHER_RANK) & higher)
             | ((rules == T.BEAT_SAME_LEN_HIGHER_RANK) & same_len & higher)
             | ((rules == T.BEAT_LONGER_OR_HIGHER) & ((length > want) | (same_len & higher))))
    return ok & allow


def _wish_and_pass(ok, trick_type, wish):
    mt = moves()
    satisfies = _c(mt.take_gt0.T)[jnp.maximum(wish, 0)]              # [B, M]
    bites = (wish >= 0) & (ok & satisfies).any(axis=1)
    ok = ok & (satisfies | ~bites[:, None])
    return ok.at[:, PASS_ID].set((trick_type != 0) & ~bites)


def legal_mask(hands, trick_type, trick_rank, trick_len, wish) -> jax.Array:
    """``[B, M]`` bool. *hands* ``[B, 56]`` bool; scalars ``[B]`` int32;
    *trick_rank* is the resolved rank; *wish* an ORDER index or -1."""
    counts = value_counts(hands)
    ok = _afford(hands, counts)
    ok = _monochrome(hands, counts, ok)
    ok = _beats(ok, trick_type, trick_rank, trick_len)
    return _wish_and_pass(ok, trick_type, wish)


def compact(ok: jax.Array, k: int) -> tuple[jax.Array, jax.Array]:
    """``([B, k] int32 ids, [B] int32 count)``; ids ascending, -1 padding.

    Rows with more than *k* legal moves keep their first *k*; callers check
    ``count > k``.
    """
    b, m = ok.shape
    order = jnp.cumsum(ok.astype(jnp.int32), axis=1) - 1
    count = order[:, -1] + 1
    col = jnp.where(ok & (order < k), order, k)
    rows = jnp.broadcast_to(jnp.arange(b, dtype=jnp.int32)[:, None], (b, m))
    ids = jnp.broadcast_to(jnp.arange(m, dtype=jnp.int32)[None, :], (b, m))
    buf = jnp.full((b, k + 1), -1, jnp.int32).at[rows, col].set(ids, mode="drop")
    return buf[:, :k], count


def enumerate_moves(hands, trick_type, trick_rank, trick_len, wish, k: int):
    return compact(legal_mask(hands, trick_type, trick_rank, trick_len, wish), k)


def materialise(hands: jax.Array, tids: jax.Array) -> jax.Array:
    """``[B, K, 56]`` bool: the cards each template takes from its hand.

    *hands* ``[B, 56]``, *tids* ``[B, K]`` (-1 padding comes back empty).
    """
    mt = moves()
    safe = jnp.maximum(tids, 0)
    counts = value_counts(hands)
    copy_index = _copy_index(hands)

    bits = _c(mt.pos)[safe]                                          # [B, K, 17]
    reach = _c(mt.take_gt0)[safe] & (counts >= 2)[:, None, :]
    swap_at = jnp.argmax(reach, axis=-1)                             # [B, K]
    at = jnp.arange(N_VALUES, dtype=jnp.int32) == swap_at[..., None]
    swapped = jnp.where(at, 2, bits)
    bits = jnp.where(_c(mt.variant_swapped)[safe][..., None], swapped, bits)

    per_card = jnp.take(bits, _c(CARD_VALUE), axis=-1)            # [B, K, 56]
    taken = hands[:, None, :] & (((per_card >> copy_index[:, None, :]) & 1) != 0)
    taken = jnp.where(_c(mt.needs_card_mask)[safe][..., None], _c(mt.card_mask)[safe], taken)
    return taken & (tids >= 0)[..., None]


FIELDS = ("combo_type", "combo_rank", "combo_length", "phoenix_role",
          "phoenix_substitute_rank", "mahjong_wish")


def candidate_fields(tids: jax.Array) -> dict[str, jax.Array]:
    """CanonicalAction scalars per template id (cards come from materialise)."""
    mt = moves()
    safe = jnp.maximum(tids, 0)
    return {name: _c(getattr(mt, name))[safe] for name in FIELDS}


def action_features(hands: jax.Array, tids: jax.Array, cards: jax.Array | None = None):
    """``[B, K, 90]`` float32 action vectors; padding rows are all zero."""
    if cards is None:
        cards = materialise(hands, tids)
    valid = (tids >= 0)[..., None]
    tail = _c(moves().feat34)[jnp.maximum(tids, 0)] * valid.astype(F32)
    out = jnp.concatenate([cards.astype(F32), tail], axis=-1)
    assert out.shape[-1] == 90 and cards.shape[-1] == N_CARDS
    return out
