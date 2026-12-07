"""Masked pure transitions ``state -> state``; port of ``tensor_engine.BatchState``.

Every transition applies where its ``[B]`` *mask* is set and is a no-op
elsewhere. Reads are always from the incoming state, which reproduces the
torch port's write order (each field is written once per transition).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from tichubot_jax.tables import (
    CARD_POINTS_ARR,
    CARD_VALUE,
    DR,
    GRAND_TICHU_BONUS,
    HU,
    MA,
    MA_RANK,
    N_SEATS,
    PH,
    TICHU_BONUS,
)
from tichubot_jax.game.state import BatchState

I32 = jnp.int32


def _bc(mask, like):
    return mask.reshape(mask.shape + (1,) * (like.ndim - mask.ndim))


def _set(old, mask, new):
    """``new`` where *mask* (a ``[B]`` row mask), else ``old``."""
    return jnp.where(_bc(mask, old), jnp.asarray(new, old.dtype), old)


def seat_onehot(seat):
    return jnp.arange(N_SEATS, dtype=I32) == seat[:, None]


def gather_seat(field, seat):
    """``field[b, seat[b]]`` for a ``[B, 4, ...]`` field."""
    idx = seat.reshape((-1,) + (1,) * (field.ndim - 1))
    return jnp.take_along_axis(field, idx, axis=1)[:, 0]


def _all(state):
    return jnp.ones(state.batch_size, jnp.bool_)


# ------------------------------------------------------------------ pre-round

def call_grand(state: BatchState, calls, mask=None) -> BatchState:
    mask = _all(state) if mask is None else mask
    return state._replace(grand_calls=_set(state.grand_calls, mask, calls))


def call_tichu(state: BatchState, mask) -> BatchState:
    """The seat on turn announces a tichu, where *mask*."""
    new = state.tichu_calls | seat_onehot(state.turn)
    return state._replace(tichu_calls=_set(state.tichu_calls, mask, new))


def schupfen(state: BatchState, given, mask=None) -> BatchState:
    """``given[b, i, j]`` is the card seat i passes to seat ``(i+j+1) % 4``."""
    mask = _all(state) if mask is None else mask
    given = jnp.asarray(given, I32)
    cards = given[..., None] == jnp.arange(56, dtype=I32)            # [B, 4, 3, 56]
    out = cards.any(axis=2)                                          # [B, 4, 56]
    # seat t receives from seat i=(t-j-1)%4 its slot j
    inc = jnp.zeros_like(out)
    for j in range(3):
        inc = inc | jnp.roll(cards[:, :, j], shift=j + 1, axis=1)
    hands = (state.hands & ~out) | inc
    return state._replace(hands=_set(state.hands, mask, hands),
                          schupfs=_set(state.schupfs, mask, given))


def start_play(state: BatchState, mask=None) -> BatchState:
    """The Mahjong holder leads; trick owner back to 0."""
    mask = _all(state) if mask is None else mask
    holder = jnp.argmax(state.hands[:, :, MA], axis=1).astype(I32)
    return state._replace(turn=_set(state.turn, mask, holder),
                          trick_owner=_set(state.trick_owner, mask, 0))


# ------------------------------------------------------------------ the trick

def next_player(finish, seat, dog):
    """``Tichu.next_player``: one seat on (two for the Dog), skipping finished."""
    turn = (seat + 1 + dog.astype(I32)) % N_SEATS
    for _ in range(N_SEATS - 1):
        turn = jnp.where(gather_seat(finish, turn), (turn + 1) % N_SEATS, turn)
    return turn


def _mark_finished(state: BatchState, mask) -> BatchState:
    empty = ~state.hands.any(axis=2)
    newly = empty & ~state.finish & mask[:, None]
    rank = state.n_finished[:, None] + jnp.cumsum(newly.astype(I32), axis=1) - 1
    return state._replace(
        finish_rank=jnp.where(newly, rank, state.finish_rank),
        finish=state.finish | newly,
        n_finished=state.n_finished + newly.sum(axis=1, dtype=I32),
    )


def skip_seat(state: BatchState, mask) -> BatchState:
    """Step over a seat that is already out."""
    nxt = next_player(state.finish, state.turn, jnp.zeros_like(mask))
    return state._replace(turn=_set(state.turn, mask, nxt))


def play(state: BatchState, cards, combo_type, combo_rank, combo_length,
         wish=None, mask=None) -> BatchState:
    """The seat on turn plays *cards* ``[B, 56]``; ``Tichu.play`` + the Dragon line."""
    m = _all(state) if mask is None else mask
    wish = jnp.full_like(state.wish, -1) if wish is None else wish
    player = state.turn
    n_cards = cards.sum(axis=1, dtype=I32)
    single = n_cards == 1
    is_dog = cards[:, HU] & single
    is_lone_phoenix = cards[:, PH] & single
    is_dragon = cards[:, DR] & single

    turn_next = next_player(state.finish, player, is_dog)
    seat_cards = seat_onehot(player)[:, :, None] & cards[:, None, :]
    on_trick = m & ~is_dog
    had_trick = state.trick_type != 0

    rank = jnp.where(is_lone_phoenix,
                     jnp.where(had_trick, state.trick_rank, MA_RANK), combo_rank)
    wished = jnp.where(wish >= 0, wish, state.wish)
    satisfied = (cards & (jnp.asarray(CARD_VALUE)[None, :] == wished[:, None])).any(axis=1)
    dragon = jnp.where(is_dragon, (player + 1) % N_SEATS, -1)

    state = state._replace(
        hands=_set(state.hands, m, state.hands & ~seat_cards),
        played=_set(state.played, m, state.played | seat_cards),
        turn=_set(state.turn, m, turn_next),
        trick_owner=_set(state.trick_owner, m, jnp.where(is_dog, turn_next, player)),
        pass_counter=_set(state.pass_counter, on_trick, 0),
        trick_cards=_set(state.trick_cards, on_trick, state.trick_cards | cards),
        trick_type=_set(state.trick_type, on_trick, combo_type),
        trick_len=_set(state.trick_len, on_trick, combo_length),
        trick_rank=_set(state.trick_rank, on_trick, rank),
        wish=_set(state.wish, on_trick, jnp.where(satisfied, -1, wished)),
        pending_dragon=_set(state.pending_dragon, m, dragon),
    )
    return _mark_finished(state, m)


def player_pass(state: BatchState, mask) -> BatchState:
    """The seat on turn passes; the trick is awarded once all still in passed."""
    counter = state.pass_counter + 1
    collects = mask & (counter == N_SEATS - state.n_finished)
    recipient = jnp.where(state.pending_dragon >= 0, state.pending_dragon, state.trick_owner)
    awarded = seat_onehot(recipient)[:, :, None] & state.trick_cards[:, None, :]
    moves_on = mask & ~collects
    no_dog = jnp.zeros_like(mask)
    nxt = next_player(state.finish, state.turn, no_dog)
    # An owner already out hands the lead to the next seat still in.
    owner_out = collects & gather_seat(state.finish, state.trick_owner)
    nxt = jnp.where(owner_out, next_player(state.finish, state.trick_owner, no_dog), nxt)
    return state._replace(
        won=_set(state.won, collects, state.won | awarded),
        trick_cards=_set(state.trick_cards, collects, False),
        trick_type=_set(state.trick_type, collects, 0),
        trick_rank=_set(state.trick_rank, collects, 0),
        trick_len=_set(state.trick_len, collects, 0),
        pending_dragon=_set(state.pending_dragon, collects, -1),
        pass_counter=_set(_set(state.pass_counter, mask, counter), collects, 0),
        turn=_set(state.turn, moves_on | owner_out, nxt),
    )


# ------------------------------------------------------------------ round end

def seat_out(state: BatchState, place: int):
    """``[B]``: the seat that went out *place*-th, or -1."""
    hit = state.finish_rank == place
    return jnp.where(hit.any(axis=1), jnp.argmax(hit, axis=1).astype(I32), -1)


def double_victory(state: BatchState):
    first, second = seat_out(state, 0), seat_out(state, 1)
    return (state.n_finished >= 2) & ((first % 2) == (second % 2))


def is_over(state: BatchState):
    return (state.n_finished >= 3) | double_victory(state)


def done(state: BatchState, mask=None) -> BatchState:
    """``Tichu.done``: award the pile to its owner, sweep hands, settle the loser."""
    m = _all(state) if mask is None else mask
    owner_hot = seat_onehot(state.trick_owner)[:, :, None]
    loser = ~state.finish
    settle = m & (state.n_finished == 3)
    # Three out: the last seat's hand goes to the opponents (the seat after it).
    loser_hand = (state.hands & loser[:, :, None]).any(axis=1)
    to_opp = jnp.roll(loser, 1, axis=1)[:, :, None] & loser_hand[:, None, :]
    hands = jnp.where(_bc(settle, state.hands), state.hands & ~loser[:, :, None], state.hands)
    won = state.won | (owner_hot & state.trick_cards[:, None, :]) | hands
    won = jnp.where(_bc(settle, won), won | to_opp, won)
    first_hot = seat_onehot(seat_out(state, 0))
    loser_pile = (won & loser[:, :, None]).any(axis=1)
    settled = (won | (first_hot[:, :, None] & loser_pile[:, None, :])) & ~loser[:, :, None]
    won = jnp.where(_bc(settle, won), settled, won)
    return state._replace(
        won=_set(state.won, m, won),
        trick_cards=_set(state.trick_cards, m, False),
        hands=_set(state.hands, m, False),
    )


def card_points(state: BatchState):
    """``[B, 4]`` int32 points in each seat's won pile."""
    return (state.won.astype(jnp.float32) @ jnp.asarray(CARD_POINTS_ARR)).astype(I32)


def call_bonus(state: BatchState):
    first = seat_out(state, 0)[:, None]
    sign = jnp.where(jnp.arange(N_SEATS, dtype=I32) == first, 1, -1)
    return jnp.where(state.grand_calls, sign * GRAND_TICHU_BONUS,
                     jnp.where(state.tichu_calls, sign * TICHU_BONUS, 0))


def score(state: BatchState):
    """``[B, 2]`` int32 round points (seats 0+2, seats 1+3); call after done()."""
    pts = card_points(state)
    cards = jnp.stack([pts[:, 0] + pts[:, 2], pts[:, 1] + pts[:, 3]], axis=1)
    winner = (seat_out(state, 0) % 2)[:, None]
    double = jnp.where(jnp.arange(2, dtype=I32) == winner, 200, 0)
    table = jnp.where(double_victory(state)[:, None], double, cards)
    bonus = call_bonus(state)
    return table + jnp.stack([bonus[:, 0] + bonus[:, 2], bonus[:, 1] + bonus[:, 3]], axis=1)
