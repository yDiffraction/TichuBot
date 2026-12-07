"""Batched observation encoders: ``get_state`` (245) and the 403-dim critic view.

Phase 4 of the on-device roadmap.  ``game/state.py`` builds one Python list of
floats per decision, and that plus ``enumerate_legal_actions`` is three quarters
of collection; here the same two layouts come out of a handful of matmuls over a
:class:`~tichubot.game.tensor_engine.BatchState`, ``B`` rounds at a time.

Every number is bit-for-bit the one the reference produces, because the four
network architectures and every existing checkpoint are downstream of these
layouts.  Nothing about the encoding is re-designed here — only how it is
computed:

* value counts are a static ``56x17`` matmul against the card mask;
* play counts are sums over the same mask;
* the call, wish and trick blocks are scatters and one-hots;
* every per-player block is *seat-relative*, which is a gather along the seat
  axis rather than four indexed reads.

The one block that is more than transcription is combo availability
(``165:233``).  The reference asks "how many of this window's five ranks am I
missing" as a ``bit_count`` over a rank bitmask; the batched form asks the same
question as ``missing = 5 - present @ WINDOWS.T`` and then
``window_ok = missing <= has_phoenix``.  Same semantics, one matmul, no loop over
the ten windows.

Two details are pinned rather than re-derived, both because the checkpoints were
trained on them:

* **The span.**  ``_AVAIL_ROWS`` scans the windows ``[v-9, v]``, not ``[v-4, v]``,
  so the straight flag means "this hand holds a run at or below this value"
  rather than "this card sits in a run".  ``WINDOWS`` and ``AVAIL_SPAN`` below are
  built *from* ``_WINDOW_MASKS`` and ``_AVAIL_ROWS`` instead of from the rule, so
  the span cannot drift from the reference's.
* **The trick.**  ``trick_rank`` is the resolved rank — what ``trick_top_rank``
  returns — which is exactly what :class:`BatchState` already stores, so the tail
  of both vectors is a straight read of the three trick scalars.

The pre-round mutation is gone.  ``pre_round_state`` neutralises the trick-owner
feature by assigning ``t.trick_owner = seat`` before encoding, which is why the
perfect-information state had to be taken *after* it; here that is a
``trick_owner=`` argument and neither encoder can be affected by the order the
other was called in.  :func:`encode_pre_round_state` is the same idea named.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from torch import Tensor

from tichubot.game.cards import ORDER, VALUE_ORDER, VALUE_TO_IDX, WISH_RANKS
# Built from the reference's own tables, not from the rules they encode: the
# window span is a quirk the BC checkpoints were trained on, and re-deriving it
# here would be the one way to get it subtly wrong.
from tichubot.game.state import (
    PERFECT_STATE_DIM,
    STATE_DIM,
    _AVAIL_ROWS,
    _WINDOW_MASKS,
)
from tichubot.game.tensor_engine import (
    CARD_VALUE_NP,
    BatchState,
    N_CARDS,
    N_SEATS,
    arange,
)

__all__ = [
    "encode_state",
    "encode_perfect_state",
    "encode_pre_round_state",
    "encode_pre_round_perfect_state",
    "STATE_DIM",
    "PERFECT_STATE_DIM",
]

N_VALUES = len(VALUE_ORDER)          # 17
N_WINDOWS = len(_WINDOW_MASKS)       # 10
N_WISH = len(WISH_RANKS)             # 14
N_COMBO_TYPES = 9                    # index 0 = no trick / leading
WINDOW_LEN = 5                       # ranks in a straight window
PH_VALUE = VALUE_TO_IDX["Ph"]

# ------------------------------------------------------------------ constants
#
# All static, all tiny, all uploaded once per device by ``_const``.

# Card mask -> value counts.  ``VALUE_FACTOR[c, v] = 1`` when card c has value v.
VALUE_FACTOR = np.zeros((N_CARDS, N_VALUES), dtype=np.float32)
VALUE_FACTOR[np.arange(N_CARDS), CARD_VALUE_NP] = 1.0

# The ten 5-card straight windows as value indicators, read off the reference's
# rank bitmasks so the two cannot disagree about which ranks a window spans.
WINDOWS = np.zeros((N_WINDOWS, N_VALUES), dtype=np.float32)
for _w, _mask in enumerate(_WINDOW_MASKS):
    for _ri in range(len(ORDER)):
        if _mask >> _ri & 1:
            WINDOWS[_w, VALUE_TO_IDX[ORDER[_ri]]] = 1.0

# Which windows each value scans, and the two per-value flags the block needs.
AVAIL_SPAN = np.zeros((N_VALUES, N_WINDOWS), dtype=np.float32)
STRAIGHT_ELIGIBLE = np.zeros(N_VALUES, dtype=bool)
REGULAR = np.zeros(N_VALUES, dtype=bool)
for _v, (_span, _is_regular) in enumerate(_AVAIL_ROWS):
    REGULAR[_v] = _is_regular
    if _span is not None:
        STRAIGHT_ELIGIBLE[_v] = True
        AVAIL_SPAN[_v, _span[0]:_span[1]] = 1.0

_CONSTANTS = {
    "value_factor": VALUE_FACTOR,
    "windows": WINDOWS,
    "avail_span": AVAIL_SPAN,
    "straight_eligible": STRAIGHT_ELIGIBLE,
    "regular": REGULAR,
    "card_value": CARD_VALUE_NP,
}


@lru_cache(maxsize=None)
def _const(name: str, device: torch.device, dtype: torch.dtype) -> Tensor:
    """A static table, uploaded once per device rather than per call."""
    return torch.from_numpy(_CONSTANTS[name]).to(device=device, dtype=dtype)


def _f32(name: str, device: torch.device) -> Tensor:
    return _const(name, device, torch.float32)


# -------------------------------------------------------------------- helpers

def _seat_column(seat: Tensor | int, state: BatchState) -> Tensor:
    """``[B]`` int64: the seat being encoded, per round."""
    if not isinstance(seat, Tensor):
        seat = torch.full((state.batch_size,), int(seat), device=state.device)
    return seat.long()


def _relative(field: Tensor, seat: Tensor) -> Tensor:
    """Reorder a ``[B, 4, ...]`` field into self, +1, +2, +3.

    Every per-player block of both encodings is seat-relative, which is what
    keeps the absolute seat out of the observation.  With a seat per round this
    is a gather rather than a roll, and it costs the same.
    """
    idx = (seat.unsqueeze(1) + arange(N_SEATS, field.device)) % N_SEATS
    if field.dim() > 2:
        idx = idx.reshape(idx.shape + (1,) * (field.dim() - 2))
    return field.gather(1, idx.expand_as(field))


def _value_counts(mask: Tensor) -> Tensor:
    """``[..., 56]`` card mask -> ``[..., 17]`` counts per value.

    The 56x17 matmul the roadmap names.  Counts are 0..4, so float32 carries
    them exactly and every comparison below is an integer comparison in disguise.
    """
    return mask.to(torch.float32) @ _f32("value_factor", mask.device)


def _combo_availability(counts: Tensor) -> tuple[Tensor, Tensor]:
    """``([B, 68], [B])``: the 17x4 availability flags and the four-of-a-kind count.

    ``_combo_availability`` in the reference, with the popcount over a rank
    bitmask replaced by the window matmul.  A window is playable when the hand is
    missing none of its five ranks, or exactly one and the Phoenix can bridge it;
    a value's straight flag is then "the hand holds this value *and* some window
    in its span is playable".
    """
    device = counts.device
    present = (counts > 0).to(torch.float32)
    missing = WINDOW_LEN - present @ _f32("windows", device).T          # [B, 10]
    gap_budget = present[:, PH_VALUE].unsqueeze(1)                      # [B, 1]
    window_ok = (missing <= gap_budget).to(torch.float32)               # [B, 10]

    reachable = (window_ok @ _f32("avail_span", device).T) > 0          # [B, 17]
    regular = _const("regular", device, torch.bool)
    can_straight = reachable & _const("straight_eligible", device, torch.bool) & (counts > 0)
    can_pair = regular & (counts >= 2)
    can_triple = regular & (counts >= 3)
    can_bomb = regular & (counts >= 4)

    flags = torch.stack([can_straight, can_pair, can_triple, can_bomb], dim=2)
    return flags.to(torch.float32).flatten(1), can_bomb.sum(dim=1).to(torch.float32)


def _wish_hot(wish: Tensor) -> Tensor:
    """``[B, 14]``: the outstanding wish, all-zero when there is none.

    ``WISH_RANKS`` is ``ORDER[1:15]``, so the ORDER index :class:`BatchState`
    stores is the wish index plus one and -1 falls off the end by itself.
    """
    ranks = arange(N_WISH, wish.device)
    return (ranks == (wish.long() - 1).unsqueeze(1)).to(torch.float32)


def _schupf_block(state: BatchState, seat: Tensor) -> Tensor:
    """``[B, 1]``: the value of the card the teammate passed, over 16.

    Relative index 2 is the partner, and index 1 of a seat's three schupfs is the
    card it passes two seats on — ``schupfs[teammate][1]``.  Before the exchange
    the column is -1 and the feature is 0.0, which is what the reference's
    ``VALUE_TO_IDX.get(card_rank(""), 0)`` produces for ``NO_SCHUPFS``.
    """
    card = _relative(state.schupfs, seat)[:, 2, 1].long()
    value = _const("card_value", state.device, torch.int64)[card.clamp(min=0)]
    value = torch.where(card >= 0, value, torch.zeros_like(value))
    return (value.to(torch.float32) / (N_VALUES - 1)).unsqueeze(1)


def _trick_block(state: BatchState) -> Tensor:
    """``[B, 11]``: the 9-hot combo type, the top rank and the length.

    The tail both encodings share.  ``trick_type`` is 0 for "no trick / leading",
    which is the reference's index 0, and ``trick_rank`` is already the *resolved*
    rank, so a Phoenix on top compares as the card underneath it.
    """
    # A comparison against a row rather than ``one_hot``, which validates its
    # argument with ``self.max().item()`` whatever ``num_classes`` says and so
    # reads the device on every call.  This is reached twice a tick -- both
    # encodings end here -- and on XLA a host read is a graph cut, which is the
    # one thing the padded tick is built to avoid.  ``trick_type`` is 0..8 by
    # construction, so there was nothing for the validation to catch.
    hot = (state.trick_type.long().unsqueeze(1)
           == arange(N_COMBO_TYPES, state.device)).to(torch.float32)
    return torch.cat([
        hot,
        state.trick_rank.to(torch.float32).unsqueeze(1) / 15.0,
        state.trick_len.to(torch.float32).unsqueeze(1) / 14.0,
    ], dim=1)


def _relative_owner(state: BatchState, seat: Tensor, trick_owner: Tensor | None) -> Tensor:
    """``[B, 1]``: ``(seat - trick_owner) % 4 / 3``, or 0 when *trick_owner* is the
    seat itself — which is how the pre-round encodings neutralise it."""
    owner = state.trick_owner if trick_owner is None else trick_owner
    if not isinstance(owner, Tensor):
        owner = torch.full_like(seat, int(owner))
    return (((seat - owner.long()) % N_SEATS).to(torch.float32) / 3.0).unsqueeze(1)


# ------------------------------------------------------------- the observation

def encode_state(
    state: BatchState,
    seat: Tensor | int,
    *,
    trick_owner: Tensor | None = None,
) -> Tensor:
    """``[B, 245]`` float32: ``get_state(tichu, seat)`` for every round at once.

    *seat* is a ``[B]`` column of seats — one per round, because rounds sitting at
    different points of the turn order share every kernel here — or a single int
    for the whole batch.  Encoding all four seats is four calls; the blocks are
    small enough that the launches dominate either way.

    *trick_owner* overrides :attr:`BatchState.trick_owner` for the 129:130
    feature only.  Pass the seat itself to reproduce ``pre_round_state``, which
    does it by mutating the game — see :func:`encode_pre_round_state`.
    """
    seat = _seat_column(seat, state)
    hands = _relative(state.hands, seat)                 # [B, 4, 56]
    played = _relative(state.played, seat)               # [B, 4, 56]
    own = hands[:, 0]
    counts = _value_counts(own)                          # [B, 17]
    opp_played = _value_counts(played[:, 1:])            # [B, 3, 17]
    avail, bombs = _combo_availability(counts)

    grand = _relative(state.grand_calls, seat)
    tichu = _relative(state.tichu_calls, seat)
    calls = torch.where(grand, 1.0, torch.where(tichu, 0.5, 0.0))

    blocks = [
        own.to(torch.float32),                                    # 0:56
        counts * 0.25,                                            # 56:73
        _schupf_block(state, seat),                               # 73:74
        (opp_played * 0.25).flatten(1),                           # 74:125
        played[:, 1:].sum(dim=2).to(torch.float32) / 14.0,        # 125:128
        played[:, 0].sum(dim=1).to(torch.float32).unsqueeze(1) / 14.0,   # 128:129
        _relative_owner(state, seat, trick_owner),                # 129:130
        _wish_hot(state.wish),                                    # 130:144
        calls,                                                    # 144:148
        opp_played.sum(dim=1) * 0.25,                             # 148:165
        avail,                                                    # 165:233
        (bombs / 3.0).unsqueeze(1),                               # 233:234
        _trick_block(state),                                      # 234:245
    ]
    out = torch.cat(blocks, dim=1)
    assert out.shape[1] == STATE_DIM, f"{out.shape[1]} != {STATE_DIM}"
    return out


# ---------------------------------------------------------- the critic's view

def encode_perfect_state(
    state: BatchState,
    seat: Tensor | int,
    *,
    trick_owner: Tensor | None = None,
) -> Tensor:
    """``[B, 403]`` float32: ``get_perfect_information_state`` for every round.

    All four hands, self first, for the PPO critic — see the slice constants in
    ``rl/ppo/perfect_information_critic.py``.  Same arguments as
    :func:`encode_state`; the two share every block they have in common, which is
    most of them.
    """
    seat = _seat_column(seat, state)
    hands = _relative(state.hands, seat)                 # [B, 4, 56]
    played = _relative(state.played, seat)
    hand_counts = _value_counts(hands)                   # [B, 4, 17]
    opp_played = _value_counts(played[:, 1:])            # [B, 3, 17]
    avail, _ = _combo_availability(hand_counts[:, 0])

    blocks = [
        hands.to(torch.float32).flatten(1),                        # 0:224
        _schupf_block(state, seat),                                # 224:225
        (opp_played * 0.25).flatten(1),                            # 225:276
        played[:, 1:].sum(dim=2).to(torch.float32) / 14.0,         # 276:279
        played[:, 0].sum(dim=1).to(torch.float32).unsqueeze(1) / 14.0,   # 279:280
        _relative_owner(state, seat, trick_owner),                 # 280:281
        _wish_hot(state.wish),                                     # 281:295
        _relative(state.tichu_calls, seat).to(torch.float32),      # 295:299
        _relative(state.grand_calls, seat).to(torch.float32),      # 299:303
        opp_played.sum(dim=1) * 0.25,                              # 303:320
        avail,                                                     # 320:388
        (hand_counts >= 4).sum(dim=2).to(torch.float32) / 3.0,     # 388:392
        _trick_block(state),                                       # 392:403
    ]
    out = torch.cat(blocks, dim=1)
    assert out.shape[1] == PERFECT_STATE_DIM, f"{out.shape[1]} != {PERFECT_STATE_DIM}"
    return out


# ------------------------------------------------------------ the pre-round pair

def encode_pre_round_state(state: BatchState, seat: Tensor | int) -> Tensor:
    """:func:`encode_state` with the trick-owner feature neutralised.

    ``pre_round_state``: nothing has been led, so ``(seat - trick_owner) % 4``
    would encode nothing but the distance to seat 0 — a seat id dressed up as a
    game feature.  The reference gets there by assigning ``t.trick_owner = seat``,
    which is a mutation the caller then has to sequence around; this does not
    touch the state at all.
    """
    seat = _seat_column(seat, state)
    return encode_state(state, seat, trick_owner=seat)


def encode_pre_round_perfect_state(state: BatchState, seat: Tensor | int) -> Tensor:
    """:func:`encode_perfect_state` under the same neutralisation.

    The reference reaches this by accident — ``pre_round_state`` mutated
    ``trick_owner`` and the critic's encoding was taken afterwards — so it has to
    be asked for explicitly here, and the grand-tichu observation is checked
    against the reference rather than assumed to follow.
    """
    seat = _seat_column(seat, state)
    return encode_perfect_state(state, seat, trick_owner=seat)
