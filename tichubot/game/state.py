"""State vector encoding from a seat's perspective.

Two encodings live here:
  * ``get_state`` — 245 floats, only what the seat can legally see.
  * ``get_perfect_information_state`` — 403 floats, all four hands, for the
    PPO perfect-information critic.  Layout mirrors the slice constants in
    ``tichubot/rl/ppo/perfect_information_critic.py``.

Both are seat-relative: every per-player block is ordered self, left, partner,
right, so nothing tells the net which absolute seat it is sitting in.

State dimension: 245 floats.
  0:56   card presence (own hand multi-hot over CARD_ORDER)
  56:73  value counts in hand (17 values, ×0.25)
  73:74  schupf card received from teammate (VALUE_ORDER index / 16)
  74:125 per-opponent played value counts (3 opponents × 17)
  125:128 per-opponent play counts (/ 14)
  128:129 own play count (/ 14)
  129:130 relative trick-owner seat (0=self leading, /3)
  130:144 current wish (14-hot over WISH_RANKS, all-zero if no wish)
  144:148 tichu/grand-tichu calls (1.0=GT, 0.5=T, 0.0=none; self first)
  148:165 value counts still in opponents' hands (17 values, ×0.25)
  165:233 combo availability per value (17 values × 4 flags)
  233:234 bomb count (/ 3)
  234:243 current trick combo type (9-hot; index 0 = no trick / leading)
  243:244 current trick top rank (ORDER index / 15)
  244:245 current trick length (/ 14)
"""
import numpy as np

from tichubot.game.cards import (
    CARD_ORDER,
    VALUE_ORDER,
    VALUE_TO_IDX,
    WISH_RANK_TO_IDX,
    STRAIGHT_RANKS,
    card_rank,
)
from tichubot.game.engine import Combo, detect_combo, trick_top_rank as trick_top_rank_of

STATE_DIM = 245

# Perfect-information layout (see perfect_information_critic.py):
#   0:224   card presence for all four hands, self first (4 × 56)
#   224:225 schupf card received from teammate
#   225:276 per-opponent played value counts (3 × 17)
#   276:279 per-opponent play counts (/ 14)
#   279:280 own play count (/ 14)
#   280:281 relative trick-owner seat (/ 3)
#   281:295 current wish (14-hot)
#   295:299 tichu calls (self first)
#   299:303 grand tichu calls (self first)
#   303:320 value counts played by opponents (17)
#   320:388 own combo availability per value (17 × 4)
#   388:392 per-player bomb count (/ 3, self first)
#   392:401 current trick combo type (9-hot)
#   401:402 current trick top rank (/ 15)
#   402:403 current trick length (/ 14)
PERFECT_STATE_DIM = 403

_COMBO_TO_IDX = {
    None: 0,          # no trick / leading
    Combo.SINGLE: 1,
    Combo.PAIR: 2,
    Combo.TRIPLE: 3,
    Combo.FULL_HOUSE: 4,
    Combo.STRAIGHT: 5,
    Combo.PAIR_STRAIGHT: 6,
    Combo.BOMB: 7,
    Combo.BOMB_STRAIGHT: 8,
}

# ---- precomputed tables for the 165:233 combo-availability block ----
# Straight ranks are 1..14, so a hand's ranks fit in one small int and "how many
# ranks of this window am I missing" is a popcount instead of a set difference.
# The ten 5-card windows also only depend on the hand, not on the value being
# scored, so they are scanned once per state instead of once per value.  That
# block was ~75% of get_state and ~a third of all self-play environment time.
_WINDOW_MASKS = tuple(0b11111 << start for start in range(1, 11))

# Per VALUE_ORDER entry: (window slice bounds or None, is_regular).
#
# The window range is [v_ri - 9, v_ri], *not* [v_ri - 4, v_ri]: it deliberately
# includes windows that do not contain the value at all, which is why the flag
# means "this hand holds a run at or below this value" rather than "this card
# sits in a run".  test_straight_flag_is_a_hand_level_indicator_not_a_per_value_one
# pins that; the BC checkpoints were trained on it, so do not "fix" the span.
_AVAIL_ROWS = tuple(
    (
        (max(0, STRAIGHT_RANKS[v] - 10), min(STRAIGHT_RANKS[v], 10))
        if v in STRAIGHT_RANKS
        else None,
        v not in ("Hu", "Dr", "Ph"),
    )
    for v in VALUE_ORDER
)


def _value_counts(cards) -> dict[str, int]:
    vc: dict[str, int] = {}
    for card in cards:
        v = card_rank(card)
        vc[v] = vc.get(v, 0) + 1
    return vc


def _combo_availability(val_count: dict[str, int]) -> tuple[list[float], int]:
    """The 17×4 availability flags for a hand, plus its four-of-a-kind count."""
    rank_mask = 0
    for v in val_count:
        ri = STRAIGHT_RANKS.get(v)
        if ri is not None:
            rank_mask |= 1 << ri

    # A window is playable when the hand is missing none of its five ranks, or
    # exactly one and the Phoenix is there to bridge it.
    gap_budget = 1 if "Ph" in val_count else 0
    window_ok = [(w & ~rank_mask).bit_count() <= gap_budget for w in _WINDOW_MASKS]

    flags: list[float] = []
    bomb_counter = 0
    for v, (span, is_regular) in zip(VALUE_ORDER, _AVAIL_ROWS):
        cnt = val_count.get(v, 0)

        can_straight = 0.0
        if cnt and span is not None and True in window_ok[span[0]:span[1]]:
            can_straight = 1.0

        can_pair = 1.0 if (is_regular and cnt >= 2) else 0.0
        can_triple = 1.0 if (is_regular and cnt >= 3) else 0.0
        can_bomb = 0.0
        if is_regular and cnt >= 4:
            can_bomb = 1.0
            bomb_counter += 1

        flags.extend([can_straight, can_pair, can_triple, can_bomb])

    return flags, bomb_counter


def _trick_block(tichu) -> list[float]:
    """9-hot combo type, top rank, length — the tail both encodings share."""
    trick_hot = [0.0] * 9
    trick_top_rank = 0.0
    trick_length = 0.0
    if tichu.trick:
        ct, _, top_len = detect_combo(tichu.trick[-1])
        trick_hot[_COMBO_TO_IDX[ct]] = 1.0
        # Context-aware: a Phoenix on top is worth only half a rank above the
        # card below it.  Workers rebuild the trick from this one scalar, so it
        # has to be the rank that actually must be beaten, or their legal set
        # diverges from the one preprocessing indexed taken_idx into.
        trick_top_rank = float(trick_top_rank_of(tichu.trick)) / 15.0
        trick_length = float(top_len) / 14.0
    else:
        trick_hot[0] = 1.0  # index 0 = "no trick / leading"
    return trick_hot + [trick_top_rank, trick_length]


def get_state(tichu, player: int) -> np.ndarray:
    """Encode the current Tichu game state from *player*'s perspective.

    Returns a float32 array of shape (STATE_DIM,).
    """
    hand = set(tichu.cards[player])
    val_count = _value_counts(hand)

    state: list[float] = []

    # 0:56 — own card presence
    for card in CARD_ORDER:
        state.append(1.0 if card in hand else 0.0)

    # 56:73 — value counts in hand
    for v in VALUE_ORDER:
        state.append(val_count.get(v, 0) * 0.25)

    # 73:74 — schupf received from teammate
    teammate = (player + 2) % 4
    received = tichu.schupfs[teammate][1]
    recv_rank = card_rank(received)
    schupf_idx = VALUE_TO_IDX.get(recv_rank, 0)
    state.append(float(schupf_idx) / (len(VALUE_ORDER) - 1))

    # 74:125 — per-opponent played value counts (3 × 17)
    # 125:128 — per-opponent play counts
    opp_play_counts = []
    for offset in (1, 2, 3):
        opp = (player + offset) % 4
        played = tichu.played_by[opp]
        vc = _value_counts(played)
        for v in VALUE_ORDER:
            state.append(vc.get(v, 0) * 0.25)
        opp_play_counts.append(float(len(played)) / 14.0)
    state.extend(opp_play_counts)

    # 128:129 — own play count
    state.append(float(len(tichu.played_by[player])) / 14.0)

    # 129:130 — relative trick-owner position
    seat_value = ((player - tichu.trick_owner) % 4)
    state.append(float(seat_value) / 3.0)

    # 130:144 — current wish (14-hot)
    wish_hot = [0.0] * 14
    if tichu.wish and tichu.wish in WISH_RANK_TO_IDX:
        wish_hot[WISH_RANK_TO_IDX[tichu.wish]] = 1.0
    state.extend(wish_hot)

    # 144:148 — tichu/grand-tichu calls (self-relative order)
    for offset in range(4):
        idx = (player + offset) % 4
        if tichu.grand_tichu_calls[idx]:
            state.append(1.0)
        elif tichu.tichu_calls[idx]:
            state.append(0.5)
        else:
            state.append(0.0)

    # 148:165 — value counts still in opponents' played area
    opp_vc: dict[str, int] = {}
    for offset in (1, 2, 3):
        other = (player + offset) % 4
        for card in tichu.played_by[other]:
            v = card_rank(card)
            opp_vc[v] = opp_vc.get(v, 0) + 1
    for v in VALUE_ORDER:
        state.append(opp_vc.get(v, 0) * 0.25)

    # 165:233 — combo availability (17 values × 4 flags)
    avail_flags, bomb_counter = _combo_availability(val_count)
    state.extend(avail_flags)

    # 233:234 — bomb count
    state.append(float(bomb_counter) / 3.0)

    # 234:245 — current trick combo type (9-hot; 0 = leading), top rank, length
    state.extend(_trick_block(tichu))

    assert len(state) == STATE_DIM, f"State dim mismatch: {len(state)} != {STATE_DIM}"
    # fromiter, not np.array: converting a list of Python floats straight to
    # float32 is ~35% slower, and this call alone is a quarter of get_state.
    return np.fromiter(state, dtype=np.float32, count=STATE_DIM)


def get_perfect_information_state(tichu, player: int) -> np.ndarray:
    """Encode the full game state — all four hands — relative to *player*.

    Returns a float32 array of shape (PERFECT_STATE_DIM,).  Every per-player
    block runs self, +1, +2, +3, so the absolute seat is not recoverable.
    """
    hands = [set(tichu.cards[(player + offset) % 4]) for offset in range(4)]
    val_counts = [_value_counts(h) for h in hands]

    state: list[float] = []

    # 0:224 — card presence for all four hands, self first
    for hand in hands:
        for card in CARD_ORDER:
            state.append(1.0 if card in hand else 0.0)

    # 224:225 — schupf received from teammate
    received = tichu.schupfs[(player + 2) % 4][1]
    recv_rank = card_rank(received)
    schupf_idx = VALUE_TO_IDX.get(recv_rank, 0)
    state.append(float(schupf_idx) / (len(VALUE_ORDER) - 1))

    # 225:276 — per-opponent played value counts (3 × 17)
    # 276:279 — per-opponent play counts
    opp_play_counts = []
    opp_vc: dict[str, int] = {}
    for offset in (1, 2, 3):
        played = tichu.played_by[(player + offset) % 4]
        vc = _value_counts(played)
        for v in VALUE_ORDER:
            state.append(vc.get(v, 0) * 0.25)
            opp_vc[v] = opp_vc.get(v, 0) + vc.get(v, 0)
        opp_play_counts.append(float(len(played)) / 14.0)
    state.extend(opp_play_counts)

    # 279:280 — own play count
    state.append(float(len(tichu.played_by[player])) / 14.0)

    # 280:281 — relative trick-owner position
    state.append(float((player - tichu.trick_owner) % 4) / 3.0)

    # 281:295 — current wish (14-hot)
    wish_hot = [0.0] * 14
    if tichu.wish and tichu.wish in WISH_RANK_TO_IDX:
        wish_hot[WISH_RANK_TO_IDX[tichu.wish]] = 1.0
    state.extend(wish_hot)

    # 295:299 — tichu calls, 299:303 — grand tichu calls (self-relative order)
    for calls in (tichu.tichu_calls, tichu.grand_tichu_calls):
        for offset in range(4):
            state.append(1.0 if calls[(player + offset) % 4] else 0.0)

    # 303:320 — value counts played by opponents
    for v in VALUE_ORDER:
        state.append(opp_vc.get(v, 0) * 0.25)

    # 320:388 — own combo availability (17 values × 4 flags)
    avail_flags, _ = _combo_availability(val_counts[0])
    state.extend(avail_flags)

    # 388:392 — per-player bomb count (self first)
    for vc in val_counts:
        state.append(sum(c >= 4 for c in vc.values()) / 3.0)

    # 392:403 — current trick combo type (9-hot), top rank, length
    state.extend(_trick_block(tichu))

    assert len(state) == PERFECT_STATE_DIM, (
        f"State dim mismatch: {len(state)} != {PERFECT_STATE_DIM}"
    )
    return np.fromiter(state, dtype=np.float32, count=PERFECT_STATE_DIM)
