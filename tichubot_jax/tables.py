"""Static tables as numpy, built from the reference's own tables.

Kept as numpy so they embed as constants in whatever program uses them; every
index column is int32 (x64 is off) and every matmul factor float32 (0/1
entries, so exact under any matmul precision).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from tichubot.actions import table as T
from tichubot.game.cards import (
    CARD_ORDER,
    ORDER,
    RANK_TO_RI,
    SPECIAL_CARDS,
    SUITS,
    VALUE_ORDER,
    VALUE_TO_IDX,
    WISH_RANKS,
    card_rank,
)
from tichubot.game.state import _AVAIL_ROWS, _WINDOW_MASKS

N_SEATS = 4
N_CARDS = 56
HAND_SIZE = 14
N_VALUES = len(VALUE_ORDER)          # 17
N_WINDOWS = len(_WINDOW_MASKS)       # 10
N_WISH = len(WISH_RANKS)             # 14
N_COMBO_TYPES = 9
N_SUITS = len(SUITS)
N_LEVELS = T.MAX_COPIES + 1
WINDOW_LEN = 5
PH_VALUE = VALUE_TO_IDX["Ph"]

MA, HU, PH, DR = 0, 1, 2, 3          # CARD_ORDER indices of the specials
MA_RANK = RANK_TO_RI["Ma"]
PASS_ID = 0
MAX_CANDIDATES = 1544                # see tichubot.actions.tensor_moves

# Copied from tichubot.eval.simulate (which imports torch); pinned by a test.
CARD_POINTS = {"5": 5, "10": 10, "K": 10, "Dr": 25, "Ph": -25}
GRAND_TICHU_BONUS = 200
TICHU_BONUS = 100

CARD_VALUE = np.array([VALUE_TO_IDX[card_rank(c)] for c in CARD_ORDER], np.int32)
CARD_POINTS_ARR = np.array([CARD_POINTS.get(card_rank(c), 0) for c in CARD_ORDER],
                           np.float32)

# card mask -> value counts
VALUE_FACTOR = np.zeros((N_CARDS, N_VALUES), np.float32)
VALUE_FACTOR[np.arange(N_CARDS), CARD_VALUE] = 1.0

# ---- state encoder: straight windows and the availability span
WINDOWS = np.zeros((N_WINDOWS, N_VALUES), np.float32)
for _w, _mask in enumerate(_WINDOW_MASKS):
    for _ri in range(len(ORDER)):
        if _mask >> _ri & 1:
            WINDOWS[_w, VALUE_TO_IDX[ORDER[_ri]]] = 1.0
AVAIL_SPAN = np.zeros((N_VALUES, N_WINDOWS), np.float32)
STRAIGHT_ELIGIBLE = np.zeros(N_VALUES, bool)
REGULAR = np.zeros(N_VALUES, bool)
for _v, (_span, _is_regular) in enumerate(_AVAIL_ROWS):
    REGULAR[_v] = _is_regular
    if _span is not None:
        STRAIGHT_ELIGIBLE[_v] = True
        AVAIL_SPAN[_v, _span[0]:_span[1]] = 1.0


def _suit_of(card: str) -> int:
    return -1 if card in SPECIAL_CARDS else SUITS.index(card[0])


class Moves:
    """The move table as dense numpy columns over all ``M`` templates."""

    def __init__(self, table: T.MoveTable):
        m = len(table)
        self.n_templates = m
        self.y_t = table.y_matrix(np.float32).T.copy()               # [85, M]
        self.take_gt0 = table.take > 0                                # [M, 17]
        self.pos = table.pos.astype(np.int32)                         # [M, 17]
        self.card_mask = table.card_mask.astype(bool)                 # [M, 56]
        self.needs_card_mask = table.needs_card_mask.astype(bool)     # [M]
        self.card_mask_t = self.card_mask.T.astype(np.float32)        # [56, M]
        self.card_mask_pop = self.card_mask.sum(1).astype(np.float32)  # [M]
        self.combo_type = table.combo_type.astype(np.int32)
        self.combo_rank = table.combo_rank.astype(np.int32)
        self.combo_length = table.combo_length.astype(np.int32)
        self.phoenix_role = table.phoenix_role.astype(np.int32)
        self.phoenix_substitute_rank = table.phoenix_substitute_rank.astype(np.int32)
        self.mahjong_wish = table.mahjong_wish.astype(np.int32)
        self.beat_rank2 = table.beat_rank2.astype(np.int32)
        self.beat = table.beat.astype(np.int32)                       # [9, 9]
        self.beat_by_move = self.beat[:, self.combo_type]             # [9, M]
        self.feat34 = table.feat34.astype(np.float32)                 # [M, 34]
        self.variant_swapped = table.variant == T.VARIANT_SWAPPED     # [M]

        # Plain/swapped straight rows: the monochrome rule, dense over M.
        self.is_mono_row = (table.family == T.FAM_STRAIGHT) & (table.phoenix_role == 0)
        win = (table.take > 0) & self.is_mono_row[:, None]
        self.mono_window_t = win.T.astype(np.float32)                 # [17, M]
        self.mono_len = win.sum(1).astype(np.float32)                 # [M]

        lower = np.zeros((N_CARDS, N_CARDS), np.float32)
        suit_factor = np.zeros((N_CARDS, N_SUITS * N_VALUES), np.float32)
        for c, card in enumerate(CARD_ORDER):
            v = int(CARD_VALUE[c])
            for d in range(c):
                if int(CARD_VALUE[d]) == v:
                    lower[d, c] = 1.0
            s = _suit_of(card)
            if s >= 0:
                suit_factor[c, s * N_VALUES + v] = 1.0
        self.lower_same_value = lower                                 # [56, 56]
        self.suit_factor = suit_factor                                # [56, 68]


@lru_cache(maxsize=None)
def moves() -> Moves:
    return Moves(T.get_move_table())
