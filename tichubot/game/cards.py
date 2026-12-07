"""Card and rank constants shared across the entire package."""

CARD_ORDER = ["Ma", "Hu", "Ph", "Dr"] + [
    s + r
    for s in ["G", "S", "B", "R"]
    for r in ["2", "3", "4", "5", "6", "7", "8", "9", "10", "B", "D", "K", "A"]
]  # 56 cards; indices 0-55

CARD_TO_IDX = {c: i for i, c in enumerate(CARD_ORDER)}

# Rank ordering used for combo comparison.
# Index 0 is an unused placeholder so that Ma=1, 2=2, ..., A=14, Dr=15.
ORDER = ["0", "Ma", "2", "3", "4", "5", "6", "7", "8", "9", "10", "B", "D", "K", "A", "Dr"]
RANK_TO_RI = {r: i for i, r in enumerate(ORDER)}  # Ma->1, Dr->15

# Normal consecutive ranks (no specials); used for straight-flush detection.
ORDER2 = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "B", "D", "K", "A"]
ORDER2_TO_IDX = {r: i for i, r in enumerate(ORDER2)}

# All 17 "values" used in the state vector (includes both Hu/Dr/Ph specials).
VALUE_ORDER = ["Hu", "Ma", "2", "3", "4", "5", "6", "7", "8", "9", "10", "B", "D", "K", "A", "Dr", "Ph"]
VALUE_TO_IDX = {v: i for i, v in enumerate(VALUE_ORDER)}

# Ranks that can appear in straights (Ma=1 .. A=14 via ORDER index).
STRAIGHT_RANKS = {
    "Ma": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
    "8": 8, "9": 9, "10": 10, "B": 11, "D": 12, "K": 13, "A": 14,
}

# 14 ranks eligible for a Mahjong wish (Ma + 2-A).
WISH_RANKS = ["Ma", "2", "3", "4", "5", "6", "7", "8", "9", "10", "B", "D", "K", "A"]
WISH_RANK_TO_IDX = {r: i for i, r in enumerate(WISH_RANKS)}

SPECIAL_CARDS = frozenset({"Ma", "Hu", "Ph", "Dr"})
SUITS = ("G", "S", "B", "R")


def card_rank(card: str) -> str:
    """Return the rank string of a card: special cards return themselves."""
    return card if card in SPECIAL_CARDS else card[1:]
