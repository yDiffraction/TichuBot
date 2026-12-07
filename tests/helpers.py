"""Shared helpers for the game-engine tests (imported, not a pytest plugin).

No mocks anywhere: every helper builds a real Tichu instance with real cards.
"""
import random

from tichubot.game.cards import CARD_ORDER
from tichubot.game.engine import Combo, Tichu, detect_combo, trick_top_rank

# ---------------------------------------------------------------- construction

FILLER = ["G2", "G3", "G4"]


def make_game(
    hands: list[list[str]],
    *,
    trick: list[list[str]] | None = None,
    trick_owner: int | None = None,
    wish: str = "",
    turn: int = 0,
) -> Tichu:
    """Build a Tichu in a playable state.

    *hands* may be shorter than 4; missing seats get an empty hand.  Schupf
    records are filled with placeholder cards because get_state reads
    ``schupfs[teammate][1]`` unconditionally.
    """
    t = Tichu()
    padded = [list(h) for h in hands] + [[] for _ in range(4 - len(hands))]
    t.assign_cards(padded)
    t.schupfs = [list(FILLER) for _ in range(4)]
    t.trick = [list(p) for p in trick] if trick else []
    t.trick_owner = trick_owner if trick_owner is not None else (1 if trick else 0)
    t.wish = wish
    t.turn = turn
    return t


def deal(seed: int) -> list[list[str]]:
    """Deal all 56 cards into four 14-card hands."""
    deck = CARD_ORDER[:]
    random.Random(seed).shuffle(deck)
    return [deck[i * 14 : (i + 1) * 14] for i in range(4)]


# -------------------------------------------------------------------- rules ref

BOMBS = (Combo.BOMB, Combo.BOMB_STRAIGHT)


def beats(move: list[str], trick: list[list[str]]) -> bool:
    """Reference implementation of "does *move* legally beat the *trick*".

    Written from the Tichu rules, independent of get_moves, so it can be used
    to check move generation.  Takes the whole trick rather than just its top
    play: a Phoenix single is worth half a rank above the card it was played on
    (1.5 when it leads), which the top play alone does not tell you.  The
    Phoenix *as a move* beats any single but the Dragon.
    """
    top = trick[-1]
    ct_m, ri_m, len_m = detect_combo(move)
    ct_t, _, len_t = detect_combo(top)
    ri_t = trick_top_rank(trick)

    if ct_m in BOMBS and ct_t not in BOMBS:
        return True
    if ct_m == Combo.BOMB_STRAIGHT and ct_t == Combo.BOMB:
        return True
    if ct_m == Combo.BOMB and ct_t == Combo.BOMB_STRAIGHT:
        return False
    if ct_m == Combo.BOMB_STRAIGHT and ct_t == Combo.BOMB_STRAIGHT:
        # Length first, then rank: a longer straight flush wins outright.
        return (len_m, ri_m) > (len_t, ri_t)
    if ct_m != ct_t or len_m != len_t:
        return False
    if move == ["Ph"] and ct_t == Combo.SINGLE:
        return top != ["Dr"]
    return ri_m > ri_t


def is_sub_multiset(move: list[str], hand: list[str]) -> bool:
    """True if *move* can be taken from *hand* without reusing a card."""
    remaining = list(hand)
    for card in move:
        if card not in remaining:
            return False
        remaining.remove(card)
    return True
