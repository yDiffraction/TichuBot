"""CanonicalAction: hashable, exactly-comparable action representation.

This is what gets stored on disk and used for equality/indexing.
The dense 90-float vector is computed from this at training time.

Combo type indices:
  0 = pass
  1 = single
  2 = pair
  3 = triple
  4 = full_house
  5 = straight
  6 = pair_straight
  7 = bomb_4
  8 = bomb_straight_flush

Phoenix role:
  0 = not in play
  1 = played as single
  2 = substituting in combo

Dragon recipient:
  0 = left opponent
  1 = right opponent
  -1 = dragon not played / dragon did not win trick
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CanonicalAction:
    # Sorted tuple of card indices (0..55 per CARD_ORDER). Empty for pass.
    cards: tuple[int, ...]
    # Combo type id (0-8).
    combo_type: int
    # Number of cards in the combo.
    combo_length: int
    # ORDER index of the "rank" this combo represents for beating-rules purposes.
    # Singles: card ORDER index. Pairs/triples: rank of the pair/triple.
    # Full house: rank of the triple component. Straights/pair-straights: highest rank.
    # Bombs: ORDER index of the bomb rank (4-bomb) or highest card (SF-bomb).
    # Pass: 0.
    combo_rank: int
    # Phoenix role: 0, 1, or 2.
    phoenix_role: int
    # If phoenix substitutes or plays as single: ORDER index of the rank it represents.
    # -1 if Phoenix not in action.
    phoenix_substitute_rank: int
    # Mahjong wish: ORDER index of the wished rank (1-14), or -1 if no wish.
    mahjong_wish: int
    # Dragon recipient: 0 (left opp), 1 (right opp), or -1.
    dragon_recipient: int

    def __post_init__(self):
        # cards must be sorted
        assert self.cards == tuple(sorted(self.cards)), "cards must be sorted"
        # pass invariants
        if self.combo_type == 0:
            assert not self.cards, "pass has no cards"
            assert self.combo_length == 0
            assert self.combo_rank == 0
            assert self.phoenix_role == 0
            assert self.phoenix_substitute_rank == -1
            assert self.mahjong_wish == -1
            assert self.dragon_recipient == -1
        # Phoenix card is index 2 in CARD_ORDER
        ph_in_cards = 2 in self.cards
        if ph_in_cards:
            assert self.phoenix_role != 0, "Phoenix in cards but phoenix_role=0"
        if self.phoenix_role == 2:
            assert self.phoenix_substitute_rank >= 1, (
                "substituting Phoenix must have substitute rank >= 1"
            )
        # Bombs never include Phoenix
        if self.combo_type in (7, 8):
            assert 2 not in self.cards, "bombs cannot include Phoenix"

    def sort_key(self) -> tuple:
        """Deterministic ordering for legal-action lists."""
        return (
            self.combo_type,
            self.combo_rank,
            self.combo_length,
            self.cards,
            self.phoenix_substitute_rank,
            self.mahjong_wish,
            self.dragon_recipient,
        )


# Convenience factory for the pass action.
PASS_ACTION = CanonicalAction(
    cards=(),
    combo_type=0,
    combo_length=0,
    combo_rank=0,
    phoenix_role=0,
    phoenix_substitute_rank=-1,
    mahjong_wish=-1,
    dragon_recipient=-1,
)
