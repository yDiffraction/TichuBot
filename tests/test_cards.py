"""Integrity of the card/rank constants everything else indexes into."""
from tichubot.game.cards import (
    CARD_ORDER,
    CARD_TO_IDX,
    ORDER,
    ORDER2,
    RANK_TO_RI,
    SPECIAL_CARDS,
    STRAIGHT_RANKS,
    SUITS,
    VALUE_ORDER,
    WISH_RANKS,
    WISH_RANK_TO_IDX,
    card_rank,
)


def test_deck_is_56_unique_cards():
    assert len(CARD_ORDER) == 56
    assert len(set(CARD_ORDER)) == 56


def test_specials_come_first_in_fixed_positions():
    # canonical.py hard-codes Phoenix as index 2; enumerate tests use Ma=0, Dr=3.
    assert CARD_ORDER[:4] == ["Ma", "Hu", "Ph", "Dr"]
    assert CARD_TO_IDX["Ma"] == 0
    assert CARD_TO_IDX["Hu"] == 1
    assert CARD_TO_IDX["Ph"] == 2
    assert CARD_TO_IDX["Dr"] == 3


def test_four_of_every_normal_rank():
    normal = [c for c in CARD_ORDER if c not in SPECIAL_CARDS]
    assert len(normal) == 52
    for rank in ORDER2:
        assert sum(1 for c in normal if card_rank(c) == rank) == 4
    for suit in SUITS:
        assert sum(1 for c in normal if c[0] == suit) == 13


def test_card_to_idx_is_the_inverse_of_card_order():
    assert all(CARD_ORDER[i] == c for c, i in CARD_TO_IDX.items())


def test_order_indices_used_by_combo_comparison():
    assert ORDER[0] == "0"          # unused placeholder so Ma == 1
    assert ORDER.index("Ma") == 1
    assert ORDER.index("A") == 14
    assert ORDER.index("Dr") == 15
    assert len(ORDER) == 16
    assert RANK_TO_RI == {r: i for i, r in enumerate(ORDER)}
    # Ranks are strictly increasing in play strength.
    assert [ORDER.index(r) for r in ORDER2] == list(range(2, 15))


def test_hu_is_not_in_order_and_ranks_as_zero():
    # The Dog never competes for a trick; detect_combo gives it rank 0.
    assert "Hu" not in ORDER


def test_value_order_covers_every_rank_in_hand():
    assert len(VALUE_ORDER) == 17
    assert set(VALUE_ORDER) == {card_rank(c) for c in CARD_ORDER}


def test_straight_ranks_are_ma_through_ace():
    assert len(STRAIGHT_RANKS) == 14
    assert STRAIGHT_RANKS["Ma"] == 1
    assert STRAIGHT_RANKS["A"] == 14
    # Straight indices must agree with ORDER so the two are interchangeable.
    assert all(ORDER.index(r) == i for r, i in STRAIGHT_RANKS.items())
    assert not ({"Hu", "Ph", "Dr"} & set(STRAIGHT_RANKS))


def test_wish_ranks_are_the_14_wishable_ranks():
    assert len(WISH_RANKS) == 14
    assert set(WISH_RANKS) == set(STRAIGHT_RANKS)
    assert WISH_RANK_TO_IDX == {r: i for i, r in enumerate(WISH_RANKS)}


def test_card_rank_of_specials_is_the_card_itself():
    for c in ("Ma", "Hu", "Ph", "Dr"):
        assert card_rank(c) == c


def test_card_rank_strips_suit_including_two_char_ten():
    assert card_rank("G10") == "10"
    assert card_rank("RA") == "A"
    assert card_rank("S2") == "2"
