"""Tests for detect_combo in tichubot.game.engine.

detect_combo classifies a *legal* play; it does no validation, so these tests
only feed it plays the rules allow (which is all get_moves ever produces).
"""
import pytest

from tichubot.game.cards import ORDER
from tichubot.game.engine import Combo, detect_combo


# --------------------------------------------------------------------- singles

@pytest.mark.parametrize(
    "card, rank",
    [("G2", 2), ("S10", 10), ("BB", 11), ("RD", 12), ("GK", 13), ("SA", 14)],
)
def test_single_normal_card_rank(card, rank):
    assert detect_combo([card]) == (Combo.SINGLE, rank, 1)


def test_single_mahjong_is_rank_one():
    assert detect_combo(["Ma"]) == (Combo.SINGLE, 1, 1)


def test_single_dog_ranks_below_everything():
    # The Dog cannot win a trick; rank 0 is below Mahjong.
    assert detect_combo(["Hu"]) == (Combo.SINGLE, 0, 1)


def test_single_dragon_is_the_highest_rank():
    assert detect_combo(["Dr"]) == (Combo.SINGLE, 15, 1)


def test_single_phoenix_sits_between_ace_and_dragon():
    # Documented simplification: Phoenix as a single is ranked at Ace (14),
    # so the Dragon beats it and nothing else does.
    ct, ri, length = detect_combo(["Ph"])
    assert (ct, length) == (Combo.SINGLE, 1)
    assert ri == ORDER.index("A")
    assert ri < ORDER.index("Dr")


# ----------------------------------------------------------- pairs and triples

def test_pair_rank_is_the_shared_rank():
    assert detect_combo(["G7", "S7"]) == (Combo.PAIR, 7, 2)


def test_pair_with_phoenix_takes_the_named_rank():
    assert detect_combo(["GK", "Ph"]) == (Combo.PAIR, ORDER.index("K"), 2)


def test_triple_rank_is_the_shared_rank():
    assert detect_combo(["G7", "S7", "B7"]) == (Combo.TRIPLE, 7, 3)


def test_triple_with_phoenix():
    assert detect_combo(["GD", "SD", "Ph"]) == (Combo.TRIPLE, ORDER.index("D"), 3)


# ------------------------------------------------------------------- 4-of-kind

def test_four_of_a_kind_is_a_bomb():
    assert detect_combo(["G9", "S9", "B9", "R9"]) == (Combo.BOMB, 9, 4)


def test_bomb_ranks_rise_with_the_card():
    _, low, _ = detect_combo(["G2", "S2", "B2", "R2"])
    _, high, _ = detect_combo(["GA", "SA", "BA", "RA"])
    assert low < high


def test_three_of_a_kind_plus_phoenix_is_not_a_bomb():
    # Bombs may never contain the Phoenix.
    ct, _, _ = detect_combo(["G9", "S9", "B9", "Ph"])
    assert ct != Combo.BOMB


# ------------------------------------------------------------------ full house

def test_full_house_strength_uses_triple_not_max_card():
    # Triple of 5s + pair of Ks: strength must be the triple's rank (5), not K.
    combo, rank, length = detect_combo(["G5", "S5", "B5", "GK", "SK"])
    assert combo == Combo.FULL_HOUSE
    assert rank == ORDER.index("5")
    assert length == 5


def test_full_house_with_phoenix_completes_existing_triple():
    combo, rank, length = detect_combo(["GK", "SK", "BK", "G5", "Ph"])
    assert combo == Combo.FULL_HOUSE
    assert rank == ORDER.index("K")
    assert length == 5


def test_full_house_with_phoenix_two_pairs_picks_higher_triple():
    combo, rank, length = detect_combo(["G5", "S5", "G10", "S10", "Ph"])
    assert combo == Combo.FULL_HOUSE
    assert rank == ORDER.index("10")
    assert length == 5


def test_full_house_with_phoenix_completing_the_pair():
    # Triple of 8s + a lone Ace + Phoenix → Phoenix pairs the Ace; the triple
    # of 8s still sets the strength.
    combo, rank, length = detect_combo(["G8", "S8", "B8", "GA", "Ph"])
    assert combo == Combo.FULL_HOUSE
    assert rank == ORDER.index("8")
    assert length == 5


# --------------------------------------------------------------------- straight

def test_straight_of_five_mixed_suits():
    assert detect_combo(["G5", "S6", "B7", "R8", "G9"]) == (Combo.STRAIGHT, 9, 5)


def test_straight_may_start_at_the_mahjong():
    assert detect_combo(["Ma", "G2", "S3", "B4", "R5"]) == (Combo.STRAIGHT, 5, 5)


def test_longer_straight_keeps_its_length():
    ct, ri, length = detect_combo(["G5", "S6", "B7", "R8", "G9", "S10", "BB"])
    assert (ct, ri, length) == (Combo.STRAIGHT, ORDER.index("B"), 7)


def test_straight_with_phoenix_filling_an_internal_gap():
    # 3 4 _ 6 7 → Phoenix is the 5; the top stays at 7.
    assert detect_combo(["G3", "G4", "S6", "B7", "Ph"]) == (Combo.STRAIGHT, 7, 5)


def test_straight_with_phoenix_extending_the_top():
    # 10 B D K + Phoenix → Phoenix takes the Ace slot, so the top is Ace.
    assert detect_combo(["G10", "SB", "BD", "RK", "Ph"]) == (
        Combo.STRAIGHT,
        ORDER.index("A"),
        5,
    )


def test_straight_top_never_exceeds_ace():
    # Ace-high straight plus Phoenix filling a gap must not climb into Dragon.
    _, ri, _ = detect_combo(["G10", "SB", "RK", "GA", "Ph"])
    assert ri == ORDER.index("A")


# ---------------------------------------------------------------- pair straight

def test_pair_straight_of_two_pairs():
    assert detect_combo(["G5", "S5", "G6", "S6"]) == (Combo.PAIR_STRAIGHT, 6, 4)


def test_pair_straight_of_four_pairs():
    play = ["G5", "S5", "G6", "S6", "G7", "S7", "G8", "S8"]
    assert detect_combo(play) == (Combo.PAIR_STRAIGHT, 8, 8)


def test_pair_straight_with_phoenix_completing_a_pair():
    assert detect_combo(["G5", "S5", "G6", "Ph"]) == (Combo.PAIR_STRAIGHT, 6, 4)


def test_two_non_consecutive_pairs_are_not_a_pair_straight():
    ct, _, _ = detect_combo(["G5", "S5", "G8", "S8"])
    assert ct != Combo.PAIR_STRAIGHT


# ------------------------------------------------------------- straight flush

def test_five_consecutive_same_suit_is_a_bomb_straight():
    assert detect_combo(["G5", "G6", "G7", "G8", "G9"]) == (Combo.BOMB_STRAIGHT, 9, 5)


def test_longer_straight_flush_reports_its_length():
    play = ["R5", "R6", "R7", "R8", "R9", "R10"]
    assert detect_combo(play) == (Combo.BOMB_STRAIGHT, 10, 6)


def test_mixed_suit_straight_is_not_a_bomb():
    ct, _, _ = detect_combo(["G5", "G6", "G7", "G8", "S9"])
    assert ct == Combo.STRAIGHT


def test_straight_flush_cannot_contain_the_phoenix():
    ct, _, _ = detect_combo(["G5", "G6", "G7", "G8", "Ph"])
    assert ct != Combo.BOMB_STRAIGHT


# ------------------------------------------------------------------- structure

@pytest.mark.parametrize(
    "play",
    [
        ["G2"],
        ["G2", "S2"],
        ["G2", "S2", "B2"],
        ["G2", "S2", "B2", "R2"],
        ["G5", "S6", "B7", "R8", "G9"],
        ["G5", "S5", "G6", "S6", "G7", "S7"],
    ],
)
def test_length_matches_the_number_of_cards_played(play):
    assert detect_combo(play)[2] == len(play)


def test_every_combo_enum_value_is_distinct():
    assert len({c.value for c in Combo}) == len(list(Combo))
