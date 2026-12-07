"""Tests for Phoenix substitution rank logic."""
from tichubot.game.cards import ORDER
from tichubot.game.engine import Combo, detect_combo
from tichubot.actions.phoenix import phoenix_substitute_rank


def test_not_in_move():
    assert phoenix_substitute_rank(["GK", "SK"], Combo.PAIR) == -1


def test_phoenix_as_single():
    assert phoenix_substitute_rank(["Ph"], Combo.SINGLE) == 0


def test_phoenix_pair():
    # Ph + GK → Phoenix impersonates K (ORDER index 13)
    result = phoenix_substitute_rank(["GK", "Ph"], Combo.PAIR)
    assert result == 13  # ORDER.index("K") = 13


def test_phoenix_triple():
    # Ph + G5 + S5 → Phoenix impersonates 5 (ORDER index 5)
    result = phoenix_substitute_rank(["G5", "S5", "Ph"], Combo.TRIPLE)
    assert result == 5


def test_phoenix_straight_gap():
    # Ph fills gap between 3 and 5 → rank 4 (ORDER index 4)
    result = phoenix_substitute_rank(["G3", "G5", "G6", "G7", "Ph"], Combo.STRAIGHT)
    assert result == 4  # ORDER.index("4") = 4


def test_phoenix_full_house_fills_pair():
    # 3×K + Ph + G5 → Ph fills pair slot at rank 5
    result = phoenix_substitute_rank(["GK", "SK", "BK", "G5", "Ph"], Combo.FULL_HOUSE)
    assert result == 5


def test_phoenix_pair_straight():
    # Ph fills the single in a pairs-seq: GK SK G10 S10 Ph → Ph for K or 10
    result = phoenix_substitute_rank(["GK", "SK", "G10", "Ph"], Combo.PAIR_STRAIGHT)
    # Ph pairs up with one of the singles; ORDER.index("10") = 10
    assert result in (10, 13)  # either "10" or "K"


def test_phoenix_pair_straight_fills_the_unpaired_rank():
    # 5 5 6 Ph → the 6 is the unpaired rank, so Phoenix is the second 6.
    assert phoenix_substitute_rank(["G5", "S5", "G6", "Ph"], Combo.PAIR_STRAIGHT) == 6


def test_phoenix_straight_extends_upwards_when_the_run_is_complete():
    # 10 B D K + Ph → nothing missing inside, so Phoenix becomes the Ace.
    assert phoenix_substitute_rank(
        ["G10", "SB", "BD", "RK", "Ph"], Combo.STRAIGHT
    ) == ORDER.index("A")


def test_phoenix_straight_extends_downwards_at_the_ace_ceiling():
    # B D K A + Ph → it cannot climb past the Ace, so it drops below the run.
    assert phoenix_substitute_rank(
        ["GB", "SD", "BK", "RA", "Ph"], Combo.STRAIGHT
    ) == ORDER.index("10")


def test_phoenix_full_house_joins_the_higher_pair():
    # Two pairs + Ph: joining the 10s makes the stronger triple, matching
    # detect_combo, which reports the full house at rank 10.
    assert phoenix_substitute_rank(
        ["G5", "S5", "G10", "S10", "Ph"], Combo.FULL_HOUSE
    ) == ORDER.index("10")


def test_phoenix_substitute_rank_agrees_with_the_detected_full_house():
    move = ["G5", "S5", "G10", "S10", "Ph"]
    ct, ri, _ = detect_combo(move)
    assert phoenix_substitute_rank(move, ct) == ri


def test_bombs_have_no_substitute_rank():
    # A bomb can never contain the Phoenix.
    assert phoenix_substitute_rank(["G5", "S5", "B5", "R5"], Combo.BOMB) == -1


def test_dog_and_dragon_are_not_substitutable_ranks():
    # Only Ma..A can be impersonated; a Dragon in the move is ignored.
    assert phoenix_substitute_rank(["Dr", "Ph"], Combo.PAIR) == -1


def test_mahjong_can_be_impersonated_in_a_straight():
    # 2 3 4 5 + Ph → Phoenix may act as the Mahjong rank below the run, or as
    # the 6 above it; either way it stays inside Ma..A.
    result = phoenix_substitute_rank(["G2", "S3", "B4", "R5", "Ph"], Combo.STRAIGHT)
    assert result in (ORDER.index("Ma"), ORDER.index("6"))
