"""Tests for Tichu.get_moves — the legal-move generator.

Soundness (nothing illegal is offered) is checked exhaustively; completeness is
checked case by case, because get_moves deliberately collapses suit-equivalent
variants of straights instead of enumerating them all.
"""
import pytest

from tichubot.game.cards import ORDER
from tichubot.game.engine import Combo, Tichu, detect_combo

from tests.helpers import beats, is_sub_multiset, make_game


def moves_of(hand, trick=None, wish=""):
    t = make_game([hand], trick=trick, wish=wish)
    return [sorted(m) for m in t.get_moves(t.trick, 0)]


def contains(moves, cards):
    return sorted(cards) in moves


# ------------------------------------------------------------------ free lead

def test_lead_offers_every_single_card():
    hand = ["G5", "S5", "Dr", "Ph", "Ma", "Hu"]
    moves = moves_of(hand)
    for card in hand:
        assert contains(moves, [card])


def test_lead_offers_pairs_triples_and_bombs():
    moves = moves_of(["G7", "S7", "B7", "R7"])
    assert contains(moves, ["G7", "S7"])
    assert contains(moves, ["G7", "S7", "B7"])
    assert contains(moves, ["G7", "S7", "B7", "R7"])


def test_a_four_of_a_kind_offers_exactly_one_canonical_pair():
    # Suit-equivalent variants are collapsed: G7+S7 and B7+R7 are the same
    # decision, so only the canonical (lowest-index) pair is offered.
    moves = moves_of(["G7", "S7", "B7", "R7"])
    pairs = [m for m in moves if len(m) == 2]
    assert pairs == [["G7", "S7"]]


def test_lead_offers_a_full_house():
    moves = moves_of(["G7", "S7", "B7", "GK", "SK"])
    assert contains(moves, ["G7", "S7", "B7", "GK", "SK"])


def test_lead_offers_a_straight_and_its_longer_forms():
    moves = moves_of(["G5", "S6", "B7", "R8", "G9", "S10"])
    assert contains(moves, ["G5", "S6", "B7", "R8", "G9"])
    assert contains(moves, ["S6", "B7", "R8", "G9", "S10"])
    assert contains(moves, ["G5", "S6", "B7", "R8", "G9", "S10"])


def test_lead_offers_no_straight_shorter_than_five():
    moves = moves_of(["G5", "S6", "B7", "R8"])
    assert all(len(m) < 4 or len(m) >= 5 for m in moves)
    assert not any(len(m) == 4 for m in moves)


def test_lead_offers_a_pair_straight():
    moves = moves_of(["G5", "S5", "G6", "S6"])
    assert contains(moves, ["G5", "S5", "G6", "S6"])


def test_lead_offers_no_pair_straight_across_a_gap():
    moves = moves_of(["G5", "S5", "G7", "S7"])
    assert not any(len(m) == 4 for m in moves)


def test_lead_offers_a_straight_flush():
    moves = moves_of(["G5", "G6", "G7", "G8", "G9"])
    assert contains(moves, ["G5", "G6", "G7", "G8", "G9"])


def test_lead_never_offers_a_pass():
    assert not any("PASS" in m for m in moves_of(["G5", "G6"]))


# ------------------------------------------- moves real games played but the
# ------------------------------------------- enumerator used to miss entirely

def test_a_straight_over_a_duplicated_rank_is_offered_once_canonically():
    # Two 5s: the straight must be offered exactly once, on the canonical G5.
    # canonical_suits() maps a recorded S5 straight onto this same variant.
    moves = moves_of(["G5", "S5", "S6", "G7", "G8", "G9"])
    fives = [m for m in moves if len(m) == 5]
    assert fives == [["G5", "G7", "G8", "G9", "S6"]]


def test_a_pair_straight_over_a_tripled_rank_is_offered_once_canonically():
    moves = moves_of(["G7", "S7", "B7", "G8", "S8"])
    assert [m for m in moves if len(m) == 4] == [["G7", "G8", "S7", "S8"]]


def test_phoenix_completes_a_pair_inside_a_pair_straight():
    # detect_combo accepts a pair-straight with one Phoenix, so get_moves has
    # to generate one — this whole combo class used to be unreachable.
    moves = moves_of(["G7", "S7", "G8", "S8", "G9", "Ph"])
    assert contains(moves, ["G7", "S7", "G8", "S8", "G9", "Ph"])


def test_phoenix_may_stand_in_for_a_rank_the_player_holds():
    # Playing 5-6-Ph-8-9 to keep all four 7s as a bomb is legal and common.
    moves = moves_of(["G5", "G6", "G7", "S7", "B7", "R7", "G8", "G9", "Ph"])
    assert contains(moves, ["G5", "G6", "Ph", "G8", "G9"])


def test_a_plain_straight_is_reachable_when_the_canonical_picks_are_monochrome():
    # The canonical G5..G9 picks read as a straight-flush bomb; the plain
    # straight must still be offered via the spare S7.
    moves = moves_of(["G5", "G6", "G7", "G8", "G9", "S7"])
    plain = [m for m in moves if len(m) == 5 and detect_combo(m)[0] == Combo.STRAIGHT]
    assert plain, moves


def test_a_hand_with_cards_always_has_a_lead():
    assert moves_of(["Hu"]) == [["Hu"]]


# ------------------------------------------------- specials in combos

def test_specials_are_never_part_of_pairs_or_triples():
    moves = moves_of(["Dr", "Ma", "Hu", "Ph", "G5", "S5"])
    for m in moves:
        if len(m) == 2:
            assert set(m) & {"Dr", "Ma", "Hu"} == set()


def test_phoenix_completes_a_pair_and_a_triple():
    moves = moves_of(["G5", "S5", "Ph"])
    assert contains(moves, ["G5", "Ph"])
    assert contains(moves, ["G5", "S5", "Ph"])


def test_phoenix_completes_a_straight_gap():
    moves = moves_of(["G5", "S6", "R8", "G9", "Ph"])
    assert contains(moves, ["G5", "S6", "R8", "G9", "Ph"])


def test_phoenix_completes_a_full_house():
    moves = moves_of(["G7", "S7", "B7", "GK", "Ph"])
    assert contains(moves, ["G7", "S7", "B7", "GK", "Ph"])


def test_phoenix_is_never_part_of_a_bomb():
    moves = moves_of(["G7", "S7", "B7", "Ph"])
    for m in moves:
        if "Ph" in m:
            ct, _, _ = detect_combo(m)
            assert ct not in (Combo.BOMB, Combo.BOMB_STRAIGHT)


def test_dog_is_only_playable_as_a_lead():
    assert contains(moves_of(["Hu", "G5"]), ["Hu"])
    assert not contains(moves_of(["Hu", "GA"], trick=[["G3"]]), ["Hu"])


def test_mahjong_can_open_a_straight():
    moves = moves_of(["Ma", "G2", "S3", "B4", "R5"])
    assert contains(moves, ["Ma", "G2", "S3", "B4", "R5"])


# --------------------------------------------------------- following a single

def test_only_higher_singles_answer_a_single():
    moves = moves_of(["G5", "GK", "SA"], trick=[["GD"]])
    assert contains(moves, ["GK"])
    assert contains(moves, ["SA"])
    assert not contains(moves, ["G5"])


def test_phoenix_answers_any_single_but_the_dragon():
    assert contains(moves_of(["Ph"], trick=[["GA"]]), ["Ph"])
    assert contains(moves_of(["Ph"], trick=[["G2"]]), ["Ph"])
    assert not contains(moves_of(["Ph"], trick=[["Dr"]]), ["Ph"])


def test_dragon_answers_any_single():
    assert contains(moves_of(["Dr"], trick=[["GA"]]), ["Dr"])


def test_nothing_normal_beats_the_dragon():
    assert moves_of(["GA", "GK"], trick=[["Dr"]]) == []


def test_a_longer_straight_flush_beats_a_shorter_higher_one():
    hand = ["B5", "B6", "B7", "B8", "B9", "B10"]
    moves = moves_of(hand, trick=[["S5", "S6", "S7", "S8", "S9"]])
    assert contains(moves, hand)


def test_any_straight_flush_beats_a_four_of_a_kind():
    # Ranks are irrelevant across bomb kinds: a low straight flush takes an
    # Ace bomb.
    moves = moves_of(["G2", "G3", "G4", "G5", "G6"], trick=[["GA", "SA", "BA", "RA"]])
    assert contains(moves, ["G2", "G3", "G4", "G5", "G6"])


def test_phoenix_may_stand_in_inside_a_pair_straight():
    # Holding both 5s but spending the Phoenix instead, to keep one back.
    moves = moves_of(["G4", "S4", "S5", "R5", "Ph"])
    assert contains(moves, ["G4", "S4", "S5", "Ph"])


def test_a_bomb_beats_the_dragon():
    moves = moves_of(["G2", "S2", "B2", "R2"], trick=[["Dr"]])
    assert contains(moves, ["G2", "S2", "B2", "R2"])


def test_the_dog_never_answers_a_single():
    assert moves_of(["Hu"], trick=[["G2"]]) == []


def test_a_phoenix_is_worth_half_a_rank_above_the_card_below_it():
    # Led Phoenix ranks 1.5, so anything from a 2 up beats it.
    assert contains(moves_of(["G2"], trick=[["Ph"]]), ["G2"])
    assert contains(moves_of(["GA"], trick=[["Ph"]]), ["GA"])
    # Played on a King it ranks 13.5: the Ace beats it, the Queen does not.
    on_king = [["SK"], ["Ph"]]
    assert contains(moves_of(["GA"], trick=on_king), ["GA"])
    assert not contains(moves_of(["GD"], trick=on_king), ["GD"])
    # And nothing normal outranks it when it sits on an Ace.
    assert not contains(moves_of(["GA"], trick=[["SA"], ["Ph"]]), ["GA"])
    assert contains(moves_of(["Dr"], trick=[["SA"], ["Ph"]]), ["Dr"])


# ------------------------------------------------ following pairs and triples

def test_only_higher_pairs_answer_a_pair():
    moves = moves_of(["G5", "S5", "GK", "SK"], trick=[["G9", "S9"]])
    assert contains(moves, ["GK", "SK"])
    assert not contains(moves, ["G5", "S5"])


def test_a_pair_of_the_same_rank_does_not_answer_it():
    assert not contains(moves_of(["B9", "R9"], trick=[["G9", "S9"]]), ["B9", "R9"])


def test_phoenix_pair_must_still_outrank_the_trick():
    assert contains(moves_of(["GK", "Ph"], trick=[["G9", "S9"]]), ["GK", "Ph"])
    assert not contains(moves_of(["G5", "Ph"], trick=[["G9", "S9"]]), ["G5", "Ph"])


def test_only_higher_triples_answer_a_triple():
    moves = moves_of(["G5", "S5", "B5", "GK", "SK", "BK"], trick=[["G9", "S9", "B9"]])
    assert contains(moves, ["GK", "SK", "BK"])
    assert not contains(moves, ["G5", "S5", "B5"])


def test_a_pair_does_not_answer_a_triple():
    assert moves_of(["GK", "SK"], trick=[["G9", "S9", "B9"]]) == []


def test_a_triple_does_not_answer_a_pair():
    assert not contains(
        moves_of(["GK", "SK", "BK"], trick=[["G9", "S9"]]), ["GK", "SK", "BK"]
    )


# ----------------------------------------------------- following combinations

def test_full_house_is_compared_on_the_triple():
    # Triple of Kings + any pair beats a full house built on 9s.
    moves = moves_of(["GK", "SK", "BK", "G2", "S2"], trick=[["G9", "S9", "B9", "GA", "SA"]])
    assert contains(moves, ["GK", "SK", "BK", "G2", "S2"])


def test_weaker_triple_cannot_answer_a_full_house():
    moves = moves_of(["G2", "S2", "B2", "GA", "SA"], trick=[["G9", "S9", "B9", "G3", "S3"]])
    assert not contains(moves, ["G2", "S2", "B2", "GA", "SA"])


def test_straight_answer_must_match_the_length():
    hand = ["G6", "S7", "B8", "R9", "G10", "SB"]
    moves = moves_of(hand, trick=[["G2", "S3", "B4", "R5", "G6"]])
    assert contains(moves, ["S7", "B8", "R9", "G10", "SB"])
    assert not any(len(m) == 6 for m in moves)


def test_straight_answer_must_be_higher():
    moves = moves_of(["G2", "S3", "B4", "R5", "G6"], trick=[["G8", "S9", "B10", "RB", "GD"]])
    assert moves == []


def test_pair_straight_answer_must_match_the_length():
    hand = ["GK", "SK", "GA", "SA", "GD", "SD"]
    moves = moves_of(hand, trick=[["G5", "S5", "G6", "S6"]])
    assert contains(moves, ["GK", "SK", "GA", "SA"])
    assert contains(moves, ["GD", "SD", "GK", "SK"])
    assert not any(len(m) == 6 for m in moves)


# -------------------------------------------------------------------- bombs

def test_bombs_answer_every_plain_combo():
    bomb = ["G2", "S2", "B2", "R2"]
    for trick in (
        [["GA"]],
        [["GA", "SA"]],
        [["GA", "SA", "BA"]],
        [["GA", "SA", "BA", "GK", "SK"]],
        [["G8", "S9", "B10", "RB", "GD"]],
        [["G5", "S5", "G6", "S6"]],
    ):
        assert contains(moves_of(bomb, trick=trick), bomb), trick


def test_a_higher_bomb_answers_a_bomb():
    moves = moves_of(["GA", "SA", "BA", "RA"], trick=[["G2", "S2", "B2", "R2"]])
    assert contains(moves, ["GA", "SA", "BA", "RA"])


def test_a_lower_bomb_does_not_answer_a_bomb():
    moves = moves_of(["G2", "S2", "B2", "R2"], trick=[["GA", "SA", "BA", "RA"]])
    assert moves == []


def test_a_straight_flush_answers_a_four_of_a_kind():
    sf = ["G5", "G6", "G7", "G8", "G9"]
    assert contains(moves_of(sf, trick=[["RA", "SA", "BA", "GA"]]), sf)


def test_a_four_of_a_kind_does_not_answer_a_straight_flush():
    moves = moves_of(["RA", "SA", "BA", "GA"], trick=[["G5", "G6", "G7", "G8", "G9"]])
    assert moves == []


def test_a_higher_straight_flush_answers_a_straight_flush():
    sf = ["S6", "S7", "S8", "S9", "S10"]
    assert contains(moves_of(sf, trick=[["G5", "G6", "G7", "G8", "G9"]]), sf)


def test_plain_combos_never_answer_a_bomb():
    moves = moves_of(["GA", "SA", "BA", "GK", "SK"], trick=[["G2", "S2", "B2", "R2"]])
    assert moves == []


# --------------------------------------------------------------------- wish

def test_wish_forces_the_matching_rank_when_it_can_be_played():
    moves = moves_of(["G5", "S5", "GA"], wish="5")
    assert moves
    for m in moves:
        assert any(c[1:] == "5" for c in m)


def test_wish_leaves_moves_untouched_when_the_rank_is_absent():
    assert sorted(moves_of(["G6", "G7"], wish="K")) == [["G6"], ["G7"]]


def test_wish_for_a_two_char_rank_matches():
    moves = moves_of(["G10", "GA"], wish="10")
    assert moves == [["G10"]]


def test_wish_is_enforced_while_following_too():
    moves = moves_of(["G5", "GA"], trick=[["G3"]], wish="5")
    assert moves == [["G5"]]


def test_wish_yields_when_no_answer_contains_the_rank():
    # Holding the wished rank but unable to play it here: other answers stay legal.
    moves = moves_of(["G2", "GA"], trick=[["G8"]], wish="2")
    assert moves == [["GA"]]


def test_wish_for_the_mahjong_rank_matches_the_mahjong_card():
    moves = moves_of(["Ma", "GA"], wish="Ma")
    assert moves == [["Ma"]]


def test_a_bomb_is_bound_by_the_wish_too():
    moves = moves_of(["G6", "GD", "SD", "BD", "RD"], trick=[["G2"]], wish="6")
    assert contains(moves, ["G6"])
    assert not contains(moves, ["GD", "SD", "BD", "RD"])


# ------------------------------------------------------------- soundness sweep

HANDS = [
    ["G5", "S5", "B5", "R5", "GK", "SK", "G6", "S7", "B8", "R9", "Ph", "Dr", "Ma", "Hu"],
    ["G2", "G3", "G4", "G5", "G6", "S6", "B6", "GD", "SD", "BD", "RD", "Ph", "GA", "SA"],
    ["G10", "S10", "GB", "SB", "GD", "SD", "GK", "SK", "GA", "SA", "Ma", "Ph", "Dr", "Hu"],
]

TRICKS = [
    None,
    [["G3"]],
    [["GA"]],
    [["Dr"]],
    [["Ph"]],
    [["G7", "S7"]],
    [["G7", "S7", "B7"]],
    [["G7", "S7", "B7", "G3", "S3"]],
    [["G3", "S4", "B5", "R6", "G7"]],
    [["G7", "S7", "G8", "S8"]],
    [["G2", "S2", "B2", "R2"]],
    [["B3", "B4", "B5", "B6", "B7"]],
]


@pytest.mark.parametrize("hand", HANDS)
@pytest.mark.parametrize("trick", TRICKS)
def test_every_generated_move_is_playable_and_legal(hand, trick):
    t = make_game([hand], trick=trick)
    for move in t.get_moves(t.trick, 0):
        assert is_sub_multiset(move, hand), move
        if trick:
            assert beats(move, trick), (move, trick)


@pytest.mark.parametrize("hand", HANDS)
@pytest.mark.parametrize("trick", TRICKS)
def test_generated_moves_are_never_empty_or_duplicated_cards(hand, trick):
    t = make_game([hand], trick=trick)
    for move in t.get_moves(t.trick, 0):
        assert move
        assert len(move) == len(set(move))


def test_move_generation_ignores_the_order_of_the_hand():
    # preprocessing sees the dealt order; the DataLoader rebuilds the hand from
    # the state vector in CARD_ORDER order.  Both must enumerate identically.
    hand = HANDS[1]
    a = Tichu()
    a.cards[0] = list(hand)
    b = Tichu()
    b.cards[0] = list(reversed(hand))
    assert a.get_moves([], 0) == b.get_moves([], 0)


def test_leading_offers_at_least_one_move_for_every_single_card_hand():
    from tichubot.game.cards import CARD_ORDER

    for card in CARD_ORDER:
        t = make_game([[card]])
        assert t.get_moves([], 0) == [[card]]


def test_no_move_uses_a_rank_above_ace_in_a_straight():
    # Dragon and Phoenix-as-Dragon can never appear inside a straight.
    t = make_game([["G10", "SB", "BD", "RK", "Dr", "Ph"]])
    for move in t.get_moves([], 0):
        ct, ri, _ = detect_combo(move)
        if ct in (Combo.STRAIGHT, Combo.BOMB_STRAIGHT):
            assert "Dr" not in move
            assert ri <= ORDER.index("A")
