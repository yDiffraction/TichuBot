"""Tests for the legal-action enumerator."""
import pytest

from tichubot.actions.canonical import PASS_ACTION
from tichubot.actions.enumerate import (
    enumerate_legal_actions,
    enumerate_legal_actions_from_state,
)
from tichubot.game.cards import CARD_ORDER, CARD_TO_IDX, ORDER, WISH_RANKS, card_rank
from tichubot.game.engine import Combo, detect_combo
from tichubot.game.state import get_state

from tests.helpers import beats, is_sub_multiset, make_game

MA, HU, PH, DR = 0, 1, 2, 3


def _make_tichu(hand: list[str], trick: list[list[str]] | None = None):
    return make_game([hand], trick=trick)


def cards_of(action):
    return [CARD_ORDER[i] for i in action.cards]


# ------------------------------------------------------------------- basic set

def test_leading_single_card():
    t = _make_tichu(["G5"])
    actions = enumerate_legal_actions(t, 0)
    # Only one card → one action, no pass (leading)
    assert len(actions) == 1
    assert actions[0].combo_type == 1  # single
    assert PASS_ACTION not in actions


def test_following_includes_pass():
    t = _make_tichu(["G5", "G6", "G7", "G8", "G9"], trick=[["G3"]])
    actions = enumerate_legal_actions(t, 0)
    assert PASS_ACTION in actions


def test_pass_is_the_only_action_when_nothing_beats_the_trick():
    t = _make_tichu(["G2", "G3"], trick=[["Dr"]])
    assert enumerate_legal_actions(t, 0) == [PASS_ACTION]


def test_leading_never_offers_a_pass():
    t = _make_tichu(["G5", "S5", "GA"])
    assert PASS_ACTION not in enumerate_legal_actions(t, 0)


def test_empty_hand_has_no_actions_while_leading():
    t = _make_tichu([])
    assert enumerate_legal_actions(t, 0) == []


def test_deterministic_ordering():
    t = _make_tichu(["G2", "S2", "G3", "G4", "G5"])
    a1 = enumerate_legal_actions(t, 0)
    a2 = enumerate_legal_actions(t, 0)
    assert a1 == a2


def test_actions_are_sorted_by_sort_key():
    t = _make_tichu(["G2", "S2", "G3", "G4", "G5", "G6", "Ph"])
    actions = enumerate_legal_actions(t, 0)
    keys = [a.sort_key() for a in actions]
    assert keys == sorted(keys)


def test_actions_are_unique():
    t = _make_tichu(["G5", "S5", "B5", "R5", "G6", "S6", "Ph", "Ma", "Dr"])
    actions = enumerate_legal_actions(t, 0)
    assert len(actions) == len(set(actions))


def test_bomb_always_legal():
    # Four-of-a-kind beats a single
    t = _make_tichu(["GA", "SA", "BA", "RA", "G2"], trick=[["GK"]])
    actions = enumerate_legal_actions(t, 0)
    bomb_actions = [a for a in actions if a.combo_type == 7]
    assert len(bomb_actions) > 0


# --------------------------------------------------------------- field content

def test_fields_agree_with_detect_combo():
    t = _make_tichu(["G5", "S5", "B5", "R5", "G6", "S6", "B7", "R8", "G9", "Ph"])
    for a in enumerate_legal_actions(t, 0):
        if a.combo_type == 0:
            continue
        ct, ri, length = detect_combo(cards_of(a))
        assert a.combo_length == length
        assert a.combo_rank == ri
        assert a.combo_length == len(a.cards)


def test_actions_only_use_cards_from_the_hand():
    hand = ["G5", "S5", "B5", "R5", "G6", "S6", "Ph", "Ma", "Dr", "Hu"]
    t = _make_tichu(hand)
    for a in enumerate_legal_actions(t, 0):
        assert is_sub_multiset(cards_of(a), hand)


def test_every_non_pass_action_beats_the_trick():
    hand = ["G5", "S5", "B5", "R5", "GK", "SK", "GA", "Ph", "Dr"]
    for trick in ([["G9"]], [["G9", "S9"]], [["G2", "S2", "B2", "R2"]]):
        t = _make_tichu(hand, trick=trick)
        for a in enumerate_legal_actions(t, 0):
            if a.combo_type == 0:
                continue
            assert beats(cards_of(a), trick), (cards_of(a), trick)


def test_phoenix_role_is_set_whenever_the_phoenix_is_used():
    t = _make_tichu(["G5", "S5", "GK", "Ph"])
    for a in enumerate_legal_actions(t, 0):
        if PH in a.cards:
            assert a.phoenix_role in (1, 2)
            if a.phoenix_role == 1:
                assert a.cards == (PH,)
            else:
                assert a.phoenix_substitute_rank >= 1
        else:
            assert a.phoenix_role == 0
            assert a.phoenix_substitute_rank == -1


def test_phoenix_alone_is_role_one():
    t = _make_tichu(["Ph", "GA"])
    solo = [a for a in enumerate_legal_actions(t, 0) if a.cards == (PH,)]
    assert len(solo) == 1
    assert solo[0].phoenix_role == 1


# ---------------------------------------------------------------- wish / dragon

def test_wish_filters_actions():
    t = _make_tichu(["G5", "S5", "G7"])
    t.wish = "5"
    actions = enumerate_legal_actions(t, 0)
    # All non-pass actions must contain rank 5
    for a in actions:
        if a.combo_type == 0:
            continue
        ranks = {card_rank(CARD_ORDER[i]) for i in a.cards}
        assert "5" in ranks, f"Action missing wished rank: {a}"


def test_pass_is_removed_when_the_wish_can_be_answered():
    t = _make_tichu(["G5", "GA"], trick=[["G3"]])
    t.wish = "5"
    actions = enumerate_legal_actions(t, 0)
    assert PASS_ACTION not in actions
    assert [cards_of(a) for a in actions] == [["G5"]]


def test_pass_stays_when_the_wish_cannot_be_answered():
    t = _make_tichu(["G2", "GA"], trick=[["G8"]])
    t.wish = "2"
    actions = enumerate_legal_actions(t, 0)
    assert PASS_ACTION in actions


def test_mahjong_expands_per_wish():
    # 14 wish ranks plus the option of making no wish at all — wishing is
    # optional, and a wishless Mahjong is the commonest Mahjong play there is.
    t = _make_tichu(["Ma"])
    actions = enumerate_legal_actions(t, 0)
    mahjong_actions = [a for a in actions if MA in a.cards]
    assert len(mahjong_actions) == 15


def test_mahjong_variants_cover_every_wish_rank_exactly_once_plus_no_wish():
    t = _make_tichu(["Ma"])
    wishes = sorted(a.mahjong_wish for a in enumerate_legal_actions(t, 0))
    assert wishes == sorted([-1] + [ORDER.index(r) for r in WISH_RANKS])


def test_mahjong_can_be_played_without_a_wish():
    t = _make_tichu(["Ma"])
    assert any(a.mahjong_wish == -1 for a in enumerate_legal_actions(t, 0) if MA in a.cards)


def test_mahjong_inside_a_straight_also_carries_the_wish():
    t = _make_tichu(["Ma", "G2", "S3", "B4", "R5"])
    straights = [
        a for a in enumerate_legal_actions(t, 0)
        if a.combo_type == 5 and MA in a.cards
    ]
    assert len(straights) == 15
    assert {a.mahjong_wish for a in straights} == {-1} | {ORDER.index(r) for r in WISH_RANKS}


def test_actions_without_the_mahjong_carry_no_wish():
    t = _make_tichu(["Ma", "GA"])
    for a in enumerate_legal_actions(t, 0):
        if MA not in a.cards:
            assert a.mahjong_wish == -1


def test_dragon_is_a_single_action_with_no_recipient():
    # Whom the Dragon goes to is settled when the trick is awarded, not when
    # the card is played, so it is not a component of the play action.
    t = _make_tichu(["Dr"])
    dragon_actions = [a for a in enumerate_legal_actions(t, 0) if DR in a.cards]
    assert len(dragon_actions) == 1
    assert dragon_actions[0].dragon_recipient == -1


def test_no_action_ever_carries_a_recipient():
    t = _make_tichu(["Dr", "GA", "SA"])
    for a in enumerate_legal_actions(t, 0):
        assert a.dragon_recipient == -1


def test_dog_is_a_single_action_with_no_extras():
    t = _make_tichu(["Hu", "GA"])
    dog = [a for a in enumerate_legal_actions(t, 0) if HU in a.cards]
    assert len(dog) == 1
    assert dog[0].combo_type == 1
    assert dog[0].combo_rank == 0
    assert dog[0].mahjong_wish == -1
    assert dog[0].dragon_recipient == -1


# ---------------------------------------------------- reconstruction from state

@pytest.mark.parametrize(
    "hand",
    [
        ["G5", "S5", "GK", "Ph"],
        ["G2", "G3", "G4", "G5", "G6", "SA"],
        ["Ma", "Hu", "Ph", "Dr", "G7", "S7", "B7", "R7"],
        ["G10", "S10", "GB", "SB", "GD", "SD"],
    ],
)
@pytest.mark.parametrize(
    "trick",
    [
        None,
        [["G3"]],
        [["GA"]],
        [["G9", "S9"]],
        [["G9", "S9", "B9"]],
        [["G3", "S4", "B5", "R6", "G7"]],
        [["G3", "S3", "G4", "S4"]],
        [["G9", "S9", "B9", "G3", "S3"]],
        [["G2", "S2", "B2", "R2"]],
        [["B3", "B4", "B5", "B6", "B7"]],
    ],
)
def test_state_round_trip_matches_direct_enumeration(hand, trick):
    t = make_game([hand], trick=trick)
    direct = enumerate_legal_actions(t, 0)
    via_state = enumerate_legal_actions_from_state(get_state(t, 0))
    assert via_state == direct


def test_state_round_trip_preserves_the_wish():
    t = make_game([["G5", "GA"]], trick=[["G3"]], wish="5")
    via_state = enumerate_legal_actions_from_state(get_state(t, 0))
    assert [cards_of(a) for a in via_state] == [["G5"]]


def test_synthetic_straight_is_not_mistaken_for_a_bomb():
    # The reconstructed trick must keep its combo type: a same-suit straight
    # would be detected as a straight-flush bomb and lock out plain answers.
    t = make_game([["S4", "B5", "G6", "R7", "S8"]], trick=[["G3", "S4", "B5", "R6", "G7"]])
    via_state = enumerate_legal_actions_from_state(get_state(t, 0))
    assert any(a.combo_type == 5 for a in via_state)


def test_state_round_trip_keeps_mahjong_variants():
    t = make_game([["Ma", "Dr"]])
    via_state = enumerate_legal_actions_from_state(get_state(t, 0))
    assert len([a for a in via_state if MA in a.cards]) == 15
    assert len([a for a in via_state if DR in a.cards]) == 1


def test_state_round_trip_ignores_other_seats():
    # from_state only knows the acting seat's hand; the opponents' cards must
    # not change the legal set.
    a = make_game([["G5", "GA"], ["S5"], ["B5"], ["R5"]], trick=[["G3"]])
    b = make_game([["G5", "GA"]], trick=[["G3"]])
    assert enumerate_legal_actions_from_state(get_state(a, 0)) == \
        enumerate_legal_actions_from_state(get_state(b, 0))


def test_card_indices_are_sorted_and_in_range():
    t = _make_tichu(["G5", "S5", "B5", "R5", "Ph", "Ma", "Dr"])
    for a in enumerate_legal_actions(t, 0):
        assert list(a.cards) == sorted(a.cards)
        assert all(0 <= i < len(CARD_ORDER) for i in a.cards)
        assert all(CARD_TO_IDX[CARD_ORDER[i]] == i for i in a.cards)


def test_bombs_never_report_a_phoenix():
    t = _make_tichu(["G5", "S5", "B5", "R5", "Ph"])
    for a in enumerate_legal_actions(t, 0):
        if a.combo_type in (7, 8):
            assert PH not in a.cards
            ct, _, _ = detect_combo(cards_of(a))
            assert ct in (Combo.BOMB, Combo.BOMB_STRAIGHT)
