"""Tests for CanonicalAction invariants, equality, hashing, and sort_key."""
import pytest
from tichubot.actions.canonical import CanonicalAction, PASS_ACTION


def make_single(card_idx: int) -> CanonicalAction:
    return CanonicalAction(
        cards=(card_idx,),
        combo_type=1,
        combo_length=1,
        combo_rank=5,
        phoenix_role=0,
        phoenix_substitute_rank=-1,
        mahjong_wish=-1,
        dragon_recipient=-1,
    )


def test_pass_action_fields():
    assert PASS_ACTION.combo_type == 0
    assert PASS_ACTION.cards == ()
    assert PASS_ACTION.combo_rank == 0


def test_equality_and_hashing():
    a = make_single(10)
    b = make_single(10)
    assert a == b
    assert hash(a) == hash(b)
    assert a != make_single(11)


def test_cards_must_be_sorted():
    with pytest.raises(AssertionError):
        CanonicalAction(
            cards=(10, 5),
            combo_type=2, combo_length=2, combo_rank=5,
            phoenix_role=0, phoenix_substitute_rank=-1,
            mahjong_wish=-1, dragon_recipient=-1,
        )


def test_pass_must_have_no_cards():
    with pytest.raises(AssertionError):
        CanonicalAction(
            cards=(5,),
            combo_type=0, combo_length=0, combo_rank=0,
            phoenix_role=0, phoenix_substitute_rank=-1,
            mahjong_wish=-1, dragon_recipient=-1,
        )


def test_phoenix_role_required_when_ph_in_cards():
    with pytest.raises(AssertionError):
        CanonicalAction(
            cards=(2,),  # Ph index=2, but phoenix_role=0
            combo_type=1, combo_length=1, combo_rank=14,
            phoenix_role=0, phoenix_substitute_rank=-1,
            mahjong_wish=-1, dragon_recipient=-1,
        )


def test_phoenix_single_valid():
    a = CanonicalAction(
        cards=(2,),
        combo_type=1, combo_length=1, combo_rank=14,
        phoenix_role=1, phoenix_substitute_rank=0,
        mahjong_wish=-1, dragon_recipient=-1,
    )
    assert a.phoenix_role == 1


def test_bomb_cannot_include_phoenix():
    with pytest.raises(AssertionError):
        CanonicalAction(
            cards=(2, 4, 17, 30),  # Ph=2 in a bomb
            combo_type=7, combo_length=4, combo_rank=2,
            phoenix_role=2, phoenix_substitute_rank=2,
            mahjong_wish=-1, dragon_recipient=-1,
        )


def test_sort_key_determinism():
    actions = [make_single(i) for i in [15, 4, 8]]
    sorted1 = sorted(actions, key=lambda a: a.sort_key())
    sorted2 = sorted(actions, key=lambda a: a.sort_key())
    assert sorted1 == sorted2
