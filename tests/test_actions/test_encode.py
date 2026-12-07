"""Tests for the 90-dim action vector and dataset-action canonicalisation."""
import numpy as np
import pytest

from tichubot.actions.canonical import PASS_ACTION
from tichubot.actions.encode import canonical_to_vector, canonicalize_dataset_action
from tichubot.actions.enumerate import enumerate_legal_actions
from tichubot.data.schema import (
    ACT_BOMB_STR_IDX,
    ACT_CARDS_SLICE,
    ACT_DRAGON_SLICE,
    ACT_IS_BOMB_IDX,
    ACT_IS_PASS_IDX,
    ACT_LEN_IDX,
    ACT_PH_ROLE_SLICE,
    ACT_PH_SUB_IDX,
    ACT_RANK_IDX,
    ACT_TYPE_SLICE,
    ACT_WISH_SLICE,
    ACTION_DIM,
)
from tichubot.game.cards import CARD_ORDER, CARD_TO_IDX, ORDER, WISH_RANKS
from tichubot.game.engine import canonical_suits, detect_combo

from tests.helpers import make_game


def vec(move, **kwargs):
    return canonical_to_vector(canonicalize_dataset_action(move, **kwargs))


# ------------------------------------------------------------------- structure

def test_vector_shape_and_dtype():
    v = vec(["G5"])
    assert v.shape == (ACTION_DIM,)
    assert v.dtype == np.float32


def test_values_stay_in_the_unit_range():
    for move in (["G5"], ["Dr"], ["Ph"], ["GA", "SA", "BA", "RA"],
                 ["G5", "S6", "B7", "R8", "G9"]):
        v = vec(move)
        assert v.min() >= 0.0
        assert v.max() <= 1.0


# ----------------------------------------------------------------------- cards

def test_cards_are_multi_hot():
    move = ["G5", "S5", "B5", "GK", "SK"]
    v = vec(move)
    hot = {i for i, x in enumerate(v[ACT_CARDS_SLICE]) if x > 0.5}
    assert hot == {CARD_TO_IDX[c] for c in move}
    assert v[ACT_CARDS_SLICE].sum() == len(move)


def test_pass_marks_no_cards():
    v = canonical_to_vector(PASS_ACTION)
    assert v[ACT_CARDS_SLICE].sum() == 0.0
    assert v[ACT_IS_PASS_IDX] == 1.0
    assert v[ACT_TYPE_SLICE][0] == 1.0
    assert v[ACT_TYPE_SLICE].sum() == 1.0
    assert v[ACT_IS_BOMB_IDX] == 0.0


# ------------------------------------------------------------------ combo info

@pytest.mark.parametrize(
    "move, ct_idx",
    [
        (["G5"], 1),
        (["G5", "S5"], 2),
        (["G5", "S5", "B5"], 3),
        (["G5", "S5", "B5", "GK", "SK"], 4),
        (["G5", "S6", "B7", "R8", "G9"], 5),
        (["G5", "S5", "G6", "S6"], 6),
        (["G5", "S5", "B5", "R5"], 7),
        (["G5", "G6", "G7", "G8", "G9"], 8),
    ],
)
def test_combo_type_is_one_hot(move, ct_idx):
    v = vec(move)
    assert v[ACT_TYPE_SLICE].sum() == 1.0
    assert v[ACT_TYPE_SLICE][ct_idx] == 1.0


def test_length_and_rank_are_normalised():
    move = ["G5", "S6", "B7", "R8", "G9"]
    _, ri, length = detect_combo(move)
    v = vec(move)
    assert v[ACT_LEN_IDX] == pytest.approx(length / 14)
    assert v[ACT_RANK_IDX] == pytest.approx(ri / 15)


def test_bomb_flag_and_strength():
    v = vec(["G9", "S9", "B9", "R9"])
    assert v[ACT_IS_BOMB_IDX] == 1.0
    assert v[ACT_BOMB_STR_IDX] == pytest.approx(9 / 15)


def test_straight_flush_is_flagged_as_a_bomb():
    v = vec(["G5", "G6", "G7", "G8", "G9"])
    assert v[ACT_IS_BOMB_IDX] == 1.0
    assert v[ACT_BOMB_STR_IDX] == pytest.approx(9 / 15)


def test_non_bombs_carry_no_bomb_strength():
    v = vec(["G9", "S9", "B9"])
    assert v[ACT_IS_BOMB_IDX] == 0.0
    assert v[ACT_BOMB_STR_IDX] == 0.0


# --------------------------------------------------------------------- phoenix

def test_phoenix_role_is_one_hot_for_a_plain_move():
    v = vec(["G5", "S5"])
    assert v[ACT_PH_ROLE_SLICE][0] == 1.0
    assert v[ACT_PH_ROLE_SLICE].sum() == 1.0
    assert v[ACT_PH_SUB_IDX] == 0.0


def test_phoenix_as_single_uses_role_one():
    v = vec(["Ph"])
    assert v[ACT_PH_ROLE_SLICE][1] == 1.0
    assert v[ACT_PH_SUB_IDX] == 0.0


def test_substituting_phoenix_uses_role_two_and_reports_its_rank():
    v = vec(["GK", "Ph"])
    assert v[ACT_PH_ROLE_SLICE][2] == 1.0
    assert v[ACT_PH_SUB_IDX] == pytest.approx(ORDER.index("K") / 14)


# ------------------------------------------------------------ wish and dragon

def test_wish_is_encoded_in_the_wish_slot():
    v = vec(["Ma"], mahjong_wish="K")
    assert v[ACT_WISH_SLICE].sum() == 1.0
    assert v[ACT_WISH_SLICE][WISH_RANKS.index("K")] == 1.0


def test_two_char_wish_rank_is_encoded():
    v = vec(["Ma"], mahjong_wish="10")
    assert v[ACT_WISH_SLICE][WISH_RANKS.index("10")] == 1.0


def test_no_wish_leaves_the_slot_empty():
    assert vec(["Ma"])[ACT_WISH_SLICE].sum() == 0.0


def test_unknown_wish_rank_is_ignored():
    assert vec(["Ma"], mahjong_wish="Dr")[ACT_WISH_SLICE].sum() == 0.0


def test_dragon_recipient_dims_are_dead():
    # The give-away left the action (it is decided at trick-award time), so
    # nothing produces a recipient any more and 86:88 stays zero.  The encoder
    # still honours the field if one is ever set again.
    assert vec(["Dr"])[ACT_DRAGON_SLICE].sum() == 0.0
    assert canonicalize_dataset_action(["Dr"]).dragon_recipient == -1

    from dataclasses import replace
    revived = replace(canonicalize_dataset_action(["Dr"]), dragon_recipient=1)
    assert canonical_to_vector(revived)[ACT_DRAGON_SLICE].tolist() == [0.0, 1.0]


# ------------------------------------------------------- canonicalisation rules

def test_none_move_is_the_pass_action():
    assert canonicalize_dataset_action(None) == PASS_ACTION


def test_cards_are_stored_as_sorted_indices():
    a = canonicalize_dataset_action(["SK", "G5", "BA"])
    assert a.cards == tuple(sorted(CARD_TO_IDX[c] for c in ["SK", "G5", "BA"]))


def test_wish_is_stored_as_an_order_index():
    assert canonicalize_dataset_action(["Ma"], mahjong_wish="10").mahjong_wish == \
        ORDER.index("10")
    assert canonicalize_dataset_action(["Ma"]).mahjong_wish == -1


def test_a_recorded_move_on_a_non_canonical_suit_matches_after_normalising():
    # What preprocess does: the human played the S5 copy, the enumerator offers
    # the G5 one.  Without canonical_suits() this straight is simply dropped.
    hand = ["G5", "S5", "S6", "G7", "G8", "G9"]
    t = make_game([hand])
    enumerated = enumerate_legal_actions(t, 0)
    played = ["S5", "S6", "G7", "G8", "G9"]
    assert canonicalize_dataset_action(played) not in enumerated
    assert canonicalize_dataset_action(canonical_suits(played, hand)) in enumerated


def test_normalising_never_turns_a_plain_straight_into_a_bomb():
    # Rewriting onto the canonical picks would make this all-green, i.e. a
    # straight-flush bomb.  The combo must survive normalisation unchanged.
    hand = ["G5", "G6", "G7", "G8", "G9", "S7"]
    played = ["G5", "G6", "S7", "G8", "G9"]
    normalised = canonical_suits(played, hand)
    assert detect_combo(normalised) == detect_combo(played)
    assert canonicalize_dataset_action(normalised) in enumerate_legal_actions(make_game([hand]), 0)


def test_dataset_and_enumerated_actions_agree():
    # preprocess canonicalises the recorded move and then looks it up in the
    # enumerated list, so the two code paths must produce identical objects.
    hand = ["G5", "S5", "B5", "R5", "G6", "S6", "B7", "R8", "G9", "Ph", "GK", "SK"]
    t = make_game([hand])
    enumerated = enumerate_legal_actions(t, 0)
    for a in enumerated:
        if a.mahjong_wish != -1 or a.dragon_recipient != -1:
            continue
        move = [CARD_ORDER[i] for i in a.cards]
        assert canonicalize_dataset_action(move) == a, move


def test_vector_encoding_is_deterministic():
    a = canonicalize_dataset_action(["G5", "S5"])
    assert np.array_equal(canonical_to_vector(a), canonical_to_vector(a))


def test_different_actions_encode_differently():
    seen = {}
    hand = ["G5", "S5", "B5", "R5", "G6", "S6", "Ph", "Ma", "Dr"]
    t = make_game([hand])
    for a in enumerate_legal_actions(t, 0):
        key = canonical_to_vector(a).tobytes()
        assert key not in seen, (a, seen.get(key))
        seen[key] = a
