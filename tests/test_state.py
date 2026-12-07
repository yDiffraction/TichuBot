"""Tests for the 245-dim state encoding in tichubot.game.state.

Every field is checked through the slice constants in data/schema.py, so a
layout change that desynchronises the two shows up here.
"""
import numpy as np
import pytest

from tichubot.data.schema import (
    BOMB_COUNT_SLICE,
    COMBO_AVAIL_SLICE,
    HAND_SLICE,
    OPP_COUNT_SLICE,
    OPP_IN_PLAY_SLICE,
    OPP_PLAYED_SLICE,
    OWN_COUNT_SLICE,
    SCHUPF_SLICE,
    TICHU_CALL_SLICE,
    TRICK_LEN_SLICE,
    TRICK_OWNER_SLICE,
    TRICK_RANK_SLICE,
    TRICK_TYPE_SLICE,
    VAL_COUNT_SLICE,
    WISH_SLICE,
)
from tichubot.game.cards import (
    CARD_ORDER,
    CARD_TO_IDX,
    ORDER,
    VALUE_ORDER,
    WISH_RANKS,
)
from tichubot.game.engine import Combo, detect_combo
from tichubot.game.state import STATE_DIM, get_state

from tests.helpers import deal, make_game


def avail(state, value, flag):
    """One of the four combo-availability flags for a value."""
    base = COMBO_AVAIL_SLICE.start + 4 * VALUE_ORDER.index(value)
    return state[base + ("straight", "pair", "triple", "bomb").index(flag)]


# ------------------------------------------------------------------- structure

def test_shape_and_dtype():
    t = make_game([["G5"], ["G6"], ["G7"], ["G8"]])
    s = get_state(t, 0)
    assert s.shape == (STATE_DIM,)
    assert s.dtype == np.float32


def test_all_values_stay_in_the_unit_range():
    hands = deal(3)
    t = make_game(hands, trick=[["G5", "S5"]], trick_owner=2, wish="K")
    for seat in range(4):
        s = get_state(t, seat)
        assert np.isfinite(s).all()
        assert s.min() >= 0.0
        assert s.max() <= 1.0


# ------------------------------------------------------------------------ hand

def test_hand_slice_marks_exactly_the_held_cards():
    hand = ["Ma", "Hu", "Ph", "Dr", "G5", "SA"]
    t = make_game([hand])
    s = get_state(t, 0)
    held = {i for i, v in enumerate(s[HAND_SLICE]) if v > 0.5}
    assert held == {CARD_TO_IDX[c] for c in hand}


def test_hand_slice_is_empty_for_a_finished_seat():
    t = make_game([[], ["G5"]])
    assert get_state(t, 0)[HAND_SLICE].sum() == 0.0


def test_value_counts_are_quarter_scaled():
    t = make_game([["G5", "S5", "B5", "GK"]])
    s = get_state(t, 0)
    counts = s[VAL_COUNT_SLICE]
    assert counts[VALUE_ORDER.index("5")] == pytest.approx(0.75)
    assert counts[VALUE_ORDER.index("K")] == pytest.approx(0.25)
    assert counts[VALUE_ORDER.index("A")] == 0.0


def test_value_counts_cover_the_specials():
    t = make_game([["Ma", "Hu", "Ph", "Dr"]])
    counts = get_state(t, 0)[VAL_COUNT_SLICE]
    for special in ("Ma", "Hu", "Ph", "Dr"):
        assert counts[VALUE_ORDER.index(special)] == pytest.approx(0.25)


def test_value_counts_sum_to_the_hand_size():
    hands = deal(4)
    t = make_game(hands)
    s = get_state(t, 1)
    assert s[VAL_COUNT_SLICE].sum() == pytest.approx(len(hands[1]) * 0.25)


# ----------------------------------------------------------------- schupf card

def test_schupf_slice_reports_the_card_from_the_teammate():
    t = make_game([["G5"], ["G6"], ["G7"], ["G8"]])
    # Seat 2 is seat 0's teammate; its middle schupf card goes to seat 0.
    t.schupfs[2] = ["S2", "GA", "S4"]
    s = get_state(t, 0)
    assert s[SCHUPF_SLICE][0] == pytest.approx(VALUE_ORDER.index("A") / 16.0)


def test_schupf_slice_handles_a_special_card():
    t = make_game([["G5"], ["G6"], ["G7"], ["G8"]])
    t.schupfs[2] = ["S2", "Dr", "S4"]
    s = get_state(t, 0)
    assert s[SCHUPF_SLICE][0] == pytest.approx(VALUE_ORDER.index("Dr") / 16.0)


# --------------------------------------------------------------- opponent info

def test_played_cards_are_grouped_per_relative_opponent():
    t = make_game([["G5"], ["GK"], ["G7"], ["GA"]])
    t.play(1, ["GK"])
    t.play(3, ["GA"])
    s = get_state(t, 0)
    opp = s[OPP_PLAYED_SLICE].reshape(3, 17)
    # offset 1 → seat 1, offset 2 → seat 2 (teammate), offset 3 → seat 3
    assert opp[0][VALUE_ORDER.index("K")] == pytest.approx(0.25)
    assert opp[1].sum() == 0.0
    assert opp[2][VALUE_ORDER.index("A")] == pytest.approx(0.25)


def test_relative_grouping_rotates_with_the_seat():
    t = make_game([["G5"], ["GK"], ["G7"], ["GA"]])
    t.play(1, ["GK"])
    s = get_state(t, 3)
    opp = s[OPP_PLAYED_SLICE].reshape(3, 17)
    # From seat 3, seat 1 sits at offset 2.
    assert opp[1][VALUE_ORDER.index("K")] == pytest.approx(0.25)
    assert opp[0].sum() == 0.0


def test_play_counts_are_scaled_by_fourteen():
    t = make_game([["G5", "S5"], ["GK", "SK"], ["G7"], ["GA"]])
    t.play(1, ["GK", "SK"])
    t.play(0, ["G5", "S5"])
    s = get_state(t, 0)
    assert s[OWN_COUNT_SLICE][0] == pytest.approx(2 / 14)
    assert s[OPP_COUNT_SLICE][0] == pytest.approx(2 / 14)
    assert s[OPP_COUNT_SLICE][1] == 0.0


def test_opponent_in_play_slice_totals_the_three_other_seats():
    t = make_game([["G5"], ["GK"], ["SK"], ["GA"]])
    t.play(1, ["GK"])
    t.play(2, ["SK"])
    s = get_state(t, 0)
    assert s[OPP_IN_PLAY_SLICE][VALUE_ORDER.index("K")] == pytest.approx(0.5)


# --------------------------------------------------------------- trick context

def test_trick_owner_is_encoded_relative_to_the_seat():
    t = make_game([["G5"], ["G6"], ["G7"], ["G8"]], trick=[["G6"]], trick_owner=1)
    assert get_state(t, 1)[TRICK_OWNER_SLICE][0] == 0.0          # own trick
    assert get_state(t, 2)[TRICK_OWNER_SLICE][0] == pytest.approx(1 / 3)
    assert get_state(t, 0)[TRICK_OWNER_SLICE][0] == pytest.approx(3 / 3)


def test_leading_marks_the_no_trick_slot():
    t = make_game([["G5"]])
    s = get_state(t, 0)
    assert s[TRICK_TYPE_SLICE][0] == 1.0
    assert s[TRICK_TYPE_SLICE].sum() == 1.0
    assert s[TRICK_RANK_SLICE][0] == 0.0
    assert s[TRICK_LEN_SLICE][0] == 0.0


@pytest.mark.parametrize(
    "play, idx",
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
def test_trick_type_is_one_hot_per_combo(play, idx):
    t = make_game([["GA"]], trick=[play])
    s = get_state(t, 0)
    assert s[TRICK_TYPE_SLICE].sum() == 1.0
    assert s[TRICK_TYPE_SLICE][idx] == 1.0


def test_trick_type_matches_the_canonical_action_encoding():
    # state.py and actions/enumerate.py keep separate Combo→index maps; they
    # must agree or taken_idx lookups break.
    from tichubot.actions.encode import canonicalize_dataset_action

    for play in (
        ["G5"],
        ["G5", "S5"],
        ["G5", "S5", "B5"],
        ["G5", "S5", "B5", "GK", "SK"],
        ["G5", "S6", "B7", "R8", "G9"],
        ["G5", "S5", "G6", "S6"],
        ["G5", "S5", "B5", "R5"],
        ["G5", "G6", "G7", "G8", "G9"],
    ):
        t = make_game([["GA"]], trick=[play])
        hot = get_state(t, 0)[TRICK_TYPE_SLICE]
        assert int(np.argmax(hot)) == canonicalize_dataset_action(play).combo_type


def test_trick_rank_and_length_are_normalised():
    t = make_game([["GA"]], trick=[["G5", "S6", "B7", "R8", "G9"]])
    s = get_state(t, 0)
    _, ri, length = detect_combo(["G5", "S6", "B7", "R8", "G9"])
    assert s[TRICK_RANK_SLICE][0] == pytest.approx(ri / 15)
    assert s[TRICK_LEN_SLICE][0] == pytest.approx(length / 14)


def test_only_the_top_of_the_trick_is_encoded():
    t = make_game([["GA"]], trick=[["G5"], ["GK"]])
    s = get_state(t, 0)
    assert s[TRICK_RANK_SLICE][0] == pytest.approx(ORDER.index("K") / 15)


# ----------------------------------------------------------------------- wish

def test_wish_is_one_hot():
    t = make_game([["G5"]], wish="K")
    s = get_state(t, 0)
    assert s[WISH_SLICE].sum() == 1.0
    assert s[WISH_SLICE][WISH_RANKS.index("K")] == 1.0


def test_no_wish_is_all_zero():
    t = make_game([["G5"]])
    assert get_state(t, 0)[WISH_SLICE].sum() == 0.0


def test_two_char_wish_rank_lands_in_the_right_slot():
    t = make_game([["G5"]], wish="10")
    s = get_state(t, 0)
    assert s[WISH_SLICE][WISH_RANKS.index("10")] == 1.0


# -------------------------------------------------------------- tichu calls

def test_calls_are_ordered_from_the_seat_and_weighted():
    t = make_game([["G5"], ["G6"], ["G7"], ["G8"]])
    t.assign_grand_tichu_calls([0, 1, 0, 0])
    t.assign_tichu_calls([0, 0, 1, 0])
    calls = get_state(t, 0)[TICHU_CALL_SLICE]
    assert list(calls) == [0.0, 1.0, 0.5, 0.0]
    rotated = get_state(t, 1)[TICHU_CALL_SLICE]
    assert list(rotated) == [1.0, 0.5, 0.0, 0.0]


def test_grand_tichu_outranks_a_plain_call_on_the_same_seat():
    t = make_game([["G5"], ["G6"], ["G7"], ["G8"]])
    t.assign_grand_tichu_calls([1, 0, 0, 0])
    t.assign_tichu_calls([1, 0, 0, 0])
    assert get_state(t, 0)[TICHU_CALL_SLICE][0] == 1.0


# ------------------------------------------------------- combo availability

def test_pair_and_triple_flags_follow_the_counts():
    t = make_game([["G5", "S5", "G7", "S7", "B7"]])
    s = get_state(t, 0)
    assert avail(s, "5", "pair") == 1.0
    assert avail(s, "5", "triple") == 0.0
    assert avail(s, "7", "pair") == 1.0
    assert avail(s, "7", "triple") == 1.0
    assert avail(s, "K", "pair") == 0.0


def test_bomb_flag_and_bomb_count():
    t = make_game([["G5", "S5", "B5", "R5", "G7", "S7", "B7", "R7"]])
    s = get_state(t, 0)
    assert avail(s, "5", "bomb") == 1.0
    assert avail(s, "7", "bomb") == 1.0
    assert s[BOMB_COUNT_SLICE][0] == pytest.approx(2 / 3)


def test_no_bombs_means_a_zero_count():
    t = make_game([["G5", "S5", "B5"]])
    s = get_state(t, 0)
    assert avail(s, "5", "bomb") == 0.0
    assert s[BOMB_COUNT_SLICE][0] == 0.0


def test_straight_flag_marks_cards_inside_a_run():
    t = make_game([["G5", "S6", "B7", "R8", "G9", "GK"]])
    s = get_state(t, 0)
    for value in ("5", "6", "7", "8", "9"):
        assert avail(s, value, "straight") == 1.0, value


def test_straight_flag_is_a_hand_level_indicator_not_a_per_value_one():
    # Known quirk of the encoding: the scanned windows are not required to
    # contain the value itself, so any held card gets the flag once the hand
    # holds a run of five somewhere at or below it.  The King below is not part
    # of the 5-9 run but is still flagged.
    t = make_game([["G5", "S6", "B7", "R8", "G9", "GK"]])
    assert avail(get_state(t, 0), "K", "straight") == 1.0
    # A value the hand does not hold at all is never flagged.
    assert avail(get_state(t, 0), "A", "straight") == 0.0


def test_straight_flag_uses_the_phoenix_to_bridge_one_gap():
    t = make_game([["G5", "S6", "R8", "G9", "Ph"]])
    s = get_state(t, 0)
    assert avail(s, "5", "straight") == 1.0
    assert avail(s, "9", "straight") == 1.0


def test_straight_flag_is_off_when_the_run_is_too_short():
    t = make_game([["G5", "S6", "B7", "R8"]])
    s = get_state(t, 0)
    for value in ("5", "6", "7", "8"):
        assert avail(s, value, "straight") == 0.0, value


def test_specials_never_claim_pair_triple_or_bomb_flags():
    t = make_game([["Ma", "Hu", "Ph", "Dr"]])
    s = get_state(t, 0)
    for special in ("Hu", "Dr", "Ph"):
        for flag in ("pair", "triple", "bomb"):
            assert avail(s, special, flag) == 0.0, (special, flag)


def test_mahjong_counts_as_a_straight_card():
    t = make_game([["Ma", "G2", "S3", "B4", "R5"]])
    assert avail(get_state(t, 0), "Ma", "straight") == 1.0


# -------------------------------------------------------------- full snapshot

def test_states_of_different_seats_differ():
    hands = deal(5)
    t = make_game(hands)
    states = [get_state(t, seat) for seat in range(4)]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not np.array_equal(states[i], states[j])


def test_state_is_deterministic():
    hands = deal(6)
    t = make_game(hands, trick=[["G5", "S5"]], trick_owner=3, wish="D")
    assert np.array_equal(get_state(t, 0), get_state(t, 0))


def test_state_does_not_mutate_the_game():
    hands = deal(7)
    t = make_game(hands, trick=[["G5"]])
    before = ([list(h) for h in t.cards], [list(p) for p in t.trick], t.wish, t.turn)
    get_state(t, 2)
    assert ([list(h) for h in t.cards], [list(p) for p in t.trick], t.wish, t.turn) == before


def test_every_dealt_card_is_visible_to_exactly_one_seat():
    hands = deal(8)
    t = make_game(hands)
    seen = np.zeros(56)
    for seat in range(4):
        seen += get_state(t, seat)[HAND_SLICE]
    assert (seen == 1.0).all(), [CARD_ORDER[i] for i in np.where(seen != 1.0)[0]]
