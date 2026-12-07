"""Equivalence tests for the 165:233 combo-availability block in game/state.py.

The block was rewritten from per-value set arithmetic to a popcount over a rank
bitmask (~4x faster; it was a third of all self-play environment time).  The
encoding it produces is baked into every trained checkpoint, so "faster" is only
acceptable if it is also bit-identical.

``_reference_avail_block`` below is the pre-rewrite implementation copied
verbatim from git history.  It is the oracle: if the two ever disagree the
rewrite is wrong, not the reference.

The straight flag depends only on (which ranks the hand holds, whether it holds
the Phoenix), and there are just 14 straight-eligible ranks -- so that input
space is 2**14 * 2 = 32768 cases and is swept *exhaustively* rather than sampled.
"""
import itertools
import random

import numpy as np
import pytest

from tichubot.data.schema import BOMB_COUNT_SLICE, COMBO_AVAIL_SLICE
from tichubot.game.cards import CARD_ORDER, ORDER, STRAIGHT_RANKS, VALUE_ORDER, card_rank
from tichubot.game.state import _AVAIL_ROWS, _WINDOW_MASKS, get_state

from tests.helpers import deal, make_game

# Straight-eligible ranks are ORDER indices 1..14 (Ma .. A).
STRAIGHT_RIS = tuple(range(1, 15))


# --------------------------------------------------------------------- oracle

def _reference_avail_block(val_count: dict[str, int], has_ph: bool):
    """The shipped pre-rewrite block, verbatim.  Returns (68 flags, bomb_count)."""
    straight_avail: set[int] = set()
    for v, cnt in val_count.items():
        ri = STRAIGHT_RANKS.get(v)
        if ri is not None:
            straight_avail.add(ri)

    out: list[float] = []
    bomb_counter = 0
    for v in VALUE_ORDER:
        cnt = val_count.get(v, 0)
        is_regular = v not in ("Hu", "Dr", "Ph")
        is_straight_eligible = v in STRAIGHT_RANKS

        can_straight = 0.0
        if is_straight_eligible and cnt > 0:
            v_ri = STRAIGHT_RANKS[v]
            for win_start in range(max(1, v_ri - 9), min(v_ri, 10) + 1):
                win_end = win_start + 4
                if win_end > 14:
                    break
                needed = set(range(win_start, win_end + 1))
                missing = needed - straight_avail
                if len(missing) == 0 or (len(missing) == 1 and has_ph):
                    can_straight = 1.0
                    break

        can_pair = 1.0 if (is_regular and cnt >= 2) else 0.0
        can_triple = 1.0 if (is_regular and cnt >= 3) else 0.0
        can_bomb = 0.0
        if is_regular and cnt >= 4:
            can_bomb = 1.0
            bomb_counter += 1

        out.extend([can_straight, can_pair, can_triple, can_bomb])
    return out, bomb_counter


def _val_count(hand: list[str]) -> dict[str, int]:
    vc: dict[str, int] = {}
    for card in hand:
        v = card_rank(card)
        vc[v] = vc.get(v, 0) + 1
    return vc


def _observed(hand: list[str]):
    """Run the real encoder and pull the block back out of the state vector."""
    state = get_state(make_game([hand]), 0)
    return list(state[COMBO_AVAIL_SLICE]), state[BOMB_COUNT_SLICE][0]


def _hand_from_rank_mask(mask: int, with_phoenix: bool) -> list[str]:
    """One card per rank bit set in *mask*, plus the Phoenix on request."""
    hand = []
    for ri in STRAIGHT_RIS:
        if mask >> ri & 1:
            rank = ORDER[ri]
            hand.append("Ma" if rank == "Ma" else f"G{rank}")
    if with_phoenix:
        hand.append("Ph")
    return hand


# ------------------------------------------------- exhaustive straight sweep

@pytest.mark.parametrize("with_phoenix", [False, True])
def test_straight_flag_matches_reference_for_every_rank_combination(with_phoenix):
    """Sweep all 2**14 rank subsets against the oracle, with and without the Phoenix.

    This is the whole input space of the straight flag, not a sample of it.
    """
    mismatches = []
    for mask in range(1 << len(STRAIGHT_RIS)):
        # bit i of `mask` is rank i+1
        rank_mask = mask << 1
        hand = _hand_from_rank_mask(rank_mask, with_phoenix)
        vc = _val_count(hand)
        expected, _ = _reference_avail_block(vc, has_ph=with_phoenix)
        got, _ = _observed(hand)
        if got != expected:
            mismatches.append((sorted(vc), expected, got))
            if len(mismatches) > 3:
                break
    assert not mismatches, f"{len(mismatches)} disagreements, first: {mismatches[0]}"


def test_sweep_actually_produced_both_flag_values():
    """Guard against the sweep passing because the flag is constant."""
    seen = set()
    for mask in (0b0, 0b11111 << 1, 0b1010101 << 1, (1 << 15) - 2):
        hand = _hand_from_rank_mask(mask, with_phoenix=False)
        flags, _ = _observed(hand)
        seen.update(flags[0::4])  # every 4th entry is can_straight
    assert seen == {0.0, 1.0}


# ------------------------------------------- full block on realistic hands

@pytest.mark.parametrize("seed", range(60))
def test_full_block_matches_reference_on_random_multiset_hands(seed):
    """Random hands *with duplicates*, so pair/triple/bomb flags are exercised too."""
    rng = random.Random(seed)
    hand = rng.sample(CARD_ORDER, rng.randint(1, 14))
    vc = _val_count(hand)
    expected, expected_bombs = _reference_avail_block(vc, has_ph="Ph" in vc)
    got, got_bomb_count = _observed(hand)
    assert got == expected
    assert got_bomb_count == pytest.approx(expected_bombs / 3.0)


@pytest.mark.parametrize("seed", range(20))
def test_full_block_matches_reference_on_real_deals(seed):
    """Whole 14-card deals, all four seats, mid-round rather than synthetic."""
    hands = deal(seed)
    t = make_game(hands)
    for player in range(4):
        vc = _val_count(hands[player])
        expected, expected_bombs = _reference_avail_block(vc, has_ph="Ph" in vc)
        state = get_state(t, player)
        assert list(state[COMBO_AVAIL_SLICE]) == expected, player
        assert state[BOMB_COUNT_SLICE][0] == pytest.approx(expected_bombs / 3.0)


def test_bomb_heavy_hand_matches_reference():
    """Three four-of-a-kinds: the only way to drive bomb_count to its 1.0 ceiling."""
    hand = [f"{s}{r}" for r in ("5", "9", "K") for s in ("G", "S", "B", "R")]
    expected, expected_bombs = _reference_avail_block(_val_count(hand), has_ph=False)
    got, got_bomb_count = _observed(hand)
    assert expected_bombs == 3
    assert got == expected
    assert got_bomb_count == pytest.approx(1.0)


def test_empty_hand_matches_reference():
    expected, expected_bombs = _reference_avail_block({}, has_ph=False)
    got, got_bomb_count = _observed([])
    assert got == expected
    assert expected_bombs == 0
    assert got_bomb_count == 0.0


def test_specials_only_hand_matches_reference():
    """Hu/Dr/Ph hold no rank, so no window is reachable even with the Phoenix."""
    hand = ["Hu", "Dr", "Ph"]
    expected, _ = _reference_avail_block(_val_count(hand), has_ph=True)
    got, _ = _observed(hand)
    assert got == expected
    assert set(got[0::4]) == {0.0}


# ------------------------------------------------ precomputed-table integrity

def test_window_masks_are_the_ten_five_card_windows():
    assert len(_WINDOW_MASKS) == 10
    for i, mask in enumerate(_WINDOW_MASKS):
        start = i + 1
        assert [ri for ri in range(16) if mask >> ri & 1] == list(range(start, start + 5))
    # Every window stays inside the straight-eligible range 1..14.
    assert all(m >> 15 == 0 and m & 1 == 0 for m in _WINDOW_MASKS)


def test_avail_rows_are_aligned_with_value_order():
    assert len(_AVAIL_ROWS) == len(VALUE_ORDER)
    for v, (span, is_regular) in zip(VALUE_ORDER, _AVAIL_ROWS):
        assert is_regular == (v not in ("Hu", "Dr", "Ph"))
        if v not in STRAIGHT_RANKS:
            assert span is None
            continue
        v_ri = STRAIGHT_RANKS[v]
        # The span must select exactly the window starts the reference scans.
        reference_starts = list(range(max(1, v_ri - 9), min(v_ri, 10) + 1))
        assert [i + 1 for i in range(*span)] == reference_starts, v
        assert span[0] < span[1], v  # never an empty slice


def test_span_deliberately_includes_windows_not_containing_the_value():
    """Pins the quirk the rewrite had to preserve.

    A 5-card window starting at ws contains rank ri only when ws >= ri - 4, but
    the scan starts at ri - 9.  Ace (ri=14) therefore scans windows 5..10, and
    windows 5..9 all end below the Ace.  See the note in state.py.
    """
    span = _AVAIL_ROWS[VALUE_ORDER.index("A")][0]
    starts = [i + 1 for i in range(*span)]
    assert starts == list(range(5, 11))
    not_containing = [ws for ws in starts if ws + 4 < 14]
    assert not_containing == [5, 6, 7, 8, 9]


def test_phoenix_widens_the_flag_never_narrows_it():
    """Adding the Phoenix can only ever turn straight flags on, never off."""
    for mask in range(0, 1 << 14, 37):  # strided sweep, ~443 masks
        rank_mask = mask << 1
        without, _ = _observed(_hand_from_rank_mask(rank_mask, False))
        with_ph, _ = _observed(_hand_from_rank_mask(rank_mask, True))
        for i, (a, b) in enumerate(zip(without[0::4], with_ph[0::4])):
            # Skip the Phoenix's own row: holding it changes that value's count.
            if VALUE_ORDER[i] == "Ph":
                continue
            assert b >= a, (bin(rank_mask), VALUE_ORDER[i])
