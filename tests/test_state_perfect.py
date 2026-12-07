"""Tests for the 403-dim perfect-information state encoding."""
import numpy as np

from tichubot.game.cards import CARD_TO_IDX
from tichubot.game.state import PERFECT_STATE_DIM, get_perfect_information_state
from tichubot.rl.models.perfect_information_critic import (
    BOMB_COUNT_SLICE,
    GRAND_CALL_SLICE,
    HAND_SLICE,
    PERFECT_INFORMATION_CRITIC_STATE_DIM,
    TICHU_CALL_SLICE,
)

from tests.helpers import deal, make_game


def make_full_game():
    """A game with every per-player field set to something distinguishable."""
    hands = deal(7)
    t = make_game(hands, trick=[["G5", "S5"]], trick_owner=2, wish="K")
    t.schupfs = [[f"{c}{i + 2}" for c in "GSBR"[:3]] for i in range(4)]
    t.played_by = [["G2"], ["S3", "B3"], [], ["R4", "R5", "R6"]]
    t.tichu_calls = [1, 0, 0, 1]
    t.grand_tichu_calls = [0, 0, 1, 0]
    return t


def rotate(t, k: int):
    """The same game with every seat i moved to seat (i + k) % 4."""
    r = make_game([[] for _ in range(4)])
    for attr in ("cards", "played_by", "schupfs", "tichu_calls", "grand_tichu_calls"):
        src = getattr(t, attr)
        setattr(r, attr, [src[(i - k) % 4] for i in range(4)])
    r.trick = [list(p) for p in t.trick]
    r.trick_owner = (t.trick_owner + k) % 4
    r.wish = t.wish
    return r


def test_shape_and_dim_matches_the_critic():
    s = get_perfect_information_state(make_full_game(), 0)
    assert s.shape == (PERFECT_STATE_DIM,)
    assert s.dtype == np.float32
    assert PERFECT_STATE_DIM == PERFECT_INFORMATION_CRITIC_STATE_DIM


def test_all_four_hands_are_encoded_in_seat_relative_order():
    t = make_full_game()
    s = get_perfect_information_state(t, 1)
    for offset in range(4):
        block = s[HAND_SLICE][offset * 56 : (offset + 1) * 56]
        expected = np.zeros(56, dtype=np.float32)
        for card in t.cards[(1 + offset) % 4]:
            expected[CARD_TO_IDX[card]] = 1.0
        assert np.array_equal(block, expected)


def test_calls_and_bombs_are_seat_relative():
    t = make_full_game()
    t.cards[3] = ["G7", "S7", "B7", "R7"] + t.cards[3][4:]
    s = get_perfect_information_state(t, 3)
    assert list(s[TICHU_CALL_SLICE]) == [1.0, 1.0, 0.0, 0.0]   # seats 3,0,1,2
    assert list(s[GRAND_CALL_SLICE]) == [0.0, 0.0, 0.0, 1.0]   # seat 2 is +3
    assert s[BOMB_COUNT_SLICE][0] == 1 / 3


def test_rotating_all_seats_leaves_the_state_unchanged():
    """No absolute seat leaks: the same relative situation encodes identically."""
    t = make_full_game()
    base = [get_perfect_information_state(t, p) for p in range(4)]
    for k in (1, 2, 3):
        r = rotate(t, k)
        for p in range(4):
            assert np.array_equal(base[p], get_perfect_information_state(r, (p + k) % 4))


if __name__ == "__main__":
    for fn in list(globals().values()):
        if callable(fn) and getattr(fn, "__name__", "").startswith("test_"):
            fn()
    print("ok")
