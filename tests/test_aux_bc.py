"""Tests for the schupf / tichu / grand-tichu behavioural-cloning data path.

No network: every test builds its own .tch text.  The interesting properties are
all about *when* a decision exists — a tichu is only offered while a seat still
holds every card it was dealt — and about the label never reaching the model as
an input feature.
"""
import numpy as np
import pytest
import torch

from tichubot.data.preprocess import GAME_DELIMITER, aux_decisions, parse_game
from tichubot.data.schema import (
    BOMB_COUNT_SLICE,
    COMBO_AVAIL_SLICE,
    HAND_SLICE,
    STATE_DIM,
    TICHU_CALL_SLICE,
    VAL_COUNT_SLICE,
)
from tichubot.game.cards import CARD_ORDER, CARD_TO_IDX
from tichubot.game.engine import Tichu
from tichubot.game.state import get_state
from tichubot.rl.models import schupfen as sch
from tichubot.scripts.train_aux_bc import SCHUPF_FEATURE_IDX, schupf_choose, schupf_loss

# ---------------------------------------------------------------------------
# Fixture: one structurally valid round with configurable calls and plays.

HANDS = [
    "Ma G2 G3 G4 G5 G6 G7 G8 G9 G10 GB GD GK GA",
    "S2 S3 S4 S5 S6 S7 S8 S9 S10 SB SD SK SA Ph",
    "B2 B3 B4 B5 B6 B7 B8 B9 B10 BB BD BK BA Hu",
    "R2 R3 R4 R5 R6 R7 R8 R9 R10 RB RD RK RA Dr",
]
SCHUPFS = [
    "(0) schupft (1) G2 - (2) G3 - (3) G4",
    "(1) schupft (2) S2 - (3) S3 - (0) S4",
    "(2) schupft (3) B2 - (0) B3 - (1) B4",
    "(3) schupft (0) R2 - (1) R3 - (2) R4",
]
# P0 leads the Mahjong, the other three pass: one turn each, so every seat gets
# exactly one tichu decision point.
DEFAULT_PLAYS = ["(0) Ma ", "(1) passt.", "(2) passt.", "(3) passt."]


def make_game(header_calls=(), plays=None) -> dict:
    """Parse a round with *header_calls* announced before schupfing.

    *plays* may interleave ``"Tichu: (n)nick"`` lines to place an in-round call
    at a specific turn.
    """
    lines = [
        *(f" {' '.join(h.split()[:8])} " for h in HANDS),
        "---------------Startkarten------------------",
        *(f" {h} " for h in HANDS),
        *header_calls,
        *SCHUPFS,
        "-",
        *(DEFAULT_PLAYS if plays is None else plays),
        "E 100 : -100",
    ]
    text = GAME_DELIMITER + "\n" + "\n".join(lines) + "\n"
    game = parse_game(text.split(GAME_DELIMITER)[1].split("\n")[1:-1])
    assert game is not None
    return game


ALL_SEATS = (0, 1, 2, 3)


# ---------------------------------------------------------------------------
# parse_game


def test_gt_hands_are_the_first_eight_of_the_hand():
    game = make_game()
    for seat in ALL_SEATS:
        assert len(game["gt_hands"][seat]) == 8
        assert set(game["gt_hands"][seat]) <= set(game["hands"][seat])


# ---------------------------------------------------------------------------
# aux_decisions — shapes


def test_one_grand_tichu_and_one_schupf_sample_per_seat():
    s = aux_decisions(make_game(), keep_seats=ALL_SEATS)
    assert len(s.gt_state) == len(s.gt_label) == 4
    assert len(s.schupf_state) == len(s.schupf_target) == 4
    assert all(v.shape == (STATE_DIM,) and v.dtype == np.float32 for v in s.gt_state)
    assert all(v.shape == (STATE_DIM,) and v.dtype == np.float32 for v in s.schupf_state)


def test_keep_seats_restricts_every_head():
    s = aux_decisions(make_game(), keep_seats=(0, 2))
    assert len(s.gt_state) == len(s.schupf_state) == len(s.tichu_state) == 2


def test_grand_tichu_label_and_hidden_calls():
    game = make_game(header_calls=["Grosses Tichu: (3)dora"])
    s = aux_decisions(game, keep_seats=ALL_SEATS)
    assert s.gt_label == [0.0, 0.0, 0.0, 1.0]
    # Announcement order is not in the log, so no seat is shown anybody's call.
    for state in s.gt_state:
        assert not state[TICHU_CALL_SLICE].any()


def test_schupf_target_cards_are_in_hand():
    s = aux_decisions(make_game(), keep_seats=ALL_SEATS)
    for state, target in zip(s.schupf_state, s.schupf_target):
        assert len(set(target)) == 3
        for card_idx in target:
            assert state[HAND_SLICE][card_idx] == 1.0


def test_schupf_target_is_left_partner_right():
    s = aux_decisions(make_game(), keep_seats=(0,))
    assert s.schupf_target[0] == tuple(CARD_TO_IDX[c] for c in ("G2", "G3", "G4"))


def test_schupf_state_shows_the_pre_schupf_hand():
    s = aux_decisions(make_game(), keep_seats=(0,))
    held = {CARD_ORDER[i] for i in np.flatnonzero(s.schupf_state[0][HAND_SLICE])}
    assert held == set(HANDS[0].split())


# ---------------------------------------------------------------------------
# aux_decisions — tichu eligibility


def test_one_tichu_sample_per_turn_before_playing():
    s = aux_decisions(make_game(), keep_seats=ALL_SEATS)
    # P0 plays, P1-P3 pass: one turn apiece.
    assert len(s.tichu_state) == 4
    assert s.tichu_label == [0.0, 0.0, 0.0, 0.0]


def test_repeated_passes_before_the_first_play_each_count():
    plays = ["(0) Ma ", "(1) passt.", "(2) passt.", "(3) passt.",
             "(0) G5 ", "(1) passt."]
    s = aux_decisions(make_game(plays=plays), keep_seats=(1,))
    assert len(s.tichu_state) == 2  # both of P1's passes are decision points


def test_no_tichu_sample_after_the_seat_has_played():
    plays = ["(0) Ma ", "(1) passt.", "(2) passt.", "(3) passt.", "(0) G5 "]
    s = aux_decisions(make_game(plays=plays), keep_seats=(0,))
    assert len(s.tichu_state) == 1  # the Mahjong lead, not the second play


def test_grand_tichu_seat_never_faces_the_tichu_decision():
    game = make_game(header_calls=["Grosses Tichu: (2)dora"])
    s = aux_decisions(game, keep_seats=ALL_SEATS)
    assert len(s.tichu_state) == 3
    assert len(s.gt_state) == 4  # but it is still a grand-tichu sample


def test_header_caller_is_dropped_from_the_tichu_head():
    # Announced before schupfing, which is not one of the seat's turns.
    game = make_game(header_calls=["Tichu: (1)dora"])
    s = aux_decisions(game, keep_seats=ALL_SEATS)
    assert len(s.tichu_state) == 3


def test_in_round_call_is_labelled_at_the_turn_it_was_made():
    plays = ["(0) Ma ", "(1) passt.", "Tichu: (2)dora", "(2) passt.", "(3) passt."]
    s = aux_decisions(make_game(plays=plays), keep_seats=ALL_SEATS)
    assert s.tichu_label == [0.0, 0.0, 1.0, 0.0]


def test_the_call_never_reaches_the_model_as_a_feature():
    plays = ["(0) Ma ", "(1) passt.", "Tichu: (2)dora", "(2) passt.", "(3) passt."]
    s = aux_decisions(make_game(plays=plays), keep_seats=ALL_SEATS)
    for state in s.tichu_state:
        assert state[TICHU_CALL_SLICE.start] == 0.0


def test_a_seats_own_late_call_is_only_one_sample():
    # Once it has called, the decision is behind it — no further turns count.
    plays = ["(0) Ma ", "Tichu: (1)dora", "(1) passt.", "(2) passt.", "(3) passt.",
             "(0) G5 ", "(1) passt."]
    s = aux_decisions(make_game(plays=plays), keep_seats=(1,))
    assert s.tichu_label == [1.0]


def test_other_seats_calls_stay_visible():
    plays = ["(0) Ma ", "Tichu: (1)dora", "(1) passt.", "(2) passt.", "(3) passt."]
    s = aux_decisions(make_game(plays=plays), keep_seats=ALL_SEATS)
    # P2 decides after P1 announced, and P1 sits one seat to its left.
    p2 = s.tichu_state[2]
    assert p2[TICHU_CALL_SLICE.start + 3] == 0.5


# ---------------------------------------------------------------------------
# The 245 -> 146 gather


def _a_state() -> np.ndarray:
    t = Tichu()
    t.assign_cards([list(h.split()) for h in HANDS])
    t.assign_grand_tichu_calls([0, 1, 0, 0])
    t.assign_tichu_calls([0, 0, 1, 0])
    t.schupfs = [["", "", ""] for _ in range(4)]
    return get_state(t, 0)


def test_schupf_gather_reproduces_the_schupfen_layout():
    state = _a_state()
    gathered = state[SCHUPF_FEATURE_IDX]
    assert gathered.shape == (sch.SCHUPFEN_STATE_DIM,)
    for src, dst in (
        (HAND_SLICE, sch.HAND_SLICE),
        (VAL_COUNT_SLICE, sch.VAL_COUNT_SLICE),
        (TICHU_CALL_SLICE, sch.TICHU_CALL_SLICE),
        (COMBO_AVAIL_SLICE, sch.COMBO_AVAIL_SLICE),
        (BOMB_COUNT_SLICE, sch.BOMB_COUNT_SLICE),
    ):
        assert np.array_equal(state[src], gathered[dst])


# ---------------------------------------------------------------------------
# Losses


def _schupf_batch():
    s = aux_decisions(make_game(), keep_seats=ALL_SEATS)
    states = torch.from_numpy(np.stack(s.schupf_state))[:, SCHUPF_FEATURE_IDX]
    targets = torch.tensor(s.schupf_target, dtype=torch.int64)
    return states, targets


def test_schupf_loss_masks_cards_outside_the_hand():
    states, targets = _schupf_batch()
    logits = torch.randn(states.shape[0], sch.SCHUPFEN_ACTION_DIM)
    loss, masked = schupf_loss(logits, states, targets)
    assert torch.isfinite(loss)
    hand = states[:, HAND_SLICE] > 0
    assert torch.isneginf(masked[~hand.unsqueeze(1).expand_as(masked)]).all()
    # Softmax over the three blocks puts zero mass outside the hand.
    probs = masked.softmax(dim=-1)
    assert probs[~hand.unsqueeze(1).expand_as(probs)].sum() == 0.0


def test_schupf_loss_is_minimised_by_the_target():
    states, targets = _schupf_batch()
    b = states.shape[0]
    confident = torch.zeros(b, 3, 56)
    confident.scatter_(2, targets.unsqueeze(-1), 20.0)
    perfect, _ = schupf_loss(confident.reshape(b, -1), states, targets)
    baseline, _ = schupf_loss(torch.zeros(b, sch.SCHUPFEN_ACTION_DIM), states, targets)
    assert perfect < baseline
    assert perfect < 1e-4


def test_schupf_choose_gives_three_distinct_cards_from_the_hand():
    states, _ = _schupf_batch()
    b = states.shape[0]
    # Every block favours the same card, so only distinctness can separate them.
    logits = torch.zeros(b, 3, 56)
    logits[:, :, :] = (states[:, HAND_SLICE] > 0).float().unsqueeze(1) * 1e-3
    logits[:, :, CARD_TO_IDX["G5"]] = 5.0
    picks = schupf_choose(logits.reshape(b, -1), states)
    hand = states[:, HAND_SLICE] > 0
    for row, pick in zip(hand, picks):
        assert len(set(pick.tolist())) == 3
        assert row[pick].all()


@pytest.mark.parametrize("head", ["gt_state", "tichu_state", "schupf_state"])
def test_states_are_finite(head):
    s = aux_decisions(make_game(), keep_seats=ALL_SEATS)
    assert np.isfinite(np.stack(getattr(s, head))).all()
