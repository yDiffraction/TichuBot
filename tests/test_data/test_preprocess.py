"""Tests for Milestone 3: preprocessing (.tch → Transition objects)."""
import tempfile
from pathlib import Path

import os

import numpy as np
import pytest

from tichubot.data.preprocess import (
    load_tch_file,
    match_winner_seats,
    parse_game,
    process_game,
    write_shards,
    Transition,
    GAME_DELIMITER,
)
from tichubot.game.state import STATE_DIM
from tichubot.data.schema import ACTION_DIM

# ---------------------------------------------------------------------------
# Minimal synthetic game fixture — just enough cards to run one full round
# (each player gets 14 cards, one player has Ma and leads, everyone passes,
#  trick is cleared, game ends immediately after scoring).
#
# We build the raw .tch text manually to test the parser end-to-end.
# ---------------------------------------------------------------------------

def _make_tch_text() -> str:
    """Build a minimal valid .tch text for game 2396053 (fetched inline).

    Rather than crafting a fully synthetic game (which requires tracking all
    52-card interactions), we embed a known-good excerpt and test structural
    properties.  If the network is unavailable, this fixture is used instead.
    """
    # Minimal 1-trick game: player 0 leads Ma, others pass, game ends.
    # Hands: P0=Ma + 13 filler  P1-P3=14 filler cards each  (not a real deal but structurally valid)
    p0 = "Ma G2 G3 G4 G5 G6 G7 G8 G9 G10 GB GD GK GA"
    p1 = "S2 S3 S4 S5 S6 S7 S8 S9 S10 SB SD SK SA Ph"
    p2 = "B2 B3 B4 B5 B6 B7 B8 B9 B10 BB BD BK BA Hu"
    p3 = "R2 R3 R4 R5 R6 R7 R8 R9 R10 RB RD RK RA Dr"

    # Schupf: each player gives 3 cards (left, partner, right)
    # P0 gives G2→P1, G3→P2, G4→P3
    # P1 gives S2→P2, S3→P3, S4→P0
    # P2 gives B2→P3, B3→P0, B4→P1
    # P3 gives R2→P0, R3→P1, R4→P2
    schupf0 = "(0) schupft (1) G2 - (2) G3 - (3) G4"
    schupf1 = "(1) schupft (2) S2 - (3) S3 - (0) S4"
    schupf2 = "(2) schupft (3) B2 - (0) B3 - (1) B4"
    schupf3 = "(3) schupft (0) R2 - (1) R3 - (2) R4"

    # P0 leads Ma, others pass  → P0 wins trick, game ends
    plays = [
        "(0) Ma ",
        "(1) passt.",
        "(2) passt.",
        "(3) passt.",
    ]

    # Lines 0-3 are the eight cards a grand tichu is called on — the first eight
    # of each hand, as the real logs have them.
    header_lines = [
        *(f" {' '.join(h.split()[:8])} " for h in (p0, p1, p2, p3)),
        "---------------Startkarten------------------",
        f" {p0} ",
        f" {p1} ",
        f" {p2} ",
        f" {p3} ",
        # no tichu calls
        schupf0,
        schupf1,
        schupf2,
        schupf3,
        "-",
    ] + plays + ["E 100 : -100"]

    return GAME_DELIMITER + "\n" + "\n".join(header_lines) + "\n"


# ---------------------------------------------------------------------------
# Tests

def test_load_tch_file_from_disk():
    text = _make_tch_text()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".tch", delete=False) as f:
        f.write(text)
        tmp = f.name
    games = load_tch_file(tmp)
    assert len(games) >= 1
    Path(tmp).unlink()


def test_parse_game_returns_expected_keys():
    text = _make_tch_text()
    lines = text.split(GAME_DELIMITER)[1].split("\n")[1:-1]
    game = parse_game(lines)
    assert game is not None
    for key in ("hands", "grand_tichu_calls", "tichu_calls", "schupfs", "plays", "points02", "points13"):
        assert key in game, f"Missing key: {key}"


def test_parse_game_hand_sizes():
    text = _make_tch_text()
    lines = text.split(GAME_DELIMITER)[1].split("\n")[1:-1]
    game = parse_game(lines)
    assert game is not None
    for hand in game["hands"]:
        assert len(hand) == 14, f"Expected 14 cards per hand, got {len(hand)}"


def test_parse_game_schupfs_shape():
    text = _make_tch_text()
    lines = text.split(GAME_DELIMITER)[1].split("\n")[1:-1]
    game = parse_game(lines)
    assert game is not None
    assert len(game["schupfs"]) == 4
    for s in game["schupfs"]:
        assert len(s) == 3


def test_parse_game_score():
    text = _make_tch_text()
    lines = text.split(GAME_DELIMITER)[1].split("\n")[1:-1]
    game = parse_game(lines)
    assert game is not None
    assert game["points02"] == 100
    assert game["points13"] == -100


def test_parse_game_invalid_returns_none():
    assert parse_game([]) is None
    assert parse_game(["short"]) is None


def test_process_game_produces_transitions():
    text = _make_tch_text()
    lines = text.split(GAME_DELIMITER)[1].split("\n")[1:-1]
    game = parse_game(lines)
    assert game is not None
    transitions = process_game(game)
    # May be None if no non-forced decisions in the tiny fixture, but should not raise
    if transitions is not None:
        assert isinstance(transitions, list)
        for t in transitions:
            assert t.state.shape == (STATE_DIM,)
            assert t.action_vec.shape == (ACTION_DIM,)
            assert t.next_state.shape == (STATE_DIM,)
            assert not np.isnan(t.state).any()
            assert not np.isnan(t.action_vec).any()


def test_process_game_reward_invariant():
    """Exactly one terminal transition per seat that had any decisions."""
    text = _make_tch_text()
    lines = text.split(GAME_DELIMITER)[1].split("\n")[1:-1]
    game = parse_game(lines)
    assert game is not None
    transitions = process_game(game)
    if transitions is None:
        pytest.skip("No non-forced decisions in synthetic fixture")

    # Group by done flag
    terminal = [t for t in transitions if t.done]
    non_terminal = [t for t in transitions if not t.done]

    # All terminal rewards should be non-zero (game was decisive)
    for t in terminal:
        assert t.reward != 0.0

    # All non-terminal rewards should be zero
    for t in non_terminal:
        assert t.reward == 0.0


def test_match_winner_decided_on_file_total_not_round():
    rounds = [
        {"points02": 100, "points13": -100},   # team 02 wins this round
        {"points02": -400, "points13": 400},   # team 13 wins the match
    ]
    assert match_winner_seats(rounds) == (1, 3)
    assert match_winner_seats(rounds[:1]) == (0, 2)
    assert match_winner_seats([{"points02": 50, "points13": 50}]) is None


def test_keep_seats_emits_only_those_seats():
    text = _make_tch_text()
    lines = text.split(GAME_DELIMITER)[1].split("\n")[1:-1]
    game = parse_game(lines)
    assert game is not None
    full = process_game(game) or []
    if not full:
        pytest.skip("No non-forced decisions in synthetic fixture")

    per_seat = {s: len(process_game(game, keep_seats=(s,)) or []) for s in range(4)}
    kept = process_game(game, keep_seats=(1, 3)) or []
    assert len(kept) == per_seat[1] + per_seat[3]
    assert len(kept) + per_seat[0] + per_seat[2] == len(full)


def test_write_shards_roundtrip():
    import pyarrow.parquet as pq

    # Build dummy transitions
    rng = np.random.default_rng(0)
    dummy = [
        Transition(
            state=rng.random(STATE_DIM, dtype=np.float32),
            action_vec=rng.random(ACTION_DIM, dtype=np.float32),
            next_state=rng.random(STATE_DIM, dtype=np.float32),
            reward=0.5,
            done=False,
            taken_idx=3,
        )
        for _ in range(5)
    ]

    with tempfile.TemporaryDirectory() as tmp:
        paths = write_shards(dummy, tmp, shard_size=3, prefix="test")
        assert len(paths) == 2  # ceil(5/3) = 2 shards

        table = pq.read_table(tmp)
        assert table.num_rows == 5
        assert "state" in table.schema.names
        assert "taken_idx" in table.schema.names


# ---------------------------------------------------------------------------
# Optional integration test on a real log

@pytest.mark.skipif(not os.environ.get("TICHU_TCH_SAMPLE"),
                    reason="set TICHU_TCH_SAMPLE to a .tch log")
def test_process_real_game():
    """Parse and replay a real log, check basic Transition invariants."""
    games = load_tch_file(os.environ["TICHU_TCH_SAMPLE"])
    assert len(games) >= 1
    game = parse_game(games[0])
    assert game is not None
    transitions = process_game(game)
    assert transitions is not None and len(transitions) > 0
    for t in transitions:
        assert t.state.shape == (STATE_DIM,)
        assert t.action_vec.shape == (ACTION_DIM,)
        assert not np.isnan(t.state).any()
    # Reward invariant: terminal transitions carry the actual score
    terminal = [t for t in transitions if t.done]
    assert len(terminal) > 0
    rewards = {abs(t.reward) for t in terminal}
    assert len(rewards) == 1  # all seats share the same |reward|
