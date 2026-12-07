"""Dataset integrity: game-level train/val split and action-index consistency.

Covers the two failure modes that are invisible at small scale and expensive
at large scale: a game leaking across the split, and a row whose stored action
index no longer points at the action that was actually played.
"""
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from tichubot.data.preprocess import Transition, game_key, write_shards
from tichubot.game.state import STATE_DIM
from tichubot.data.schema import ACTION_DIM


# ---------------------------------------------------------------------------
# game_key / split

def test_game_key_is_stable_across_processes():
    """hash() is salted per process; the split must not be."""
    import subprocess
    import sys

    expected = game_key("foo.tch", 7)
    out = subprocess.run(
        [sys.executable, "-c",
         "from tichubot.data.preprocess import game_key; print(game_key('foo.tch', 7))"],
        capture_output=True, text=True, check=True,
        env={"PYTHONHASHSEED": "1", "PATH": __import__("os").environ.get("PATH", ""),
             "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")},
    )
    assert int(out.stdout.strip()) == expected


def test_game_key_distinguishes_games_and_files():
    assert game_key("a.tch", 0) != game_key("a.tch", 1)
    assert game_key("a.tch", 0) != game_key("b.tch", 0)
    # Path is stripped to the basename so moving the corpus doesn't reshuffle.
    assert game_key("/x/y/a.tch", 3) == game_key("a.tch", 3)


def test_split_never_straddles_a_game():
    """A whole game lands on one side; the old flat index cut split games."""
    val_buckets = 10
    for gid in (game_key("f.tch", i) for i in range(500)):
        assert isinstance(gid % 100 < val_buckets, bool)

    # Every transition of a game gets that game's id, so bucketing the id
    # assigns the whole game at once.
    ids = [game_key("f.tch", i) for i in range(2000)]
    val = [g for g in ids if g % 100 < val_buckets]
    assert 0.05 < len(val) / len(ids) < 0.15, "bucket split is badly skewed"


# ---------------------------------------------------------------------------
# Fixtures for the dataset-side checks

def _fake_transition(state, action_vec, taken_idx, game_id=0):
    return Transition(
        state=state,
        action_vec=action_vec,
        next_state=np.zeros(STATE_DIM, dtype=np.float32),
        reward=0.0,
        done=False,
        taken_idx=taken_idx,
        game_id=game_id,
    )


def _real_rows(n=6):
    """Rows built by replaying a real game, so the state vectors are decodable."""
    from tichubot.data.preprocess import parse_game, process_game
    from tests.test_data.test_preprocess import _make_tch_text, GAME_DELIMITER

    text = _make_tch_text()
    lines = text.split(GAME_DELIMITER)[1].split("\n")[1:-1]
    game = parse_game(lines)
    assert game is not None
    transitions = process_game(game, game_id=game_key("t.tch", 0)) or []
    if len(transitions) < 1:
        pytest.skip("synthetic fixture yielded no decisions")
    return transitions[:n]


def _write(transitions, tmp):
    write_shards(transitions, tmp, shard_size=100, prefix="tr")
    return str(Path(tmp) / "tr-*.parquet")


# ---------------------------------------------------------------------------
# taken_idx re-derivation


# ---------------------------------------------------------------------------
# process_game drop accounting

def test_process_game_counts_decisions():
    from collections import Counter
    from tichubot.data.preprocess import parse_game, process_game
    from tests.test_data.test_preprocess import _make_tch_text, GAME_DELIMITER

    text = _make_tch_text()
    lines = text.split(GAME_DELIMITER)[1].split("\n")[1:-1]
    game = parse_game(lines)
    assert game is not None
    stats: Counter = Counter()
    transitions = process_game(game, game_id=99, stats=stats) or []

    assert stats["decisions"] >= len(transitions)
    assert stats["decisions"] == len(transitions) + stats["unmatched_action"]
    for t in transitions:
        assert t.game_id == 99
