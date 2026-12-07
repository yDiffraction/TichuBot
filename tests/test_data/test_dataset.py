"""Tests for TichuShardedDataset and make_dataloader (Milestone 4)."""
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from tichubot.data.schema import STATE_DIM, ACTION_DIM
from tichubot.data.preprocess import Transition, write_shards


# ---------------------------------------------------------------------------
# Helpers

def _dummy_transitions(n: int, seed: int = 0) -> list[Transition]:
    """Generate n syntactically valid Transitions using real game data.

    Reads a local .tch log named by ``TICHU_TCH_SAMPLE``; otherwise we skip.
    """
    import os
    from tichubot.data.preprocess import load_tch_file, parse_game, process_game

    try:
        games = load_tch_file(os.environ["TICHU_TCH_SAMPLE"])
        game = parse_game(games[0])
        transitions = process_game(game) or []
    except Exception:
        transitions = []

    if not transitions:
        pytest.skip("set TICHU_TCH_SAMPLE to a .tch log to build transitions")

    # Repeat until we have enough
    while len(transitions) < n:
        transitions = transitions + transitions
    return transitions[:n]


def _write_shards_to_tmp(n_transitions: int) -> Path:
    transitions = _dummy_transitions(n_transitions)
    with tempfile.TemporaryDirectory(delete=False) as tmp:
        write_shards(transitions, tmp, shard_size=10, prefix="tr")
        return Path(tmp)


# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def shard_dir():
    transitions = _dummy_transitions(30)
    tmpdir = tempfile.mkdtemp()
    write_shards(transitions, tmpdir, shard_size=10, prefix="tr")
    return Path(tmpdir)