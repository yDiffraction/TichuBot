"""Shared fixtures for the MCTS suite: small heads and a position to search.

No mocks.  Every position here is one the environment actually played, stopped
at a decision the observer was really asked -- which is the only kind of
position a belief can be built for, since the whole thing rests on the log
being a log of something.
"""
import os

import torch

from tichubot.env import env
from tichubot.mcts.log import watch_round
from tichubot.rl.models.model_type import TINY_BUNDLE

#: How many rounds the differential tests sweep.  The suite is sized to run in
#: seconds; soak it with the env var, exactly as the driver suites are soaked.
ROUNDS = int(os.environ.get("TICHU_MCTS_ROUNDS", "4"))
SAMPLES = int(os.environ.get("TICHU_MCTS_SAMPLES", "48"))

KINDS = ("play", "tichu", "grand", "schupf")


def small_heads(seed: int = 0) -> env.Heads:
    """The real architectures, narrowed so a round costs a moment.

    Random weights are right for a differential test: what is under test is the
    replay and the search, not the play, and an untrained net spreads its mass
    over moves a trained one would never reach for -- which is what gets the
    awkward branches visited at all.
    """
    torch.manual_seed(seed)
    return env.Heads(**{kind: TINY_BUNDLE[kind].build() for kind in KINDS})


def a_position(seed: int, heads, seat: int = 0, stop: int = 1,
               greedy: bool = True):
    """A real mid-round position for *seat*, or ``(None, None)`` if it never came.

    Rounds are short and a seat may simply never get a third decision, so
    callers sweep seeds and skip the misses rather than hunting for a seed that
    always works -- which would make the sweep a test of that one seed.

    *greedy* False samples instead, which some tests need: an argmax over the
    near-flat logits of an untrained net is very nearly a constant, and one of
    the things it is constant about is opening with the Mahjong -- the wish
    expansion gives a Mahjong lead fifteen of the candidate slots, so it wins
    the tie almost every round and no position ever has one outstanding.
    """
    return watch_round(seed, heads, seat, stop=stop, greedy=greedy)


def positions(heads, rounds: int = ROUNDS, seat: int = 0, stop: int = 1,
              greedy: bool = True):
    """Every position :func:`a_position` finds over the first *rounds* seeds."""
    for seed in range(rounds):
        obs, decision = a_position(seed, heads, seat, stop, greedy)
        if obs is not None:
            yield seed, obs, decision
