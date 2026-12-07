"""Search on top of the policy: a belief over the hidden hands, then MCTS.

Two halves, and the seam between them is a batch of whole deals.

:mod:`~tichubot.mcts.determinize` says which deals the observation allows and
draws from them; :mod:`~tichubot.mcts.belief` replays the round under each one
and weighs it by how likely the policy makes the history the other seats
actually played; :mod:`~tichubot.mcts.search` runs a determinized PUCT tree per
surviving deal and merges their roots under those weights.

What goes in is a :class:`~tichubot.mcts.log.Observation`: the position one
seat can see, in the trace format both PPO environments record, plus every ply
of the round so far.  ``round_generator``'s ``log`` hook produces one; so does a
table.

:mod:`~tichubot.mcts.agent` is the one place it meets the rest of the
repo: it wraps a search as a ``simulate.Agent``, which is what makes it
dueable.  Nothing imports that either -- ``simulate`` reaches for it only
when a side is named ``mcts:<run>``.
"""
from tichubot.mcts.agent import (MctsActor, SearchConfig, load_heads,
                                  mcts_agent)
from tichubot.mcts.belief import (Belief, believe, heads_device, top_k,
                                   weigh, weigh_python)
from tichubot.mcts.determinize import Hypotheses, constraints, sample_hands
from tichubot.mcts.log import (GameLog, Observation, Ply, observe,
                                unseen_count, watch_round)
from tichubot.mcts.search import Result, RootAction, Search, search

__all__ = [
    "Observation", "Ply", "GameLog", "observe", "watch_round",
    "unseen_count",
    "Hypotheses", "constraints", "sample_hands",
    "Belief", "believe", "weigh", "weigh_python", "top_k", "heads_device",
    "Search", "Result", "RootAction", "search",
    "MctsActor", "SearchConfig", "mcts_agent", "load_heads",
]
