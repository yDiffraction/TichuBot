"""Self-play collection spread over worker processes.

Collection is ~83% of a PPO iteration, and the four forward passes are only a
quarter of *that* — the rest is ``enumerate_legal_actions``, ``get_state`` and
``get_perfect_information_state``, which are pure single-threaded Python and do
not care what device the tensors live on.  So the lever is cores, not the GPU:
one process saturates one core no matter how fast the card is.

Each worker holds its own copy of the four heads and plays whole rounds with CPU
inference on a single torch thread.  That is not the handicap it looks like — a
rollout tick batches ~24 states, which is small enough that the GPU spends more
time launching kernels than running them, and there is one GPU to share between
all the workers anyway.  The GPU keeps the part it is actually good at: the
1024-row minibatches of the PPO update, back in the parent process.

What crosses the process boundary each iteration is the learner's state_dicts
out (~7 MB per worker) and the recorded steps back (~77 MB for 512 rounds).  The
outcomes ride along at 839 bytes per round, which is why they are shipped whole
rather than reduced to a score.

This module holds the worker halves rather than ``ppo.py`` so that they pickle
by qualified name: ``python -m tichubot.rl.ppo.ppo`` makes that module
``__main__``, and spawn-based Windows workers would otherwise have to re-execute
it to resolve the reference.
"""
from __future__ import annotations

import os

import torch

from tichubot.rl.models.model_type import load_state_dict_strict
from tichubot.env.env import PolicyActor, rollout

# Per-process state, built once by the initialiser and reused by every task.
_W: dict = {}


def worker_count(requested: int) -> int:
    """``-1`` -> one worker per core bar two, left for the parent and the OS."""
    return max(1, (os.cpu_count() or 4) - 2) if requested < 0 else requested


def init_worker(opponent_spec: str, fmt: str | None = None) -> None:
    # Imported here, not at module scope: ppo.py imports this module, so a
    # top-level import back into it would be a cycle.  This runs in the child.
    from tichubot.rl.ppo.ppo import build_heads, resolve_opponent

    # One thread per worker.  The forwards are far too small to split, and with
    # one worker per core the threads would only contend with each other.
    torch.set_num_threads(1)

    _W["learner"] = build_heads()
    _W["snapshot"] = build_heads()
    for heads in (_W["learner"], _W["snapshot"]):
        for module in heads.modules().values():
            module.eval().requires_grad_(False)
    # 'rule' or a checkpoint stem never changes over a run, so the
    # worker builds it once instead of being sent it every iteration.  An empty
    # spec means the opponent is the learner's own snapshot, which does change.
    # The run's output format, by name: a worker encodes its own chunk before
    # anything crosses back, so what is pickled stays the flat arrays it always
    # was rather than one position object per decision.
    _W["fmt"] = fmt
    _W["opponent"] = resolve_opponent(opponent_spec, fmt=fmt)


def _load(heads, state_dicts: dict):
    """The parent's weights into this worker's own networks, strictly.

    Strictly because the two sides build independently — the worker calls
    ``build_heads()`` at startup and the parent ships tensors — so a bundle
    mismatch between them is a real possibility and used to be absorbed:
    ``load_state_dict`` would convert a bfloat16 tensor into a float32 parameter
    without a word, and the worker would then play a policy the learner never
    had.
    """
    for kind, sd in state_dicts.items():
        load_state_dict_strict(heads.modules()[kind], sd,
                               source=f"the learner's {kind} head")
    return heads


def run_chunk(task):
    """One contiguous block of rounds -> (steps, outcomes)."""
    seeds, round_offset, parallel, learner_sd, snapshot_sd = task

    fmt = _W["fmt"]
    learner = PolicyActor(_load(_W["learner"], learner_sd), "cpu", fmt=fmt)
    opponent = _W["opponent"]
    if snapshot_sd is not None:
        opponent = PolicyActor(_load(_W["snapshot"], snapshot_sd), "cpu",
                               record=False, fmt=fmt)

    outcomes: dict[int, tuple] = {}
    done = 0
    while done < len(seeds):
        wave = seeds[done : done + parallel]
        _, finished = rollout(learner, wave, opponent,
                              round_offset=round_offset + done)
        outcomes.update(finished)
        done += len(wave)
    return learner.steps, outcomes


# ---------------------------------------------------------------- the parent

def _cpu_state_dicts(heads) -> dict:
    return {kind: {k: v.detach().cpu() for k, v in module.state_dict().items()}
            for kind, module in heads.modules().items()}


def collect(pool, workers, heads, seeds, parallel, snapshot=None):
    """Play *seeds* across the pool and merge the results.

    The seeds are cut into one contiguous chunk per worker, and a chunk's round
    indices are its offset plus its position — so no two workers can number the
    same episode, which is what ``advantages`` groups on.

    *snapshot* is a frozen ``Heads``; what crosses the boundary is its
    state_dicts, so the worker's own copy of the architecture is what plays.
    """
    learner_sd = _cpu_state_dicts(heads)
    snapshot_sd = None if snapshot is None else _cpu_state_dicts(snapshot)

    # ponytail: one chunk per worker, so the weights are shipped once each.  The
    # tail is whatever the slowest chunk of ~n/workers rounds costs; split finer
    # if round lengths ever spread enough for that to show.
    n = len(seeds)
    bounds = [n * i // workers for i in range(workers + 1)]
    tasks = [(seeds[bounds[i] : bounds[i + 1]], bounds[i], parallel,
              learner_sd, snapshot_sd)
             for i in range(workers) if bounds[i + 1] > bounds[i]]

    steps: list = []
    outcomes: dict[int, tuple] = {}
    for chunk_steps, chunk_outcomes in pool.map(run_chunk, tasks):
        steps.extend(chunk_steps)
        outcomes.update(chunk_outcomes)
    return steps, outcomes
