"""On-device greedy duel of two param sets: every deal from both seatings.

Rows are deal-major (row ``2j`` and ``2j+1`` are deal ``j``, with *a* in seats
0/2 and then 1/3), so each device holds whole pairs. Callers cut at 0.5
(greedy binary = logit > 0), as ``ppo.agent_from``.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from tichubot_jax import parallel as PL
from tichubot_jax.env import rollout as R
from tichubot_jax.game import engine as E

EVAL_SEED = 1_000_003
NO_RECORDS = R.WaveConfig(record_seats=())


def duel_program(mesh):
    """``f(actor, seeds, side_of, key) -> per-round arrays`` for :func:`report`."""
    wave = PL.rollout_program(mesh, NO_RECORDS)

    @jax.jit
    def outcome(w):
        st = w.state
        return {"score": E.score(st), "double": E.double_victory(st),
                "first": E.seat_out(st, 0), "tichu": st.tichu_calls, "grand": st.grand_calls}

    return lambda actor, seeds, side, key: outcome(wave(actor, seeds, side, key))


def deals(n_devices: int, games: int, cap: int, seed: int = EVAL_SEED):
    """``(seeds [2D], side_of [2D, 4], rows)``: waves of *rows* rounds, at most
    *cap* per device; D (>= *games*) fills the last wave."""
    per = max(min(cap - cap % 2, 2 * math.ceil(games / n_devices)), 2)
    rows = n_devices * per
    d = math.ceil(2 * games / rows) * rows // 2
    seeds = np.repeat((seed + np.arange(d)) % 2**31, 2).astype(np.int32)
    side = np.tile(np.array([[0, 1, 0, 1], [1, 0, 1, 0]], np.int32), (d, 1))
    return seeds, side, rows


def summarise(out: dict, labels=("now", "start")) -> dict:
    """``simulate.duel``'s result dict from the per-round arrays (*a* = side 0)."""
    out = jax.device_get(out)
    score = np.asarray(out["score"], np.int64)
    a_first = np.arange(score.shape[0]) % 2 == 0           # a in seats 0/2
    a_pts = np.where(a_first, score[:, 0], score[:, 1])
    b_pts = np.where(a_first, score[:, 1], score[:, 0])
    margins = (a_pts - b_pts).reshape(-1, 2).sum(1) / 2
    a, b = labels
    rounds = len(a_pts)
    team_a = np.where(a_first[:, None], np.arange(4) % 2 == 0, np.arange(4) % 2 == 1)
    dbl = np.asarray(out["double"])
    first_team_a = np.asarray(out["first"]) % 2 == np.where(a_first, 0, 1)
    calls = lambda k, team: float((np.asarray(out[k]) & team).sum() / rounds)
    return {
        "rounds": rounds, "labels": labels,
        "points_per_round": {a: a_pts.mean(), b: b_pts.mean()},
        "margin": float(margins.mean()),
        "margin_stderr": float(margins.std(ddof=1) / math.sqrt(len(margins))),
        "wins": int((a_pts > b_pts).sum()), "losses": int((a_pts < b_pts).sum()),
        "ties": int((a_pts == b_pts).sum()),
        "double_victories": {a: int((dbl & first_team_a).sum()),
                             b: int((dbl & ~first_team_a).sum())},
        "calls": {a: {"tichu": calls("tichu", team_a), "grand": calls("grand", team_a)},
                  b: {"tichu": calls("tichu", ~team_a), "grand": calls("grand", ~team_a)}},
    }


def report(r: dict) -> str:
    a, b = r["labels"]
    pts = r["points_per_round"]
    se = max(r["margin_stderr"], 1e-9)
    return "\n".join([
        f"{r['rounds']} rounds ({r['rounds'] // 2} deals, each played from both sides)",
        f"  points/round   {a} {pts[a]:7.1f}   {b} {pts[b]:7.1f}",
        f"  margin         {r['margin']:+7.1f} +- {r['margin_stderr']:.1f}"
        f"  ({r['margin'] / se:+.1f} s.e.)",
        f"  {a} record     {r['wins']}W / {r['losses']}L / {r['ties']}T",
        f"  double wins    {a} {r['double_victories'][a]}   {b} {r['double_victories'][b]}",
        f"  calls/round    {a} tichu {r['calls'][a]['tichu']:.2f} grand {r['calls'][a]['grand']:.2f}"
        f"   {b} tichu {r['calls'][b]['tichu']:.2f} grand {r['calls'][b]['grand']:.2f}",
    ])
