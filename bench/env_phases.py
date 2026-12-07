"""Environment-only cost benchmark for Tichu self-play.

Measures where wall-clock goes in one self-play round, with no neural network in
the loop.  The phases are exactly the work a self-play worker has to do per
decision regardless of how fast the GPU is:

    get_moves        engine legal-move generation (Tichu.get_moves)
    canonicalize     enumerate_legal_actions minus get_moves: CanonicalAction
                     construction, Mahjong-wish expansion, dedup, sort
    get_state        245-dim state vector
    vectorize        90-dim action vector per candidate + np.stack
    engine_apply     Tichu.play / player_pass / next_player
    setup            shuffle, deal, Tichu(), schupfen
    scoring          Tichu.done() + point count
    residual         driver bookkeeping not attributed above

Run:  /usr/bin/python3 bench_env.py phases|profile|scale|micro
"""
from __future__ import annotations

import cProfile
import io
import pstats
import random
import sys
import time
from collections import Counter

import numpy as np

from tichubot.actions.encode import canonical_to_vector
from tichubot.actions.enumerate import enumerate_legal_actions
from tichubot.eval.rule_actor import rule_actor
from tichubot.game.cards import CARD_ORDER, ORDER, card_rank
from tichubot.game.engine import Tichu
from tichubot.game.state import get_state
from tichubot.eval.simulate import CARD_POINTS, STEP_CAP

perf = time.perf_counter


# --------------------------------------------------------------- instrumented
# get_moves is called from inside enumerate_legal_actions, so it is timed by
# wrapping the method rather than from the driver.
_gm_time = 0.0
_gm_calls = 0
_orig_get_moves = Tichu.get_moves


def _timed_get_moves(self, trick, player):
    global _gm_time, _gm_calls
    t0 = perf()
    r = _orig_get_moves(self, trick, player)
    _gm_time += perf() - t0
    _gm_calls += 1
    return r


Tichu.get_moves = _timed_get_moves


class Acc:
    """Phase accumulators + decision statistics for a benchmark run."""

    def __init__(self):
        self.t = Counter()
        self.n = Counter()
        self.cands: list[int] = []
        self.rounds = 0
        self.steps = 0
        self.decisions = 0
        self.capped = 0


def play_round_instrumented(acc: Acc, seed: int, policy: str, vectorize: bool,
                            skip_forced: bool = False):
    """simulate.play_round, with per-phase timers and a pluggable policy.

    policy: "rule"   -> rule_actor's decision rule (weak, plays lowest)
            "random" -> uniform over legal actions
    vectorize: also build the state vector and the [T,90] candidate matrix, i.e.
            what a neural-net actor must produce before it can call the model.
    """
    rng = random.Random(seed ^ 0x5EED)

    t0 = perf()
    deck = CARD_ORDER[:]
    random.Random(seed).shuffle(deck)
    hands = [deck[i * 14 : (i + 1) * 14] for i in range(4)]
    t = Tichu()
    t.assign_cards([h[:] for h in hands])
    t.schupfen([h[:3] for h in hands])
    t.turn = 0
    acc.t["setup"] += perf() - t0

    finish_order: list[int] = []
    pending_dragon: int | None = None
    steps = 0

    def collect(player):
        nonlocal pending_dragon
        t.player_pass(player, pending_dragon)
        if not t.trick:
            pending_dragon = None

    while len(finish_order) < 3 and steps < STEP_CAP:
        steps += 1
        player = t.turn

        if t.finish[player]:
            t0 = perf()
            t.next_player(False, player)
            acc.t["engine_apply"] += perf() - t0
            continue

        if t.trick and player == t.trick_owner:
            t0 = perf()
            collect(player)
            acc.t["engine_apply"] += perf() - t0
            continue

        # ---- enumerate (get_moves is timed inside the wrapper) ----
        t0 = perf()
        actions = enumerate_legal_actions(t, player)
        acc.t["enumerate_total"] += perf() - t0
        acc.decisions += 1
        acc.cands.append(len(actions))

        # ---- observation encoding (only a NN actor needs this) ----
        if vectorize and not (skip_forced and len(actions) == 1):
            t0 = perf()
            state = get_state(t, player)
            acc.t["get_state"] += perf() - t0

            t0 = perf()
            cand = np.stack([canonical_to_vector(a) for a in actions])
            acc.t["vectorize"] += perf() - t0
            acc.n["cand_rows"] += cand.shape[0]

        # ---- policy ----
        t0 = perf()
        if policy == "random":
            action = actions[rng.randrange(len(actions))]
        else:
            action = _rule_choice(t, player, actions)
        acc.t["policy"] += perf() - t0

        # ---- apply ----
        t0 = perf()
        if action.combo_type == 0:
            collect(player)
            acc.t["engine_apply"] += perf() - t0
            continue

        move = [CARD_ORDER[i] for i in action.cards]
        wish = ORDER[action.mahjong_wish] if action.mahjong_wish >= 0 else ""
        pending_dragon = (player + 1) % 4 if move == ["Dr"] else None
        t.play(player, move, wish)
        acc.t["engine_apply"] += perf() - t0

        for seat in range(4):
            if t.finish[seat] and seat not in finish_order:
                finish_order.append(seat)
        if len(finish_order) == 2 and finish_order[0] % 2 == finish_order[1] % 2:
            break

    if steps >= STEP_CAP:
        acc.capped += 1

    t0 = perf()
    t.done()
    pts = [sum(CARD_POINTS.get(card_rank(c), 0) for c in pile) for pile in t.won_tricks]
    _ = (pts[0] + pts[2], pts[1] + pts[3])
    acc.t["scoring"] += perf() - t0

    acc.rounds += 1
    acc.steps += steps


# NOTE: `policy` for "rule" re-runs enumerate_legal_actions inside rule_actor.
# That double-counts enumeration into the policy bucket, so the rule numbers use
# a cheap re-implementation of the same decision instead.
def _rule_choice(t, player, actions):
    from tichubot.actions.canonical import PASS_ACTION
    from tichubot.eval.rule_actor import _teammate_holds_the_trick

    if _teammate_holds_the_trick(t, player) and PASS_ACTION in actions:
        return PASS_ACTION
    return next((a for a in actions if a.combo_type != 0), PASS_ACTION)


def run(rounds: int, policy: str, vectorize: bool, seed0: int = 0,
        skip_forced: bool = False) -> tuple[Acc, float]:
    global _gm_time, _gm_calls
    _gm_time = 0.0
    _gm_calls = 0
    acc = Acc()
    # warm up import/JIT-ish caches
    play_round_instrumented(Acc(), 99991, policy, vectorize, skip_forced)
    _gm_time = 0.0
    _gm_calls = 0
    wall0 = perf()
    for i in range(rounds):
        play_round_instrumented(acc, seed0 + i, policy, vectorize, skip_forced)
    wall = perf() - wall0
    acc.t["get_moves"] = _gm_time
    acc.n["get_moves_calls"] = _gm_calls
    acc.t["canonicalize"] = acc.t["enumerate_total"] - _gm_time
    return acc, wall


def report(name: str, acc: Acc, wall: float):
    order = ["setup", "get_moves", "canonicalize", "get_state", "vectorize",
             "policy", "engine_apply", "scoring"]
    accounted = sum(acc.t[k] for k in order)
    residual = wall - accounted

    print(f"\n=== {name} ===")
    print(f"rounds {acc.rounds}   wall {wall:.3f}s   "
          f"{acc.rounds / wall:8.1f} rounds/s   "
          f"{acc.decisions / wall:9.0f} decisions/s")
    print(f"steps/round {acc.steps / acc.rounds:.1f}   "
          f"decisions/round {acc.decisions / acc.rounds:.1f}   "
          f"legal actions/decision  mean {np.mean(acc.cands):.1f}  "
          f"median {np.median(acc.cands):.0f}  p95 {np.percentile(acc.cands, 95):.0f}  "
          f"max {max(acc.cands)}")
    if acc.capped:
        print(f"  !! {acc.capped} rounds hit the {STEP_CAP}-step cap")
    print(f"{'phase':<16}{'total s':>10}{'% wall':>9}{'us/round':>11}{'us/decision':>13}")
    for k in order:
        v = acc.t[k]
        if v == 0.0:
            continue
        print(f"{k:<16}{v:>10.3f}{100 * v / wall:>8.1f}%"
              f"{1e6 * v / acc.rounds:>11.1f}{1e6 * v / acc.decisions:>13.2f}")
    print(f"{'residual':<16}{residual:>10.3f}{100 * residual / wall:>8.1f}%"
          f"{1e6 * residual / acc.rounds:>11.1f}{1e6 * residual / acc.decisions:>13.2f}")
    print(f"{'TOTAL':<16}{wall:>10.3f}{100.0:>8.1f}%"
          f"{1e6 * wall / acc.rounds:>11.1f}{1e6 * wall / acc.decisions:>13.2f}")
    if acc.n["cand_rows"]:
        print(f"candidate rows built: {acc.n['cand_rows']:,}  "
              f"({acc.n['cand_rows'] / acc.rounds:.0f}/round, "
              f"{1e9 * acc.t['vectorize'] / acc.n['cand_rows']:.0f} ns/row)")


def cmd_phases(rounds: int):
    for skip in (False, True):
        tag = f"policy=random  vectorize=on  forced-move-skip={'ON' if skip else 'off'}"
        acc, wall = run(rounds, "random", True, skip_forced=skip)
        report(tag, acc, wall)


def cmd_profile(rounds: int):
    pr = cProfile.Profile()
    pr.enable()
    for i in range(rounds):
        play_round_instrumented(Acc(), i, "random", True)
    pr.disable()
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(28)
    print(s.getvalue())


def cmd_micro():
    """Isolate the sub-costs inside one decision on a realistic mid-game state."""
    import timeit

    for label, ncards in (("14 cards (start)", 14), ("9 cards (mid)", 9), ("5 cards (late)", 5)):
        deck = CARD_ORDER[:]
        random.Random(7).shuffle(deck)
        t = Tichu()
        t.assign_cards([deck[i * 14 : (i + 1) * 14][:ncards] for i in range(4)])
        t.schupfs = [[deck[0], deck[1], deck[2]] for _ in range(4)]
        reps = 300
        gm = timeit.timeit(lambda: _orig_get_moves(t, [], 0), number=reps) / reps
        en = timeit.timeit(lambda: enumerate_legal_actions(t, 0), number=reps) / reps
        st = timeit.timeit(lambda: get_state(t, 0), number=reps) / reps
        acts = enumerate_legal_actions(t, 0)
        ve = timeit.timeit(
            lambda: np.stack([canonical_to_vector(a) for a in acts]), number=reps
        ) / reps
        print(f"\n{label}  (leading, {len(acts)} legal actions)")
        print(f"  get_moves       {gm*1e6:8.1f} us")
        print(f"  enumerate_total {en*1e6:8.1f} us   (canonicalize {(en-gm)*1e6:.1f} us)")
        print(f"  get_state       {st*1e6:8.1f} us")
        print(f"  vectorize all   {ve*1e6:8.1f} us   ({ve/len(acts)*1e9:.0f} ns/action)")


def _scale_worker(args):
    n, seed0 = args
    acc = Acc()
    t0 = perf()
    for i in range(n):
        play_round_instrumented(acc, seed0 + i, "random", True)
    return acc.rounds, perf() - t0


def cmd_scale(rounds: int):
    import multiprocessing as mp

    print("\n=== multiprocess scaling (policy=random, vectorize=on) ===")
    for nproc in (1, 2, 4, 8):
        per = max(1, rounds // nproc)
        t0 = perf()
        with mp.Pool(nproc) as pool:
            res = pool.map(_scale_worker, [(per, 100000 * k) for k in range(nproc)])
        wall = perf() - t0
        total = sum(r for r, _ in res)
        print(f"  {nproc} proc  {total:5d} rounds  {wall:6.2f}s  "
              f"{total / wall:8.1f} rounds/s  "
              f"({total / wall / nproc:6.1f} per proc)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "phases"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    {"phases": cmd_phases, "profile": cmd_profile, "scale": cmd_scale}.get(
        cmd, lambda _n: cmd_micro()
    )(n)
