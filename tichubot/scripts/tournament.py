"""Score several policies against each other - every pair, one table.

    python -m tichubot.scripts.tournament bc ppo rule -n 200
    python -m tichubot.scripts.tournament ppo_200 ppo_400 ppo_600 rule -n 500
    python -m tichubot.scripts.tournament --list     # what is available on disk

Each argument names a side exactly the way ``eval.simulate`` does - a built-in
actor (``rule``), a name from ``checkpoints/models.py``, a run
(``ppo`` for its latest snapshot), or any checkpoint filename, stem or path -
and brings its own schupf/tichu/grand heads with it (``simulate.aux_specs``).
Every unordered pair then plays a ``simulate.duel``: *--games* deals, each dealt
twice with the teams swapped, so no pairing is decided by the cards.

The same deal seeds are used for every pairing, so the whole tournament sees one
set of cards and the cross table is read down a column as well as across a row.
That also means the per-model averages are correlated across opponents - the
``+-`` on a standings row treats the pairings as independent, which is the usual
optimistic assumption, so read it as a floor on the error bar rather than the
error bar itself.

Models are loaded once and played in every pairing they appear in, which is the
reason this is a script and not a shell loop over ``eval.simulate``.
"""
from __future__ import annotations

import argparse
import itertools
import math
from collections import Counter

from tichubot import checkpoints
from tichubot.eval.simulate import (
    ACCELERATORS, AUX_KINDS, BUILTIN_ACTORS, BUILTIN_CALLERS, BUILTIN_SCHUPFERS,
    PARALLEL_ROUNDS, PROBE_ROWS, Agent, aux_specs, checkpoint_listing, duel,
    resolve_actor, resolve_caller, resolve_device, resolve_schupf)


# ------------------------------------------------------------------- loading

def build_agent(spec: str, device: str = "cpu", call_threshold: float = 0.5,
                probe_rows: int = 0) -> tuple[Agent, str, dict]:
    """One entrant's :class:`~tichubot.eval.simulate.Agent`, label and specs.

    ``simulate.build_side`` without the argparse namespace: it reads the three
    non-play overrides off ``args`` keyed by a side letter (``--schupf-a``), and
    a round robin has entrants rather than an A and a B.  Everything else is the
    same call sequence - the play policy first, then the schupf/tichu/grand heads
    that come with it.
    """
    play, label = resolve_actor(spec, device, probe_rows)
    picked = aux_specs(spec)
    schupf, _ = resolve_schupf(picked["schupf"], device)
    tichu, _ = resolve_caller(picked["tichu"], False, call_threshold, device)
    grand, _ = resolve_caller(picked["grand"], True, call_threshold, device)
    return (Agent(play=play, schupf=schupf, tichu=tichu, grand=grand),
            label, {"play": label} | picked)


def disambiguate(labels: list[str], specs: list[str]) -> list[str]:
    """Distinct column names: ``duel`` keys its tallies by label.

    Two specs can resolve to one label - ``ppo`` and ``ppo_400`` are the same run
    when 400 is the newest snapshot - so a collision falls back to the spec as
    typed, and a collision that survives that gets a prime.
    """
    counts = Counter(labels)
    used: set[str] = set()
    out = []
    for label, spec in zip(labels, specs):
        name = label if counts[label] == 1 else f"{label}[{spec}]"
        while name in used:
            name += "'"
        used.add(name)
        out.append(name)
    return out


# ----------------------------------------------------------- the round robin

def _new_tally() -> dict:
    return {"points": 0.0, "opp_points": 0.0, "wins": 0, "losses": 0, "ties": 0,
            "doubles": 0, "pairings": 0, "match_w": 0, "match_l": 0, "match_d": 0}


def play_tournament(agents, labels, games: int, seed: int, parallel: int,
                    on_pairing=None) -> dict:
    """Every unordered pair, one :func:`~tichubot.eval.simulate.duel` each.

    *on_pairing* is called with ``(i, j, result)`` as each match finishes, which
    is what makes the run printable while it is still going.  The returned
    ``margin`` / ``stderr`` matrices are antisymmetric: ``margin[i][j]`` is i's
    points per round minus j's, so ``margin[j][i]`` is its negation.
    """
    n = len(labels)
    margin = [[0.0] * n for _ in range(n)]
    stderr = [[float("nan")] * n for _ in range(n)]
    tally = [_new_tally() for _ in range(n)]
    results = {}

    for i, j in itertools.combinations(range(n), 2):
        result = duel(agents[i], agents[j], n_games=games, seed=seed,
                      labels=(labels[i], labels[j]), parallel=parallel)
        results[(i, j)] = result
        margin[i][j], margin[j][i] = result["margin"], -result["margin"]
        stderr[i][j] = stderr[j][i] = result["margin_stderr"]

        pts, doubles = result["points_per_round"], result["double_victories"]
        for me, opp, wins, losses in ((i, j, result["wins"], result["losses"]),
                                      (j, i, result["losses"], result["wins"])):
            tally[me]["points"] += pts[labels[me]]
            tally[me]["opp_points"] += pts[labels[opp]]
            tally[me]["wins"] += wins
            tally[me]["losses"] += losses
            tally[me]["ties"] += result["ties"]
            tally[me]["doubles"] += doubles[labels[me]]
            tally[me]["pairings"] += 1

        winner = i if result["margin"] > 0 else j if result["margin"] < 0 else None
        if winner is None:
            tally[i]["match_d"] += 1
            tally[j]["match_d"] += 1
        else:
            tally[winner]["match_w"] += 1
            tally[i + j - winner]["match_l"] += 1
        if on_pairing is not None:
            on_pairing(i, j, result)

    # The headline number per entrant: its mean margin over the opponents it met.
    # Every pairing is the same number of rounds, so this is an unweighted mean,
    # and the pairings are pooled as if independent (see the module docstring).
    avg = [sum(margin[i][j] for j in range(n) if j != i) / (n - 1)
           for i in range(n)]
    avg_se = [math.sqrt(sum(stderr[i][j] ** 2 for j in range(n) if j != i)) / (n - 1)
              for i in range(n)]
    return {"labels": labels, "margin": margin, "stderr": stderr, "tally": tally,
            "avg": avg, "avg_stderr": avg_se, "results": results,
            "rounds": 2 * games}


# ------------------------------------------------------------------ the table

def pairing_line(a: str, b: str, result: dict, width: int) -> str:
    """One finished match, in the shape ``simulate.report``'s headline has."""
    se = result["margin_stderr"]
    record = f"{result['wins']}W/{result['losses']}L/{result['ties']}T"
    return (f"  {a:<{width}} vs {b:<{width}} {result['margin']:>+7.1f} +-{se:>5.1f}"
            f"  ({result['margin'] / max(se, 1e-9):>+5.1f} s.e.)   {record}")


def cross_table(res: dict) -> list[str]:
    """The full matrix: the row's margin per round against every column."""
    labels = res["labels"]
    name_w = max(len(label) for label in labels) + 2
    col_w = max(9, max(len(label) for label in labels) + 2)
    lines = [
        "margin per round, row minus column",
        "  " + " " * name_w + "".join(f"{label:>{col_w}}" for label in labels)
        + f"{'avg':>{col_w}}",
    ]
    for i, label in enumerate(labels):
        cells = "".join(f"{'-':>{col_w}}" if i == j
                        else f"{res['margin'][i][j]:>+{col_w}.1f}"
                        for j in range(len(labels)))
        lines.append(f"  {label:<{name_w}}{cells}{res['avg'][i]:>+{col_w}.1f}")
    return lines


def standings_table(res: dict) -> list[str]:
    """Entrants by mean margin, with what that margin was made of."""
    labels, tally = res["labels"], res["tally"]
    order = sorted(range(len(labels)), key=lambda i: res["avg"][i], reverse=True)
    name_w = max(len(label) for label in labels) + 2
    lines = [
        "standings",
        f"  {'#':<3}{'model':<{name_w}}{'margin/round':>16}{'pts/round':>11}"
        f"{'opp':>8}{'2x wins':>9}{'rounds W-L-T':>20}{'matches':>10}",
    ]
    for rank, i in enumerate(order, 1):
        t = tally[i]
        rounds = t["pairings"] * res["rounds"]
        record = f"{t['wins']}-{t['losses']}-{t['ties']}"
        matches = f"{t['match_w']}-{t['match_l']}-{t['match_d']}"
        lines.append(
            f"  {rank:<3}{labels[i]:<{name_w}}"
            f"{res['avg'][i]:>+10.1f} +-{res['avg_stderr'][i]:>4.1f}"
            f"{t['points'] / t['pairings']:>11.1f}"
            f"{t['opp_points'] / t['pairings']:>8.1f}"
            f"{t['doubles'] / rounds:>9.3f}"
            f"{record:>20}{matches:>10}")
    lines.append("  (margin averaged over opponents; pts/round is the team's own "
                 "score, opp the other team's)")
    lines.append("  (2x wins: double victories per round; a match is a pairing, "
                 "won on the sign of the margin)")
    return lines


# -------------------------------------------------------------- command line

def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", metavar="MODEL",
                        help="two or more entrants: a built-in actor "
                             f"({', '.join(sorted(BUILTIN_ACTORS))}), a name from "
                             f"checkpoints/{checkpoints.REGISTRY_FILE}, a run, or "
                             f"any checkpoint filename, stem or path")
    parser.add_argument("-n", "--games", type=int, default=50,
                        help="deals per pairing; each is played twice, once from "
                             "either side (default 50)")
    parser.add_argument("--seed", type=int, default=42,
                        help="first deal seed, shared by every pairing")
    parser.add_argument("--call-threshold", type=float, default=0.5, metavar="P",
                        help="probability a caller head has to clear to announce "
                             "(default 0.5)")
    parser.add_argument("--device", default="cpu", metavar="DEV",
                        help=f"where the models run (default cpu; auto picks "
                             f"{' or '.join(ACCELERATORS)} when the box has one)")
    parser.add_argument("--probe-rows", type=int, default=0, metavar="N",
                        help=f"penultimate activations pooled per model side for "
                             f"the srank (default 0, off; simulate's own default "
                             f"is {PROBE_ROWS}).  Nothing here reports them - it "
                             f"is here so a run can be costed like a probed one")
    parser.add_argument("--parallel", type=int, default=PARALLEL_ROUNDS,
                        metavar="K",
                        help=f"rounds kept in flight at once, which is how wide "
                             f"the batched model calls get (default "
                             f"{PARALLEL_ROUNDS})")
    parser.add_argument("--list", action="store_true",
                        help="print the available actors and checkpoints, and exit")
    args = parser.parse_args()

    if args.list:
        print(f"built-in actors:    {', '.join(sorted(BUILTIN_ACTORS))}")
        print(f"built-in schupfers: {', '.join(sorted(BUILTIN_SCHUPFERS))}")
        print(f"built-in callers:   {', '.join(sorted(BUILTIN_CALLERS))} "
              f"(neither announces)\n")
        print(checkpoints.table())
        print()
        print(checkpoint_listing())
        return

    if len(args.models) < 2:
        parser.error("name at least two models to play a tournament")
    if not 0.0 < args.call_threshold < 1.0:
        parser.error("--call-threshold must be strictly between 0 and 1")

    device = resolve_device(args.device)
    try:
        built = [build_agent(spec, args.device, args.call_threshold,
                             args.probe_rows) for spec in args.models]
    except ValueError as err:  # a name in neither table: a usage error, not a crash
        parser.error(str(err))
    agents = [agent for agent, _, _ in built]
    labels = disambiguate([label for _, label, _ in built], args.models)

    pairings = len(labels) * (len(labels) - 1) // 2
    print(f"device: {device}")
    for label, (_, _, specs) in zip(labels, built):
        print(f"  {label}: " + "  ".join(f"{kind} {specs[kind]}"
                                         for kind in ("play",) + AUX_KINDS))
    print(f"\n{pairings} pairings x {2 * args.games} rounds "
          f"({args.games} deals, each played from both sides, seed {args.seed})")

    width = max(len(label) for label in labels)
    done = [0]

    def announce(i, j, result):
        done[0] += 1
        print(f"{pairing_line(labels[i], labels[j], result, width)}"
              f"   [{done[0]}/{pairings}]", flush=True)

    print()
    res = play_tournament(agents, labels, args.games, args.seed, args.parallel,
                          on_pairing=announce)
    print()
    print("\n".join(cross_table(res)))
    print()
    print("\n".join(standings_table(res)))


if __name__ == "__main__":
    main()
