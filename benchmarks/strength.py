"""Round robin of the released models (plus the rule baseline), written to results/.

    python -m tichubot.weights --all
    python benchmarks/strength.py --games 2000

Every deal is played twice with the seats swapped, and every pairing sees the
same deals.  Writes ``results/strength.md`` and ``results/strength.csv``.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

from tichubot.scripts.tournament import build_agent, play_tournament

MODELS = ["ppo_r4_2800", "ppo_r4_2000", "ppo_r5_3600", "ppo_r4_1000",
          "ppo_r7_000", "ppo_r6_000", "ppo_r1_1250", "bc", "rule"]
OUT = Path(__file__).resolve().parent / "results"


def elo(labels, results, iters=2000):
    """Bradley-Terry ratings from round wins (ties count half), on the Elo scale, mean 1500."""
    n = len(labels)
    wins = [[0.0] * n for _ in range(n)]
    for (i, j), r in results.items():
        wins[i][j] = r["wins"] + r["ties"] / 2
        wins[j][i] = r["losses"] + r["ties"] / 2
    p = [1.0] * n
    for _ in range(iters):
        new = []
        for i in range(n):
            w = sum(wins[i])
            d = sum((wins[i][j] + wins[j][i]) / (p[i] + p[j]) for j in range(n) if j != i)
            new.append(w / d if d else p[i])
        g = math.exp(sum(math.log(x) for x in new) / n)
        p = [x / g for x in new]
    return [1500 + 400 * math.log10(x) for x in p]


def call_rates(results, labels):
    """Per model: tichu / grand calls per round and the share of them made."""
    acc = defaultdict(lambda: defaultdict(float))
    for (i, j), r in results.items():
        for k in (i, j):
            d = r["diagnostics"][labels[k]]
            for key in ("tichu_call", "tichu_made", "grand_call", "grand_made"):
                acc[k][key] += d.get(key, 0)
            acc[k]["rounds"] += r["rounds"]
    return acc


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--games", type=int, default=2000, help="deals per pairing")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--parallel", type=int, default=512)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    built = [build_agent(m, args.device) for m in MODELS]
    agents, labels = [b[0] for b in built], [b[1] for b in built]
    start = time.time()
    res = play_tournament(agents, labels, args.games, args.seed, args.parallel,
                          on_pairing=lambda i, j, r: print(
                              f"{labels[i]} vs {labels[j]}: {r['margin']:+.1f}", flush=True))
    minutes = (time.time() - start) / 60
    ratings = elo(labels, res["results"])
    calls = call_rates(res["results"], labels)

    order = sorted(range(len(labels)), key=lambda i: -res["avg"][i])
    OUT.mkdir(exist_ok=True)
    with open(OUT / "strength.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "opponent", "margin_per_round", "stderr", "wins", "losses", "ties"])
        for (i, j), r in res["results"].items():
            w.writerow([labels[i], labels[j], f"{r['margin']:.2f}", f"{r['margin_stderr']:.2f}",
                        r["wins"], r["losses"], r["ties"]])

    lines = [
        "# Playing strength of the released models",
        "",
        f"Round robin, {args.games} deals per pairing, each dealt twice with the seats swapped "
        f"({2 * args.games} rounds), the same deals for every pairing (seed {args.seed}). "
        f"Greedy play, call threshold 0.5. {minutes:.0f} min on `{args.device}`, "
        f"Python {sys.version.split()[0]}.",
        "",
        "## Standings",
        "",
        "Elo: Bradley-Terry fit to round wins (ties count half), mean 1500. "
        "Margin: points per round minus the opponent's, averaged over all opponents.",
        "",
        "| # | model | Elo | margin/round | round W-L-T | tichu calls/round (made) | grand calls/round (made) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for rank, i in enumerate(order, 1):
        t, c = res["tally"][i], calls[i]
        tc = c["tichu_call"] / c["rounds"]
        tm = c["tichu_made"] / c["tichu_call"] if c["tichu_call"] else float("nan")
        gc = c["grand_call"] / c["rounds"]
        gm = c["grand_made"] / c["grand_call"] if c["grand_call"] else float("nan")
        lines.append(
            f"| {rank} | {labels[i]} | {ratings[i]:.0f} | {res['avg'][i]:+.1f} ± {res['avg_stderr'][i]:.1f} "
            f"| {t['wins']}-{t['losses']}-{t['ties']} | {tc:.3f} ({tm:.0%}) | {gc:.3f} ({gm:.0%}) |")
    lines += ["", "## Margin per round, row minus column (± standard error)", "",
              "| | " + " | ".join(labels[j] for j in order) + " |",
              "|---|" + "---:|" * len(order)]
    for i in order:
        cells = ["–" if i == j else f"{res['margin'][i][j]:+.1f} ± {res['stderr'][i][j]:.1f}"
                 for j in order]
        lines.append(f"| **{labels[i]}** | " + " | ".join(cells) + " |")
    (OUT / "strength.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
