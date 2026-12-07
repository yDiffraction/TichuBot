"""How much of a Tichu round score is the cards, and how much is the policy.

    python -m tichubot.scripts.deal_variance ppo rule --deals 200 --replicates 4

Every evaluation number in this repo is a round score, and a round score is mostly
*cards*.  ``simulate.duel`` already assumes so: it plays each deal twice with the
teams swapped and quotes the spread of the paired per-deal margins as the error
bar, on the stated grounds that this is "several times tighter than the spread of
the raw round scores".  Nobody has measured by how much.  This script does, and it
separates the two things that make a round score move:

  deal luck    the between-deal variance - which 56 cards fell where.  Fixed for a
               deal, and it is what swapping the seats cancels.
  policy noise the within-deal variance - the policy's own action sampling.  The
               same deal played twice by the same policy does not score the same
               once the heads are sampled rather than argmaxed.

Nothing in ``eval/`` can produce policy noise: every wrapper there is a greedy
argmax, so a replay is byte-identical.  The sides here are therefore built by
``critic_dataset.resolve_policy``, which fields the four heads through
``env.PolicyActor`` - the Gumbel-max play head, Bernoulli tichu/grand, masked
categorical schupf.  That is the distribution PPO actually rolls out under, so the
noise measured is the noise a training run lives with.  ``--greedy`` routes both
sides through the argmax wrappers instead and must then report exactly zero noise,
which is this script's own sanity check.  A side named ``rule`` is a
Python rule and is deterministic whatever the flag says; the header says which
sides were actually stochastic, because with a deterministic B all of the measured
noise is A's.

The design is D deals x R replicates x 2 seatings.  Seating is part of the cell
key, never pooled into it: a deal that favours seats (0,2) favours A in one seating
and B in the other, so pooling the two would book deal luck as noise and drive the
ICC to the floor.

What comes out is the ICC - the share of round-score variance that is the deal -
and then the question that follows from it, which is what to do about it.  Two
things in this repo already claim to do something about it, and both are measured
here against doing nothing:

  duplicating   ``duel``'s seat swap.  Half as many deals for the same compute, in
                exchange for cancelling the luck in the ones it does play.  The
                report weighs that trade, and puts it next to the 1/(1-ICC) the ICC
                predicts if the cancellation were perfect.  The gap between the two
                is the residual - the part of a deal's advantage that survives a
                swap because the two sides do not extract it equally.
  replaying     ``ppo.py --replays K``, whose leave-one-out mean over a deal's
                other plays is ``env.replay_baseline``.  This one is measured twice,
                because it is two different things.  As a way to spend a budget it
                is a straight loss - R rounds on one deal still only see one deal's
                cards, so the deal term gets paid R times - and the design table
                says so.  As a *baseline* it is a control variate on the policy
                gradient, and whether it pays depends entirely on the ICC: the
                deal luck it removes has to beat the noise of estimating it off
                K-1 samples, which is ``K/(K-1)``.  The last block sweeps K.

Deal seeds are contiguous from --seed, exactly as ``duel`` numbers them, so a run
here and a ``python -m tichubot.eval.simulate a b -n D --seed S`` see the same
cards and the paired margins are directly comparable.
"""
from __future__ import annotations

import argparse
import math
import random
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

from tichubot.eval.simulate import (AUX_KINDS, BUILTIN_ACTORS, PARALLEL_ROUNDS,
                                     _play_rounds, resolve_device, score)
from tichubot.scripts.critic_dataset import banner, resolve_policy

# A in seats (0,2), then A in seats (1,3) - the same pair duel swaps between, and
# the same order, so job index arithmetic below matches its `job // 2` idiom.
SEATINGS = ((0, 2), (1, 3))

# Standard errors the rounds-needed table solves for, in points per round.  A
# ppo-vs-rule margin lives in the tens of points, so a 5-point error bar is the
# loosest one that can call a match and 1 point is where a training curve stops
# being noise.
SE_TARGETS = (5.0, 2.0, 1.0)

BOOTSTRAP_DRAWS = 2000


# ------------------------------------------------------------------ the design

def side_policies(actor) -> dict:
    """An ``env``-style actor as the side dict ``simulate._play_rounds`` wants.

    The two halves of the codebase disagree on the actor interface: ``simulate``
    drives one batched callable per decision kind (see ``_side_policies``), while
    ``env.PolicyActor`` / ``BaselineActor`` expose a single ``act(kind, decisions,
    rounds)``.  Binding the kind is the whole adapter.  ``rounds`` is only read
    when a ``PolicyActor`` is recording steps for the critic and ``resolve_policy``
    builds it with ``record=False``, so the zeros are never looked at.
    """
    return {kind: (lambda decisions, k=kind: actor.act(k, decisions,
                                                       [0] * len(decisions)))
            for kind in ("play", "schupf", "tichu", "grand")}


def play_design(sides, seeds, replicates: int, parallel: int) -> dict:
    """Play D x R x 2 rounds and return ``[deal, replicate, seating]`` outcomes.

    Jobs are laid out deal-major, then replicate, then seating, so a job index is
    ``deal * 2R + replicate * 2 + seating`` and the rounds can be scattered back
    into place as they finish - ``_play_rounds`` keeps *parallel* of them in
    flight and yields in completion order, which is neither the order they
    started in nor the order of the job list.
    """
    jobs = [(seed, seats)
            for seed in seeds
            for _ in range(replicates)
            for seats in SEATINGS]
    shape = (len(seeds), replicates, len(SEATINGS))
    margin = np.zeros(shape)
    win = np.zeros(shape)
    a_points = np.zeros(shape)
    b_points = np.zeros(shape)

    pbar = tqdm(total=len(jobs), desc="rounds", unit="round")
    try:
        for job, tichu, finish_order, _stats in _play_rounds(sides, jobs, parallel):
            a_seats = jobs[job][1]
            team02, team13 = score(tichu, finish_order)
            a_pts, b_pts = (team02, team13) if a_seats == (0, 2) else (team13, team02)
            deal, rest = divmod(job, replicates * len(SEATINGS))
            rep, seat = divmod(rest, len(SEATINGS))
            margin[deal, rep, seat] = a_pts - b_pts
            # Ties are common enough in Tichu to matter and a half is the only
            # scoring of them that keeps the two sides' rates summing to one.
            win[deal, rep, seat] = 1.0 if a_pts > b_pts else 0.5 if a_pts == b_pts else 0.0
            a_points[deal, rep, seat] = a_pts
            b_points[deal, rep, seat] = b_pts
            pbar.update(1)
    finally:
        pbar.close()
    return {"margin": margin, "win": win, "a_points": a_points, "b_points": b_points}


# ------------------------------------------------------------------ statistics

def decompose(y: np.ndarray) -> dict:
    """Split ``y[deal, replicate, seating]`` into deal luck and policy noise.

    A one-way random-effects model over cells of ``(deal, seating)``: every cell
    holds *R* replays of one deal from one side, so what varies inside a cell can
    only be the policy and what varies between them is the deal.

        MS_within  = SS_within  / (G(R-1))            -> sigma^2_noise
        MS_between = R * SS_between / (G-1)
        sigma^2_deal = (MS_between - MS_within) / R
        ICC = sigma^2_deal / (sigma^2_deal + sigma^2_noise)

    The deal term is clamped at zero: it is a difference of two mean squares and
    goes slightly negative whenever the true one is near zero and D is small,
    which is a real estimate of "no deal effect" and not an error.

    That deal term is everything about a round the cards decide, and the seating
    swap splits it in two without needing a model at all.  For each deal, averaged
    over replicates,

        luck_d = (y[(0,2)] - y[(1,3)]) / 2    the deal's advantage to seats 0,2
        pair_d = (y[(0,2)] + y[(1,3)]) / 2    the margin *duel* reports

    ``luck`` flips sign with the seats and so cancels outright when a deal is
    played from both sides; ``pair`` survives, because the two sides do not
    extract the same deal equally well and what is left of that is real signal
    about them.  The two are the antisymmetric and symmetric halves of the same
    numbers, so ``luck_var + resid_var`` reconstructs the ANOVA's ``deal`` - which
    is the arithmetic check that neither route is wrong.  Each half is built from
    two noisy rounds averaged over R and so carries ``sigma^2_noise / 2R`` of
    noise on top of what it measures; that is subtracted off first.

    Only ``resid_var`` still costs the duplicated design.  ``luck_var`` is what
    duplication is for.
    """
    n_deals, reps, n_seat = y.shape

    cells = y.transpose(0, 2, 1).reshape(n_deals * n_seat, reps)
    n_cells = cells.shape[0]
    cell_mean = cells.mean(axis=1)
    ms_within = (float(((cells - cell_mean[:, None]) ** 2).sum() / (n_cells * (reps - 1)))
                 if reps > 1 else 0.0)
    ms_between = (float(reps * ((cell_mean - cell_mean.mean()) ** 2).sum() / (n_cells - 1))
                  if n_cells > 1 else 0.0)

    noise = ms_within
    deal = max(0.0, (ms_between - ms_within) / reps)
    total = deal + noise
    row = {
        "mean": float(y.mean()),
        "round_sd": float(y.std(ddof=1)) if y.size > 1 else float("nan"),
        "noise": noise,
        "deal": deal,
        "icc": deal / total if total > 0 else float("nan"),
    }

    first, second = y[..., 0], y[..., 1]
    luck = ((first - second) / 2.0).mean(axis=1)
    pair = ((first + second) / 2.0).mean(axis=1)
    # Noise surviving a half-sum of two rounds averaged over R replicates.
    carried = noise / (2.0 * reps)
    spread = (lambda v: float(v.var(ddof=1))) if n_deals > 1 else (lambda v: float("nan"))
    row["luck_var"] = max(0.0, spread(luck) - carried)
    row["resid_var"] = max(0.0, spread(pair) - carried)
    row["luck_mean"] = float(luck.mean())
    row["pair_mean"] = float(pair.mean())
    row["pair_stderr"] = (float(pair.std(ddof=1) / math.sqrt(n_deals))
                          if n_deals > 1 else float("nan"))

    # Variance per *round* of each design's estimator, which is what makes them
    # comparable at a fixed compute budget of N rounds.
    #
    #   naive       N fresh deals, one round each.  A round carries the lot.
    #   duplicated  N/2 deals x 2 seatings.  A pair has variance resid + noise/2
    #               and there are N/2 of them: Var(mean) = (2*resid + noise) / N.
    #   replayed    N/R deals x R replays of each.  A deal's mean has variance
    #               deal + noise/R over N/R deals: Var(mean) = (R*deal + noise)/N.
    #               Note the R on the deal term - replaying buys nothing new about
    #               the cards, so it is *worse* than naive for estimating a mean.
    #   both        N/2R deals x 2 seatings x R replays: (2R*resid + noise) / N.
    row["var_naive"] = deal + noise
    row["var_dup"] = 2.0 * row["resid_var"] + noise
    row["var_replay"] = reps * deal + noise
    row["var_both"] = 2.0 * reps * row["resid_var"] + noise
    row["reduction"] = (row["var_naive"] / row["var_dup"]
                        if row["var_dup"] > 0 else float("inf"))
    # What the reduction would be if the swap cancelled the deal outright.
    row["reduction_icc"] = (row["var_naive"] / noise if noise > 0 else float("inf"))
    return row


def replay_centred(y: np.ndarray, replays: int) -> np.ndarray:
    """Each round minus the mean of its cell's *other* replays.

    ``env.replay_baseline``'s estimator, which is what ``ppo.py`` subtracts from
    the terminal reward under ``--replays K``: the leave-one-out mean of a deal's
    other plays is an unbiased guess at what the deal was worth, and taking it out
    cannot bias the gradient because a round's own return is the one excluded.

    Applied per ``(deal, seating)`` cell rather than per deal, which is the one
    place this has to differ from ``env.replay_baseline``.  That function groups a
    deal's rounds by seed and centres each seat against them, which is right for
    PPO because a rollout holds the seating fixed; here the same seed is also
    played with the sides swapped, and those rounds are not replays of each other
    - a different policy is sitting in the seat.

    Algebraically this is ``(K/(K-1)) * (y - cell mean)``, so the deal term goes
    entirely and what is left is the noise inflated by ``K/(K-1)`` - the price of
    estimating the baseline from K-1 samples.  It is measured rather than asserted
    because whether that trade is a win depends on the ICC, and at a low one the
    inflation costs more than the deal luck it removes.
    """
    cells = y[:, :replays, :]
    others = cells.sum(axis=1, keepdims=True) - cells
    return cells - others / (replays - 1)


def bootstrap(y: np.ndarray, draws: int, seed: int) -> dict:
    """Resample *deals* with replacement; every statistic in one pass.

    The deal is the unit of randomness - replicates of one deal are not
    independent of each other - so the resample is over the first axis and takes
    each deal's whole block of ``R x 2`` rounds with it.  Percentile intervals
    rather than an F-based exact one because scipy is not a dependency here.
    """
    if draws <= 0 or y.shape[0] < 2:
        return {}
    rng = np.random.default_rng(seed)
    n_deals = y.shape[0]
    out: dict[str, list] = defaultdict(list)
    for _ in range(draws):
        for key, value in decompose(y[rng.integers(0, n_deals, n_deals)]).items():
            out[key].append(value)
    return {key: np.asarray(values) for key, values in out.items()}


def interval(samples: dict, key: str, fmt: str = ".3f") -> str:
    """A 95% percentile interval as ``[lo, hi]``, or blank if there is none."""
    values = samples.get(key)
    if values is None:
        return ""
    finite = values[np.isfinite(values)]
    if len(finite) < 2:
        return ""
    lo, hi = np.percentile(finite, (2.5, 97.5))
    return f"[{lo:{fmt}}, {hi:{fmt}}]"


# --------------------------------------------------------------------- report

def _sd(variance: float) -> float:
    return math.sqrt(variance) if variance > 0 else 0.0


def _in(unit: str) -> str:
    """A unit suffix, or nothing at all - the win rate does not have one."""
    return f" {unit}" if unit else ""


def _times(factor: float) -> str:
    """A reduction factor.  It is infinite when there is no noise to leave behind."""
    return "unbounded" if not math.isfinite(factor) else f"{factor:.2f}x"


def components_block(row: dict, samples: dict, unit: str) -> list[str]:
    """The variance split, plus the swap-only estimate of the same thing."""
    total = row["deal"] + row["noise"]
    share = (lambda v: v / total if total > 0 else float("nan"))
    return [
        f"  mean per round     {row['mean']:+9.3f}"
        f"   sd {row['round_sd']:.3f}{_in(unit)}",
        f"  {'variance':<17}{'value':>11}{'sd':>10}{'share':>9}   95% ci",
        f"    deal (cards)   {row['deal']:11.2f}{_sd(row['deal']):10.2f}"
        f"{share(row['deal']):9.3f}   {interval(samples, 'deal', '.1f')}",
        f"    policy noise   {row['noise']:11.2f}{_sd(row['noise']):10.2f}"
        f"{share(row['noise']):9.3f}   {interval(samples, 'noise', '.1f')}",
        f"    ICC{'':<23}{row['icc']:19.3f}   {interval(samples, 'icc')}",
        "",
        "  the seat swap splits that deal variance in two",
        f"    luck           {row['luck_var']:11.2f}{_sd(row['luck_var']):10.2f}"
        f"{'':>9}   cancels when a deal is played from both sides",
        f"    residual       {row['resid_var']:11.2f}{_sd(row['resid_var']):10.2f}"
        f"{'':>9}   does not: the sides do not milk a deal equally",
        f"    sum            {row['luck_var'] + row['resid_var']:11.2f}"
        f"{'':>19}   vs {row['deal']:.2f} from the anova above",
    ]


def designs_block(row: dict, samples: dict, unit: str, replays: int) -> list[str]:
    """The four ways to spend a fixed budget of rounds on the same question."""
    lines = [
        "",
        "  spending a fixed budget of rounds, four ways",
        f"    duplicated cuts variance {_times(row['reduction'])}"
        f"   {interval(samples, 'reduction', '.2f')}"
        f"   (a perfect swap would give {_times(row['reduction_icc'])})",
        f"    paired margin        {row['pair_mean']:+.3f}"
        f" +- {row['pair_stderr']:.3f}{_in(unit)}   (what duel reports)",
        f"    deal luck seen       {row['luck_mean']:+.3f}{_in(unit)} to seats "
        f"(0,2)   - the half the swap removes",
        "",
        f"    {'design':<20}{'var/round':>12}" + "".join(
            f"{f'se {t:g}':>9}" for t in SE_TARGETS),
    ]
    for label, key in (("naive", "var_naive"),
                       ("duplicated", "var_dup"),
                       (f"replayed x{replays}", "var_replay"),
                       ("both", "var_both")):
        need = "".join(
            f"{int(math.ceil(row[key] / t ** 2)) if row[key] > 0 else 0:>9}"
            for t in SE_TARGETS)
        lines.append(f"      {label:<18}{row[key]:>12.2f}{need}")
    lines += [
        f"    (rounds needed, not deals, for a standard error of that many"
        f"{_in(unit)}.",
        "     duplicated and both already count every seating and replay they use)",
        "     replaying loses: R rounds on one deal still see one deal's cards,",
        "     so the deal term is paid R times over.  It is not a way to spend a",
        "     budget - it is a way to get a baseline, which is the next block.",
    ]
    return lines


def replay_block(y: np.ndarray, row: dict, unit: str, replays: int) -> list[str]:
    """The leave-one-out replay baseline, swept over how many replays feed it.

    Not an estimator of the mean - it is the control variate ``ppo.py`` subtracts
    from the terminal reward, so what it changes is the spread of what the policy
    gradient sees.  Against no baseline at all, which is the isolated comparison;
    a real run also has a critic underneath it.
    """
    raw = row["var_naive"]
    lines = [
        "",
        "  replays as a baseline, not as a budget (env.replay_baseline)",
        f"    {'replays':<10}{'centred var':>13}{'vs raw':>10}{'predicted':>12}",
    ]
    for k in range(2, replays + 1):
        centred = float(replay_centred(y, k).var(ddof=1))
        # noise * k/(k-1): the deal term goes, the noise is inflated by having to
        # estimate the baseline off k-1 samples.
        inflated = row["noise"] * k / (k - 1)
        predicted = raw / inflated if inflated > 0 else float("inf")
        lines.append(f"      {k:<8}{centred:>13.2f}"
                     f"{_times(raw / centred if centred > 0 else float('inf')):>10}"
                     f"{_times(predicted):>12}")
    lines += [
        f"    (raw is {raw:.2f}{_in(unit)}^2, the same round with no baseline.",
        "     Above 1.00x the baseline is worth having; below it, estimating the",
        "     baseline off k-1 replays costs more noise than the deal luck it",
        "     removes, which is what a low ICC does to this trade)",
    ]
    return lines


def report(name: str, unit: str, y: np.ndarray, row: dict, samples: dict,
           designs: bool) -> list[str]:
    lines = ["", f"{name}"]
    lines += components_block(row, samples, unit)
    if designs:
        lines += designs_block(row, samples, unit, y.shape[1])
        lines += replay_block(y, row, unit, y.shape[1])
    return lines


def write_csv(path: str, seeds: list[int], outcomes: dict) -> None:
    """Every round as a row, for anyone who wants a different cut of this."""
    import csv

    margin = outcomes["margin"]
    n_deals, reps, n_seat = margin.shape
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "deal", "seed", "replicate", "seating", "a_seats",
            "a_points", "b_points", "margin", "win"))
        writer.writeheader()
        for deal in range(n_deals):
            for rep in range(reps):
                for seat in range(n_seat):
                    writer.writerow({
                        "deal": deal, "seed": seeds[deal], "replicate": rep,
                        "seating": seat,
                        "a_seats": "".join(str(p) for p in SEATINGS[seat]),
                        "a_points": int(outcomes["a_points"][deal, rep, seat]),
                        "b_points": int(outcomes["b_points"][deal, rep, seat]),
                        "margin": int(margin[deal, rep, seat]),
                        "win": outcomes["win"][deal, rep, seat],
                    })


# ----------------------------------------------------------------------- entry

def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a", nargs="?", default="ppo",
                   help="side A (default ppo): a built-in actor "
                        f"({', '.join(sorted(BUILTIN_ACTORS))}), a run, a registry "
                        "name, or a checkpoint stem or path.  Anything but a "
                        "built-in is sampled, which is where the noise comes from")
    p.add_argument("b", nargs="?", default="rule", help="side B (default rule)")
    for kind in AUX_KINDS:
        for side in ("a", "b"):
            p.add_argument(f"--{kind}-{side}", default="", metavar="SPEC",
                           help=f"override side {side.upper()}'s {kind} head "
                                f"(default: whatever that side's run carries)")

    design = p.add_argument_group("design")
    design.add_argument("--deals", type=int, default=200,
                        help="distinct deals (default 200).  Each is played "
                             "--replicates times from each of the two seatings, so "
                             "the round count is 2 * deals * replicates")
    design.add_argument("--replicates", type=int, default=4,
                        help="replays of one deal from one seating (default 4).  "
                             "This is the only thing that separates policy noise "
                             "from deal luck, so it has to be at least 2; more "
                             "sharpens the noise term and not the deal term")
    design.add_argument("--seed", type=int, default=0,
                        help="deal seeds run from here, as duel numbers them, so "
                             "the same --seed and --deals sees the same cards")

    run = p.add_argument_group("run")
    run.add_argument("--device", default="auto", metavar="DEV",
                     help="where the heads run (default auto: the accelerator when "
                          "the box has one, else cpu)")
    run.add_argument("--parallel", type=int, default=PARALLEL_ROUNDS, metavar="K",
                     help=f"rounds kept in flight, which is how wide the batched "
                          f"forwards get (default {PARALLEL_ROUNDS})")
    run.add_argument("--call-threshold", type=float, default=0.5, metavar="P",
                     help="probability a caller head has to clear to announce; "
                          "only read under --greedy, since a sampled caller draws "
                          "from its Bernoulli instead")
    run.add_argument("--greedy", action="store_true",
                     help="argmax both sides instead of sampling them.  The "
                          "control arm: policy noise must then come out at exactly "
                          "zero and the ICC at 1.000")

    out = p.add_argument_group("output")
    out.add_argument("--bootstrap", type=int, default=BOOTSTRAP_DRAWS, metavar="B",
                     help=f"deal-level bootstrap draws behind the intervals "
                          f"(default {BOOTSTRAP_DRAWS}); 0 skips them")
    out.add_argument("--csv", default="", metavar="PATH",
                     help="also write one row per round here")
    args = p.parse_args()

    if args.replicates < 2:
        raise SystemExit("--replicates must be at least 2: with one replay per "
                         "deal and seating there is nothing to tell policy noise "
                         "apart from deal luck")
    if args.deals < 2:
        raise SystemExit("--deals must be at least 2")
    if not 0.0 < args.call_threshold < 1.0:
        p.error("--call-threshold must be strictly between 0 and 1")

    device = resolve_device(args.device)
    # One seed for the whole run.  _play_rounds is sequential and its job order is
    # fixed, so this pins the sampling too, even though an individual replicate is
    # not separately addressable.
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    specs = {}
    actors = {}
    for side, spec in (("a", args.a), ("b", args.b)):
        overrides = {kind: getattr(args, f"{kind}_{side}") for kind in AUX_KINDS}
        actors[side], specs[side] = resolve_policy(
            spec, overrides, args.greedy, args.call_threshold, device)

    stochastic = [side for side in ("a", "b")
                  if specs[side] and not args.greedy]
    print(f"device: {device}")
    print(banner(args.a, specs["a"], args.greedy, "side A"))
    print(banner(args.b, specs["b"], args.greedy, "side B"))
    if not stochastic:
        print("!! neither side is stochastic - every replicate will be identical "
              "and the ICC will come out at 1.000 by construction")
    elif len(stochastic) == 1:
        print(f"!! only side {stochastic[0].upper()} is stochastic; the measured "
              f"noise is that side's alone")

    seeds = [args.seed + i for i in range(args.deals)]
    sides = {True: side_policies(actors["a"]), False: side_policies(actors["b"])}
    rounds = 2 * args.deals * args.replicates
    print(f"\n{rounds} rounds: {args.deals} deals x {args.replicates} replicates "
          f"x 2 seatings")
    outcomes = play_design(sides, seeds, args.replicates, args.parallel)

    lines = []
    for key, name, unit, designs in (
        ("margin", "margin per round (side A minus side B)", "pts", True),
        ("win", "round win rate for side A (a tie counts a half)", "", False),
    ):
        y = outcomes[key]
        lines += report(name, unit, y, decompose(y),
                        bootstrap(y, args.bootstrap, args.seed), designs)
    print("\n".join(lines))

    if args.csv:
        write_csv(args.csv, seeds, outcomes)
        print(f"\nper-round records -> {args.csv}")


if __name__ == "__main__":
    main()
