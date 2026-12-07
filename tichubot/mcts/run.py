"""Run the belief and the search once, on a position taken out of a real round.

Nothing imports this.  It exists so the two halves can be looked at end to end
without a harness::

    python -m tichubot.mcts.run --seed 3 --seat 0 --stop 2

A round is played with the loaded heads in all four seats, stopped at one of
the observer's decisions, and handed to the search as a
:class:`~tichubot.mcts.log.Observation` -- exactly what a bot at a real table
would build out of what it was shown.  Because the round is played here, the
true deal is known, so the script can also report where the truth ended up in
the belief's ranking, which is the one diagnostic that says whether the
likelihood is doing anything at all.
"""
from __future__ import annotations

import argparse
import time

import torch

from tichubot import checkpoints
from tichubot.eval.simulate import resolve_device
from tichubot.mcts.agent import load_critic, load_heads
from tichubot.mcts.belief import believe, weigh
from tichubot.mcts.determinize import hands_of, sample_hands
from tichubot.mcts.log import watch_round
from tichubot.mcts.search import C_PUCT, Search
from tichubot.rl.models.model_type import DEFAULT_BUNDLE


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--heads", default="ppo",
                    help=checkpoints.help_text("the run whose heads to load"))
    ap.add_argument("--seed", type=int, default=3, help="which round to play")
    ap.add_argument("--seat", type=int, default=0, help="who is searching")
    ap.add_argument("--stop", type=int, default=2,
                    help="which of that seat's play decisions to stop at")
    ap.add_argument("--samples", type=int, default=2048,
                    help="hypothesised deals to draw")
    ap.add_argument("--keep", type=int, default=128,
                    help="how many of them the search runs on")
    ap.add_argument("--simulations", type=int, default=256,
                    help="simulations per hypothesis")
    ap.add_argument("--sims-per-wave", type=int, default=16,
                    help="how many of those share one batched wave")
    ap.add_argument("--c-puct", type=float, default=C_PUCT)
    ap.add_argument("--truncate-min-steps", type=int, default=0,
                    help="plies a simulation must descend before the perfect-"
                         "information critic may cut it short; 0 is off")
    ap.add_argument("--truncate-min-deviation", type=float, default=0.0,
                    help="and how far the critic's value at the leaf must have "
                         "moved from its value at the root before it does")
    ap.add_argument("--critic", default="",
                    help="which run the critic comes from; the heads' run by "
                         "default")
    ap.add_argument("--model", default=DEFAULT_BUNDLE,
                    help="which architecture bundle the heads are")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--rng", type=int, default=0)
    args = ap.parse_args(argv)

    device = resolve_device(args.device)
    torch.manual_seed(args.rng)
    heads = load_heads(args.heads, device, args.model)

    obs, decision = watch_round(args.seed, heads, args.seat, stop=args.stop)
    if obs is None:
        raise SystemExit(
            f"round {args.seed} never gave seat {args.seat} a "
            f"{args.stop}-th play decision")
    print(f"round {args.seed}, seat {args.seat}, {len(obs.log)} plies played")
    print(f"  hand      {' '.join(obs.hand)}")
    print(f"  opponents {obs.hand_sizes} cards, {len(obs.unseen())} unseen")

    # The truth is known here and only here, so say where the belief put it.
    generator = torch.Generator(device=device).manual_seed(args.rng)
    hyp = sample_hands(obs, args.samples, generator=generator, device=device)
    hyp.hands[0] = hands_of(decision.tichu, device)
    start = time.time()
    full = weigh(obs, hyp, heads, device=device)
    possible = int(full.possible.sum())
    rank = int((full.logl > full.logl[0]).sum())
    print(f"belief: {possible}/{len(hyp)} deals possible, "
          f"{full.scored} plies scored, {time.time() - start:.1f}s")
    print(f"  the true deal ranks {rank + 1} of {possible} "
          f"(logl {float(full.logl[0]):.2f})")

    belief = believe(obs, heads, n_samples=args.samples, n_keep=args.keep,
                     generator=generator, device=device)
    critic = (load_critic(args.critic or args.heads, device, args.model)
              if args.truncate_min_steps else None)
    engine = Search(obs, belief, heads, c_puct=args.c_puct, critic=critic,
                    truncate_min_steps=args.truncate_min_steps,
                    truncate_min_deviation=args.truncate_min_deviation,
                    sims_per_wave=min(args.sims_per_wave, args.simulations))
    waves = -(-args.simulations // engine.sims_per_wave)
    start = time.time()
    result = engine.run(waves)
    print(f"search: {result.simulations} simulations x {len(belief)} "
          f"hypotheses in {waves} waves, {time.time() - start:.1f}s"
          + (f", {result.truncated:.0%} cut short" if critic else ""))
    print(result.table())


if __name__ == "__main__":
    main()
