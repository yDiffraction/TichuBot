"""Self-play throughput of the three environments, written to results/throughput.md.

    python -m tichubot.weights ppo_r7_000
    python benchmarks/throughput.py --rounds 2048

Greedy self-play of the same policy (``ppo_r7_000``, the v2_big network) through
the Python engine (``eval.simulate.duel``, networks batched across rounds), the
torch tensor env (``env.tensor_env.rollout``) on every torch device present, and
the JAX env (``tichubot_jax.env.rollout.run_wave``) if JAX is installed.  Each is
run twice and the second run is timed, so compilation and warm-up are excluded.
"""
from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import numpy as np
import torch

from tichubot import checkpoints
from tichubot.env.tensor_env import HeadActor, rollout
from tichubot.eval.simulate import duel
from tichubot.mcts.agent import load_heads
from tichubot.scripts.tournament import build_agent

RUN = "ppo_r7_000"
OUT = Path(__file__).resolve().parent / "results"


def timed(fn):
    fn()
    t = time.perf_counter()
    fn()
    return time.perf_counter() - t


def python_engine(rounds, parallel):
    agent = build_agent(RUN, "cpu")[0]
    return timed(lambda: duel(agent, agent, n_games=rounds // 2, seed=1, labels=("a", "b"),
                              parallel=parallel))


def tensor_env(rounds, device):
    heads = load_heads(RUN, torch.device(device), model="v2_big")
    actor = HeadActor(heads, greedy=True)
    seeds = list(range(rounds))

    def go():
        with torch.no_grad():
            rollout(actor, seeds, device=device, record=False)
        if device == "xpu":
            torch.xpu.synchronize()
        elif device.startswith("cuda"):
            torch.cuda.synchronize()
    return timed(go)


def jax_env(rounds):
    import jax
    import jax.numpy as jnp
    from tichubot_jax.env import rollout as R
    from tichubot_jax.game import state as S
    from tichubot_jax.models.convert import load_stem

    params = jax.tree.map(jnp.asarray, load_stem(checkpoints.checkpoint_dir() / RUN, "v2_big"))
    stack = jax.tree.map(lambda a: jnp.stack([a, a]),
                         {k: params[k] for k in ("play", "tichu", "grand", "schupf")})
    b = rounds
    actor = R.PolicyActor(stack, cd=jnp.float32, greedy=True,
                          ladder=(max(b // 4, 1), b, 4 * b, max(48 * b, 16384)))
    seeds = np.arange(b, dtype=np.int32)
    side = np.tile(np.array([0, 1, 0, 1], np.int32), (b, 1))
    wave = jax.jit(R.run_wave, static_argnames="cfg")
    dealt = S.deal_hands(seeds)
    return timed(lambda: jax.block_until_ready(
        wave(actor, dealt, seeds, side, jax.random.key(0), R.WaveConfig())))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", type=int, default=2048)
    ap.add_argument("--parallel", type=int, default=512,
                    help="rounds the Python engine keeps in flight")
    args = ap.parse_args()

    rows = [("Python engine, batched nets", "cpu", python_engine(args.rounds, args.parallel))]
    devices = ["cpu"] + (["xpu"] if torch.xpu.is_available() else []) \
        + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        rows.append(("torch tensor env", dev, tensor_env(args.rounds, dev)))
    try:
        import jax
        rows.append(("JAX env", ", ".join(sorted({d.platform for d in jax.devices()})),
                     jax_env(args.rounds)))
    except ImportError:
        pass

    cpu = platform.processor() or platform.machine()
    lines = ["# Self-play throughput", "",
             f"{args.rounds} rounds of greedy self-play with `{RUN}` (v2_big), second of two runs "
             f"timed. Host: {cpu}, {torch.get_num_threads()} torch threads, torch {torch.__version__}.", "",
             "| environment | device | seconds | rounds/s |", "|---|---|---:|---:|"]
    for name, dev, secs in rows:
        lines.append(f"| {name} | {dev} | {secs:.1f} | {args.rounds / secs:.0f} |")
    OUT.mkdir(exist_ok=True)
    (OUT / "throughput.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
