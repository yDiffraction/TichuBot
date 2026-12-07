"""One iteration from ``ppo_r7_000`` on CPU, for comparison with the TPU table
(docs/jax_design.md section 0) and to size the play minibatch candidate cap ``C``.

    python -m tichubot_jax.ppo.golden --rounds 256 [--record tichubot_jax/golden_r7.json]

``fingerprint`` is the parity check for a new backend: greedy fp32 rounds from
r7, whose scores and recorded decisions must match the CPU's exactly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from tichubot_jax.env import rollout as R
from tichubot_jax.game import engine as E
from tichubot_jax.game import state as S
from tichubot_jax.models.convert import load_stem
from tichubot_jax.ppo import update as U

STEM = Path(__file__).resolve().parents[2] / "checkpoints" / "ppo_r7_000"
RECORD = Path(__file__).resolve().parents[1] / "golden_r7.json"
HEADS = ("play", "tichu", "grand", "schupf")


def _digest(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    return h.hexdigest()[:16]


def fingerprint(rounds: int = 2048, seed: int = 0, stem=STEM) -> dict:
    """Greedy fp32 rounds from r7 vs itself: scores and digests of every record."""
    params = jax.tree.map(jnp.asarray, load_stem(stem, "v2_big"))
    stack = jax.tree.map(lambda a: jnp.stack([a, a]), {k: params[k] for k in HEADS})
    b = rounds
    actor = R.PolicyActor(stack, cd=jnp.float32, greedy=True,
                          ladder=(max(b // 4, 1), b, 4 * b, max(48 * b, 16384)))
    seeds = np.random.default_rng(seed).integers(0, 2**31, size=b).astype(np.int32)
    side = np.tile(np.array([0, 1, 0, 1], np.int32), (b, 1))
    w = jax.jit(R.run_wave, static_argnames="cfg")(
        actor, S.deal_hands(seeds), seeds, side, jax.random.key(seed), R.WaveConfig())
    ro = jax.device_get(w.rollout)
    return {"rounds": b, "seed": seed,
            "scores": np.asarray(E.score(w.state)).tolist(),
            "records": int((ro.kind >= 0).sum()), "dropped": int(ro.bad.sum()),
            "decisions": _digest(ro.kind, ro.taken, ro.schupf, ro.n_steps),
            "candidates": _digest(ro.cand_len, ro.cand),
            "positions": _digest(*jax.tree.leaves(ro.pos)),
            "logp_sum": float(np.where(ro.kind >= 0, ro.logp, 0).sum())}


def run(rounds: int = 256, seed: int = 0, stem=STEM, verbose: bool = False) -> dict:
    t0 = time.time()
    params = jax.tree.map(jnp.asarray, load_stem(stem, "v2_big"))
    stack = jax.tree.map(lambda a: jnp.stack([a, a]), {k: params[k] for k in HEADS})
    b = rounds
    actor = R.PolicyActor(stack, cd=jnp.bfloat16,
                          ladder=(max(b // 4, 1), b, 4 * b, max(48 * b, 16384)))
    cfg = R.WaveConfig()
    seeds = np.random.default_rng(seed).integers(0, 2**31, size=b).astype(np.uint32)
    dealt = np.asarray(S.deal_hands(seeds))
    side = np.tile(np.array([0, 1, 0, 1], np.int32), (b, 1))
    w = jax.jit(R.run_wave, static_argnames="cfg")(
        actor, dealt, seeds.astype(np.int32), side, jax.random.key(seed), cfg)
    jax.block_until_ready(w)
    t1 = time.time()

    hp = U.HParams()
    rec, ev, _ = jax.jit(U.prepare, static_argnames=("record_seats", "hp", "replays", "cd"))(
        w.rollout, w.state, params["critic"], cfg.record_seats, hp)
    kind = np.asarray(rec.kind)
    play = kind == R.PLAY
    clen = np.asarray(rec.cand_len)[play]
    tid = np.asarray(rec.cand)[np.asarray(rec.cand_off)[play] + np.asarray(rec.taken)[play]]
    stats = {
        "rounds": b, "ticks": int(w.ticks), "rungs": np.asarray(w.rungs).tolist(),
        "dropped": int(np.asarray(w.rollout.bad).sum()), "overflow": int(w.overflow),
        "records_per_round": float((kind >= 0).sum() / b),
        "per_kind_per_round": {k: float((kind == c).sum() / b) for k, c in U.KIND_CODE.items()},
        "cands_per_play_record": float(clen.mean()),
        "cand_p50_p99_max": [float(np.percentile(clen, 50)), float(np.percentile(clen, 99)),
                             int(clen.max())],
        "pass_frac": float((tid == 0).mean()),
        "ev": float(ev),
    }
    # Candidate rows of a 4096-decision minibatch: mean and sd of the sum.
    mean, sd = clen.mean(), clen.std()
    stats["minibatch_cands_mean_sd"] = [float(4096 * mean), float(np.sqrt(4096) * sd)]
    stats["suggested_cap"] = int(np.ceil((4096 * mean + 10 * np.sqrt(4096) * sd) / 1024) * 1024)

    copt = U.optimizer(3e-4)
    cp, _, cst = jax.jit(partial(U.update_critic, opt=copt, hp=hp))(
        params["critic"], copt.init(params["critic"]), rec, jax.random.key(1))
    stats["critic"] = {k: float(v) for k, v in cst.items()}
    for k in HEADS:
        opt = U.optimizer(1e-4)
        _, _, st = jax.jit(partial(U.update_head, k, opt=opt, hp=hp))(
            params[k], opt.init(params[k]), rec, jax.random.key(2), 0.01)
        stats[k] = {name: float(v) for name, v in st.items()}
    stats["seconds"] = {"wave": round(t1 - t0, 1), "update": round(time.time() - t1, 1)}
    if verbose:
        for key, val in stats.items():
            print(f"{key:>24}: {val}")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--record", default="", help="write stats + fingerprint as JSON")
    a = ap.parse_args()
    stats = run(a.rounds, a.seed, verbose=True)
    if a.record:
        fp = fingerprint()
        print(f"{'fingerprint':>24}: {({k: v for k, v in fp.items() if k != 'scores'})}")
        stats.pop("seconds")
        Path(a.record).write_text(json.dumps({"iteration": stats, "fingerprint": fp},
                                             indent=1) + "\n")
