"""Compile an iteration's programs at full size without running them (M8).

    python -m tichubot_jax.aot                      # CPU, one device, per-device B
    python -m tichubot_jax.aot --tpu v5e:2x4        # deviceless TPU compile (needs libtpu)

Prints each program's compile time and ``memory_analysis`` per device, scaled
by 1.3 for TPU tiling on CPU, against a v5e chip's 16 GiB.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from tichubot_jax import config as C
from tichubot_jax import eval as EV
from tichubot_jax import parallel as PL
from tichubot_jax.env import rollout as R
from tichubot_jax.models import nets as N
from tichubot_jax.ppo import update as U

HBM = 16 * 2**30
TILING = 1.3
HEADS = C.HEADS


def _sds(tree, sharding):
    return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sharding), tree)


def _wave_sds(wave, mesh):
    sh, rep = NamedSharding(mesh, P(PL.DP)), NamedSharding(mesh, P())
    return R.Wave(state=_sds(wave.state, sh), rollout=_sds(wave.rollout, sh),
                  ticks=_sds(wave.ticks, rep), rungs=_sds(wave.rungs, rep),
                  overflow=_sds(wave.overflow, rep))


def lowered(cfg: C.Config, mesh: Mesh) -> dict:
    """``{name: jax.stages.Lowered}`` for rollout, learn and the duel."""
    n = mesh.devices.size
    rep, sh = NamedSharding(mesh, P()), NamedSharding(mesh, P(PL.DP))
    cd = jnp.bfloat16 if cfg.amp == "bf16" else jnp.float32
    normed = N.BUNDLES[cfg.model]["play"].normed
    params = jax.eval_shape(lambda: N.init_bundle(jax.random.key(0), cfg.model))
    params = {k: params[k] for k in HEADS + ("critic",)}
    stack = _sds(jax.tree.map(lambda x: jax.ShapeDtypeStruct((2,) + x.shape, x.dtype),
                              {k: params[k] for k in HEADS}), rep)
    key = _sds(jax.eval_shape(lambda: jax.random.key(0)), rep)
    rows = n * cfg.parallel
    seeds = jax.ShapeDtypeStruct((rows,), jnp.int32, sharding=sh)
    side = jax.ShapeDtypeStruct((rows, 4), jnp.int32, sharding=sh)
    actor = R.PolicyActor(stack, normed=normed, cd=cd, ladder=cfg.ladder_for(cfg.parallel))

    wave_cfg = R.WaveConfig(steps=cfg.steps)
    hp = U.HParams(minibatch=cfg.minibatch, cand_cap=cfg.cand_cap, epochs=cfg.epochs,
                   critic_epochs=cfg.critic_epochs)
    roll = PL.rollout_program(mesh, wave_cfg)
    out = {"rollout": roll.lower(actor, seeds, side, key)}
    wave = _wave_sds(jax.eval_shape(roll, actor, seeds, side, key), mesh)
    learn, opts = PL.learn_program(mesh, wave_cfg, hp, cfg.lrs, cd=cd, normed=normed)
    opt_states = _sds(jax.eval_shape(lambda p: {k: opts[k].init(p[k]) for k in cfg.lrs},
                                     params), rep)
    ent = jax.ShapeDtypeStruct((4,), jnp.float32, sharding=rep)
    out["learn"] = learn.lower(_sds(params, rep), opt_states, wave, key, ent)

    _, _, d_rows = EV.deals(n, cfg.eval_games, cfg.parallel)
    duel = PL.rollout_program(mesh, EV.NO_RECORDS)
    eval_actor = R.PolicyActor(stack, normed=normed, cd=cd, greedy=True,
                               ladder=cfg.ladder_for(d_rows // n))
    out["duel"] = duel.lower(eval_actor, jax.ShapeDtypeStruct((d_rows,), jnp.int32, sharding=sh),
                             jax.ShapeDtypeStruct((d_rows, 4), jnp.int32, sharding=sh), key)
    return out


def analyse(cfg: C.Config, mesh: Mesh, scale: float = TILING, log=print) -> dict:
    res = {}
    for name, low in lowered(cfg, mesh).items():
        t0 = time.time()
        comp = low.compile()
        m = comp.memory_analysis()
        live = m.argument_size_in_bytes + m.output_size_in_bytes + m.temp_size_in_bytes \
            - m.alias_size_in_bytes
        res[name] = {"compile_s": round(time.time() - t0, 1),
                     "argument_gib": m.argument_size_in_bytes / 2**30,
                     "output_gib": m.output_size_in_bytes / 2**30,
                     "temp_gib": m.temp_size_in_bytes / 2**30,
                     "alias_gib": m.alias_size_in_bytes / 2**30,
                     "peak_gib": live * scale / 2**30,
                     "fits": live * scale < HBM}
        log(f"{name:>8}: compile {res[name]['compile_s']:6.1f}s  args "
            f"{res[name]['argument_gib']:6.2f}  out {res[name]['output_gib']:6.2f}  temp "
            f"{res[name]['temp_gib']:6.2f}  GiB  -> x{scale} {res[name]['peak_gib']:6.2f} GiB "
            f"of 16 {'ok' if res[name]['fits'] else 'TOO BIG'}")
    return res


def tpu_mesh(topology: str = "v5e:2x4") -> Mesh:
    from jax.experimental import topologies
    topo = topologies.get_topology_desc(platform="tpu", topology_name=topology)
    return Mesh(np.array(topo.devices), (PL.DP,))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tpu", default="", help="topology, e.g. v5e:2x4 (deviceless)")
    ap.add_argument("--devices", type=int, default=1, help="CPU devices")
    ap.add_argument("--json", default="")
    ap.add_argument("overrides", nargs="*", help="config key=value")
    a = ap.parse_args(argv)
    if a.tpu:
        mesh, scale = tpu_mesh(a.tpu), 1.0
    else:
        mesh, scale = PL.make_mesh(a.devices), TILING
    n = mesh.devices.size
    cfg = C.load(C.CONFIG_PATH, **C.parse_overrides(a.overrides))
    cfg = dataclasses.replace(cfg, devices=n, rounds_per_iter=n * cfg.parallel, seed=0)
    print(f"{cfg.model} {cfg.amp or 'fp32'}, {n} x {cfg.parallel} rounds, minibatch "
          f"{cfg.minibatch}, cand_cap {cfg.cand_cap}, ladder {cfg.ladder_for(cfg.parallel)}, "
          f"devices {mesh.devices.flat[0].device_kind if a.tpu else 'cpu'}")
    res = analyse(cfg, mesh, scale)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"config": dataclasses.asdict(cfg), "tpu": a.tpu, "programs": res}, f,
                      indent=1)


if __name__ == "__main__":
    main()
