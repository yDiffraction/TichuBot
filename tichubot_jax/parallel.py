"""The ``dp`` mesh and the two programs of an iteration under ``shard_map``.

Rollouts are device-local (each device plays its slice of the deals); the
learn program prepares records locally and all-reduces gradients and every
normaliser, so params stay replicated. ``check_vma`` is off: collectives are
explicit, as under ``pmap``.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from tichubot_jax.env import rollout as R
from tichubot_jax.game import state as S
from tichubot_jax.ppo import update as U

DP = "dp"
I32, F32 = jnp.int32, jnp.float32
HEADS = ("play", "tichu", "grand", "schupf")


def make_mesh(n: int | None = None) -> Mesh:
    devs = jax.devices()
    return Mesh(np.array(devs[: len(devs) if n is None else n]), (DP,))


def replicated(mesh):
    return NamedSharding(mesh, P())


def sharded(mesh):
    return NamedSharding(mesh, P(DP))


def _local_key(key):
    return jax.random.fold_in(key, jax.lax.axis_index(DP))


_WAVE_SPEC = R.Wave(state=P(DP), rollout=P(DP), ticks=P(), rungs=P(), overflow=P())


def rollout_program(mesh: Mesh, cfg: R.WaveConfig):
    """``f(actor, seeds [n*B] int32, side_of [n*B, 4], key) -> Wave``.

    Deals on device from the seeds; ``ticks`` is the max over devices, rungs
    and overflow are sums.
    """
    def local(actor, seeds, side_of, key):
        w = R.run_wave(actor, S.deal_hands(seeds), seeds, side_of, _local_key(key), cfg)
        return w._replace(ticks=jax.lax.pmax(w.ticks, DP), rungs=jax.lax.psum(w.rungs, DP),
                          overflow=jax.lax.psum(w.overflow, DP))

    f = jax.shard_map(local, mesh=mesh, in_specs=(P(), P(DP), P(DP), P()),
                      out_specs=_WAVE_SPEC, check_vma=False)
    return jax.jit(f)


def wave_stats(wave: R.Wave, axis=None):
    """Counts the iteration line reports, summed over devices."""
    ps = lambda x: U.psum(x, axis)
    kind = wave.rollout.kind
    out = {k: ps((kind == c).sum(dtype=I32)) for k, c in U.KIND_CODE.items()}
    out |= {"rounds": ps(jnp.int32(kind.shape[0])),
            "dropped": ps(wave.rollout.bad.sum(dtype=I32)),
            "tichu_calls": ps(wave.state.tichu_calls.sum(dtype=I32)),
            "grand_calls": ps(wave.state.grand_calls.sum(dtype=I32))}
    return out


def learn_program(mesh: Mesh, cfg: R.WaveConfig, hp: U.HParams, lrs: dict, *,
                  cd=jnp.bfloat16, normed=True):
    """``f(params, opt_states, wave, key, ent_coef [4]) -> (params, opt_states, stats)``.

    Critic first, then the four heads, all on the advantages computed before
    the critic step (as ``ppo.train_ppo``). *lrs* maps ``critic`` and each head
    to its learning rate. Params and optimiser states are donated.
    """
    opts = {k: U.optimizer(lr) for k, lr in lrs.items()}

    def local(params, opt_states, wave, key, ent_coef):
        key = _local_key(key)
        rec, ev, _ = U.prepare(wave.rollout, wave.state, params["critic"], cfg.record_seats,
                               hp, cd=cd, axis=DP)
        keys = jax.random.split(key, 1 + len(HEADS))
        new_p, new_o = dict(params), dict(opt_states)
        new_p["critic"], new_o["critic"], cst = U.update_critic(
            params["critic"], opt_states["critic"], rec, keys[0], opt=opts["critic"], hp=hp,
            cd=cd, axis=DP)
        stats = {"critic": cst, "ev": ev, "wave": wave_stats(wave, DP)}
        for i, k in enumerate(HEADS):
            new_p[k], new_o[k], stats[k] = U.update_head(
                k, params[k], opt_states[k], rec, keys[1 + i], ent_coef[i], opt=opts[k],
                hp=hp, normed=normed, cd=cd, axis=DP)
        return new_p, new_o, stats

    wave_spec = _WAVE_SPEC
    f = jax.shard_map(local, mesh=mesh, in_specs=(P(), P(), wave_spec, P(), P()),
                      out_specs=(P(), P(), P()), check_vma=False)
    return jax.jit(f, donate_argnums=(0, 1)), opts


def per_device(mesh: Mesh, tree):
    """Every device's own copy of a replicated *tree*, stacked ``[n, ...]`` (tests)."""
    f = jax.shard_map(lambda t: jax.tree.map(lambda x: x[None], t), mesh=mesh,
                      in_specs=P(), out_specs=P(DP), check_vma=False)
    return jax.jit(f)(tree)
