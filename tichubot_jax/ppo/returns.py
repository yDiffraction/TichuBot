"""Terminal rewards, replay baseline, GAE, explained variance (``tensor_ppo``)."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from tichubot_jax.game import engine as E

REWARD_SCALE = 800.0
F32 = jnp.float32


def terminal_rewards(state) -> jax.Array:
    """``[B, 4]``: ``sign * (p02 - p13) / 800``; call on a ``done()`` state."""
    pts = E.score(state).astype(F32)
    diff = (pts[:, 0] - pts[:, 1]) / REWARD_SCALE
    return diff[:, None] * jnp.asarray([1.0, -1.0, 1.0, -1.0], F32)


def replay_baseline(seeds, rewards) -> jax.Array:
    """``[B, 4]``: mean outcome of each deal's *other* replays, 0 without any."""
    same = (seeds[:, None] == seeds[None, :]).astype(F32)
    count = same.sum(1, keepdims=True)
    loo = (same @ rewards - rewards) / jnp.maximum(count - 1, 1.0)
    return jnp.where(count > 1, loo, 0.0)


def gae(valid, n_steps, reward, values, gamma: float = 1.0, lam: float = 0.95):
    """GAE down every seat-episode: ``(adv, ret)`` both ``[B, R, T]``.

    *reward* ``[B, R]`` lands on each episode's last step; *values* must be 0
    on invalid slots (as torch's ``padded`` leaves them).
    """
    t = valid.shape[2]
    last = jnp.arange(t, dtype=jnp.int32) == (n_steps[..., None] - 1)
    terminal = jnp.where(last, reward[..., None], 0.0)
    nxt = jnp.concatenate([values[..., 1:], jnp.zeros_like(values[..., :1])], axis=-1)
    delta = jnp.where(valid, terminal + gamma * nxt - values, 0.0)

    def step(carry, x):
        d, v = x
        carry = jnp.where(v, d + gamma * lam * carry, 0.0)
        return carry, carry

    xs = (jnp.moveaxis(delta, -1, 0), jnp.moveaxis(valid, -1, 0))
    _, adv = jax.lax.scan(step, jnp.zeros(valid.shape[:2], F32), xs, reverse=True)
    adv = jnp.moveaxis(adv, 0, -1)
    return adv, adv + values


def psum(x, axis=None):
    """``lax.psum`` over the mesh *axis*, identity without one."""
    return x if axis is None else jax.lax.psum(x, axis)


def explained_variance(values, valid, reward, axis=None):
    """``1 - Var(R - V) / Var(R)`` over the valid slots, R the MC return."""
    w = valid.astype(F32)
    n = jnp.maximum(psum(w.sum(), axis), 1.0)
    mc = jnp.broadcast_to(reward[..., None], values.shape)

    def spread(x):
        mean = psum((x * w).sum(), axis) / n
        return psum((jnp.square(x - mean) * w).sum(), axis) / n

    var = spread(mc)
    return jnp.where(var > 0, 1.0 - spread(mc - values) / jnp.maximum(var, 1e-12), jnp.nan)
