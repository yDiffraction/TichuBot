"""Record stream, rescoring, and the critic / head updates.

Records are the wave's ``[B, R, T]`` slots flattened to a static ``N``; every
loop over "this head's records" is a sort that puts them first plus a
``fori_loop`` with a traced trip count, so record counts never recompile.
States are encoded from the recorded positions per chunk, inside the program.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from tichubot_jax.env.rollout import GRAND, PLAY, SCHUPF, TICHU, Position, Rollout, encode_records
from tichubot_jax.models import dists as DI
from tichubot_jax.models import nets as N
from tichubot_jax.actions import moves as M
from tichubot_jax.ppo import returns as RET
from tichubot_jax.ppo.returns import psum


F32, I32 = jnp.float32, jnp.int32
KIND_CODE = {"grand": GRAND, "schupf": SCHUPF, "tichu": TICHU, "play": PLAY}
GRAD_CLIP = 100.0
FLAGS = ("grad_norm", "grad_clipped", "nonfinite_local", "nonfinite_grad", "nonfinite_params")


class Records(NamedTuple):
    kind: Any       # [N] int32, -1 invalid
    seat: Any       # [N] int32
    pos: Position   # [N, ...]
    logp: Any       # [N] as the actor recorded it
    taken: Any      # [N]
    schupf: Any     # [N, 3]
    cand_off: Any   # [N] into the flat ``cand``
    cand_len: Any   # [N]
    cand: Any       # [B * CPR]
    adv: Any        # [N] GAE
    ret: Any        # [N] lambda-return, the critic target
    value: Any      # [N] V at collection
    mc: Any         # [N] terminal reward of the episode

    @property
    def valid(self):
        return self.kind >= 0


@dataclass(frozen=True)
class HParams:
    minibatch: int = 4096
    cand_cap: int = 49152          # play minibatch candidate rows (C)
    epochs: int = 4
    critic_epochs: int = 2
    clip: float = 0.2
    chunk: int = 4096              # rows per critic/prescore chunk
    gamma: float = 1.0
    lam: float = 0.95


# ------------------------------------------------------------ helpers

def first(mask):
    """``(order, n)``: the positions where *mask*, first and in order, then the rest."""
    return jnp.argsort(~mask, stable=True).astype(I32), mask.sum(dtype=I32)


def map_rows(fn, order, n, chunk: int, n_out: int, dtype=F32):
    """``out[order[i]] = fn(order chunk)[j]`` for the first *n* entries of *order*.

    *fn* maps ``[chunk]`` row ids (padding repeats row ``order[0]``) to ``[chunk]``.
    """
    steps = (n + chunk - 1) // chunk
    out = jnp.zeros(n_out + 1, dtype)

    def body(i, out):
        at = i * chunk + jnp.arange(chunk, dtype=I32)
        live = at < n
        idx = jax.lax.dynamic_slice(jnp.pad(order, (0, chunk)), (i * chunk,), (chunk,))
        idx = jnp.where(live, idx, order[0])
        val = fn(idx)
        return out.at[jnp.where(live, idx, n_out)].set(val.astype(dtype))

    return jax.lax.fori_loop(0, steps, body, out)[:n_out]


def _take(pos: Position, idx) -> Position:
    return jax.tree.map(lambda x: x[idx], pos)


def encode(rec: Records, idx):
    """``(state [n, 245], pstate [n, 403])`` of records *idx*."""
    return encode_records(_take(rec.pos, idx), rec.seat[idx])


# ------------------------------------------------------- the record stream

def flatten(roll: Rollout, record_seats, reward4, values, adv, ret) -> Records:
    b, r, t = roll.kind.shape
    n = b * r * t
    flat = lambda x: x.reshape((n,) + x.shape[3:])
    cpr = roll.cand.shape[1]
    off = roll.cand_off + (jnp.arange(b, dtype=I32) * cpr)[:, None, None]
    seat = jnp.broadcast_to(jnp.asarray(record_seats, I32)[None, :, None], (b, r, t))
    mc = jnp.broadcast_to(reward4[:, jnp.asarray(record_seats)][..., None], (b, r, t))
    return Records(kind=flat(roll.kind), seat=flat(seat), pos=jax.tree.map(flat, roll.pos),
                   logp=flat(roll.logp), taken=flat(roll.taken), schupf=flat(roll.schupf),
                   cand_off=flat(off), cand_len=flat(roll.cand_len),
                   cand=roll.cand.reshape(-1), adv=flat(adv), ret=flat(ret),
                   value=flat(values), mc=flat(mc))


def prepare(roll: Rollout, state, critic_params, record_seats, hp: HParams,
            seeds=None, replays: int = 1, cd=jnp.bfloat16, critic2_params=None, axis=None):
    """Rewards, critic values, GAE -> ``(Records, ev, ev2)``. Jit with hp/seats static.

    With *critic2_params* the heads' advantages come from critic2 (the 245-dim
    seat view), as ``use_critic2``; ``ret`` stays critic1's lambda-return.
    """
    reward4 = RET.terminal_rewards(state)
    if replays > 1:
        reward4 = reward4 - RET.replay_baseline(seeds, reward4)
    reward = reward4[:, jnp.asarray(record_seats)]
    b, r, t = roll.kind.shape
    n = b * r * t
    stub = flatten(roll, record_seats, reward4, *(jnp.zeros((b, r, t), F32),) * 3)
    order, nv = first(stub.valid)

    def values_of(params, which):
        def fn(idx):
            return N.scalar(params, encode(stub, idx)[which], cd)
        return map_rows(fn, order, nv, hp.chunk, n).reshape(b, r, t)

    values = values_of(critic_params, 1)
    adv, ret = RET.gae(roll.valid, roll.n_steps, reward, values, hp.gamma, hp.lam)
    ev = RET.explained_variance(values, roll.valid, reward, axis)
    ev2 = jnp.float32(jnp.nan)
    if critic2_params is not None:
        values2 = values_of(critic2_params, 0)
        adv, _ = RET.gae(roll.valid, roll.n_steps, reward, values2, hp.gamma, hp.lam)
        ev2 = RET.explained_variance(values2, roll.valid, reward, axis)
    return flatten(roll, record_seats, reward4, values, adv, ret), ev, ev2


# ------------------------------------------------------------- rescoring

def _pack(counts, cap: int):
    """Packed layout of rows with *counts*: ``(seg, within, offsets, fits)``."""
    rows = counts.shape[0]
    ends = jnp.cumsum(counts)
    offsets = ends - counts
    pos = jnp.arange(cap, dtype=I32)
    seg = jnp.searchsorted(ends, pos, side="right").astype(I32)
    seg = jnp.where(pos < ends[-1], seg, rows)
    within = pos - offsets[jnp.minimum(seg, rows - 1)]
    fits = ends <= cap
    seg = jnp.where(fits[jnp.minimum(seg, rows - 1)] & (seg < rows), seg, rows)
    return seg, within, offsets, fits


def rescore(kind: str, params, rec: Records, idx, live, *, normed=True, cd=jnp.bfloat16,
            cand_cap: int = 49152):
    """``(logp, entropy, ok)`` of records *idx* under *params*.

    *live* masks padding rows; ``ok`` is False where a play row's candidates did
    not fit ``cand_cap``.
    """
    obs, _ = encode(rec, idx)
    if kind in ("grand", "tichu"):
        logits = N.scalar(params, obs, cd)
        return DI.binary_logp(logits, rec.taken[idx]), DI.binary_entropy(logits), live
    if kind == "schupf":
        logits = N.schupf_logits(params, obs, cd)
        lp, ent = DI.schupf_rescore(logits, rec.pos.view[idx], rec.schupf[idx])
        return lp, ent, live
    rows = idx.shape[0]
    counts = jnp.where(live, rec.cand_len[idx], 0)
    seg, within, offsets, fits = _pack(counts, cand_cap)
    row = jnp.minimum(seg, rows - 1)
    at = jnp.clip(rec.cand_off[idx][row] + within, 0, rec.cand.shape[0] - 1)
    tid = jnp.where(seg < rows, rec.cand[at], 0)[:, None]
    hand = rec.pos.view[idx][row]
    feats = M.action_features(hand, tid)[:, 0]
    z = N.encode_state(params, obs, cd)
    logits = N.score_packed(params, z, feats, seg, rows, normed, cd)
    lp, ent = DI.play_rescore(logits, seg, offsets, rec.taken[idx], rows)
    return lp, ent, live & fits & (counts > 0)


# ------------------------------------------------------------- optimisers

def optimizer(lr: float):
    """AdamW (wd 1e-4) after a global-norm clip at 100, as ``ppo.py``."""
    return optax.chain(optax.clip_by_global_norm(GRAD_CLIP),
                       optax.adamw(lr, b1=0.9, b2=0.999, eps=1e-8, weight_decay=1e-4))


def _opt_step(opt, grads, opt_state, params):
    # optax mixes int counts with float decays; strict promotion stays on elsewhere
    with jax.numpy_dtype_promotion("standard"):
        return opt.update(grads, opt_state, params)


def _wmean(x, w, axis=None):
    """Weighted mean over every device's rows: local share of the global mean."""
    den = jax.lax.stop_gradient(jnp.maximum(psum(w.sum(), axis), 1.0))
    return (x * w).sum() / den


def ppo_loss(logp, logp_old, adv, entropy, w, clip, ent_coef, axis=None):
    """This device's share of the global loss; ``psum`` it (and its grads)."""
    ratio = jnp.exp(logp - logp_old)
    surrogate = jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - clip, 1 + clip) * adv)
    m = lambda x: _wmean(x, w, axis)
    loss = -m(surrogate) - ent_coef * m(entropy)
    stats = {"loss": loss,
             "kl": m((ratio - 1) - (logp - logp_old)),
             "clipfrac": m((jnp.abs(ratio - 1) > clip).astype(F32)),
             "entropy": m(entropy)}
    return loss, jax.tree.map(jax.lax.stop_gradient, stats)


def _apply(opt, grads, opt_state, params, axis):
    """All-reduce *grads*, step, and the finite flags of lesson 12."""
    local = optax.tree.norm(grads)
    grads = jax.tree.map(lambda g: psum(g, axis), grads)
    norm = optax.tree.norm(grads)
    upd, opt_state = _opt_step(opt, grads, opt_state, params)
    params = optax.apply_updates(params, upd)
    bad = lambda x: (~jnp.isfinite(x)).astype(F32)
    flags = {"grad_norm": norm, "grad_clipped": (norm > GRAD_CLIP).astype(F32),
             "nonfinite_local": psum(bad(local), axis), "nonfinite_grad": bad(norm),
             "nonfinite_params": bad(optax.tree.norm(params))}
    return params, opt_state, flags


def _random_order(key, mask):
    """The positions where *mask*, in random order, first."""
    r = jnp.where(mask, jax.random.uniform(key, mask.shape), 2.0)
    return jnp.argsort(r).astype(I32)


def _slice(order, i, mb):
    return jax.lax.dynamic_slice(jnp.pad(order, (0, mb)), (i * mb,), (mb,))


def update_head(kind: str, params, opt_state, rec: Records, key, ent_coef, *,
                opt, hp: HParams, normed=True, cd=jnp.bfloat16, axis=None):
    """Epochs of the clipped surrogate over one head's records.

    Returns ``(params, opt_state, stats)``; jit with everything after
    ``ent_coef`` static. Under ``shard_map`` pass the mesh *axis*: every device
    runs the max step count, rows past its own records weigh 0, and loss and
    advantage statistics are normalised over all devices' records.
    """
    mb = hp.minibatch
    n_rec = rec.kind.shape[0]
    mine = rec.kind == KIND_CODE[kind]
    order, n = first(mine)
    resc = lambda p, idx, live: rescore(kind, p, rec, idx, live, normed=normed, cd=cd,
                                        cand_cap=hp.cand_cap)

    # The denominator and entropy0, under the acting weights.
    def pre(i, acc):
        logp_old, usable, ent_sum = acc
        at = i * mb + jnp.arange(mb, dtype=I32)
        live = at < n
        idx = jnp.where(live, _slice(order, i, mb), order[0])
        lp, ent, ok = resc(params, idx, live)
        dest = jnp.where(live, idx, n_rec)
        return (logp_old.at[dest].set(lp), usable.at[dest].set(ok),
                ent_sum + jnp.where(ok, ent, 0.0).sum())

    local_steps = (n + mb - 1) // mb
    logp_old, usable, ent_sum = jax.lax.fori_loop(
        0, local_steps, pre, (jnp.zeros(n_rec + 1, F32), jnp.zeros(n_rec + 1, jnp.bool_),
                        jnp.zeros((), F32)))
    logp_old, usable = logp_old[:n_rec], usable[:n_rec] & mine
    n_ok = jnp.maximum(psum(usable.sum(), axis), 1).astype(F32)
    steps = local_steps if axis is None else jax.lax.pmax(local_steps, axis)

    w_all = usable.astype(F32)
    mean = psum((rec.adv * w_all).sum(), axis) / n_ok
    var = psum((jnp.square(rec.adv - mean) * w_all).sum(), axis) / jnp.maximum(n_ok - 1, 1.0)
    std = jnp.sqrt(var)
    adv = (rec.adv - mean) / (std + 1e-8)

    def step(j, carry):
        params, opt_state, perm, tot, key = carry
        e, i = j // steps, j % steps
        key, sub = jax.random.split(key)
        perm = jax.lax.cond(i == 0, lambda: _random_order(sub, mine), lambda: perm)
        at = i * mb + jnp.arange(mb, dtype=I32)
        live = at < n
        idx = jnp.where(live, _slice(perm, i, mb), perm[0])

        def loss_fn(p):
            lp, ent, ok = resc(p, idx, live)
            w = (ok & usable[idx]).astype(F32)
            return ppo_loss(lp, logp_old[idx], adv[idx], ent, w, hp.clip, ent_coef, axis)

        (_, stats), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        params, opt_state, flags = _apply(opt, grads, opt_state, params, axis)
        stats = jax.tree.map(lambda x: psum(x, axis), stats) | flags
        tot = jax.tree.map(jnp.add, tot, stats)
        return params, opt_state, perm, tot, key

    zero = {k: jnp.zeros((), F32) for k in ("loss", "kl", "clipfrac", "entropy") + FLAGS}
    total = hp.epochs * steps
    params, opt_state, _, tot, _ = jax.lax.fori_loop(
        0, total, step, (params, opt_state, order, zero, key))
    stats = {k: v / jnp.maximum(total, 1).astype(F32) for k, v in tot.items()}
    drift = psum(_wmean(jnp.abs(logp_old - rec.logp), w_all, axis), axis)
    n_all = psum(n, axis)
    stats |= {"n": n_all, "unusable": n_all - psum(usable.sum(dtype=I32), axis),
              "entropy0": psum(ent_sum, axis) / n_ok, "adv_std": std, "logp_drift": drift}
    return params, opt_state, stats


def update_critic(params, opt_state, rec: Records, key, target=None, *, opt, hp: HParams,
                  cd=jnp.bfloat16, view: str = "pstate", axis=None):
    """Fit V to the lambda-returns (or *target*), every valid record a sample.

    *view* "state" is critic2 (the 245-dim seat view); its target under
    ``critic2_blend`` is ``(1 - blend) * rec.value + blend * rec.mc``.
    """
    mb = hp.minibatch
    order, n = first(rec.valid)
    target = rec.ret if target is None else target
    steps = (n + mb - 1) // mb
    steps = steps if axis is None else jax.lax.pmax(steps, axis)

    def step(j, carry):
        params, opt_state, perm, tot, key = carry
        i = j % steps
        key, sub = jax.random.split(key)
        perm = jax.lax.cond(i == 0, lambda: _random_order(sub, rec.valid), lambda: perm)
        at = i * mb + jnp.arange(mb, dtype=I32)
        live = at < n
        idx = jnp.where(live, _slice(perm, i, mb), perm[0])
        pst = encode(rec, idx)[0 if view == "state" else 1]

        def loss_fn(p):
            err = jnp.square(N.scalar(p, pst, cd) - target[idx])
            return _wmean(err, live.astype(F32), axis)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        params, opt_state, flags = _apply(opt, grads, opt_state, params, axis)
        tot = jax.tree.map(jnp.add, tot, {"loss": psum(loss, axis)} | flags)
        return params, opt_state, perm, tot, key

    zero = {k: jnp.zeros((), F32) for k in ("loss",) + FLAGS}
    total = hp.critic_epochs * steps
    params, opt_state, _, tot, _ = jax.lax.fori_loop(
        0, total, step, (params, opt_state, order, zero, key))
    w = rec.valid.astype(F32)
    nn_ = jnp.maximum(psum(w.sum(), axis), 1.0)
    tmean = psum((target * w).sum(), axis) / nn_
    stats = {k: v / jnp.maximum(total, 1).astype(F32) for k, v in tot.items()}
    stats["target_std"] = jnp.sqrt(psum((jnp.square(target - tmean) * w).sum(), axis) / nn_)
    return params, opt_state, stats


# ------------------------------------------------------------- entropy floor

class EntropyFloor:
    """Per-head ``ent_coef`` held at a target entropy; host side, as ``ppo.py``."""

    STEP_CAP = 0.5

    def __init__(self, fraction=1.0, lr=0.1, init=0.01, bounds=(1e-4, 1.0), enabled=True):
        self.enabled = bool(enabled) and bool(fraction)
        self.fraction, self.lr, self.bounds = fraction, lr, bounds
        self.coef = {k: float(init) for k in KIND_CODE}
        self.target: dict[str, float] = {}

    def observe(self, kind: str, entropy: float) -> None:
        if not self.enabled or not np.isfinite(entropy):
            return
        if kind not in self.target:
            self.target[kind] = self.fraction * entropy
            return
        target = self.target[kind]
        if target <= 0.0:
            return
        step = np.clip(self.lr * (target - entropy) / target, -self.STEP_CAP, self.STEP_CAP)
        lo, hi = self.bounds
        self.coef[kind] = float(np.clip(self.coef[kind] * np.exp(step), lo, hi))

    def state_dict(self) -> dict:
        return {"fraction": self.fraction, "coef": dict(self.coef), "target": dict(self.target)}

    def load_state_dict(self, state: dict) -> None:
        if not self.enabled:
            return
        self.coef.update({k: float(v) for k, v in state.get("coef", {}).items() if k in self.coef})
        if state.get("fraction") == self.fraction:
            self.target.update({k: float(v) for k, v in state.get("target", {}).items()})
