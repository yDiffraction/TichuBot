"""The four heads' distributions: sample (rollout) and rescore (update).

Same function both ways, as in ``env.play_dist`` / ``schupf_dist``, so the
rollout's logp and the update's ratio denominator cannot drift apart.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

F32 = jnp.float32
NEG = -1e30


# ------------------------------------------------------------------- play

def segment_logsoftmax(logits, seg, n_seg: int):
    """Log-softmax of packed logits within each row; padding (seg==n_seg) -> 0."""
    valid = seg < n_seg
    x = jnp.where(valid, logits, NEG)
    mx = jax.lax.stop_gradient(jax.ops.segment_max(x, seg, n_seg + 1))
    mx = jnp.where(jnp.isfinite(mx), mx, 0.0)
    ex = jnp.where(valid, jnp.exp(x - mx[seg]), 0.0)
    # max(.., tiny): empty rows would otherwise send 0 * inf = NaN back through log
    lse = jnp.log(jnp.maximum(jax.ops.segment_sum(ex, seg, n_seg + 1), 1e-30)) + mx
    return jnp.where(valid, logits - lse[seg], 0.0)


def play_entropy(logp_all, seg, n_seg: int):
    valid = seg < n_seg
    h = jnp.where(valid, -jnp.exp(logp_all) * logp_all, 0.0)
    return jax.ops.segment_sum(h, seg, n_seg + 1)[:n_seg]


def segment_pick(scores, seg, n_seg: int):
    """``[n_seg]`` packed position of each row's max score (first on ties);
    rows with no candidates get the sentinel ``len(scores)``."""
    n = scores.shape[0]
    valid = seg < n_seg
    x = jnp.where(valid, scores, NEG)
    mx = jax.ops.segment_max(x, seg, n_seg + 1)
    pos = jnp.arange(n, dtype=jnp.int32)
    hit = valid & (x >= mx[seg])
    first = jax.ops.segment_min(jnp.where(hit, pos, n), seg, n_seg + 1)
    return jnp.minimum(first[:n_seg], n)


def play_sample(key, logits, seg, offsets, n_seg: int, greedy: bool = False):
    """``(taken index within row, logp)`` per row of a packed block."""
    logp_all = segment_logsoftmax(logits, seg, n_seg)
    scores = logits
    if not greedy:
        scores = logits + jax.random.gumbel(key, logits.shape, F32)
    at = segment_pick(scores, seg, n_seg)
    safe = jnp.minimum(at, logits.shape[0] - 1)
    return (at - offsets).astype(jnp.int32), logp_all[safe]


def play_rescore(logits, seg, offsets, taken, n_seg: int):
    """``(logp of taken, entropy)`` per row."""
    logp_all = segment_logsoftmax(logits, seg, n_seg)
    at = jnp.clip(offsets + taken, 0, logits.shape[0] - 1)
    return logp_all[at], play_entropy(logp_all, seg, n_seg)


# ----------------------------------------------------------------- binary

def binary_logp(logits, taken):
    """Bernoulli log-prob of ``taken`` (bool or 0/1 float)."""
    t = taken.astype(F32)
    return t * jax.nn.log_sigmoid(logits) + (1 - t) * jax.nn.log_sigmoid(-logits)


def binary_entropy(logits):
    p = jax.nn.sigmoid(logits)
    return -(p * jax.nn.log_sigmoid(logits) + (1 - p) * jax.nn.log_sigmoid(-logits))


def binary_sample(key, logits, greedy: bool = False):
    taken = (logits > 0) if greedy else (jax.random.uniform(key, logits.shape) < jax.nn.sigmoid(logits))
    return taken, binary_logp(logits, taken)


# ----------------------------------------------------------------- schupf

def _schupf(logits, hand, picks=None, key=None, greedy=False):
    """Three masked categoricals over the hand, each slot excluding earlier picks.

    *hand* ``[B, 56]`` bool. Returns ``(picks [B, 3] int32, logp, entropy)``.
    """
    b = logits.shape[0]
    blocks = logits.reshape(b, 3, 56)
    avail = hand
    out, logp, ent = [], jnp.zeros(b, F32), jnp.zeros(b, F32)
    keys = jax.random.split(key, 3) if key is not None else [None] * 3
    for slot in range(3):
        x = jnp.where(avail, blocks[:, slot], NEG)
        lp = jax.nn.log_softmax(x, axis=-1)
        lp = jnp.where(avail, lp, 0.0)
        if picks is not None:
            pick = picks[:, slot]
        elif greedy:
            pick = jnp.argmax(x, axis=-1).astype(jnp.int32)
        else:
            pick = jnp.argmax(x + jax.random.gumbel(keys[slot], x.shape, F32),
                              axis=-1).astype(jnp.int32)
        logp = logp + jnp.take_along_axis(lp, pick[:, None], axis=1)[:, 0]
        ent = ent - (jnp.exp(lp) * lp).sum(-1)
        avail = avail & (jnp.arange(56, dtype=jnp.int32) != pick[:, None])
        out.append(pick)
    return jnp.stack(out, axis=1), logp, ent


def schupf_sample(key, logits, hand, greedy=False):
    picks, logp, _ = _schupf(logits, hand, key=key, greedy=greedy)
    return picks, logp


def schupf_rescore(logits, hand, picks):
    _, logp, ent = _schupf(logits, hand, picks=picks)
    return logp, ent
