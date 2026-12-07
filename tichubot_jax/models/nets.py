"""The six networks as pure functions over explicit param pytrees.

An MLP is ``{"hidden": [{"w", "b", ["g", "beta"]}...], ["out_g", "out_beta"],
"out_w", ["out_b"]}`` with ``w`` stored ``[in, out]``. Normed (v2) layouts put a
LayerNorm (eps 1e-5) between every Linear and its ReLU and one before the
output projection. Dtype policy: params fp32; matmul inputs in ``cd`` (bf16 or
fp32) with fp32 accumulation; LayerNorm, logits and everything after in fp32.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from tichubot.data.schema import (
    ACTION_DIM,
    BOMB_COUNT_SLICE,
    COMBO_AVAIL_SLICE,
    HAND_SLICE,
    TICHU_CALL_SLICE,
    VAL_COUNT_SLICE,
)
from tichubot.game.state import PERFECT_STATE_DIM, STATE_DIM

F32 = jnp.float32
LN_EPS = 1e-5
SCHUPF_IN = 146
SCHUPF_OUT = 168
SCHUPF_FEATURE_IDX = np.concatenate([
    np.arange(HAND_SLICE.start, VAL_COUNT_SLICE.stop),
    np.arange(TICHU_CALL_SLICE.start, TICHU_CALL_SLICE.stop),
    np.arange(COMBO_AVAIL_SLICE.start, BOMB_COUNT_SLICE.stop),
]).astype(np.int32)
assert len(SCHUPF_FEATURE_IDX) == SCHUPF_IN

KINDS = ("grand", "schupf", "tichu", "play")


@dataclass(frozen=True)
class Layout:
    """One network: hidden widths, whether normed, input/output dims."""
    in_dim: int
    hidden: tuple[int, ...]
    out_dim: int
    normed: bool
    out_bias: bool = True


@dataclass(frozen=True)
class ScorerLayout:
    state: Layout
    action: Layout
    scorer: Layout

    @property
    def normed(self) -> bool:
        return self.scorer.normed


def _scorer(es, ea, sh, ah, ch, normed):
    return ScorerLayout(
        Layout(STATE_DIM, sh, es, normed),
        Layout(ACTION_DIM, ah, ea, normed),
        Layout(es + ea, ch, 1, normed, out_bias=not normed))


def _bundle(scorer, caller, schupf, critic, normed):
    return {
        "play": scorer,
        "tichu": Layout(STATE_DIM, caller, 1, normed),
        "grand": Layout(STATE_DIM, caller, 1, normed),
        "schupf": Layout(SCHUPF_IN, schupf, SCHUPF_OUT, normed),
        "critic": Layout(PERFECT_STATE_DIM, critic, 1, normed),
        "critic2": Layout(STATE_DIM, critic, 1, normed),
    }


# Mirrors tichubot.rl.models: v2 / v2_big are the normed SCORER_V2* line,
# "tiny" is TINY_BUNDLE (un-normed), "v2_tiny" a normed tiny for fast tests.
BUNDLES = {
    "v2": _bundle(_scorer(256, 128, (512, 512), (128, 128), (512,) * 4, True),
                  (256, 256), (256, 256), (512,) * 4, True),
    "v2_big": _bundle(_scorer(512, 256, (1024, 1024), (1024, 1024),
                              (512, 1024, 2048, 1024, 512), True),
                      (512, 1024, 1024, 512), (512, 1024, 1024, 512),
                      (512, 1024, 2048, 1024, 512), True),
    "tiny": _bundle(_scorer(32, 16, (64,), (32,), (64,), False),
                    (32,), (32,), (64,), False),
    "v2_tiny": _bundle(_scorer(32, 16, (64,), (32,), (64,), True),
                       (32,), (32,), (64,), True),
}


# ------------------------------------------------------------------ init

def _linear(key, fan_in, fan_out, bias=True):
    """torch.nn.Linear's default init: U(-1/sqrt(fan_in), 1/sqrt(fan_in))."""
    bound = 1.0 / math.sqrt(fan_in)
    kw, kb = jax.random.split(key)
    p = {"w": jax.random.uniform(kw, (fan_in, fan_out), F32, -bound, bound)}
    if bias:
        p["b"] = jax.random.uniform(kb, (fan_out,), F32, -bound, bound)
    return p


def init_mlp(key, lay: Layout):
    keys = jax.random.split(key, len(lay.hidden) + 1)
    hidden, d = [], lay.in_dim
    for k, h in zip(keys, lay.hidden):
        layer = _linear(k, d, h)
        if lay.normed:
            layer |= {"g": jnp.ones(h, F32), "beta": jnp.zeros(h, F32)}
        hidden.append(layer)
        d = h
    out = _linear(keys[-1], d, lay.out_dim, lay.out_bias)
    p = {"hidden": hidden, "out_w": out["w"]}
    if lay.out_bias:
        p["out_b"] = out["b"]
    if lay.normed:
        p |= {"out_g": jnp.ones(d, F32), "out_beta": jnp.zeros(d, F32)}
    return p


def init(key, layout):
    if isinstance(layout, ScorerLayout):
        ks, ka, kc = jax.random.split(key, 3)
        return {"state": init_mlp(ks, layout.state), "action": init_mlp(ka, layout.action),
                "scorer": init_mlp(kc, layout.scorer)}
    return init_mlp(key, layout)


def init_bundle(key, name: str, critic2: bool = False) -> dict:
    layouts = BUNDLES[name]
    names = [n for n in layouts if critic2 or n != "critic2"]
    keys = jax.random.split(key, len(names))
    return {n: init(k, layouts[n]) for n, k in zip(names, keys)}


def zero_output(p):
    """A cold critic starts at V=0 (``iql.zero_output_layer``)."""
    p = dict(p)
    p["out_w"] = jnp.zeros_like(p["out_w"])
    if "out_b" in p:
        p["out_b"] = jnp.zeros_like(p["out_b"])
    return p


# --------------------------------------------------------------- forward

def _dense(x, w, b, cd):
    prec = jax.lax.Precision.HIGHEST if cd == F32 else None
    y = jnp.dot(x.astype(cd), w.astype(cd), preferred_element_type=F32, precision=prec)
    return y if b is None else y + b


def layer_norm(x, g, beta):
    x = x.astype(F32)
    mean = x.mean(-1, keepdims=True)
    var = jnp.square(x - mean).mean(-1, keepdims=True)
    return (x - mean) * jax.lax.rsqrt(var + LN_EPS) * g + beta


def mlp(p, x, cd=F32):
    for layer in p["hidden"]:
        x = _dense(x, layer["w"], layer["b"], cd)
        if "g" in layer:
            x = layer_norm(x, layer["g"], layer["beta"])
        x = jax.nn.relu(x)
    if "out_g" in p:
        x = layer_norm(x, p["out_g"], p["out_beta"])
    return _dense(x, p["out_w"], p.get("out_b"), cd)


def scalar(p, x, cd=F32):
    """Callers and critics: ``[..., D] -> [...]`` float32."""
    return mlp(p, x, cd)[..., 0]


def schupf_logits(p, obs245, cd=F32):
    """``[..., 245] -> [..., 168]``: the head reads 146 of the dims."""
    return mlp(p, obs245[..., SCHUPF_FEATURE_IDX], cd)


def encode_state(p, obs, cd=F32):
    """The play head's per-state half: ``[..., 245] -> [..., E]``."""
    return mlp(p["state"], obs, cd)


def score_packed(p, z_s, feats, seg, n_seg: int, normed: bool, cd=F32):
    """Logits of packed candidates ``[N, 90]`` belonging to rows ``seg`` of
    ``z_s [n_seg, E]`` (``seg == n_seg`` marks padding). Centred per row when
    *normed*; padding logits are 0."""
    z_a = mlp(p["action"], feats, cd)
    z = jnp.concatenate([z_s[jnp.minimum(seg, n_seg - 1)], z_a], axis=-1)
    logits = mlp(p["scorer"], z, cd)[..., 0]
    valid = seg < n_seg
    logits = jnp.where(valid, logits, 0.0)
    if normed:
        tot = jax.ops.segment_sum(logits, seg, n_seg + 1)
        cnt = jax.ops.segment_sum(valid.astype(F32), seg, n_seg + 1)
        logits = logits - (tot / jnp.maximum(cnt, 1.0))[seg]
        logits = jnp.where(valid, logits, 0.0)
    return logits


def score_padded(p, z_s, feats, valid, normed: bool, cd=F32):
    """Logits of padded candidates ``[B, K, 90]`` for ``z_s [B, E]``."""
    z_a = mlp(p["action"], feats, cd)
    z = jnp.concatenate([jnp.broadcast_to(z_s[:, None, :], z_a.shape[:-1] + z_s.shape[-1:]),
                         z_a], axis=-1)
    logits = jnp.where(valid, mlp(p["scorer"], z, cd)[..., 0], 0.0)
    if normed:
        mean = logits.sum(-1, keepdims=True) / jnp.maximum(valid.sum(-1, keepdims=True), 1)
        logits = jnp.where(valid, logits - mean, 0.0)
    return logits
