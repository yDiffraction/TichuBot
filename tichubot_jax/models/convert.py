"""torch ``state_dict`` <-> param pytree, plus a torch-free ``.pt`` reader.

Torch Linear weights are ``[out, in]``; ours are ``[in, out]``, so conversion
is a rename plus a transpose and is bit-exact both ways.
"""
from __future__ import annotations

import collections
import pickle
import zipfile
from pathlib import Path

import ml_dtypes
import numpy as np

from tichubot_jax.models.nets import BUNDLES, Layout, ScorerLayout

_DTYPES = {
    "FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
    "BFloat16Storage": ml_dtypes.bfloat16, "LongStorage": np.int64, "IntStorage": np.int32,
    "ShortStorage": np.int16, "CharStorage": np.int8, "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}


# --------------------------------------------------------------- .pt reader

class _Storage:
    def __init__(self, dtype, key):
        self.dtype, self.key = dtype, key


def _rebuild(storage, offset, size, stride, *_):
    flat = storage.data
    item = flat.dtype.itemsize
    return np.lib.stride_tricks.as_strided(
        flat[offset:], shape=tuple(size), strides=tuple(s * item for s in stride)).copy()


def read_pt(path) -> dict[str, np.ndarray]:
    """A ``torch.save``'d flat state_dict as numpy, without importing torch."""
    z = zipfile.ZipFile(path)
    names = z.namelist()
    root = next(n for n in names if n.endswith("data.pkl")).rsplit("/", 1)[0]
    storages: dict[str, _Storage] = {}

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == "_rebuild_tensor_v2":
                return _rebuild
            if name == "_rebuild_parameter":
                return lambda t, *a: t
            if mod == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            if mod == "torch" and name in _DTYPES:
                return name
            if mod == "torch" and name in ("float32", "bfloat16", "float16"):
                return name
            return super().find_class(mod, name)

        def persistent_load(self, pid):
            _, typ, key, _loc, _n = pid
            if key not in storages:
                st = _Storage(np.dtype(_DTYPES[typ]), key)
                st.data = np.frombuffer(z.read(f"{root}/data/{key}"), dtype=st.dtype)
                storages[key] = st
            return storages[key]

    return dict(U(z.open(f"{root}/data.pkl")).load())


# ------------------------------------------------------------ the mapping

def _mlp_keys(lay: Layout, prefix: str):
    """(pytree path, torch key, transpose) for every tensor of one mlp."""
    out = []
    step = 3 if lay.normed else 2
    for j in range(len(lay.hidden)):
        i = step * j
        out += [(("hidden", j, "w"), f"{prefix}{i}.weight", True),
                (("hidden", j, "b"), f"{prefix}{i}.bias", False)]
        if lay.normed:
            out += [(("hidden", j, "g"), f"{prefix}{i + 1}.weight", False),
                    (("hidden", j, "beta"), f"{prefix}{i + 1}.bias", False)]
    last = step * len(lay.hidden)
    if lay.normed:
        out += [(("out_g",), f"{prefix}{last}.weight", False),
                (("out_beta",), f"{prefix}{last}.bias", False)]
        last += 1
    out.append((("out_w",), f"{prefix}{last}.weight", True))
    if lay.out_bias:
        out.append((("out_b",), f"{prefix}{last}.bias", False))
    return out


def keys_of(layout):
    if isinstance(layout, ScorerLayout):
        return ([(("state",) + p, k, t) for p, k, t in _mlp_keys(layout.state, "state_encoder.net.")]
                + [(("action",) + p, k, t) for p, k, t in _mlp_keys(layout.action, "action_encoder.net.")]
                + [(("scorer",) + p, k, t) for p, k, t in _mlp_keys(layout.scorer, "scorer.net.")])
    return _mlp_keys(layout, "net.")


def _empty(layout):
    if isinstance(layout, ScorerLayout):
        return {"state": _empty(layout.state), "action": _empty(layout.action),
                "scorer": _empty(layout.scorer)}
    return {"hidden": [{} for _ in layout.hidden]}


def _put(tree, path, value):
    for p in path[:-1]:
        tree = tree[p]
    tree[path[-1]] = value


def _get(tree, path):
    for p in path:
        tree = tree[p]
    return tree


def from_state_dict(sd: dict, layout) -> dict:
    """torch state_dict (numpy or torch tensors) -> fp32 numpy param pytree."""
    keys = keys_of(layout)
    want = {k for _, k, _ in keys}
    if set(sd) != want:
        raise ValueError(f"keys differ: missing {sorted(want - set(sd))[:3]}, "
                         f"extra {sorted(set(sd) - want)[:3]}")
    tree = _empty(layout)
    for path, key, transpose in keys:
        v = np.asarray(sd[key].float().numpy() if hasattr(sd[key], "numpy") else sd[key],
                       np.float32)
        _put(tree, path, v.T.copy() if transpose else v)
    return tree


def to_state_dict(params: dict, layout) -> collections.OrderedDict:
    """param pytree -> numpy state_dict in torch's key order and layout."""
    out = collections.OrderedDict()
    for path, key, transpose in keys_of(layout):
        v = np.asarray(_get(params, path), np.float32)
        out[key] = v.T.copy() if transpose else v
    return out


# ----------------------------------------------------------- bundles

HEAD_FILES = ("play", "tichu", "grand", "schupf", "critic", "critic2")


def load_stem(stem, bundle: str = "v2_big") -> dict:
    """``<stem>_<head>.pt`` files -> ``{head: params}`` for every file present."""
    layouts = BUNDLES[bundle]
    out = {}
    for head in HEAD_FILES:
        path = Path(f"{stem}_{head}.pt")
        if path.exists():
            out[head] = from_state_dict(read_pt(path), layouts[head])
    return out


def save_stem(params: dict, stem, bundle: str = "v2_big") -> None:
    """Write ``{head: params}`` as torch ``.pt`` files ``eval/simulate.py`` loads."""
    import torch
    layouts = BUNDLES[bundle]
    for head, p in params.items():
        sd = to_state_dict(p, layouts[head])
        torch.save(collections.OrderedDict((k, torch.from_numpy(np.array(v))) for k, v in sd.items()),
                   f"{stem}_{head}.pt")
