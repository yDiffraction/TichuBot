"""Save/resume: one directory per save, ``<prefix>_<iter>/``.

``params.npz``, ``opt.npz`` and ``snapshot.npz`` hold pytree leaves under their
key paths; ``state.json`` the iteration, entropy floor and config. Loading
fills a template pytree (fresh params / ``opt.init``), so shapes and the
optimiser's structure are checked rather than unpickled.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import jax
import numpy as np


def _flat(tree) -> dict:
    leaves = jax.tree_util.tree_flatten_with_path(tree)[0]
    return {jax.tree_util.keystr(path): np.asarray(jax.device_get(x)) for path, x in leaves}


def _fill(template, arrays) -> object:
    paths, treedef = jax.tree_util.tree_flatten_with_path(template)
    out = []
    for path, x in paths:
        key = jax.tree_util.keystr(path)
        if key not in arrays:
            raise KeyError(f"checkpoint lacks {key}")
        a = arrays[key]
        if a.shape != np.shape(x) or a.dtype != np.asarray(x).dtype:
            raise ValueError(f"{key}: saved {a.dtype}{a.shape}, expected "
                             f"{np.asarray(x).dtype}{np.shape(x)}")
        out.append(a)
    return jax.tree_util.tree_unflatten(treedef, out)


def save(directory, prefix: str, it: int, *, params, opt_states, snapshot, state: dict) -> Path:
    path = Path(directory) / f"{prefix}_{it}"
    path.mkdir(parents=True, exist_ok=True)
    np.savez(path / "params.npz", **_flat(params))
    np.savez(path / "opt.npz", **_flat(opt_states))
    np.savez(path / "snapshot.npz", **_flat(snapshot))
    (path / "state.json").write_text(json.dumps(state | {"iter": it}, indent=1))
    return path


def load(path, *, params, opt_states, snapshot):
    """``(params, opt_states, snapshot, state)`` filled into the given templates."""
    path = Path(path)
    read = lambda name: dict(np.load(path / name))
    return (_fill(params, read("params.npz")), _fill(opt_states, read("opt.npz")),
            _fill(snapshot, read("snapshot.npz")),
            json.loads((path / "state.json").read_text()))


def latest(directory, prefix: str) -> Path | None:
    """The highest-numbered complete save of *prefix*, or None."""
    found = []
    for p in Path(directory).glob(f"{prefix}_*"):
        m = re.fullmatch(rf"{re.escape(prefix)}_(\d+)", p.name)
        if m and (p / "state.json").exists():
            found.append((int(m.group(1)), p))
    return max(found)[1] if found else None
