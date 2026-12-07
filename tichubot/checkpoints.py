"""Lookup for the short model names defined in ``checkpoints/models.py``.

Everything that takes a model on the command line goes through :func:`resolve`,
so ``--bc bc`` works as well as ``--bc checkpoints/bc_2_loss_0.7497.pt`` and the
loss-suffixed filenames only ever have to be typed once, in the registry.

The registry is read out of the checkpoint folder by path rather than imported.
It lives next to the ``.pt`` files it names — which is the point, the two are
edited together — and that folder is not a package, nor is it on ``sys.path``
when a script is run from anywhere but the repo root.

    python -m tichubot.checkpoints     # what is defined, and what is on disk
"""
from __future__ import annotations

import argparse
import importlib.util
import re
from collections import defaultdict
from pathlib import Path

REGISTRY_FILE = "models.py"

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_cache: dict[str, str] | None = None

# The four heads a run (``rl.ppo``'s ``save_heads``) trains and saves together,
# plus the two critics saved alongside them.
SAVED = {"grand", "schupf", "tichu", "play", "critic", "critic2"}
# What a save has to hold to count as one a run can be continued from. critic2
# is outside it because every checkpoint written before the second critic existed
# is otherwise unresumable, and a missing one costs only a cold start.
REQUIRED = SAVED - {"critic2"}
# The seventh file: the optimiser state a resume also wants.
OPT_STATE = "opt"
# What a run banner calls a path that is not there.
COLD_START = {"critic": "cold (zeroed output layer)",
              "critic2": "cold (zeroed output layer)",
              "opt": "fresh Adam moments and entropy floor"}

# The three decisions a play policy does not cover, named as rl.ppo names them
# when it saves a run — one file per head, sharing a stem with the play head.
AUX_KINDS = ("schupf", "tichu", "grand")
RUN_SUFFIX = "_play.pt"
# What a play policy that is not a run falls back to: the heads train_aux_bc.py
# trained on the same logs the bc/iql policies come from.
SUPERVISED_AUX = {"schupf": "aux_schupf", "tichu": "aux_tichu",
                  "grand": "aux_grand_tichu"}


def checkpoint_dir() -> Path:
    """``checkpoints/`` under the working directory if there is one, else the repo's.

    The cwd comes first because that is where training writes: a run started in
    a scratch directory should resolve names against its own checkpoints, not
    against the ones sitting in the source tree.
    """
    local = Path.cwd() / "checkpoints"
    return local if local.is_dir() else _PROJECT_ROOT / "checkpoints"


def registry(reload: bool = False) -> dict[str, str]:
    """``{name: filename}`` from ``checkpoints/models.py``, or ``{}`` if absent.

    A missing registry is not an error — the folder is gitignored, so a fresh
    clone has neither the file nor any checkpoints to name.  Paths keep working.
    """
    global _cache
    if _cache is not None and not reload:
        return _cache
    path = checkpoint_dir() / REGISTRY_FILE
    models: dict[str, str] = {}
    if path.exists():
        spec = importlib.util.spec_from_file_location("tichu_checkpoints_registry", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        models = dict(getattr(module, "MODELS", {}))
    _cache = models
    return models


def names() -> list[str]:
    return sorted(registry())


def _looks_like_path(spec: str) -> bool:
    return spec.endswith(".pt") or "/" in spec or "\\" in spec


def resolve(spec: str) -> str:
    """Registry name, bare filename in ``checkpoints/``, or path -> a path.

    An unknown *name* raises instead of falling through to a path that does not
    exist: ``bcc`` is a typo, and the quiet alternative is an evaluation of an
    untrained model that looks like a real result.  A spec that does look like a
    path is handed back even when it is missing, because ``load_model`` prints a
    warning and carries on with random weights — that is the harness smoke test.
    """
    models = registry()
    if spec in models:
        return str(checkpoint_dir() / models[spec])
    if Path(spec).exists():
        return spec
    candidate = checkpoint_dir() / spec
    if candidate.exists():
        return str(candidate)
    if _looks_like_path(spec):
        return spec
    known = ", ".join(names()) or f"none defined in {checkpoint_dir() / REGISTRY_FILE}"
    raise ValueError(f"unknown model name {spec!r}; known names: {known}")


def ckpt_arg(spec: str) -> str:
    """``argparse`` ``type=``: resolve a name, or fail listing the known ones.

    Empty passes through — ``--bc ''`` is a real configuration (no warm start),
    not a missing argument.
    """
    if not spec:
        return ""
    try:
        return resolve(spec)
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err)) from err


def help_text(what: str = "checkpoint") -> str:
    """Help string for an argument that goes through :func:`ckpt_arg`."""
    known = ", ".join(names()) or "none defined"
    return f"{what}: a name from checkpoints/{REGISTRY_FILE} ({known}), or a path"


def table() -> str:
    """The registry as a listing, with the files that are not there marked."""
    models = registry()
    directory = checkpoint_dir()
    if not models:
        return f"no names defined in {directory / REGISTRY_FILE}"
    width = max(len(name) for name in models)
    lines = [f"{directory}:"]
    for name in sorted(models):
        missing = "" if (directory / models[name]).exists() else "   (missing)"
        lines.append(f"  {name:<{width}}  {models[name]}{missing}")
    return "\n".join(lines)


# ------------------------------------------------------- naming what a run writes

def run_stem(prefix: str, run: int | None) -> str:
    return prefix if run is None else f"{prefix}_r{run}"


def parse_run(spec: str, prefix: str) -> tuple[int | None, int] | None:
    """``(run, iters)`` for anything naming a save of *prefix*, else None."""
    base = Path(spec).name
    base = base[: -len(".pt")] if base.endswith(".pt") else base
    for name in SAVED | {OPT_STATE}:
        if base.endswith(f"_{name}"):
            base = base[: -len(name) - 1]
            break
    match = re.fullmatch(rf"{re.escape(prefix)}_(?:r(\d+)_)?(\d+)", base)
    if not match:
        return None
    run, iters = match.groups()
    return (int(run) if run is not None else None), int(iters)


def saved_runs(prefix: str, directory: Path) -> dict[tuple, set]:
    """``{(run, iters): {names present}}`` over everything *prefix* has written."""
    found: dict[tuple[int | None, int], set[str]] = defaultdict(set)
    for name in SAVED:
        for path in directory.glob(f"{prefix}_*_{name}.pt"):
            key = parse_run(path.name, prefix)
            if key is not None:
                found[key].add(name)
    return found


def latest_checkpoint(prefix: str, directory: Path) -> str | None:
    """The stem of the highest-numbered *complete* save, or None if there is none."""
    complete = [key for key, names in saved_runs(prefix, directory).items()
                if REQUIRED <= names]
    if not complete:
        return None
    run, iters = max(complete, key=lambda key: (key[1], -1 if key[0] is None else key[0]))
    return f"{run_stem(prefix, run)}_{iters}"


def next_run(prefix: str, directory: Path) -> int:
    """The first run number *prefix* has not used."""
    runs = [run for run, _ in saved_runs(prefix, directory) if run is not None]
    return max(runs, default=0) + 1


def resolve_start(paths: dict, resume: str, prefix: str,
                  directory: Path) -> tuple[dict, str, int]:
    """``(warm-start paths, checkpoint prefix, iteration to count from)``.

    *paths* is ``{kind: spec}`` as the caller wants it warm started, before
    ``--resume`` is applied.
    """
    stem = resume
    if stem == "auto":
        stem = latest_checkpoint(prefix, directory) or ""
        if not stem:
            print(f"--resume: no complete {prefix} checkpoint under {directory}"
                  f" - starting a new run from the warm starts")
    if stem:
        base = Path(stem) if Path(stem).parent != Path(".") else directory / stem
        paths = {name: f"{base}_{name}.pt" for name in paths}

    found = parse_run(paths["play"], prefix) if paths.get("play") else None
    if found is None:
        return paths, run_stem(prefix, next_run(prefix, directory)), 0
    if not paths.get("opt") and paths["play"].endswith("_play.pt"):
        paths["opt"] = f"{paths['play'][: -len('_play.pt')]}_{OPT_STATE}.pt"
    run, start_iter = found
    tip = max((iters for saved, iters in saved_runs(prefix, directory) if saved == run),
              default=start_iter)
    if run is None or tip > start_iter:
        run = next_run(prefix, directory)
    return paths, run_stem(prefix, run), start_iter


def run_paths(spec: str, kinds) -> dict[str, str]:
    """The per-*kind* checkpoint filenames a run named *spec* saved together."""
    return {kind: f"{spec}_{kind}.pt" for kind in kinds}


# --------------------------------------------------------------- loading/saving

def load_head(build, path: str, device: str | None = None):
    """*build*'s network, warm started from *path*, strictly.

    Strictly: a file that exists and is not this model type raises
    :class:`~tichubot.rl.models.model_type.CheckpointMismatch` rather than being
    absorbed.  A path that is *missing* is only a warning — that is how the
    harness smoke tests run with no checkpoints on disk at all.

    *device* None leaves the model where it was built, on the CPU.
    """
    import torch
    from tichubot.rl.models.model_type import load_into
    model = build()
    if Path(path).exists():
        load_into(model, path)
    else:
        print(f"!! {path} not found - using an untrained model (harness smoke test)")
    return model if device is None else model.to(device)


def to_host(value):
    """*value* with every tensor in it copied to the CPU, containers and all.

    A checkpoint is written to be read anywhere, and ``torch.save`` keeps the
    device a tensor was on.  For CUDA that is only untidy -- ``map_location``
    undoes it, and every loader here passes one.  For XLA it is worse: the
    tensors are lazy, so saving them is both a materialisation at an arbitrary
    point and a file no box without a TPU can open.  So the copy happens here,
    once, rather than in each of the two callers.
    """
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu")
    if isinstance(value, dict):
        return {k: to_host(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_host(v) for v in value]
    # Plain tuples rather than ``type(value)(...)``: a namedtuple's constructor
    # takes its fields positionally and would raise on a generator.  Nothing in
    # an optimiser state dict is one, and this is the cheaper thing to be sure of.
    if isinstance(value, tuple):
        return tuple(to_host(v) for v in value)
    return value


def save_state_dicts(modules: dict, prefix: str, tag, directory: Path) -> None:
    """One bare state_dict per named module, under ``<prefix>_<tag>_<name>.pt``."""
    import torch
    directory.mkdir(exist_ok=True)
    for name, module in modules.items():
        torch.save(to_host(module.state_dict()),
                   directory / f"{prefix}_{tag}_{name}.pt")


def save_train_state(state: dict, prefix: str, tag, directory: Path) -> None:
    """*state* (whatever a resume needs that is not a weight) under one file."""
    import torch
    directory.mkdir(exist_ok=True)
    torch.save(to_host(state), directory / f"{prefix}_{tag}_{OPT_STATE}.pt")


def load_train_state(path: str) -> dict | None:
    """The dict :func:`save_train_state` wrote, or None if *path* is empty/missing."""
    if not path or not Path(path).exists():
        return None
    import torch
    return torch.load(path, map_location="cpu")


# ------------------------------------------------------------------- run lookup

def _run_number(base: str) -> int:
    """The iteration count a run's stem ends in, or -1 when it has none."""
    tail = base.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else -1


def run_bases(prefix: str = "") -> list[str]:
    """The saved runs on disk: every ``<base>_play.pt`` in the checkpoint folder.

    A run is what ``rl.ppo``'s ``save_heads`` writes — the four heads under one
    stem — and the play head is what identifies it, the other three being
    optional as far as this module is concerned.
    """
    directory = checkpoint_dir()
    return sorted(path.name[: -len(RUN_SUFFIX)]
                  for path in directory.glob(f"{prefix}*{RUN_SUFFIX}"))


def latest_run(prefix: str) -> str | None:
    """The highest-numbered ``<prefix>_<n>`` run on disk: ``ppo`` -> ``ppo_400``."""
    numbered = [base for base in run_bases(f"{prefix}_") if _run_number(base) >= 0]
    return max(numbered, key=_run_number) if numbered else None


def resolve_run(spec: str) -> str | None:
    """The run *spec* names — itself if it is one, else its latest — or None.

    ``ppo_400``, ``ppo_400_play`` and ``ppo_400_play.pt`` are all that run.
    Registry names are never read as runs: models.py is the deliberate name and
    wins over a file that happens to share a stem.  Nor is anything with a
    directory in it, which names one file and not a folder full of siblings.
    """
    if spec in registry() or "/" in spec or "\\" in spec:
        return None
    base = spec[: -len(".pt")] if spec.endswith(".pt") else spec
    base = base[: -len("_play")] if base.endswith("_play") else base
    if (checkpoint_dir() / f"{base}{RUN_SUFFIX}").exists():
        return base
    return latest_run(spec)


def checkpoint_path(spec: str) -> str:
    """:func:`resolve`, widened to accept a bare stem.

    ``resolve`` takes a registry name, a filename in the checkpoint folder or a
    path; adding the extension means every file in that folder can also be named
    without it — ``bc_1_loss_0.5720``, ``ppo_400_schupf`` — so a checkpoint is
    usable whether or not models.py gives it a short name.
    """
    if spec not in registry():
        for candidate in (Path(f"{spec}.pt"), checkpoint_dir() / f"{spec}.pt"):
            if candidate.exists():
                return str(candidate)
    return resolve(spec)


def _on_disk(spec: str) -> bool:
    """Whether *spec* names a checkpoint that is actually there."""
    try:
        return Path(checkpoint_path(spec)).exists()
    except ValueError:  # a name in neither the registry nor the folder
        return False


def aux_specs(play_spec: str, builtin_actors) -> dict[str, str]:
    """The schupf/tichu/grand specs that come with a play policy.

    A run's own heads when it saved them, *builtin_actors*'s own when the play
    side is one, and the supervised heads otherwise — falling back to ``rule``
    for anything that is not on disk, which is what keeps a fresh clone with no
    checkpoints able to run the harness.
    """
    if play_spec in builtin_actors:
        return {kind: play_spec for kind in AUX_KINDS}
    run = resolve_run(play_spec)
    picked = {}
    for kind in AUX_KINDS:
        own = f"{run}_{kind}" if run else None
        if own and _on_disk(own):
            picked[kind] = own
        elif _on_disk(SUPERVISED_AUX[kind]):
            picked[kind] = SUPERVISED_AUX[kind]
        else:
            picked[kind] = "rule"
    return picked


def main() -> None:
    print(table())


if __name__ == "__main__":
    main()
