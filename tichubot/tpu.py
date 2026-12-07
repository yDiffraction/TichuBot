"""Reaching a TPU, for the places that have to ask.

``torch_xla`` is a separate package rather than a ``torch`` submodule, so unlike
``torch.xpu`` there is nothing to ``getattr`` for: the import either works or the
wheel does not have it, and a wheel that does not have it must go on behaving
exactly as it did.  That makes "is there a TPU here" a try/except, which is the
kind of thing that gets written four slightly different ways if it is not written
once.

The askers:

* :func:`xla_available` -- :func:`~tichubot.rl.iql.resolve_device` and
  :func:`~tichubot.eval.simulate.resolve_device`, which pick where a run lands,
  and :func:`~tichubot.env.distributed.setup`, which picks its collective
  backend.
* :func:`mark_step` -- the tick loop in :mod:`tichubot.env.tensor_env` and the
  three update loops in :mod:`tichubot.rl.ppo.ppo`, which have to close a graph
  they would otherwise go on extending.
* :func:`xla_device` -- :class:`~tichubot.env.distributed.Dist`, which needs the
  one device this process owns rather than an index into a list it does not have.
* :func:`wait_device_ops` and :func:`set_matmul_precision` -- the probe and the
  run banner.

This module sits below all of them and imports nothing from the package, so none
of them import each other to get at it.
"""
from __future__ import annotations

import os

__all__ = ["STATIC_SHAPE_DEVICES", "clear_process_topology",
           "compile_cache_tag", "compiles_per_shape", "init_compile_cache", "manual_seed", "mark_step", "randperm",
           "runtime_initialized",
           "set_matmul_precision", "wait_device_ops", "xla_available",
           "xla_device"]

#: Device types that compile a fresh program for every tensor shape they meet.
#: The one property the rest of the run has to know about a TPU, and the reason
#: every data-dependent size on the tensor path is rounded up to a bucket there
#: -- see :class:`~tichubot.env.tensor_env._TickGraphs` for the rollout's half
#: and ``rl/ppo/tensor_ppo.py`` for the update's.
STATIC_SHAPE_DEVICES = ("xla",)


def compiles_per_shape(device) -> bool:
    """Whether a run on *device* pays a compile every time a shape moves.

    Asked of the device rather than threaded down from a flag, because it is a
    fact about the silicon and not a choice the caller makes.  Every function
    that reads it still takes an override, so a CPU test can exercise the padded
    path without a TPU.
    """
    import torch
    return torch.device(str(device)).type in STATIC_SHAPE_DEVICES

#: ``torch_xla`` once it has been looked for, or False.  Resolved on first use
#: rather than at import: :func:`mark_step` is called once per tick, and while a
#: repeated ``import`` is only a ``sys.modules`` lookup, a repeated *failed* one
#: is an ImportError raised and caught several hundred times an iteration on
#: every box that is not a TPU.
_XLA: object = None


def _torch_xla():
    """The ``torch_xla`` package, or False on a wheel without it."""
    global _XLA
    if _XLA is None:
        try:
            import torch_xla
            _XLA = torch_xla
        except Exception:
            _XLA = False
    return _XLA


#: ``PJRT_DEVICE`` values that are not a TPU.  Importing torch_xla *sets* that
#: variable -- ``_maybe_select_default_device`` runs at the bottom of its
#: ``__init__`` and falls back to "CPU" -- so the question below cannot be "is it
#: set", which it always is once the import has happened.  The two accelerators
#: are here because torch_xla can drive a card as well, and a card reached that
#: way is not the one this package means: ``resolve_device`` hands back native
#: ``cuda`` long before it asks, so a run that answered yes here would put its
#: tensors on one backend and its collectives on another.
_NOT_A_TPU = ("", "CPU", "CUDA", "ROCM")


def xla_available() -> bool:
    """Whether this interpreter can reach a TPU through ``torch_xla``.

    A TPU, not merely an XLA device.  The three callers are picking where a run
    lands (:func:`~tichubot.rl.iql.resolve_device`,
    :func:`~tichubot.eval.simulate.resolve_device`) and which collective backend
    it takes (:func:`~tichubot.env.distributed.setup`), and on a box with the
    wheel but no chip the honest answer to all three is no: XLA's own CPU backend
    is not what ``auto`` is looking for, and routing a CPU run through the
    compiler is a silent order-of-magnitude, not a fallback.  ``--device xla``
    spelled out still means what it says -- a named device is handed back
    untouched by both resolvers.

    The lookup itself reads an environment variable and does not open the
    runtime, which is what makes it safe to ask before the process group exists.
    """
    try:
        import torch_xla.runtime as xr
    except Exception:
        return False
    try:
        return (xr.device_type() or "") not in _NOT_A_TPU
    except Exception:
        return False


def runtime_initialized() -> bool:
    """Whether this process has already brought the XLA computation client up.

    Worth asking before anything that has to happen *first* -- the TPU topology
    the multi-process launch depends on is read once, when the client is built,
    and setting it afterwards is setting it too late.  The call itself does not
    initialise anything, which is the whole point of it.
    """
    xla = _torch_xla()
    if xla is False:
        return False
    try:
        return bool(xla._XLAC._xla_runtime_is_initialized())
    except Exception:
        return False


#: The per-process half of the TPU topology.  torch_xla writes all six with
#: ``setdefault`` in ``configure_topology``, which the ``xla://`` rendezvous and
#: ``xmp.spawn`` both reach -- so a value already in the environment wins, and
#: the placement the launcher computed is silently dropped.
_PLACEMENT_VARS = ("TPU_PROCESS_ADDRESSES", "TPU_PROCESS_PORT",
                   "TPU_VISIBLE_CHIPS", "TPU_VISIBLE_DEVICES",
                   "TPU_PROCESS_BOUNDS", "TPU_CHIPS_PER_PROCESS_BOUNDS",
                   "CLOUD_TPU_TASK_ID", "PJRT_LOCAL_PROCESS_RANK",
                   "PJRT_LOCAL_PROCESS_COUNT")

#: Three of those are also *inputs* to the topology lookup, under a host-wide
#: name: ``build_tpu_env_from_vars`` reads the process spelling first and the
#: host one as a fallback.  Move the value across rather than dropping it, so a
#: box that only spells them the process way still describes itself.
_HOST_SPELLING = {"TPU_PROCESS_BOUNDS": "TPU_HOST_BOUNDS",
                  "TPU_CHIPS_PER_PROCESS_BOUNDS": "TPU_CHIPS_PER_HOST_BOUNDS",
                  "CLOUD_TPU_TASK_ID": "TPU_WORKER_ID"}


def clear_process_topology() -> list[str]:
    """Drop a pre-set single-process TPU placement.  Returns what it dropped.

    Kaggle's TPU image ships the one-process-owns-the-board placement in the
    environment -- ``TPU_PROCESS_ADDRESSES=local`` and friends -- which is right
    for a notebook and wrong for every rank of a multi-process run.  Because
    torch_xla sets its own with ``setdefault``, the pre-set value is not
    overwritten but obeyed: the launcher computes eight ports and one address,
    libtpu is handed a process grid of eight and an address list of one, and the
    rank aborts with ``Expected 8 worker addresses, got 1``.

    Has to run before anything opens the runtime, in every process -- torchrun
    hands each child a copy of the parent's environment, so clearing it once in
    the launcher does not reach them.
    """
    dropped = []
    for name in _PLACEMENT_VARS:
        value = os.environ.pop(name, None)
        if value is None:
            continue
        dropped.append(name)
        host = _HOST_SPELLING.get(name)
        if host and host not in os.environ:
            os.environ[host] = value
    return dropped


def _dist_version(*names) -> str:
    from importlib.metadata import PackageNotFoundError, version
    for name in names:
        try:
            return version(name)
        except PackageNotFoundError:
            pass
    return "unknown"


def _chip() -> str:
    """TPU generation without opening the runtime, e.g. ``v5e`` for v5e-1 and v5e-8."""
    kind = os.environ.get("TPU_ACCELERATOR_TYPE", "")
    if not kind:
        try:
            from torch_xla._internal import tpu as _tpu
            kind = _tpu.get_tpu_env().get("ACCELERATOR_TYPE", "") or f"v{_tpu.version()}"
        except Exception:  # noqa: BLE001
            kind = "tpu"
    kind = kind.rsplit("-", 1)[0] if kind.rsplit("-", 1)[-1].isdigit() else kind
    return kind.replace("litepod", "e")     # v5litepod-8 and v5e-1 are the same chip


def compile_cache_tag() -> str:
    """Subdirectory name that keeps executables of different stacks apart.

    Excludes the chip count, so a v5e-8 rank and a v5e-1 run share the graphs they have in common.
    """
    import re
    import torch
    tag = (f"{_chip()}-torch{torch.__version__.split('+')[0]}-xla{_dist_version('torch_xla', 'torch-xla')}"
           f"-libtpu{_dist_version('libtpu', 'libtpu-nightly')}")
    return re.sub(r"[^A-Za-z0-9._-]", "_", tag)


def init_compile_cache(root, readonly: bool = False) -> str | None:
    """Persist XLA compiles under ``root/<compile_cache_tag()>``; returns that path or None.

    Has to run before the runtime opens.  Under torchrun only rank 0 should write.
    """
    if _torch_xla() is False or runtime_initialized():
        return None
    try:
        import torch_xla.runtime as xr
        path = os.path.join(str(root), compile_cache_tag())
        os.makedirs(path, exist_ok=True)
        xr.initialize_cache(path, readonly=readonly)
    except Exception as err:  # noqa: BLE001
        print(f"[tpu] no compile cache: {type(err).__name__}: {err}", flush=True)
        return None
    return path


def xla_device() -> str:
    """The one XLA device this process owns, e.g. ``"xla:0"``.

    Under PJRT a process is bound to a single chip before it starts and sees it
    as ``xla:0`` whatever its global ordinal is, which is why
    :meth:`~tichubot.env.distributed.Dist.device` must not append a local rank
    the way it does for CUDA.

    The spelling is chosen by *presence* and the call is made once, deliberately.
    A failed PJRT initialisation poisons the process: ``GetComputationClient``
    flips its "initialised" flag before it builds the client, so if the build
    raises, the *next* touch of any XLA device re-enters it and dies on
    ``InitializeComputationClient() can only be called once`` -- a C++ CHECK,
    which is a SIGABRT and not something a caller can catch.  Wrapping this in a
    try/except and reaching for the other spelling turns one legible Python
    traceback into that abort, so there is no except here: whatever went wrong
    the first time is what the caller gets to see.
    """
    xla = _torch_xla()
    if xla is False:
        return "xla"
    get = getattr(xla, "device", None)
    if get is None:                             # torch_xla < 2.3 spells it in xm
        import torch_xla.core.xla_model as xm
        get = xm.xla_device
    return str(get())


def mark_step() -> None:
    """Close the current XLA graph and hand it to the compiler; a no-op elsewhere.

    XLA is lazy: operations accumulate into a graph and nothing runs until
    something forces it.  Left alone, the thing that forces it is the first host
    read -- which on the tensor path is a long way downstream of the tick that
    built it, so the graph grows across ticks until compiling it dominates.  A
    mark at the tick boundary keeps the unit of compilation one tick, which under
    the padding (see :class:`~tichubot.env.tensor_env._TickGraphs`) is also the
    same shape every time and so compiled once.

    The update loops want it for the same reason and for a sharper one: nothing
    there reads to the host until after every epoch, so without a mark the whole
    ``epochs x minibatches`` nest is one graph.

    ``torch_xla.sync`` is the 2.x spelling; ``xm.mark_step`` is the old one and
    is deprecated rather than gone, so both are tried.
    """
    xla = _torch_xla()
    if xla is False:
        return
    sync = getattr(xla, "sync", None)
    if sync is not None:
        sync()
        return
    import torch_xla.core.xla_model as xm
    xm.mark_step()


def manual_seed(seed: int, device) -> None:
    """``torch.manual_seed``, plus XLA's own device generator when *device* is one.

    torch_xla keeps a per-device seed (default 101) that is set through
    ``xm.set_rng_state``, so the torch call alone is not enough there.
    """
    import torch
    torch.manual_seed(seed)
    if torch.device(str(device)).type != "xla" or _torch_xla() is False:
        return
    import torch_xla.core.xla_model as xm
    xm.set_rng_state(seed, device=str(device))


def randperm(n: int, device):
    """``torch.randperm``, spelled as an argsort of uniforms on XLA.

    torch_xla lowers ``randperm`` to a Fisher-Yates loop over an ``s64`` ``rng``,
    which the TPU's X64 rewrite does not implement, so the step fails to compile.
    """
    import torch
    if torch.device(str(device)).type not in STATIC_SHAPE_DEVICES:
        return torch.randperm(n, device=device)
    # ``+ 0``: see tensor_env._ask_opening on sort outputs handed to a slice.
    return torch.argsort(torch.rand(n, device=device)) + 0


def wait_device_ops() -> None:
    """Block until the TPU has drained; a no-op elsewhere.

    ``torch.xla`` does not exist, so the ``getattr(torch, kind).synchronize``
    the probe uses for CUDA and XPU finds nothing here and reports a drain of
    zero -- which is the probe's verdict for "host-bound" and would be wrong for
    the one reason the probe exists to avoid.
    """
    if _torch_xla() is False:
        return
    import torch_xla.core.xla_model as xm
    xm.wait_device_ops()


def set_matmul_precision(precision: str = "highest") -> str:
    """Ask XLA for *precision* on float32 matmuls; the name it took, or "".

    Worth being explicit about, because the default is the one that quietly
    breaks this run.  A TPU's matrix unit is a bfloat16 one, and torch_xla
    lowers a float32 matmul to a *single* bfloat16 pass unless told otherwise --
    so a float32 play head on a TPU computes the same policy a bfloat16 one
    would, which ``rl/models/action_scoring.py`` measures at 5% total variation
    away from float32 and a different greedy move on one decision in six.
    ``"highest"`` is the six-pass lowering that reproduces float32.

    Returns "" off a TPU or on a wheel too old to have the knob, so the caller
    can say which it got rather than assume.
    """
    if _torch_xla() is False:
        return ""
    try:
        import torch_xla.backends as backends
    except ImportError:
        return ""
    setter = getattr(backends, "set_mat_mul_precision", None)
    if setter is None:
        return ""
    setter(precision)
    return precision


if __name__ == "__main__":
    print(compile_cache_tag())
