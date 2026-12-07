"""``torch.cuda.set_sync_debug_mode`` for the devices that do not have one.

CUDA implements sync detection in the kernels themselves — ``warn_or_error_on_sync``
calls sprinkled through ``c10/cuda`` and ``aten/src/ATen/native/cuda`` — so on a
CUDA box :func:`set_sync_debug_mode` here is a thin forward to the real thing and
costs an enum check.  ``torch.xpu`` has no equivalent: the XPU kernels
(``intel/torch-xpu-ops``) carry no such call sites, so there is nothing to switch
on and the only way to see a sync from Python is to intercept the aten ops known
to force a device-to-host round trip.  That is what :class:`SyncDebugMode` does,
and it is why this module exists at all.

The two are not the same instrument and should not be confused for one.  The
native path is free and is what :class:`~tichubot.rl.ppo.probe.Probe` turns on
inside its deep window.  The dispatch path costs a Python frame per aten op — on
the tensor tick that is a couple of thousand frames a tick — so it is a *manual*
tool: run it once over a wave to find a sync nobody knew about, then take it back
out.  Stacking it under the profiler would measure the instrument rather than the
run.

Default mode is "collect": nothing is raised and nothing is printed while the
model runs.  Each sync is tallied **and timed** by call site — the time is the
point, because a sync that costs nothing is a sync the card had already caught up
with, and one that costs milliseconds is the run waiting.

    from tichubot.rl.ppo.sync_debug import sync_debug_mode, report

    with sync_debug_mode(device_type="xpu"):     # non-blocking
        for batch in loader:
            train_one_step(batch)
    report()

    # or let it print itself on exit:
    with sync_debug_mode(device_type="xpu", report_on_exit=True):
        train_one_step()

    # still available when you want a stack trace at the first offender:
    with sync_debug_mode("error", device_type="xpu"):
        train_one_step()
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from collections import defaultdict

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

__all__ = [
    "SyncDebugMode",
    "sync_debug_mode",
    "set_sync_debug_mode",
    "native_sync_debug",
    "report",
    "get_syncs",
    "reset",
]


def _op(name, overload="default"):
    """Resolve an aten overload by name, tolerating version differences."""
    packet = getattr(torch.ops.aten, name, None)
    return getattr(packet, overload, None) if packet is not None else None


# Ops whose output shape or value depends on device data, so the host must wait.
_SYNC_OPS = {
    op: reason
    for op, reason in [
        (_op("_local_scalar_dense"), ".item() / int() / float() / bool()"),
        (_op("nonzero"), "nonzero (output size depends on data)"),
        (_op("masked_select"), "boolean mask indexing"),
        (_op("_unique2"), "unique"),
        (_op("unique_dim"), "unique(dim=...)"),
        (_op("unique_consecutive"), "unique_consecutive"),
        (_op("bincount"), "bincount (output size depends on max value)"),
        (_op("equal"), "equal (returns a Python bool)"),
        (_op("repeat_interleave", "Tensor"), "repeat_interleave with tensor repeats"),
        (_op("item"), ".item()"),
        (_op("_assert_async"), "async assert (device-side check)"),
    ]
    if op is not None
}

_COPY_OPS = {op for op in (_op("_to_copy"), _op("copy_")) if op is not None}

_TORCH_DIR = os.path.dirname(os.path.abspath(torch.__file__))
_SELF = os.path.abspath(__file__)

# (filename, lineno, function, reason) -> [count, seconds]
_TALLY: dict[tuple, list] = defaultdict(lambda: [0, 0.0])


def _user_frame():
    """First frame outside torch internals and this file."""
    frame = sys._getframe(1)
    while frame is not None:
        name = frame.f_code.co_filename
        if not name.startswith(_TORCH_DIR) and os.path.abspath(name) != _SELF:
            return name, frame.f_lineno, frame.f_code.co_name
        frame = frame.f_back
    return "<unknown>", 0, ""


def _devices(args, kwargs):
    flat, _ = tree_flatten((args, kwargs))
    return {a.device.type for a in flat if isinstance(a, torch.Tensor)}


class SyncDebugMode(TorchDispatchMode):
    """Detect operations that force a device-to-host synchronization.

    mode:
        "collect" (default) — tally silently, never interrupt.  Non-blocking.
        "warn"              — emit a UserWarning per unique call site.
        "error"             — raise RuntimeError at the first sync.
    """

    def __init__(self, mode="collect", device_type="xpu", report_on_exit=False):
        if mode not in ("collect", "warn", "error"):
            raise ValueError("mode must be 'collect', 'warn' or 'error'")
        super().__init__()
        self.mode = mode
        self.device_type = device_type
        self.report_on_exit = report_on_exit

    def __exit__(self, *exc):
        out = super().__exit__(*exc)
        if self.report_on_exit and exc[0] is None:
            report()
        return out

    def _record(self, reason, seconds):
        filename, lineno, func = _user_frame()
        key = (filename, lineno, func, reason)
        first_time = key not in _TALLY
        entry = _TALLY[key]
        entry[0] += 1
        entry[1] += seconds

        if self.mode == "error":
            raise RuntimeError(
                f"called a synchronizing {self.device_type.upper()} operation: "
                f"{reason} (at {filename}:{lineno} in {func})"
            )
        if self.mode == "warn" and first_time:
            warnings.warn(
                f"synchronizing {self.device_type.upper()} operation: {reason} "
                f"(at {filename}:{lineno} in {func})",
                stacklevel=4,
            )

    def _reason(self, func, args, kwargs):
        """Why this call is a sync, or None if it is not one."""
        reason = _SYNC_OPS.get(func)
        if reason is not None:
            return reason
        if func not in _COPY_OPS:
            return None
        # Device -> host copies block unless the host side is pinned.
        dst = kwargs.get("device")
        if dst is None and args and isinstance(args[0], torch.Tensor):
            dst = args[0].device                       # copy_(dst, src)
            is_d2h = (dst.type == "cpu" and len(args) > 1
                      and isinstance(args[1], torch.Tensor)
                      and args[1].device.type == self.device_type)
        else:
            is_d2h = dst is not None and torch.device(dst).type == "cpu"
        if is_d2h and not kwargs.get("non_blocking", False):
            return "blocking D2H copy (.cpu() / .numpy() / print)"
        return None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if self.device_type not in _devices(args, kwargs):
            return func(*args, **kwargs)

        reason = self._reason(func, args, kwargs)
        if reason is None:
            return func(*args, **kwargs)
        # Timed around the call, because how long the host sat here is the
        # number that says whether the card was behind or already idle.
        start = time.perf_counter()
        out = func(*args, **kwargs)
        self._record(reason, time.perf_counter() - start)
        return out


def sync_debug_mode(mode="collect", device_type="xpu", report_on_exit=False):
    """Context manager. Defaults to non-blocking collection."""
    return SyncDebugMode(mode, device_type, report_on_exit)


def get_syncs():
    """Raw tally: ``{(file, line, function, reason): (count, seconds)}``."""
    return {key: tuple(value) for key, value in _TALLY.items()}


def reset():
    """Clear the tally, e.g. to skip warmup iterations."""
    _TALLY.clear()


def report(limit=25, file=None):
    """Print collected syncs, costliest call site first."""
    out = file or sys.stdout
    if not _TALLY:
        print("no device synchronizations recorded", file=out)
        return

    total = sum(count for count, _ in _TALLY.values())
    seconds = sum(spent for _, spent in _TALLY.values())
    print(f"\n{total} synchronization(s) costing {seconds:.3f}s "
          f"across {len(_TALLY)} call site(s):", file=out)
    ranked = sorted(_TALLY.items(), key=lambda kv: -kv[1][1])
    for (filename, lineno, func, reason), (count, spent) in ranked[:limit]:
        print(f"  {count:>7} x {1000 * spent / max(count, 1):>7.2f} ms "
              f"= {spent:>7.3f}s  {reason}", file=out)
        print(f"           {filename}:{lineno} in {func}", file=out)
    if len(_TALLY) > limit:
        print(f"  ... and {len(_TALLY) - limit} more call site(s)", file=out)


def native_sync_debug(device, mode: str):
    """CUDA's own detector, or False where there is none to ask for.

    Free where it exists — the check lives in the kernels rather than in a Python
    dispatch frame — which is what makes it usable inside a measurement window,
    unlike :class:`SyncDebugMode`.  Returns whether it was actually set, so the
    caller knows whether it has anything to restore.
    """
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        torch.cuda.set_sync_debug_mode(mode)
    except Exception:                          # pragma: no cover - build specific
        return False
    return True


_GLOBAL = None


def set_sync_debug_mode(debug_mode, device_type="xpu"):
    """Mirror of ``torch.cuda.set_sync_debug_mode``, plus a 'collect' level.

    'default' | 'collect' | 'warn' | 'error'
    """
    global _GLOBAL
    if isinstance(debug_mode, int):
        debug_mode = ["default", "warn", "error"][debug_mode]
    if _GLOBAL is not None:
        _GLOBAL.__exit__(None, None, None)
        _GLOBAL = None
    if debug_mode != "default":
        _GLOBAL = SyncDebugMode(debug_mode, device_type)
        _GLOBAL.__enter__()


if __name__ == "__main__":
    from tichubot.rl.iql import resolve_device

    dev = resolve_device("auto")
    x = torch.arange(10, device=dev)
    with sync_debug_mode(device_type=torch.device(dev).type, report_on_exit=True):
        for _ in range(3):
            y = (x * 2).sum()   # fine, stays on device
            _ = y.item()        # tallied
            _ = x[x > 4]        # tallied
            _ = x.cpu()         # tallied
