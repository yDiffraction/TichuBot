"""Where a tensor-path iteration's time goes, and whether the card is the reason.

The tensor path is believed to be **host-bound** — a tick is a few hundred small
kernels, and the card finishes each one long before the host has queued the next,
so the ceiling is dispatches per tick and not FLOPs.  That belief has until now
rested on an inference from CPU utilisation, and CPU utilisation cannot carry it,
because **a device sync spins**.  Measured on an Arc iGPU:

    enqueue 60 matmuls : wall=  18.62 ms  cpu=  31.25 ms
    blocking .item()   : wall= 715.22 ms  cpu= 703.12 ms

703 of the 715 ms spent *waiting for the card* is charged to the process as CPU
time.  A core pinned at 100% is therefore equally consistent with "busy issuing
kernels" and "busy spinning on a stalled card", and those two call for opposite
fixes: the first wants fewer dispatches, the second wants a bigger batch.  Nothing
in a run said which it was.  That is what this module is for.

The two tiers
-------------

``--probe basic`` is timers and counters only — a ``perf_counter`` pair per phase
and one around each of the two hot device-to-host reads.  It costs a branch on
:attr:`Probe.on` at every site and a shared ``nullcontext`` when off, so it is
meant to be left on for a real run, and it already answers the question above:
:meth:`Probe.sync` says how long the host sat in a device read, and
:meth:`Probe.drain` says whether the card had any backlog left when the rollout
ended.  Near-zero drain with a near-zero sync share is a starved card and a host
that cannot feed it.

``--probe deep`` adds a **bounded** :mod:`torch.profiler` window over
:data:`WINDOW_TICKS` ticks and :data:`WINDOW_MINIBATCHES` minibatches.  That is
the only instrument that separates the two halves of the host's time — Python and
the framework on one side, the driver's launch path on the other — because the
profiler emits the runtime API by name (``cudaLaunchKernel`` on a T4,
``urEnqueueKernelLaunch``/``zeCommandListAppendLaunchKernel`` on XPU).  It is
sampled rather than continuous because it is **expensive**: measured back to back
on one box, the same twelve ticks ran 31.6 ms/tick clean and 343 ms/tick traced,
an order of magnitude.  Profiling a whole wave is what the note in
``bench/gpu_env_probe.py`` means by peaking at 42 GB — several hundred ticks of a
couple of thousand dispatches apiece.

That cost is also why every window is preceded by an equal-length **baseline of
the same work with tracing off**.  The host slows down by 10x inside a window
and the kernels do not, so the card looks idle for the sole reason that it is
being watched: busy time over the *profiled* wall read 1.6% where the truth was
17.0%.  :func:`_render_window` divides by the baseline and never by the profiled
wall, and prints the ratio between them so the distortion is visible rather than
folded into the answer.  The host split is still taken over profiled time, where
only the ratios survive — the overhead is charged per recorded event and both
buckets are counted per event.

Two things about reading the profiler that are easy to get wrong, and both were
got wrong here first:

* **Device time is reported twice.**  ``aten::mm`` carries the same
  ``self_device_time_total`` as the ``gemm_kernel`` it launched, so summing every
  row double-counts exactly.  Busy time is the sum over rows whose ``device_type``
  is *not* CPU — the kernel rows — and :func:`_device_busy` is the one place that
  is written down.
* **A sync is not a launch.**  ``cudaStreamSynchronize`` and a blocking
  ``cudaMemcpy`` sit in the same runtime-API namespace as ``cudaLaunchKernel``,
  and bucketing them together reports a starved card as a busy one.  They go in
  :data:`_WAIT`, apart.

What the buckets add up to
--------------------------

The window's host time is split into launch, wait and framework by name, and the
**remainder against the measured wall is the fourth bucket** rather than a fifth
sum: whatever is not attributed to an op is the interpreter itself, the allocator
and the profiler's own overhead.  That makes the four exhaustive by construction,
which matters more here than attributing the remainder precisely — the number
being defended is the *ratio* between launching and everything else.

Portability
-----------

The report is meant to be produced on one box and read on another, so
:meth:`Probe.snapshot` carries the configuration it was taken under — device,
batch, resolved AMP dtype, ``--graphs``, ``--deal``, world size.  A wall-clock
number without those does not transfer, and transferring it is the whole point.

Device activity tracing needs CUPTI, which is not guaranteed on a cloud VM.  The
window is opened inside a ``try`` and falls back to host-only profiling with a
note saying so; a probe that cannot measure must never be a run that cannot train.
"""
from __future__ import annotations

import contextlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from tichubot.rl.ppo.sync_debug import native_sync_debug
from tichubot.tpu import wait_device_ops

__all__ = ["PROBE_CHOICES", "Probe", "resolve_probe", "OFF"]

#: What ``--probe`` takes.  ``off`` is the default and is the code as it was
#: before this module existed; see the module docstring for the other two.
PROBE_CHOICES = ("off", "basic", "deep")

#: Which iteration the deep window opens on.  Not the first: that one pays CUDA
#: context creation, the allocator's first touch of every shape, any lazily built
#: kernel, and ``HeadActor._check_precision``'s one-off extra float32 forward.
#: Measuring it would report the warmup rather than the steady state.
WINDOW_AT_ITER = 2

#: Ticks the rollout window spans, and how far into the wave it opens.  Late
#: enough that the batch has thinned to something typical rather than the opening
#: burst, short enough that the event count stays in the tens of thousands.
WINDOW_TICKS = 12
WINDOW_FIRST_TICK = 40

#: Minibatches the update window spans.  The update is shape-stable, so a handful
#: is representative in a way that a handful of ticks is not.
WINDOW_MINIBATCHES = 20

# Runtime-API rows that mean "the host handed work to the card".  Prefixes, since
# the exact spelling moves between runtime versions (``cudaLaunchKernel`` against
# ``cudaLaunchKernelExC``) and between vendors.
_LAUNCH = (
    "cudaLaunchKernel", "cudaLaunchCooperativeKernel", "cuLaunchKernel",
    "urEnqueueKernelLaunch", "zeCommandListAppendLaunchKernel",
    "zeKernelSetArgumentValue", "zeKernelSetGroupSize", "hipLaunchKernel",
    "hipModuleLaunchKernel",
)

# Runtime-API rows that mean "the host waited for the card".  Kept apart from
# :data:`_LAUNCH` deliberately — see the module docstring.  The memcpy entries are
# here rather than under launch because on this path a device-to-host copy *is*
# the wait: it is how ``_Groups`` reads the phase register back.
_WAIT = (
    "cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize",
    "cudaEventQuery", "cudaStreamWaitEvent", "cudaMemcpy",
    "zeEventHostSynchronize", "zeEventHostQuery", "zeCommandQueueSynchronize",
    "urEnqueueUSMMemcpy", "urEventWait", "urQueueFinish",
)

# Rows the framework itself owns: the dispatcher, autograd, the optimiser.
_FRAMEWORK = ("aten::", "autograd::", "torch::", "Optimizer.", "cudnn_", "nn.Module")


def _sync_device(device) -> None:
    """Block until *device* has drained, for the accelerators that can be asked.

    ``torch.xla`` does not exist -- torch_xla is a separate package -- so the
    getattr below finds nothing on a TPU and the drain would read zero, which is
    :func:`_render`'s verdict for "host-bound" and is exactly the wrong answer
    to arrive at by accident.  Hence the explicit case.
    """
    kind = torch.device(device).type
    if kind == "xla":
        wait_device_ops()
        return
    module = getattr(torch, kind, None)
    if module is not None and hasattr(module, "synchronize"):
        module.synchronize()


@dataclass
class _Timer:
    """One named accumulator: how long, how often, and how much of it was CPU."""

    wall: float = 0.0
    cpu: float = 0.0
    count: int = 0

    def add(self, wall: float, cpu: float) -> None:
        self.wall += wall
        self.cpu += cpu
        self.count += 1


class Probe:
    """The run's stopwatch, or a no-op when ``--probe off``.

    Built once in :func:`~tichubot.rl.ppo.ppo._run` and threaded to the places
    that hold a loop, exactly as :class:`~tichubot.rl.ppo.precision.Precision` is
    threaded to the places that hold a module.  The default instance is off and
    every method short circuits on it, so no caller branches on :attr:`on` itself
    — except the tick loop, which hoists it to a local because it is the one site
    entered several hundred times an iteration.
    """

    #: Handed out by :meth:`phase` and :meth:`sync` when off.  One shared object
    #: rather than a fresh ``nullcontext`` per call: the disabled path is entered
    #: once per tick and should allocate nothing.
    _NULL = contextlib.nullcontext()

    def __init__(self, level: str = "off", device: str = "cpu", rank: int = 0,
                 config: dict | None = None):
        if level not in PROBE_CHOICES:
            raise ValueError(f"--probe {level!r} is not one of {PROBE_CHOICES}")
        self.level = level
        self.device = device
        self.rank = rank
        self.config = dict(config or {})
        self.phases: dict[str, _Timer] = {}
        self.syncs: dict[str, _Timer] = {}
        self.ticks = 0
        self.rounds = 0
        self.drain_s = 0.0
        self.iteration = 0
        self.iterations: list[dict] = []
        self.windows: list[dict] = []
        self._window = None
        self._window_note = ""
        self._taken: set[str] = set()
        self._stage: dict[str, dict] = {}
        self._window_units = 0
        self._native = False
        self._t0 = 0.0
        self._c0 = 0.0

    # ------------------------------------------------------------- the switches

    @property
    def on(self) -> bool:
        """Whether anything is being recorded at all."""
        return self.level != "off"

    @property
    def deep(self) -> bool:
        """Whether the sampled profiler window is armed."""
        return self.level == "deep"

    # -------------------------------------------------------------- the timers

    @contextlib.contextmanager
    def _record(self, into: dict, name: str):
        wall, cpu = time.perf_counter(), time.process_time()
        try:
            yield
        finally:
            into.setdefault(name, _Timer()).add(time.perf_counter() - wall,
                                                time.process_time() - cpu)

    @contextlib.contextmanager
    def _record_wall(self, into: dict, name: str):
        """Wall only.  The per-tick hook, so it does not pay for a number

        nobody prints: ``process_time`` is a syscall on Windows and the sync
        table reports how long the host *waited*, which is wall by
        definition -- a spin-wait and a blocking wait are the same stall and
        differ only in who is billed for the core.
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            into.setdefault(name, _Timer()).add(
                time.perf_counter() - start, 0.0)

    def phase(self, name: str):
        """Time a named block of the iteration.

        Phases nest — ``ticks`` sits inside ``collect`` — and are stored flat,
        with :func:`_render` laying the hierarchy back out.  The CPU figure comes
        from ``time.process_time`` and is only meaningful in aggregate: Windows
        resolves it to ~15.6 ms, which is most of a tick.
        """
        return self._record(self.phases, name) if self.on else self._NULL

    def sync(self, name: str):
        """Time one device-to-host read — the host's wait, by call site.

        This is the number the whole module is built around.  A ``.tolist()`` on a
        device tensor blocks until everything queued behind it has run, so its
        duration *is* the backlog: large means the card is behind and the run is
        device-bound, near zero means the card was already finished and the host
        is what everything is waiting for.
        """
        return self._record_wall(self.syncs, name) if self.on else self._NULL

    def drain(self, device=None) -> None:
        """One full synchronise, timed — the backlog left when a phase ends.

        :meth:`sync` measures the waits the run makes anyway; this makes one it
        would not, which is why it exists only under ``--probe``.  Called after
        the rollout, it answers the question the per-tick sync cannot: whether
        anything at all was still outstanding, or whether the host has been the
        only thing moving.
        """
        if not self.on:
            return
        start = time.perf_counter()
        _sync_device(device if device is not None else self.device)
        self.drain_s += time.perf_counter() - start

    def tick(self, index: int) -> None:
        """One tick of the driver loop; carries the rollout window with it."""
        if not self.on:
            return
        self.ticks += 1
        if self.deep and self.iteration == WINDOW_AT_ITER:
            self._advance("rollout", "tick", index >= WINDOW_FIRST_TICK,
                          WINDOW_TICKS)

    def minibatch(self) -> None:
        """One minibatch of the update; carries the update window with it."""
        if not self.on or not self.deep or self.iteration != WINDOW_AT_ITER:
            return
        self._advance("update", "minibatch", True, WINDOW_MINIBATCHES)

    def _advance(self, what: str, unit: str, ready: bool, span: int) -> None:
        """Walk one window through baseline, then measurement, then done.

        Every window is preceded by a **baseline of the same length over the
        same kind of work with the profiler off**, and that is not a nicety.
        Tracing costs an order of magnitude on this path -- 31.6 ms/tick became
        343 ms/tick when measured back to back on one box -- while the kernels
        underneath run at exactly the same speed.  So the card looks idle inside
        a window for the sole reason that it is being watched, and dividing its
        busy time by the *profiled* wall understates utilisation by whatever
        that factor happens to be: 1.6% against a true 17.0% in that same
        measurement.  The baseline is the honest denominator, and the ratio
        between the two is worth printing on its own, since it says how far the
        rest of the window is from what the run does unobserved.

        The span is counted rather than read off *index* for a second reason: a
        tick number restarts at zero on every wave, and an iteration is several
        waves wide whenever --rounds-per-iter exceeds --parallel.
        """
        if self._window is not None and self._window[0] != what:
            # A window still open when a different phase begins: close it on
            # what it actually saw rather than let the next phase run inside a
            # region labelled for the last one.
            self._close(self._window_units)
        stage = self._stage.get(what)
        if stage is None:
            if ready:
                self._stage[what] = {"phase": "baseline", "units": 0,
                                     "start": time.perf_counter()}
            return
        if stage["phase"] == "done":
            return
        stage["units"] += 1
        if stage["units"] < span:
            return
        if stage["phase"] == "baseline":
            stage["baseline"] = (time.perf_counter() - stage["start"]) / stage["units"]
            stage["phase"], stage["units"] = "window", 0
            self._open(what, unit=unit)
        else:
            stage["phase"] = "done"
            self._close(span, stage.get("baseline"))


    # -------------------------------------------------------- the deep window

    def _activities(self):
        """CPU plus this device's activity, if the build has one to ask for."""
        from torch.profiler import ProfilerActivity

        wanted = {"cuda": "CUDA", "xpu": "XPU", "hpu": "HPU"}.get(
            torch.device(self.device).type)
        activities = [ProfilerActivity.CPU]
        if wanted is not None and hasattr(ProfilerActivity, wanted):
            activities.append(getattr(ProfilerActivity, wanted))
        return activities

    def _open(self, what: str, *, unit: str) -> None:
        """Start the profiler over the next few units of work.

        Device tracing wants CUPTI and CUPTI is not everywhere; a box that
        refuses it should still train, and should say which mode it fell back to
        rather than reporting a device-busy figure of zero as though it were one.
        """
        # Once per kind per iteration.  A tick index restarts at zero on
        # every wave, and an iteration is several waves wide whenever
        # --rounds-per-iter exceeds --parallel, so without this the rollout
        # window would reopen on each of them -- paying the profiler's
        # overhead several times over for a sample of the same steady state.
        if self._window is not None or what in self._taken:
            return
        self._taken.add(what)
        from torch.profiler import ProfilerActivity, profile

        note = ""
        try:
            prof = profile(activities=self._activities(), record_shapes=False,
                           with_stack=False, profile_memory=False)
            prof.start()
        except Exception as exc:              # pragma: no cover - box specific
            note = f"device tracing unavailable ({type(exc).__name__}); host only"
            prof = profile(activities=[ProfilerActivity.CPU], record_shapes=False,
                           with_stack=False, profile_memory=False)
            prof.start()
        # CUDA's own sync detector, which lives in the kernels rather than in a
        # Python dispatch frame and so costs an enum check.  Any sync inside the
        # window that is not one of the sites the probe already times shows up as
        # a warning naming its own line.  There is no XPU equivalent to turn on;
        # sync_debug.SyncDebugMode is the manual stand-in and is far too heavy to
        # stack underneath the profiler.
        self._native = native_sync_debug(self.device, "warn")
        self._window_units = 0
        self._window = (what, unit, prof, time.perf_counter())
        self._window_note = note

    def _close(self, units: int, baseline: float | None = None) -> None:
        if self._window is None:
            return
        what, unit, prof, start = self._window
        wall = time.perf_counter() - start
        self._window = None
        if self._native:
            native_sync_debug(self.device, "default")
            self._native = False
        try:
            prof.stop()
            self.windows.append(_summarise(prof, what, unit, units, wall,
                                           baseline, self._window_note))
        except Exception as exc:              # pragma: no cover - box specific
            self.windows.append({"what": what, "unit": unit, "units": units,
                                 "wall_s": wall, "baseline_s": baseline,
                                 "note": f"{type(exc).__name__}: {exc}"})

    # ------------------------------------------------------------- the frames

    def start_iteration(self, index: int) -> None:
        """Reset the per-iteration accumulators; *index* drives the window."""
        if not self.on:
            return
        self.iteration = index
        self.phases, self.syncs = {}, {}
        self.ticks = self.rounds = 0
        self.drain_s = 0.0
        self.windows = []
        self._taken = set()
        self._stage = {}
        self._t0, self._c0 = time.perf_counter(), time.process_time()

    def end_iteration(self, rounds: int = 0) -> None:
        """Close the iteration and keep its snapshot for the report and the dump."""
        if not self.on:
            return
        self.rounds = rounds
        self._close(0)                     # a window left open by a short wave
        self.iterations.append(self.snapshot())

    def snapshot(self) -> dict:
        """Everything one iteration measured, as plain JSON-able values."""
        wall = time.perf_counter() - self._t0
        cpu = time.process_time() - self._c0
        return {
            "iteration": self.iteration,
            "rank": self.rank,
            "wall_s": wall,
            "host_cpu_s": cpu,
            "ticks": self.ticks,
            "rounds": self.rounds,
            "drain_s": self.drain_s,
            "phases": {k: {"wall_s": v.wall, "cpu_s": v.cpu, "count": v.count}
                       for k, v in self.phases.items()},
            "syncs": {k: {"wall_s": v.wall, "count": v.count}
                      for k, v in self.syncs.items()},
            "windows": list(self.windows),
        }

    # ------------------------------------------------------------- the output

    def render(self) -> str:
        """The printed table; empty when off or before the first iteration."""
        return "" if not self.on or not self.iterations else _render(
            self.iterations[-1], self.config, self.level)

    def dump(self, path) -> Path:
        """Every iteration's snapshot plus the configuration, as one JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(
            {"level": self.level, "config": self.config,
             "iterations": self.iterations}, indent=2), encoding="utf-8")
        return path


#: The disabled instance every default argument reaches for, so that a caller
#: that was not handed a probe behaves exactly as it did before this existed.
OFF = Probe()


def resolve_probe(spec: str, device, dist=None, **config) -> Probe:
    """``--probe``, the device and the run's settings into one :class:`Probe`.

    *config* is whatever the report has to carry to be readable on another box —
    the batch, the resolved dtype, the flags.  It is stored rather than
    interpreted; see the module docstring on why a bare wall-clock number does
    not transfer.
    """
    rank = 0 if dist is None else dist.rank
    world = 1 if dist is None else dist.world
    if spec == "deep" and rank != 0:
        # Every rank keeps its timers and writes its own dump — whether the two
        # ranks of a two-card run differ is one of the questions this exists to
        # answer.  But the window is rank 0's alone: on the box this is aimed at
        # there are two physical cores for the two ranks, and a second CUPTI
        # session against the second of them would measure the instrument.
        spec = "basic"
    name = str(device)
    if torch.device(device).type == "cuda" and torch.cuda.is_available():
        name = f"{device} {torch.cuda.get_device_name(device)}"
    return Probe(spec, device, rank, {"device": name, "world": world, **config})


# ------------------------------------------------------ reading the profiler

def _bucket(key: str) -> str:
    """Which of the three named buckets a host row belongs to."""
    if key.startswith(_FRAMEWORK):
        return "framework"
    if key.startswith(_LAUNCH):
        return "launch"
    if key.startswith(_WAIT):
        return "wait"
    return "other"


def _device_busy(averages) -> float:
    """Microseconds of kernel time, counted once.

    Every ``aten::`` row carries the device time of the kernels it launched, and
    so does each of those kernels, so a sum over the whole table is exactly
    double.  The kernel rows are the ones whose ``device_type`` is not CPU.
    """
    from torch.autograd import DeviceType

    return sum(event.self_device_time_total for event in averages
               if event.device_type != DeviceType.CPU)


def _summarise(prof, what: str, unit: str, units: int, wall: float,
               baseline: float | None, note: str) -> dict:
    """One window's key_averages reduced to the four host buckets and the card."""
    from torch.autograd import DeviceType

    averages = prof.key_averages()
    host = {"launch": 0.0, "wait": 0.0, "framework": 0.0}
    kernels = 0
    for event in averages:
        if event.device_type != DeviceType.CPU:
            kernels += event.count
            continue
        bucket = _bucket(event.key)
        if bucket in host:
            host[bucket] += event.self_cpu_time_total / 1e6
    busy = _device_busy(averages) / 1e6
    # The fourth bucket is the remainder rather than a fifth sum: what no op
    # claimed is the interpreter, the allocator and the profiler's own overhead.
    # Taking it as a difference is what makes the four exhaustive.
    host["python"] = max(wall - sum(host.values()), 0.0)
    return {"what": what, "unit": unit, "units": units, "wall_s": wall,
            "baseline_s": baseline, "host": host, "device_busy_s": busy,
            "kernels": kernels, "note": note}


# --------------------------------------------------------------- the report

#: How the flat phase table is laid out, since the phases nest.  Anything
#: recorded but not named here is printed after, unindented, rather than dropped —
#: a phase added later should show up without having to be registered twice.
_LAYOUT = (("collect", 0), ("deal", 1), ("opening", 1), ("ticks", 1),
           ("recorder", 1), ("records", 0), ("critic", 0), ("critic2", 0),
           ("heads", 0),
           ("eval", 0))


def _row(name: str, indent: int, timer: dict, total: float) -> str:
    share = 100.0 * timer["wall_s"] / total if total else 0.0
    return (f"  {'  ' * indent}{name:<{18 - 2 * indent}}"
            f"{timer['wall_s']:>9.2f}{share:>9.1f}{timer['cpu_s']:>13.2f}")


def _render(snap: dict, config: dict, level: str) -> str:
    total = snap["wall_s"] or 1.0
    lines = [f"=== probe: iteration {snap['iteration']}, rank {snap['rank']}, "
             f"{config.get('device', '?')} ==="]
    settings = "  ".join(f"{k} {v}" for k, v in config.items() if k != "device")
    if settings:
        lines.append(f"    {settings}")
    lines.append(f"  {'phase':<18}{'wall s':>9}{'% iter':>9}{'host cpu s':>13}")

    phases = dict(snap["phases"])
    for name, indent in _LAYOUT:
        if name in phases:
            lines.append(_row(name, indent, phases.pop(name), total))
    for name, timer in phases.items():
        lines.append(_row(name, 0, timer, total))
    lines.append(f"  {'iteration':<18}{snap['wall_s']:>9.2f}{100.0:>9.1f}"
                 f"{snap['host_cpu_s']:>13.2f}")

    ticks = snap["ticks"]
    if ticks:
        per = 1000 * snap["phases"].get("ticks", {}).get("wall_s", 0.0) / ticks
        # Against the collection, not the iteration: rounds/s is the number
        # the module docstring in ppo.py quotes for a wave, and dividing it
        # by an iteration that also fitted a critic and played an evaluation
        # would not be comparable with anything.
        collect = snap["phases"].get("collect", {}).get("wall_s", 0.0)
        rate = (f", {snap['rounds'] / collect:.0f} rounds/s"
                if snap["rounds"] and collect else "")
        lines.append(f"\n  tick loop     {ticks} ticks, {per:.2f} ms/tick{rate}")

    waited = sum(t["wall_s"] for t in snap["syncs"].values())
    calls = sum(t["count"] for t in snap["syncs"].values())
    lines.append(f"  device syncs  {calls} waits, {waited:.2f} s "
                 f"= {100 * waited / total:.1f}% of the iteration")
    for name, timer in sorted(snap["syncs"].items(),
                              key=lambda kv: -kv[1]["wall_s"]):
        each = 1000 * timer["wall_s"] / max(timer["count"], 1)
        lines.append(f"      {name:<16}{timer['count']:>6} x {each:>7.2f} ms "
                     f"= {timer['wall_s']:>6.2f} s")

    # The verdict the whole module exists to deliver.  A drain of nothing
    # means the card had already finished everything the host had given it,
    # so the host is what everything was waiting for.  Meaningless without a
    # device: there is no queue to drain on CPU and it would always read idle.
    if torch.device(str(config.get("device", "cpu")).split()[0]).type == "cpu":
        verdict = "no device queue to drain (cpu run)"
    elif snap["drain_s"] < 0.05 * total:
        verdict = "HOST-BOUND (card already idle)"
    else:
        verdict = "device still had backlog"
    lines.append(f"  drain after rollout {1000 * snap['drain_s']:.1f} ms"
                 f"   <- {verdict}")
    # Process CPU time is summed over threads, so this is *cores busy* and not
    # a percentage: an accelerator run is pinned to one intra-op thread and
    # reads ~1.0, a CPU run reads however many threads torch opened.  It is a
    # cross-check on the sync table above and not a verdict of its own -- a
    # spin-wait bills its waiting as CPU time, which is why that table exists.
    lines.append(f"  host cpu      {snap['host_cpu_s']:.2f} s over "
                 f"{total:.2f} s wall = "
                 f"{snap['host_cpu_s'] / total:.2f} cores busy")

    for window in snap["windows"]:
        lines.append(_render_window(window))
    if level == "deep" and not snap["windows"]:
        lines.append(f"  (the deep window opens on iteration {WINDOW_AT_ITER})")
    return "\n".join(lines)


def _render_window(window: dict) -> str:
    if "host" not in window:
        return f"\n  --- {window['what']} window: {window.get('note', 'failed')} ---"
    wall = window["wall_s"] or 1.0
    units = max(window["units"], 1)
    unit = window["unit"]
    plural = {"minibatch": "minibatches"}.get(unit, unit + "s")
    profiled = 1000 * wall / units
    baseline = window.get("baseline_s")
    busy = 1000 * window["device_busy_s"] / units

    out = [f"\n  --- deep window: {window['units']} {plural} ({window['what']}) ---"]
    if baseline:
        out.append(f"  unprofiled          {1000 * baseline:>9.2f} ms/{unit}"
                   "   <- the same work, tracing off")
        out.append(f"  profiled            {profiled:>9.2f} ms/{unit}"
                   f"   ({profiled / (1000 * baseline):.1f}x: tracing is not free)")
    else:
        out.append(f"  profiled            {profiled:>9.2f} ms/{unit}")

    # Shares of the *profiled* time.  The absolute milliseconds carry the
    # tracing overhead and are not what the run spends; the ratio between them
    # is, because the overhead is charged per recorded event and both buckets
    # are counted per event.
    out.append("  host split (shares of profiled time, not of the real tick):")
    for name, label in (("launch", "kernel launch"),
                        ("framework", "aten dispatch"),
                        ("wait", "sync / memcpy"),
                        ("python", "python/allocator")):
        share = window["host"].get(name, 0.0) / wall
        out.append(f"    {label:<18}{100 * share:>8.1f}%")

    # Against the baseline, never against the profiled wall: the kernels ran at
    # the same speed while the host was slowed by an order of magnitude, so the
    # profiled wall reports a card that is idle only because it is watched.
    if baseline:
        out.append(f"  device busy         {busy:>9.2f} ms/{unit} ="
                   f" {100 * busy / (1000 * baseline):.1f}% of the real {unit}"
                   "   <- gpu effectiveness")
    else:
        out.append(f"  device busy         {busy:>9.2f} ms/{unit}"
                   "   (no baseline; a share here would be biased low)")
    out.append(f"  kernels             {window['kernels'] / units:>9.0f} /{unit}")
    if window.get("note"):
        out.append(f"  note: {window['note']}")
    return "\n".join(out)
