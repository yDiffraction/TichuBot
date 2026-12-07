"""The performance probe: what it measures, and that measuring changes nothing.

Two properties matter and they pull against each other.  The probe has to see
enough of the tick to say whether the host or the card is the bottleneck, and it
has to be invisible to the run while it does — both to the *results*, which must
not depend on whether anyone was watching, and to the clock when it is off, since
``--probe off`` is what every existing command line gets.

The overhead is checked by construction rather than by timing: a disabled
:class:`~tichubot.rl.ppo.probe.Probe` hands back one shared ``nullcontext`` and
records nothing, so there is nothing per-site left to cost anything.  A wall-clock
assertion here would be measuring the CI box's noise.
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
from dataclasses import fields
from pathlib import Path

import pytest
import torch

from tichubot.rl.ppo import ppo
from tichubot.rl.ppo import probe as probe_mod
from tichubot.env import tensor_env as te
from tichubot.rl.ppo.probe import OFF, Probe, resolve_probe

from tests.test_tensor_ppo import (PARALLEL, small_critic, small_critic2,
                                   small_heads)

ROUNDS = 8


# ------------------------------------------------------------------ off is off

def test_the_flag_parses_and_a_bare_run_is_not_measured():
    """``probe`` defaults to off, which is the code as it was before it existed."""
    assert ppo.load_config().probe == "off"

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "ppo.yaml"
        base = ppo.CONFIG_PATH.read_text()
        path.write_text(base.replace('probe: "off"', 'probe: "deep"'))
        assert ppo.load_config(path).probe == "deep"

        path.write_text(base.replace('probe: "off"', 'probe: "sometimes"'))
        with pytest.raises(ValueError):
            ppo.load_config(path)


def test_a_disabled_probe_allocates_nothing_and_records_nothing():
    """Every hook short circuits, and the two context managers are one object.

    This is the whole "no extra compute cost" claim, made structurally.  The
    tick loop enters :meth:`~tichubot.rl.ppo.probe.Probe.sync` once per tick and
    several hundred times a wave, so handing back a fresh ``nullcontext`` there
    would be an allocation per tick for a run that asked for no measurement.
    """
    assert not OFF.on and not OFF.deep
    assert OFF.phase("collect") is OFF.sync("groups") is Probe._NULL

    with OFF.phase("collect"), OFF.sync("groups"):
        pass
    OFF.tick(3)
    OFF.minibatch()
    OFF.drain("cpu")
    OFF.start_iteration(1)
    OFF.end_iteration(rounds=64)

    assert OFF.iterations == [] and OFF.phases == {} and OFF.syncs == {}
    assert OFF.ticks == 0 and OFF.render() == ""


def test_an_unknown_level_is_refused_at_construction():
    with pytest.raises(ValueError, match="not one of"):
        Probe("verbose")


# --------------------------------------------------- measuring changes nothing

def test_watching_a_wave_does_not_change_what_it_records():
    """The recorded stream is the same whether or not the probe is attached.

    The probe reaches inside the tick — it wraps the one device-to-host read the
    driver makes and counts the loop — so this is not a formality: an instrument
    that reordered or re-read anything there would show up as a different
    rollout, and would invalidate every run taken with it on.
    """
    heads = small_heads()
    actor = te.HeadActor(heads, greedy=True)
    seeds = list(range(ROUNDS))

    quiet = te.TensorDriver(actor, device="cpu", deal="cpu").run(seeds)
    watcher = Probe("basic", "cpu")
    watcher.start_iteration(0)
    watched = te.TensorDriver(actor, device="cpu", deal="cpu",
                              probe=watcher).run(seeds)
    watcher.end_iteration(len(seeds))

    assert quiet.ticks == watched.ticks
    for field in fields(quiet.rollout):
        a, b = getattr(quiet.rollout, field.name), getattr(watched.rollout, field.name)
        assert torch.equal(a, b), field.name


def test_the_two_collectors_agree_whether_or_not_they_are_measured():
    """``collect_tensor`` under a probe produces the same iteration.

    A level up from the wave: this one also crosses ``iteration_records``, the
    drain and the two wave counters, which is where the probe adds the one
    synchronise it does not merely observe.
    """
    heads, critic, critic2 = small_heads(), small_critic(), small_critic2()
    seeds = list(range(20, 20 + ROUNDS))

    quiet = ppo.collect_tensor(heads, critic, critic2, seeds, parallel=PARALLEL, greedy=True)
    watcher = Probe("basic", "cpu")
    watcher.start_iteration(0)
    loud = ppo.collect_tensor(heads, critic, critic2, seeds, parallel=PARALLEL, greedy=True,
                              probe=watcher)

    assert quiet.n_records == loud.n_records
    assert quiet.ev == pytest.approx(loud.ev)
    assert torch.equal(quiet.returns, loud.returns)


# ------------------------------------------------------------ what it collects

def test_the_tick_count_is_the_one_the_wave_reports():
    """A tick is counted where the driver counts one, not where the sync is.

    The terminating read happens before the exit test, so the two could differ by
    one — and would, silently, leaving every ms/tick figure off by a tick's worth.
    """
    actor = te.HeadActor(small_heads(), greedy=True)
    watcher = Probe("basic", "cpu")
    watcher.start_iteration(0)
    wave = te.TensorDriver(actor, device="cpu", deal="cpu",
                           probe=watcher).run(list(range(4)))
    watcher.end_iteration(4)

    snap = watcher.iterations[0]
    assert snap["ticks"] == wave.ticks
    # One more sync than ticks: the read that found the wave finished.
    assert snap["syncs"]["groups"]["count"] == wave.ticks + 1


def test_a_basic_run_names_every_phase_and_round_trips_as_json():
    """The report and the dump, over a short real run on the tensor path."""
    torch.manual_seed(7)
    heads, critic = small_heads(), small_critic().requires_grad_(True)
    critic2 = small_critic2().requires_grad_(True)
    opts = {kind: torch.optim.SGD(module.parameters(), lr=1e-3)
            for kind, module in heads.modules().items()}
    watcher = Probe("basic", "cpu", config={"device": "cpu", "env": "tensor"})

    with tempfile.TemporaryDirectory() as tmp:
        saved, ppo.CKPT_DIR = ppo.CKPT_DIR, Path(tmp)
        try:
            with contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                ppo.train_ppo(
                    heads, critic, critic2, opts,
                    torch.optim.SGD(critic.parameters(), lr=1e-3),
                    torch.optim.SGD(critic2.parameters(), lr=1e-3),
                    iters=1, parallel=PARALLEL, rounds_per_iter=ROUNDS,
                    workers=0, snapshot_every=0, critic_warmup=0, minibatch=32,
                    epochs=1, critic_epochs=1, device="cpu", seed=3,
                    eval_every=10 ** 6, eval_games=1, env_kind="tensor",
                    greedy=True, probe=watcher)
            dumped = json.loads(
                (Path(tmp) / "probe_ppo_rank0.json").read_text(encoding="utf-8"))
        finally:
            ppo.CKPT_DIR = saved

    assert dumped["level"] == "basic"
    snap = dumped["iterations"][0]
    assert ({"collect", "ticks", "records", "critic", "critic2", "heads"}
            <= set(snap["phases"]))
    # The per-tick read and the four heads' single read apiece; the whole point
    # of the table is that these are attributed by site rather than in one lump.
    assert {"groups", "recorder", "update:play"} <= set(snap["syncs"])
    assert snap["ticks"] > 0 and snap["wall_s"] > 0

    report = watcher.render()
    for expected in ("tick loop", "device syncs", "drain after rollout",
                     "cores busy", "groups"):
        assert expected in report, report


def test_the_python_path_is_timed_but_not_instrumented():
    """``--env python`` has no tick and no device read; it still gets its phases.

    Worth pinning because the probe is threaded through ``train_ppo`` rather than
    through the tensor driver alone, so the oracle path must neither break nor
    grow a tick count it cannot have.
    """
    heads, critic, critic2 = small_heads(), small_critic(), small_critic2()
    watcher = Probe("basic", "cpu")
    watcher.start_iteration(0)
    with watcher.phase("collect"):
        ppo.collect_python(heads, critic, critic2, list(range(4)), parallel=4,
                           opponent=None, greedy=True)
    watcher.end_iteration(4)

    snap = watcher.iterations[0]
    assert snap["ticks"] == 0 and snap["syncs"] == {}
    assert snap["phases"]["collect"]["wall_s"] > 0
    assert "tick loop" not in watcher.render()


# --------------------------------------------------------------- the deep tier

def test_the_deep_window_is_rank_zero_alone():
    """Both ranks keep timers; only one opens a profiler.

    On the box this is aimed at there are two physical cores for the two ranks,
    so a second tracing session would be measuring the instrument rather than
    the run.  The other rank stays at ``basic`` rather than going dark, because
    whether the two ranks differ is one of the questions the dump exists for.
    """
    class _Rank:
        def __init__(self, rank):
            self.rank, self.world = rank, 2

    assert resolve_probe("deep", "cpu", _Rank(0)).level == "deep"
    assert resolve_probe("deep", "cpu", _Rank(1)).level == "basic"
    assert resolve_probe("basic", "cpu", _Rank(1)).level == "basic"
    assert resolve_probe("off", "cpu", _Rank(0)).level == "off"


def test_a_window_that_cannot_be_summarised_is_reported_not_raised():
    """A box whose profiler will not answer must still finish the run.

    Device tracing needs CUPTI and CUPTI is not everywhere, which is the whole
    reason the window is opened defensively.  What must never happen is a
    training run dying because the optional stopwatch could not read itself.
    """
    watcher = Probe("deep", "cpu")
    watcher.start_iteration(probe_mod.WINDOW_AT_ITER)

    class _Broken:
        def stop(self):
            raise RuntimeError("CUPTI unavailable")

    watcher._window = ("rollout", "tick", _Broken(), 0.0)
    watcher._close(probe_mod.WINDOW_TICKS)

    assert len(watcher.windows) == 1
    assert "CUPTI unavailable" in watcher.windows[0]["note"]
    watcher.end_iteration(0)
    assert "rollout window" in watcher.render()


def test_the_window_buckets_a_launch_apart_from_a_wait():
    """The one classification the report would be actively misleading without.

    ``cudaStreamSynchronize`` sits in the same runtime namespace as
    ``cudaLaunchKernel``, so a bucketing by "is this a driver call" reports a
    starved card as a busy one — which is the exact conclusion this module was
    built to be able to reach or reject.
    """
    assert probe_mod._bucket("cudaLaunchKernel") == "launch"
    assert probe_mod._bucket("urEnqueueKernelLaunchWithArgsExp") == "launch"
    assert probe_mod._bucket("cudaStreamSynchronize") == "wait"
    assert probe_mod._bucket("cudaMemcpyAsync") == "wait"
    assert probe_mod._bucket("zeEventHostSynchronize") == "wait"
    assert probe_mod._bucket("aten::index_select") == "framework"
    assert probe_mod._bucket("cudaMalloc") == "other"


def test_device_time_is_counted_once_and_not_twice():
    """An ``aten::`` row carries the device time of the kernel it launched.

    Summing the whole table therefore doubles it exactly, which reads as a card
    twice as busy as it is — and the number being defended is precisely how busy
    the card is.  Only the kernel rows count.
    """
    from torch.autograd import DeviceType

    class _Row:
        def __init__(self, device_type, seconds):
            self.device_type = device_type
            self.self_device_time_total = seconds

    rows = [_Row(DeviceType.CPU, 3558.0),      # aten::mm, the launcher
            _Row(DeviceType.CUDA, 3558.0)]     # gemm_kernel, the work
    assert probe_mod._device_busy(rows) == pytest.approx(3558.0)


def test_a_window_is_preceded_by_an_unprofiled_baseline_of_the_same_length():
    """The denominator for `device busy` is the same work with tracing off.

    Tracing costs an order of magnitude on this path while the kernels beneath
    it run unchanged, so dividing device time by the *profiled* wall reports a
    card that is idle only because it is being watched — 1.6% against a true
    17.0%, measured back to back on one box.  The window therefore runs the same
    number of units twice: once clean to get the denominator, once traced.

    Also pins that the window opens once an iteration however many waves it has:
    a tick index restarts at zero on every wave, and ``--rounds-per-iter``
    above ``--parallel`` is the normal shape of a real run.
    """
    opened, closed = [], []
    watcher = Probe("deep", "cpu")
    watcher.start_iteration(probe_mod.WINDOW_AT_ITER)

    def fake_open(what, *, unit):
        if watcher._window is not None or what in watcher._taken:
            return
        watcher._taken.add(what)
        opened.append(what)
        watcher._window = (what, unit, None, 0.0)
        watcher._window_units = 0

    watcher._open = fake_open
    watcher._close = lambda units, baseline=None: (
        closed.append((units, baseline)), setattr(watcher, "_window", None))

    span = probe_mod.WINDOW_TICKS
    first = probe_mod.WINDOW_FIRST_TICK

    # Three waves too short to reach the arming tick: nothing starts, and
    # nothing accumulates across the boundaries pretending it had.
    for _ in range(3):
        for tick in range(first - 10):
            watcher.tick(tick)
    assert opened == [] and closed == []

    # One arming tick, then `span` clean units, then `span` traced ones.
    for tick in range(first + 1):
        watcher.tick(tick)
    assert opened == [], "opened before the baseline was taken"
    for _ in range(span):
        watcher.tick(first)
    assert opened == ["rollout"], "did not open after the baseline"
    assert closed == []
    for _ in range(span):
        watcher.tick(first)
    assert [units for units, _ in closed] == [span]
    assert closed[0][1] is not None and closed[0][1] > 0, "no baseline recorded"

    # A later wave does not start it over.
    for tick in range(first + span + 5):
        watcher.tick(tick)
    assert opened == ["rollout"], "a later wave reopened the window"


def test_a_window_left_open_by_one_phase_does_not_swallow_the_next():
    """The update must not be measured inside a region labelled `rollout`."""
    closed = []
    watcher = Probe("deep", "cpu")
    watcher.start_iteration(probe_mod.WINDOW_AT_ITER)
    watcher._window = ("rollout", "tick", None, 0.0)
    watcher._window_units = 7
    watcher._open = lambda what, *, unit: None
    watcher._close = lambda units: (closed.append(units),
                                    setattr(watcher, "_window", None))

    watcher.minibatch()
    assert closed == [7], "the rollout window was not closed on what it saw"
