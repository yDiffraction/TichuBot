"""Every number in docs/gpu_env_design.md.

The question this answers is not "is the GPU fast" but "which parts of a PPO
iteration can it reach at all".  So the rollout is instrumented to separate three
things that ``bench/env_phases.py`` deliberately leaves out because it runs with no
network: the engine and encoders (Python, device-blind), the forward passes (device
work at rollout batch sizes), and the recording.

    PYTHONPATH=. python bench/gpu_env_probe.py phases 1024   # rollout split, per device
    PYTHONPATH=. python bench/gpu_env_probe.py forward       # play head, cpu vs gpu vs batch
    PYTHONPATH=. python bench/gpu_env_probe.py launch        # per-op latency and the tick model
    PYTHONPATH=. python bench/gpu_env_probe.py pool          # the production baseline
    PYTHONPATH=. python bench/gpu_env_probe.py iter          # collect-vs-update split
    PYTHONPATH=. python bench/gpu_env_probe.py actions       # action space and candidate counts

``phases`` is the one that matters: it is ``env.rollout`` with a perf_counter pair
around each phase, so ``get_state`` and ``get_perfect_information_state`` are
attributed apart from the engine and apart from the nets.  Run it on every device
the box has — the env-Python column is identical across them, and that column is
the whole argument.
"""
from __future__ import annotations

import multiprocessing as mp
import random
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from tichubot.actions.encode import canonical_to_vector
from tichubot.data.schema import ACTION_DIM
from tichubot.game.cards import CARD_ORDER
from tichubot.game.state import STATE_DIM, get_perfect_information_state
from tichubot.rl.iql import resolve_device
from tichubot.rl.ppo.env import (
    KINDS,
    Heads,
    PolicyActor,
    Step,
    advantages,
    binary_dist,
    head_input,
    play_dist,
    round_generator,
    schupf_head_dist,
    state_values,
)

perf = time.perf_counter


# ------------------------------------------------------------------- phases

def _instrumented_rollout(learner, seeds, timing, hist):
    """``env.rollout`` with the engine and the actor timed apart.

    Kept as a copy rather than a hook because the thing being measured is the
    split between the generator's Python and the actor's device work, and any
    hook cheap enough not to distort that would not be able to see it.
    """
    gens = [round_generator(s) for s in seeds]
    t0 = perf()
    pending = [next(g) for g in gens]
    timing["engine"] += perf() - t0
    alive = list(range(len(gens)))
    outcomes: dict[int, tuple] = {}
    ticks = 0

    while alive:
        ticks += 1
        t0 = perf()
        groups: dict[str, list[int]] = defaultdict(list)
        for i in alive:
            groups[pending[i].kind].append(i)
        timing["engine"] += perf() - t0

        choices: dict[int, object] = {}
        for kind, idxs in groups.items():
            hist[kind].append(len(idxs))
            answers = learner.act(kind, [pending[i] for i in idxs], list(idxs))
            choices.update(zip(idxs, answers))

        t0 = perf()
        still = []
        for i in alive:
            try:
                pending[i] = gens[i].send(choices[i])
                still.append(i)
            except StopIteration as stop:
                outcomes[i] = stop.value
        alive = still
        timing["engine"] += perf() - t0

    timing["ticks"] = ticks
    return outcomes


class _SplitActor(PolicyActor):
    """PolicyActor with encode / forward / record timed apart.

    ``record`` brackets ``pstate`` as well, so record-only is the difference —
    splitting them would need a second perf_counter pair inside a loop that is
    itself one of the things being measured.
    """

    def __init__(self, *a, timing=None, **kw):
        super().__init__(*a, **kw)
        self.t = timing

    @torch.no_grad()
    def act(self, kind, decisions, rounds):
        t0 = perf()
        obs = np.stack([head_input(kind, d.tichu, d.seat) for d in decisions])
        self.t["encode_state"] += perf() - t0

        x = torch.from_numpy(obs).to(self.device)
        cand = None

        if kind == "play":
            t0 = perf()
            cand = [np.stack([canonical_to_vector(a) for a in d.actions])
                    for d in decisions]
            self.t["encode_cand"] += perf() - t0
            counts = torch.tensor([len(c) for c in cand], device=self.device)
            seg = torch.repeat_interleave(
                torch.arange(len(cand), device=self.device), counts)
            flat = torch.from_numpy(np.concatenate(cand)).to(self.device)
            t0 = perf()
            taken, logp, _ = play_dist(self.heads.play, x, flat, seg, counts)
            picked = taken.cpu().numpy()
            self.t["forward_play"] += perf() - t0
            self.t["cand_rows"] += len(flat)
            choices = [d.actions[int(i)] for d, i in zip(decisions, picked)]
        else:
            t0 = perf()
            if kind == "schupf":
                taken, logp, _ = schupf_head_dist(self.heads.schupf, x)
                picked = taken.cpu().numpy()
                choices = [[CARD_ORDER[int(i)] for i in row] for row in picked]
            else:
                head = self.heads.grand if kind == "grand" else self.heads.tichu
                taken, logp, _ = binary_dist(head, x)
                picked = taken.cpu().numpy()
                choices = [bool(v) for v in picked]
            self.t["forward_" + kind] += perf() - t0

        if self.record:
            t0 = perf()
            pstate = [get_perfect_information_state(d.pstate_tichu or d.tichu, d.seat)
                      for d in decisions]
            self.t["pstate"] += perf() - t0
            logp = logp.cpu().numpy()
            for k, d in enumerate(decisions):
                self.steps.append(Step(
                    kind=kind, seat=d.seat, round=rounds[k], obs=obs[k],
                    cand=cand[k] if cand is not None else None,
                    taken=picked[k], logp=float(logp[k]), pstate=pstate[k]))
            self.t["record"] += perf() - t0
        return choices


def phases(rounds=1024, device="cpu", threads=1):
    from tichubot.rl.ppo.ppo import build_heads

    torch.set_num_threads(threads)
    built = build_heads()
    for module in built.modules().values():
        module.eval().requires_grad_(False)
    heads = Heads(**{k: v.to(device) for k, v in built.modules().items()})

    # A throwaway rollout first.  On an accelerator the first call into each head
    # pays lazy runtime init and kernel compilation, and it lands on whichever
    # head the round happens to ask first: unwarmed, four `grand` calls measured
    # 0.84s against 0.01s on CPU, which is warm-up attributed to the rollout.
    warm = _SplitActor(heads, device, timing=Counter())
    _instrumented_rollout(warm, [7] * 16, Counter(), defaultdict(list))

    timing = Counter()
    hist: dict[str, list[int]] = defaultdict(list)
    actor = _SplitActor(heads, device, timing=timing)
    seeds = [1000 + i for i in range(rounds)]

    t0 = perf()
    _instrumented_rollout(actor, seeds, timing, hist)
    wall = perf() - t0

    print(f"\n=== {rounds} rounds in lockstep, device={device}, "
          f"threads={torch.get_num_threads()} ===")
    print(f"wall {wall:.2f}s   {rounds / wall:.1f} rounds/s   "
          f"{len(actor.steps)} steps ({len(actor.steps)/rounds:.1f}/round)   "
          f"{timing['ticks']} ticks")
    fwd_keys = [f"forward_{k}" for k in ("play", "schupf", "tichu", "grand")]
    for key in ["engine", "encode_state", "encode_cand", "pstate", "record", *fwd_keys]:
        print(f"  {key:<14} {timing[key]:7.3f}s  {100*timing[key]/wall:5.1f}%")
    nets = sum(timing[k] for k in fwd_keys)
    # The number the plan turns on: identical in every device row.
    print(f"  -> nets {nets:.3f}s ({100*nets/wall:.1f}%),  "
          f"env Python {wall-nets:.3f}s ({100*(wall-nets)/wall:.1f}%)")
    print(f"  record-only (record minus pstate) {timing['record']-timing['pstate']:.3f}s")
    print(f"  candidate rows fed to the play head: {timing['cand_rows']}")
    for kind, sizes in hist.items():
        a = np.array(sizes)
        print(f"    {kind:<7} calls {len(a):>4}  mean batch {a.mean():6.1f}  "
              f"median {np.median(a):5.0f}  max {a.max():5d}")


# ------------------------------------------------------------------ forward

def forward(batches=(1, 8, 24, 64, 256, 1024, 4096, 16384), cand_per=4):
    """Play-head forward across batch sizes, on every device the box has.

    ``.cpu()`` on the sampled index is included deliberately: the rollout always
    pulls the choice back to the host, so the sync is part of the cost.
    """
    from tichubot.rl.ppo.ppo import build_heads

    devices = [("cpu1", "cpu", 1), ("cpuN", "cpu", torch.get_num_threads())]
    acc = resolve_device("auto")
    if acc != "cpu":
        devices.append((acc, acc, torch.get_num_threads()))

    results: dict[tuple, float] = {}
    for label, dev, nthreads in devices:
        torch.set_num_threads(nthreads)
        model = build_heads().play.eval().requires_grad_(False).to(dev)
        sync = (lambda: torch.xpu.synchronize()) if dev == "xpu" else (
            (lambda: torch.cuda.synchronize()) if dev == "cuda" else (lambda: None))
        for b in batches:
            x = torch.randn(b, STATE_DIM, device=dev)
            c = torch.randn(b * cand_per, ACTION_DIM, device=dev)
            counts = torch.full((b,), cand_per, device=dev)
            seg = torch.repeat_interleave(torch.arange(b, device=dev), counts)
            with torch.no_grad():
                for _ in range(5):
                    play_dist(model, x, c, seg, counts)[0].cpu()
                sync()
                reps = 50 if b <= 1024 else 10
                t0 = perf()
                for _ in range(reps):
                    play_dist(model, x, c, seg, counts)[0].cpu()
                sync()
            results[(label, b)] = (perf() - t0) / reps * 1e6

    labels = [d[0] for d in devices]
    print("\n=== play-head forward, us/call (batch x %d candidates) ===" % cand_per)
    print("  batch  cand rows " + "".join(f"{l:>11}" for l in labels) + "   accel/cpu1")
    for b in batches:
        row = "".join(f"{results[(l, b)]:>11.1f}" for l in labels)
        speedup = (f"{results[(labels[0], b)] / results[(labels[-1], b)]:>12.2f}x"
                   if len(labels) > 2 else "")
        print(f"{b:>7} {b*cand_per:>10}{row}{speedup}")


# ------------------------------------------------------------------- launch

def launch():
    """Per-op latency, and a tick of env-shaped work.

    A tensor env is launch- or bandwidth-bound, never FLOP-bound: every tick is a
    few hundred tiny ops over [B, 17]-ish tensors.  So the two numbers that decide
    whether a GPU env pays off are the per-op floor and the batch at which
    bandwidth takes over from launch latency.  On a discrete card the floor holds
    to far larger B than on an iGPU sharing system memory, which is why absolute
    throughput measured here does not transfer.
    """
    dev = resolve_device("auto")
    sync = {"xpu": lambda: torch.xpu.synchronize(),
            "cuda": lambda: torch.cuda.synchronize()}.get(dev, lambda: None)

    def bare(d, B, reps=2000):
        x = torch.zeros(B, 17, device=d)
        s = sync if d == dev else (lambda: None)
        for _ in range(20):
            x.add_(1.0)
        s()
        t0 = perf()
        for _ in range(reps):
            x.add_(1.0)
        s()
        return (perf() - t0) / reps * 1e6

    print("\n=== one bare elementwise op (add_), us ===")
    print(f"{'B':>8} {'cpu':>9} {dev:>9}")
    for B in (256, 1024, 8192, 65536, 262144):
        print(f"{B:>8} {bare('cpu', B):>9.2f} {bare(dev, B):>9.2f}")

    def tick(d, B, reps):
        """~20 ops shaped like the legality mask of a batched Tichu env."""
        counts = torch.randint(0, 5, (B, 17), device=d, dtype=torch.int8)
        present = torch.randint(0, 2, (B, 14), device=d, dtype=torch.bool)
        suits = torch.randint(0, 2, (B, 4, 13), device=d, dtype=torch.bool)
        table = torch.randint(0, 2, (1700, 1264), device=d, dtype=torch.bool)
        idx = torch.randint(0, 1700, (B,), device=d)
        s = sync if d == dev else (lambda: None)

        def once():
            pair, triple, bomb = counts >= 2, counts >= 3, counts >= 4
            fh = triple[:, :13, None] & pair[:, None, :13]
            straight = present.float().unfold(1, 5, 1).sum(-1) >= 5
            pstr = pair[:, :14].float().unfold(1, 2, 1).sum(-1)
            run = suits.float().cumsum(-1)
            sf = (run[:, :, 4:] - run[:, :, :-4]) >= 5
            mask = table[idx]
            return (pair.sum() + triple.sum() + bomb.sum() + fh.sum()
                    + straight.sum() + pstr.sum() + sf.sum() + mask.sum())

        for _ in range(10):
            once()
        s()
        t0 = perf()
        for _ in range(reps):
            once()
        s()
        return (perf() - t0) / reps * 1e6

    print("\n=== ~20-op tick of env-shaped work, us ===")
    print(f"{'B':>8} {'cpu':>10} {dev:>10} {'us/round':>10} {'us/op@'+dev:>13}")
    for B in (256, 1024, 8192, 32768, 131072):
        reps = 100 if B <= 8192 else 20
        c, x = tick("cpu", B, reps), tick(dev, B, reps)
        print(f"{B:>8} {c:>10.1f} {x:>10.1f} {x/B:>10.4f} {x/20:>13.1f}")
    print("  cost model: ticks x ops_per_tick x per_op_cost, flat in B until")
    print("  bandwidth binds.  ~100 ticks measured; ops_per_tick ~250-300 estimated.")


# --------------------------------------------------------------------- pool

def pool(rounds=1024, parallel=256):
    """The baseline any GPU env has to beat: the production worker pool."""
    from tichubot.env import pool as ppo_pool
    from tichubot.rl.ppo.ppo import build_heads

    heads = build_heads()
    for module in heads.modules().values():
        module.eval().requires_grad_(False)
    workers = ppo_pool.worker_count(-1)
    p = mp.Pool(workers, initializer=ppo_pool.init_worker, initargs=("",))
    try:
        # The first call pays imports and first-touch in every child.
        ppo_pool.collect(p, workers, heads, [1] * 64, 64, None)
        seeds = [1000 + i for i in range(rounds)]
        t0 = perf()
        steps, _ = ppo_pool.collect(p, workers, heads, seeds, parallel, None)
        wall = perf() - t0
        print(f"\n=== worker pool ===")
        print(f"workers {workers}  parallel {parallel}  {rounds} rounds in {wall:.2f}s"
              f"  -> {rounds/wall:.0f} rounds/s ({rounds/wall/workers:.0f} per worker)"
              f"  {len(steps)} steps")
        # Each worker gets rounds/workers seeds, so its lockstep is that wide --
        # not `parallel`, which is why `phases` at the same width is faster per core.
        print(f"per-worker lockstep width: {rounds // workers} rounds, not {parallel}")
    finally:
        p.terminate()


# --------------------------------------------------------------------- iter

def iteration(rounds=512):
    """Collect vs update for one real PPO iteration -- the Amdahl bound.

    Warm-started from the checkpoint registry, because a cold play head changes
    both the candidate counts and the round lengths.
    """
    import tichubot.rl.ppo.ppo as P
    from tichubot.env import pool as ppo_pool
    from tichubot.rl.models.perfect_information_critic import PerfectInformationCritic
    from tichubot import checkpoints

    dev = resolve_device("auto")
    paths = {k: checkpoints.resolve(n) for k, n in
             (("play", "bc"), ("tichu", "aux_tichu"),
              ("grand", "aux_grand_tichu"), ("schupf", "aux_schupf"))}
    heads = P.load_heads(paths, dev)
    critic = PerfectInformationCritic().to(dev)
    fused = dev != "cpu"
    opts = {k: torch.optim.AdamW(heads.modules()[k].parameters(),
                                 lr=1e-5 if k == "play" else 1e-4,
                                 fused=fused, weight_decay=1e-4) for k in KINDS}
    optc = torch.optim.AdamW(critic.parameters(), lr=3e-4, fused=fused,
                             weight_decay=1e-4)
    workers = ppo_pool.worker_count(-1)
    p = mp.Pool(workers, initializer=ppo_pool.init_worker, initargs=("",))
    rng = random.Random(0)
    print(f"\n=== one PPO iteration, device={dev}, {rounds} rounds ===")
    try:
        # Two iterations: the first pays pool warm-up and lazy device init.
        for it in range(2):
            seeds = [rng.randrange(2**31) for _ in range(rounds)]
            t0 = perf()
            steps, outcomes = ppo_pool.collect(p, workers, heads, seeds, 256, None)
            t1 = perf()
            values = state_values(critic, steps, dev)
            adv, ret = advantages(steps, outcomes, values, 1.0, 0.8, None)
            t2 = perf()
            P.update_critic(critic, optc, steps, ret, 2, 1024, dev)
            t3 = perf()
            per = {}
            for kind in KINDS:
                sel = [i for i, s in enumerate(steps) if s.kind == kind]
                ta = perf()
                P.update_head(kind, heads.modules()[kind], opts[kind],
                              [steps[i] for i in sel], adv[sel], 4, 1024, 0.2, 0.01, dev)
                per[kind] = round(perf() - ta, 2)
            t4 = perf()
            total = t4 - t0
            print(f"it{it}: total {total:.2f}s | collect {t1-t0:.2f}s "
                  f"({100*(t1-t0)/total:.0f}%) | adv {t2-t1:.2f}s | "
                  f"critic {t3-t2:.2f}s ({100*(t3-t2)/total:.0f}%) | "
                  f"heads {t4-t3:.2f}s ({100*(t4-t3)/total:.0f}%) {per} | "
                  f"{len(steps)} steps")
    finally:
        p.terminate()


# ------------------------------------------------------------------ actions

def actions(rounds=400):
    """How wide the action space is, and how much of it is suits rather than shapes.

    The gap between distinct shapes and distinct CanonicalActions is the reason a
    batched env masks over shapes and decodes cards per lane: a shape space is
    small enough to be a fixed axis, the card-level space is not.
    """
    seen: Counter = Counter()
    per_decision: list[int] = []
    rng = random.Random(1)
    for s in range(rounds):
        gen = round_generator(1000 + s)
        try:
            d = next(gen)
            while True:
                if d.kind == "play":
                    per_decision.append(len(d.actions))
                    seen.update(d.actions)
                    choice = rng.choice(d.actions)
                elif d.kind == "schupf":
                    choice = rng.sample(sorted(d.tichu.cards[d.seat]), 3)
                else:
                    choice = rng.random() < 0.05
                d = gen.send(choice)
        except StopIteration:
            pass

    a = np.array(per_decision)
    nowish = {(x.cards, x.combo_type, x.combo_length, x.combo_rank,
               x.phoenix_role, x.phoenix_substitute_rank) for x in seen}
    shapes = {(x.combo_type, x.combo_length, x.combo_rank, x.phoenix_role,
               x.phoenix_substitute_rank) for x in seen}
    print(f"\n=== action space over {rounds} rounds, {len(a)} play decisions ===")
    print(f"distinct CanonicalActions        {len(seen)}")
    print(f"  ignoring mahjong_wish          {len(nowish)}")
    print(f"  shapes only (cards dropped)    {len(shapes)}   <- the mask axis")
    print(f"candidates/decision: mean {a.mean():.1f} median {np.median(a):.0f} "
          f"p95 {np.percentile(a, 95):.0f} p99 {np.percentile(a, 99):.0f} max {a.max()}")
    print(f"  >64 candidates {100*(a > 64).mean():.2f}%   "
          f">256 {100*(a > 256).mean():.3f}%  (so do not pad to a fixed T_max)")


# ---------------------------------------------------------------- the tensor tick

class _Dispatches(TorchDispatchMode):
    """Counts every aten call, which is what the tensor tick is actually made of.

    Not :mod:`torch.profiler`, deliberately, and the reason is worth writing down:
    a wave is several hundred ticks of a couple of thousand dispatches, so
    profiling one records over a million events and the process peaked at 42 GB
    doing it.  The number wanted here is a *count*, and a dispatch mode gets it
    for the price of one Python frame per op with nothing retained.

    It slows the run down, which is why the wall-clock is timed without it.
    """

    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.counts[str(func)] += 1
        return func(*args, **(kwargs or {}))


def tensor_tick(rounds=2048, device=None, deal="device", graphs=False, narrow=128):
    """Where a ``--env tensor`` wave's host time goes, and how many dispatches buy it.

    The one thing ``phases`` above cannot answer.  That runs with no network and
    on the *Python* env, which is the path the on-device rewrite exists to
    replace; the tensor path's cost is not Python doing game logic, it is Python
    issuing kernels — several hundred ticks of a couple of thousand dispatches
    apiece, against a card that finishes each one long before the host has queued
    the next.

    So this measures the two numbers that matter for that: wall-clock per tick,
    and dispatches per tick.  A change that cuts the second and not the first has
    moved the ceiling to the card, which is the point.

        PYTHONPATH=. python bench/gpu_env_probe.py tick 2048
        PYTHONPATH=. python bench/gpu_env_probe.py tick 2048 xpu graphs
    """
    from tichubot.rl.iql import resolve_device
    from tichubot.env import tensor_env as te
    from tichubot.env.env import Heads
    from tichubot.rl.ppo.ppo import build_heads

    device = resolve_device(device or "auto")
    heads = Heads(**{k: v.to(device) for k, v in build_heads().modules().items()})
    actor = te.HeadActor(heads)

    def once(seeds):
        return te.TensorDriver(actor, device=device, deal=deal,
                               graphs=graphs).run(list(seeds))

    once(range(64))                                     # warm the allocator
    start = time.perf_counter()
    wave = once(range(rounds))
    if device != "cpu":
        getattr(torch, device.split(":")[0]).synchronize()
    wall = time.perf_counter() - start

    # Counted on a *narrow* wave.  Dispatches per tick is very nearly independent
    # of B — that is the whole shape of the problem, the same few thousand small
    # kernels whether the batch is 256 rounds or 8192 — so the wide wave is not
    # worth the minutes.
    few = min(rounds, narrow)
    with _Dispatches() as counted:
        counting = once(range(few))
    total = sum(counted.counts.values())

    print()
    print(f"=== tensor tick: {rounds} rounds on {device}, "
          f"deal={deal} graphs={graphs} ===")
    print(f"wave            {wall:.2f}s over {wave.ticks} ticks "
          f"({1000 * wall / max(wave.ticks, 1):.2f} ms/tick, "
          f"{rounds / wall:.0f} rounds/s)")
    print(f"aten dispatches {total} over {counting.ticks} ticks of {few} rounds  "
          f"({total / max(counting.ticks, 1):.0f} per tick)")
    print("  the twelve most-issued ops:")
    for name, n in counted.counts.most_common(12):
        print(f"    {name:<40} {n:>8}  {n / max(counting.ticks, 1):>6.1f}/tick")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    arg = int(sys.argv[2]) if len(sys.argv) > 2 else None
    if what in ("all", "phases"):
        n = arg or 1024
        # `phases <rounds> <device> [threads]` runs one config, because three in
        # one process is not a fair comparison: this is a throttling laptop and
        # the env-Python column -- which is device-independent by construction --
        # drifted 8.6s -> 12.4s -> 14.7s across three back-to-back rows.  Run one
        # per process, cooling in between, and re-run the first config last to
        # measure the drift rather than absorb it.
        dev = sys.argv[3] if len(sys.argv) > 3 else "cpu"
        threads = int(sys.argv[4]) if len(sys.argv) > 4 else (
            1 if dev == "cpu" else torch.get_num_threads())
        phases(n, dev, threads)
    if what in ("all", "forward"):
        forward()
    if what in ("all", "launch"):
        launch()
    if what in ("all", "pool"):
        pool(arg or 1024)
    if what in ("all", "iter"):
        iteration(arg or 512)
    if what in ("all", "actions"):
        actions(arg or 400)
    if what == "tick":
        # Not in "all": it wants a device and a wave wide enough to be
        # representative, and both are box-specific.
        tensor_tick(arg or 2048, sys.argv[3] if len(sys.argv) > 3 else None,
                    graphs=len(sys.argv) > 4 and sys.argv[4] == "graphs")
