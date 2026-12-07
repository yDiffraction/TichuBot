"""One TPU session's worth of diagnostics, run by ``debug: true`` in ppo.yaml.

Stages run safest first, each isolated: an exception is logged and the next
stage runs; a hang trips a watchdog that dumps every stack and exits.  Results
are flushed to ``checkpoints/tpu_debug/rank<r>.json`` after every stage, so a
late crash keeps everything before it.  The overflow stage gives each rank a
different variant, so eight cores test eight hypotheses at once.
"""

from __future__ import annotations

import contextlib
import copy
import faulthandler
import gc
import json
import os
import platform
import random
import signal
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch

from tichubot.env import distributed
from tichubot.env import tensor_env as te
from tichubot.env.env import KINDS, assign_opponents
from tichubot.env.formats import get_format
from tichubot.game.tensor_engine import deal_hands_device
from tichubot.rl.models.model_type import bundle as model_bundle, grad_scaler
from tichubot.rl.ppo import ppo
from tichubot.tpu import manual_seed, mark_step, randperm, set_matmul_precision

OUT = ppo.CKPT_DIR / "tpu_debug"
SEEDS = list(range(10_000, 10_256))
CPU_SEEDS = SEEDS[:128]
BIG_CAP = 256
PREFIX = "tpudebug"

#: (name, device, greedy, amp, steps_per_seat, count duplicate writes).
#: Run 1 (2026-09-26) showed every PLAY taking candidate 0; these check the fix.
VARIANTS = [
    ("xla_sampled_amp", "xla", False, True, BIG_CAP, False),   # as training
    ("xla_greedy_fp32_vs_cpu", "xla", True, False, BIG_CAP, False),
    ("xla_greedy_amp_vs_cpu", "xla", True, True, BIG_CAP, False),
    ("xla_sampled_amp_cap48", "xla", False, True, te.STEPS_PER_SEAT, False),
]
#: Run 2 (2026-09-27) passed the variants and the rank-local updates; off, the
#: train stage starts ~25 min earlier on a fresh host, as a real run would.
RERUN_VERIFIED = False
#: Run 2 was OOM-killed in iteration 1 (host RAM, ~12 GB/rank per collect); a
#: third iteration shows whether memory and compiles level off.
TRAIN_ITERS = 10
#: Run 4 (2026-09-29): local play grads finite on every rank, weights NaN after
#: step 2 everywhere.  False trains through the plain ``cat`` all-reduce instead
#: of ``distributed._flat_views``' held buffer.
FLAT_GRADS = False


# ---------------------------------------------------------------- logging

class Log:
    def __init__(self, rank: int):
        OUT.mkdir(parents=True, exist_ok=True)
        self.rank = rank
        self.path = OUT / f"rank{rank}.json"
        self.text = open(OUT / f"rank{rank}.log", "w", buffering=1)
        self.stages: dict = {}
        self.current = ""

    def say(self, msg: str) -> None:
        line = f"[tpu_debug r{self.rank} {time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.text.write(line + "\n")

    def put(self, name: str, entry: dict) -> None:
        self.stages[name] = entry
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.stages, indent=1, default=str))
        os.replace(tmp, self.path)


def _host() -> dict:
    out = {}
    with contextlib.suppress(Exception):
        for line in open("/proc/self/status"):
            if line.startswith(("VmRSS", "VmHWM")):
                out[line.split(":")[0]] = line.split(":")[1].strip()
        for line in open("/proc/meminfo"):
            if line.startswith(("MemAvailable", "MemTotal")):
                out[line.split(":")[0]] = line.split(":")[1].strip()
    return out


def _xla_metrics() -> dict:
    try:
        import torch_xla.debug.metrics as met
    except Exception:
        return {}
    out = {}
    for name in ("CompileTime", "ExecuteTime", "TransferFromDeviceTime"):
        with contextlib.suppress(Exception):
            data = met.metric_data(name)
            if data:
                out[name] = {"count": data[0], "total_s": round(data[1] / 1e9, 1)}
    with contextlib.suppress(Exception):
        out["aten_fallbacks"] = {n: met.counter_value(n) for n in met.counter_names()
                                 if n.startswith("aten::")}
    return out


def _heartbeat(log: Log, main: int, every: float = 60.0) -> None:
    """Log the main thread's innermost repo frames and host memory every *every* s."""
    def beat():
        while True:
            time.sleep(every)
            frame = sys._current_frames().get(main)
            where = [f"{Path(f.filename).stem}.{f.name}:{f.lineno}"
                     for f in traceback.extract_stack(frame)
                     if "tichubot" in f.filename][-4:] if frame else []
            host = _host()
            compiles = _xla_metrics().get("CompileTime", {}).get("count", 0)
            log.say(f"alive [{log.current}] {' < '.join(reversed(where))}  "
                    f"rss={host.get('VmRSS')} avail={host.get('MemAvailable')} "
                    f"compiles={compiles}")
    threading.Thread(target=beat, daemon=True).start()


def _stage(log: Log, name: str, fn, timeout_min: float, record: bool = True):
    """Run *fn*; log its result (if *record*) or traceback.  A hang past *timeout_min* exits."""
    log.current = name

    def expire():
        log.say(f"TIMEOUT in {name} after {timeout_min} min - stacks follow, exiting")
        log.put(name, {"status": "timeout", "minutes": timeout_min})
        faulthandler.dump_traceback(file=log.text, all_threads=True)
        log.text.flush()
        os._exit(3)

    timer = threading.Timer(timeout_min * 60, expire)
    timer.daemon = True
    t0 = time.time()
    compiles0 = _xla_metrics().get("CompileTime", {}).get("count", 0)
    log.say(f"--- {name}")
    timer.start()
    result = None
    try:
        result = fn()
        entry = {"status": "ok", "result": result if record else None}
    except BaseException as err:  # noqa: BLE001 - SystemExit included on purpose
        entry = {"status": "error", "error": f"{type(err).__name__}: {err}",
                 "traceback": traceback.format_exc()}
        traceback.clear_frames(err.__traceback__)
        del err
    finally:
        timer.cancel()
    gc.collect()
    try:
        mark_step()     # a leftover failing graph surfaces here, not in the next stage
    except Exception as err:  # noqa: BLE001
        entry["cleanup_error"] = f"{type(err).__name__}: {err}"
    entry["seconds"] = round(time.time() - t0, 1)
    entry["compiles"] = _xla_metrics().get("CompileTime", {}).get("count", 0) - compiles0
    entry["host"] = _host()
    log.put(name, entry)
    log.say(f"    {entry['status']} in {entry['seconds']}s"
            + (f": {entry['error']}" if "error" in entry else ""))
    return result


# ---------------------------------------------------------------- stages

def _env(args, dist, device) -> dict:
    out = {"python": sys.version.split()[0], "torch": torch.__version__,
           "platform": platform.platform(), "device": device,
           "rank": dist.rank, "world": dist.world, "cpus": os.cpu_count(),
           "threads": torch.get_num_threads(),
           "env": {k: v for k, v in os.environ.items()
                   if k.startswith(("XLA", "PJRT", "TPU", "OMP", "LIBTPU"))},
           "config": {k: getattr(args, k) for k in (
               "model", "amp", "format", "deal", "parallel", "rounds_per_iter", "colab",
               "minibatch", "epochs", "opponent_pool", "resume")}}
    with contextlib.suppress(Exception):
        import torch_xla
        out["torch_xla"] = torch_xla.__version__
    return out


def _deal(device) -> dict:
    """The device deal on XLA against the same function on the host.

    It is 62-bit integer hashing; a mismatch means TPU int64 maths differs.
    """
    xla = deal_hands_device(SEEDS, device).cpu()
    host = deal_hands_device(SEEDS, "cpu")
    cards = torch.sort(xla.flatten(1), dim=1).values
    return {"xla_equals_host_device_deal": bool(torch.equal(xla, host)),
            "rounds_differing": int((xla != host).flatten(1).any(1).sum()),
            "xla_deal_is_partition": bool(
                (cards == torch.arange(56).expand_as(cards)).all())}


def _randperm(device) -> dict:
    out = {}
    for n in (1000, 4096, 1 << 18, 1 << 21):
        t0 = time.time()
        p = randperm(n, device)
        x = torch.arange(n, device=device, dtype=torch.float32)[p[:1024]]
        mark_step()
        host = p.cpu()
        out[n] = {"is_perm": bool(torch.equal(torch.sort(host).values, torch.arange(n))),
                  "dtype": str(host.dtype), "gather_ok": int(x.numel()) == min(n, 1024),
                  "seconds": round(time.time() - t0, 2)}
    return out


def _old_seg_argmax(scores, seg, counts):
    """The scatter version that ran on the TPU in run 1."""
    b = counts.numel()
    top = scores.new_full((b,), float("-inf")).scatter_reduce_(0, seg, scores, reduce="amax")
    is_max = scores == top[seg]
    rel = torch.arange(scores.numel(), device=scores.device) - te.taken_offsets(counts, 0)[seg]
    sentinel = rel.new_full(rel.shape, scores.numel())
    picked = rel.new_full((b,), scores.numel()).scatter_reduce_(
        0, seg, torch.where(is_max, rel, sentinel), reduce="amin")
    return torch.minimum(picked, (counts - 1).clamp(min=0).to(picked.dtype))


def _packed_problem(g, b=300):
    counts = torch.randint(0, 12, (b,), generator=g, dtype=torch.int32)
    seg = torch.repeat_interleave(torch.arange(b), counts.long())
    scores = torch.randn(seg.numel(), generator=g)
    scores[::7] = scores[1::7][: scores[::7].numel()]    # some ties
    return scores, seg, counts


def _primitives(device) -> dict:
    """``scatter_reduce`` and the segment ops, XLA against CPU on the same inputs."""
    g = torch.Generator().manual_seed(0)
    out = {}
    idx = torch.randint(0, 50, (5000,), generator=g)
    for dtype in (torch.int64, torch.int32, torch.float32):
        src = torch.randint(0, 1000, (5000,), generator=g).to(dtype)
        for reduce, fill in (("amin", 10**6), ("amax", -10**6), ("sum", 0)):
            for include_self in (True, False):
                key = f"{reduce}_{str(dtype)[6:]}_{'self' if include_self else 'noself'}"
                try:
                    ref = torch.full((50,), fill, dtype=dtype).scatter_reduce(
                        0, idx, src, reduce, include_self=include_self)
                    got = torch.full((50,), fill, dtype=dtype, device=device).scatter_reduce(
                        0, idx.to(device), src.to(device), reduce, include_self=include_self)
                    mark_step()
                    got = got.cpu()
                    out[key] = "ok" if torch.equal(ref, got) else \
                        f"MISMATCH ref {ref[:4].tolist()} got {got[:4].tolist()}"
                except Exception as err:  # noqa: BLE001
                    out[key] = f"{type(err).__name__}: {str(err)[:200]}"
                    gc.collect()
                    with contextlib.suppress(Exception):
                        mark_step()

    scores, seg, counts = _packed_problem(g)
    ref = _old_seg_argmax(scores, seg, counts)
    real = counts > 0
    on = [t.to(device) for t in (scores, seg, counts)]
    for name, fn in (("old_scatter", _old_seg_argmax), ("new_dispatch", te._seg_argmax),
                     ("sorted", te._seg_argmax_sorted)):
        try:
            got = fn(*on)
            mark_step()
            got = got.cpu()
            out[f"seg_argmax_{name}"] = {
                "agree": int((got == ref)[real].sum()), "of": int(real.sum()),
                "zeros": int((got == 0)[real].sum()), "ref_zeros": int((ref == 0)[real].sum())}
        except Exception as err:  # noqa: BLE001
            out[f"seg_argmax_{name}"] = f"{type(err).__name__}: {str(err)[:200]}"
    lse_ref = te.segment_logsumexp(scores, seg, counts.numel())
    lse = te.segment_logsumexp(*on[:2], counts.numel())
    mark_step()
    lse = lse.cpu()
    out["segment_logsumexp_max_err"] = float((lse - lse_ref)[real].abs().max())
    return out


def _collectives(dist, device) -> dict:
    """In-graph all-reduces as the updates issue them, without the models around them."""
    out = {}
    x = torch.full((4,), float(dist.rank + 1), device=device)
    dist.sum_(x)
    mark_step()
    out["sum"] = x.cpu().tolist()
    out["sum_expected"] = float(dist.world * (dist.world + 1) / 2)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.ReLU(),
                              torch.nn.Linear(256, 1)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    for step in range(20):
        n = 512 * (1 + step % 3)
        inp = torch.randn(n, 64, device=device) + dist.rank
        loss = net(inp).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        dist.average_grads(net)
        opt.step()
        mark_step()
    probe = torch.cat([p.detach().flatten()[:8] for p in net.parameters()])
    mine = probe.clone()
    dist.sum_(probe)
    mark_step()
    out["params_identical_across_ranks"] = bool(torch.allclose(
        probe.cpu() / dist.world, mine.cpu(), atol=1e-6))
    return out


def _grad_average(args, dist, paths, device) -> dict:
    """``average_grads`` against the known mean, on the real play head and critic.

    Each rank's gradient is ``rank + 1 + step + i % 7`` from a real backward, so the
    mean is known exactly.  Three steps, because the held buffer is reused from the
    second on; once through ``_flat_views`` and once through the ``cat`` path.
    """
    types = model_bundle(args.model)
    play = ppo.load_heads(paths, device, args.model).play
    critic = (ppo.load_head(types["critic"].build, paths["critic"])
              if paths.get("critic") and Path(paths["critic"]).exists()
              else types["critic"].build()).to(device)
    flat_views = distributed._flat_views
    out = {}
    for name, module in (("play", play), ("critic", critic)):
        params = list(module.parameters())
        for mode in ("flat", "cat"):
            distributed._flat_views = flat_views if mode == "flat" else (lambda m, g: None)
            steps = []
            try:
                for step in range(3):
                    for p in params:
                        p.grad = None
                    loss = sum((p * float(dist.rank + 1 + step + i % 7)).sum()
                               for i, p in enumerate(params))
                    loss.backward()
                    dist.average_grads(module)
                    mean = (dist.world + 1) / 2 + step
                    err = torch.stack([(p.grad - (mean + i % 7)).abs().max()
                                       for i, p in enumerate(params)])
                    finite = torch.stack([p.grad.isfinite().all() for p in params])
                    mark_step()
                    steps.append({"max_err": float(err.max()), "all_finite": bool(finite.all()),
                                  "bad_params": int((err > 1e-3).sum())})
            except Exception as err:  # noqa: BLE001
                steps.append(f"{type(err).__name__}: {str(err)[:200]}")
            finally:
                distributed._flat_views = flat_views
            out[f"{name}_{mode}"] = steps
            distributed._FLAT.pop(module, None)
    return out


def _strata(device) -> dict:
    """``_Strata`` (argsort, bincount, randperm per member): unused on TPU so far."""
    opp = torch.arange(20_000, device=device) % 3
    perm = ppo._stratified_perm(opp, (0.5, 0.3, 0.2), 4, 1024)
    mark_step()
    host = perm.cpu()
    return {"n": host.numel(), "in_range": bool((host >= 0).all() and (host < 20_000).all())}


def _paths(args, dist):
    resolved = ppo.resolve_start(args) if dist.is_main else None
    return dist.broadcast_object(resolved)


class _DupCounter:
    """Wraps ``_Recorder.write`` to count real episodes written twice in one call."""

    def __init__(self):
        self.acc = {}

    @contextlib.contextmanager
    def installed(self):
        orig = te._Recorder.write
        counter = self

        def write(rec, kind, active, rounds, seats, *a, **k):
            episode = rounds * te.N_SEATS + seats
            real = active & (episode < rec.keep * te.N_SEATS)
            hits = torch.zeros(rec.b * te.N_SEATS, dtype=torch.int32,
                               device=active.device).index_add_(0, episode, real.to(torch.int32))
            dup, rows = (hits > 1).sum(), real.sum()
            old = counter.acc.get(kind)
            counter.acc[kind] = (dup, rows) if old is None else (old[0] + dup, old[1] + rows)
            return orig(rec, kind, active, rounds, seats, *a, **k)

        te._Recorder.write = write
        try:
            yield
        finally:
            te._Recorder.write = orig

    def read(self) -> dict:
        names = ("grand", "schupf", "tichu", "play")
        return {names[k]: {"episodes_hit_twice": int(d), "rows": int(r)}
                for k, (d, r) in self.acc.items()}


def _wave_stats(wave) -> dict:
    r = wave.rollout.to("cpu")
    n = r.n_steps[:, [0, 2]]
    kept = n > 0
    nk = n[kept].float()
    kind = r.kind[:, [0, 2]]
    per_kind = {name: (kind == k).sum(-1)[kept].float()
                for k, name in enumerate(("grand", "schupf", "tichu", "play"))}
    long = (n > te.STEPS_PER_SEAT)[kept]

    play = r.kind == te.PLAY
    at = (r.cand_off[play] + r.taken[play]).long()
    tids = r.cand_tids[at.clamp(max=max(r.cand_tids.numel() - 1, 0))] if at.numel() else at
    order = wave.finish_order().cpu()
    q = (lambda x, p: round(float(torch.quantile(x, p)), 1)) if nk.numel() else (lambda x, p: None)
    return {
        "ticks": wave.ticks, "dropped": wave.dropped,
        "episodes_kept": int(kept.sum()),
        "n_steps": {"mean": round(float(nk.mean()), 2) if nk.numel() else None,
                    "p50": q(nk, .5), "p90": q(nk, .9), "p99": q(nk, .99),
                    "max": int(nk.max()) if nk.numel() else None,
                    "frac_over_48": round(float(long.float().mean()), 4) if nk.numel() else None},
        "per_kind_mean": {k: round(float(v.mean()), 2) for k, v in per_kind.items() if v.numel()},
        "per_kind_max": {k: int(v.max()) for k, v in per_kind.items() if v.numel()},
        "per_kind_mean_over_48": {k: round(float(v[long].mean()), 2)
                                  for k, v in per_kind.items() if int(long.sum())},
        "pass_frac_of_play_records": round(float((tids == 0).float().mean()), 4) if at.numel() else None,
        "cand_len_play_mean": round(float(r.cand_len[play].float().mean()), 2) if at.numel() else None,
        "rounds_with_3plus_out": int(((order >= 0).sum(1) >= 3).sum()),
        "rounds": int(order.shape[0]),
    }


def _one_variant(args, paths, variant, xla_device) -> dict:
    name, where, greedy, amp, cap, dup = variant
    device = xla_device if where == "xla" else "cpu"
    if where == "cpu":
        torch.set_num_threads(8)
    heads = ppo.load_heads(paths, device, args.model)
    snapshot = ppo.freeze_heads(heads)
    actor = te.MixActor(te.HeadActor(heads, greedy=greedy),
                        [te.HeadActor(snapshot, greedy=greedy)])
    seeds = CPU_SEEDS if where == "cpu" else SEEDS
    # Greedy runs deal on the host so the CPU comparison sees the same hands.
    deal = "cpu" if greedy else args.deal
    driver = te.TensorDriver(actor, device=device, graphs=where == "xla", deal=deal,
                             record_seats=(0, 2), steps_per_seat=cap)
    counter = _DupCounter()
    out = {"variant": name, "deal": deal, "waves": []}
    manual_seed(1234, device)
    started = time.time()
    keep = None
    for i in range(2):
        if i and time.time() - started > 30 * 60:
            out["second_wave"] = "skipped: over budget"
            break
        t0 = time.time()
        with (counter.installed() if dup else contextlib.nullcontext()), \
                ppo.autocast(device, args.amp if amp else ""):
            wave = driver.run(seeds, [0] * len(seeds))
        stats = _wave_stats(wave)
        stats["seconds"] = round(time.time() - t0, 1)
        out["waves"].append(stats)
        keep = wave
    if dup:
        out["duplicate_writes"] = counter.read()

    if name.endswith("_vs_cpu") and keep is not None:
        torch.set_num_threads(8)
        cpu_heads = ppo.load_heads(paths, "cpu", args.model)
        cpu_actor = te.MixActor(te.HeadActor(cpu_heads, greedy=True),
                                [te.HeadActor(ppo.freeze_heads(cpu_heads), greedy=True)])
        t0 = time.time()
        ref = te.TensorDriver(cpu_actor, device="cpu", deal="cpu", record_seats=(0, 2),
                              steps_per_seat=cap).run(CPU_SEEDS, [0] * len(CPU_SEEDS))
        a, b = keep.rollout.to("cpu"), ref.rollout
        m = len(CPU_SEEDS)
        out["cpu_reference"] = _wave_stats(ref) | {"seconds": round(time.time() - t0, 1)}
        out["xla_vs_cpu"] = {
            "rounds": m,
            "same_n_steps": int((a.n_steps[:m] == b.n_steps).all(1).sum()),
            "same_finish_order": int((keep.finish_order().cpu()[:m] == ref.finish_order()).all(1).sum()),
            "same_kind_sequence": int((a.kind[:m] == b.kind).flatten(1).all(1).sum()),
            "same_score": int((keep.score().cpu()[:m] == ref.score()).flatten(1).all(1).sum()),
        }
    torch.set_num_threads(1)
    return out


def _updates(args, paths, device, world) -> dict:
    """One real-sized iteration on this rank alone, then each update on its own."""
    types = model_bundle(args.model)
    heads = ppo.load_heads(paths, device, args.model)
    critic = ppo.load_head(types["critic"].build, paths["critic"]) \
        if paths.get("critic") and Path(paths["critic"]).exists() else types["critic"].build()
    critic = critic.to(device)
    snapshot = ppo.freeze_heads(heads)
    pool = ppo.resolve_pool(args.opponent_pool, device, "tensor",
                            snapshot=snapshot, start=ppo.freeze_heads(heads))
    shares = None if pool is None else pool.shares
    n = max(args.rounds_per_iter // world, 1)
    seeds = list(range(20_000, 20_000 + n))
    assign = None if pool is None else assign_opponents(n, shares, random.Random(0))
    out = {"rounds": n}
    t0 = time.time()
    with ppo.autocast(device, args.amp):
        data = ppo.collect_tensor(
            heads, critic, None, seeds, parallel=args.parallel, snapshot=snapshot,
            gamma=args.gamma, lam=args.lam, device=device, graphs=True, deal=args.deal,
            opponent_pool=pool, assign=assign, fmt=get_format(args.format))
    out["collect"] = {"seconds": round(time.time() - t0, 1), "dropped": data.dropped,
                      "records": data.n_records, "ev": data.ev}
    return {"out": out, "data": data, "heads": heads, "critic": critic, "shares": shares}


def _update_one(args, ctx, which: str, device) -> dict:
    single = distributed.Dist()
    data, shares = ctx["data"], ctx["shares"]
    with ppo.autocast(device, args.amp):
        if which.startswith("critic"):
            critic = copy.deepcopy(ctx["critic"])
            opt = torch.optim.AdamW(critic.parameters(), lr=args.lr_critic, weight_decay=1e-4)
            opp, sh = data.opp, shares
            if which == "critic_strata":
                opp = torch.arange(data.pstates.shape[0], device=device) % 2
                sh = (0.5, 0.5)
            return ppo.update_critic(critic, opt, data.pstates, data.returns, 1, args.minibatch,
                                     scaler=grad_scaler(critic.model_type.dtype), dist=single,
                                     opp=opp, shares=sh, valid=data.valid)
        head = copy.deepcopy(ctx["heads"].modules()[which])
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr_head, weight_decay=1e-4)
        coef = ppo.entropy_coefs(args.ent_coef)[which]
        return ppo.update_head(which, head, opt, data.streams[which], 1, args.minibatch,
                               args.clip, coef, scaler=grad_scaler(head.model_type.dtype),
                               dist=single, shares=shares)


def _eval_and_save(args, ctx, dist) -> dict:
    torch.set_num_threads(1)     # what training runs the duel with
    heads = ctx["heads"]
    agent = ppo.eval_agent(heads, on_cpu=True)
    ref = ppo.eval_agent(ppo.freeze_heads(heads), on_cpu=True)
    games = 50
    t0 = time.time()
    result = ppo.duel(agent, ref, n_games=games, labels=("now", "start"))
    secs = time.time() - t0
    out = {"duel_games": games, "seconds": round(secs, 1),
           "projected_minutes_at_eval_games": round(secs / games * args.eval_games / 60, 1),
           "headline": ppo._headline(result)}
    if dist.is_main:
        critic = ctx["critic"]
        ppo.save_heads(heads, critic, None, PREFIX + "_save", 0)
        opts = {k: torch.optim.AdamW(m.parameters()) for k, m in heads.modules().items()}
        ppo.save_train_state(opts, torch.optim.AdamW(critic.parameters()), None,
                             ppo.EntropyFloor(1.0, 0.1, 0.01), PREFIX + "_save", 0)
        back = torch.load(ppo.CKPT_DIR / f"{PREFIX}_save_0_play.pt", map_location="cpu")
        live = {k: v.cpu() for k, v in heads.play.state_dict().items()}
        out["save_roundtrip_equal"] = all(torch.equal(back[k], live[k]) for k in live)
    return out


class _NanTrap:
    """Catches a rank's first non-finite play gradient before the all-reduce spreads it.

    Run 3 (2026-09-28): the play update went NaN in iteration 1 on some rank and
    the reduce copied it everywhere.  The check stays lazy (no extra graph cut) and
    is read after the step's own ``mark_step``; a bad step's gradients are zeroed
    so the run goes on, and the first one is replayed and dumped.

    Run 4 (2026-09-29): local grads were finite and the weights NaN after step 2
    on every rank.  So each step also flags the averaged grads (zeroed if bad),
    the clip norm and the weights after the step (restored if bad).
    """

    def __init__(self, log: Log, dist, dumps: int = 1):
        self.log, self.dist, self.dumps = log, dist, dumps
        self.last: dict = {}
        self.pending = None
        self.steps = self.hits = 0
        self.bad = {"reduced": 0, "norm": 0, "after_step": 0}
        self.first: dict = {}
        self.saved: list = []
        self._orig = (ppo._rescore, ppo.ppo_loss, distributed.Dist.average_grads, ppo.mark_step,
                      torch.nn.utils.clip_grad_norm_)

    def __enter__(self):
        rescore, loss, average, mark, clip = self._orig

        def _rescore(kind, head, obs, extra):
            self.last = {"kind": kind, "obs": obs, "extra": extra}
            return rescore(kind, head, obs, extra)

        def _loss(logp, logp_old, adv, entropy, *rest, **kw):
            out = loss(logp, logp_old, adv, entropy, *rest, **kw)
            self.last |= {"logp": logp, "logp_old": logp_old, "adv": adv,
                          "entropy": entropy, "loss": out[0], "rest": rest, "kw": kw}
            return out

        def _average(dist, module):
            last, self.last = self.last, {}
            if last.get("kind") == "play" and "loss" in last:
                named = [(n, p) for n, p in module.named_parameters() if p.grad is not None]
                flags = torch.stack([p.grad.isfinite().all() for _, p in named])
                ok = flags.all()
                snap = [p.detach().clone() for p in module.parameters()]
                for _, p in named:
                    p.grad.copy_(torch.where(ok, p.grad, torch.zeros_like(p.grad)))
                self.pending = {"args": (module, last, [n for n, _ in named], flags, ok, snap)}
            average(dist, module)
            if self.pending is not None and self.pending["args"][0] is module:
                reduced = torch.stack([p.grad.isfinite().all() for _, p in named]).all()
                for _, p in named:
                    p.grad.copy_(torch.where(reduced, p.grad, torch.zeros_like(p.grad)))
                self.pending["reduced"] = reduced

        def _clip(params, *a, **kw):
            norm = clip(params, *a, **kw)
            if self.pending is not None:
                self.pending["norm"] = norm.isfinite()
            return norm

        def _mark():
            pending, self.pending = self.pending, None
            if pending is not None:
                module, snap = pending["args"][0], pending["args"][-1]
                after = torch.stack([p.isfinite().all() for p in module.parameters()]).all()
                with torch.no_grad():
                    for p, s in zip(module.parameters(), snap):
                        p.copy_(torch.where(after, p, s))
                pending["after_step"] = after
            mark()
            if pending is not None:
                self._check(pending)

        (ppo._rescore, ppo.ppo_loss, distributed.Dist.average_grads, ppo.mark_step,
         torch.nn.utils.clip_grad_norm_) = _rescore, _loss, _average, _mark, _clip
        return self

    def __exit__(self, *exc):
        (ppo._rescore, ppo.ppo_loss, distributed.Dist.average_grads, ppo.mark_step,
         torch.nn.utils.clip_grad_norm_) = self._orig

    def _check(self, pending) -> None:
        module, last, names, flags, ok, snap = pending["args"]
        self.steps += 1
        stages = {"local": bool(ok)} | {k: bool(pending[k]) for k in self.bad if k in pending}
        for k in self.bad:
            if not stages.get(k, True):
                self.bad[k] += 1
                self.first.setdefault(k, self.steps)
        if not all(stages.values()) and sum(self.bad.values()) + self.hits <= 8:
            self.log.say(f"NaN trap: step {self.steps} finite by stage {stages}")
        if stages["local"]:
            return
        self.hits += 1
        params_ok = bool(torch.stack([s.isfinite().all() for s in snap]).all())
        if params_ok and len(self.saved) < self.dumps:
            try:
                self._dump(module, last, names, flags, snap)
            except Exception as err:  # noqa: BLE001
                self.log.say(f"NaN trap dump failed: {type(err).__name__}: {err}")
        elif self.hits <= 5:
            self.log.say(f"NaN trap: step {self.steps} non-finite again (params finite={params_ok})")

    def _dump(self, module, last, names, flags, snap) -> None:
        def bad(t):
            return int((~t.detach().float().isfinite()).sum()) if torch.is_tensor(t) else None

        def host(t):
            return t.detach().cpu() if torch.is_tensor(t) else t

        rescore, loss = self._orig[:2]
        extra = last["extra"]
        info = {"step": self.steps,
                "bad_grads": [n for n, f in zip(names, flags.cpu().tolist()) if not f][:10],
                "nonfinite": {k: bad(last[k]) for k in ("logp", "logp_old", "adv", "entropy", "loss")},
                "obs_nonfinite": bad(last["obs"]), "feats_nonfinite": bad(extra["cand_feats"]),
                "records": int(last["obs"].shape[0]), "cands": int(extra["seg"].numel())}
        # The weights the bad step saw, from before its optimiser step.
        head = copy.deepcopy(module)
        with torch.no_grad():
            for p, s in zip(head.parameters(), snap):
                p.copy_(s)
        where = next(head.parameters()).device.type
        with torch.no_grad(), torch.autocast(where, enabled=False):
            lp, _ = rescore("play", head, last["obs"], extra)
            info["device_fp32_logp_nonfinite"] = bad(lp)
        # The same minibatch and weights on the host, fp32, forward and backward.
        head = head.cpu().float()
        head.zero_grad(set_to_none=True)
        cx = {k: host(v) for k, v in extra.items()}
        lp, ent = rescore("play", head, host(last["obs"]), cx)
        l, _ = loss(lp, host(last["logp_old"]), host(last["adv"]), ent,
                    *[host(x) for x in last["rest"]], **{k: host(v) for k, v in last["kw"].items()})
        l.backward()
        info["cpu_replay"] = {"logp_nonfinite": bad(lp), "loss": float(l.detach()),
                              "grads_finite": all(bool(p.grad.isfinite().all())
                                                  for p in head.parameters() if p.grad is not None)}
        path = OUT / f"nan_r{self.dist.rank}_{self.steps}.pt"
        torch.save({"info": info, "state_dict": head.state_dict(),
                    "obs": host(last["obs"]), "extra": cx,
                    **{k: host(last[k]) for k in ("logp", "logp_old", "adv", "entropy")},
                    "rest": [host(x) for x in last["rest"]],
                    "kw": {k: host(v) for k, v in last["kw"].items()}}, path)
        self.saved.append(info | {"file": path.name})
        self.log.say(f"NaN trap: {json.dumps(info, default=str)}")

    def summary(self) -> dict:
        return {"play_steps_checked": self.steps, "nonfinite_steps": self.hits,
                "bad_after_local": self.bad, "first_bad_step": self.first, "dumps": self.saved}


def _train(args, dist, paths, log: Log) -> dict:
    """The real ``_run`` for two iterations under a throwaway prefix."""
    t = SimpleNamespace(**vars(args))
    t.debug = False
    t.iters, t.eval_every, t.eval_games = TRAIN_ITERS, 1, 20
    t.resume, t.prefix = "", PREFIX
    for kind, key in (("play", "policy"), ("tichu", "tichu"), ("grand", "grand"),
                      ("schupf", "schupf"), ("critic", "critic")):
        setattr(t, key, paths.get(kind, "") or "")
    t.critic2 = ""
    t0 = time.time()
    flat_views = distributed._flat_views
    if not FLAT_GRADS:
        distributed._flat_views = lambda module, grads: None
    with contextlib.ExitStack() as undo, _NanTrap(log, dist) as trap:
        undo.callback(setattr, distributed, "_flat_views", flat_views)
        try:
            ppo._run(t, dist)
        finally:
            log.say(f"NaN trap summary: {json.dumps(trap.summary(), default=str)}")
    return {"seconds": round(time.time() - t0, 1), "nan_trap": trap.summary()}


def _known_failures(device) -> dict:
    """Primitives expected to fail on TPU; each isolated, results informational."""
    out = {}
    probes = {
        "torch.randperm": lambda: torch.randperm(1000, device=device),
        "randint_int64": lambda: torch.randint(0, 100, (64,), device=device),
        "randint_int32": lambda: torch.randint(0, 100, (64,), device=device, dtype=torch.int32),
        "bool_mask_index": lambda: torch.arange(64, device=device)[torch.arange(64, device=device) % 3 == 0],
    }
    for name, fn in probes.items():
        try:
            x = fn()
            mark_step()
            x.cpu()
            out[name] = "ok"
        except Exception as err:  # noqa: BLE001
            out[name] = f"{type(err).__name__}: {str(err)[:300]}"
            gc.collect()
            with contextlib.suppress(Exception):
                mark_step()
    return out


def _summary(log: Log, world: int) -> None:
    deadline = time.time() + 10 * 60
    while time.time() < deadline:
        files = list(OUT.glob("rank*.json"))
        done = sum("known_failures" in json.loads(f.read_text()) for f in files
                   if f.stat().st_size)
        if done >= world:
            break
        time.sleep(15)
    merged = {f.stem: json.loads(f.read_text()) for f in sorted(OUT.glob("rank*.json"))}
    (OUT / "summary.json").write_text(json.dumps(merged, indent=1, default=str))
    lines = []
    for rank, stages in merged.items():
        for name, entry in stages.items():
            lines.append(f"{rank:7} {name:34} {str(entry.get('status')):8} "
                         f"{entry.get('seconds', '')}s  {entry.get('error', '')[:160]}")
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    log.say("summary written to " + str(OUT / "summary.txt"))


# ---------------------------------------------------------------- entry

def run(args, dist) -> None:
    log = Log(dist.rank)
    faults = open(OUT / f"rank{dist.rank}.faults", "w")
    faulthandler.enable(file=faults, all_threads=True)
    if hasattr(signal, "SIGTERM") and hasattr(faulthandler, "register"):
        # torchrun's SIGTERM after another rank dies: record where this one was.
        faulthandler.register(signal.SIGTERM, file=faults, all_threads=True, chain=True)
    device = dist.device(ppo.resolve_device(args.device))
    kind = torch.device(device).type
    torch.set_num_threads(1)
    if kind == "xla":
        set_matmul_precision("highest")
    log.say(f"debug run on {device}, rank {dist.rank}/{dist.world}; output in {OUT}")
    if dist.world == 1:
        log.say("single rank: collectives and grad_average check nothing across ranks")
    _heartbeat(log, threading.get_ident())

    # 1. Harmless.
    _stage(log, "env", lambda: _env(args, dist, device), 5)
    _stage(log, "deal", lambda: _deal(device), 20)
    _stage(log, "randperm", lambda: _randperm(device), 20)
    got = _stage(log, "paths", lambda: _paths(args, dist), 10)
    paths, _prefix, _start = got if got else ({}, "", 0)
    if not paths:
        log.say("no checkpoint paths - variant and update stages will run cold")
        paths = {k: "" for k in ("play", "tichu", "grand", "schupf", "critic", "critic2", "opt")}

    # 2. Per-rank overflow variants: no collectives, so one failing costs one rank.
    for variant in VARIANTS[dist.rank::dist.world] if RERUN_VERIFIED else ():
        _stage(log, f"overflow:{variant[0]}",
               lambda v=variant: _one_variant(args, paths, v, device), 60)

    # 3. A real-sized iteration and each update on its own, still rank-local.
    _stage(log, "strata", lambda: _strata(device), 20)
    ctx = _stage(log, "collect_for_updates", lambda: _updates(args, paths, device, dist.world), 45,
                 record=False) if RERUN_VERIFIED else None
    if ctx:
        log.put("collect_for_updates", log.stages["collect_for_updates"] | {"result": ctx["out"]})
        for which in ("critic", "critic_strata", "grand", "schupf", "tichu", "play"):
            _stage(log, f"update:{which}", lambda w=which: _update_one(args, ctx, w, device), 20)
        _stage(log, "eval_and_save", lambda: _eval_and_save(args, ctx, dist), 45)
        del ctx
        gc.collect()
    # Runs the old scatter argmax on purpose, hence after everything rank-local.
    _stage(log, "primitives", lambda: _primitives(device), 20)

    # 4. Collectives.  Run 1 segfaulted rank 2 inside the train loop's first
    # all-reduce-carrying sync, so the bare pattern goes first.
    _stage(log, "collectives", lambda: _collectives(dist, device), 20)
    _stage(log, "grad_average", lambda: _grad_average(args, dist, paths, device), 20)
    _stage(log, f"train_{TRAIN_ITERS}_iters", lambda: _train(args, dist, paths, log), 240)

    # 5. Known crashes, informational.
    _stage(log, "known_failures", lambda: _known_failures(device), 15)
    _stage(log, "xla_metrics", _xla_metrics, 5)
    if dist.is_main:
        _summary(log, dist.world)
    log.say("done")
