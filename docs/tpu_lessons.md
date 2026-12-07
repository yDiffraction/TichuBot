# Kaggle TPU: what we learned

Lessons from running `tichubot.rl.ppo.ppo` on a Kaggle TPU v5e-8, plus the Colab v5e-1 debugging setup. Read this before the next round of TPU work.

---

## 0. Status (2026-10-14)

| Area | State |
|---|---|
| Launch, PJRT topology, collectives | **Working.** `[dist] collectives ok: 8 ranks over xla` prints at startup. |
| Rollout (tensor env) on TPU | **Working and CPU-exact.** Greedy fp32 on TPU matched CPU in 128/128 rounds. bf16 matched in 116/128, which is expected rounding. |
| Critic and tichu/grand/schupf updates | Working, finite. |
| **Play-head update with 8 ranks** | **OPEN BUG.** The update goes NaN in iteration 1 (`play kl +nan |g| nan`). Local gradients are finite on every rank, but the weights are NaN by step 3. So the NaN starts in the cross-rank average, the clip or AdamW, and only on TPU. Debug run 5 was set up to test this (`FLAT_GRADS = False`, `grad_average` stage). **No session ever analysed run 5's output.** |
| Host RAM | Each compiled program costs about 60–120 MB of host RAM per rank, and it is never freed. This killed a run once (OOM). It is still the main risk for long runs. |
| Compile time | Iteration 1 is about 25 min and about 86% of that is compiling. A 10-iteration run on Colab compiled about 530 programs and was still adding 3–8 per iteration at iteration 10. |
| Persistent compile cache | Implemented (`TICHU_XLA_CACHE`, `tichubot/xla_cache.py`, `rl/ppo/precompile.py`). **Never verified on a TPU.** |
| Collection speed | About 580–650 s per 2048-round collect per TPU chip, against 63 s on 8 CPU threads locally. The tick loop is host-bound. Nobody has investigated this yet. |

---

## 1. Hardware and environment facts

- **Kaggle TPU:** a v5e-8 (`v5litepod-8`, `machine_shape: TpuV5E8`). It has 8 chips with **one TensorCore each** and **16 GB HBM per chip**. Host RAM is **387 GB**, shared by all 8 rank processes. The docker image is pinned by sha in `kaggle/kernel-metadata.json`, with torch / torch_xla **2.8**, Python 3.12, PJRT, and libtpu 0.0.21.
- **Colab:** a v5e-1 (sometimes v6e-1). It has one chip and about 47 GB host RAM (≈40 GB free at start). It shipped torch / torch_xla **2.9**, a different version from Kaggle.
- **Queue:** one Kaggle TPU session costs about **10 h of queue**, and you can only start a full run, not a quick test run. So every run has to debug as much as it can. (That is why `tpu_debug.py` exists.)
- **The Kaggle image pre-installs full TensorFlow**, which conflicts with torch_xla. Always run `pip uninstall -y tensorflow && pip install -q tensorflow-cpu` first.
- **The Kaggle image pre-sets single-process TPU placement env vars** (`TPU_PROCESS_ADDRESSES=local`, `TPU_SKIP_MDS_QUERY`, `TPU_WORKER_ID`, `TPU_HOST_BOUNDS`, …). See §3.2.
- **v5e is the right part for this code.** v2/v3 have 2 cores per chip; torch_xla drives those with two threads in one process, which would double-`init_process_group`. `_one_device_per_rank` refuses multi-rank on them.
- **Kaggle has no `dmesg`** (the container blocks it). Collect a `mem.log` yourself (see §2).
- **torch_xla can't be installed on the Windows dev box.** It ships only `manylinux_2_28_x86_64` wheels for cp310–cp313, while this machine runs Windows with CPython 3.14. WSL holds only `docker-desktop` and Docker isn't running. Even on Linux, `PJRT_DEVICE=CPU` never touches libtpu, so it wouldn't reproduce TPU-only bugs. **You can't build a TPU compile cache locally either**; it has to be built on a TPU.
- **The 13 GB of GPU memory was activations, not weights.** `v1_big`/`v2_big` hold about 26.5M parameters, around 106 MB in fp32. Making the parameters bf16 saves about 53 MB.

---

## 2. Notebook / launcher pitfalls

### The working launch cell (Kaggle)
```python
import os, subprocess
os.environ["OMP_NUM_THREADS"] = "1"
!pip uninstall -y tensorflow && pip install -q tensorflow-cpu
os.makedirs("/kaggle/working/torchrun_logs", exist_ok=True)
mem = subprocess.Popen(
    r"while true; do date +%T | tr '\n' ' '; free -m | awk 'NR==2'; sleep 30; done",
    shell=True, stdout=open("/kaggle/working/torchrun_logs/mem.log", "w"), stderr=subprocess.STDOUT)
try:
    !PJRT_DEVICE=TPU torchrun --nproc-per-node 8 --log-dir /kaggle/working/torchrun_logs --tee 3 -m tichubot.rl.ppo.ppo 2>&1 | tee /kaggle/working/torchrun_logs/launcher.log
finally:
    mem.kill(); mem.wait()
```
The current `kaggle/tichubot.ipynb` wraps this cell in `PRECOMPILE` / `TRAIN` switches and adds compile-cache restore/save cells.

| Error / problem | Cause | Fix |
|---|---|---|
| `OSError: Background processes not supported.` | ipykernel refuses any `!cmd` that ends in `&`. | Start the background logger with `subprocess.Popen` (or `os.system`, or a `%%bash` cell) and kill it in `finally`. |
| The memory logger line broke inside a generated notebook | Python escaping turned `tr '\n'` into a real newline when the notebook JSON was written. | Use `echo "$(date +%T) $(free -m \| awk 'NR==2')"`, which needs no escapes. **Inspect the raw strings of any notebook you generate.** |
| No progress bar, banner or tracebacks in the notebook | `--redirects 3` sends worker output only to the per-rank files. | Use **`--tee 3`**: it writes the same files and also streams lines with a `[defaultN]:` prefix. |
| Rank traceback lost; `IOStream.flush timed out`; torchrun shows `error_file: <N/A>` | Jupyter dropped the stderr, and `main` wasn't decorated with `@record`. | `main` now has `torch.distributed.elastic...errors.record`. Always pass `--log-dir`. |
| `@record` wrote nothing after a crash | `@record` only fires on a Python exception, and a SIGKILL never gets that far. | Read `launcher.log` (exit codes) and `mem.log`. |
| `-m tichubot...` imported the wrong code | An editable install pointing elsewhere (another checkout). | `cd` into the repo before `-m`. Locally, use `PYTHONPATH=.` or run from the repo root. If a new attribute is "missing", print `module.__file__`. |
| Kaggle ran the old code | The notebook clones `main` from GitHub. | **Commit and push before every run.** |
| Colab `git clone` failed with exit 128 and no message | Colab hides subprocess stderr. | The notebook prints git's stderr with the token masked and `.strip()`s the token. Usual causes: the fine-grained token lacks repo access, or "Notebook access" for the secret is off. |
| `Setting mat mul precision multiple times is not recommended` | torch_xla 2.8 logs this on **every** call, even the first. | Harmless. Not related to the NaN. |
| `SyntaxWarning: invalid escape sequence '\_'` in `torch_xla/experimental/gru.py` | A bug in the library's docstring. | Harmless. Silence with `PYTHONWARNINGS=ignore::SyntaxWarning`. |
| `Logging before InitGoogle()`, `Could not set metric server port ... SliceBuilder port 84xx` | libtpu logging noise, or a symptom of bad topology (§3.2). | Ignore once the topology fix is in. |
| The opt file shows `(not on disk)` | Fresh optimizer state. | Expected on a warm start from `ppo_r7_000`. |

### Config facts
- `ppo.yaml` is the config; **there are no CLI flags** (the `--parallel` style flags in old docstrings are stale).
- `parallel` is **per rank**. `rounds_per_iter` is the **total** across ranks: each rank takes `drawn[rank::world]`. With `16384 / 8 = 2048 = parallel`, each chip plays exactly one lockstep wave per iteration. A different round count causes a short last wave, which runs unpadded and compiles per tick.
- `CKPT_DIR = Path("checkpoints")` is relative to the working directory, so run from the repo folder.
- `env: python` on TPU technically degrades but is unusable: one Python-loop forward per decision means one tiny graph per decision.

---

## 3. Distributed / PJRT startup errors

### 3.1 `InitializeComputationClient() can only be called once` → SIGABRT on all ranks (run of 2026-09-20)
- **Root cause:** `init_process_group` was called with the default `env://` instead of **`init_method="xla://"`**. The `xla://` rendezvous handler (`torch_xla/_internal/rendezvous.py`) is the **only** thing that calls `pjrt.initialize_multiprocess` → `configure_topology` under torchrun. Neither torchrun nor `torch_xla.launch` does it. Without it, every rank asked for the whole board.
- **Why it was an abort and not a traceback:** `InitializeComputationClient` sets its "initialized" flag *before* it builds the client, inside a function-local static. If building throws, the next call re-enters and hits the `ABSL_CHECK`. `tpu.xla_device()` had a `try: xla.device() except: xm.xla_device()` fallback, and that fallback was the second call. **Never retry an XLA device or runtime init call in an `except`.**
- **Fixes:** `distributed.setup()` uses `init_method="xla://"` and takes `rank`/`world` from the group, not from the environment. It preflights three cases: ranks ≠ chips, a runtime already opened before the process group, and more than one device per rank.
- **Side finding:** importing torch_xla **sets `PJRT_DEVICE=CPU`** on a box without a TPU. That made `xla_available()` return True and `resolve_device("auto")` pick `xla`. `xla_available()` now means an actual TPU. Also, `PJRT_DEVICE=CUDA` would have chosen the xla backend while tensors sat on CUDA.
- **Rule from the torch_xla docs:** don't touch XLA devices at module scope or before `setup()`.

### 3.2 `Invalid --..._slice_builder_worker_addresses specified. Expected 8 worker addresses, got 1.` (2026-09-21)
- `configure_topology` only uses `os.environ.setdefault`. Kaggle pre-sets `TPU_PROCESS_ADDRESSES=local`, so that variable stayed at 1 address while `TPU_PROCESS_BOUNDS` and `TPU_PROCESS_PORT` were set for 8 processes (ports 8476–8483). libtpu then aborts.
- **Fix:** `tpu.clear_process_topology()` drops the placement vars torch_xla setdefaults, plus `PJRT_LOCAL_PROCESS_*`, before the runtime opens. `TPU_PROCESS_BOUNDS`, `TPU_CHIPS_PER_PROCESS_BOUNDS` and `CLOUD_TPU_TASK_ID` are moved to their host-wide spelling rather than deleted. It keeps the descriptive vars (`TPU_ACCELERATOR_TYPE`, `TPU_WORKER_HOSTNAMES`, `TPU_SKIP_MDS_QUERY`, `TPU_*_HOST_BOUNDS`); deleting those sends the lookup to a metadata server that Kaggle doesn't have.
- It is called **in each rank** on the torchrun path, because torchrun hands each child a copy of the parent's environment. It is called once in the parent for `tpu_launch.py` / `xmp.spawn`, which had the same latent bug. It logs `[dist] cleared pre-set TPU placement: TPU_PROCESS_ADDRESSES`.

### 3.3 Broadcast failures: `EOFError: Ran out of input` (twice: 2026-09-21 and 2026-09-22)
- **First time:** `dist.broadcast_object_list`. torch_xla has no real broadcast; it lowers it to `tensor * (rank == root)` plus an all-reduce, written back in place over a `torch.empty` buffer. Non-root ranks read the untouched buffer.
- **Second time:** the hand-rolled `_broadcast_object_xla` built `zeros + len(payload)` on rank 0 and plain `zeros` on the others, so ranks 1–7 still got size 0.
- **Deeper rule (inferred, not proven):** XLA may treat a compile-time constant as having the same value on every replica, and fold an all-reduce of it to `value × world` without talking to the other ranks. **Never feed a collective `torch.zeros`/`torch.empty` (or a constant filled only on rank 0).** Build it with `torch.tensor(host_list, device=xla)`, a real data transfer, identically on every rank.
- **Final fix:** `broadcast_object` on XLA uses **`xm.rendezvous(tag, payload)`**, which goes through the coordinator store rather than the HLO graph. The fallback `_broadcast_object_sums` builds identical tensors on every rank, puts `mark_step()` around each collective, and checks the length explicitly. Whether to fall back is decided by checking that `xm.rendezvous` *exists* (the same answer on every rank), never by catching an exception: one rank in a rendezvous while another is in an all-reduce is a hang.
- `pretrain_distill.py` broadcasts the run prefix through the same path.
- **Diagnostic trick:** `pickle.loads(b'')` gives `EOFError`; a correctly sized all-zero buffer gives `UnpicklingError: invalid load key`. An `EOFError` therefore means the size exchange failed, not the payload.

### 3.4 Startup collective self-test
`distributed._checked` runs at the end of `setup()` when world > 1. It does one all-reduce of `rank+1` (checked against `world*(world+1)/2`) and one `broadcast_object`, then prints `[dist] collectives ok: 8 ranks over xla`. Skip it with `TICHU_NO_DIST_CHECK=1`. It exists because a silently no-op `average_grads` would train on one rank's data for hours without any visible error.

### 3.5 `Supported lowering only of Sum all reduce ... MinComputation(s64, s64)` (2026-09-26)
- **TPUs have no native int64.** XLA emulates `s64`, and the only int64 all-reduce it can lower is **SUM**. `min_int` (used by `_schedule`) did a MIN.
- **It passed the startup test** because that test only used SUM. The first MIN came in the critic update, after a 25-minute first rollout.
- **The traceback pointed at `.item()`, not at `all_reduce`.** XLA is lazy, so expect any collective or lowering error to surface at the next host read.
- **Fix:** `_gather_int` has each rank write into its own slot of a per-rank vector, runs one int64 SUM all-reduce, and takes the min or sum in Python. **Any future MAX/MIN across ranks (e.g. agreeing on a pad size) must use `_gather_int`.**

### 3.6 Rank numbering is confusing (important when reading logs)
- The `[defaultN]` prefix is torchrun's **local rank**. `[rankN]` is `dist.get_rank()`, which the `xla://` rendezvous assigns by the chip's global ordinal and which is **not** torchrun's `RANK`. The `torchrun_logs/.../attempt_0/<N>/` folders use torchrun numbering. In one run, code rank 0 was folder 3.
- Never read `RANK`/`LOCAL_RANK` from the environment on this box. Use the group's rank.
- Every PJRT process sees its own chip as **`xla:0`**, so `f"xla:{local_rank}"` is wrong. On a single process, use `xla:0` rather than a bare `"xla"`, which doesn't compare equal to the device tensors report.

### 3.7 Seeding
- `seed: null` gives each rank its own random seed (from `load_config`), so deals differ per rank. That is fine.
- PPO originally never seeded torch, so all 8 ranks used the same sampling noise. `tpu.manual_seed(seed + rank, device)` now calls `torch.manual_seed` and also `xm.set_rng_state`, since torch_xla keeps its own per-device seed (default 101).
- **Placement matters:** it is called *after* all networks are built. Seeding per rank earlier would give each rank different initial weights.

### 3.8 Things that must match across ranks for collectives
- The number and order of collectives, plus each collective's shape, dtype and op. `min_int` keeps the number of minibatch steps equal across ranks; without it, the run deadlocks 15 minutes later on a timeout that looks unrelated.
- No input to a collective may be a compile-time constant on some ranks (§3.3).
- The shapes *around* a collective may differ per rank. Ranks don't need equal padded sizes; they compile different programs that contain the same collective. This was reasoned, not proven on the TPU.
- **Latent hazard:** `average_grads` skips params whose `.grad is None`. If one rank ever leaves a parameter unused, the flat buffer lengths differ across ranks, which means a hang or mixed-up gradients.
- `opponent_pool` loads via `_pool_member` → `load_heads(...)` **without a `model` argument**, so it defaults to `v1`. See §6.

---

## 4. XLA op and lowering bugs (TPU-only behaviour)

**Silent wrong answers are the dangerous class.** Compare TPU results against CPU on the same inputs.

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | `RuntimeError: ... Check failed: type1 != at::kBool && type2 != at::kBool` at `(onehot.cumsum(1) - 1)` in `_Groups` (first tick, 2026-09-22) | torch_xla's `cumsum` does **not** upcast a bool input (eager upcasts to int64; XLA's `cumprod` does too, `cumsum` doesn't). | Always pass `dtype=` on cumulative ops. There was also a **silent twin** in `tensor_engine.py:487` (bool cumsum → add gives a 1-bit prefix sum). The guard is `tests/xla_rules.py`, an autouse fixture in the 3 tensor suites. Eager already refuses every bool `sub`, so only cumsum differs. |
| 2 | `Check failed: Expected an array shape. Got (s64[8192], s64[8192])` (libtpu abort) | `torch.argsort(..., stable=True)` lowers to a **two-output sort node**. Its index output, handed to `index_copy_`/a slice/`index_select`, makes the backend ask for the shape of the tuple. | Append **`+ 0`** to every stable argsort whose result gets sliced or indexed. Sites: `tensor_env` opening, `_Strata` in `ppo.py`, `order_of`, `_seg_argmax_sorted`, `tpu.randperm`. `deal_hands_device` survives because `.view()` creates a fresh node. |
| 3 | `ValueError: X64 rewrite not implemented for rng s64[1]` (2026-09-26, the critic update) | `torch.randperm` lowers to a Fisher-Yates loop over an s64 `rng`, which the TPU X64 rewrite doesn't support. | `tpu.randperm(n, device)` = `torch.argsort(torch.rand(n)) + 0` on XLA. Used in update_head, update_critic, `_Strata`, pretrain_distill. **Same hazard:** `torch.randint` with int64 output, e.g. in `eval/simulate.py:459` (not on the TPU path). |
| 4 | **Every PLAY took candidate 0** (PASS if legal). About 15% of seat-episodes were "dropped" for exceeding 48 steps, a seat was asked tichu ~12×/round, play-update KL was 2.5, and greedy/sampled/bf16/fp32 games were identical. | **`scatter_reduce(reduce="amin", include_self=True)` returns all zeros on TPU** for int64, int32 and float32. (`amax`, `sum`, and `amin` with `include_self=False` are fine.) | `_seg_argmax_sorted` (two stable sorts, no scatter_reduce) is used when the device is in `STATIC_SHAPE_DEVICES`. Confirmed on TPU in debug run 2. **The drop warning looked like "the step cap is too small"; raising `STEPS_PER_SEAT` would have hidden the bug.** Proof method: a CPU replay with an always-pick-0 chooser matched every TPU statistic exactly. |
| 5 | `IndexError: index 365 is out of bounds` in `simulate.observe_batch` (eval on rank 0) | A knock-on effect of the NaN play head: `iql.seg_argmax` returns `counts.max()` for an all-NaN block. The eval path uses `iql.seg_argmax`, which still uses the broken `amin`. | Eval runs on host (CPU) copies, so the amin bug doesn't bite there. The NaN is the real bug (§8). |
| 6 | `F.one_hot` causes a host sync | It validates with `.max().item()` whatever `num_classes` says, 2170 host reads per wave. | Removed from the tensor path. |
| 7 | `Bernoulli` with `validate_args` on | Host reads. | Validation off for `env.binary_dist`. |
| 8 | A boolean-mask index `x[mask]`, `nonzero`, `repeat_interleave` | Data-dependent output shape: one compile per new count, plus a host read. | Use weights instead of selection (e.g. `explained_variance`), `searchsorted` instead of `repeat_interleave`, and `argsort` instead of `nonzero` (`Records.order_of`). Keep the dynamic versions on the non-static branch only. |
| 9 | `torch.searchsorted` (in `_region_play_cand`, `_play`) | **Suspected** CPU fallback (`at::native::to_cpu` showed up in a stack). Not confirmed. | Check `metrics_report()` for `aten::` counters. |
| 10 | `bincount(...).tolist()` in `_Strata` | A host sync, probably a CPU fallback. The output shape is fixed by `minlength`. | Left as is. |

General inference rules:
- **torch_xla lowers ATen ops itself and skips eager's implicit dtype promotions.** On the tensor path, always spell out dtypes.
- **int64 is emulated on TPU.** Expect gaps: int64 RNG, non-SUM int64 reductions, `scatter_reduce` min. Prefer int32 and float where you can, and sorts, which proved CPU-exact on TPU (the card deal uses 62-bit integer hashing and matched CPU).
- An **XLA_CHECK abort happens at trace time, one per run.** Each crash only shows the first unseen op, so expect a chain of these and use the debug script (§9) to find many in one run.
- AdamW's `.item()` calls in the update are its **CPU-resident step counter** (`fused=False` on XLA, since fused is only enabled for cuda/xpu). These are not device syncs; don't chase them.

---

## 5. Compilation, shapes and host memory

### 5.1 How XLA compiles here (not like CUDA graphs)
- Every op is lazy. `mark_step()` (`torch_xla.sync()`) collects all live tensors with pending IR, hashes the graph (structure, shapes, dtypes and which tensors are outputs), and compiles **synchronously on the host CPU** on a cache miss. It then dispatches asynchronously; the next host read blocks.
- A cache hit saves the compile but **not** the Python and tracing work. On a host-bound box, per-tick Python cost remains.
- A shape change **silently compiles a new program**. The output set is part of the key, so if a region sometimes leaves an extra temporary alive, you get two graphs for the same bucket.
- Python scalars in arithmetic are sent as data (no recompile), **except 0 and 1, which are folded in as constants**. Slices like `buf[:r]` bake `r` into the shape.
- **Compiled programs live in host RAM** (and in the disk cache), not in the 16 GB HBM. HBM only holds the running program's code and buffers, plus the weights and data. Each of the 8 ranks holds its own copy of every program.

### 5.2 Errors and fixes, in order
1. **Eager measurement wave = one compile per tick → 40 min in iteration 0, then SIGKILL (host OOM)** (run of 2026-09-22 23:24). `_TickGraphs` built its ladders from one eagerly played, measured wave. On XLA every eager tick is a new shape combination.
   → **Fixed ladder** on XLA (`TensorDriver(fixed_ladder=...)`, on by default for compile-per-shape devices). There is no measuring wave; the buckets are fixed geometric ladders:
   - row regions: 32, 64, …, 1024, then `width+1` (2049). The near-duplicate 2048 edge is dropped.
   - packed candidates (`play_cand`): 64, 128, …, 65536, then **`PACKED_TOP = 48× width`** (98,352), then **`PACKED_SPARE = 64× width`**.
   - **Measured:** the opening lead (tick 4, every round leads from a 14-card hand) packs **34.6–38.9× width** (~73 candidates/row; 42× at b=256). Every other tick packs **≤ 3.2× width** (median ~0.13×). Any top below ~39× sends the opening tick eager, i.e. one compile per wave. `width × MAX_CANDIDATES` (3.2M rows) is unusable. The opening size depends on the deal, not the policy.
   - The recorder had to **record at bucket sizes** too. Real-sized recorder slices were a new shape per tick.
2. **The whole tick was one graph → bucket choices multiply** (run of 2026-09-25, 40 min, worker SIGKILL). `mark_step()` was once per tick, so a program was the *combination* of every region's bucket for both sides. The `_TickGraphs` docstring claim that "ladders add instead of multiply" is true for per-region CUDA graphs but false for XLA.
   → `_TickGraphs.run` now calls **`cut()` (= `mark_step` on XLA) after each region and after each recorder write**. Compiles become roughly the *sum* of the ladders (~85 per side). The cost is about 10 hash lookups and dispatches per tick instead of 1, and no fusion across regions.
   - The earlier measurement before this fix: one side used 37 distinct tick programs over 2045 ticks; two sides used 99 over 2131 ticks (0.17% of the combinatorial ceiling).
3. **Per-head record count `N` was never bucketed.** `RECORD_PAD` pads the total stream to 8192, but `rows_of(kind)` split it into raw per-head counts, so `randperm(n)`, `_prescore`'s buffer and `_normalise` got a fresh shape every iteration.
   → `_bucket` **rounds up** to a power-of-two fraction (⅛) of each head's stream, and the padding gets a `weight` that is threaded through `ppo_loss`, `_normalise`, `_prescore` and `logp_drift`. The padding is numerically inert (loss, clipfrac and entropy are bit-identical; KL differs at 1e-7). Measured: the play head (~400k records) has 1 distinct shape over 1000 iterations at 4% waste; tichu has 2. **Rounding down was rejected:** it trades compiles against dropped data at a fixed rate.
   → `Records.order_of(kind)` uses `argsort((~match).int8, stable=True) + 0` and a clamped gather instead of `nonzero`, so **no op sees the raw count**. The clamp repeats the last *matching* row. Spilling into another head's rows would hand `segment_logsumexp` an empty segment, which gives a NaN.
4. **`explained_variance` used bool-mask selects + 3 host reads** → a weighted form with 0 dynamic shapes and 1 host read. Note that `mc` (the broadcast reward) is non-zero in padding slots, so weighting is mandatory. Summation order changes the result by about 2e-7, so the test tolerance is `abs=1e-5`.
5. **The precision check re-ran every iteration** → one tick went down the eager path every iteration and recompiled the tick body. It is now remembered on the head (`_precision_checked`).
6. **`_TickGraphs.fits` compared parameter addresses** even where nothing is captured, so `--snapshot-every` refitted every bucket edge, i.e. a full recompile. Fixed (sticky ladders when `backend is None`).
7. Add `mark_step()` after each optimizer step. Otherwise the whole `epochs × minibatches` nest becomes one graph.
8. Recommended but not done: a `mark_step()` before the update loops, so the rollout's pending work doesn't join the first minibatch's graph.

### 5.3 Remaining dynamic shapes
- `_Strata.perm`'s per-member `randperm` (only with a ≥2-member opponent pool).
- `T` crossing a `STEP_PAD: 8` edge recompiles the GAE scan.
- The first ticks of each side run unpadded until that side's one-time precision check (a few compiles).
- A short last wave (rounds ≠ k·parallel) runs unpadded.
- Update record counts drift as the policy changes, so new update shapes appear late in a run.

### 5.4 Host RAM: the real limit
- **Measured:** ~70–100 MB of host RSS per compiled program per rank (Colab: 58–120 MB), **never freed**.
  - Debug run 2: 116 compiles → +11 GB; a 2048-round collect (178 compiles) → +12–18 GB.
  - Run 3: iteration 1 took a rank from 7 → 34 GB; iteration 2's collect added +5 GB (82 compiles vs ~155 in iteration 1); the host was at 318/387 GB when the run stopped.
  - Colab single rank, 10 iterations: ~530 compiles, RSS 7.2 → 46.5 GB, **free RAM 40 GB → 0.77 GB**.
- Compiles roughly halve per iteration but had **not** reached zero by iteration 10 (3–8 new per iteration, mostly the play-head update).
- An OOM looks like this: one rank exits with `-9` (SIGKILL, in `launcher.log`), and torchrun then SIGTERMs the others. The surviving ranks' stack dumps all sit at the same `mark_step`/`Compile`, **which looks like a hang but isn't**.
- 8 ranks compiling concurrently also contend for host CPU.

### 5.5 How to measure compiles
- Run with `PT_XLA_DEBUG=1` (or `PT_XLA_DEBUG_LEVEL=2`): it prints the reason for each compile.
- `torch_xla.debug.metrics.metrics_report()` gives `CompileTime` (count and distribution), `UncachedCompile`, and `aten::` counters for CPU fallbacks.
- If `UncachedCompile` is still climbing after iteration 2–10, something is exceeding the ladder.
- **A wrong instrument gives a wrong conclusion:** a probe that cut a graph at every host read and keyed on per-op shapes reported ~2000 programs per iteration, which was off by 100×. Count at real `mark_step` boundaries or use the XLA metrics.

### 5.6 Timing observed
- Iteration 1: about 25 min, of which 1282 s out of 1489 s was compiling.
- 2048-round collect per chip: about 580–650 s even with correct games, against 63 s on 8 local CPU threads. The rollout tick loop is host-bound (~500 Python-driven ticks per wave × ~13 region calls). A faster chip doesn't help this.
- The pre-run estimate of 1.5–3 h for 1000 iterations was low-confidence and is now clearly optimistic.

---

## 6. Precision (bf16) findings

- **`SCORER_V1` can't run in bf16 or fp16.**
  - fp16: hidden activations reach about 3e7, past fp16's 65504. That gives `inf`, then `NaN`. This happened on the T4: `_seg_argmax`'s out-of-range sentinel then escaped and produced a CUDA `IndexKernel.cu` device-side assert.
  - bf16: the logits carry a per-state common-mode pedestal of ~1e5 (sd 3e4–5e4), while the within-block spread is ~9 nats. bf16 values at 1e5 are 512 apart, so the result is ~5% total-variation distance from fp32 and a different greedy move on ~1 decision in 6. **It never raises.** The pedestal is built inside the final `Linear(512,1)` (catastrophic cancellation; its bias was **71.9**), so rescaling between layers can't fix it.
- **On TPU, an fp32 play head fails the same way silently**, because torch_xla lowers fp32 matmuls to **one bf16 pass by default**. `_run` therefore forces `set_mat_mul_precision("highest")` on XLA. With V2 + autocast this barely touches the hot path (bf16 inputs ignore it), but it keeps the fp32 **shadow forward** of `_check_precision` honest.
- **`SCORER_V2` / `*_V2` heads:** a LayerNorm between every Linear and ReLU, the scorer ending in `LayerNorm → Linear(d,1, bias=False)`, and logits centred per state. Only the play scorer's output bias is removed, because it is invisible to the softmax and gets no gradient. V2 checkpoints are **not** loadable as V1 and the other way round.
- **Train with fp32 master weights + `torch.autocast("xla", bfloat16)`: `model: v2_big`, `amp: bf16`.** bf16 *parameters* barely move at `lr_policy 1e-5`: 8.4% of params moved after 50 AdamW steps, with final loss 0.59 vs 0.021. Only use `v2_big_bf16` with lr ≈ 1e-4.
  - There is one autocast region per iteration, with `cache_enabled=False`, so the weight-cast cache doesn't serve stale weights across optimizer steps.
  - Refused combinations: `amp` with an already-half bundle, `amp: fp16` (needs a live GradScaler), and `amp` with `env: python` + workers.
- **The guard:** `HeadActor._check_precision` compares against an fp32 shadow with autocast disabled, and raises `PrecisionOverflow` if mean total variation exceeds `POLICY_LIMIT` = 1%. Mean |Δlogp| and KL are misleading here: KL read 0.0078 while the greedy move differed 1 time in 6. V2 measured 0.58–0.61% under bf16, and its plateau sits close to the 1% limit.
- **Opponent-pool trap:** with `amp: bf16`, the autocast region covers *every* side. V1 checkpoints in `opponent_pool` (`ppo_r4_2800`, `bc`) were computed in bf16 and raised `PrecisionOverflow: model type scorer_v1/fp32 ...` at 3.36%. That is a real failure, not a false positive. Use `snapshot:1.0`, or keep frozen opponents out of autocast.
- bf16 needs compute capability ≥ 8.x, so `require_supported` refuses it on T4s (cc 7.5). On XLA the eval duel runs on host copies in fp32, which is a slightly different policy from the bf16 one being trained.

---

## 7. Other risks found

- **Eval on rank 0 only** (every `eval_every` iterations, on CPU) while ranks 1–7 wait at the next collective. If it exceeds the timeout (`TIMEOUT` = 15 min; whether the XLA backend enforces it is unverified), the waiting ranks die.
- **The precision check can fail on one rank alone.** That rank raises and the others hang until torchrun kills them, which is the same shape as other crashes.
- **Dropped seat-episodes** (`overflow="drop"`, default) are length-biased: they are the longest episodes. If more than a handful drop per iteration, investigate (see §4 row 4) before raising `steps_per_seat`. Each extra step costs about 85 MB at B=8192.
- The `RuntimeWarning: dropped N of 8192 seat-episodes` line is the canary for the argmax bug.

---

## 8. The open bug: play-update NaN with 8 ranks

- **Run 3 (2026-09-28):** `play ... kl +nan |g| nan` in iteration 1. The critic and the other heads stayed finite. `dlogp` was finite, so the pre-update rescore was fine. Rank 0's eval then crashed with the IndexError above; ranks 1–7 waited in the next all-reduce and were killed.
- **Ruled out on CPU** (static path forced, bf16, `ppo_r7_000`):
  - dropped episodes: 119 forced drops still gave a finite update.
  - a bf16 logit pedestal: v2_big logits are ≤ 24, and logp changes by ≤ 0.07.
  - the `mat mul precision` warning.
  - the same play update on 2 gloo ranks with the flat-buffer averaging: clean.
- **Run 4 (2026-09-29), using a NaN trap:** local play grads were finite on all 8 ranks at steps 1–2. The weights entering step 3 were NaN on all ranks. So the NaN arises **after the local backward: in the all-reduce, `clip_grad_norm_`, or AdamW.**
- **Prime suspect:** `distributed._flat_views` keeps one flat gradient buffer per model and **reuses its views across steps** (it is first reused at step 2). Related upstream reports, from search snippets only:
  - in-place ops giving wrong grads on TPU (pytorch/xla#1718);
  - grad aliasing lost under functionalization (xla#7174);
  - `clip_grad_norm_` silently passing non-finite norms (pytorch#46849).
- **Prepared for run 5** (`tpu_debug.py`, committed `0538aa0`):
  - a `grad_average` stage that checks the averaged value against the exact mean, for 3 steps, comparing the flat path with a `cat` path;
  - training with `FLAT_GRADS = False`;
  - a NaN trap at 4 points (own grads, averaged grads, clip norm, weights after step) that zeroes bad grads and restores weights so all iterations can run;
  - `TRAIN_ITERS = 10`, with a 240 min timeout.
- **Untried ideas:** rebuild the flat buffer every step; `mark_step` between the all-reduce and the clip; `XLA_DISABLE_FUNCTIONALIZATION=1` as a diagnostic; check that `exp_avg_sq`, the step counter and the clip norm are fp32 and guarded against 0/0.
- **Colab (single rank, 2026-10-14):** the `grad_average` and `collectives` stages passed, but with one rank they test nothing across ranks. Cross-rank bugs need Kaggle.

---

## 9. Debugging method that worked

- **`tichubot/rl/ppo/tpu_debug.py`** (enable with `debug: true` in `ppo.yaml`; same launch command). It writes `checkpoints/tpu_debug/{summary.txt, rank*.json, rank*.log, rank*.faults}`. Design rules:
  - put safe stages first and dangerous ones last;
  - isolate each stage (an error is logged and the next stage runs) and save results after every stage;
  - a timer dumps every thread's stack on a hang;
  - spread hypotheses across ranks (one variant per chip, CPU controls on other ranks);
  - add a `primitives` stage that tests suspicious ops on XLA against CPU;
  - add a once-a-minute **heartbeat** per rank: current stage, innermost repo frames, `VmRSS`, `MemAvailable` and the `CompileTime` count;
  - `RERUN_VERIFIED = False` skips already-confirmed stages so the train stage starts on a fresh host;
  - use `tpudebug_*` checkpoint prefixes so real runs and `resume: auto` aren't touched.
  - Still to fix: `tpu_debug`'s update wrappers (`_mark`, `_average`, the NaN trap) produce **different programs** from real training, so a debug run's compile cache only partly helps training.
- **Always send back** `checkpoints/tpu_debug/` *and* `/kaggle/working/torchrun_logs/` (`launcher.log`, `mem.log`, per-rank stdout/stderr). Several sessions wasted time without `launcher.log`. Rename the old folders before a new run.
- **Reading deaths:**
  - exit `-9` means SIGKILL, almost always the host OOM killer, and it leaves no Python trace;
  - `-6` means SIGABRT (XLA_CHECK / libtpu abort);
  - `1` means a Python exception (lowering check failure, compile error, TPU OOM).
  - A `faulthandler` dump from a SIGTERM has **no** "Fatal Python error" header; a real segfault or abort does.
  - torchrun reports whichever rank exits first, so the other ranks may have been about to fail the same way.
- **Reproduce the TPU path on CPU:**
  - force `STATIC_SHAPE_DEVICES` to include `cpu` and set `graphs: true`. Note that `tensor_env` imports `STATIC_SHAPE_DEVICES` **by value**, so patch it where it's used, or the gate stays off;
  - the Intel XPU on the dev box with capture off and padding on reproduces XLA's shapes;
  - `tests/xla_rules.py` emulates the cumsum promotion gap;
  - use a `TorchDispatchMode` to record op shapes per tick and find shape churn;
  - beware small configs: with `rounds_per_iter` small enough that heads fall below `minibatch`, you get artificial churn.
- **Prove a silent bug by replay:** reproduce the TPU statistics on CPU with a hypothesised wrong behaviour (e.g. always choose index 0). An exact match is strong evidence.
- **Local multi-rank limits:** gloo on the Windows box can't form a process group via torchrun (wrong hostname; `USE_LIBUV=0` ignored). Launch the ranks by hand with the env vars `setup()` reads.
- **Before claiming a fix works on TPU**, note it is reasoned, not executed. Each wrong guess costs a 10 h queue.

---

## 10. Compile cache (Kaggle ↔ Colab)

- `tpu.init_compile_cache(root, readonly)` calls `xr.initialize_cache` into a **versioned subfolder** named after the chip and the torch / torch_xla / libtpu versions, e.g. `v5e-torch2.9.0-xla2.9.0-libtpu0.0.21.1`. `v5litepod-N` and `v5e-N` are normalised to the same name. `python -m tichubot.tpu` prints the tag.
  - It is enabled whenever `TICHU_XLA_CACHE` is set, and it runs **before `distributed.setup()`**.
  - **Only rank 0 writes**; ranks 1–7 are read-only.
- Version mismatches tend to surface as a **failed load rather than a clean miss**, which is why the version goes in the folder name.
- **Kaggle → Kaggle (same image):** works. **Kaggle v5e-8 → Colab v5e-1:** only the rollout graphs can hit, and only with pinned matching versions (`TORCH_XLA_PIN` in the Colab install cell). The update graphs contain the 8-replica all-reduce and `/ dist.world`, so they always miss. **v6e:** different chip, no reuse.
- **`tichubot/xla_cache.py`** runs as a separate process so the notebook kernel never imports torch_xla. Commands: `restore`, `pack`, `sync`. **A Kaggle dataset version replaces all files**, so `sync` downloads the latest version, merges, and uploads; if the download fails, it uploads nothing. The dataset is set by `XLA_DATASET` in the notebook. It needs the `KAGGLE_USERNAME`/`KAGGLE_KEY` secrets and must be attached as an input *after* it exists. Inputs are read-only, so restore copies it to `/kaggle/working`.
- **`rl/ppo/precompile.py`** (notebook cell 4, `PRECOMPILE=True, TRAIN=False`):
  - it sweeps every rollout ladder step up front (`TICHU_PRECOMPILE` → `_compile_ladders`);
  - then it runs real iterations until 3 in a row with no new compiles (minimum 12, hard limit 60 or `--minutes 240`);
  - it never evaluates, saves or pushes, and it ignores `debug: true`.
- **Size:** estimated at 250–450 programs, but Colab showed ~530 in 10 iterations, still growing. Disk size is unmeasured; the RSS-based ceiling is 5–40 GB. Kaggle's output cap is 20 GB, and the tar is staged next to the unpacked cache. Check with `du -sh`, `find -type f | wc -l` and `find -size +10M`.
- **Watch host RAM during precompile:** around 46 GB per rank after 10 iterations, × 8 ranks on Kaggle.

---

## 11. Kaggle tooling (`tichubot/scripts/download_checkpoints.py`)

- New-style Kaggle tokens (`KGAT…`) must be sent as a **Bearer** token. The classic Basic `username:key` scheme now returns 401/403, so the script tries both.
- Pass your kernel as `--kernel <user>/<slug>`. The output listing pages at 500 files per page.
- **Output paths are nested** (`TichuBot/checkpoints/...`), so match `checkpoints` as any path component. `--prefix tpu_debug` fetches the whole folder, keeping its structure.
- `--logs` fetches `torchrun_logs/**` plus `probe_*` dumps and always re-downloads them. Checkpoints are skipped if present and written via `.part` files.
- The local `kaggle` CLI hit SSL certificate errors.

---

## 12. Checklist for new TPU-path code

1. No data-dependent shapes on the static path: no `nonzero`, bool-mask indexing, `repeat_interleave`, `unique` or unpadded slices. Pad to a bucket ladder and weight the padding.
2. Every stable `argsort` whose result is sliced or indexed gets `+ 0`.
3. No `torch.randperm` or int64 `randint`: use `tpu.randperm`. No `scatter_reduce` amin/amax-with-include_self for argmax: use sorts.
4. Spell out `dtype=` on `cumsum`, `sum` and the like over bools and ints. Prefer int32.
5. Cross-rank int reductions other than SUM go through `_gather_int`. Collective inputs are built identically on every rank from host data, never from `zeros`/`empty` filled on one rank.
6. No host reads (`.item()`, `.tolist()`, `float()`, `bool(t.any())`) inside ticks or minibatches unless they're the one deliberate sync.
7. Put `mark_step()` at region, optimizer-step and collective boundaries, and keep the output set of each region stable.
8. Never touch the XLA device before `distributed.setup()`. Never retry device/runtime init in an `except`.
9. Read ranks from the process group, not the environment. Use `xla:0` as the device.
10. Before a Kaggle run: commit and push, set `debug:` correctly, rename old `tpu_debug/` and `torchrun_logs/` folders, keep `rounds_per_iter = 8 × parallel`, keep `opponent_pool` free of V1 checkpoints under `amp: bf16`, and watch `mem.log`.
11. Test locally with the static path forced on CPU, plus `tests/xla_rules.py`, `test_tensor_env.py` (padded/fixed-ladder subset), `test_tensor_ppo.py` (shape-pinning test) and `test_ppo_scaling.py` (collective probe, seg_argmax). Never run the full suite.

---

## 13. Timeline of TPU runs

| Date | Run | What happened | Fix |
|---|---|---|---|
| 09-19 | Port | TPU support added; SCORER_V2 + autocast designed | §5, §6 |
| 09-20 | 1 | SIGABRT `InitializeComputationClient() can only be called once` | `xla://`, single init (§3.1) |
| 09-21 | 2 | `Expected 8 worker addresses, got 1` | `clear_process_topology` (§3.2) |
| 09-21 | 3 | EOFError in broadcast + `Expected an array shape (s64, s64)` | rendezvous broadcast, `+ 0` (§3.3, §4) |
| 09-21 | offline | Compile audit | per-head bucketing, `order_of`, `explained_variance` (§5.2) |
| 09-22 | 4 | EOFError again | `xm.rendezvous` + startup self-test (§3.3) |
| 09-22 | 5 | Bool `cumsum` sub check failed at the first tick | `dtype=` everywhere, `xla_rules.py` (§4) |
| 09-22 | 6 | 40+ min in iteration 0, SIGKILL | fixed ladder, record at bucket sizes (§5.2) |
| 09-23 | 7 | Rank exit 1, traceback lost | `@record`, `--log-dir` (§2) |
| 09-25 | 8 | Killed after 40 min, still compiling | `mark_step` per region (§5.2) |
| 09-25 | – | `Background processes not supported` | `Popen` memory logger (§2) |
| 09-26 | 9 | int64 MIN all-reduce not lowerable | `_gather_int`; torch seeding (§3.5, §3.7) |
| 09-26 | 10 | `X64 rewrite not implemented for rng s64` (randperm); 15% dropped episodes | `tpu.randperm`; `tpu_debug.py` created |
| 09-27 | debug 1 | Every PLAY = candidate 0 (`scatter_reduce amin` → 0); rank-2 segfault | `_seg_argmax_sorted` (§4) |
| 09-27 | debug 2 | Argmax fix confirmed; host OOM kill at 45 min | heartbeat, skip verified stages (§5.4) |
| 09-28 | debug 3 | Play NaN, eval IndexError | NaN trap (§8) |
| 09-29 | debug 4 | NaN arises after local backward | run 5 prepared: `FLAT_GRADS=False`, `grad_average` (§8) |
| 10-14 | Colab | Single-rank debug run on v5e-1: all stages ok; ~530 compiles in 10 iterations; RAM nearly exhausted | Colab mode, compile cache, precompile (§10) |
