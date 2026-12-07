# Plan: the PPO training pipeline in JAX (v2_big), CPU-verified before TPU

Goal: replace the torch/torch_xla training path (`tensor_env` → `tensor_ppo` → `ppo.py`,
8 processes under torchrun) with a JAX pipeline for the `v2_big` bundle that runs the
same program on CPU and on the Kaggle v5e-8, so that everything except raw speed is
tested locally before a TPU session is spent.

Scope: PPO self-play exactly as the last Kaggle run configured it (section 0), with
checkpoints/resume and evaluation. Out of scope: IQL, the Python env path, BC/distill
pretraining, and rule opponents (they are not used in training).

---

## 0. The training recipe to reproduce (last Kaggle run, commit fe77ee2, 2026-09-29)

The last kernel ran `ppo.yaml` under `debug: true`, so its `train_10_iters` stage is
`ppo._run` with the real config. Recorded config, plus the `ppo.yaml` values it inherits:

- Model `v2_big`, `amp: bf16` (fp32 weights and AdamW, bf16 arithmetic), format `v1`, `deal: device`.
- **Start from `ppo_r7_000`**, which is the distill-pretrained `distill_r1_100` renamed
  (commit ff2e5e4). Inspected without torch: it is exactly the `v2_big` layout
  (LayerNorm keys, scorer `512→1024→2048→1024→512` without an output bias, critic on 403 dims)
  and fp32. It has no `critic2` (`use_critic2: false`, so it isn't needed) and no `opt`
  file, so AdamW starts fresh: only the params need converting.
- Rollouts: 16384 rounds/iteration over 8 chips = 2048 rounds per chip, `replays: 1`;
  opponents `opponent_pool: snapshot:1.0`, a frozen learner copy in seats 1/3,
  refreshed every 10 iterations. Only seats 0/2 are recorded.
- PPO: `gamma 1.0`, `lam 0.95`, `clip 0.2`, `epochs 4`, `critic_epochs 2`, `minibatch 4096`
  (per chip), `lr_policy 1e-4`, `lr_head 1e-4`, `lr_critic 3e-4`, AdamW `wd 1e-4`, grad clip 100,
  entropy floor on (`ent_coef 0.01` start, target = 1.0× the first iteration's entropy, `ent_lr 0.1`),
  `critic_warmup 0`, `use_critic2: false` (heads use the perfect-information critic directly).
- Every 200 iterations: greedy duel vs the starting params (5000 deals, each played from
  both seatings; callers threshold 0.5), then save.

Reference numbers from the TPU runs (per chip, one 2048-round wave, learner seats only).
These are the "golden" values to check the JAX port against:

| quantity | value |
|---|---|
| records per wave | 54 137: play 39 317, tichu 6 628, grand 4 096, schupf 4 096 |
| steps per seat-episode | mean 13, p99 25, max 33 (cap 48 never reached) |
| candidates per **recorded** (non-forced) play decision | mean 8.5; 26% of play records are passes |
| candidates per decision incl. forced moves | mean ~6, p99 ~41 (`tensor_moves.py`) |
| ticks per wave | 470–750 |
| first-iteration stats (r7) | critic ev 0.46, loss 0.025; play H 0.52, kl 0.008, clipfrac 0.07; schupf H 3.14; grand H 0.12; tichu H 0.08 |
| torch_xla cost | 1183 s of a 1461 s iteration compiling (339 programs); 1999 device→host reads (277 s); 987 `searchsorted` CPU fallbacks; host RSS 37 GB per rank |
| outcome | play update non-finite in 38 of 40 steps (params NaN); the `IndexError` afterwards came from the eval probe reading NaN logits |

## 1. TPU lessons the torch_xla path paid for, and what the JAX design does about them

Sources: `docs/tpu_lessons.md` (the full history, Aug 18 to Oct 14), `tichubot/tpu.py`,
`tests/xla_rules.py`, `tests/test_ppo_tpu_safety.py`, `rl/ppo/tpu_debug.py` and its
committed run outputs. Section numbers like "L§4" refer to `docs/tpu_lessons.md`.

| # | What went wrong on TPU (torch_xla) | Where | JAX answer | CPU guard |
|---|---|---|---|---|
| 1 | A fresh compile per tensor shape; bucket ladders everywhere; a 240-min `precompile` pass and an XLA-cache dataset to survive it | `_TickGraphs`, `tensor_ppo` pads, `precompile.py` | Every shape is static by construction. One jitted program for the whole rollout (`lax.while_loop` over ticks) and one per update. Ladders, where still needed, are `lax.switch` branches **inside** one program, not separate programs | `assert_no_recompile`: run 3 iterations with different seeds, then check the jit cache size is unchanged and `jax_explain_cache_misses` logged nothing |
| 2 | The graph grows until a host read; `mark_step` sprinkled through the loops | `tpu.mark_step` callers | Not applicable: jit boundaries are explicit | n/a |
| 3 | `cumsum` on a bool keeps bool on XLA, so `-1` after it aborts and `+` after it miscounts | `tests/xla_rules.py` | JAX lowers every op itself, identically on CPU and TPU, so CPU results mean something. Still spell dtypes on every `cumsum`/`sum` over masks | Tests run with `jax_numpy_dtype_promotion="strict"` |
| 4 | `scatter_reduce(amin)` with `include_self` returned 0 on TPU for int64, int32 **and** float32 (every PLAY took candidate 0); s64 `randperm` would not compile; `searchsorted` fell back to CPU 987 times per iteration | `_seg_argmax_sorted`, `tpu.randperm` | `jax_enable_x64=False` everywhere, **including CPU tests**, so CPU sees the TPU's dtypes. Segment argmax via `segment_max` + masked `argmax` on a padded layout; permutations via `jax.random.permutation` | x64 asserted off in `conftest`; dtype checks on carries |
| 5 | A two-output sort sliced directly aborts libtpu (`+ 0` workaround) | `tensor_env.py:1122` | torch_xla-specific. Keep sorts out of the per-tick path anyway | Deviceless TPU compile (8.3) |
| 6 | float32 matmuls lowered to a single bf16 pass unless told otherwise, so the policy silently shifts | `tpu.set_matmul_precision` | Explicit precision per call site: `precision=HIGHEST` for fp32 reference paths, bf16 compute (`preferred_element_type=f32`) for the fast path. LayerNorm statistics and logits always fp32 | bf16-vs-fp32 policy drift test on CPU (CPU honours explicit bf16) |
| 7 | Kaggle presets a one-process TPU placement; torchrun's 8 ranks abort with `Expected 8 worker addresses, got 1` | `tpu.clear_process_topology` | One process owns all 8 chips, which is what Kaggle's preset describes. No torchrun, no env surgery | `jax.device_count() == 8` with `--xla_force_host_platform_device_count=8` |
| 8 | A failed PJRT init poisons the process (SIGABRT on next touch) | `tpu.xla_device` | First notebook cell prints `jax.devices()` before anything else runs | n/a |
| 9 | Per-device RNG seeding quirks (`xm.set_rng_state`, default seed 101) | `tpu.manual_seed` | Explicit `jax.random` keys, `fold_in(device_index)` inside `shard_map`. Threefry is backend-independent, so **the same seed deals the same hands on CPU and TPU** | Reproducibility test: same seed → bitwise equal iteration on CPU |
| 10 | Host RAM: every compiled program costs 60–120 MB of host RSS per rank and is never freed (Colab: 530 programs in 10 iterations, RSS 7 → 46 GB, free RAM down to 0.8 GB); 37 GB per rank in the last Kaggle run | L§5.4, tpu_debug runs 2/5 | One process; a handful of programs instead of hundreds; rollout buffers live on device; one small metrics read per iteration. The compile count is logged at every iteration, and the session stops itself if it grows after iteration 2 | `jax.transfer_guard("disallow")` around the jitted iteration in tests |
| 11 | Ranks running different numbers of minibatches desync collectives | `test_head_collectives_match…` | Inside `shard_map` every device runs the same program; dynamic trip counts are `pmax`ed and empty minibatches get zero weight | 8-fake-device test with deliberately uneven per-device record counts |
| 12 | Play weights NaN from step 2–3 on with 8 ranks. Local grads were finite on every rank, so the NaN arises in the all-reduce, clip or AdamW. Prime suspect: `_flat_views` reusing one flat grad buffer's views across steps. Ruled out on CPU: bf16 pedestal (v2_big logits ≤ 24), dropped episodes, 2 gloo ranks with the flat buffer. Run 5's output (`FLAT_GRADS=False`, also NaN) was never analysed | L§8, tpu_debug runs 3–5 | `lax.pmean` on the grad pytree, a pure optax AdamW, no aliased or reused buffers, so the prime suspect does not exist here. Per-step finite flags for grads, averaged grads, clip norm and weights stay in the metrics (the NaN trap, built in) | 10 iterations from the real `ppo_r7_000` weights, bf16 compute, 8 fake CPU devices: finite. **Necessary, not sufficient**: torch never reproduced it on CPU either, so the first TPU session repeats this stage before training (M9) |
| 13 | `IndexError: index 429 is out of bounds for dimension 0 with size 362` (the eval probe, fed NaN logits) | tpu_debug `train_10_iters` | **New risk in JAX: out-of-bounds gathers clamp and OOB scatters are dropped silently.** Every index into a padded buffer must target a real slot or an explicit sink row | Tests wrap the rollout and the update in `checkify` with index and NaN checks |
| 14 | TF in the Kaggle image grabs the TPU | notebook cell 4 | Keep the `tensorflow-cpu` swap; JAX gets "TPU in use" otherwise | n/a |
| 15 | Collection is host-bound: 580–650 s per 2048-round wave per chip, against 63 s on 8 local CPU threads (~500 Python-driven ticks × ~13 region dispatches) | L§0, L§5.6 | The tick loop is a `lax.while_loop` on device, with no Python per tick. This is the main speed win of the rewrite | Wave time on CPU is measured from M4 on; host dispatches per wave = 1 |
| 16 | The opening lead packs 34.6–38.9× B candidates (~73 per round, every round leads from 14 cards on the same tick); every other tick packs ≤ 3.2× B (median 0.13× B). Any ladder top below ~39× B sent that tick eager | L§5.2 | The opening lead is its own step outside the tick loop, with a fixed capacity of 48× B. The loop's `lax.switch` ladder only has to cover ≤ 4× B, plus one 48× B fallback branch for safety | Packed-size histogram per wave logged; a test asserts that the fallback branch is never taken on real deals |
| 17 | TPUs have no native int64: only int64 SUM all-reduce lowers (MIN failed 25 min into a run); int64 RNG fails; a collective fed a compile-time constant may be folded without communicating | L§3.3, L§3.5, L§4 | x64 off throughout. Collectives only on int32/float32 values computed from data. `pmax`/`pmin` on int32 | Deviceless TPU compile (M8.3) is the only CPU-side check for lowerability |
| 18 | The deal uses a 62-bit hash key (`deal_hands_device`) | `tensor_engine.py` | Same hash in `uint32` (the multiplies are mod 2³² anyway), then a two-key stable `lax.sort` on `(hi31, lo31)` instead of one int64 key: identical order, no int64 | Bitwise equal to `deal_hands_device` / `deal_hands` for 10⁵ seeds |
| 19 | Eval ran on rank 0 only, on host copies in fp32, while ranks 1–7 waited at the next collective (timeout risk; and fp32 eval is a slightly different policy from the bf16 one trained) | L§6, L§7 | The duel runs inside the same `shard_map`, on all chips, in the training dtype | n/a |
| 20 | bf16 guard: `_check_precision` refuses > 1% mean TV vs fp32; v2 measured 0.58–0.61%, close to the limit. A v1 checkpoint in the opponent pool under `amp: bf16` failed it at 3.36% | L§6 | The same TV measurement as an eval-time metric (sampled states, fp32 shadow forward) plus a CPU test. Pool members must be `v2_big`, checked at config load | bf16-vs-fp32 TV < 1% on `ppo_r7_000` rollout states |
| 21 | Dropped seat-episodes (> 48 steps) are length-biased, and were the canary for the argmax bug (15% dropped) | L§4 row 4, L§7 | Counted per iteration; more than a handful is treated as a bug, never fixed by raising `T` | Metric in the iteration line |

New JAX-specific things to watch for (not covered by the table above):
- `jnp.where(mask, f(x), 0)` still differentiates `f` on masked rows, so NaN gradients
  can leak through. Mask the **inputs** (e.g. finite large negatives, not `-inf`, for
  masked logits in bf16; never a softmax over an all-masked row).
- Python scalars that change per iteration (ent_coef, lr, clip) must be traced
  arrays, not static args, or each new value recompiles (lesson 1 again).
- `donate_argnums` on params, optimizer state and rollout buffers, or HBM doubles.
- TPU tiles pad the last dim to 128 and the second-to-last to 8: the 245/403/90/56/146
  feature dims cost more than CPU `memory_analysis` reports. Budget about 1.3× and
  consider zero-padding input dims to 256/512/128 in the first layer.
- Async dispatch: time with `block_until_ready`, never with the first host read.
- Compile counting: `jax.monitoring` listeners for compile events plus `jax_log_compiles`
  (the counterpart of `PT_XLA_DEBUG` / `metrics_report`). The persistent cache key
  includes the device topology, so dp=8 programs from Kaggle won't hit on a Colab v5e-1
  (same as torch_xla's update graphs, L§10).
- Dev box (L§1): Windows with CPython 3.14. torch_xla could not be installed there, but
  JAX CPU wheels exist for Windows, so the CPU test suite runs locally; check 3.14 wheel
  availability in M0. The deviceless TPU compile (M8.3) needs `libtpu`, which is Linux-only:
  run it in WSL or a cloud container.

## 2. Target architecture

New package `tichubot_jax/`, independent of torch at runtime. It reuses the pure-Python
reference (`game/engine.py`, `game/state.py`, `actions/table.py|enumerate.py|encode.py`,
`data/schema.py`, none of which import torch) as the constants source and the test oracle.

```
tichubot_jax/
  config.py        dataclass + ppo_jax.yaml loader (same keys as ppo.yaml where they still apply)
  tables.py        jnp constants from actions/table.py (3051 templates, BEAT, TAKE, POS, feat34)
  game/state.py    BatchState as a pytree (NamedTuple), deal_hands (port of _mix32 hash)
  game/engine.py   masked pure transitions: grand, schupf, play, pass/collect, dragon, finish, score
  game/encode.py   encode_state (245), encode_perfect_state (403), pre-round variants
  actions/moves.py legal_mask → compact [B,K] → materialise → action_features (90)
  models/          mlp_v2 (Linear→LN→ReLU…→LN→Linear), scorer with centred logits/no out bias,
                   callers, schupfer, critics; v2 / v2_big / tiny layouts; dtype policy
  models/convert.py .pt state_dict ⇄ param pytree (reads ppo_r7_000; export for simulate.py)
  env/rollout.py   the tick as a lax.while_loop; S stacked actor param sets; recorder
  ppo/returns.py   terminal rewards, replay baseline, GAE (reverse lax.scan), explained variance
  ppo/update.py    critic + 4 head updates, fixed-size minibatches with a candidate cap, optax AdamW
  ppo/train.py     iteration driver, entropy floor (host), snapshots/pool, logging, ckpt cadence
  parallel.py      Mesh("dp", n), shard_map wrappers, pmean/pmax helpers
  ckpt.py          save/load (npz/msgpack + train state), export to the torch .pt layout
  eval.py          on-device duel vs the start params: greedy, both seatings, callers at 0.5
tests_jax/         see 4
```

Key decisions:

- **Models are hand-rolled pure functions, not Flax/NNX.** Every network is an MLP with
  LayerNorm, so ~100 lines with an explicit param pytree. That makes torch conversion a
  rename plus transpose, keeps params trivially stackable for multi-actor rollouts, and
  avoids framework churn. Must match torch exactly: `LayerNorm eps=1e-5` (Flax defaults
  to 1e-6), scorer without output bias, logits centred per state, schupf/caller/critic
  output biases kept.
- **Dtype policy = the current `v2_big` + `amp: bf16`**: fp32 params and optimizer, bf16
  matmul inputs, fp32 accumulation, LN statistics, logits and losses. A `--fp32` switch
  gives the reference path for tests.
- **Rollout** keeps the proven phase register (skip/tichu/collect/enumerate/play/over) as
  the first port, written as whole-batch masked steps inside one `while_loop` body.
  Fusing micro-steps into one decision per tick is a later optimisation, after the
  differential tests pass.
- **Play scoring per tick**: the state tower runs on all B rows; candidates are packed into
  a flat buffer with `jnp.repeat(..., total_repeat_length=C)` segment ids; the scorer runs
  on `C` rows, with `C` picked from a small ladder via `lax.switch` (one program, no
  recompiles). The opening lead (~73 candidates per round on one tick, L§5.2) is a separate
  step before the loop with `C = 48·B`. Inside the loop the ladder is about
  `{B/4, B, 4B}` plus a `48·B` fallback that real deals never reach. Actors (learner/snapshot/pool members) are stacked param sets `[S, …]`;
  rows are routed per side, each side with its own packed buffer, via `vmap` over S.
- **Recorder** stores the compact trace (as `formats.Trace` does) plus candidate template
  ids (`int16`, flat `[B, 1024]` per round as `CANDIDATES_PER_ROUND`). `T = 48` steps per
  seat-episode as today (max observed 33). States are encoded after the wave, inside the
  update program. Overflow is counted, not raised.
- **Update**: records flattened to static `N_max = B·2·T` (learner seats) with a `valid`
  mask. Every head keeps today's semantics: 4096 records per minibatch, `ceil(n/4096)` steps
  per epoch with the last one weight-padded. The play head additionally needs a fixed
  number of candidate rows per minibatch; see 2.1.
- **Parallelism**: `shard_map` over a 1-D `dp` mesh. Rollouts are device-local; updates
  `pmean` grads and `psum` loss normalisers. Params stay replicated and are checked to
  stay equal in tests.
- **Interop**: a converter reads `ppo_r7_000_*.pt` (zip + pickle, so it can be done without
  torch) into the param pytree, and exports back to `.pt` so `eval/simulate.py` and the
  tournament scripts keep working.

### 2.1 The play minibatch: why candidates need a cap, and why a cap is enough

The play head scores every legal move of a decision, so a minibatch of 4096 decisions
feeds the scorer `sum(counts)` rows, and that sum changes with every minibatch. torch_xla
rounded it up to multiples of `PACK_PAD = 2048`, which meant a handful of compiled
programs. JAX needs one fixed row count `C` for the whole run.

The question is how much `sum(counts)` varies. Measured on TPU (table in section 0), a
recorded play decision has 8.5 candidates on average (forced moves are not recorded). A
minibatch of 4096 decisions therefore averages ~35k candidate rows. The sum of 4096
independent draws is very tight: even with a per-decision standard deviation of 20 (the
heavy tail is full-hand leads, p99 ~41), the sum's standard deviation is ~1.3k. So:

- **Fixed `C = 48k`** is 10σ above the mean. It wastes ~27% of the scorer rows, and in
  practice never overflows.
- If a minibatch does overflow, the records whose candidates don't fit get weight 0 for
  that step and are counted in the metrics. They come back with a different shuffle in
  the next epoch, so nothing hangs and nothing reads out of bounds.
- Memory at `C = 48k`: about 1.7 GB of bf16 activations for the scorer plus ~0.7 GB for
  the action tower. That fits well within 16 GB.

So the earlier "candidate-budget" idea (variable decisions per minibatch) is unnecessary:
the decision-count semantics stay exactly as they are. M5 measures the real per-decision
distribution from `ppo_r7_000` rollouts on CPU and sets `C` from it.

The rollout is a different case and keeps the `lax.switch` ladder. A tick has far fewer
decisions to average over, and the first lead of a wave puts all 2048 rounds at a
14-card lead at once, which means hundreds of candidates each.

## 3. Milestones (each ends with CPU tests green before the next starts)

**M0 Scaffolding.** Package, `pyproject` extras `jax = [jax, optax, numpy]` and
`tpu-jax = [jax[tpu]]`, `tests_jax/conftest.py` (8 fake CPU devices, x64 off, strict
promotion), pytest marker `jax`, helpers `assert_no_recompile`, `checkified`,
`no_transfers`.

**M1 Tables, encoders, move generation.** Port `tensor_state`, `tensor_moves`,
`tensor_encode` (already matmul/static-shaped, so mostly mechanical). Exit: for a few
thousand positions sampled by the Python engine, encodings are bit-exact vs `get_state` /
`get_perfect_information_state`, legal sets equal `get_moves`, and action vectors equal
`canonical_to_vector`.

**M2 Engine.** BatchState pytree plus every transition as `state → state`. Port the device
deal hash so a seed deals the same hands as `deal_hands_device`. Exit: whole rounds driven
by a deterministic chooser (e.g. candidate `hash(seed, step) % count`) match the Python
engine: same final scores and finish order, and the same trace at every decision.

**Status M0–M2: done** (`tichubot_jax/`, `tests_jax/`, 34 tests, ~30 s; run with
`python -m pytest tests_jax`). Notes for later milestones:
- State scalars are int32, not int8 (strict promotion; recorder may narrow in M4).
- `game/driver.py` is the phase register as a `while_loop` with a pluggable chooser;
  `HashChooser` picks by a hash of the action itself (cards + wish), so the oracle
  reproduces every choice without sharing candidate order. M4 builds on it.
- `tests_jax/oracle.py` is a torch-free transcription of `round_generator`, pinned to the
  real one when torch is importable (as are the deal hash and the copied score constants).
- checkify reports `mode="drop"` scatters as OOB, so code must not rely on dropped
  writes: trace writes use one-hot `where`; `compact` scatters into an in-bounds spare column.

**M3 Models + conversion.** v2, v2_big, tiny layouts; the forward for each head; dtype
policy; converter both ways. Exit: with torch installed (skipped otherwise), fp32 outputs
match torch to 1e-5 on random inputs for all six nets. A round trip torch → JAX → torch
is bit-exact. The bf16 policy is within a TV-distance budget of fp32 on real rollout states.

**M4 Rollout.** `while_loop` tick, stacked actors, packed scoring with the `lax.switch`
ladder, sampling, forced moves, recorder, overflow counters. Exit: the M2 differential
holds through the full rollout (deterministic actor). With sampling, the recorded logp
equals a fresh rescore (fp32). Three waves with new seeds compile nothing new. The wave
runs under `transfer_guard("disallow")` and `checkify` index checks.

**M5 PPO math.** Rewards, replay baseline, GAE as a reverse `scan`, critic values,
critic/critic2 updates (`use_critic2` and `critic2_blend` as today), the four head losses
(clipped surrogate, k3 KL, clipfrac, entropy), AdamW (wd 1e-4) + `clip_by_global_norm(100)`,
entropy floor on the host. Exit: GAE, baseline and explained variance match a numpy port
of `tensor_ppo` on random blocks. The first minibatch has ratio 1 and KL 0. Padded rows
change no gradient (compare against an unpadded run). From the real `ppo_r7_000` weights
(B≈256 on CPU), the first-iteration stats are close to the section 0 table (records per
kind per round, 8.5 candidates per play record, ev, entropies). The candidate-count
distribution is logged and `C` is set from it.

**Status M3–M5: done** (`models/`, `env/rollout.py`, `ppo/`; 36 more tests, ~3 min, plus the
opt-in `TICHU_JAX_GOLDEN=1` r7 test). Notes:
- `python -m tichubot_jax.ppo.golden --rounds 256` plays one iteration from `ppo_r7_000` on CPU
  (bf16 compute, snapshot = r7 in seats 1/3). Measured vs the section 0 table: records/round
  26.5 (26.4); grand/schupf/tichu/play per round 2.0/2.0/3.39/19.1 (2/2/3.24/19.2); candidates
  per play record 8.9 (8.5); passes 25% (26%); ev 0.45 (0.46); critic loss 0.023 (0.025);
  H play 0.53 (0.52), schupf 3.16 (3.14), grand 0.12 (0.12), tichu 0.076 (0.08).
- **C stays 49152**: a 4096-decision play minibatch carries 36.4k candidate rows, sd 1.6k
  (per-decision sd ~26, max 829), so 49152 is ~8σ. Records that do not fit are counted as
  `unusable` and weighted out.
- The rollout ladder covers the opening lead in-loop: `(B/4, B, 4B, 48B)` per side, picked by
  `lax.switch`, so the opening needs no separate step (it is the one tick at the top rung).
  Forced moves are not scored. Sides are packed and scored separately.
- checkify (JAX 0.12) crashes on scatters produced by `vmap`, so the per-side scoring loops
  over sides in Python. optax is not clean under strict promotion; its step runs under
  `numpy_dtype_promotion("standard")`.
- Recorded logp equals the update's rescore (fp32, 1e-5); r7's bf16 play policy is under 1%
  TV from fp32 on real states; JAX dists and their gradients match torch's.
- critic2 is supported (`prepare(critic2_params=...)`, `update_critic(view="state")`) but the
  recipe keeps it off.

**M6 Multi-device.** Wrap rollout and update in `shard_map`. Exit, on 8 fake CPU devices:
params identical across devices after K iterations. Deliberately uneven record counts
per device neither hang nor bias the update. A rerun with the same seed is bitwise
identical, and `1×8B` vs `8×B` agree statistically.

**M7 Driver, checkpoints, eval.** Iteration loop, snapshot opponent refreshed every 10
iterations (two stacked param sets: learner and snapshot), entropy floor, metrics line
equivalent to today's, save/resume (params + AdamW + floor state), `.pt` export, on-device
duel vs the start params every `eval_every`. Exit: 4 straight
iterations equal 2 + resume + 2 bitwise. A tiny-bundle run of ~30 iterations on CPU
measurably beats its starting params in the duel (kept short; marked slow).

**M8 TPU readiness, still on CPU.** Every Kaggle session costs ~10 h of queue, so
everything that can fail without a chip must fail here.
1. Full-size `v2_big`, real `parallel: 2048` per device: `jit(...).lower().compile()` on CPU
   and `memory_analysis()` for the rollout and each update, scaled by ~1.3 for TPU tiling
   and checked against 16 GB HBM per v5e chip. Tune ladder sizes and the candidate budget here.
2. One full-size iteration on CPU with 1–2 fake devices and a small B, to prove the real
   config runs end-to-end (slow, run once, not in CI).
3. Optional but high value: a deviceless TPU v5e AOT compile (`libtpu` installed, compile
   against a v5e topology description without a chip). This catches unsupported lowerings
   (lesson 5) and HBM overflow before any Kaggle session. Feasibility needs checking at
   the start of M8.
4. A recorded "golden" first iteration on CPU (seed, deals, per-head stats) for comparison
   on TPU.

**Status M6–M8: done** (`parallel.py`, `config.py` + `ppo_jax.yaml`, `ckpt.py`, `eval.py`,
`ppo/train.py`, `aot.py`; tests `test_m6_parallel.py`, `test_m7_train.py`, `test_m8_readiness.py`).
Run with `python -m tichubot_jax.ppo.train [key=value ...]`. Notes:
- `shard_map` with `check_vma=False` and explicit collectives. Uneven record counts: every
  device runs the `pmax` step count; rows past a device's records weigh 0, and every loss,
  advantage and critic normaliser is global (`psum`), so each record weighs the same
  wherever it lives (torch instead ran the `min` step count and skipped records). Checked:
  8 uneven devices give the same loss and gradient norm as 1 device holding all records.
- Params stay bitwise identical across devices; a rerun is bitwise identical; greedy
  `1x8B` equals `8xB` decision for decision (logp to 1 ulp).
- Each iteration: rollout program, learn program (critic then the four heads, params and
  AdamW donated), one host read. Deal seeds come from `(seed, iteration)`, keys from
  `fold_in(seed, iteration)`; the snapshot is refreshed on the global iteration and saved,
  so 4 iterations equal 2 + resume + 2 bitwise. The driver raises if an iteration after
  the second compiles anything, and on any non-finite flag (local grads, all-reduced grads,
  params; lesson 12).
- Checkpoint: `out_dir/<prefix>_<iter>/{params,opt,snapshot}.npz` + `state.json`, loaded into
  templates (shape/dtype checked), plus `.pt` files for `eval/simulate.py` when torch is present.
- Duel: greedy, both seatings, in the training dtype, on all devices, in waves of at most
  `parallel` rounds per device; reference = the start params. A policy against itself
  scores exactly 0. A 30-iteration tiny run (4x64 rounds, lr 1e-3) beats its start by
  +516 +- 3 points per deal (opt-in `TICHU_JAX_SLOW=1`).
- Memory, v2_big bf16, 2048 rounds per device. CPU `memory_analysis` x1.3: rollout 4.6 GiB,
  learn 11.7 GiB. **Deviceless TPU compile** (`libtpu==0.0.53.*` for jax 0.12.1, in a venv;
  `JAX_PLATFORMS=cpu python -m tichubot_jax.aot --tpu v5e:2x4`): everything lowers; per chip
  rollout 2.35 GiB, learn 2.23 GiB, duel 1.05 GiB of 16; compiles 52 s, 67 s, 42 s. No
  ladder or cap change needed. The CPU estimate is pessimistic by ~5x for the learn program.
- **TPU compile stall at small batches**: the rollout program compiles in ~60 s at 1024-2048
  rounds per chip, but at 512 or 128 the TPU layout-assignment pass runs for more than 7
  minutes (every piece of the tick compiles quickly at 128; only the tick inside the
  `while_loop` stalls). The ladder is not the cause. So TPU runs, the TPU compile test and
  the parity fingerprint all use 2048 rounds per chip; don't try a small smoke run on TPU.
- `tichubot_jax/golden_r7.json` (from `python -m tichubot_jax.ppo.golden --record ...`): the first
  iteration's stats at 256 rounds plus a greedy fp32 fingerprint of 2048 rounds (scores and
  digests of every record) for the M9 parity stage. `TICHU_JAX_FULL=1` runs one real-config
  iteration (r7, bf16) on 1 CPU device (its learn program needs ~9 GiB of host RAM).

**M9 TPU deployment.** A Kaggle TPU session costs ~10 h of queue and only full runs can
be started (L§1), so there is no quick smoke run. The first TPU session must check
everything and then train, in one go:

1. **Colab v5e-1 first** (cheap; dp=1, same code): `jax.devices()`, compile times, one
   wave and one update at full B, golden comparison (M8.4), HBM use. Pin the same
   `jax`/`libtpu` versions as on Kaggle. This is a pip install for JAX, unlike torch_xla,
   which was bound to the image.
2. **`tichubot_jax/tpu_session.py`**, the counterpart of `tpu_debug.py`, following its
   design rules (L§9). Stages run safest first, each isolated, with results flushed to
   `checkpoints/jax_session/` after every stage and a heartbeat (stage, RSS, compile count):
   - devices and versions;
   - deal and rollout parity with CPU (greedy fp32, 128 rounds; expect 128/128 as torch_xla did, L§0);
   - collectives over 8 chips;
   - bf16 TV check;
   - one update with every finite flag;
   - then **real training continues in the same process** from `ppo_r7_000`, with the
     finite flags live. On the first non-finite flag it dumps the offending tensors and
     stops cleanly; it doesn't hang.
3. Notebook cells: clone; swap TF for tensorflow-cpu; `pip install jax[tpu]==<pinned>`;
   persistent cache dir (reuse `xla_cache.py` restore/pack/sync with a jax/libtpu tag; the
   cache is expected to be small); run; push back `checkpoints/jax_session/` and the
   memory log (L§9 "always send back").
4. Keep `rounds_per_iter = 8 × parallel`, which is asserted at config load.

Keep the torch pipeline untouched until a JAX run has matched it on the duel metric.

## 4. Test strategy (respecting "tests are slow")

- Separate `tests_jax/`, marker `jax`; tiny bundle and B≈16–64 by default. Only the
  milestone's own tests run during development, never the whole suite.
- Oracle = the torch-free Python engine and encoders, so the JAX tests need only
  `numpy` + `jax` (torch parity tests skip if torch is absent).
- Every TPU-specific property is a CPU test: static shapes / no recompiles, no implicit
  transfers, OOB and NaN checks via `checkify`, x64 off, 8-device `shard_map`, bf16 drift,
  memory analysis.
- One slow, opt-in "real config" test (M8.2), run by hand before each deployment.

## 5. Rough sizing (per v5e chip, B=2048, v2_big, bf16 compute)

- Records per wave: ~54k (39k play). Trace + candidate-id buffers stay well under 1 GB
  (candidate ids are 2048×1024×int16 ≈ 4 MB).
- Play update: ~10 minibatches per epoch × 4 epochs = ~40 optimizer steps per iteration,
  each with `C = 48k` candidate rows (≈2.4 GB of activations; see 2.1).
- Rollout: 470–750 ticks per wave. Scorer compute scales with the packed candidates per
  tick, not with the 1544 maximum.
- Compile budget: one rollout program plus one update program per head. Expect minutes,
  not the 20 minutes per iteration torch_xla spent, and a persistent cache brings that
  close to zero on later sessions.

## 6. Order of work and effort

M0–M2 are the bulk of the porting risk but mechanical (≈2.5k lines of masked torch become
pure functions). M4 and M5 carry the design risk. M6–M8 are mostly wiring plus tests.
Suggested order: M0 → M1 → M2 → M3 (parallel with M2) → M4 → M5 → M6 → M7 → M8 → M9.

## 7. What is deliberately dropped or deferred

- torchrun, `distributed.py`, `tpu.py`, `_TickGraphs`/CUDA graph capture, `precompile.py`,
  `tpu_debug.py`, `sync_debug.py`, the probe (replace with `jax.profiler` traces).
- Rule opponents (not used in training; `.pt` export keeps offline evaluation possible),
  pool members other than `snapshot`, `replays > 1` (kept as a code path with a test, since
  it is cheap), output formats other than `v1`, IQL, BC/distill.

## 8. Decisions

1. Start from `ppo_r7_000` (distill-pretrained, exact `v2_big` fit). Params are converted
   and AdamW starts fresh, since the checkpoint has no optimizer file.
2. Play minibatches keep 4096 decisions, with a fixed candidate cap (2.1).
3. No rule opponents; the recipe is the last Kaggle run's (section 0).
4. No BC/distill in this rewrite.

Merged in from `docs/tpu_lessons.md`: lessons 10, 12 and 15–21, the opening-lead
ladder, and the single-session staged TPU run (M9).
