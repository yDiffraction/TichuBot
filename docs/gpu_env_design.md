# Batched GPU environment — plan

## Goal

Self-play collection is single-threaded CPython that the accelerator cannot touch.
Put the nets on this box's iGPU and they fall to **12% of a 1024-round lockstep
rollout**; the other 88% is engine, enumeration and state encoding, and that part
is the same work whichever device the nets sit on. The target machine has a strong
GPU and a weak CPU, which makes this the binding constraint rather than a nuisance
— a faster card cannot reach the part that is now almost all of the rollout, and a
weaker CPU makes that part bigger.

The proposal is to re-express the environment as batched tensor ops: game state as
`[B, ...]` tensors, legality as a computed `[B, 1264]` boolean mask, the two state
encoders as elementwise reductions, and `round_generator`'s control flow as a phase
tensor with masked branches. Rounds then advance in lockstep on device, and nothing
crosses the process boundary because there are no worker processes.

Projected 1–2 orders of magnitude against the current worker pool on the target
hardware. That is composition arithmetic over one measured factor and one estimated
one, so treat it as a hypothesis with a falsification point (stage 5) rather than a
target. The measured floor is smaller and firmer: ~3x even on this box's iGPU, which
is the machine where the GPU is the handicap.

## Where the time actually goes

A 1024-round lockstep rollout, one fresh process per row, warmed, ~65 recorded
steps and 86–91 ticks per run. Read the **share** column, not the wall clock: this
laptop throttles, and repeating the first config last gave env Python 11.91 s
against 8.66 s for byte-identical work. So env Python is ~9–13 s with no device
dependence — it cannot have one, it is the same Python — and the trustworthy
numbers are the within-run shares and the nets column, where the ratios are large
enough to survive the drift.

| nets on | nets | nets share | env Python | wall | rounds/s |
|---|---|---|---|---|---|
| cpu, 1 thread | 9.63 s | 53% | 8.66 s | 18.30 s | 56 |
| cpu, 16 threads | 2.40 s | 16% | 12.74 s | 15.13 s | 68 |
| **xpu** | **1.25 s** | **12%** | 8.89 s | 10.14 s | 101 |

So the iGPU runs the rollout's forwards **7.7x faster than one CPU thread** and
~1.9x faster than all sixteen — and having done so, leaves the rollout ~88% Python.
That is the whole argument in one row: the device work is already close to free and
the Python is not.

Inside that env Python (xpu row): engine + `enumerate_legal_actions` 3.06 s,
`get_perfect_information_state` 2.83 s, `get_state`/`pre_round_state` 1.95 s,
`canonical_to_vector` + stack 0.46 s, `Step` construction 0.36 s.

**Warm-up is not optional when measuring this.** Unwarmed, the first call into each
head pays lazy runtime init and kernel compilation on whichever head the round asks
first: four `grand` calls measured 0.84 s against 0.01 s on CPU. That inflated an
earlier reading of the xpu nets column from 1.25 s to 3.45 s — a 2.8x error, all of
it against the GPU. `phases` now runs a throwaway rollout first.

Two things this overturns, both of which are written down as settled elsewhere in
the repo and were true when measured:

- **`pool.py`'s "the GPU spends more time launching kernels than running them."**
  True of the ~24-state ticks it was measured on. A lockstep rollout at
  `parallel=1024` feeds the play head a **mean batch of 683 states / ~4400 candidate
  rows**, where the iGPU is 7.7x a CPU thread. The rollout forwards want the GPU;
  only the Python around them does not.
- **`ppo.py`'s "collection is 83% of an iteration."** On this box, at 512
  rounds/iter with the nets on `xpu`, one real iteration splits collect 23% /
  critic 6% / head updates 69%. The inversion is a property of this hardware — a
  fast CPU and a bad iGPU — and the target box inverts it back hard: a strong GPU
  shrinks the 69%, a weak CPU inflates the 23%, and collection goes to ~95%.

Play-head forward, µs/call, batch × ~4 candidates:

| batch | cpu 1-thread | cpu 16-thread | xpu | xpu vs cpu-1 |
|---|---|---|---|---|
| 24 | 2 219 | 1 149 | 2 576 | 0.86x |
| 256 | 18 881 | 7 192 | 4 264 | 4.4x |
| 1 024 | 126 677 | 21 542 | 9 099 | 13.9x |
| 16 384 | 2 574 850 | 334 202 | 98 612 | 26.1x |

Baseline to beat: the production path, 14 workers, 1024 rounds, `--parallel 256`,
**322 rounds/s** (23 per worker). It beats the best in-process figure above by 3.2x,
so the pool is not the thing to remove first — but it is well short of 14 cores'
worth, and both causes are ones this plan deletes: ~270 MB of pickled `Step`
objects travelling back per 1024 rounds, and each worker's lockstep being
`rounds_per_iter/workers` wide (73 rounds at 1024/14) rather than the
`--parallel 256` that was asked for, which costs it the batch efficiency the table
above is all about. How much each contributes is not measured; a run at
`--parallel 73` in-process would separate them.

## Why `LUT_PLAN.md`'s table is the wrong mechanism here

That plan has the right *representation* — a frozen id space with legality as a
bitset row — and, for a GPU, the wrong *mechanism*. It precomputes 79.8M rows into
11.9 GiB, costing ~9.6 core-hours to build, mmap'd read-only across workers with
2 MB huge pages, with "if the table reaches SSD the design inverts" as a live risk.

On device you compute the row instead, because every ingredient is already an
elementwise op over a `[B, 17]` rank-count tensor. That deletes the 12 GB, the
core-hours, the memory-placement problem, and the both-code-paths risk of a partial
table — and it deletes both of the plan's compromises:

- **The singles trap** (`LUT_PLAN.md:94`) only bites a rank-multiset *key*. With the
  hand present as `[B, 56]` on device, per-suit singles are "legal if held" for
  free, so candidate counts do not change and `taken_idx` needs no recheck against
  the preprocessed BC data.
- **The fixed 1264-logit head is not needed.** `mask.nonzero()`, `mask.sum(1)` and a
  gather out of a constant table rebuild exactly the existing packed
  `(cand_feats, seg, counts)` layout on device, so `ScorerStack` and the BC
  checkpoint carry over unchanged. The plan's ~2.3x-vs-3.1x tradeoff disappears
  along with the retrain it was buying.

The two plans are not rivals for the same slot. If collection ever has to run on
CPU cores again, the LUT is still the right answer there. This one assumes the
target box's GPU.

## Design

State, all resident on device, `B` rounds in flight:

    hand        [B, 4, 56] bool     card presence per seat
    counts      [B, 4, 17] int8     derived rank multiset, maintained incrementally
    suit_mask   [B, 4, 4, 13] bool  per-suit rank presence, for straight flushes
    played_by   [B, 4, 56] bool     what each seat has put down
    won         [B, 4, 56] bool     trick winnings, for scoring
    trick       [B, 3] int16        (combo_type, rank, length) of the top play
    phase       [B] int8            which decision each round is waiting on
    turn, trick_owner, pass_count, finish, wish, calls, ...

`phase` is what replaces the coroutine. `round_generator` is a Python generator per
round holding its own program counter; the tensor env makes that counter explicit
and every branch a masked update. The `while alive` loop in `env.rollout` already
groups by decision kind and answers each group with one batched forward, so the
outer shape of the driver survives — it is the generator's private state that has
to go.

**Legality, computed not looked up.** Per tick, into `[B, 1264]`:

- pairs / triples / four-bombs: `counts >= k`, three comparisons
- full houses: `triple[:, :13, None] & pair[:, None, :13]`, one outer product
- straights: 5-wide sliding window over the rank-present mask with a one-slot
  Phoenix gap budget — `unfold(1, 5, 1).sum(-1)`, the same window scan
  `_combo_availability` already does with bit tricks
- pair straights: the same over the pair mask
- straight flushes: run scan over `[B, 4, 13]`, a `cumsum` difference
- beats-the-trick and wish restriction: gather from a ~270 KB constant table keyed
  on `(combo_type, rank, length)`, then AND. The wish rule ("if nothing matches,
  restrict nothing") is `where(matching.any(1, keepdim=True), matching, mask)`.

**Candidate packing.** `nonzero()` on the mask gives `(lane, shape_id)` pairs;
`counts = mask.sum(1)` is the ruler; `cand_feats` is bits 56:90 gathered from a
constant `[1264, 34]` table concatenated with bits 0:56 scattered from the decoded
cards. Output is byte-identical in layout to what `PolicyActor.act` builds today,
so `play_dist`, `segment_logsumexp` and `taken_offsets` are untouched.

`nonzero` is data-dependent and costs one host sync per tick — ~100 per rollout,
negligible. Do not pad to a fixed `T_max` to avoid it: p99 is 42 candidates but the
max is 700, and truncating changes the game.

**Cost model.** A tensor env is launch- or bandwidth-bound, not FLOP-bound, so its
cost is `ticks × ops_per_tick × per_op_cost` and is **flat in `B`** until bandwidth
binds. `ticks = 86–91` is measured. `ops_per_tick ≈ 250–300` is estimated by reading
the code — ~80 for legality, ~25 for packing, ~70 for the two encoders, ~40 for the
engine apply, ~40 for phase bookkeeping — and is the noisiest input to every
projection below.

- **This iGPU**, per-op 0.29 ms at B=8192 (bandwidth-starved, ~1.9 GB/s effective):
  ~8 s per 8192 rounds, **~1000 rounds/s** against 322 measured today. ~3x, on the
  box whose GPU is the weak part. This is the floor.
- **A strong discrete GPU**, launch-bound at ~6 µs/op: ~0.17 s per rollout
  regardless of `B`, **~50 000 rounds/s** at B=8192. CUDA graphs or
  `torch.compile` reduce launch overhead further.
- Against the target box's weak CPU — unmeasured, but this box yields 23
  rounds/s per worker in the pool — the ratio is large enough that the honest
  statement is **1–2 orders of magnitude**, and the top of that range should not
  be defended before stage 5.

## Build order — each stage verifiable before the next depends on it

`round_generator` and `enumerate_legal_actions` are the oracles throughout, exactly
as `enumerate_legal_actions` is the oracle in the LUT plan. `tests/test_ppo.py`
already pins the generator against `simulate.play_round`, so the chain from rules to
tensors stays unbroken.

1. **State representation and the two encoders.** `[B, 4, 56]` presence plus derived
   `counts` and `suit_mask`; then batched `get_state` and
   `get_perfect_information_state` against the scalar versions, bit-exact on
   float32, over states harvested from real rollouts. **47% of the rollout** on the
   xpu row (1.95 s + 2.83 s of 10.14 s) and no new game logic, and it fixes the
   representation everything above depends on. Do this first because it is the
   cheapest thing that can be wrong in a way that matters.
2. **Legality for one tick, no table.** The six generators above plus the trick and
   wish masks, differential-tested against `enumerate_legal_actions` on random and
   adversarial hands. Assert set equality of shape ids, not just cardinality.
3. **Card decode.** Shape id + hand → which physical cards leave, reproducing
   `get_moves`'s canonical picks including the all-one-suit swap
   (`engine.py:379`). Verify the full `CanonicalAction` round-trips, since this is
   what makes bits 0:56 of the action vector match.
4. **Engine apply.** `play` / `player_pass` / `next_player` / `_mark_finished` /
   trick award / `done` as masked updates. Test by replaying recorded games through
   both and comparing the whole state tensor after every ply.
5. **One whole round, B=1.** Wire phases 1–4 behind the phase tensor and run full
   rounds against `round_generator` on shared seeds: same decisions offered, same
   order, same terminal score. **This is the falsification point for the whole
   design** — reach it before optimising anything, and before committing to the
   remaining stages.
6. **Batch it, then keep the lanes full.** B in flight, then lane refill. Rounds end
   at different ticks, so the tail runs half-empty: the measured mean play batch is
   683 of 1024 lanes, i.e. **~33% idle**, and a fixed-B tensor env pays for idle
   lanes where the current `alive` list does not. Refilling finished lanes with fresh
   deals recovers it, and is the difference between the projection and 0.67 of it.
7. **Replace the collection path.** `ppo.collect` and `ppo_pool.collect` become one
   device-resident implementation; `Step` objects become tensor columns and the
   ~270 MB/iteration IPC disappears.

## Invariants worth asserting continuously

- Computed mask, decoded, equals `enumerate_legal_actions` for the same state. The
  single invariant that matters; everything else is convenience.
- `counts` and `suit_mask`, maintained incrementally, equal a from-scratch
  recomputation. Incremental drift is the likeliest bug that only shows after
  thousands of rounds — keep this behind a debug flag and leave it on during early
  self-play, as the LUT plan says for the same reason.
- The legal set is never empty for an unfinished seat (pass is always available off
  lead unless a wish forces a play).
- Every lane's `phase` is reachable from its predecessor. The Python version cannot
  represent an impossible program counter; the tensor version can, so it has to
  check.
- `STEP_CAP` per lane, and the asserts in `round_generator` (three distinct schupf
  cards, all held) need masked equivalents rather than being dropped.

## Known traps

- **Phoenix is the correctness surface.** Three separate rules, each currently a
  branch that a tensor version has to reproduce exactly: `trick_top_rank` depends on
  the card *underneath* a Phoenix single (`engine.py:112-125`); a Phoenix standing in
  at the bottom of a straight is scored one *above* the window's end
  (`engine.py:399-402`); `phoenix_substitute_rank` picks the minority group in a
  full house and the first gap in a straight. Get these into stage 2's differential
  test deliberately, with hands constructed to hit them, not by sampling.
- **Singles are suit-specific, most things are not.** `get_moves` emits one single
  per physical card while collapsing pairs and triples onto a canonical
  representative (`engine.py:276-278`). The tensor version keeps that asymmetry for
  free, but only if the mask axis is shapes and the *cards* are a per-lane decode.
  Conflating the two is the one modelling mistake that silently changes the policy's
  distribution.
- **`detect_combo` must not survive into the hot path.** Once a move is a shape id,
  `(type, rank, length)` is a table property. If it is still being called per
  decision, the port is incomplete.
- **The projection's weak input is `ops_per_tick`, not the hardware.** It is read off
  the code, not measured, and a factor of 3 there moves the answer by a factor of 3.
  Count actual kernel launches at stage 6 and update this file.
- **This box cannot validate the upper projection.** Its iGPU is bandwidth-starved:
  a `[65536, 17]` elementwise op costs 135 µs against the CPU's 31 µs, and per-op
  cost at B=8192 is 0.29 ms where a discrete card would be launch-bound near 6 µs.
  Ratios measured here transfer; absolute GPU throughput does not.
- **Memory at large B.** At B=2048 the recorded steps are ~600 MB of `obs`, `pstate`
  and candidate features. Storing legality as a `[N, 1264]` bitset instead of
  materialised candidate rows drops that to ~21 MB, but only for storage — the
  forward still needs the packed rows.
- **Determinism.** Seeds currently drive `random.Random(seed).shuffle(deck)` per
  round, and `--replays` depends on the same seed dealing the same cards. Dealing on
  device must reproduce that or `replay_baseline` silently stops being a control
  variate.

## What this does not replace

Two cheap wins are independent of all of the above and worth taking first if the
target box needs throughput before this lands:

- **A batched inference server.** Workers keep the engine and encoders; one process
  gathers every worker's pending states per tick into a single forward, and the
  lockstep-width bug goes with it. **Worth ≤2.1x on collection, not 7.7x** — the
  per-forward speedup is not the rollout speedup. Each pool worker runs
  single-threaded with the nets on its own core, where they are 53% of its time
  (row 1), so offloading them frees that 53% and no more; Amdahl caps it at
  1/(1−0.53). Worth having, ~150 lines, and thrown away by stage 7 rather than
  built on. Note it is *not* worth much on the in-process path, where the nets are
  already down to 12% and the ceiling is 1.14x.
- **`get_perfect_information_state` off the per-decision path.** **28% of the
  rollout** (2.83 s of 10.14 s), recomputable in one batched pass per round from a
  compact log, and needed only for the critic. The largest single line item that can
  be attacked without touching the game rules.

## How the numbers were measured

Harness in `bench/gpu_env_probe.py`, so this is re-runnable rather than
re-derivable:

    PYTHONPATH=. python bench/gpu_env_probe.py phases 1024   # rollout split, per device
    PYTHONPATH=. python bench/gpu_env_probe.py forward       # play head, cpu vs gpu vs batch
    PYTHONPATH=. python bench/gpu_env_probe.py launch        # per-op latency and the tick model
    PYTHONPATH=. python bench/gpu_env_probe.py pool          # the 322 rounds/s baseline
    PYTHONPATH=. python bench/gpu_env_probe.py iter          # collect-vs-update split
    PYTHONPATH=. python bench/gpu_env_probe.py actions       # action space and candidate counts

`phases` is `env.rollout` with a `perf_counter` pair around each phase and the actor
split into encode / forward / record, which is why it attributes `get_state` and
`get_perfect_information_state` separately from the engine. Its `record` timer
brackets `pstate` as well, so `record`-only is the difference.

The action space, over 400 rounds under a random policy: 13 833 distinct
`CanonicalAction`s, 8 107 ignoring `mahjong_wish`, **687 distinct shapes** of the
LUT plan's 1264. Candidates per play decision: mean 6.5, median 4, p95 19, p99 42,
max 700; 0.44% of decisions exceed 64 candidates and 0.023% exceed 256. The gap
between 687 shapes and 8 107 card-level actions is the whole reason the mask axis is
shapes and cards are decoded.

Environment-only baseline on this box for comparison with `LUT_PLAN.md`'s Ryzen
figures (random policy, forced-move skip on, single core): 199.5 rounds/s,
48.95 µs/decision — `get_moves` 19.62, canonicalise 4.90, `get_state` 16.41,
vectorise 3.99. Against the Ryzen's 185.7 µs/decision that is 3.8x, which is why
the phase shares here differ from the ones that plan reasons about.

Four cautions:

- **This box is not a stable measurement platform.** It throttles under sustained
  load: the same `phases` config, fresh process, run first and last in a four-run
  sweep with 20 s cooling between, gave env Python 11.91 s and 8.66 s — ±16% on
  byte-identical work. Run one config per process, repeat one of them last, and
  believe within-run shares over cross-run wall clocks. Three configs in one
  process (the obvious way to write this harness, and how it was written first)
  drifted 8.6 → 12.4 → 14.7 s monotonically and would have read as a device effect.
- **Warm up before timing anything on the accelerator.** See above; it is a 2.8x
  error on the one column that decides this.
- **The measured floor and the projected ceiling come from different machines.** ~3x
  is arithmetic over numbers measured here. 1–2 orders of magnitude assumes a
  discrete GPU and a weak CPU, neither of which is this box.
- **`ops_per_tick` is estimated.** See the traps.
- **Policy choice shifts the workload.** These numbers are under a random or
  BC-warm-started policy; candidate counts and round lengths both move with it, so
  per-decision figures transfer and per-round figures bracket.

## Open decisions

- **Encoders first, or the whole env or nothing.** Stage 1 is independently useful:
  it removes 36% of rollout time even if stages 2–7 never happen, since batched
  encoders can be called from the existing Python driver. It is also the only stage
  with that property.
- **Keep the 245-dim state vector.** `LUT_PLAN.md` raises shrinking it to the rank
  multiset the table implies; the same question applies here and the same answer
  holds — it is independent work and it costs a BC retrain.
- **Whether the frozen opponent and `simulate.duel` move too.** Evaluation is 1000
  deals played from both sides at every checkpoint and runs through the same
  generator, so it inherits the same CPU bound. Not on the critical path, but it
  becomes the next bottleneck once collection is off the CPU.
- **`torch.compile` / CUDA graphs on the tick.** Potentially several times the
  launch-bound projection, and the tick is a fixed-shape graph apart from
  `nonzero`. Worth trying at stage 6, not before — a compiled wrong answer is
  harder to debug than a slow one.
