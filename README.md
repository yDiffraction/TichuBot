# tichubot

Tichu environments and agents for the four-player card game
[Tichu](https://en.wikipedia.org/wiki/Tichu): a reference engine in plain Python, a
batched engine in torch that runs thousands of rounds in lockstep on a CPU or GPU, a JAX
port of it for TPUs, and agents trained by behavioural cloning on human games and by PPO
self-play.

## What is in here

| Part | Code | Status |
|---|---|---|
| CPU reference engine | `tichubot/game/engine.py`, `state.py`, `actions/` | The rule reference. Every other engine is tested against it. |
| Batched torch env (CPU, CUDA, XPU) | `tichubot/game/tensor_engine.py`, `tichubot/env/tensor_env.py` | Plays the same games as the reference engine, decision by decision (differential tests). Used for PPO. |
| TPU via torch_xla | `tichubot/tpu.py`, `env/distributed.py`, `rl/ppo/tpu_launch.py`, `kaggle/`, `colab/` | **Experimental.** The rollout matches the CPU exactly on a TPU, but the 8-chip update of the play head goes NaN. See [docs/tpu_lessons.md](docs/tpu_lessons.md). |
| JAX env and PPO | `tichubot_jax/` | Tested on CPU against the torch engine (8 emulated devices, bitwise resume). It compiles for a TPU v5e-8 ahead of time but has **not yet run on a real TPU**. See [docs/jax_design.md](docs/jax_design.md). |
| Behavioural cloning | `tichubot/rl/bc.py`, `scripts/train_aux_bc.py`, `scripts/process_tch_files.py` | Play head plus the three call/exchange heads, from human game logs. |
| PPO self-play | `tichubot/rl/ppo/ppo.py` (config `ppo.yaml`) | Opponent pool, perfect-information critic, Python or tensor env, multi-device. |
| Distillation | `tichubot/scripts/pretrain_distill.py` | Moves a trained policy into a different architecture before PPO. |
| Search | `tichubot/mcts/` | Belief over hidden hands plus determinized search on top of a policy (`mcts:<run>` in `simulate`). |

## Install

```bash
pip install -e .            # torch path (install the torch build for your device first)
pip install -e ".[jax]"     # adds the JAX implementation
pip install -e ".[tpu]"     # torch_xla, on a TPU host
```

## Released models

The weights are attached to the GitHub release `weights-v1`. `tichubot.weights` downloads
them into `checkpoints/` and checks their sha256:

```bash
python -m tichubot.weights --list
python -m tichubot.weights ppo_r4_2800 bc      # or --all
```

| Name | Size | What it is |
|---|---:|---|
| `bc` | 7 MB | Behavioural cloning on human games, plus supervised tichu / grand tichu / exchange heads |
| `ppo_r1_1250` | 11 MB | PPO run r1, lightly trained |
| `ppo_r4_1000` | 11 MB | PPO run r4 (opponent pool, larger minibatches), iteration 1000 |
| `ppo_r4_2000` | 11 MB | r4, iteration 2000 (GAE λ 0.95 from here on) |
| `ppo_r4_2800` | 11 MB | r4, iteration 2800: **the strongest model** |
| `ppo_r5_3600` | 14 MB | PPO run r5, with the experimental second (imperfect-information) critic |
| `ppo_r6_000` | 78 MB | A trained policy distilled into a much bigger MLP (start of run r6) |
| `ppo_r7_000` | 78 MB | A trained policy distilled into the bigger normed MLP (`v2_big`); start of r7 and of the JAX run |

Each PPO run ships its four heads (play, tichu, grand tichu, exchange) and its critic. The
files are plain `state_dict`s that `torch.load(..., weights_only=True)` reads.

## Playing and evaluating

```bash
# one model against another (or the built-in rule bot), each deal played from both sides
python -m tichubot.eval.simulate            # settings in tichubot/eval/simulate.yaml
python -m tichubot.scripts.tournament ppo_r4_2800 bc rule -n 500
python -m tichubot.scripts.tournament --list
```

A side is a built-in actor (`rule`), a run stem (`ppo_r4_2800`, which brings its own four
heads), a name from `checkpoints/models.py`, or a path. `mcts:<run>` puts a search on top
of a run.

## Benchmarks

All benchmarks compare the released versions with each other (and with the built-in
`rule` bot); `benchmarks/` holds the scripts and the full tables.

**Playing strength** ([full table](benchmarks/results/strength.md)): round robin, 2000 deals
per pairing, each dealt twice with the seats swapped, greedy play.

| Model | Margin per round vs the field | Elo |
|---|---:|---:|
| `ppo_r4_2800` | +34.5 ± 0.9 | 1555 |
| `ppo_r5_3600` | +33.8 ± 0.9 | 1551 |
| `ppo_r4_2000` | +30.0 ± 0.9 | 1547 |
| `ppo_r7_000` | +28.6 ± 0.9 | 1549 |
| `ppo_r4_1000` | +28.2 ± 0.9 | 1549 |
| `ppo_r6_000` | +27.9 ± 0.9 | 1546 |
| `bc` | −5.8 ± 0.9 | 1505 |
| `ppo_r1_1250` | −11.9 ± 0.9 | 1489 |
| `rule` | −165.4 ± 0.6 | 1209 |

`ppo_r4_2800` is ahead of every other model head to head: +2.8 to +6.9 points per round
against the other PPO models (1 to 2.8 standard errors each) and about +30 against `bc`.
The two big distilled networks (`ppo_r6_000`, `ppo_r7_000`) start level with r4 at
iterations 1000 to 2000.

**Self-play throughput** ([details](benchmarks/results/throughput.md)): 2048 rounds of greedy
self-play with `ppo_r7_000` (the `v2_big` network) on one 16-thread Intel machine with an
Intel GPU (XPU), compile and warm-up excluded.

| Environment | Device | Rounds/s |
|---|---|---:|
| Python engine, networks batched across rounds | CPU | 46 |
| torch tensor env | CPU | 47 |
| torch tensor env | XPU | 100 |
| JAX env | CPU | 18 |

The JAX env is built for TPUs, where the whole tick loop runs on the device; on a CPU it is
the slowest of the three. All three are tested against each other decision by decision.

## Training

### Data

The human games come from the game logs of the Tichu server on
[Brettspielwelt](https://www.brettspielwelt.de/) (`.tch` files). The logs are not part of
this repository. The format is described in `tichubot/data/preprocess.py`.

```bash
# .tch logs -> parquet shards of (state, candidate actions, taken action, reward)
python -m tichubot.scripts.process_tch_files --input data/input/ --output data/output/
# play head
python -m tichubot.rl.bc
# tichu / grand tichu / exchange heads, straight from the logs
python -m tichubot.scripts.train_aux_bc --train-dir data/input/train --val-dir data/input/val
```

### PPO

```bash
python -m tichubot.rl.ppo.ppo           # settings in tichubot/rl/ppo/ppo.yaml
torchrun --nproc-per-node 2 -m tichubot.rl.ppo.ppo        # several GPUs
PJRT_DEVICE=TPU python -m tichubot.rl.ppo.tpu_launch       # TPU, experimental
```

The strongest model came from run r4: opponent pooling, larger minibatches from
iteration 1000 and GAE λ 0.95 from iteration 2000.

**Critics.** The setup that worked is a single perfect-information critic: it sees all four
hands, and the four heads take their advantages from it directly (`critic`, with
`use_critic2: false`). The experimental alternative adds a second, imperfect-information
critic that sees only the seat's own state, is fitted to the perfect critic's values
(blended with the real return, `critic2_blend`), and supplies the heads' advantages in its
place (`use_critic2: true`). Run r5 used it; it did not manage to improve on the best
checkpoint (`ppo_r5_3600` scores slightly below `ppo_r4_2800` in the benchmark above). `ppo.yaml` holds the
settings of the last run (r7, `v2_big`, started from `ppo_r7_000`).

### JAX

```bash
python -m tichubot_jax.ppo.train                  # settings in tichubot_jax/ppo_jax.yaml
JAX_PLATFORMS=cpu python -m tichubot_jax.aot --tpu v5e:2x4   # compile for a TPU without one (needs libtpu)
```

## Tests

The full suite takes a long time. CI runs the fast part:

```bash
pytest -m "not slow" tests
pytest -m "not slow" tests_jax
```

## License

BSD 2-Clause, see [LICENSE](LICENSE). The released weights are under the same license.
