"""Roll a chosen policy out and write the critic's states and targets to Parquet.

    python -m tichubot.rl.ppo.critic_dataset --policy rule --rounds 20000
    python -m tichubot.rl.ppo.critic_dataset --policy ppo --rounds 50000 --greedy
    python -m tichubot.rl.ppo.critic_dataset --policy bc --opponent rule --rounds 20000

``ppo.py`` fits the :class:`PerfectInformationCritic` inside its own loop, which is
the worst place to fit it from: the critic sees one iteration's rollout, its target
is bootstrapped and moves every update, and the run log has it plateau at 0.35-0.40
explained variance while its weight norm triples — a net memorising a target it
never catches (:func:`ppo.update_critic`).  Nothing wrote those states to disk, so
there was no way to fit the same network offline against a *stationary* policy on a
corpus big enough to say where its ceiling actually is.

This is that collector.  It plays whole rounds through :mod:`env`, records the
perfect-information state at every decision the round asked about, attaches one
target per state, and shards the result under ``data/critic``.

What counts as a row
--------------------

One recorded :class:`env.Decision`, no more and no fewer.  Forced plays and the
Dragon give-away are not decisions and never reach an actor, so they produce no
rows — see the :mod:`env` module docstring for why that is deliberate.  At roughly
sixteen decisions per seat per round over four seats that is ~65 rows a round.

Two target columns, both always present so that a glob across several runs has one
stable schema:

* ``mc_target`` — the seat's terminal reward, ``sign * (p02 - p13) / 800``, from
  :func:`env.terminal_rewards`.  It needs no critic, it is unbiased, and because
  ``gamma`` is 1 and the reward is terminal-only it is the same number for every
  decision of a seat-episode.  This is the default and the honest one.
* ``gae_target`` — :func:`env.advantages`' return, the bootstrapped target
  ``update_critic`` really fits, written only when ``--critic`` names the weights it
  was computed against.  Without one the column is all-NaN, and :func:`read_shards`
  refuses to hand it back rather than quietly training on NaN.

Selecting the policy
--------------------

``--policy`` takes what ``simulate`` takes: ``rule``, a registry name, a
run (``ppo`` for its latest snapshot, ``ppo_r2_400`` for that one), a stem or a
path, and it brings its own schupf/tichu/grand heads via ``simulate.aux_specs``.
Networks **sample** by default, through the same :class:`env.PolicyActor` a PPO
rollout uses, because that is the policy whose value function the critic is meant
to be — ``--greedy`` swaps in ``simulate``'s argmax wrappers instead.  Every
resolved path is printed before a weight is loaded: ``load_head`` warns and carries
on with random weights when a file is missing, and a corpus collected from a random
policy is indistinguishable from a good one until it has been trained on.
"""
from __future__ import annotations

import argparse
import glob as _glob
import multiprocessing as mp
import random
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from tichubot import checkpoints as registry
from tichubot.data.preprocess import next_shard_index
from tichubot.eval.simulate import (
    BUILTIN_ACTORS,
    BUILTIN_CALLERS,
    BUILTIN_SCHUPFERS,
    Agent,
    aux_specs,
    checkpoint_path,
    load_head,
    resolve_run,
)
from tichubot.game.state import get_perfect_information_state
from tichubot.rl.iql import resolve_device
from tichubot.env.env import (
    KINDS,
    REWARD_SCALE,
    BaselineActor,
    PolicyActor,
    Step,
    advantages,
    rollout,
    state_values,
    terminal_rewards,
)
from tichubot.rl.models.perfect_information_critic import (
    PERFECT_INFORMATION_CRITIC_STATE_DIM as PSTATE_DIM,
    PerfectInformationCritic,
)
from tichubot.rl.ppo.ppo import agent_from, load_heads

OUT_DIR = Path("data/critic")
PREFIX = "critic"
SHARD_SIZE = 50_000

# Named once here so the writer, the reader and the tests cannot drift apart.
COLUMNS = ("pstate", "mc_target", "gae_target", "kind", "seat", "round", "seed")
TARGETS = {"mc": "mc_target", "gae": "gae_target"}


# ------------------------------------------------------------------ recording

class Recorder:
    """Wraps any actor and keeps the critic's view of every decision it answers.

    Deliberately not :class:`env.PolicyActor`'s own recording, for two reasons.
    It records a whole PPO :class:`env.Step` — the head's observation and, for the
    play head, the packed candidate table — which is most of the 77 MB a rollout
    weighs and none of what a critic dataset needs; and it only exists on the
    network path, so ``rule`` could not be data sources at all.
    Wrapping the actor instead covers both, at one 403-float array per decision.

    Order matters: the inner actor runs *first*.  Encoding a head's input goes
    through ``pre_round_state``, which mutates ``trick_owner``, so the
    perfect-information state has to be taken afterwards for the two to describe
    the same game — :func:`env.head_input` says so, and ``PolicyActor.act`` is
    written in exactly this order for exactly this reason.

    Several recorders may share one *steps* list.  A ``(round, seat)`` episode is
    answered by one side throughout, so appending into a common list keeps each
    episode's decisions in temporal order, which is what :func:`env.advantages`
    groups on.
    """

    def __init__(self, inner, steps: list | None = None):
        self.inner = inner
        self.steps: list[Step] = [] if steps is None else steps

    def act(self, kind: str, decisions: list, rounds: list) -> list:
        choices = self.inner.act(kind, decisions, rounds)
        for k, d in enumerate(decisions):
            self.steps.append(Step(
                kind=kind, seat=d.seat, round=rounds[k],
                # The four fields PPO rescores from; a critic row has no use for
                # them and they are what makes a rollout expensive to hold.
                obs=None, cand=None, taken=None, logp=0.0,
                pstate=get_perfect_information_state(d.pstate_tichu or d.tichu, d.seat)))
        return choices


def play_rounds(policy, opponent, seeds, parallel=256, round_offset=0):
    """*seeds* played out in waves of *parallel* -> ``(steps, outcomes)``.

    ``ppo.collect``'s loop with both sides recorded: an opponent's states are as
    good a sample for a seat-relative critic as the learner's, and there is no
    reason to throw away half the rows the way a PPO iteration has to.
    """
    steps: list[Step] = []
    side_a = Recorder(policy, steps)
    side_b = Recorder(opponent, steps) if opponent is not None else None

    outcomes: dict[int, tuple] = {}
    done = 0
    while done < len(seeds):
        wave = seeds[done : done + parallel]
        _, finished = rollout(side_a, wave, side_b, round_offset=round_offset + done)
        outcomes.update(finished)
        done += len(wave)
    return steps, outcomes


# -------------------------------------------------------------------- targets

def targets(steps, outcomes, critic=None, gamma=1.0, lam=0.8, device="cpu"):
    """``(mc, gae)`` for *steps*, one float per step in each.

    Without a *critic* the GAE column is NaN rather than absent: the schema stays
    the same shape whichever way a shard was collected, so shards from different
    runs still read as one dataset.
    """
    rewards = terminal_rewards(outcomes)
    mc = np.array([rewards[(s.round, s.seat)] for s in steps], dtype=np.float32)
    if critic is None:
        return mc, np.full(len(steps), np.nan, dtype=np.float32)
    values = state_values(critic, steps, device)
    _, ret = advantages(steps, outcomes, values, gamma, lam)
    return mc, ret.astype(np.float32)


def columns_for(steps, mc, gae, seeds_by_round: dict) -> dict:
    """The step stream as the flat column arrays a shard is built from."""
    pstate, rounds, seats, kinds = pack(steps)
    return {
        "pstate": pstate,
        "mc_target": np.asarray(mc, dtype=np.float32),
        "gae_target": np.asarray(gae, dtype=np.float32),
        "kind": kinds,
        "seat": seats,
        "round": rounds,
        "seed": np.array([seeds_by_round[s.round] for s in steps], dtype=np.int64),
    }


# ------------------------------------------------------------------- shipping
#
# What crosses a process boundary is four flat arrays, not a list of Step objects:
# a block of 1024 rounds is ~66k rows, and pickling that many 403-float arrays
# one at a time costs more than the rounds did to play.

def pack(steps) -> tuple:
    if not steps:
        return (np.zeros((0, PSTATE_DIM), dtype=np.float32),
                np.zeros(0, np.int32), np.zeros(0, np.int8), np.zeros(0, np.int8))
    return (np.stack([s.pstate for s in steps]).astype(np.float32, copy=False),
            np.array([s.round for s in steps], dtype=np.int32),
            np.array([s.seat for s in steps], dtype=np.int8),
            np.array([KINDS.index(s.kind) for s in steps], dtype=np.int8))


def unpack(packed) -> list[Step]:
    """The inverse, as views into the one buffer that arrived."""
    pstates, rounds, seats, kinds = packed
    return [Step(kind=KINDS[int(k)], seat=int(seat), round=int(r),
                 obs=None, cand=None, taken=None, logp=0.0, pstate=pstates[i])
            for i, (r, seat, k) in enumerate(zip(rounds, seats, kinds))]


# ------------------------------------------------------------------- policies

def head_paths(spec: str, overrides: dict | None = None) -> dict:
    """The four checkpoints one ``--policy`` spec fields.

    ``simulate``'s resolution, reused whole: :func:`simulate.resolve_run` turns
    ``ppo`` into its latest snapshot and ``ppo_r2_400_play.pt`` into its run, and
    :func:`simulate.aux_specs` finds that run's own schupf/tichu/grand heads or
    falls back to the supervised ones.  That fallback ends at ``rule`` when
    nothing is on disk, which is fine for ``simulate`` (it can play a Python rule)
    and useless here (there is nothing to sample), so it is an error the caller
    fixes with an explicit ``--schupf``/``--tichu``/``--grand``.
    """
    named = {k: v for k, v in (overrides or {}).items() if v}
    run = resolve_run(spec)
    paths = {"play": checkpoint_path(f"{run}_play" if run else spec)}
    for kind, aux in aux_specs(spec).items():
        if kind in named:
            continue
        if aux in BUILTIN_ACTORS or aux in BUILTIN_CALLERS or aux in BUILTIN_SCHUPFERS:
            raise SystemExit(
                f"--policy {spec!r} has no {kind} head on disk (it resolved to the "
                f"built-in {aux!r}, which cannot be sampled).  Name one with --{kind}")
        paths[kind] = checkpoint_path(aux)
    return paths | named


def resolve_policy(spec: str, overrides=None, greedy=False, threshold=0.5,
                   device="cpu"):
    """``(actor, {head: path})`` for a spec; the paths are for the banner.

    ``rule`` comes back as a :class:`env.BaselineActor` with no
    paths.  Anything else is four networks, sampled through
    :class:`env.PolicyActor` — the distribution PPO's critic is a value function
    *of* — unless *greedy*, which routes them through ``simulate``'s argmax
    wrappers via :func:`ppo.agent_from` and so collects a different policy's value.
    """
    if spec in BUILTIN_ACTORS:
        return BaselineActor(Agent(play=BUILTIN_ACTORS[spec],
                                   schupf=BUILTIN_SCHUPFERS[spec],
                                   tichu=BUILTIN_CALLERS[spec],
                                   grand=BUILTIN_CALLERS[spec])), {}

    paths = head_paths(spec, overrides)
    heads = load_heads(paths, device)
    for module in heads.modules().values():
        module.eval().requires_grad_(False)
    actor = (BaselineActor(agent_from(heads, threshold)) if greedy
             else PolicyActor(heads, device, record=False))
    return actor, paths


def banner(spec: str, paths: dict, greedy: bool, label: str = "policy") -> str:
    """Every weight file the side loads, and whether it is actually there."""
    if not paths:
        return f"{label}: {spec}   (built-in)"
    how = "greedy (argmax)" if greedy else "sampled"
    lines = [f"{label}: {spec}   ({how})"]
    width = max(len(name) for name in paths)
    for name, path in paths.items():
        missing = "   (NOT ON DISK - would load random weights)"
        lines.append(f"  {name:<{width}} <- {path}"
                     f"{'' if Path(path).exists() else missing}")
    return "\n".join(lines)


# ------------------------------------------------------------- worker process

_W: dict = {}


def worker_halves():
    """``(init_worker, run_chunk)`` off the *imported* module, never off ``__main__``.

    Run as ``python -m tichubot.rl.ppo.critic_dataset`` this file is ``__main__``,
    so a function taken from module scope pickles as ``__main__.run_chunk`` and a
    spawned child has to re-execute the entry point to resolve it.  Importing the
    module under its real name gives the same functions with a dotted
    ``__module__``, which the child resolves by a plain import — ``pool.py`` keeps
    its worker halves in a second file for exactly this reason; two lines here buy
    the same thing without one.  The child's ``_W`` then lives in that instance
    too, which is the one ``run_chunk`` reads.
    """
    from tichubot.scripts import critic_dataset as module

    return module.init_worker, module.run_chunk


def init_worker(config: dict) -> None:
    """One policy per process, built once from the specs the parent resolved."""
    torch.set_num_threads(1)  # the rollout is single-threaded Python; see pool.py
    _W["policy"], _ = resolve_policy(
        config["policy"], config["overrides"], config["greedy"],
        config["threshold"], "cpu")
    _W["opponent"] = None
    if config["opponent"]:
        _W["opponent"], _ = resolve_policy(config["opponent"], None,
                                           config["greedy"], config["threshold"], "cpu")


def run_chunk(task):
    """One contiguous block of rounds -> ``(packed steps, outcomes)``."""
    seeds, round_offset, parallel = task
    steps, outcomes = play_rounds(_W["policy"], _W["opponent"], seeds, parallel,
                                  round_offset)
    return pack(steps), outcomes


def collect_block(pool, workers, policy, opponent, seeds, parallel, round_offset):
    """A block of rounds, in this process or spread over the pool.

    Chunked the way :func:`ppo_pool.collect` chunks: one contiguous slice per
    worker, its round indices offset by where the slice starts, so no two workers
    can number the same episode.
    """
    if pool is None:
        return play_rounds(policy, opponent, seeds, parallel, round_offset)

    n = len(seeds)
    bounds = [n * i // workers for i in range(workers + 1)]
    tasks = [(seeds[bounds[i] : bounds[i + 1]], round_offset + bounds[i], parallel)
             for i in range(workers) if bounds[i + 1] > bounds[i]]

    steps: list[Step] = []
    outcomes: dict[int, tuple] = {}
    for packed, chunk_outcomes in pool.map(worker_halves()[1], tasks):
        steps.extend(unpack(packed))
        outcomes.update(chunk_outcomes)
    return steps, outcomes


# ------------------------------------------------------------------- the file

def _schema(metadata: dict | None = None):
    import pyarrow as pa

    schema = pa.schema([
        ("pstate",     pa.list_(pa.float32())),
        ("mc_target",  pa.float32()),
        ("gae_target", pa.float32()),
        # An index into KINDS rather than a string: fixed width, and it cannot
        # disagree with itself across shards the way a dictionary column can.
        ("kind",       pa.int8()),
        ("seat",       pa.int8()),
        ("round",      pa.int32()),
        ("seed",       pa.int64()),
    ])
    return schema.with_metadata({k: str(v) for k, v in (metadata or {}).items()})


def _vec_col(mat: np.ndarray):
    """``list<float32>`` from an ``(n, dim)`` array, over one flat buffer.

    Via ``ListArray`` rather than ``.tolist()`` for the reason ``preprocess.py``
    does it: the round trip through half a billion Python floats costs more than
    playing the games did.
    """
    import pyarrow as pa

    flat = np.ascontiguousarray(mat, dtype=np.float32).reshape(-1)
    offsets = np.arange(0, len(flat) + 1, mat.shape[1], dtype=np.int32)
    return pa.ListArray.from_arrays(pa.array(offsets), pa.array(flat))


class ShardWriter:
    """Buffers rows and drops a zstd Parquet shard every *shard_size* of them.

    Streaming, not a single write at the end: a 20k-round corpus is ~1.3M rows of
    403 floats, which is 2 GB resident before compression, and there is no reason
    to hold any of it — a block's rows are final the moment its rounds finish.

    Numbering continues from what is already in the directory
    (:func:`preprocess.next_shard_index`), so a second run appends to a corpus
    instead of overwriting the first one's shards.
    """

    def __init__(self, out_dir, prefix=PREFIX, shard_size=SHARD_SIZE, metadata=None):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.shard_size = shard_size
        self.metadata = metadata
        self.next_idx = next_shard_index(self.dir, prefix)
        self.pending: dict[str, list[np.ndarray]] = {c: [] for c in COLUMNS}
        self.rows = 0
        self.written: list[Path] = []

    def add(self, cols: dict) -> None:
        for name in COLUMNS:
            self.pending[name].append(cols[name])
        self.rows += len(cols["mc_target"])
        while self.rows >= self.shard_size:
            self._write(self.shard_size)

    def close(self) -> list[Path]:
        if self.rows:
            self._write(self.rows)
        return self.written

    def _write(self, count: int) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        merged = {name: (parts[0] if len(parts) == 1 else np.concatenate(parts))
                  for name, parts in self.pending.items()}
        chunk = {name: value[:count] for name, value in merged.items()}
        self.pending = {name: ([value[count:]] if len(value) > count else [])
                        for name, value in merged.items()}
        self.rows -= count

        table = pa.table(
            {"pstate": _vec_col(chunk["pstate"])}
            | {name: pa.array(chunk[name], type=dtype)
               for name, dtype in zip(COLUMNS[1:], _schema().types[1:])},
            schema=_schema(self.metadata),
        )
        path = self.dir / f"{self.prefix}-{self.next_idx:04d}.parquet"
        pq.write_table(table, path, compression="zstd", compression_level=3)
        self.written.append(path)
        self.next_idx += 1


# --------------------------------------------------------------- reading back

def iter_shards(pattern: str, columns=("pstate", "mc_target"), chunk_rows=32_768):
    """Yield ``{column: array}`` chunks over the shards *pattern* matches.

    ``data.dataset.TichuShards`` cannot read these — it is hardcoded to the
    BC/IQL columns — and a critic fit wants a different shape anyway, so this is
    the same ``iter_batches`` loop kept to what one is.
    """
    import pyarrow.parquet as pq

    paths = sorted(_glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No shards matched: {pattern!r}")
    columns = list(columns)
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=chunk_rows,
                                                       columns=columns):
            n = batch.num_rows
            out = {}
            for name in columns:
                col = batch.column(name)
                if name == "pstate":
                    # One flat buffer with uniform offsets: flatten and reshape
                    # rather than materialise n Python lists.
                    out[name] = np.asarray(col.flatten(),
                                           dtype=np.float32).reshape(n, PSTATE_DIM)
                else:
                    out[name] = col.to_numpy(zero_copy_only=False)
            yield out


def read_shards(pattern: str, target: str = "mc"):
    """``(pstates [N, 403], targets [N])`` for everything *pattern* matches.

    *target* is ``mc`` or ``gae``.  A ``gae`` column that is all-NaN means the
    shards were collected without ``--critic``, which is a mistake worth raising
    on rather than a dataset of NaN worth training on.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {sorted(TARGETS)}, got {target!r}")
    column = TARGETS[target]
    states, values = [], []
    for chunk in iter_shards(pattern, columns=("pstate", column)):
        states.append(chunk["pstate"])
        values.append(chunk[column])
    pstates = np.concatenate(states) if states else np.zeros((0, PSTATE_DIM), np.float32)
    out = (np.concatenate(values) if values else np.zeros(0, np.float32)).astype(np.float32)
    if len(out) and not np.isfinite(out).any():
        raise ValueError(f"every {column} in {pattern!r} is NaN - those shards were "
                         f"collected without --critic; read them with target='mc'")
    return pstates, out


# ---------------------------------------------------------------------- entry

def collect_critic_data(policy_spec="rule", *, opponent_spec="", overrides=None,
                        greedy=False, threshold=0.5, rounds=1024, parallel=256,
                        seed=0, device="cpu"):
    """The in-memory dataset: ``(steps, outcomes, {round: seed})``, no files.

    The library entry point — :func:`main` is this plus sharding.  Everything a
    target needs is here, so a caller can hand the three straight to
    :func:`targets` and :func:`columns_for`.
    """
    policy, _ = resolve_policy(policy_spec, overrides, greedy, threshold, device)
    opponent = (resolve_policy(opponent_spec, None, greedy, threshold, device)[0]
                if opponent_spec else None)
    rng = random.Random(seed)
    seeds = [rng.randrange(2**31) for _ in range(rounds)]
    steps, outcomes = play_rounds(policy, opponent, seeds, parallel)
    return steps, outcomes, dict(enumerate(seeds))


def summarise(kind_counts: dict, mc: list, gae_finite: int, rows: int) -> str:
    mc = np.concatenate(mc) if mc else np.zeros(0, np.float32)
    lines = [f"{rows} rows"]
    for kind in KINDS:
        lines.append(f"  {kind:<7} {kind_counts.get(kind, 0):>9}")
    if len(mc):
        lines.append(f"  mc_target  mean {mc.mean():+.4f}  sd {mc.std():.4f}  "
                     f"min {mc.min():+.3f}  max {mc.max():+.3f}")
    lines.append(f"  gae_target {gae_finite}/{rows} finite")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    pol = parser.add_argument_group("policy")
    pol.add_argument("--policy", default="ppo_r2_400",
                     help="the policy in every seat: a built-in "
                          f"({', '.join(sorted(BUILTIN_ACTORS))}), a registry name, a "
                          "run ('ppo' for its latest snapshot, 'ppo_r2_400' for that "
                          "one), a checkpoint stem or a path.  It brings its own "
                          "schupf/tichu/grand heads")
    pol.add_argument("--opponent", default="",
                     help="a different policy for seats 1 and 3, same spec language. "
                          "Its states are recorded too - the critic is seat-relative, "
                          "so both sides are samples.  Empty puts --policy everywhere")
    pol.add_argument("--greedy", action="store_true",
                     help="act by argmax through simulate's wrappers instead of "
                          "sampling.  Note this collects the value function of a "
                          "different policy than the one PPO rolls out")
    for kind in KINDS:
        pol.add_argument(f"--{kind}", default="", type=registry.ckpt_arg,
                         help=registry.help_text(f"{kind} head") +
                              "; overrides what --policy brought")
    pol.add_argument("--call-threshold", type=float, default=0.5,
                     help="probability a caller head has to clear under --greedy")

    roll = parser.add_argument_group("rollouts")
    roll.add_argument("--rounds", type=int, default=20_000,
                     help="rounds to play; ~65 rows each")
    roll.add_argument("--rounds-per-block", type=int, default=1024,
                     help="rounds collected before their rows are targeted and "
                          "buffered.  The memory knob: a block is resident whole, "
                          "at ~1.6 KB a row")
    roll.add_argument("--parallel", type=int, default=256,
                     help="rounds advanced in lockstep, which is the forward-pass "
                          "batch size")
    roll.add_argument("--workers", type=int, default=-1,
                     help="processes collecting rounds.  -1 is one per core bar two; "
                          "0 collects in-process")
    roll.add_argument("--seed", type=int, default=random.randrange(2**31),
                     help="seeds the deal sequence, so a run is reproducible")

    tgt = parser.add_argument_group("targets")
    tgt.add_argument("--critic", default="", type=registry.ckpt_arg,
                     help="fill gae_target from this critic's values as well as "
                          "mc_target.  Without it that column is NaN")
    tgt.add_argument("--gamma", type=float, default=1.0)
    tgt.add_argument("--lam", type=float, default=0.8,
                     help="GAE's lambda, matching ppo.py's default")

    out = parser.add_argument_group("output")
    out.add_argument("--out", default=str(OUT_DIR), help="shard directory")
    out.add_argument("--prefix", default=PREFIX, help="shard filename stem")
    out.add_argument("--shard-size", type=int, default=SHARD_SIZE, help="rows a shard")
    out.add_argument("--device", default="auto")

    args = parser.parse_args()
    device = resolve_device(args.device)
    overrides = {kind: getattr(args, kind) for kind in KINDS}

    policy, paths = resolve_policy(args.policy, overrides, args.greedy,
                                   args.call_threshold, device)
    print(f"device: {device}")
    print(banner(args.policy, paths, args.greedy))
    opponent = None
    if args.opponent:
        opponent, opp_paths = resolve_policy(args.opponent, None, args.greedy,
                                             args.call_threshold, device)
        print(banner(args.opponent, opp_paths, args.greedy, "opponent"))

    critic = None
    if args.critic:
        critic = load_head(PerfectInformationCritic, args.critic, device)
        critic.eval().requires_grad_(False)
        print(f"critic: {args.critic}   (gamma {args.gamma}, lam {args.lam})")

    writer = ShardWriter(args.out, args.prefix, args.shard_size, metadata={
        "policy": args.policy, "opponent": args.opponent, "greedy": args.greedy,
        "seed": args.seed, "rounds": args.rounds, "critic": args.critic,
        "gamma": args.gamma, "lam": args.lam, "kinds": ",".join(KINDS),
        "reward_scale": REWARD_SCALE, "pstate_dim": PSTATE_DIM,
    })
    print(f"writing {writer.prefix}-{writer.next_idx:04d}.parquet onwards to "
          f"{writer.dir}")

    # Drawn up front from one generator so the corpus is a function of --seed
    # however the rounds end up split across workers.
    rng = random.Random(args.seed)
    seeds = [rng.randrange(2**31) for _ in range(args.rounds)]

    workers = max(1, (mp.cpu_count() or 4) - 2) if args.workers < 0 else args.workers
    pool = None
    if workers:
        # Built once for the whole run: the initialiser loads four networks, which
        # is not something to pay per block.  See :func:`worker_halves` for why
        # the initialiser is not simply ``init_worker``.
        pool = mp.Pool(workers, initializer=worker_halves()[0], initargs=({
            "policy": args.policy, "opponent": args.opponent,
            "overrides": overrides, "greedy": args.greedy,
            "threshold": args.call_threshold},))

    kind_counts: dict[str, int] = {}
    mc_all, gae_finite, rows = [], 0, 0
    pbar = tqdm(total=args.rounds, desc="rounds", unit="round")
    try:
        for start in range(0, args.rounds, args.rounds_per_block):
            block = seeds[start : start + args.rounds_per_block]
            steps, outcomes = collect_block(pool, workers, policy, opponent, block,
                                            args.parallel, start)
            mc, gae = targets(steps, outcomes, critic, args.gamma, args.lam, device)
            writer.add(columns_for(steps, mc, gae,
                                   {start + i: s for i, s in enumerate(block)}))

            for step in steps:
                kind_counts[step.kind] = kind_counts.get(step.kind, 0) + 1
            mc_all.append(mc)
            gae_finite += int(np.isfinite(gae).sum())
            rows += len(steps)
            pbar.update(len(block))
            pbar.set_postfix(rows=rows, shards=len(writer.written))
    finally:
        if pool:
            pool.terminate()
        pbar.close()
        written = writer.close()

    print(summarise(kind_counts, mc_all, gae_finite, rows))
    print(f"{len(written)} shards -> {writer.dir}")


if __name__ == "__main__":
    main()
