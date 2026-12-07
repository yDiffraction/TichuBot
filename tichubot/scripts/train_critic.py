"""Fit the :class:`PerfectInformationCritic` offline to a ``critic_dataset`` corpus.

    python -m tichubot.scripts.train_critic --data 'data/critic/*.parquet'
    python -m tichubot.scripts.train_critic --data '/content/critic/*.parquet' \
        --epochs 40 --init ppo_r2_400_critic.pt --history-csv critic_fit.csv

``ppo.update_critic`` fits this network from the worst possible place: one
iteration's rollout at a time, against a bootstrapped target that moves every
update.  Across a 1000-iteration run its explained variance sat at 0.35-0.40 while
its weight norm tripled — a net memorising a target it never catches.
``rl/ppo/critic_dataset.py`` was written to break that circle by dumping the
critic's states and a *stationary* Monte-Carlo target to Parquet.  This is the
other half: the offline fit that says where the architecture's ceiling actually
is, on a corpus big enough to trust the number.

So the script is built around the diagnostics, not the loss.  A value loss falling
says nothing — a critic that has learned only the mean drives its own MSE down
while explaining none of the outcome — which is why every report here leads with
explained variance and why there are two controls (``--shuffle-targets``,
``--init``) whose whole job is to catch a fit that only looks like it works.

What it holds in memory
-----------------------

Never the corpus.  A row is 1.6 KB of ``pstate`` and the collector writes ~65 of
them per round, so 20k rounds is already 1.6 GB and the reason to collect more is
precisely that the fit has not hit its ceiling yet.  Reading it all in does not
scale, so the shards are streamed and only four bounded things are resident:

* the **index** — ``target``, ``kind`` and ``seed`` for every row, 13 bytes each,
  read in one cheap columnar pass.  This is what the split, the corpus report and
  the row counts are computed from without touching a single ``pstate``.
* the **scored rows** — ``--val-rows`` of validation and ``--train-sample`` of
  training, materialised once and reused every epoch so that successive epochs
  are compared on identical rows.  Drawn from ``--score-shards`` shards spaced
  evenly through the corpus rather than off the front of it, which is what keeps
  startup from decompressing everything to keep a fraction of a percent.  The
  *split* still runs over every shard: no training row is affected.
* the **shuffle buffer** — ``--shuffle-buffer`` rows, which is what turns a
  sequential read of the shards back into something like a shuffled epoch.
* an optional **cache** of the training rows, if they fit in ``--cache-gb``.  On a
  corpus that does fit this is the old load-it-all path and epochs after the first
  never touch the disk; on one that does not it simply never engages.

What that costs at the defaults is 2 bytes of index a row plus a fixed ~0.7 GB of
scored rows and buffers, and it does not move with the corpus: measured peak RSS
over an epoch was 3.32 GB at 2M rows and 3.42 GB at 20.2M rows — the latter being
32 GB of ``pstate``, twenty times what would fit.  Most of that floor is not this
script.  The same run under ``--device cpu`` peaks at 1.40 GB; the rest is the
accelerator runtime, which is already resident before the first row is read.
Halve ``--val-rows`` and ``--shuffle-buffer`` if even that is too much; the fit
still runs, with a noisier val EV and a shorter mixing window.

Running it on Colab
-------------------

Upload the shards to ``/content`` (48 MB for the 21-shard, 1M-row corpus) and::

    !unzip -q -d /content/critic critic.zip
    !git clone <this repo> /content/TichuBot && pip install -q -e /content/TichuBot
    !cd /content/TichuBot && python -m tichubot.scripts.train_critic \
        --data '/content/critic/*.parquet' --epochs 40 --history-csv /content/fit.csv

``--device auto`` finds the T4 the same way it finds the local Arc.

Reading the log
---------------

``ev`` on the validation split is the number.  0 is the constant-mean predictor;
``update_critic``'s in-loop fit reaches 0.35-0.40, which ``--init
ppo_r2_400_critic.pt`` prints on these same rows before training starts so the two
are comparable.  ``slope`` well under 1 with a small ``pred_sd`` is the
learned-the-mean signature.  ``ev`` per phase must rise steeply towards the end of
a round — a critic that cannot see a settled trick coming has not learned the
game, whatever its aggregate says.
"""
from __future__ import annotations

import argparse
import glob as _glob
import math
import queue
import random
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from tichubot import checkpoints as registry
from tichubot.eval.simulate import load_head, resolve_device
from tichubot.scripts.critic_dataset import TARGETS, iter_shards
from tichubot.env.env import KINDS
from tichubot.rl.models.model_type import (
    BUNDLES,
    DEFAULT_BUNDLE,
    bundle as model_bundle,
)
from tichubot.rl.models.perfect_information_critic import (
    OWN_COUNT_SLICE,
    PERFECT_INFORMATION_CRITIC_HIDDEN,
    PERFECT_INFORMATION_CRITIC_STATE_DIM as PSTATE_DIM,
    PerfectInformationCritic,
)
from tichubot.rl.ppo.ppo import CKPT_DIR, GRAD_CLIP

CHUNK_ROWS = 16_384
ROW_BYTES = PSTATE_DIM * 4 + 4
# Chunks the reader thread may run ahead by.  One is 26 MB, and the point of the
# thread is to hide the read behind the step, not to stage the corpus in RAM.
PREFETCH_CHUNKS = 3

# How the own-play-count feature is bucketed for the per-phase report.  The
# column is a card count divided by 14 (see state.get_perfect_information_state),
# so these are "before the first play", "early", "past halfway", "nearly out".
PHASES = ((0, 1), (1, 5), (5, 9), (9, 15))


# ------------------------------------------------------------------- the split

def bucket_of(seeds: np.ndarray) -> np.ndarray:
    """Each row's deal placed in one of 1000 buckets.

    The split is by *deal*, not by row.  Every decision of a round carries the
    same terminal reward (identical for a team's two seats, negated for the other
    two), so ~65 rows share one target and differ only in which decision they
    stood at.  Splitting rows at random therefore puts a near-duplicate of every
    validation row into training, and the validation EV that comes back measures
    memorisation rather than generalisation.

    A hash rather than a shuffle, so the split is the same run to run and stays
    stable when more shards are appended — a validation row never migrates into
    training between two runs being compared, and the streaming passes below can
    each recompute membership from the ``seed`` column alone instead of agreeing
    on a row numbering.
    """
    # Knuth's multiplicative constant, high bits taken: the seeds are random
    # draws, but they are consecutive draws from one generator and the low bits
    # alone are not worth trusting for a split this consequential.
    return ((seeds.astype(np.uint64) * np.uint64(2654435761)) >> np.uint64(16)) % 1000


def capped(mask: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    """*mask* thinned to at most *cap* True entries, uniformly over the corpus.

    Not the first *cap* of them: shards are written in collection order, so the
    front of the corpus is the front of one run's seed sequence, and with several
    runs globbed together it is one policy's rows.
    """
    if cap <= 0 or int(mask.sum()) <= cap:
        return mask
    hits = np.flatnonzero(mask)
    out = np.zeros_like(mask)
    out[rng.choice(hits, cap, replace=False)] = True
    return out


def spread(budgets, rows: int, shards: int) -> np.ndarray:
    """Rows belonging to an evenly spaced *shards* of the corpus, as a mask.

    Which shards the scored rows may come from.  Every shard holds validation
    rows — the split hashes deals, not files — so materialising the scored rows
    from all of them would decompress the whole corpus at startup to keep 0.7% of
    it, and that cost grows every time the collector appends.  Evenly spaced
    rather than the first N, because a glob can span several collection runs and
    the front of it is one policy.
    """
    out = np.zeros(rows, dtype=bool)
    keep = set(range(0, len(budgets), max(len(budgets) // shards, 1))) if shards else None
    offset = 0
    for i, (_, used) in enumerate(budgets):
        if keep is None or i in keep:
            out[offset : offset + used] = True
        offset += used
    return out


def band(bucket: np.ndarray, lo: int, rows: int, total: int) -> np.ndarray:
    """The deal buckets from *lo* upwards that hold about *rows* of *total*.

    How the training probe is picked.  Thinning the whole training mask down to a
    sample would mean listing eighteen million row positions to draw fifty
    thousand of them, which is a gigabyte of index to answer a diagnostic; a band
    of buckets costs one comparison per row and is stable between runs, so two
    fits are compared on the same probe rows.
    """
    width = min(max(int(round(rows / max(total, 1) * 1000)), 1), 1000 - lo)
    return (bucket >= lo) & (bucket < lo + width)


# ----------------------------------------------------------------- the reading

def read_path(path: str, columns, cap: int):
    """Chunks of one shard, at most *cap* rows of it.

    :func:`critic_dataset.iter_shards` handed a single file rather than the glob:
    the training pass wants the shards in a different order every epoch, and a
    per-file cap is what makes ``--limit-rows`` mean the same rows however they
    are visited.
    """
    taken = 0
    for chunk in iter_shards(path, columns=list(columns), chunk_rows=CHUNK_ROWS):
        rows = len(next(iter(chunk.values())))
        if taken + rows > cap:
            chunk = {name: values[: cap - taken] for name, values in chunk.items()}
            rows = cap - taken
        if rows:
            yield chunk
        taken += rows
        if taken >= cap:
            return


def scan_index(pattern: str, target: str, val_hi: int, limit: int = 0) -> dict:
    """One columnar pass for the three small columns, no ``pstate`` read.

    Everything the run decides up front comes from here — the split, the caps, the
    row counts, the corpus report — and Parquet only touches the column chunks
    asked for, so a corpus whose ``pstate`` weighs 32 GB indexes in a second.

    Only one *per-row* array survives the pass: the split bucket, at two bytes a
    row.  Target and kind are summarised as they stream by, because keeping them
    would put the index back on the same growth curve as the corpus.

    Returns the per-shard row budgets as well, so every later pass reads the same
    rows in whatever order it likes.
    """
    if target not in TARGETS:
        raise SystemExit(f"--target must be one of {sorted(TARGETS)}, got {target!r}")
    column = TARGETS[target]
    paths = sorted(_glob.glob(pattern))
    if not paths:
        raise SystemExit(f"no shards matched {pattern!r}")

    buckets: list[np.ndarray] = []
    deals: list[np.ndarray] = []
    val_deals: list[np.ndarray] = []
    kinds = np.zeros(len(KINDS), dtype=np.int64)
    y = {"n": 0, "sum": 0.0, "sq": 0.0, "min": math.inf, "max": -math.inf}
    budgets: list[tuple[str, int]] = []
    rows = 0

    for path in tqdm(paths, desc="indexing", unit="shard", leave=False):
        cap = (limit - rows) if limit else 2**62
        if cap <= 0:
            break
        used = 0
        for chunk in read_path(path, (column, "kind", "seed"), cap):
            bucket = bucket_of(chunk["seed"]).astype(np.uint16)
            buckets.append(bucket)
            # Unique per chunk and unique again at the end: a deal's rows are
            # consecutive, so this collapses ~65:1 before anything accumulates.
            deals.append(np.unique(chunk["seed"]))
            val_deals.append(np.unique(chunk["seed"][bucket < val_hi]))
            kinds += np.bincount(chunk["kind"], minlength=len(KINDS))
            finite = chunk[column][np.isfinite(chunk[column])]
            if len(finite):
                y["n"] += len(finite)
                y["sum"] += float(finite.sum())
                y["sq"] += float(np.square(finite.astype(np.float64)).sum())
                y["min"] = min(y["min"], float(finite.min()))
                y["max"] = max(y["max"], float(finite.max()))
            used += len(bucket)
        if used:
            budgets.append((path, used))
        rows += used

    if not y["n"]:
        raise SystemExit(
            f"every {column} in {pattern!r} is NaN - those shards were collected "
            f"without --critic; run with --target mc")
    mean = y["sum"] / y["n"]
    return {
        "bucket": np.concatenate(buckets) if buckets else np.zeros(0, np.uint16),
        "budgets": budgets, "rows": rows, "column": column, "kinds": kinds,
        "deals": len(np.unique(np.concatenate(deals))) if deals else 0,
        "val_deals": len(np.unique(np.concatenate(val_deals))) if val_deals else 0,
        "target": {"mean": mean, "sd": math.sqrt(max(y["sq"] / y["n"] - mean ** 2, 0.0)),
                   "min": y["min"], "max": y["max"], "finite": y["n"]},
    }


def materialize(budgets, column: str, masks: dict) -> dict:
    """One ``pstate``-reading pass that pulls out the rows *masks* selects.

    The masks are indexed by position in the corpus as :func:`scan_index` read it
    — sorted shard order, capped per shard — which is why this pass walks the
    budgets in that same order and keeps a running offset instead of re-deriving
    membership from the seeds.  A row can be wanted by several masks; it is read
    once either way.

    The output is preallocated from the mask counts rather than concatenated at
    the end.  These are the only ``pstate`` rows the script holds, so there is no
    reason for the moment they are assembled to be the moment it needs twice as
    much memory as it will use.
    """
    out = {}
    fill = {}
    for name, mask in masks.items():
        n = int(mask.sum())
        out[name] = {"pstate": np.empty((n, PSTATE_DIM), np.float32),
                     "target": np.empty(n, np.float32),
                     "kind": np.empty(n, np.int8)}
        fill[name] = 0

    offset = 0
    for path, cap in tqdm(budgets, desc="scoring rows", unit="shard", leave=False):
        if not any(mask[offset : offset + cap].any() for mask in masks.values()):
            # Nothing wanted from this shard, so it is never decompressed.  With
            # the scored rows confined to a bounded set of shards, this is what
            # keeps the startup pass from being a full read of the corpus.
            offset += cap
            continue
        for chunk in read_path(path, ("pstate", column, "kind"), cap):
            rows = len(chunk["kind"])
            for name, mask in masks.items():
                sel = mask[offset : offset + rows]
                taken = int(sel.sum())
                if not taken:
                    continue
                at = fill[name]
                out[name]["pstate"][at : at + taken] = chunk["pstate"][sel]
                out[name]["target"][at : at + taken] = chunk[column][sel]
                out[name]["kind"][at : at + taken] = chunk["kind"][sel]
                fill[name] = at + taken
            offset += rows
    return out


class TrainStream:
    """The training rows, streamed off the shards in a different order each epoch.

    Two things stand between a sequential read of Parquet and a shuffled epoch.
    The shard order is one, and is just a permutation of the file list.  The other
    is that rows arrive in the order they were played — a round's ~65 decisions
    are consecutive, and a minibatch cut straight out of that stream would be a
    handful of rounds seen 65 times each, which is not a gradient estimate of
    anything.  So chunks land in a *shuffle buffer*, and once it is full half of
    it is drawn at random and emitted as batches while the rest stays behind to
    mix with what arrives next.  At the default size that window is 131k rows,
    two thousand-odd deals, and a shard contributes to several windows.

    Validation rows are dropped here, by hashing the ``seed`` column the same way
    the split did, so there is nothing to keep in step between the two passes.

    *cache_bytes* buys the old in-memory behaviour back when the training rows fit
    inside it: the first epoch keeps every filtered chunk it decodes, and later
    epochs shuffle those instead of reading the disk.  Estimated from the row
    count up front rather than filled until something bursts.
    """

    def __init__(self, budgets, column: str, val_hi: int, batch_size: int,
                 buffer_rows: int, rows: int, cache_bytes: float, seed: int = 0,
                 shuffle_targets: bool = False):
        self.budgets = list(budgets)
        self.column = column
        self.val_hi = val_hi
        self.batch_size = batch_size
        # Never larger than the data it is meant to shuffle: a smoke run on a
        # shard or two should not preallocate a buffer bigger than the corpus.
        self.buffer_rows = min(max(buffer_rows, batch_size * 2), max(rows, batch_size))
        self.rows = rows
        self.rng = random.Random(seed)
        self.shuffle_targets = shuffle_targets
        self.cache: list[tuple[np.ndarray, np.ndarray]] | None = (
            [] if rows * ROW_BYTES <= cache_bytes else None)
        self.cached = False

    def describe(self) -> str:
        buffer_mb = self.buffer_rows * ROW_BYTES / 1e6
        if self.cache is None:
            return (f"streaming {self.rows} train rows from {len(self.budgets)} shards "
                    f"every epoch  (shuffle buffer {buffer_mb:.0f} MB)")
        return (f"streaming {self.rows} train rows, caching them after the first "
                f"epoch ({self.rows * ROW_BYTES / 1e9:.2f} GB)  "
                f"(shuffle buffer {buffer_mb:.0f} MB)")

    def _read(self, out: queue.Queue) -> None:
        """The disk half of an epoch, run on its own thread.  See :meth:`_chunks`."""
        try:
            budgets = list(self.budgets)
            self.rng.shuffle(budgets)
            if self.cache is not None:
                # An epoch abandoned part-way (a Ctrl-C) leaves a partial cache
                # that was never marked complete; starting over is the only safe
                # reading of it.
                self.cache = []
            for path, cap in budgets:
                for chunk in read_path(path, ("pstate", self.column, "seed"), cap):
                    keep = bucket_of(chunk["seed"]) >= self.val_hi
                    pair = (chunk["pstate"][keep],
                            chunk[self.column][keep].astype(np.float32))
                    if self.cache is not None:
                        self.cache.append(pair)
                    out.put(pair)
            if self.cache is not None:
                self.cached = True
            out.put(None)
        except BaseException as err:               # noqa: BLE001 - re-raised below
            out.put(err)

    def _chunks(self):
        """``(pstate, target)`` for the training rows, shards in a fresh order.

        Reading and training take about the same wall time on this corpus, and
        they are disjoint work: Parquet decompression and the training step both
        drop the GIL, so a single reader thread ahead of the trainer takes an
        epoch down to roughly the longer of the two rather than their sum.  The
        queue is short on purpose — a chunk is tens of megabytes, and buffering
        more of them would spend the memory this rewrite exists to save.
        """
        if self.cached:
            order = list(range(len(self.cache)))
            self.rng.shuffle(order)
            for i in order:
                yield self.cache[i]
            return

        pipe: queue.Queue = queue.Queue(maxsize=PREFETCH_CHUNKS)
        reader = threading.Thread(target=self._read, args=(pipe,), daemon=True)
        reader.start()
        while True:
            item = pipe.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    def batches(self):
        """Minibatches of ``(pstate, target)``, one pass over the training rows."""
        bufx = np.empty((self.buffer_rows, PSTATE_DIM), np.float32)
        bufy = np.empty(self.buffer_rows, np.float32)
        held = 0

        for cx, cy in self._chunks():
            start = 0
            while start < len(cx):
                take = min(self.buffer_rows - held, len(cx) - start)
                bufx[held : held + take] = cx[start : start + take]
                bufy[held : held + take] = cy[start : start + take]
                held += take
                start += take
                if held == self.buffer_rows:
                    yield from self._drain(bufx, bufy, held, held // 2)
                    held -= held // 2

        yield from self._drain(bufx, bufy, held, held)

    def _drain(self, bufx, bufy, held: int, count: int):
        """Emit *count* of the *held* buffered rows at random, then compact.

        The emitted rows are a random subset of the whole buffer rather than its
        head, which is what mixes rounds that arrived far apart; the survivors are
        moved to the front so the next chunk fills in behind them.
        """
        if count <= 0:
            return
        order = np.random.permutation(held)
        take, keep = order[:count], np.sort(order[count:])
        for start in range(0, count, self.batch_size):
            # Sorted so the gather walks the buffer forwards; the rows in it are
            # already in random order, so this costs nothing in mixing.
            sel = np.sort(take[start : start + self.batch_size])
            targets = bufy[sel]
            # The control: a target permuted inside the batch is a target drawn
            # from a different row, which is all the shuffle has to accomplish.
            # There is no one array to permute globally - the corpus is a stream.
            yield bufx[sel], (np.random.permutation(targets) if self.shuffle_targets
                              else targets)
        if len(keep):
            bufx[: len(keep)] = bufx[keep]
            bufy[: len(keep)] = bufy[keep]


# ------------------------------------------------------------------ statistics

def explained_variance(pred: np.ndarray, target: np.ndarray) -> float:
    """``1 - Var(y - v) / Var(y)``.

    :func:`env.explained_variance` is the same formula, but its signature wants
    ``Step`` objects and an ``outcomes`` dict to rebuild the Monte-Carlo return
    from; a shard read already has the return as a column, so it is recomputed
    here on flat arrays rather than faked into that shape.
    """
    if len(target) < 2:
        return float("nan")
    var = float(np.var(target))
    return float("nan") if var == 0.0 else float(1.0 - np.var(target - pred) / var)


def stats(pred: np.ndarray, target: np.ndarray) -> dict:
    """Everything one prediction/target pair says about the fit.

    Accuracy-style numbers only, no loss: the loss is what the optimiser already
    reports and it is the one number that cannot distinguish a critic which has
    learned the mean from one which has learned the game.
    """
    residual = target - pred
    row = {
        "ev": explained_variance(pred, target),
        "rmse": float(np.sqrt(np.mean(residual ** 2))) if len(residual) else float("nan"),
        "bias": float(residual.mean()) if len(residual) else float("nan"),
        "target_sd": float(target.std()) if len(target) else float("nan"),
        "pred_sd": float(pred.std()) if len(pred) else float("nan"),
        "resid_sd": float(residual.std()) if len(residual) else float("nan"),
        # Agreement on which team the round is going to: the sign is what a
        # baseline actually changes about a gradient.
        "sign": float(np.mean(np.sign(pred) == np.sign(target))) if len(pred) else float("nan"),
    }
    # OLS of y on v.  A slope near 1 means the predictions are on the right
    # scale; well under 1 (with a small pred_sd) is a critic hedging towards the
    # mean, which is the failure this whole exercise is looking for.
    if len(pred) > 2 and pred.std() > 1e-8:
        slope, intercept = np.polyfit(pred.astype(np.float64), target.astype(np.float64), 1)
        row["slope"] = float(slope)
        row["intercept"] = float(intercept)
        row["r"] = float(np.corrcoef(pred, target)[0, 1])
    else:
        row |= {"slope": float("nan"), "intercept": float("nan"), "r": float("nan")}
    return row


def ev_by_kind(pred, target, kinds) -> dict:
    """Per-decision-kind EV.  ``grand`` and ``schupf`` are one row per seat per
    round and see nothing of the play, so they are expected to be the weak ones;
    if ``play`` is not clearly the best of the four, something is wrong upstream.
    """
    return {kind: explained_variance(pred[sel], target[sel])
            for i, kind in enumerate(KINDS) for sel in [kinds == i] if sel.any()}


def ev_by_phase(pred, target, own_count) -> dict:
    """EV bucketed on how many cards the seat has already played.

    The single most informative diagnostic here.  Value is genuinely
    unpredictable at the deal and nearly determined at the end of a round, so a
    critic that has learned anything about Tichu shows a steeply rising curve.  A
    flat one means it has found the marginal mean and stopped.
    """
    played = np.rint(own_count * 14.0).astype(int)
    out = {}
    for lo, hi in PHASES:
        sel = (played >= lo) & (played < hi)
        if sel.any():
            out[f"{lo}-{hi - 1}"] = (explained_variance(pred[sel], target[sel]),
                                     int(sel.sum()))
    return out


def format_stats(label: str, row: dict) -> str:
    return (f"{label:<5} ev {row['ev']:+.4f}  rmse {row['rmse']:.4f}  "
            f"sd y {row['target_sd']:.4f} v {row['pred_sd']:.4f}  "
            f"slope {row['slope']:+.3f}  r {row['r']:+.3f}  "
            f"bias {row['bias']:+.4f}  sign {row['sign']:.3f}")


def describe(index: dict, val_mask: np.ndarray, scored: dict) -> str:
    """The corpus as it arrived, printed before a single step is taken.

    A mis-scaled or misaligned state vector is cheap to spot here and expensive to
    spot after forty epochs of a fit that would not converge.  The row-level
    numbers are the whole corpus, off the index; the feature numbers are the
    scored rows, because they are the only ``pstate`` this script ever holds.
    """
    y = index["target"]
    pstates = scored["val"]["pstate"]
    if not len(pstates):
        pstates = scored["probe"]["pstate"]
    constant = int((pstates.max(axis=0) == pstates.min(axis=0)).sum()) if len(pstates) else 0
    features = (f"min {pstates.min():.3f}  max {pstates.max():.3f}  "
                f"{constant} constant columns  (over the scored rows)"
                if len(pstates) else "no rows scored")
    return "\n".join([
        f"{index['rows']} rows in {len(index['budgets'])} shards, "
        f"{index['deals']} deals",
        f"  {index['column']:<10} mean {y['mean']:+.4f}  sd {y['sd']:.4f}  "
        f"min {y['min']:+.3f}  max {y['max']:+.3f}  {y['finite']}/{index['rows']} finite",
        "  kinds      " + "  ".join(
            f"{kind} {int(index['kinds'][i])}" for i, kind in enumerate(KINDS)),
        f"  features   {features}",
        f"  split      {int((~val_mask).sum())} train / {int(val_mask.sum())} val "
        f"({index['val_deals']} val deals, disjoint by seed)",
        f"  scored     {len(scored['val']['target'])} val / "
        f"{len(scored['probe']['target'])} train rows held for the reports "
        f"({(len(scored['val']['target']) + len(scored['probe']['target'])) * ROW_BYTES / 1e9:.2f} GB)",
    ])


# -------------------------------------------------------------------- training

@torch.no_grad()
def predict(critic, pstates: np.ndarray, device: str, batch: int = 16_384) -> np.ndarray:
    critic.eval()
    out = [critic(torch.from_numpy(pstates[start : start + batch]).to(device)).float().cpu().numpy()
           for start in range(0, len(pstates), batch)]
    critic.train()
    return (np.concatenate(out) if out else np.zeros(0, np.float32)).astype(np.float32)


def weight_norm(critic) -> float:
    return float(torch.sqrt(sum((p.detach() ** 2).sum() for p in critic.parameters())))


def run_epoch(critic, opt, stream: TrainStream, device: str, huber: float) -> dict:
    """One pass over the training rows, in a fresh order."""
    total_loss, total_grad, n = 0.0, 0.0, 0
    pbar = tqdm(total=stream.rows, desc="epoch", unit="row", unit_scale=True, leave=False)
    for xb, yb in stream.batches():
        x = torch.from_numpy(xb).to(device)
        y = torch.from_numpy(yb).to(device)
        pred = critic(x)
        loss = F.smooth_l1_loss(pred, y, beta=huber) if huber else F.mse_loss(pred, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # The same clip ppo.update_critic uses, so the two fits differ in what
        # they are fitting and not in how hard a step is allowed to be.
        grad = torch.nn.utils.clip_grad_norm_(critic.parameters(), GRAD_CLIP)
        opt.step()
        total_loss += loss.item()
        total_grad += float(grad)
        n += 1
        pbar.update(len(xb))
    pbar.close()
    return {"loss": total_loss / max(n, 1), "grad": total_grad / max(n, 1)}


def report(pred, group: dict, label: str) -> list[str]:
    lines = ["  " + format_stats(label, stats(pred, group["target"]))]
    kind_ev = ev_by_kind(pred, group["target"], group["kind"])
    lines.append("        ev/kind   " +
                 "  ".join(f"{k} {v:+.3f}" for k, v in kind_ev.items()))
    phase_ev = ev_by_phase(pred, group["target"], group["own"])
    lines.append("        ev/played " +
                 "  ".join(f"{k} {v:+.3f} ({n})" for k, (v, n) in phase_ev.items()))
    return lines


def train(critic, opt, stream: TrainStream, scored: dict, args, device: str):
    """The fit, plus the per-epoch history the CSV and any plot are built from."""
    history: list[dict] = []
    best = {"ev": -math.inf, "epoch": 0, "state": None}
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
             if args.cosine else None)

    # Epoch 0: an untrained net must score ~0 EV.  Anything else means the metric,
    # the split or the corpus is wrong, and it is worth knowing that before
    # spending the epochs.
    for epoch in range(args.epochs + 1):
        started = time.time()
        train_stats = ({"loss": float("nan"), "grad": float("nan")} if epoch == 0 else
                       run_epoch(critic, opt, stream, device, args.huber))
        if sched and epoch:
            sched.step()

        val_pred = predict(critic, scored["val"]["pstate"], device)
        probe_pred = predict(critic, scored["probe"]["pstate"], device)
        val_row = stats(val_pred, scored["val"]["target"])
        probe_row = stats(probe_pred, scored["probe"]["target"])

        lines = [f"epoch {epoch:>3}  loss {train_stats['loss']:.5f}  "
                 f"grad {train_stats['grad']:.2f}  |w| {weight_norm(critic):.1f}  "
                 f"lr {opt.param_groups[0]['lr']:.2e}  {time.time() - started:.1f}s"]
        lines += report(probe_pred, scored["probe"], "train")
        lines += report(val_pred, scored["val"], "val")
        lines.append(f"        gap       train-val ev {probe_row['ev'] - val_row['ev']:+.4f}")
        print("\n".join(lines), flush=True)

        history.append({"epoch": epoch, "loss": train_stats["loss"],
                        "grad": train_stats["grad"], "wnorm": weight_norm(critic),
                        "lr": opt.param_groups[0]["lr"]}
                       | {f"train_{k}": v for k, v in probe_row.items()}
                       | {f"val_{k}": v for k, v in val_row.items()})

        if epoch and val_row["ev"] > best["ev"]:
            best = {"ev": val_row["ev"], "epoch": epoch,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in critic.state_dict().items()}}
    return best, history


def write_history(path: str, history: list[dict]) -> None:
    import csv

    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


# ----------------------------------------------------------------------- entry

def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    src = p.add_argument_group("data")
    src.add_argument("--data", default="data/critic/*.parquet",
                     help="glob over the shards critic_dataset.py wrote")
    src.add_argument("--target", default="mc", choices=sorted(TARGETS),
                     help="'mc' is the seat's terminal reward - unbiased and what "
                          "explained variance is measured against anyway. 'gae' is "
                          "the bootstrapped return ppo.update_critic fits, and is "
                          "only meaningful against the critic it was collected with")
    src.add_argument("--val-frac", type=float, default=0.1, dest="val_frac",
                     help="share of *deals* held out; rows follow their deal")
    src.add_argument("--limit-rows", type=int, default=0, dest="limit_rows",
                     help="use at most this many rows of the corpus, for a smoke run")

    mem = p.add_argument_group("memory")
    mem.add_argument("--val-rows", type=int, default=100_000, dest="val_rows",
                     help="held-out rows actually scored each epoch, sampled across "
                          "the whole corpus. The rest of the held-out deals are "
                          "simply unused - they are excluded from training either way")
    mem.add_argument("--train-sample", type=int, default=50_000, dest="train_sample",
                     help="training rows scored each epoch, for the train/val gap")
    mem.add_argument("--score-shards", type=int, default=64, dest="score_shards",
                     help="shards the scored rows are drawn from, evenly spaced "
                          "across the corpus. Reading all of them to keep a "
                          "hundred thousand rows means decompressing everything at "
                          "startup; 0 does exactly that, for the widest sample")
    mem.add_argument("--shuffle-buffer", type=int, default=131_072, dest="shuffle_buffer",
                     help="rows held back to shuffle the stream with. Rounds arrive "
                          "as ~65 consecutive rows, so a batch cut straight out of "
                          "the read order would be a few deals seen many times")
    mem.add_argument("--cache-gb", type=float, default=3.0, dest="cache_gb",
                     help="keep the training rows in RAM after the first epoch if "
                          "they fit in this much. 0 always streams")

    fit = p.add_argument_group("fit")
    fit.add_argument("--epochs", type=int, default=20)
    fit.add_argument("--batch-size", type=int, default=4096, dest="batch_size")
    fit.add_argument("--lr", type=float, default=3e-4, help="ppo.py's --lr-critic")
    fit.add_argument("--weight-decay", type=float, default=0.0, dest="weight_decay")
    fit.add_argument("--huber", type=float, default=0.0,
                     help="smooth-L1 beta instead of MSE; 0 keeps MSE")
    fit.add_argument("--cosine", action="store_true", help="cosine-anneal the lr")
    fit.add_argument("--model", default=DEFAULT_BUNDLE, choices=sorted(BUNDLES),
                     help="which architecture and dtype the critic is, by the "
                          "same bundle name ppo.py --model takes.  This replaces "
                          "the old --hidden: a width passed on the command line "
                          "was recorded nowhere, so a critic that would not load "
                          "back into ppo.py could only be warned about in a "
                          "print.  A new width is a new Shape in "
                          "rl/models/model_type.py"),
    fit.add_argument("--init", default="", type=registry.ckpt_arg,
                     help="warm start from a critic checkpoint (a registry name, or "
                          "a filename in checkpoints/ such as ppo_r2_400_critic.pt) "
                          "and print its EV on this corpus first - that is the "
                          "in-loop number this fit has to beat")

    dbg = p.add_argument_group("controls")
    dbg.add_argument("--shuffle-targets", action="store_true", dest="shuffle_targets",
                     help="permute the targets, destroying the row-to-target link. "
                          "Both ev columns must then sit at ~0 and pred_sd must "
                          "collapse; anything else means the split leaks or the "
                          "metric is wrong. (Not even train ev climbs here the way "
                          "it would in-memory: the stream re-draws the permutation "
                          "every epoch, so there is no fixed wrong answer to learn)")
    dbg.add_argument("--seed", type=int, default=0)

    out = p.add_argument_group("output")
    out.add_argument("--out-dir", default=str(CKPT_DIR), dest="out_dir")
    out.add_argument("--out-name", default="critic_offline", dest="out_name",
                     help="written as <name>.pt (best val ev) and <name>_last.pt")
    out.add_argument("--history-csv", default="", dest="history_csv")
    out.add_argument("--device", default="auto")

    args = p.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = resolve_device(args.device)
    print(f"device: {device}")

    val_hi = int(round(args.val_frac * 1000))
    index = scan_index(args.data, args.target, val_hi, args.limit_rows)
    if not index["rows"]:
        raise SystemExit(f"no rows matched {args.data!r}")

    val_mask = index["bucket"] < val_hi
    if not val_mask.any() or val_mask.all():
        raise SystemExit(f"--val-frac {args.val_frac} split nothing off")
    train_rows = int((~val_mask).sum())

    # Scored rows come out of a bounded slice of the shards; the split itself
    # still covers every one of them, so no training row is affected by this.
    here = spread(index["budgets"], index["rows"], args.score_shards)
    scored = materialize(index["budgets"], index["column"], {
        "val": capped(val_mask & here, args.val_rows, rng),
        # The probe is a sample of rows the fit does train on: its gap to val is
        # the overfitting number, and it needs no rows held back to measure.
        # Sized against the rows the scored shards hold, not the whole corpus:
        # the band and the shard slice multiply, and a band cut for the corpus
        # would come back an order of magnitude short of the cap.
        "probe": capped(band(index["bucket"], val_hi, args.train_sample,
                             int(here.sum())) & here, args.train_sample, rng),
    })
    for group in scored.values():
        group["own"] = group["pstate"][:, OWN_COUNT_SLICE].reshape(-1)
    print(describe(index, val_mask, scored))

    if args.shuffle_targets:
        print("!! --shuffle-targets: this is a control run, val ev must stay ~0")
        for group in scored.values():
            group["target"] = rng.permutation(group["target"])

    stream = TrainStream(index["budgets"], index["column"], val_hi, args.batch_size,
                         args.shuffle_buffer, train_rows, args.cache_gb * 1e9,
                         args.seed, args.shuffle_targets)
    print(stream.describe())

    model_type = model_bundle(args.model)["critic"]
    critic = (load_head(model_type.build, args.init, device)
              if args.init else model_type.build().to(device))
    print(f"model: {args.model} ({model_type})")
    if args.init:
        incumbent = stats(predict(critic, scored["val"]["pstate"], device),
                          scored["val"]["target"])
        print(f"incumbent {args.init}\n  " + format_stats("val", incumbent))
    print(f"parameters: {sum(p.numel() for p in critic.parameters()):,}")

    opt = torch.optim.AdamW(critic.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    critic.train()
    best, history = train(critic, opt, stream, scored, args, device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # A bare state_dict, the way ppo.save_heads writes them, so the result drops
    # straight into `ppo.py --critic` and `critic_dataset.py --critic`.
    torch.save(critic.state_dict(), out_dir / f"{args.out_name}_last.pt")
    if best["state"] is not None:
        torch.save(best["state"], out_dir / f"{args.out_name}.pt")
        print(f"best val ev {best['ev']:+.4f} at epoch {best['epoch']} -> "
              f"{out_dir / f'{args.out_name}.pt'}")
    if args.history_csv and history:
        write_history(args.history_csv, history)
        print(f"history -> {args.history_csv}")


if __name__ == "__main__":
    main()
