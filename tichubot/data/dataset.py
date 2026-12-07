"""Streaming DataLoaders over the corpus.

:class:`TichuShards` reads the Parquet shards written by ``write_shards``.
:class:`TchStream` skips that stage entirely and replays ``.tch`` log files
directly — see its docstring.

    from tichubot.data.dataset import TichuShards, make_dataloader

    ds = TichuShards("data/output/train/train-*.parquet", batch_size=1024)
    for batch in make_dataloader(ds, num_workers=8):
        batch["state"]       # float32 (B, STATE_DIM)
        batch["action_vec"]  # float32 (B, ACTION_DIM)
        batch["next_state"]  # float32 (B, STATE_DIM)
        batch["reward"]      # float32 (B,)
        batch["done"]        # bool    (B,)
        batch["taken_idx"]   # int64   (B,)
        batch["game_id"]     # int64   (B,)

The corpus is ~158M train rows / 11 GB compressed, so it streams: one read
chunk is resident per worker, never a shard list or the dataset.

``taken_idx`` indexes the ``enumerate_legal_actions(tichu, player)`` ordering as
it was at preprocessing time and is passed through untouched — it only means
anything next to a legal-action set regenerated in that same order.
``action_vec`` is the stable key; prefer it.
"""
from __future__ import annotations

import glob as _glob
import queue
import threading
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from tichubot.data.preprocess import (
    AuxSamples,
    aux_decisions,
    match_winner_seats,
    parse_game,
    split_tch_text,
)
from tichubot.data.schema import ACTION_DIM, STATE_DIM

_VEC_DIMS = {"state": STATE_DIM, "action_vec": ACTION_DIM, "next_state": STATE_DIM}
_SCALAR_DTYPES = {"reward": np.float32, "done": np.bool_, "taken_idx": np.int64, "game_id": np.int64}
ALL_COLUMNS = (*_VEC_DIMS, *_SCALAR_DTYPES)


class TichuShards(IterableDataset):
    """Streams shards and yields whole batches, already stacked.

    Batching happens here rather than in a ``collate_fn`` because Parquet hands
    back columns: slicing a (chunk, dim) array is the batch, while going through
    per-row samples would rebuild it from a million single-row tensors.  Use
    ``batch_size=None`` on the DataLoader — :func:`make_dataloader` does.

    Shuffling is per read chunk plus shard order: rows inside a shard are in
    game order, so consecutive rows are the same player's consecutive decisions
    and an unshuffled batch is one long correlated gradient.  ``chunk_rows``
    is the shuffle depth and the memory knob (~2.3 KB/row uncompressed).

    Every ``chunk_rows`` rows the last batch comes up short; nothing downstream
    cares, and dropping those rows loses data for nothing.
    """

    def __init__(
        self,
        shard_glob: str,
        *,
        batch_size: int = 1024,
        shuffle: bool = True,
        chunk_rows: int = 32_768,
        columns: tuple[str, ...] = ALL_COLUMNS,
        seed: int = 0,
    ) -> None:
        self.paths = sorted(_glob.glob(shard_glob))
        if not self.paths:
            raise FileNotFoundError(f"No shards matched: {shard_glob!r}")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.chunk_rows = chunk_rows
        self.columns = list(columns)
        self.seed = seed
        self._epoch = 0

    def __iter__(self):
        import pyarrow.parquet as pq

        info = torch.utils.data.get_worker_info()
        wid, n_workers = (info.id, info.num_workers) if info else (0, 1)
        paths = self.paths[wid::n_workers]

        # _epoch only advances in the object the loop actually runs against, so
        # a fresh shuffle per epoch needs either num_workers=0 or
        # persistent_workers=True (make_dataloader sets it).
        rng = np.random.default_rng([self.seed, self._epoch, wid])
        self._epoch += 1
        if self.shuffle:
            paths = [paths[i] for i in rng.permutation(len(paths))]

        for path in paths:
            for rb in pq.ParquetFile(path).iter_batches(batch_size=self.chunk_rows,
                                                        columns=self.columns):
                n = rb.num_rows
                cols = {c: _to_numpy(rb.column(c), c, n) for c in self.columns}
                order = rng.permutation(n) if self.shuffle else np.arange(n)
                for i in range(0, n, self.batch_size):
                    idx = order[i: i + self.batch_size]
                    yield {c: torch.from_numpy(v[idx]) for c, v in cols.items()}


def _to_numpy(col, name: str, n_rows: int) -> np.ndarray:
    if name in _VEC_DIMS:
        # list<float32> is one flat buffer with uniform offsets: flatten and
        # reshape instead of materialising n_rows Python lists.
        return np.asarray(col.flatten(), dtype=np.float32).reshape(n_rows, _VEC_DIMS[name])
    return col.to_numpy(zero_copy_only=False).astype(_SCALAR_DTYPES[name], copy=False)


_AUX_HEADS = ("gt", "tichu", "schupf")
_DONE = object()  # one per downloader thread, marking its id slice exhausted


class TchStream(IterableDataset):
    """Streams schupf / tichu / grand-tichu BC samples straight off ``.tch`` files.

    No Parquet stage: logs are read, replayed and handed over as finished
    batches.  Those three heads see one or a handful of samples per game against
    the play policy's dozens, so a shard pass would spend its IO on columns they
    never read.  ``threads`` reader threads feed a bounded queue that the replay
    drains.

    ``shuffle_depth`` is the shuffle window and the memory knob: rows arrive in
    game order, so consecutive ones are the same seat's consecutive turns, and
    draining the buffer unshuffled would make one long correlated gradient.
    """

    def __init__(
        self,
        files: Sequence[str],
        *,
        batch_size: int = 1024,
        winners_only: bool = True,
        shuffle: bool = True,
        shuffle_depth: int = 8192,
        threads: int = 16,
        seed: int = 0,
    ) -> None:
        self.ids = [str(f) for f in files]
        if not self.ids:
            raise ValueError("TchStream got no .tch files")
        self.batch_size = batch_size
        self.winners_only = winners_only
        self.shuffle = shuffle
        self.shuffle_depth = max(shuffle_depth, batch_size)
        self.threads = threads
        self.seed = seed
        self._epoch = 0

    # -- download stage -------------------------------------------------------

    def _download(self, ids: Iterator[str], out: "queue.Queue") -> None:
        """Read files onto *out* until the shared iterator is empty; unreadable ones are skipped."""
        try:
            for path in ids:
                try:
                    text = Path(path).read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if text.strip():
                    out.put(text)
        finally:
            out.put(_DONE)

    def _samples(self, games: list[list[str]]) -> AuxSamples:
        """One log's games -> its kept seats' decisions."""
        out = AuxSamples.empty()
        parsed = [g for lines in games if (g := parse_game(lines)) is not None]
        if not parsed:
            return out

        keep = (0, 1, 2, 3)
        if self.winners_only:
            # One .tch is one match, and only the match total says who played
            # well — a team can lose most rounds and still win it.
            winners = match_winner_seats(parsed)
            if winners is None:
                return out
            keep = winners

        for game in parsed:
            out.extend(aux_decisions(game, keep_seats=keep))
        return out

    # -- iteration ------------------------------------------------------------

    def __iter__(self) -> Iterator[dict]:
        info = torch.utils.data.get_worker_info()
        wid, n_workers = (info.id, info.num_workers) if info else (0, 1)
        ids = self.ids[wid::n_workers]

        rng = np.random.default_rng([self.seed, self._epoch, wid])
        self._epoch += 1
        if self.shuffle:
            ids = [ids[i] for i in rng.permutation(len(ids))]

        # The staging area between the two stages.  Bounded, so a downloader
        # that outruns the replay blocks instead of pulling the whole id range
        # into memory; deep enough that a burst of slow requests does not leave
        # the consumer with nothing to chew on.
        staged: queue.Queue = queue.Queue(maxsize=self.threads * 4)
        shared = _SharedIter(ids)
        threads = [
            threading.Thread(target=self._download, args=(shared, staged), daemon=True)
            for _ in range(self.threads)
        ]
        for t in threads:
            t.start()

        buf = AuxSamples.empty()
        try:
            live = len(threads)
            while live:
                item = staged.get()
                if item is _DONE:
                    live -= 1
                    continue
                buf.extend(self._samples(split_tch_text(item)))
                if self._ready(buf) >= self.shuffle_depth:
                    yield from self._drain(buf, rng)
            yield from self._drain(buf, rng)
        finally:
            # A consumer that stops early (--steps reached, or an exception)
            # leaves the downloaders blocked on a full queue.  Retire the id
            # source and drain, so they finish instead of wedging the worker.
            shared.close()
            while live:
                if staged.get() is _DONE:
                    live -= 1
            for t in threads:
                t.join()

    @staticmethod
    def _ready(buf: AuxSamples) -> int:
        return min(len(buf.gt_state), len(buf.tichu_state), len(buf.schupf_state))

    def _drain(self, buf: AuxSamples, rng) -> Iterator[dict]:
        """Shuffle each head's buffer, then hand out whole batches from it."""
        for head in _AUX_HEADS:
            states, labels = getattr(buf, f"{head}_state"), getattr(buf, _AUX_LABEL[head])
            order = rng.permutation(len(states))
            states[:] = [states[i] for i in order]
            labels[:] = [labels[i] for i in order]

        b = self.batch_size
        while self._ready(buf) >= b:
            batch = {}
            for head in _AUX_HEADS:
                states, labels = getattr(buf, f"{head}_state"), getattr(buf, _AUX_LABEL[head])
                batch[f"{head}_state"] = torch.from_numpy(np.stack(states[:b]))
                batch[_AUX_LABEL[head]] = torch.tensor(labels[:b], dtype=_AUX_LABEL_DTYPE[head])
                del states[:b]
                del labels[:b]
            yield batch


class _SharedIter:
    """Thread-safe id source the downloaders pull from, with an off switch.

    Dealing ids out on demand rather than slicing them per thread is what keeps
    a thread that draws a run of slow requests from becoming the one everyone
    else waits on at the end of the epoch.
    """

    def __init__(self, ids: list[int]) -> None:
        self._it = iter(ids)
        self._lock = threading.Lock()
        self._closed = False

    def __iter__(self) -> "_SharedIter":
        return self

    def __next__(self) -> int:
        with self._lock:
            if self._closed:
                raise StopIteration
            return next(self._it)

    def close(self) -> None:
        with self._lock:
            self._closed = True


_AUX_LABEL = {"gt": "gt_label", "tichu": "tichu_label", "schupf": "schupf_target"}
_AUX_LABEL_DTYPE = {"gt": torch.float32, "tichu": torch.float32, "schupf": torch.int64}


def make_dataloader(
    dataset: IterableDataset,
    *,
    num_workers: int = 4,
    pin_memory: bool = True,
    prefetch_factor: int = 2,
    collate_fn=None,
) -> DataLoader:
    """Wrap a :class:`TichuShards` or :class:`TchStream` — both already batch,
    so ``batch_size=None``.

    ``num_workers > 0`` spawns on Windows, so the caller's entry point needs the
    usual ``if __name__ == "__main__":`` guard or the workers re-import it.

    ``collate_fn`` runs in the worker, on the whole batch the dataset yielded.
    Reading Parquet leaves the workers mostly idle, so per-batch Python work
    (legal-move enumeration) is close to free there and costs a serial 16% of
    the step on the training thread.  It must be a module-level function —
    workers spawn on Windows and pickle it.
    """
    kwargs: dict = dict(batch_size=None, num_workers=num_workers,
                        pin_memory=pin_memory, collate_fn=collate_fn)
    if num_workers > 0:
        kwargs.update(persistent_workers=True, prefetch_factor=prefetch_factor)
    return DataLoader(dataset, **kwargs)
