"""TichuShards streams every row exactly once, intact, shuffled, and sharded.

Everything runs against real Parquet written by ``write_shards`` — no mocks, so
a schema or layout change breaks these tests the same way it would break
training.  ``reward`` doubles as a row id (``reward == i``) and every other
field is a pure function of it, which is what makes row-level identity
checkable after an arbitrary shuffle.
"""
import glob as _glob
import warnings

import numpy as np
import pytest
import torch

from tichubot.data.dataset import ALL_COLUMNS, TichuShards, make_dataloader
from tichubot.data.preprocess import Transition, write_shards
from tichubot.data.schema import ACTION_DIM, STATE_DIM

N_SHARDS, ROWS_PER_SHARD = 4, 25
N_ROWS = N_SHARDS * ROWS_PER_SHARD

REAL_SHARDS = "data/output/train/train-*.parquet"


def _transition(i: int, rng: np.random.Generator) -> Transition:
    return Transition(
        state=rng.random(STATE_DIM, dtype=np.float32),
        action_vec=rng.random(ACTION_DIM, dtype=np.float32),
        next_state=rng.random(STATE_DIM, dtype=np.float32),
        reward=float(i),
        done=bool(i % 3),
        taken_idx=i % 7,
        game_id=i // 5,
    )


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    """(shard glob, transitions) — transitions[i] is the row with reward == i."""
    rng = np.random.default_rng(0)
    transitions = [_transition(i, rng) for i in range(N_ROWS)]
    d = tmp_path_factory.mktemp("shards")
    write_shards(transitions, d, shard_size=ROWS_PER_SHARD, prefix="train")
    return str(d / "train-*.parquet"), transitions


@pytest.fixture(scope="module")
def shard_glob(source):
    return source[0]


def _ids(batches) -> list[float]:
    return [r for b in batches for r in b["reward"].tolist()]


# ---------------------------------------------------------------------------
# Shape, dtype, and content

def test_batch_shapes_and_dtypes(shard_glob):
    batch = next(iter(TichuShards(shard_glob, batch_size=8)))
    assert set(batch) == set(ALL_COLUMNS)
    assert batch["state"].shape == (8, STATE_DIM)
    assert batch["action_vec"].shape == (8, ACTION_DIM)
    assert batch["next_state"].shape == (8, STATE_DIM)
    assert batch["reward"].shape == batch["done"].shape == (8,)
    assert batch["state"].dtype == batch["reward"].dtype == torch.float32
    assert batch["action_vec"].dtype == batch["next_state"].dtype == torch.float32
    assert batch["done"].dtype == torch.bool
    assert batch["taken_idx"].dtype == batch["game_id"].dtype == torch.int64


def test_every_field_survives_the_round_trip(source):
    """Rows stay whole under shuffling — the check a shape assert cannot make.

    A flatten/reshape that transposed the vectors, or a permutation applied to
    one column and not another, produces perfectly shaped batches of silently
    mismatched (state, action, reward) triples.
    """
    shard_glob, transitions = source
    seen = set()
    for batch in TichuShards(shard_glob, batch_size=7, chunk_rows=13, seed=3):
        for j, rid in enumerate(batch["reward"].tolist()):
            src = transitions[int(rid)]
            assert np.array_equal(batch["state"][j].numpy(), src.state)
            assert np.array_equal(batch["action_vec"][j].numpy(), src.action_vec)
            assert np.array_equal(batch["next_state"][j].numpy(), src.next_state)
            assert bool(batch["done"][j]) == src.done
            assert int(batch["taken_idx"][j]) == src.taken_idx
            assert int(batch["game_id"][j]) == src.game_id
            seen.add(int(rid))
    assert seen == set(range(N_ROWS))


def test_all_columns_matches_the_parquet_schema(shard_glob):
    """ALL_COLUMNS is the loader's copy of the writer's schema; drift breaks reads."""
    import pyarrow.parquet as pq

    written = pq.ParquetFile(sorted(_glob.glob(shard_glob))[0]).schema_arrow.names
    assert sorted(written) == sorted(ALL_COLUMNS)


def test_column_subset_reads_only_what_was_asked(source):
    shard_glob, transitions = source
    batch = next(iter(TichuShards(shard_glob, batch_size=4, shuffle=False,
                                  columns=("state", "reward"))))
    assert set(batch) == {"state", "reward"}
    assert batch["reward"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert np.array_equal(batch["state"][0].numpy(), transitions[0].state)


def test_batches_are_independent_writable_copies(source):
    """No aliasing into an Arrow buffer: training code mutates batches in place."""
    shard_glob, transitions = source
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # torch warns when handed a read-only array
        batches = list(TichuShards(shard_glob, batch_size=8, shuffle=False))

    batches[0]["state"].add_(1.0)
    assert not np.array_equal(batches[0]["state"][0].numpy(), transitions[0].state)
    # The mutation must not have reached the file or a shared buffer.
    fresh = next(iter(TichuShards(shard_glob, batch_size=8, shuffle=False)))
    assert np.array_equal(fresh["state"][0].numpy(), transitions[0].state)


# ---------------------------------------------------------------------------
# Completeness and sharding

@pytest.mark.parametrize("num_workers", [0, 2, 6])
def test_every_row_exactly_once(shard_glob, num_workers):
    """Also covers more workers than shards: the extra workers get nothing."""
    ds = TichuShards(shard_glob, batch_size=8, chunk_rows=16)
    dl = make_dataloader(ds, num_workers=num_workers, pin_memory=False)
    assert sorted(_ids(dl)) == [float(i) for i in range(N_ROWS)]


@pytest.mark.parametrize("batch_size,chunk_rows", [(1, 32), (7, 13), (8, 25), (64, 10), (999, 999)])
def test_every_row_exactly_once_for_any_chunking(shard_glob, batch_size, chunk_rows):
    ds = TichuShards(shard_glob, batch_size=batch_size, chunk_rows=chunk_rows)
    assert sorted(_ids(ds)) == [float(i) for i in range(N_ROWS)]


def test_batches_never_exceed_batch_size_or_chunk_rows(shard_glob):
    """A read chunk is never merged with the next one, so it caps the batch."""
    sizes = [b["state"].shape[0]
             for b in TichuShards(shard_glob, batch_size=64, chunk_rows=10)]
    assert max(sizes) == 10
    assert sum(sizes) == N_ROWS


def test_short_batches_only_at_chunk_ends(shard_glob):
    """25 rows per shard at batch 8 → 8, 8, 8, 1 per shard, nothing dropped."""
    sizes = [b["state"].shape[0]
             for b in TichuShards(shard_glob, batch_size=8, shuffle=False)]
    assert sizes == [8, 8, 8, 1] * N_SHARDS
    assert sum(sizes) == N_ROWS


def test_reading_the_same_dataset_twice_is_not_exhausting(shard_glob):
    ds = TichuShards(shard_glob, batch_size=8)
    assert sorted(_ids(ds)) == sorted(_ids(ds)) == [float(i) for i in range(N_ROWS)]


# ---------------------------------------------------------------------------
# Ordering

def test_no_shuffle_yields_write_order(shard_glob):
    ds = TichuShards(shard_glob, batch_size=8, shuffle=False)
    assert _ids(ds) == [float(i) for i in range(N_ROWS)]
    assert _ids(ds) == [float(i) for i in range(N_ROWS)]  # stable across epochs


def test_shuffle_reorders(shard_glob):
    ordered = [float(i) for i in range(N_ROWS)]
    assert _ids(TichuShards(shard_glob, batch_size=8, seed=1)) != ordered


def test_same_seed_same_order(shard_glob):
    a = TichuShards(shard_glob, batch_size=8, seed=7)
    b = TichuShards(shard_glob, batch_size=8, seed=7)
    assert _ids(a) == _ids(b)


def test_different_seed_different_order(shard_glob):
    a = TichuShards(shard_glob, batch_size=8, seed=1)
    b = TichuShards(shard_glob, batch_size=8, seed=2)
    assert _ids(a) != _ids(b)


def test_epoch_reshuffles(shard_glob):
    ds = TichuShards(shard_glob, batch_size=8)
    first, second = _ids(ds), _ids(ds)
    assert first != second
    assert sorted(first) == sorted(second)


def test_shuffle_crosses_shard_boundaries(shard_glob):
    """Shard order is permuted too, not just rows within a shard."""
    ds = TichuShards(shard_glob, batch_size=ROWS_PER_SHARD, chunk_rows=ROWS_PER_SHARD, seed=5)
    first_shard_ids = {int(r) for r in next(iter(ds))["reward"].tolist()}
    assert first_shard_ids != set(range(ROWS_PER_SHARD))


def test_workers_get_disjoint_shards(shard_glob):
    """Round-robin by worker id: duplicates here would silently inflate an epoch."""
    ds = TichuShards(shard_glob, batch_size=8)
    ids = _ids(make_dataloader(ds, num_workers=2, pin_memory=False))
    assert len(ids) == len(set(ids)) == N_ROWS


# ---------------------------------------------------------------------------
# Errors and real data

def test_missing_glob_raises():
    with pytest.raises(FileNotFoundError):
        TichuShards("/nonexistent/*.parquet")


def test_empty_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        TichuShards(str(tmp_path / "*.parquet"))


@pytest.mark.skipif(not _glob.glob(REAL_SHARDS), reason="no preprocessed shards on disk")
def test_reads_the_real_corpus():
    """The dims in schema.py still match what preprocessing actually wrote."""
    ds = TichuShards(REAL_SHARDS, batch_size=32, chunk_rows=1024)
    batch = next(iter(ds))
    assert batch["state"].shape == (32, STATE_DIM)
    assert batch["action_vec"].shape == (32, ACTION_DIM)
    assert batch["next_state"].shape == (32, STATE_DIM)
    assert torch.isfinite(batch["state"]).all()
    assert torch.isfinite(batch["reward"]).all()
    assert (batch["taken_idx"] >= 0).all()
