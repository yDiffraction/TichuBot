"""CLI: preprocess .tch game logs → Parquet shards.

Usage:
    python -m tichubot.scripts.process_tch_files \
        --input  data/input/            \
        --output data/output/         \
        --games  1000                 \
        --shard-size 50000
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from tichubot.data.preprocess import (
    Transition,
    game_key,
    load_tch_file,
    match_winner_seats,
    next_shard_index,
    parse_game,
    process_game,
    write_shards,
)


def _process_chunk(job: tuple) -> tuple[Counter, int, int, int]:
    """Replay a chunk of .tch files and write its own shards.  Worker process.

    Writes into a private staging dir instead of shipping Transitions back:
    pickling a million small arrays through the parent's single result thread
    cost more than the replay itself, and forced the parent to hold the whole
    corpus in RAM.  The parent renames the staged shards into place once the
    drop-rate check has passed, so a failed run still writes nothing.
    """
    paths, stage, shard_size, val_buckets, games_cap = job
    stats: Counter = Counter()
    train: list[Transition] = []
    val: list[Transition] = []
    games = 0

    for path in paths:
        # Only the match winner's decisions are kept, so the whole file has to
        # be parsed before any of its rounds can be attributed.
        parsed = []
        for idx, lines in enumerate(load_tch_file(path)):
            stats["games_seen"] += 1
            game = parse_game(lines)
            if game is None:
                stats["parse_failed"] += 1
                continue
            parsed.append((idx, game))

        keep_seats = match_winner_seats([g for _, g in parsed])
        if keep_seats is None:
            stats["tied_match"] += 1
            continue

        for idx, game in parsed:
            if games_cap and games >= games_cap:
                break
            gid = game_key(path, idx)
            transitions = process_game(game, game_id=gid, stats=stats, keep_seats=keep_seats)
            if transitions:
                (val if gid % 100 < val_buckets else train).extend(transitions)
                games += 1
            else:
                stats["no_transitions"] += 1
        if games_cap and games >= games_cap:
            break

    stage = Path(stage)
    write_shards(train, stage / "train", shard_size=shard_size, prefix="train", start_idx=0)
    write_shards(val,   stage / "val",   shard_size=shard_size, prefix="val",   start_idx=0)
    return stats, games, len(train), len(val)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess .tch files to Parquet")
    parser.add_argument("--input",      required=True, help="Directory or glob of .tch files")
    parser.add_argument("--output",     required=True, help="Output directory for Parquet shards")
    parser.add_argument("--games",      type=int, default=None, help="Max games to process")
    parser.add_argument("--shard-size", type=int, default=50_000, dest="shard_size")
    parser.add_argument("--val-frac",   type=float, default=0.1, dest="val_frac")
    parser.add_argument("--workers",    type=int, default=os.cpu_count(),
                        help="Worker processes replaying games in parallel")
    parser.add_argument(
        "--max-drop-rate", type=float, default=0.05, dest="max_drop_rate",
        help="Fail if more than this fraction of decisions could not be matched "
             "to an enumerated legal action. Use 0 on a sample run to hard-fail "
             "on the first desync before committing to a full preprocessing pass.",
    )
    args = parser.parse_args()

    # Collect .tch paths
    inp = args.input
    if os.path.isdir(inp):
        tch_paths = sorted(glob.glob(os.path.join(inp, "*.tch")))
    else:
        tch_paths = sorted(glob.glob(inp))

    if not tch_paths:
        raise FileNotFoundError(f"No .tch files found at: {inp}")

    print(f"Found {len(tch_paths)} .tch file(s)")

    # Games land in val by a hash bucket of their id, never by position, so a
    # single game's transitions can never straddle the split — a flat index cut
    # puts the same game in both, and the model then validates on states it
    # trained on.  Bucketing also keeps the assignment stable when this script
    # is re-run or run incrementally over new files.
    val_buckets = round(args.val_frac * 100)

    # Replaying a game is pure CPU and games are independent, so the files are
    # dealt out to one worker each and every worker writes its own shards.
    # --games is split evenly over the workers, so the total is approximate.
    out = Path(args.output)
    staging = out / ".staging"
    shutil.rmtree(staging, ignore_errors=True)

    n_chunks = max(1, args.workers)
    games_cap = -(-args.games // n_chunks) if args.games else None
    jobs = [
        (tch_paths[i::n_chunks], str(staging / str(i)), args.shard_size, val_buckets, games_cap)
        for i in range(n_chunks)
        if tch_paths[i::n_chunks]
    ]

    game_count = n_train = n_val = 0
    stats: Counter = Counter()
    with Pool(len(jobs)) as pool:
        for chunk_stats, games, ntr, nval in pool.imap_unordered(_process_chunk, jobs):
            stats.update(chunk_stats)
            game_count += games
            n_train += ntr
            n_val += nval

    print(f"Processed {game_count} games → {n_train + n_val} transitions "
          f"({n_train} train / {n_val} val)")

    decisions = stats["decisions"]
    unmatched = stats["unmatched_action"]
    drop_rate = unmatched / decisions if decisions else 0.0
    print(f"Games: {stats['games_seen']} seen, {stats['parse_failed']} unparseable, "
          f"{stats['game_error']} replay errors, {stats['no_transitions']} yielded nothing, "
          f"{stats['tied_match']} matches dropped as tied")
    print(f"Decisions: {decisions}, unmatched to a legal action: {unmatched} ({drop_rate:.2%})")

    if drop_rate > args.max_drop_rate:
        shutil.rmtree(staging, ignore_errors=True)
        print(f"ERROR: unmatched-action rate {drop_rate:.2%} exceeds "
              f"--max-drop-rate {args.max_drop_rate:.2%}. These drops are biased "
              f"toward whatever game situation the enumerator disagrees on, so "
              f"the resulting dataset is skewed, not merely smaller. "
              f"Nothing was written.", file=sys.stderr)
        raise SystemExit(1)

    # Publish: staged shards renumbered into one contiguous run per split.
    counts = {}
    for split in ("train", "val"):
        dest = out / split
        dest.mkdir(parents=True, exist_ok=True)
        idx = next_shard_index(dest, split)
        staged = sorted(staging.glob(f"*/{split}/{split}-*.parquet"))
        for src in staged:
            src.replace(dest / f"{split}-{idx:04d}.parquet")
            idx += 1
        counts[split] = len(staged)
    shutil.rmtree(staging, ignore_errors=True)

    print(f"Wrote {counts['train']} train shards, {counts['val']} val shards → {out}")


if __name__ == "__main__":
    main()
