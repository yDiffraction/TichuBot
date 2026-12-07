"""Fill the persistent XLA compile cache with the training run's graphs.

    PJRT_DEVICE=TPU TICHU_XLA_CACHE=/kaggle/working/xla_cache \
        torchrun --nproc-per-node 8 -m tichubot.rl.ppo.precompile

Runs the real training loop from ``ppo.yaml`` (same topology, model and shapes,
so the same programs), but never evaluates, saves or pushes anything.  The first
wave also compiles every rollout ladder step up front (``TICHU_PRECOMPILE``),
including the ones the cards rarely reach.  It stops once ``--patience``
iterations in a row compiled nothing new on any rank.

Run it again on a warm cache to check the cache works: it should report ~0
compiles from the first iteration on.
"""
from __future__ import annotations

import argparse
import os
import time

from tichubot.tpu import compile_cache_tag


def _compiles() -> int:
    """Programs this process has compiled (cache hits are not compiles)."""
    try:
        import torch_xla.debug.metrics as met
        data = met.metric_data("CompileTime")
        return int(data[0]) if data else 0
    except Exception:  # noqa: BLE001
        return 0


def _cache_size() -> tuple[int, int]:
    """``(files, bytes)`` in this machine's cache directory."""
    root = os.environ.get("TICHU_XLA_CACHE", "")
    path = os.path.join(root, compile_cache_tag()) if root else ""
    files = size = 0
    for here, _, names in os.walk(path) if path else ():
        for name in names:
            files += 1
            size += os.path.getsize(os.path.join(here, name))
    return files, size


class Until:
    """``train_ppo``'s *stop*: done once compiling has gone quiet, or out of budget."""

    def __init__(self, min_iters: int, patience: int, max_iters: int, minutes: float):
        self.min_iters, self.patience = min_iters, patience
        self.max_iters, self.seconds = max_iters, minutes * 60
        self.start = time.monotonic()
        self.seen = _compiles()
        self.quiet = 0

    def __call__(self, it: int, dist) -> bool:
        now = _compiles()
        new, self.seen = now - self.seen, now
        new_all = dist.sum_int(new)              # collective: every rank sees the same
        self.quiet = 0 if new_all else self.quiet + 1
        done = it + 1
        minutes = (time.monotonic() - self.start) / 60
        stop = (done >= self.max_iters or minutes * 60 >= self.seconds
                or (done >= self.min_iters and self.quiet >= self.patience))
        stop = dist.sum_int(int(stop)) > 0       # any rank out of time stops them all
        if dist.is_main:
            files, size = _cache_size()
            print(f"[precompile] iter {done}: {new_all} new compiles over {dist.world} "
                  f"rank(s) ({now} on rank 0 so far)  cache {files} files "
                  f"{size / 2**20:.0f} MiB  {minutes:.1f} min"
                  + ("  -> done" if stop else ""), flush=True)
        return stop


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--min-iters", type=int, default=12,
                        help="at least this many (default past one snapshot refresh)")
    parser.add_argument("--patience", type=int, default=3,
                        help="stop after this many iterations in a row with no compile")
    parser.add_argument("--max-iters", type=int, default=60)
    parser.add_argument("--minutes", type=float, default=240,
                        help="wall-clock budget, checked between iterations")
    opts = parser.parse_args()

    from tichubot.rl.ppo import ppo
    os.environ["TICHU_PRECOMPILE"] = "1"
    args = ppo.load_config()
    if not os.environ.get("TICHU_XLA_CACHE") and not args.colab:
        raise SystemExit("set TICHU_XLA_CACHE: without a cache there is nothing to keep")
    args.debug = False                       # the training graphs, not tpu_debug's
    # Never reached, so nothing is evaluated or saved.
    args.iters = args.eval_every = 10**9
    ppo.main(args, stop=Until(max(opts.min_iters, args.snapshot_every + 1),
                              opts.patience, opts.max_iters, opts.minutes))


if __name__ == "__main__":
    main()
