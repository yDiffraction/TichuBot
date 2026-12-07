"""Monte Carlo: chance a 14-card hand gains straight flushes by recoloring up to two cards to color 0.

Each maximal same-suit run of length >= 5 counts as one straight flush.
Usage: python -m tichubot.scripts.recolor_straight_flush --hands 200000
"""
import argparse
from itertools import combinations

import numpy as np

from tichubot.game.cards import CARD_ORDER, ORDER2, SPECIAL_CARDS, SUITS
from tichubot.game.engine import Combo, Tichu, detect_combo

N_RANKS = len(ORDER2)
# CARD_ORDER index -> (suit, rank) for the 52 normal cards
NORMAL_IDX = [i for i, c in enumerate(CARD_ORDER) if c not in SPECIAL_CARDS]
SUIT_OF = np.array([SUITS.index(CARD_ORDER[i][0]) for i in NORMAL_IDX])
RANK_OF = np.array([ORDER2.index(CARD_ORDER[i][1:]) for i in NORMAL_IDX])


def deal(n: int, rng) -> np.ndarray:
    """(n, 4, 13) bool grid of the normal cards in n random 14-card hands."""
    picks = np.argsort(rng.random((n, len(CARD_ORDER))), axis=1)[:, :14]
    in_hand = np.zeros((n, len(CARD_ORDER)), dtype=bool)
    np.put_along_axis(in_hand, picks, True, axis=1)
    grid = np.zeros((n, len(SUITS), N_RANKS), dtype=bool)
    grid[:, SUIT_OF, RANK_OF] = in_hand[:, NORMAL_IDX]
    return grid


def count_sf(grid: np.ndarray) -> np.ndarray:
    """Straight flushes per hand: a maximal run hits length exactly 5 once."""
    run = np.zeros(grid.shape[:-1], dtype=np.int32)
    total = np.zeros(grid.shape[0], dtype=np.int32)
    for r in range(N_RANKS):
        run = np.where(grid[..., r], run + 1, 0)
        total += (run == 5).sum(axis=-1)
    return total


def gains(grid: np.ndarray) -> np.ndarray:
    """True where recoloring some one or two non-color-0 cards to color 0 raises the SF count."""
    base = count_sf(grid)
    hit = np.zeros(grid.shape[0], dtype=bool)
    cells = [(s, r) for s in range(1, len(SUITS)) for r in range(N_RANKS)]
    options = [(c,) for c in cells] + list(combinations(cells, 2))
    for opt in options:
        present = np.ones(grid.shape[0], dtype=bool)
        for s, r in opt:
            present &= grid[:, s, r]
        if not present.any():
            continue
        g = grid[present].copy()
        for s, r in opt:
            g[:, s, r] = False
            g[:, 0, r] = True
        idx = np.flatnonzero(present)
        hit[idx] |= count_sf(g) > base[idx]
    return hit


def engine_sf_count(grid_row: np.ndarray) -> int:
    """Cross-check: count BOMB_STRAIGHT lead moves from the engine for one hand."""
    t = Tichu()
    t.cards[0] = [SUITS[s] + ORDER2[r] for s, r in zip(*np.nonzero(grid_row))]
    # Free lead lists each SF twice (as straight and as bomb), so dedupe; keep only maximal runs.
    sfs = {frozenset(m) for m in t.get_moves([], 0) if detect_combo(m)[0] == Combo.BOMB_STRAIGHT}
    return sum(not any(m < o for o in sfs) for m in sfs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    # Sanity check the vectorized counter against the engine on hands that have SFs.
    sample = deal(20_000, rng)
    sample_sf = count_sf(sample)
    for i in np.flatnonzero(sample_sf > 0)[:50]:
        assert engine_sf_count(sample[i]) == sample_sf[i], i

    hits = had = done = 0
    while done < args.hands:
        n = min(args.batch, args.hands - done)
        grid = deal(n, rng)
        hits += gains(grid).sum()
        had += (count_sf(grid) > 0).sum()
        done += n
        print(f"{done}/{args.hands} hands  p={hits / done:.5f}", flush=True)

    p = hits / done
    se = np.sqrt(p * (1 - p) / done)
    print(f"P(recoloring <=2 cards to {SUITS[0]} adds a straight flush) = {p:.5f} +- {1.96 * se:.5f}")
    print(f"(for reference, P(hand already has a straight flush) = {had / done:.5f})")


if __name__ == "__main__":
    main()
