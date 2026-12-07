"""Drill-down: what inside get_state / enumerate_legal_actions costs the time,
and how much the Mahjong-wish expansion inflates the candidate set.

Run: PYTHONPATH=. /usr/bin/python3 bench_detail.py
"""
from __future__ import annotations

import random
import timeit
from collections import Counter

import numpy as np

from tichubot.actions.encode import canonical_to_vector
from tichubot.actions.enumerate import enumerate_legal_actions
from tichubot.game.cards import (
    CARD_ORDER, STRAIGHT_RANKS, VALUE_ORDER, WISH_RANK_TO_IDX, card_rank,
)
from tichubot.game.engine import Tichu, detect_combo
from tichubot.game.state import get_state

perf = timeit.default_timer


def make_game(ncards=11, seed=3, with_mahjong=False):
    deck = CARD_ORDER[:]
    random.Random(seed).shuffle(deck)
    hands = [deck[i * 14:(i + 1) * 14][:ncards] for i in range(4)]
    if with_mahjong:
        for h in hands:
            if "Ma" in h:
                h.remove("Ma")
        hands[0][0] = "Ma"
    t = Tichu()
    t.assign_cards(hands)
    t.schupfs = [[deck[0], deck[1], deck[2]] for _ in range(4)]
    for p in range(4):
        t.played_by[p] = deck[40 + p * 3: 43 + p * 3]
    return t


# ----------------------------------------------------- get_state block timings
def state_blocks(t, player=0, reps=2000):
    """Re-time get_state's blocks in isolation, same code, same inputs."""
    hand = set(t.cards[player])
    val_count: dict[str, int] = {}
    for card in hand:
        v = card_rank(card)
        val_count[v] = val_count.get(v, 0) + 1
    has_ph = "Ph" in val_count

    def b_cards():
        return [1.0 if c in hand else 0.0 for c in CARD_ORDER]

    def b_valcount():
        return [val_count.get(v, 0) * 0.25 for v in VALUE_ORDER]

    def b_opp_played():
        out = []
        for offset in (1, 2, 3):
            opp = (player + offset) % 4
            vc: dict[str, int] = {}
            for card in t.played_by[opp]:
                v = card_rank(card)
                vc[v] = vc.get(v, 0) + 1
            for v in VALUE_ORDER:
                out.append(vc.get(v, 0) * 0.25)
        return out

    def b_opp_inplay():
        opp_vc: dict[str, int] = {}
        for offset in (1, 2, 3):
            other = (player + offset) % 4
            for card in t.played_by[other]:
                v = card_rank(card)
                opp_vc[v] = opp_vc.get(v, 0) + 1
        return [opp_vc.get(v, 0) * 0.25 for v in VALUE_ORDER]

    def b_combo_avail():
        straight_avail = set()
        for v, cnt in val_count.items():
            ri = STRAIGHT_RANKS.get(v)
            if ri is not None:
                straight_avail.add(ri)
        out = []
        bomb_counter = 0
        for v in VALUE_ORDER:
            cnt = val_count.get(v, 0)
            is_regular = v not in ("Hu", "Dr", "Ph")
            can_straight = 0.0
            if v in STRAIGHT_RANKS and cnt > 0:
                v_ri = STRAIGHT_RANKS[v]
                for win_start in range(max(1, v_ri - 9), min(v_ri, 10) + 1):
                    win_end = win_start + 4
                    if win_end > 14:
                        break
                    missing = set(range(win_start, win_end + 1)) - straight_avail
                    if len(missing) == 0 or (len(missing) == 1 and has_ph):
                        can_straight = 1.0
                        break
            can_pair = 1.0 if (is_regular and cnt >= 2) else 0.0
            can_triple = 1.0 if (is_regular and cnt >= 3) else 0.0
            can_bomb = 0.0
            if is_regular and cnt >= 4:
                can_bomb = 1.0
                bomb_counter += 1
            out.extend([can_straight, can_pair, can_triple, can_bomb])
        return out

    lst = [0.0] * 245

    def b_toarray():
        return np.array(lst, dtype=np.float32)

    blocks = [
        ("0:56   card presence", b_cards),
        ("56:73  hand val counts", b_valcount),
        ("74:128 opp played (3x17)", b_opp_played),
        ("148:165 opp in-play vals", b_opp_inplay),
        ("165:234 combo availability", b_combo_avail),
        ("np.array(list,f32)", b_toarray),
    ]
    total = timeit.timeit(lambda: get_state(t, player), number=reps) / reps
    print(f"\nget_state total: {total*1e6:.1f} us  ({len(t.cards[player])} cards in hand)")
    acc = 0.0
    for name, fn in blocks:
        dt = timeit.timeit(fn, number=reps) / reps
        acc += dt
        print(f"  {name:<30}{dt*1e6:8.2f} us{100*dt/total:7.1f}%")
    print(f"  {'(sum of blocks)':<30}{acc*1e6:8.2f} us{100*acc/total:7.1f}%")


# ------------------------------------------------- mahjong wish blowup
def wish_blowup():
    print("\n=== Mahjong-wish expansion ===")
    for nc in (14, 11, 8):
        no = make_game(nc, seed=3, with_mahjong=False)
        yes = make_game(nc, seed=3, with_mahjong=True)
        a_no = enumerate_legal_actions(no, 0)
        a_yes = enumerate_legal_actions(yes, 0)
        t_no = timeit.timeit(lambda: enumerate_legal_actions(no, 0), number=200) / 200
        t_yes = timeit.timeit(lambda: enumerate_legal_actions(yes, 0), number=200) / 200
        v_yes = timeit.timeit(
            lambda: np.stack([canonical_to_vector(a) for a in a_yes]), number=200) / 200
        print(f"  {nc:2d} cards, leading:  no Mahjong {len(a_no):4d} actions "
              f"{t_no*1e6:7.1f} us   |   with Mahjong {len(a_yes):4d} actions "
              f"{t_yes*1e6:7.1f} us   (+vectorize {v_yes*1e6:.0f} us)")


# ------------------------------------------------- per-decision cost histogram
def decision_tail(rounds=200):
    """Where the tail latency lives: cost vs number of legal actions."""
    from tichubot.eval.simulate import STEP_CAP
    from tichubot.game.cards import ORDER

    rng = random.Random(1234)
    buckets: dict[str, list[float]] = {}
    counts: list[int] = []
    lead_t, lead_n, foll_t, foll_n = 0.0, 0, 0.0, 0

    for seed in range(rounds):
        deck = CARD_ORDER[:]
        random.Random(seed).shuffle(deck)
        hands = [deck[i * 14:(i + 1) * 14] for i in range(4)]
        t = Tichu()
        t.assign_cards([h[:] for h in hands])
        t.schupfen([h[:3] for h in hands])
        t.turn = 0
        finish, steps, pending = [], 0, None
        while len(finish) < 3 and steps < STEP_CAP:
            steps += 1
            p = t.turn
            if t.finish[p]:
                t.next_player(False, p)
                continue
            if t.trick and p == t.trick_owner:
                t.player_pass(p, pending)
                if not t.trick:
                    pending = None
                continue
            leading = not t.trick
            t0 = perf()
            actions = enumerate_legal_actions(t, p)
            _ = get_state(t, p)
            _ = np.stack([canonical_to_vector(a) for a in actions])
            dt = perf() - t0
            n = len(actions)
            counts.append(n)
            key = ("1" if n <= 2 else "2-4" if n <= 4 else "5-9" if n <= 9
                   else "10-24" if n <= 24 else "25-99" if n <= 99 else "100+")
            buckets.setdefault(key, []).append(dt)
            if leading:
                lead_t += dt; lead_n += 1
            else:
                foll_t += dt; foll_n += 1
            a = actions[rng.randrange(n)]
            if a.combo_type == 0:
                t.player_pass(p, pending)
                if not t.trick:
                    pending = None
                continue
            move = [CARD_ORDER[i] for i in a.cards]
            pending = (p + 1) % 4 if move == ["Dr"] else None
            t.play(p, move, ORDER[a.mahjong_wish] if a.mahjong_wish >= 0 else "")
            for s in range(4):
                if t.finish[s] and s not in finish:
                    finish.append(s)
            if len(finish) == 2 and finish[0] % 2 == finish[1] % 2:
                break

    total = sum(sum(v) for v in buckets.values())
    ndec = sum(len(v) for v in buckets.values())
    print(f"\n=== per-decision cost by legal-action count ({ndec} decisions) ===")
    print(f"{'n actions':<12}{'decisions':>11}{'% of all':>10}{'mean us':>10}"
          f"{'total s':>10}{'% of time':>11}")
    for key in ("1", "2-4", "5-9", "10-24", "25-99", "100+"):
        v = buckets.get(key)
        if not v:
            continue
        print(f"{key:<12}{len(v):>11}{100*len(v)/ndec:>9.1f}%{1e6*sum(v)/len(v):>10.1f}"
              f"{sum(v):>10.3f}{100*sum(v)/total:>10.1f}%")
    print(f"\nleading   {lead_n:6d} decisions ({100*lead_n/ndec:.0f}%)  "
          f"mean {1e6*lead_t/lead_n:7.1f} us  -> {100*lead_t/total:.0f}% of time")
    print(f"following {foll_n:6d} decisions ({100*foll_n/ndec:.0f}%)  "
          f"mean {1e6*foll_t/foll_n:7.1f} us  -> {100*foll_t/total:.0f}% of time")
    c = np.array(counts)
    print(f"\nlegal actions: mean {c.mean():.1f}  p50 {np.percentile(c,50):.0f}  "
          f"p90 {np.percentile(c,90):.0f}  p99 {np.percentile(c,99):.0f}  max {c.max()}")


if __name__ == "__main__":
    state_blocks(make_game(14), reps=1500)
    state_blocks(make_game(8), reps=1500)
    wish_blowup()
    decision_tail(200)
