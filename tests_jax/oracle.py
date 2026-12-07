"""Torch-free reference driver: ``env.round_generator`` transcribed.

``env.env`` imports torch, so the JAX tests drive the pure-Python engine
through this copy instead; ``test_oracle_matches_round_generator`` pins the
two against each other whenever torch is importable.
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field

import numpy as np

from tichubot.actions.enumerate import _CT_MAP, enumerate_legal_actions
from tichubot.data.preprocess import pre_round_tichu
from tichubot.game.cards import CARD_ORDER, CARD_TO_IDX, ORDER, RANK_TO_RI, card_rank
from tichubot.game.engine import Tichu, detect_combo, trick_top_rank
from tichubot_jax.game.driver import CARD_HASH, _np_mix32
from tichubot_jax.game.state import _GOLDEN, _MIX_A, _MIX_B
from tichubot_jax.tables import CARD_POINTS, GRAND_TICHU_BONUS, TICHU_BONUS

STEP_CAP = 600
U = np.uint32


def deal(seed: int) -> list[list[str]]:
    deck = CARD_ORDER[:]
    random.Random(seed).shuffle(deck)
    return [deck[i * 14:(i + 1) * 14] for i in range(4)]


# ------------------------------------------------- HashChooser, in numpy

class NpHashChooser:
    """``driver.HashChooser`` on one round at a time, on CanonicalActions."""

    def __init__(self, p_grand: float = 0.15, p_tichu: float = 0.1):
        self.t_grand = U(int(p_grand * 2**32))
        self.t_tichu = U(int(p_tichu * 2**32))

    @staticmethod
    def _base(seed, salt):
        with np.errstate(over="ignore"):
            return _np_mix32(U(seed) * _GOLDEN ^ U(salt))

    def grand(self, seed, seat) -> bool:
        with np.errstate(over="ignore"):
            return bool(_np_mix32(self._base(seed, 11) ^ (U(seat) * _MIX_A)) < self.t_grand)

    def schupf(self, seed, seat, hand: list[str]) -> list[str]:
        with np.errstate(over="ignore"):
            base = self._base(seed, 12) ^ (U(seat) * _MIX_B)
        idx = sorted(CARD_TO_IDX[c] for c in hand)
        h = [int(_np_mix32(base ^ CARD_HASH[i])) for i in idx]
        order = sorted(range(len(idx)), key=lambda j: (h[j], idx[j]))
        return [CARD_ORDER[idx[j]] for j in order[:3]]

    def tichu(self, seed, seat, plies) -> bool:
        with np.errstate(over="ignore"):
            h = _np_mix32(self._base(seed, 13) ^ (U(plies) * U(4) + U(seat)))
        return bool(h < self.t_tichu)

    def play(self, seed, plies, actions):
        with np.errstate(over="ignore"):
            base = self._base(seed, 14)
            b = _np_mix32(base ^ _np_mix32(U(plies) + U(0x1234)))
            best = None
            for a in actions:
                card_term = U(0)
                for i in a.cards:
                    card_term = card_term + CARD_HASH[i]
                wish_term = _np_mix32(U(a.mahjong_wish + 2) * _MIX_B)
                k1 = _np_mix32(b ^ card_term ^ wish_term)
                k2 = _np_mix32(k1 ^ (card_term * U(3)) ^ U(0x5BD1E995))
                key = (int(k1), int(k2))
                if best is None or key < best[0]:
                    best = (key, a)
        return best[1]


# ------------------------------------------------------------------ driver

@dataclass
class Played:
    seat: int
    cards: tuple[int, ...]
    wish: int
    count: int


@dataclass
class Round:
    seed: int
    tichu: Tichu
    finish_order: list[int]
    grand: list[int]
    schupf: list[list[str]]
    plays: list[Played] = field(default_factory=list)
    tichu_ply: list[int] = field(default_factory=lambda: [-1] * 4)
    decisions: list[dict] = field(default_factory=list)


def play_round(seed: int, chooser: NpHashChooser, *, snapshots: bool = False) -> Round:
    """One round, ``round_generator``'s rules, deterministic *chooser*.

    With *snapshots*, every decision point is deep-copied into ``decisions``
    as ``{"kind", "seat", "game", "actions"}``; grand decisions carry the
    eight-card game and ``full`` (the whole deal) for the critic.
    """
    hands = deal(seed)
    rec = Round(seed, None, [], [], [])
    snap = (lambda **kw: rec.decisions.append(kw)) if snapshots else (lambda **kw: None)

    gt = pre_round_tichu([h[:8] for h in hands], [0] * 4, [0] * 4)
    full = pre_round_tichu(hands, [0] * 4, [0] * 4)
    for p in range(4):
        snap(kind="grand", seat=p, game=copy.deepcopy(gt), full=copy.deepcopy(full))
        rec.grand.append(int(chooser.grand(seed, p)))

    t = pre_round_tichu(hands, rec.grand, [0] * 4)
    for p in range(4):
        snap(kind="schupf", seat=p, game=copy.deepcopy(t))
        rec.schupf.append(chooser.schupf(seed, p, t.cards[p]))
    t.schupfen([list(s) for s in rec.schupf])
    t.turn = next(p for p in range(4) if "Ma" in t.cards[p])
    t.trick_owner = 0

    finish_order: list[int] = []
    pending_dragon = None
    steps = 0
    plies = 0

    def collect(player):
        nonlocal pending_dragon
        had_trick = bool(t.trick)
        t.player_pass(player, pending_dragon)
        if had_trick and not t.trick:
            pending_dragon = None

    while len(finish_order) < 3 and steps < STEP_CAP:
        steps += 1
        player = t.turn
        if t.finish[player]:
            t.next_player(False, player)
            continue
        if (not t.grand_tichu_calls[player] and not t.tichu_calls[player]
                and not t.played_by[player]):
            snap(kind="tichu", seat=player, game=copy.deepcopy(t))
            if chooser.tichu(seed, player, plies):
                t.call_tichu(player)
                rec.tichu_ply[player] = plies
        if t.trick and player == t.trick_owner:
            collect(player)
            continue
        actions = enumerate_legal_actions(t, player)
        snap(kind="play", seat=player, game=copy.deepcopy(t), actions=actions)
        action = actions[0] if len(actions) == 1 else chooser.play(seed, plies, actions)
        rec.plays.append(Played(player, tuple(sorted(action.cards)), action.mahjong_wish,
                                len(actions)))
        plies += 1
        if action.combo_type == 0:
            collect(player)
            continue
        move = [CARD_ORDER[i] for i in action.cards]
        wish = ORDER[action.mahjong_wish] if action.mahjong_wish >= 0 else ""
        pending_dragon = (player + 1) % 4 if move == ["Dr"] else None
        t.play(player, move, wish)
        for seat in range(4):
            if t.finish[seat] and seat not in finish_order:
                finish_order.append(seat)
        if len(finish_order) == 2 and finish_order[0] % 2 == finish_order[1] % 2:
            break
    assert steps < STEP_CAP
    t.done()
    rec.tichu, rec.finish_order = t, finish_order
    return rec


# ------------------------------------------------------------------ scoring

def call_bonus(t: Tichu, seat: int, first_out) -> int:
    sign = 1 if seat == first_out else -1
    if t.grand_tichu_calls[seat]:
        return sign * GRAND_TICHU_BONUS
    if t.tichu_calls[seat]:
        return sign * TICHU_BONUS
    return 0


def score(t: Tichu, finish_order: list[int]) -> tuple[int, int]:
    """``simulate.score`` transcribed."""
    if len(finish_order) >= 2 and finish_order[0] % 2 == finish_order[1] % 2:
        team = [200, 0] if finish_order[0] % 2 == 0 else [0, 200]
    else:
        pts = [sum(CARD_POINTS.get(card_rank(c), 0) for c in pile) for pile in t.won_tricks]
        team = [pts[0] + pts[2], pts[1] + pts[3]]
    first_out = finish_order[0] if finish_order else None
    for seat in range(4):
        team[seat % 2] += call_bonus(t, seat, first_out)
    return team[0], team[1]


# ------------------------------------------------------- Tichu -> arrays

def cards_mask(cards) -> np.ndarray:
    mask = np.zeros(56, bool)
    for c in cards:
        mask[CARD_TO_IDX[c]] = True
    return mask


def trick_scalars(t: Tichu) -> tuple[int, int, int]:
    if not t.trick:
        return 0, 0, 0
    combo, _, length = detect_combo(t.trick[-1])
    return _CT_MAP[combo], trick_top_rank(t.trick), length


def batch_fields(games: list[Tichu]) -> dict[str, np.ndarray]:
    """The BatchState fields the encoders read, from reference games."""
    sc = [trick_scalars(g) for g in games]
    return {
        "hands": np.array([[cards_mask(g.cards[p]) for p in range(4)] for g in games]),
        "played": np.array([[cards_mask(g.played_by[p]) for p in range(4)] for g in games]),
        "trick_type": np.array([s[0] for s in sc], np.int32),
        "trick_rank": np.array([s[1] for s in sc], np.int32),
        "trick_len": np.array([s[2] for s in sc], np.int32),
        "trick_owner": np.array([g.trick_owner for g in games], np.int32),
        "wish": np.array([RANK_TO_RI[g.wish] if g.wish else -1 for g in games], np.int32),
        "grand_calls": np.array([[bool(c) for c in g.grand_tichu_calls] for g in games]),
        "tichu_calls": np.array([[bool(c) for c in g.tichu_calls] for g in games]),
        "schupfs": np.array([[[CARD_TO_IDX[c] if c else -1 for c in seat]
                              for seat in g.schupfs] for g in games], np.int32),
    }
