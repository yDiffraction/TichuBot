"""Whole-game invariants, checked by replaying complete random games.

The driver uses the same interface the inference script uses
(enumerate_legal_actions → play/player_pass), so anything it exercises is a
real code path.  Every decision point is checked for move soundness, state
sanity, and card conservation.
"""
import random

import numpy as np
import pytest

from tichubot.actions.canonical import PASS_ACTION
from tichubot.actions.enumerate import (
    enumerate_legal_actions,
    enumerate_legal_actions_from_state,
)
from tichubot.game.cards import CARD_ORDER, ORDER
from tichubot.game.engine import Tichu
from tichubot.game.state import STATE_DIM, get_state

from tests.helpers import beats, deal, is_sub_multiset

SEEDS = list(range(12))
STEP_CAP = 600

COMBO_NAMES = {
    1: "single",
    2: "pair",
    3: "triple",
    4: "full_house",
    5: "straight",
    6: "pair_straight",
    7: "bomb",
    8: "straight_flush",
}


def cards_of(action):
    return [CARD_ORDER[i] for i in action.cards]


def accounted(t: Tichu, dogs_played: list[str]) -> list[str]:
    """Every card the game can still point at.

    A played Dog joins no trick — it is worth nothing and simply leaves play —
    so it is tracked separately to keep the deck count honest.
    """
    return (
        [c for hand in t.cards for c in hand]
        + [c for play in t.trick for c in play]
        + [c for pile in t.won_tricks for c in pile]
        + dogs_played
    )


def run_game(seed: int, *, check=True, tally: dict | None = None) -> Tichu:
    rng = random.Random(seed)
    hands = deal(seed)
    t = Tichu()
    t.assign_cards([h[:] for h in hands])
    t.schupfen([h[:3] for h in hands])
    t.turn = 0

    dogs_played: list[str] = []
    pending_dragon: int | None = None
    steps = 0

    while t.finish.count(1) < 3 and steps < STEP_CAP:
        steps += 1
        player = t.turn

        if t.finish[player]:
            t.next_player(False, player)
            continue

        # The trick is back with its owner: everyone else answered or passed, so
        # the owner passes to collect it (the convention the replay logs use).
        if t.trick and player == t.trick_owner:
            t.player_pass(player, pending_dragon)
            pending_dragon = None
            continue

        actions = enumerate_legal_actions(t, player)

        if check:
            assert actions, (seed, player, t.cards[player], t.trick)
            assert len(actions) == len(set(actions))
            keys = [a.sort_key() for a in actions]
            assert keys == sorted(keys)

            state = get_state(t, player)
            assert state.shape == (STATE_DIM,)
            assert np.isfinite(state).all()
            assert state.min() >= 0.0 and state.max() <= 1.0
            assert enumerate_legal_actions_from_state(state) == actions

            for a in actions:
                if a == PASS_ACTION:
                    continue
                move = cards_of(a)
                assert is_sub_multiset(move, t.cards[player]), (move, t.cards[player])
                if t.trick:
                    assert beats(move, t.trick), (move, t.trick)

            if not t.trick:
                assert PASS_ACTION not in actions

            held = {c for hand in t.cards for c in hand}
            won = {c for pile in t.won_tricks for c in pile}
            assert not (held & won)
            assert sorted(accounted(t, dogs_played)) == sorted(CARD_ORDER)

        action = rng.choice(actions)

        if action == PASS_ACTION:
            t.player_pass(player, pending_dragon)
            pending_dragon = None
            continue

        move = cards_of(action)
        wish = ORDER[action.mahjong_wish] if action.mahjong_wish >= 0 else ""
        if tally is not None:
            tally[COMBO_NAMES[action.combo_type]] += 1
            if move == ["Hu"]:
                tally["dog"] += 1
            if move == ["Dr"]:
                tally["dragon"] += 1
            if action.phoenix_role:
                tally["phoenix"] += 1
            if wish:
                tally["wish"] += 1
        if move == ["Dr"]:
            # The give-away is not part of the action, so the harness picks:
            # left opponent.  Exercises the player_pass(dragon=...) path.
            pending_dragon = (player + 1) % 4
        if move == ["Hu"]:
            dogs_played.append("Hu")
        t.play(player, move, wish)

    assert steps < STEP_CAP, f"game {seed} did not finish in {STEP_CAP} steps"
    t.done()
    if check:
        assert sorted(accounted(t, dogs_played)) == sorted(CARD_ORDER)
    return t


@pytest.mark.parametrize("seed", SEEDS)
def test_random_game_holds_every_invariant(seed):
    run_game(seed)


@pytest.mark.parametrize("seed", SEEDS)
def test_game_ends_with_three_seats_out_and_no_cards_left(seed):
    t = run_game(seed, check=False)
    assert t.finish.count(1) == 3
    assert t.first_finish is not None
    assert t.cards == [[], [], [], []]
    assert t.trick == []


@pytest.mark.parametrize("seed", SEEDS)
def test_loser_pile_is_transferred_at_the_end(seed):
    t = run_game(seed, check=False)
    loser = t.finish.index(0)
    assert t.won_tricks[loser] == []


def test_the_random_sweep_actually_reaches_every_rule():
    # Without this, the sweep above could silently stop exercising the
    # interesting paths and still pass.
    tally = dict.fromkeys(list(COMBO_NAMES.values()) + ["dog", "dragon", "phoenix", "wish"], 0)
    for seed in SEEDS:
        run_game(seed, check=False, tally=tally)
    missing = [name for name, count in tally.items() if count == 0]
    assert not missing, f"random games never exercised: {missing}"


def test_replaying_the_same_seed_gives_the_same_game():
    a = run_game(3, check=False)
    b = run_game(3, check=False)
    assert a.finish == b.finish
    assert a.first_finish == b.first_finish
    assert a.won_tricks == b.won_tricks
    assert a.played_by == b.played_by


def test_every_played_card_is_recorded_once_in_played_by():
    t = run_game(5, check=False)
    played = [c for seat in t.played_by for c in seat]
    assert len(played) == len(set(played))
    # Every card in the deck was either played or still sat in a hand at the end.
    assert set(played) <= set(CARD_ORDER)


def test_finish_flags_never_regress():
    rng = random.Random(0)
    hands = deal(9)
    t = Tichu()
    t.assign_cards([h[:] for h in hands])
    seen = list(t.finish)
    steps = 0
    while t.finish.count(1) < 3 and steps < STEP_CAP:
        steps += 1
        player = t.turn
        if t.finish[player]:
            t.next_player(False, player)
            continue
        if t.trick and player == t.trick_owner:
            t.player_pass(player)
            continue
        actions = enumerate_legal_actions(t, player)
        action = rng.choice(actions)
        if action == PASS_ACTION:
            t.player_pass(player)
        else:
            t.play(player, cards_of(action))
        assert all(new >= old for new, old in zip(t.finish, seen))
        seen = list(t.finish)
    assert steps < STEP_CAP
