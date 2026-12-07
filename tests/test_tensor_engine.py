"""Differential test for the batched state machine.

The oracle is a replay: drive rounds through the reference ``round_generator``
with a random chooser, record *every* transition the Python ``Tichu`` makes, then
push all of those rounds through :class:`BatchState` in lockstep and compare
every field after every tick — not just the final score.  Rounds run to different
lengths, so at any tick some are stepping and some are sitting out, which is also
what proves the masking is a real no-op rather than an accident.

The recording hooks the engine's own methods instead of re-implementing the
driver loop here.  A test that reproduced the loop would be testing the copy.
"""
import os
import random
from collections import Counter

import numpy as np
import pytest
import torch

from tichubot.actions.enumerate import _CT_MAP
from tichubot.data.preprocess import pre_round_tichu
from tichubot.eval.simulate import score as ref_score
from tichubot.game.cards import CARD_ORDER, CARD_TO_IDX, RANK_TO_RI
from tichubot.game.engine import Tichu, detect_combo, trick_top_rank
from tichubot.game.tensor_engine import BatchState
from tichubot.env.env import round_generator

# Autouse: every wave below plays under torch_xla's dtype rules as well as
# this box's.  See :mod:`tests.xla_rules` -- it costs nothing and it is the
# only place the TPU-only promotion gaps are reachable from a CPU.
from tests.xla_rules import enforce_xla_dtype_rules  # noqa: F401

ROUNDS = int(os.environ.get("TICHU_ENGINE_ROUNDS", "8"))


# ------------------------------------------------------------------ recording

def cards_mask(cards) -> np.ndarray:
    mask = np.zeros(56, dtype=bool)
    for card in cards:
        mask[CARD_TO_IDX[card]] = True
    return mask


def snapshot(t: Tichu, dragon: int | None) -> dict:
    """Every field of the reference state, in the batched engine's terms."""
    if t.trick:
        combo, _, length = detect_combo(t.trick[-1])
        trick = (_CT_MAP[combo], trick_top_rank(t.trick), length)
    else:
        trick = (0, 0, 0)
    finished = [p for p in range(4) if t.finish[p]]
    return {
        "hands": np.stack([cards_mask(t.cards[p]) for p in range(4)]),
        "played": np.stack([cards_mask(t.played_by[p]) for p in range(4)]),
        "won": np.stack([cards_mask(t.won_tricks[p]) for p in range(4)]),
        "trick_cards": cards_mask([c for play in t.trick for c in play]),
        "trick_type": trick[0],
        "trick_rank": trick[1],
        "trick_len": trick[2],
        "trick_owner": t.trick_owner,
        "turn": t.turn,
        "pass_counter": t.pass_counter,
        "wish": RANK_TO_RI[t.wish] if t.wish else -1,
        "pending_dragon": -1 if dragon is None else dragon,
        "finish": np.array([bool(t.finish[p]) for p in range(4)]),
        "n_finished": len(finished),
    }


class Recorder:
    """Class-level hooks on ``Tichu``: every transition, with its arguments."""

    def __init__(self):
        self.log: list[tuple] = []
        self.depth = 0          # >0 while inside a transition we already record
        self.dragon: int | None = None

    def install(self, monkeypatch):
        rec = self
        orig = {name: getattr(Tichu, name)
                for name in ("play", "player_pass", "call_tichu", "next_player")}

        def play(self, player, move, wish=""):
            # The Dragon give-away lives in play_round rather than on the game
            # object: set by a Dragon lead, reset by every other play.
            rec.dragon = (player + 1) % 4 if list(move) == ["Dr"] else None
            rec.depth += 1
            try:
                orig["play"](self, player, move, wish)
            finally:
                rec.depth -= 1
            rec.log.append(("play", (list(move), wish), snapshot(self, rec.dragon)))

        def player_pass(self, player, dragon=None):
            had_trick = bool(self.trick)
            rec.depth += 1
            try:
                orig["player_pass"](self, player, dragon)
            finally:
                rec.depth -= 1
            if had_trick and not self.trick:
                rec.dragon = None      # collect() clears it once the trick lands
            rec.log.append(("player_pass", dragon, snapshot(self, rec.dragon)))

        def call_tichu(self, player):
            orig["call_tichu"](self, player)
            rec.log.append(("call_tichu", player, snapshot(self, rec.dragon)))

        def next_player(self, dog, player):
            orig["next_player"](self, dog, player)
            if rec.depth == 0:   # the driver stepping over a seat that is out
                rec.log.append(("skip", None, snapshot(self, rec.dragon)))

        monkeypatch.setattr(Tichu, "play", play)
        monkeypatch.setattr(Tichu, "player_pass", player_pass)
        monkeypatch.setattr(Tichu, "call_tichu", call_tichu)
        monkeypatch.setattr(Tichu, "next_player", next_player)


def record_round(seed: int, rec: Recorder, rng: random.Random) -> dict:
    """Play one round with a random chooser; return the transition log."""
    rec.log.clear()
    rec.dragon = None
    gen = round_generator(seed)
    schupf = None
    grand = []
    try:
        decision = next(gen)
        while True:
            if decision.kind == "grand":
                choice = rng.random() < 0.15
                grand.append(bool(choice))
            elif decision.kind == "schupf":
                hand = sorted(decision.tichu.cards[decision.seat], key=CARD_TO_IDX.__getitem__)
                choice = rng.sample(hand, 3)
                schupf = (schupf or []) + [choice]
            elif decision.kind == "tichu":
                choice = rng.random() < 0.1
            else:
                choice = rng.choice(decision.actions)
            decision = gen.send(choice)
    except StopIteration as stop:
        tichu, finish_order = stop.value

    return {
        "seed": seed,
        "grand": grand,
        "schupf": schupf,
        "log": list(rec.log),
        "tichu": tichu,
        "finish_order": finish_order,
    }


@pytest.fixture(scope="module")
def corpus(request):
    """Recorded rounds, plus the tensor replay driven from them."""
    rec = Recorder()
    monkeypatch = pytest.MonkeyPatch()
    request.addfinalizer(monkeypatch.undo)
    rec.install(monkeypatch)
    rng = random.Random(2024)
    rounds = [record_round(seed, rec, rng) for seed in range(ROUNDS)]
    monkeypatch.undo()
    return rounds


# --------------------------------------------------------------------- replay

FIELDS = ("hands", "played", "won", "trick_cards", "trick_type", "trick_rank",
          "trick_len", "trick_owner", "turn", "pass_counter", "wish",
          "pending_dragon", "finish", "n_finished")


def assert_matches(state: BatchState, expected: list[dict], where: str):
    """Every field of every round, against its own reference snapshot."""
    for name in FIELDS:
        got = getattr(state, name).cpu().numpy()
        want = np.stack([np.asarray(exp[name]) for exp in expected])
        if not np.array_equal(got, want):
            bad = int(np.flatnonzero((got != want).reshape(len(expected), -1).any(1))[0])
            raise AssertionError(
                f"{where}: field {name!r} diverged in round {bad}\n"
                f"  tensor:    {got[bad]}\n  reference: {want[bad]}")


def replay(rounds: list[dict], device="cpu"):
    """Drive the tensor engine from the recorded choices, checking every tick."""
    state = BatchState.deal([r["seed"] for r in rounds], device=device)
    n = len(rounds)

    # The opening: grand calls, the exchange, and the Mahjong taking the lead.
    state.call_grand(torch.tensor([r["grand"] for r in rounds], dtype=torch.bool))
    given = torch.tensor(
        [[[CARD_TO_IDX[c] for c in seat] for seat in r["schupf"]] for r in rounds],
        dtype=torch.int8)
    state.schupfen(given)
    state.start_play()

    expected = [_opening_snapshot(r) for r in rounds]
    assert_matches(state, expected, "after the exchange")

    # Every round's transitions, tick by tick; a round with nothing left to do is
    # simply left out of every mask, and must not move.

    ticks = max(len(r["log"]) for r in rounds)
    for tick in range(ticks):
        ops = [r["log"][tick][0] if tick < len(r["log"]) else None for r in rounds]

        def mask_of(kind):
            return torch.tensor([op == kind for op in ops], dtype=torch.bool)

        state.skip_seat(mask_of("skip"))
        state.call_tichu(mask_of("call_tichu"))

        play_mask = mask_of("play")
        if play_mask.any():
            cards = np.zeros((n, 56), dtype=bool)
            combo = np.zeros((3, n), dtype=np.int8)
            wish = np.full(n, -1, dtype=np.int8)
            for i, r in enumerate(rounds):
                if not play_mask[i]:
                    continue
                move, wished = r["log"][tick][1]
                cards[i] = cards_mask(move)
                kind, rank, length = detect_combo(move)
                combo[:, i] = (_CT_MAP[kind], rank, length)
                wish[i] = RANK_TO_RI[wished] if wished else -1
            state.play(
                torch.from_numpy(cards), torch.from_numpy(combo[0]),
                torch.from_numpy(combo[1]), torch.from_numpy(combo[2]),
                torch.from_numpy(wish), play_mask,
            )
        state.player_pass(mask_of("player_pass"))

        for i, r in enumerate(rounds):
            if tick < len(r["log"]):
                expected[i] = r["log"][tick][2]
        assert_matches(state, expected, f"tick {tick}")

    return state


def _opening_snapshot(r: dict) -> dict:
    """The reference position after the exchange, built the way the driver does.

    ``schupfen`` is a single call with no transition to hook, so the opening is
    checked by rebuilding it: deal the seed, exchange the recorded cards, hand
    the lead to the Mahjong.
    """
    deck = CARD_ORDER[:]
    random.Random(r["seed"]).shuffle(deck)
    t = pre_round_tichu([deck[p * 14: (p + 1) * 14] for p in range(4)],
                        r["grand"], [0, 0, 0, 0])
    t.schupfen([list(seat) for seat in r["schupf"]])
    t.turn = next(p for p in range(4) if "Ma" in t.cards[p])
    t.trick_owner = 0
    return snapshot(t, None)


@pytest.fixture(scope="module")
def replayed(corpus):
    return replay(corpus)


# ---------------------------------------------------------------------- tests

def test_deal_matches_the_reference():
    """Same seed, same four hands — the shuffle stays on the CPU for this."""
    state = BatchState.deal(range(8))
    for row, seed in enumerate(range(8)):
        deck = CARD_ORDER[:]
        random.Random(seed).shuffle(deck)
        for seat in range(4):
            want = cards_mask(deck[seat * 14: (seat + 1) * 14])
            assert np.array_equal(state.hands[row, seat].numpy(), want)
    assert state.hands.sum().item() == 8 * 56


def test_exchange_moves_three_cards_each_way():
    state = BatchState.deal([0, 1])
    before = state.hands.clone()
    given = torch.tensor(
        [[[int(c) for c in torch.nonzero(before[b, p])[:3, 0]] for p in range(4)]
         for b in range(2)], dtype=torch.int8)
    state.schupfen(given)
    assert state.hands.sum(dim=2).tolist() == [[14] * 4, [14] * 4]
    for b in range(2):
        for p in range(4):
            for j in range(3):
                card = int(given[b, p, j])
                assert not state.hands[b, p, card]
                assert state.hands[b, (p + j + 1) % 4, card]


def test_replay_matches_every_field_at_every_tick(replayed):
    """The oracle.  Everything below is a property of the same replay."""
    assert replayed.batch_size > 0


def test_replay_covers_the_awkward_rules(corpus):
    """A replay that never played a Dog proves nothing about the Dog."""
    seen = Counter()
    for r in corpus:
        for name, args, _ in r["log"]:
            if name != "play":
                continue
            move, wish = args
            seen["dog"] += move == ["Hu"]
            seen["dragon"] += move == ["Dr"]
            seen["phoenix"] += "Ph" in move
            seen["wish"] += bool(wish)
            seen["bomb"] += detect_combo(move)[0].value in (4, 6)
        seen["double_victory"] += (
            len(r["finish_order"]) == 2
            and r["finish_order"][0] % 2 == r["finish_order"][1] % 2)
    for rule in ("dog", "dragon", "phoenix", "wish", "bomb", "double_victory"):
        assert seen[rule] > 0, f"corpus never exercised {rule}: {seen}"


def test_done_and_score_match_the_reference(corpus, replayed):
    state = replayed.clone()
    state.done()
    for i, r in enumerate(corpus):
        ref = r["tichu"]           # already done() by the generator
        for seat in range(4):
            assert np.array_equal(
                state.won[i, seat].numpy(), cards_mask(ref.won_tricks[seat])), \
                f"round {i} seat {seat} won the wrong cards"
        assert not state.hands[i].any()

    points = state.score().numpy()
    for i, r in enumerate(corpus):
        assert tuple(points[i]) == ref_score(r["tichu"], r["finish_order"]), \
            f"round {i} scored differently"


def test_double_victory_is_read_off_the_finish_order(corpus, replayed):
    for i, r in enumerate(corpus):
        order = r["finish_order"]
        want = len(order) >= 2 and order[0] % 2 == order[1] % 2
        assert bool(replayed.double_victory()[i]) == want
        assert bool(replayed.is_over()[i])


def test_masked_operations_leave_other_rounds_alone():
    """The contract every transition is written to: no mask, no change."""
    state = BatchState.deal(range(6))
    state.start_play()
    before = state.clone()
    empty = torch.zeros(6, dtype=torch.bool)

    state.skip_seat(empty)
    state.call_tichu(empty)
    state.player_pass(empty)
    state.play(torch.zeros(6, 56, dtype=torch.bool), *[torch.zeros(6, dtype=torch.int8)] * 3,
               mask=empty)
    state.done(empty)
    for name in FIELDS:
        assert torch.equal(getattr(state, name), getattr(before, name)), name

    # One round only, and none of the others move with it.
    one = torch.zeros(6, dtype=torch.bool)
    one[3] = True
    state.skip_seat(one)
    moved = (state.turn != before.turn).nonzero().flatten().tolist()
    assert moved == [3]


def test_dog_hands_the_lead_to_the_partner():
    """Four effects in one branch: skip a seat, pass the lead, win no trick,
    and still leave the hand."""
    state = BatchState.deal([0])
    state.turn[0] = 1
    cards = torch.zeros(1, 56, dtype=torch.bool)
    cards[0, CARD_TO_IDX["Hu"]] = True
    state.hands[0, 1] = False
    state.hands[0, 1, CARD_TO_IDX["Hu"]] = True
    state.hands[0, 1, CARD_TO_IDX["G5"]] = True

    state.play(cards, *[torch.tensor([v], dtype=torch.int8) for v in (1, 0, 1)])
    assert int(state.turn[0]) == 3            # skipped seat 2
    assert int(state.trick_owner[0]) == 3     # the lead is the partner's
    assert int(state.trick_type[0]) == 0      # no trick to win
    assert not state.trick_cards[0].any()
    assert not state.hands[0, 1, CARD_TO_IDX["Hu"]]
    assert state.played[0, 1, CARD_TO_IDX["Hu"]]


def test_wish_is_cleared_by_the_play_that_makes_it():
    """The Mahjong wishing its own rank is satisfied on the spot."""
    state = BatchState.deal([0])
    holder = int(state.hands[0, :, CARD_TO_IDX["Ma"]].float().argmax())
    state.turn[0] = holder
    cards = torch.zeros(1, 56, dtype=torch.bool)
    cards[0, CARD_TO_IDX["Ma"]] = True

    ma = RANK_TO_RI["Ma"]
    state.play(cards, *[torch.tensor([v], dtype=torch.int8) for v in (1, ma, 1)],
               wish=torch.tensor([ma], dtype=torch.int8))
    assert int(state.wish[0]) == -1

    state2 = BatchState.deal([0])
    state2.turn[0] = holder
    king = RANK_TO_RI["K"]
    state2.play(cards, *[torch.tensor([v], dtype=torch.int8) for v in (1, ma, 1)],
                wish=torch.tensor([king], dtype=torch.int8))
    assert int(state2.wish[0]) == king


def test_phoenix_on_top_keeps_the_rank_underneath():
    """trick_rank stores the resolved rank, so a Phoenix does not read as 14."""
    state = BatchState.deal([0])
    king = torch.zeros(1, 56, dtype=torch.bool)
    king[0, CARD_TO_IDX["GK"]] = True
    state.hands[0, 0, CARD_TO_IDX["GK"]] = True
    state.play(king, *[torch.tensor([v], dtype=torch.int8)
                       for v in (1, RANK_TO_RI["K"], 1)])
    assert int(state.trick_rank[0]) == RANK_TO_RI["K"]

    phoenix = torch.zeros(1, 56, dtype=torch.bool)
    phoenix[0, CARD_TO_IDX["Ph"]] = True
    state.hands[0, int(state.turn[0]), CARD_TO_IDX["Ph"]] = True
    state.play(phoenix, *[torch.tensor([v], dtype=torch.int8) for v in (1, 14, 1)])
    assert int(state.trick_rank[0]) == RANK_TO_RI["K"]

    # Leading it instead: just above the Mahjong, so any normal card beats it.
    fresh = BatchState.deal([0])
    fresh.hands[0, 0, CARD_TO_IDX["Ph"]] = True
    fresh.play(phoenix, *[torch.tensor([v], dtype=torch.int8) for v in (1, 14, 1)])
    assert int(fresh.trick_rank[0]) == RANK_TO_RI["Ma"]
