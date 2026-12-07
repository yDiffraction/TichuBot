"""Tests for the forced-move short-circuit in ``simulate.model_actor``.

When a seat has exactly one legal action there is nothing to choose, so the
actor skips the state vector, the candidate matrix and the forward pass and
returns it directly.  About two thirds of decisions in a played-out round are
forced, so this is most of the model calls in a self-play run.

The optimisation is only sound if it is *invisible*: the sequence of actions a
round produces has to be byte-identical to what the un-short-circuited actor
would have picked.  ``_reference_model_actor`` is that un-short-circuited actor,
kept here as the oracle.

The second half covers the round driver's three non-play phases — the grand
tichu, the exchange and the tichu call — which ``play_round`` runs around the
play actor.
"""
import numpy as np
import pytest
import torch

from tichubot.actions.canonical import PASS_ACTION
from tichubot.actions.encode import canonical_to_vector
from tichubot.actions.enumerate import enumerate_legal_actions
from tichubot.data.schema import ACTION_DIM
from tichubot.eval.rule_actor import rule_actor, rule_schupf
from tichubot.eval.simulate import Agent, model_actor, play_round, score
from tichubot.game.cards import CARD_ORDER
from tichubot.game.state import STATE_DIM, get_state
from tichubot.rl.models.action_scoring import ScorerStack
from tichubot.rl.models.model_type import ModelType, Shape

from tests.helpers import deal, make_game


class CountingScorer(ScorerStack):
    """A real ScorerStack that records how often it was asked to score."""

    def __init__(self):
        torch.manual_seed(0)
        super().__init__(ModelType(Shape.SCORER_TINY))
        self.calls = 0
        self.rows = 0

    def forward(self, state_feats, cand_feats, seg=None):
        self.calls += 1
        self.rows += cand_feats.shape[0]
        return super().forward(state_feats, cand_feats, seg)


def _reference_model_actor(model):
    """model_actor as it was before the short-circuit: always encodes, always scores."""
    model.eval()
    dev = next(model.parameters()).device

    def act(tichu, player):
        actions = enumerate_legal_actions(tichu, player)
        state = torch.from_numpy(get_state(tichu, player)).to(dev)
        cand = torch.from_numpy(
            np.stack([canonical_to_vector(a) for a in actions])
        ).to(dev)
        with torch.no_grad():
            logits = model(state, cand)
        return actions[int(logits.argmax())]

    return act


@pytest.fixture
def model():
    return CountingScorer()


# ------------------------------------------------------------- forced moves

def test_forced_pass_is_returned_without_scoring(model):
    """Nothing beats the Dragon, so pass is the only legal action."""
    t = make_game([["G2"], ["G6"], ["G7"], ["G8"]], trick=[["Dr"]], trick_owner=1)
    assert enumerate_legal_actions(t, 0) == [PASS_ACTION]

    action = model_actor(model)(t, 0)

    assert action == PASS_ACTION
    assert model.calls == 0


def test_forced_play_is_returned_without_scoring(model):
    """A single card in hand while leading is also a forced move, and not a pass."""
    t = make_game([["G5"], ["G6"], ["G7"], ["G8"]])
    assert len(enumerate_legal_actions(t, 0)) == 1

    action = model_actor(model)(t, 0)

    assert [CARD_ORDER[i] for i in action.cards] == ["G5"]
    assert action.combo_type != 0
    assert model.calls == 0


def test_forced_move_does_not_even_build_the_state_vector(model, monkeypatch):
    """The skip has to cover the encoding, not just the forward pass.

    get_state is ~44% of environment time; skipping only the model call would
    leave the expensive half in place.  Detonating get_state proves it is gone.
    """
    import tichubot.eval.simulate as simulate

    def boom(*_args, **_kwargs):
        raise AssertionError("get_state was called for a forced move")

    monkeypatch.setattr(simulate, "get_state", boom)
    monkeypatch.setattr(simulate, "canonical_to_vector", boom)

    t = make_game([["G2"], ["G6"], ["G7"], ["G8"]], trick=[["Dr"]], trick_owner=1)
    assert model_actor(model)(t, 0) == PASS_ACTION


# ----------------------------------------------------------- unforced moves

def test_unforced_move_still_scores_every_candidate(model):
    t = make_game([["G5", "GK"], ["G6"], ["G7"], ["G8"]])
    actions = enumerate_legal_actions(t, 0)
    assert len(actions) == 2

    model_actor(model)(t, 0)

    assert model.calls == 1
    assert model.rows == 2


def test_unforced_choice_is_the_argmax_over_the_candidates(model):
    t = make_game([["G5", "GK", "SA", "G7", "S7"], ["G6"], ["G7"], ["G8"]])
    actions = enumerate_legal_actions(t, 0)
    assert len(actions) > 2

    chosen = model_actor(model)(t, 0)

    # Recompute the scores by hand and check the actor picked the top one.
    state = torch.from_numpy(get_state(t, 0))
    cand = torch.from_numpy(np.stack([canonical_to_vector(a) for a in actions]))
    with torch.no_grad():
        logits = model(state, cand)
    assert chosen == actions[int(logits.argmax())]


# --------------------------------------------------------- round equivalence

@pytest.mark.parametrize("seed", range(12))
def test_short_circuit_changes_no_action_in_a_full_round(seed):
    """The strong test: identical play, seat for seat, over whole rounds."""
    def run(actor_factory):
        m = CountingScorer()
        picks = []

        def recording(inner):
            def act(tichu, player):
                a = inner(tichu, player)
                picks.append((player, a))
                return a
            return act

        actor = recording(actor_factory(m))
        tichu, finish_order, stats = play_round([actor] * 4, seed)
        return picks, finish_order, score(tichu, finish_order), m.calls, tichu.won_tricks

    fast_picks, fast_finish, fast_score, fast_calls, fast_tricks = run(model_actor)
    ref_picks, ref_finish, ref_score, ref_calls, ref_tricks = run(_reference_model_actor)

    assert fast_picks == ref_picks
    assert fast_finish == ref_finish
    assert fast_score == ref_score
    assert fast_tricks == ref_tricks
    assert fast_calls < ref_calls
    assert ref_calls == len(ref_picks)


def test_short_circuit_removes_most_of_the_model_calls():
    """Quantifies the win the optimisation exists for, over 25 rounds."""
    fast_model, ref_model = CountingScorer(), CountingScorer()
    fast_actor, ref_actor = model_actor(fast_model), _reference_model_actor(ref_model)

    decisions = 0
    for seed in range(25):
        play_round([fast_actor] * 4, seed)
        _, _, stats = play_round([ref_actor] * 4, seed)
        decisions += sum(s["plays"] + s["passes"] for s in stats)

    assert ref_model.calls == decisions
    saved = 1 - fast_model.calls / ref_model.calls
    assert saved > 0.15, f"only {saved:.0%} of model calls skipped"
    # Candidate rows fall too, but far less: forced decisions are 1-row batches.
    assert fast_model.rows < ref_model.rows


def test_a_forced_decision_actually_occurs_in_a_played_round():
    """Guard against the equivalence tests passing vacuously."""
    model = CountingScorer()
    _, _, stats = play_round([model_actor(model)] * 4, 0)
    decisions = sum(s["plays"] + s["passes"] for s in stats)
    assert decisions > model.calls > 0


# ------------------------------------------------------------------- schupfing

def _hands_after_exchange(seed: int, schupfs: list[list[str]]) -> list[list[str]]:
    """Replay the exchange onto the deal, to check it from outside play_round."""
    hands = [list(h) for h in deal(seed)]
    for giver, given in enumerate(schupfs):
        for offset, card in enumerate(given):
            hands[giver].remove(card)
            hands[(giver + offset + 1) % 4].append(card)
    return hands


@pytest.mark.parametrize("seed", range(8))
def test_every_seat_schupfs_three_distinct_cards_it_held(seed):
    tichu, _, _ = play_round([rule_actor] * 4, seed)
    dealt = deal(seed)
    for seat, given in enumerate(tichu.schupfs):
        assert len(given) == 3 and len(set(given)) == 3, given
        assert set(given) <= set(dealt[seat])


@pytest.mark.parametrize("seed", range(8))
def test_the_exchange_leaves_four_hands_of_fourteen(seed):
    tichu, _, _ = play_round([rule_actor] * 4, seed)
    hands = _hands_after_exchange(seed, tichu.schupfs)
    assert [len(h) for h in hands] == [14, 14, 14, 14]
    assert sorted(c for h in hands for c in h) == sorted(CARD_ORDER)


@pytest.mark.parametrize("seed", range(8))
def test_the_mahjong_holder_leads(seed):
    """Whoever holds the Mahjong *after* the exchange takes the first turn."""
    first_to_act = []

    def recording(tichu, player):
        if not first_to_act:
            first_to_act.append(player)
        return rule_actor(tichu, player)

    tichu, _, _ = play_round([recording] * 4, seed)
    hands = _hands_after_exchange(seed, tichu.schupfs)
    assert first_to_act == [next(p for p in range(4) if "Ma" in hands[p])]


def test_rule_schupf_sheds_the_low_cards_not_the_specials():
    """CARD_TO_IDX sorts the specials first; the baseline must not follow it."""
    hand = ["Ph", "Dr", "Ma", "Hu", "G3", "S8", "RA", "SK"]
    given = rule_schupf(make_game([hand]), 0)
    assert given == ["Hu", "Ma", "G3"]
    assert "Ph" not in given and "Dr" not in given


# ------------------------------------------------------------ announcements

def test_score_adds_the_announcement_bonuses():
    tichu, finish_order, _ = play_round([rule_actor] * 4, 0)
    base = score(tichu, finish_order)
    winner = finish_order[0]
    loser = next(p for p in range(4) if p % 2 != winner % 2)

    tichu.tichu_calls[winner] = 1
    made = score(tichu, finish_order)
    assert made[winner % 2] == base[winner % 2] + 100
    assert made[1 - winner % 2] == base[1 - winner % 2]

    tichu.tichu_calls[winner] = 0
    tichu.tichu_calls[loser] = 1
    assert score(tichu, finish_order)[loser % 2] == base[loser % 2] - 100

    # A grand tichu supersedes the small one rather than stacking with it.
    tichu.grand_tichu_calls[loser] = 1
    assert score(tichu, finish_order)[loser % 2] == base[loser % 2] - 200


@pytest.mark.parametrize("seed", range(4))
def test_an_always_calling_agent_calls_once_per_seat(seed):
    """Every seat gets at least one turn before it plays, so all four announce."""
    always = Agent(play=rule_actor, tichu=lambda tichu, player: True)
    tichu, finish_order, stats = play_round([always] * 4, seed)

    assert [s["tichu_call"] for s in stats] == [1, 1, 1, 1]
    assert list(tichu.tichu_calls) == [1, 1, 1, 1]
    assert sum(s["tichu_made"] for s in stats) == 1
    assert stats[finish_order[0]]["tichu_made"] == 1
    # One made call and three missed ones, from both teams' points of view.
    assert sum(s["call_points"] for s in stats) == 100 - 3 * 100


def test_the_baselines_announce_nothing():
    _, _, stats = play_round([rule_actor] * 4, 0)
    assert sum(s["tichu_call"] + s["grand_call"] + s["call_points"] for s in stats) == 0
