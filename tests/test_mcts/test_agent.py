"""The search wired into ``simulate`` as a side.

Two things have to hold for a duel to mean anything.  The **log has to reach
the actor** -- it is the one thing a searching policy needs that the ordinary
signature does not carry, and it travels through a hook that must stay inert
for every side that did not ask for it.  And the **move has to come back as
the round's own action**, because the search decodes off the tensor move table
while the round enumerates in Python, and the two name the same combination
with different copies of the same ranks.
"""
from dataclasses import replace

import pytest

from tichubot.actions.enumerate import enumerate_legal_actions
from tichubot.env import env
from tichubot.eval import simulate
from tichubot.mcts.agent import (
    MctsActor,
    SearchConfig,
    _match,
    mcts_agent,
)
from tichubot.mcts.log import unseen_count
from tests.test_mcts.common import ROUNDS, SAMPLES, small_heads

# One tree per hypothesis and one wave of simulations: enough for the search to
# have run, small enough that a whole duel is a few seconds.  The gate is open
# (56 is every turn) so that a test which wants a search gets one wherever in
# the round it looks; GATED is the shipped default, tested on its own below.
TINY = SearchConfig(unseen_below=56, samples=SAMPLES, keep=4, simulations=4,
                    sims_per_wave=4)
GATED = replace(TINY, unseen_below=24)


def a_decision(heads, seat: int = 0, seed: int = 0):
    """The first play decision *seat* is asked in a logged round.

    Handed back live and unanswered, which is only safe because the caller
    uses it at once: a ``Decision`` holds the running game, so a kept one
    describes a position the round has since moved past.
    """
    policy = env.PolicyActor(heads, record=False, greedy=True)
    gen = env.round_generator(seed, log=[])
    decision = next(gen)
    while decision.kind != "play" or decision.seat != seat:
        decision = gen.send(policy.act(decision.kind, [decision], [0])[0])
    return decision


def search_a_round(actor, heads, seat: int = 0, seed: int = 0, limit: int = 2):
    """Play a round, answering *seat*'s first *limit* plays with *actor*.

    Answered as they come, which is how ``duel`` uses an actor and the only
    way one can be used -- see :func:`a_decision`.  Yields ``(offered,
    picked)`` per searched decision.
    """
    policy = env.PolicyActor(heads, record=False, greedy=True)
    picks = []
    gen = env.round_generator(seed, log=[])
    decision = next(gen)
    while True:
        searching = (decision.kind == "play" and decision.seat == seat
                     and len(picks) < limit)
        if searching:
            choice = actor.decide(decision)
            picks.append((decision.actions, choice))
        else:
            choice = policy.act(decision.kind, [decision], [0])[0]
        try:
            decision = gen.send(choice)
        except StopIteration:
            return picks


def gated_round(actor, heads, seat: int = 0, seed: int = 0):
    """Every play decision of *seat*, with the pool size and what came of it.

    Answered by *actor* as they come, exactly as :func:`search_a_round` does;
    what it adds is the count the gate reads and whether a search happened,
    which is the only way to see the implication from outside.
    """
    policy = env.PolicyActor(heads, record=False, greedy=True)
    out = []
    gen = env.round_generator(seed, log=[])
    decision = next(gen)
    while True:
        if decision.kind == "play" and decision.seat == seat:
            unseen = unseen_count(decision.tichu, seat)
            before = actor.searches
            offered, choice = decision.actions, actor.decide(decision)
            out.append((offered, choice, unseen, actor.searches > before))
        else:
            choice = policy.act(decision.kind, [decision], [0])[0]
        try:
            decision = gen.send(choice)
        except StopIteration:
            return out


# ------------------------------------------------------------------ the hook

def test_a_decision_carries_the_log_it_was_given_and_nothing_else():
    """``Decision.log`` is the generator's own list, or None when there is none."""
    heads = small_heads()
    actor = env.PolicyActor(heads, record=False, greedy=True)

    log = []
    gen = env.round_generator(0, log=log)
    decision = next(gen)
    assert decision.log is log, "the decision does not see the round's log"
    seen = 0
    while seen < 20:
        assert decision.log is log
        seen += 1
        try:
            decision = gen.send(actor.act(decision.kind, [decision], [0])[0])
        except StopIteration:
            break

    plain = next(env.round_generator(0))
    assert plain.log is None, "a round with no log hook handed one out anyway"


def test_duel_keeps_a_log_only_when_a_side_asks_for_one():
    """The flag, not the policy, is what turns the hook on.

    A match of ordinary policies must not start paying for a ply history, and
    a match with a searching side must not be handed decisions without one --
    so this looks at what ``_play_rounds`` actually built.
    """
    heads = small_heads()
    plain = simulate.model_actor(heads.play, probe=False)

    seen = []

    def watcher(decisions):
        seen.append(decisions[0].log)
        return [d.actions[0] for d in decisions]

    watcher.batch = watcher

    def run(wants_log: bool):
        seen.clear()
        watcher.wants_log = wants_log
        sides = {True: simulate._side_policies(simulate.Agent(play=watcher)),
                 False: simulate._side_policies(simulate.Agent(play=plain))}
        for _ in simulate._play_rounds(sides, [(0, (0, 2))], 1):
            pass
        assert seen, "the watcher was never asked for a play"

    run(False)
    assert all(log is None for log in seen)
    run(True)
    assert all(isinstance(log, list) and log for log in seen)


# ---------------------------------------------------------------- the actor

def test_the_actor_answers_with_one_of_the_round_s_own_actions():
    """Not merely an equal move: the identical object the driver offered.

    The round goes on to assert that what it was handed is something it
    enumerated, and the search's own ``CanonicalAction`` is decoded from a
    different table -- so the mapping back is load-bearing.
    """
    heads = small_heads()
    actor = MctsActor(heads, TINY)
    picks = search_a_round(actor, heads, seat=0, limit=3)
    assert picks, "no seat-0 play decision to search"
    for offered, picked in picks:
        assert any(picked is a for a in offered)
    assert actor.searches == len(picks)
    assert actor.seconds > 0


def test_a_forced_turn_is_not_searched():
    """One legal move is not a decision, and a search of it is pure cost."""
    heads = small_heads()
    actor = MctsActor(heads, TINY)
    decision = a_decision(heads)
    only = decision.actions[:1]
    decision.actions = only
    assert actor.decide(decision) is only[0]
    assert actor.searches == 0


def test_an_actor_with_no_log_says_so():
    heads = small_heads()
    actor = MctsActor(heads, TINY)
    decision = a_decision(heads)
    decision.log = None
    with pytest.raises(ValueError, match="ply history"):
        actor.decide(decision)
    with pytest.raises(TypeError, match="ply history"):
        actor(decision.tichu, decision.seat)


def test_the_summary_counts_what_it_did():
    heads = small_heads()
    actor = MctsActor(heads, TINY)
    search_a_round(actor, heads, seat=0, limit=2)
    out = actor.summary()
    assert out["searches"] >= 1
    assert out["turns"] == actor.asked
    assert out["active_frac"] == 1.0, "the gate was open; every turn is a search"
    assert out["simulations"] >= out["searches"] * TINY.simulations
    assert 0.0 <= out["changed_frac"] <= 1.0
    assert 0.0 <= out["fallback_frac"] <= 1.0


def test_the_gate_searches_late_and_only_late():
    """``unseen_below`` decides turn by turn, and the count is the pool.

    The round opens with 42 cards unseen and the gate shuts the search out
    until the other three hands are down to 23 between them, so what this
    checks is the implication both ways -- no early turn searched, no late
    turn skipped -- and that the share it reports is what happened.
    """
    heads = small_heads()
    actor = MctsActor(heads, GATED)
    seen = []
    for seed in range(ROUNDS):
        for offered, picked, unseen, searched in gated_round(actor, heads,
                                                             seed=seed):
            assert any(picked is a for a in offered)
            assert searched == (unseen < GATED.unseen_below), (
                f"{unseen} cards unseen and searched={searched}")
            seen.append((unseen, searched))
    assert seen, "no play decision at all"
    assert any(not s for _, s in seen), "the gate never held anything back"
    assert any(s for _, s in seen), "the gate never let anything through"
    out = actor.summary()
    assert out["turns"] == len(seen)
    assert out["searches"] == sum(s for _, s in seen)
    assert out["active_frac"] == pytest.approx(out["searches"] / out["turns"])


def test_the_gate_can_be_shut_entirely():
    """0 never searches, which is the policy with a slower import."""
    heads = small_heads()
    actor = MctsActor(heads, replace(TINY, unseen_below=0))
    picks = search_a_round(actor, heads, seat=0, limit=3)
    assert picks
    assert actor.asked == len(picks)
    assert actor.searches == 0
    assert actor.summary()["active_frac"] == 0.0


def test_the_confidence_gate_holds_a_sure_policy_back():
    """``top_prob_below`` gates on the prior, independently of the pool.

    0.0 is "never unsure enough", so with the card gate wide open the actor
    still only ever plays the policy -- and says so as confident_frac.
    """
    heads = small_heads()
    actor = MctsActor(heads, replace(TINY, top_prob_below=0.0))
    picks = search_a_round(actor, heads, seat=0, limit=3)
    assert picks
    for offered, picked in picks:
        assert any(picked is a for a in offered)
    assert actor.searches == 0
    out = actor.summary()
    assert out["active_frac"] == 0.0
    assert out["confident_frac"] == 1.0


def test_matching_is_by_combination_not_by_card_copy():
    """Two ways of naming one move are one move; two moves are not.

    ``_match`` is what keeps a decoded template usable by the Python engine,
    and the case it exists for is a pair whose two copies differ.
    """
    heads = small_heads()
    decision = a_decision(heads)
    actions = enumerate_legal_actions(decision.tichu, decision.seat)
    for action in actions:
        assert _match(action, actions) is action
    other = next((a for a in actions if a is not actions[0]), None)
    if other is not None:
        with pytest.raises(RuntimeError, match="does not offer"):
            _match(other, [actions[0]])


# ----------------------------------------------------------------- the duel

def test_a_whole_duel_runs_with_a_searching_side():
    """The point of all of it: a match, played, scored, reported.

    One deal from both sides, which is two rounds and every seat asked several
    times -- enough that the actor has been used from both seatings and that
    anything the driver refuses to accept has had its chance to say so.  Run
    with the shipped gate rather than an open one, because that is the thing
    a real match will run.
    """
    heads = small_heads()
    a = mcts_agent(heads, GATED)
    b = simulate.Agent(play=simulate.model_actor(heads.play, probe=False))
    result = simulate.duel(a, b, n_games=1, seed=0,
                           labels=("mcts", "policy"), parallel=2)
    assert result["rounds"] == 2
    assert result["wins"] + result["losses"] + result["ties"] == 2
    out = a.play.summary()
    assert 0 < out["searches"] <= out["turns"]
    assert out["active_frac"] == pytest.approx(out["searches"] / out["turns"])
    assert simulate.report(result)


def test_the_prefix_resolves_to_the_run_behind_it():
    """``mcts:ppo`` is ppo's aux heads and ppo's label, with a search on top."""
    assert simulate.base_spec("mcts:ppo_400") == "ppo_400"
    assert simulate.base_spec("ppo_400") == "ppo_400"
    assert simulate.aux_specs("mcts:rule") == simulate.aux_specs("rule")
