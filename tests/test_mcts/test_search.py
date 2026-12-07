"""The search, and the seam it sits in.

Two claims are load-bearing and both are checked against the driver itself
rather than against an expectation written here.

``run_from`` is the same driver: started on the position the opening leaves
behind, it has to reproduce what ``run`` does with the same seeds and the same
greedy heads -- and started on a real mid-round position under the deal that
round was really played with, it has to reproduce the rest of *that* round.

``chooser=`` is inert unless used: a chooser that hands back what the actor
would have answered has to leave the wave exactly as it was.

On top of those, the search's own arithmetic: the root offers the observer its
real legal moves, the visits add up to the simulations that were run, and the
same seed gives the same table twice.
"""
import pytest
import torch

from tichubot.actions.enumerate import enumerate_legal_actions
from tichubot.env import env
from tichubot.game.cards import CARD_TO_IDX
from tichubot.env import tensor_env as te
from tichubot.eval.simulate import score as ref_score
from tichubot.mcts.belief import action_key, believe, top_k, weigh
from tichubot.mcts.determinize import hands_of, sample_hands
from tichubot.mcts.search import Search, search
from tichubot.rl.models.model_type import TINY_BUNDLE
from tests.test_mcts.common import positions, small_heads

SEEDS = list(range(6))


def opened(driver, seeds):
    """The state a wave is in once the grand tichu and the exchange are done."""
    dealt = te.deal_hands(seeds)
    arena = te._Arena(len(seeds), driver.k, driver.device, driver.n_sides)
    arena.reset(torch.from_numpy(te.hand_masks(dealt)), 0)
    driver._member, driver._member_rows = driver._assignment(
        None, len(seeds), len(seeds))
    driver._opening(arena.state,
                    torch.from_numpy(te.hand_masks(dealt[:, :, :8])),
                    torch.arange(len(seeds)), None, 0)
    return arena.state


def test_run_from_is_the_same_driver_as_run():
    """The differential the whole search rests on.

    Cut the deal and the opening off a wave and hand the rest to
    ``run_from``: same finish order, same score, card for card.
    """
    heads = small_heads()
    actor = te.HeadActor(heads, greedy=True)
    whole = te.TensorDriver(actor, record=False).run(SEEDS)

    resumed = te.TensorDriver(actor, record=False)
    wave = resumed.run_from(opened(resumed, SEEDS))
    assert torch.equal(whole.finish_order(), wave.finish_order())
    assert torch.equal(whole.score(), wave.score())


def test_a_chooser_that_defers_changes_nothing():
    """The seam is inert unless something uses it."""
    heads = small_heads()
    actor = te.HeadActor(heads, greedy=True)
    plain = te.TensorDriver(actor, record=False)
    plain_wave = plain.run_from(opened(plain, SEEDS))

    seen = []

    def defer(ctx):
        seen.append(int(ctx.counts.numel()))
        return ctx.ask()

    hooked = te.TensorDriver(actor, record=False, chooser=defer)
    hooked_wave = hooked.run_from(opened(hooked, SEEDS))
    assert seen, "the chooser was never called"
    assert torch.equal(plain_wave.score(), hooked_wave.score())
    assert torch.equal(plain_wave.finish_order(), hooked_wave.finish_order())


def test_a_chooser_cannot_be_captured():
    heads = small_heads()
    with pytest.raises(ValueError, match="sync cannot be captured"):
        te.TensorDriver(te.HeadActor(heads), graphs=True, record=False,
                        chooser=lambda ctx: ctx.ask())


def test_resuming_the_true_position_replays_the_rest_of_the_round():
    """End to end: belief -> state -> driver -> the round that actually happened.

    The observation is taken out of a greedy round; the belief is built on the
    deal that round was really played with; resuming it with the same greedy
    policy has to finish the same way.  That pins the replay, the root state
    and ``run_from`` against the Python driver in one statement -- and it is
    the check that says the search is searching the right game.
    """
    heads = small_heads()
    actor = te.HeadActor(heads, greedy=True)
    checked = 0
    for seed, obs, decision in positions(heads):
        finished, order = _finish(seed, heads)
        hyp = sample_hands(obs, 1, generator=torch.Generator().manual_seed(0))
        hyp.hands[0] = hands_of(decision.tichu)
        # The true exchange too: the opponents' partner gifts are otherwise
        # sampled, and they are part of what those seats' policies read.
        for seat in range(4):
            gift = decision.tichu.schupfs[(seat + 2) % 4][1]
            hyp.gifts[0, seat] = CARD_TO_IDX[gift]
        belief = weigh(obs, hyp, heads)
        wave = te.TensorDriver(actor, record=False).run_from(belief.state)
        want = ref_score(finished, order)
        got = tuple(int(v) for v in wave.score()[0])
        assert got == want, f"seed {seed}: resumed to {got}, round scored {want}"
        checked += 1
    assert checked


def _finish(seed: int, heads):
    """The round played out, greedily, by the Python driver."""
    actor = env.PolicyActor(heads, record=False, greedy=True)
    gen = env.round_generator(seed)
    decision = next(gen)
    while True:
        try:
            decision = gen.send(actor.act(decision.kind, [decision], [0])[0])
        except StopIteration as stop:
            return stop.value


# ------------------------------------------------------------- the search

def a_search(heads, obs, keep=4, sims_per_wave=2, samples=32, seed=0):
    belief = top_k(
        weigh(obs, sample_hands(obs, samples,
                                generator=torch.Generator().manual_seed(seed)),
              heads),
        keep)
    return Search(obs, belief, heads, sims_per_wave=sims_per_wave)


def test_the_root_offers_the_observer_its_real_legal_moves():
    heads = small_heads()
    checked = 0
    for _, obs, decision in positions(heads):
        result = a_search(heads, obs).run(1)
        want = {action_key(a)
                for a in enumerate_legal_actions(decision.tichu, obs.seat)}
        got = {action_key(a.action) for a in result.actions}
        assert got == want, f"the root and the engine disagree: {got ^ want}"
        checked += 1
    assert checked


def test_the_visits_add_up():
    """Every simulation lands on exactly one root edge.

    Expanding a node no longer ends the descent, so the simulation that finds
    the root empty gives it its priors and then takes an edge out of it like
    every other one: each tree records one visit per simulation it ran, and the
    weighted shares sum to the whole of the search's attention.
    """
    heads = small_heads()
    _, obs, _ = next(iter(positions(heads)))
    keep, per_wave, waves = 4, 2, 3
    engine = a_search(heads, obs, keep=keep, sims_per_wave=per_wave)
    result = engine.run(waves)
    assert result.stillborn == 0
    assert result.simulations == waves * per_wave
    ran = waves * per_wave
    assert sum(a.raw_visits for a in result.actions) == keep * ran
    assert sum(a.visits for a in result.actions) == pytest.approx(1.0, abs=1e-5)


def test_the_priors_are_a_distribution():
    heads = small_heads()
    _, obs, _ = next(iter(positions(heads)))
    result = a_search(heads, obs).run(2)
    assert sum(a.prior for a in result.actions) == pytest.approx(1.0, abs=1e-4)
    assert all(0.0 <= a.prior <= 1.0 for a in result.actions)


def test_the_table_is_ordered_by_attention():
    heads = small_heads()
    _, obs, _ = next(iter(positions(heads)))
    result = a_search(heads, obs, keep=4, sims_per_wave=4).run(4)
    visits = [a.visits for a in result.actions]
    assert visits == sorted(visits, reverse=True)
    assert result.best is result.actions[0].action
    assert "move" in result.table()


def test_the_same_seed_gives_the_same_search():
    heads = small_heads()
    _, obs, _ = next(iter(positions(heads)))

    def once():
        torch.manual_seed(11)
        return a_search(heads, obs, keep=4, sims_per_wave=2).run(3)

    one, two = once(), once()
    assert [a.tid for a in one.actions] == [a.tid for a in two.actions]
    assert [a.raw_visits for a in one.actions] == [a.raw_visits for a in two.actions]
    assert [a.value for a in one.actions] == [a.value for a in two.actions]


def test_the_value_backed_up_is_the_round_the_playout_reached():
    """The sign, pinned against a round played out by hand.

    One hypothesis, greedy heads, one wave: the simulation expands the root,
    takes an edge and descends to the end of the round.  Greedily, and not
    only by name -- a node nothing has visited scores its edges by their
    priors alone, and the largest prior is the largest logit, so the descent
    past the frontier *is* the policy's own greedy play.  Forcing that same
    first move through the driver -- same seam, deferring to the actor
    everywhere else -- therefore has to reach the same round, and the number
    sitting on the edge has to be that round's outcome on
    ``terminal_rewards``' scale, from team ``(0, 2)``'s side of it.

    Which is the one thing no aggregate can check: a search that backed values
    up negated would still produce a tidy table, just of the wrong move.
    """
    heads = small_heads()
    _, obs, decision = next(iter(positions(heads)))
    hyp = sample_hands(obs, 1, generator=torch.Generator().manual_seed(0))
    hyp.hands[0] = hands_of(decision.tichu)
    belief = weigh(obs, hyp, heads)

    engine = Search(obs, belief, heads, greedy_playout=True)
    engine.run(1)
    root = engine.roots[0]
    edge = max(range(len(root.n)), key=lambda i: root.n[i])
    assert root.n[edge] == 1, "the one simulation should have taken one edge"

    taken_first = [False]

    def force_the_root_move(ctx):
        chosen, logp = ctx.ask()
        if not taken_first[0]:
            taken_first[0] = True
            chosen = torch.full_like(chosen, edge)
        return chosen, logp

    wave = te.TensorDriver(te.HeadActor(heads, greedy=True), record=False,
                           chooser=force_the_root_move).run_from(belief.state)
    points = wave.score()[0]
    value = float(points[0] - points[1]) / env.REWARD_SCALE
    assert taken_first[0], "the root move was never forced"
    assert root.w[edge] == pytest.approx(value, abs=1e-5)
    assert result_value(engine, edge) == pytest.approx(
        value if obs.seat % 2 == 0 else -value, abs=1e-5)


def result_value(engine, edge: int) -> float:
    """What the table would report for *edge*, from the observer's side."""
    return engine._result(1).actions[
        next(i for i, a in enumerate(engine._result(1).actions)
             if a.tid == engine.root_tids[edge])].value


def test_one_hypothesis_is_a_search_too():
    heads = small_heads()
    _, obs, decision = next(iter(positions(heads)))
    hyp = sample_hands(obs, 1, generator=torch.Generator().manual_seed(0))
    hyp.hands[0] = hands_of(decision.tichu)
    belief = weigh(obs, hyp, heads)
    result = Search(obs, belief, heads).run(3)
    assert len(result.belief) == 1
    assert sum(a.raw_visits for a in result.actions) == 3


def test_search_runs_the_whole_pipeline():
    heads = small_heads()
    _, obs, _ = next(iter(positions(heads)))
    result = search(obs, heads, n_samples=32, n_keep=4, simulations=4,
                    sims_per_wave=2, seed=5)
    assert result.simulations == 4
    assert len(result.belief) <= 4
    assert result.actions


def test_a_search_needs_a_hypothesis():
    heads = small_heads()
    _, obs, _ = next(iter(positions(heads)))
    belief = top_k(
        weigh(obs, sample_hands(obs, 4,
                                generator=torch.Generator().manual_seed(0)),
              heads), 1)
    belief.hands = belief.hands[:0]
    with pytest.raises(ValueError):
        Search(obs, belief, heads)


# ------------------------------------------------- the critic's early cut

def a_belief(heads, n_keep=4, seed=0):
    """A position and a small belief over it, for the truncation tests."""
    for _, obs, _ in positions(heads):
        belief = believe(obs, heads, n_samples=48, n_keep=n_keep,
                         generator=torch.Generator().manual_seed(seed))
        if len(belief):
            return obs, belief
    pytest.skip("no position with a non-empty belief")


def ticked(engine, waves: int):
    """``(result, ticks per wave)`` -- how far the driver actually had to go."""
    seen: list[int] = []
    real = engine.driver.run_from

    def watched(state):
        wave = real(state)
        seen.append(wave.ticks)
        return wave

    engine.driver.run_from = watched
    return engine.run(waves), seen


def test_truncation_needs_a_critic_and_a_positive_depth():
    heads = small_heads()
    obs, belief = a_belief(heads)
    with pytest.raises(ValueError):
        Search(obs, belief, heads, truncate_min_steps=4)
    with pytest.raises(ValueError):
        Search(obs, belief, heads, critic=TINY_BUNDLE["critic"].build(),
               truncate_min_steps=-1)
    with pytest.raises(ValueError):
        Search(obs, belief, heads, critic=TINY_BUNDLE["critic"].build(),
               truncate_min_steps=4, truncate_min_deviation=-0.1)


def test_a_cut_search_stops_before_the_round_does():
    """Both conditions, each on its own, against the wave the driver played.

    No deviation asked for is a flat depth limit, so every simulation is cut and
    the wave ends as soon as the last one is -- a handful of ticks against the
    several hundred a whole round takes.  A deviation no critic could reach cuts
    nothing, and has to leave the wave exactly as long as it was.
    """
    heads = small_heads()
    critic = TINY_BUNDLE["critic"].build().eval()
    obs, belief = a_belief(heads)

    whole, full_ticks = ticked(Search(obs, belief, heads, sims_per_wave=2), 2)
    assert whole.truncated == 0.0

    cut, cut_ticks = ticked(
        Search(obs, belief, heads, sims_per_wave=2, critic=critic,
               truncate_min_steps=2), 2)
    assert cut.truncated == 1.0
    assert max(cut_ticks) < min(full_ticks)

    deeper, deep_ticks = ticked(
        Search(obs, belief, heads, sims_per_wave=2, critic=critic,
               truncate_min_steps=6), 2)
    assert deeper.truncated == 1.0
    assert max(cut_ticks) < min(deep_ticks) < min(full_ticks)

    never, never_ticks = ticked(
        Search(obs, belief, heads, sims_per_wave=2, critic=critic,
               truncate_min_steps=2, truncate_min_deviation=9.9), 2)
    assert never.truncated == 0.0
    assert never_ticks == full_ticks


def test_a_cut_backs_up_the_critic_and_not_the_score():
    """One simulation, cut at depth one: the edge holds the critic's value.

    The critic is asked for team ``(0, 2)``'s value at the leaf, which is the
    position the second ply of the simulation was standing in -- so the root
    edge's ``w`` is that number, and the table reports it from the observer's
    own side.
    """
    heads = small_heads()
    critic = TINY_BUNDLE["critic"].build().eval()
    obs, belief = a_belief(heads, n_keep=1)

    seen: list[torch.Tensor] = []
    engine = Search(obs, belief, heads, critic=critic, truncate_min_steps=1)
    inner = engine.critic
    engine.critic = lambda state: seen.append(state) or inner(state)
    result = engine.run(1)
    assert result.truncated == 1.0
    # The root's own encoding, taken in __init__, is not one of these: the cut
    # only ever looks at rows standing at PLAY.
    assert len(seen) >= 1
    with torch.inference_mode():
        leaf = float(inner(seen[0])[0])

    root = engine.roots[0]
    edge = max(range(len(root.n)), key=lambda i: root.n[i])
    assert root.n[edge] == 1
    assert root.w[edge] == pytest.approx(leaf, abs=1e-5)
    assert result_value(engine, edge) == pytest.approx(
        leaf if obs.seat % 2 == 0 else -leaf, abs=1e-5)


def test_a_reused_driver_forgets_the_previous_halt():
    """A driver kept across decisions must not keep the last search's cut."""
    heads = small_heads()
    critic = TINY_BUNDLE["critic"].build().eval()
    obs, belief = a_belief(heads)

    driver = te.TensorDriver(te.HeadActor(heads), record=False)
    Search(obs, belief, heads, critic=critic, truncate_min_steps=2,
           driver=driver).run(1)
    assert driver.halt is not None
    plain = Search(obs, belief, heads, driver=driver)
    assert driver.halt is None
    assert plain.run(1).truncated == 0.0
