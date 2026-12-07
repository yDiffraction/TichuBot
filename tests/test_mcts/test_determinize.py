"""The prior: which deals the observation allows, and whether the sampler
draws only those.

The one property everything downstream rests on is that the *true* deal is in
the support.  A sampler that is merely self-consistent can still be wrong in a
way no amount of weighing repairs -- if the truth cannot be drawn, no number of
samples finds it -- so it is checked directly, against the deal the round was
actually played with.
"""
import pytest
import torch

from tichubot.game.cards import CARD_TO_IDX
from tichubot.mcts.determinize import (
    check_hands,
    constraints,
    hands_of,
    sample_hands,
)
from tests.test_mcts.common import ROUNDS, SAMPLES, positions, small_heads

MA = CARD_TO_IDX["Ma"]


def test_every_sample_is_a_deal_the_observation_allows():
    heads = small_heads()
    for seed, obs, _ in positions(heads):
        hyp = sample_hands(obs, SAMPLES,
                           generator=torch.Generator().manual_seed(seed))
        check_hands(obs, hyp.hands)


def test_the_true_deal_is_in_the_support():
    """The deal the round was played with passes the sampler's own predicate."""
    heads = small_heads()
    found = 0
    for _, obs, decision in positions(heads):
        check_hands(obs, hands_of(decision.tichu).unsqueeze(0))
        found += 1
    assert found, "no position was reached at all"


def test_what_the_observer_passed_away_is_placed_not_guessed():
    heads = small_heads()
    checked = 0
    for seed, obs, _ in positions(heads):
        hyp = sample_hands(obs, SAMPLES,
                           generator=torch.Generator().manual_seed(seed))
        played = {card for seat in range(4) for card in obs.played(seat)}
        for target, card in obs.given().items():
            if card in played or card in obs.hand:
                continue
            assert bool(hyp.hands[:, target, CARD_TO_IDX[card]].all()), (
                f"{card} was passed to seat {target} and is not there")
            checked += 1
    assert checked, "no position still had a passed card outstanding"


def test_an_unplayed_mahjong_sits_with_whoever_led():
    """The Mahjong leads the first trick, so its owner is never in doubt.

    Sampled rather than greedy: see :func:`a_position`.  An argmax over an
    untrained net opens with the Mahjong every single round, so the greedy
    sweep never produces a position where one is still outstanding -- and a
    constraint that is never exercised is a constraint that is not tested.
    """
    torch.manual_seed(0)
    heads = small_heads()
    checked = 0
    for seat in range(4):
        for seed, obs, _ in positions(heads, ROUNDS * 3, seat=seat, stop=0,
                                      greedy=False):
            if any("Ma" in obs.played(other) for other in range(4)):
                continue
            if "Ma" in obs.hand:
                continue
            con = constraints(obs)
            assert con.forced.get(MA) == obs.first_leader()
            hyp = sample_hands(obs, 8,
                               generator=torch.Generator().manual_seed(seed))
            assert bool(hyp.hands[:, obs.first_leader(), MA].all())
            check_hands(obs, hyp.hands)
            checked += 1
    assert checked, "the Mahjong was played in every position sampled"


def test_the_pool_and_the_deficits_add_up():
    heads = small_heads()
    for _, obs, _ in positions(heads):
        con = constraints(obs)
        assert sum(con.deficit.values()) == len(con.pool)
        assert set(con.deficit) == {s for s in range(4) if s != obs.seat}
        assert not set(con.pool) & set(con.forced)
        assert len(con.pool) + len(con.forced) == len(obs.unseen())


def test_a_seed_names_the_same_hypotheses():
    heads = small_heads()
    seed, obs, _ = next(iter(positions(heads)))
    one = sample_hands(obs, SAMPLES, generator=torch.Generator().manual_seed(7))
    two = sample_hands(obs, SAMPLES, generator=torch.Generator().manual_seed(7))
    assert torch.equal(one.hands, two.hands)
    assert torch.equal(one.gifts, two.gifts)
    other = sample_hands(obs, SAMPLES, generator=torch.Generator().manual_seed(8))
    assert not torch.equal(one.hands, other.hands)


def test_the_sampler_actually_spreads_the_unseen_cards():
    """Not a constant deal dressed up as a sample.

    Every card that is not forced somewhere has to turn up in more than one
    seat across the batch, or the "uniform over consistent deals" claim is
    false in the only direction that would matter.
    """
    heads = small_heads()
    seed, obs, _ = next(iter(positions(heads)))
    con = constraints(obs)
    hyp = sample_hands(obs, 256, generator=torch.Generator().manual_seed(seed))
    for card in con.pool[:8]:
        seats = {int(row) for row in hyp.hands[:, :, card].float().argmax(dim=1)}
        assert len(seats) > 1, f"card {card} was always dealt to one seat"


def test_the_partner_gift_is_known_where_it_is_known():
    """Two of the four schupf slots the encoder reads are not a guess.

    The observer's own, and its teammate's -- which is the card the observer
    itself passed two seats on.  The other two are drawn from the hypothesised
    hand, because that is where the card must have ended up.
    """
    heads = small_heads()
    for seed, obs, _ in positions(heads):
        hyp = sample_hands(obs, 16, generator=torch.Generator().manual_seed(seed))
        for seat in (obs.seat, (obs.seat + 2) % 4):
            known = obs.partner_gift(seat)
            if known:
                assert bool((hyp.gifts[:, seat] == CARD_TO_IDX[known]).all())
        post = hyp.hands | constraints(obs).played.unsqueeze(0)
        for seat in ((obs.seat + 1) % 4, (obs.seat + 3) % 4):
            picked = hyp.gifts[:, seat].long()
            assert bool((picked >= 0).all())
            rows = torch.arange(len(hyp))
            assert bool(post[rows, seat, picked].all()), (
                "a seat was passed a card it never held")


def test_an_inconsistent_observation_is_refused():
    heads = small_heads()
    _, obs, _ = next(iter(positions(heads)))
    obs.hand_sizes = tuple(size + 1 for size in obs.hand_sizes)
    with pytest.raises(ValueError):
        constraints(obs)
