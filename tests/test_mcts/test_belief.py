"""The posterior: the replay, the likelihood, and what survives it.

The oracle is the one the roadmap uses everywhere else -- two independent
implementations of the same quantity, compared.  :func:`weigh` walks a
``BatchState`` with the tensor enumerator and the batched encoder;
:func:`weigh_python` walks a ``Tichu`` with ``enumerate_legal_actions`` and
``get_state``.  They share no line, so agreement between them is evidence about
both.

Underneath that sit two facts that have to hold whatever the policy says: the
deal the round was really played with is never ruled out, and the position the
replay arrives at is the position the round was really in.
"""
import pytest
import torch

from tichubot.game.cards import CARD_ORDER, CARD_TO_IDX
from tichubot.mcts.belief import (
    action_key,
    believe,
    root_state,
    top_k,
    weigh,
    weigh_python,
)
from tichubot.mcts.determinize import (
    constraints,
    hands_of,
    mask_of,
    sample_hands,
)
from tests.test_mcts.common import ROUNDS, SAMPLES, positions, small_heads

TOL = 2e-4


def hypotheses(obs, seed, n=SAMPLES, truth=None):
    """*n* sampled deals, with the true one injected into row 0 when given."""
    hyp = sample_hands(obs, n, generator=torch.Generator().manual_seed(seed))
    if truth is not None:
        hyp.hands[0] = hands_of(truth)
    return hyp


def test_the_true_deal_is_never_ruled_out():
    """Whatever the policy thinks of it, the history did happen."""
    heads = small_heads()
    seen = 0
    for seed, obs, decision in positions(heads):
        hyp = hypotheses(obs, seed, 8, truth=decision.tichu)
        belief = weigh(obs, hyp, heads)
        assert torch.isfinite(belief.logl[0]), (
            f"seed {seed}: the deal the round was played with scored -inf")
        seen += 1
    assert seen


def test_the_replay_arrives_at_the_position_the_round_was_in():
    """Under the true deal, the replayed state *is* the observed one.

    Hands and played areas, which are what everything downstream reads off it.
    Not the trick or the turn: the replay deliberately stops at the last ply
    and leaves the two steps the rules settle on their own -- stepping over a
    finished seat, and the owner passing to collect -- to ``run_from``, which
    opens with exactly those.
    """
    heads = small_heads()
    for seed, obs, decision in positions(heads):
        hyp = hypotheses(obs, seed, 2, truth=decision.tichu)
        belief = weigh(obs, hyp, heads)
        want_hands = hands_of(decision.tichu)
        assert torch.equal(belief.state.hands[0], want_hands), f"seed {seed}"
        want_played = torch.stack([mask_of(obs.played(s)) for s in range(4)])
        assert torch.equal(belief.state.played[0], want_played)
        assert torch.equal(
            belief.state.tichu_calls[0],
            torch.tensor([bool(c) for c in obs.root.tichu_calls]))


def test_the_batched_likelihood_matches_the_python_one():
    """The differential: two implementations, one number.

    Float32 over a couple of dozen plies, so the tolerance is accumulation and
    not disagreement -- the two enumerators emit the same legal set in a
    different order, which moves a segment softmax in its last bits.
    """
    heads = small_heads()
    compared = 0
    for seed, obs, decision in positions(heads):
        hyp = hypotheses(obs, seed, 16, truth=decision.tichu)
        got = weigh(obs, hyp, heads).logl
        want = weigh_python(obs, hyp, heads)
        assert torch.equal(torch.isfinite(got), torch.isfinite(want)), (
            f"seed {seed}: the two paths disagree about which deals are "
            f"possible: {got.tolist()} vs {want.tolist()}")
        both = torch.isfinite(got)
        assert torch.allclose(got[both], want[both], atol=TOL, rtol=1e-4), (
            f"seed {seed}: {(got[both] - want[both]).abs().max()}")
        compared += 1
    assert compared


def test_the_rules_rule_hypotheses_out():
    """Some sampled deals are impossible, and both paths say the same ones.

    A seat that passed while a Mahjong wish was outstanding cannot have held a
    card satisfying it -- ``_apply_wish_filter`` would not have offered it the
    pass -- and more generally no hypothesis survives a move outside its own
    legal set.  Neither is checked before the replay; both fall out of it.
    """
    heads = small_heads()
    ruled_out = 0
    for seed, obs, decision in positions(heads, ROUNDS * 3):
        hyp = hypotheses(obs, seed, 32, truth=decision.tichu)
        got = weigh(obs, hyp, heads).logl
        want = weigh_python(obs, hyp, heads)
        assert torch.equal(torch.isfinite(got), torch.isfinite(want))
        ruled_out += int((~torch.isfinite(got)).sum())
    assert ruled_out, (
        "no sampled deal was ever impossible, so the elimination this test is "
        "about was never exercised")


def test_a_deal_that_hides_a_wish_card_is_impossible():
    """The wish constraint, made to bite on purpose.

    Find a ply where a seat played something that did *not* satisfy an
    outstanding Mahjong wish -- which is that seat saying it could not -- and
    then hand it a card of the wished rank.  ``_apply_wish_filter`` would have
    restricted it to moves containing that rank, so the move it actually made
    was not on offer and the deal cannot be what happened.

    Nothing in the replay knows about wishes; this comes out of enumerating
    the legal set, which it had to do anyway to score the move.
    """
    heads = small_heads()
    for seed, obs, decision in positions(heads, ROUNDS * 4):
        ducked = _a_play_that_ducked_a_wish(obs, decision)
        if ducked is None:
            continue
        spoiled = _move_a_card_of_rank(obs, decision, *ducked)
        if spoiled is None:
            continue
        hyp = hypotheses(obs, seed, 2, truth=decision.tichu)
        hyp.hands[1] = spoiled
        belief = weigh(obs, hyp, heads)
        assert torch.isfinite(belief.logl[0]), "the truth was ruled out"
        assert not torch.isfinite(belief.logl[1]), (
            f"seed {seed}: seat {ducked[0]} played around a wish for "
            f"{ducked[1]} and was handed one, and the deal was still possible")
        assert not torch.isfinite(weigh_python(obs, hyp, heads)[1]), (
            "the Python path disagrees about it")
        return
    pytest.skip("no position in the sweep had a move made around a live wish")


def _a_play_that_ducked_a_wish(obs, decision):
    """``(seat, rank)`` of a move made under a wish it did not satisfy, or None.

    Replayed here rather than asked of the thing under test: this walks the
    true deal through the plain ``Tichu`` engine, the same oracle the rest of
    the file leans on.
    """
    from tichubot.game.cards import ORDER, card_rank
    from tichubot.mcts.belief import _tichu_from

    t = _tichu_from(obs, hypotheses(obs, 0, 1, truth=decision.tichu), 0)
    plies = [ply for ply in obs.log if ply.kind in ("tichu", "play")]
    cursor, pending = 0, None
    while cursor < len(plies):
        player = t.turn
        if t.finish[player]:
            t.next_player(False, player)
            continue
        if (not t.grand_tichu_calls[player] and not t.tichu_calls[player]
                and not t.played_by[player]):
            ply = plies[cursor]
            cursor += 1
            if ply.action:
                t.call_tichu(player)
            if cursor == len(plies):
                break
        if t.trick and player == t.trick_owner:
            t.player_pass(player, pending)
            if not t.trick:
                pending = None
            continue
        ply = plies[cursor]
        cursor += 1
        action = ply.action
        move = [CARD_ORDER[i] for i in action.cards]
        if (t.wish and ply.seat != obs.seat
                and not any(card_rank(c) == t.wish for c in move)):
            return ply.seat, t.wish
        if action.combo_type == 0:
            t.player_pass(player, pending)
            if not t.trick:
                pending = None
            continue
        pending = (player + 1) % 4 if move == ["Dr"] else None
        t.play(player, move,
               ORDER[action.mahjong_wish] if action.mahjong_wish >= 0 else "")
    return None


def _move_a_card_of_rank(obs, decision, seat: int, rank: str):
    """The true deal with a *rank* card swapped into *seat*'s hand, or None.

    Both cards are ones still in hand at the root, so neither was ever played
    and the swap leaves every public fact about the round intact -- which is
    what makes the resulting deal impossible for one reason and no other.
    """
    from tichubot.game.cards import card_rank

    forced = constraints(obs).forced
    hands = hands_of(decision.tichu)
    holder = next((s for s in range(4)
                   if s not in (seat, obs.seat)
                   and any(card_rank(c) == rank
                           for c in decision.tichu.cards[s])), None)
    if holder is None:
        return None
    give = next(c for c in decision.tichu.cards[holder] if card_rank(c) == rank)
    take = next((c for c in decision.tichu.cards[seat]
                 if card_rank(c) != rank), None)
    if take is None:
        return None
    if CARD_TO_IDX[give] in forced or CARD_TO_IDX[take] in forced:
        return None
    hands[holder, CARD_TO_IDX[give]] = False
    hands[holder, CARD_TO_IDX[take]] = True
    hands[seat, CARD_TO_IDX[take]] = False
    hands[seat, CARD_TO_IDX[give]] = True
    return hands


def test_top_k_keeps_the_best_and_only_the_possible():
    heads = small_heads()
    for seed, obs, decision in positions(heads):
        hyp = hypotheses(obs, seed, 32, truth=decision.tichu)
        full = weigh(obs, hyp, heads)
        kept = top_k(full, 5)
        assert len(kept) <= 5
        assert bool(kept.possible.all()), "an impossible deal was kept"
        order = kept.logl.tolist()
        assert order == sorted(order, reverse=True)
        best = full.logl[torch.isfinite(full.logl)].max()
        assert float(kept.logl[0]) == pytest.approx(float(best))
        assert float(kept.weight.sum()) == pytest.approx(1.0, abs=1e-5)
        assert kept.state.batch_size == len(kept)
        # The kept rows are the kept rows: state and hands still line up.
        post = constraints(obs).post_exchange(kept.hands)
        assert torch.equal(kept.state.hands | kept.state.played, post)


def test_weights_order_like_the_likelihood():
    heads = small_heads()
    seed, obs, decision = next(iter(positions(heads)))
    belief = top_k(weigh(obs, hypotheses(obs, seed, 32, decision.tichu), heads), 8)
    logl = belief.logl.tolist()
    weight = belief.weight.tolist()
    for i in range(len(logl) - 1):
        assert (logl[i] >= logl[i + 1]) == (weight[i] >= weight[i + 1])


def test_believe_is_the_two_halves_in_one_call():
    heads = small_heads()
    seed, obs, _ = next(iter(positions(heads)))
    belief = believe(obs, heads, n_samples=32, n_keep=4,
                     generator=torch.Generator().manual_seed(seed))
    assert len(belief) <= 4
    assert belief.state.batch_size == len(belief)
    assert float(belief.weight.sum()) == pytest.approx(1.0, abs=1e-5)


def test_the_observer_s_own_hand_is_the_same_in_every_hypothesis():
    heads = small_heads()
    for seed, obs, decision in positions(heads):
        belief = believe(obs, heads, n_samples=16, n_keep=8,
                         generator=torch.Generator().manual_seed(seed))
        own = mask_of(obs.hand)
        assert bool((belief.state.hands[:, obs.seat] == own).all())


def test_a_log_that_is_not_this_observation_s_is_refused():
    """A log three plies short replays fine -- to the wrong position.

    That is the quiet failure the arrival check exists for: the belief would
    be a perfectly good belief about a moment the search is not being asked
    about.
    """
    heads = small_heads()
    seed, obs, decision = next(iter(positions(heads)))
    hyp = hypotheses(obs, seed, 2, truth=decision.tichu)
    obs.log = obs.log[: _last_real_play(obs.log)]
    with pytest.raises(ValueError):
        weigh(obs, hyp, heads)


def _last_real_play(log) -> int:
    """The index of the last ply that took cards out of a hand."""
    for i in range(len(log) - 1, -1, -1):
        if log[i].kind == "play" and log[i].action.combo_type != 0:
            return i
    return 0


def test_action_key_ignores_suit_where_the_rules_do():
    """A pair of fives is a pair of fives; the Green Five single is not the Red.

    What the key is for: the same move has to be findable in a legal set
    enumerated from a hand holding *more* copies of a rank, because a
    hypothesis often does.
    """
    from tichubot.actions.enumerate import _move_to_canonical

    assert action_key(_move_to_canonical(["G5", "S5"])) == \
        action_key(_move_to_canonical(["B5", "R5"]))
    assert action_key(_move_to_canonical(["G5"])) != \
        action_key(_move_to_canonical(["R5"]))
    assert action_key(_move_to_canonical(["G5", "G6", "G7", "G8", "G9"])) != \
        action_key(_move_to_canonical(["S5", "S6", "S7", "S8", "S9"]))


def test_root_state_refuses_a_hypothesis_that_loses_cards():
    heads = small_heads()
    seed, obs, decision = next(iter(positions(heads)))
    hyp = hypotheses(obs, seed, 2, truth=decision.tichu)
    hyp.hands[1, (obs.seat + 1) % 4] = False
    with pytest.raises(ValueError):
        root_state(obs, hyp)
