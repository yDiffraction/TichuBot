"""M2: deal hash, transitions, and whole rounds vs the Python engine.

The closed-loop test plays the same seeds through the JAX driver and the
oracle with the same deterministic chooser, and compares every play decision
(seat, cards, wish, number of legal moves), the tichu calls, the won piles,
the finish order and the score.
"""
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tichubot.game.cards import CARD_ORDER, CARD_TO_IDX, RANK_TO_RI
from tichubot.game.engine import detect_combo
from tichubot_jax.debug import assert_no_recompile, checkified
from tichubot_jax.game import driver as D
from tichubot_jax.game import engine as E
from tichubot_jax.game import state as S

from tests_jax import oracle as O

ROUNDS = int(os.environ.get("TICHU_JAX_ENGINE_ROUNDS", "48"))
CHOOSER = D.HashChooser()


def _play_out(seeds, dealt):
    st = S.from_hands(S.hand_masks(dealt))
    st = D.opening(st, seeds, dealt, CHOOSER)
    c = D.run_rounds(st, seeds, CHOOSER)
    fin = E.done(c.state)
    return c, fin, E.score(fin)


play_out = jax.jit(_play_out)


def run(seeds):
    seeds = np.asarray(seeds, np.int32)
    return play_out(seeds, S.deal_hands_host(seeds))


# --------------------------------------------------------------------- deal

def test_host_deal_is_the_reference_shuffle():
    dealt = S.deal_hands_host(range(6))
    for row in range(6):
        want = [[CARD_TO_IDX[c] for c in h] for h in O.deal(row)]
        assert dealt[row].tolist() == want


def test_device_deal_is_pinned():
    got = np.asarray(S.deal_hands(np.array([0, 1, 2**32 - 1], np.uint32)))[:, 0].tolist()
    assert got == [[18, 19, 4, 37, 40, 11, 15, 2, 45, 5, 21, 6, 13, 54],
                   [32, 39, 24, 48, 22, 6, 30, 5, 45, 25, 4, 54, 11, 16],
                   [52, 27, 50, 13, 34, 26, 2, 41, 38, 7, 21, 9, 12, 24]]
    full = np.asarray(S.deal_hands(np.arange(256, dtype=np.uint32)))
    assert (np.sort(full.reshape(256, -1), axis=1) == np.arange(56)).all()


def test_device_deal_matches_the_torch_hash():
    pytest.importorskip("torch")
    from tichubot.game.tensor_engine import deal_hands_device
    seeds = list(range(0, 4000, 3)) + [2**31 - 1, 2**32 - 1]
    want = deal_hands_device(seeds).numpy()
    np.testing.assert_array_equal(np.asarray(S.deal_hands(np.array(seeds, np.uint32))), want)


# -------------------------------------------------------------- transitions

def _one(seed=0):
    return S.from_hands(S.hand_masks(S.deal_hands_host([seed])))


def _cards(*names):
    m = np.zeros((1, 56), bool)
    for n in names:
        m[0, CARD_TO_IDX[n]] = True
    return jnp.asarray(m)


def _col(v):
    return jnp.asarray([v], jnp.int32)


def test_exchange_moves_three_cards_each_way():
    st = S.from_hands(S.hand_masks(S.deal_hands_host([0, 1])))
    given = np.array([[np.flatnonzero(np.asarray(st.hands[b, p]))[:3] for p in range(4)]
                      for b in range(2)], np.int32)
    out = E.schupfen(st, given)
    assert np.asarray(out.hands.sum(2)).tolist() == [[14] * 4] * 2
    for b in range(2):
        for p in range(4):
            for j in range(3):
                assert not out.hands[b, p, given[b, p, j]]
                assert out.hands[b, (p + j + 1) % 4, given[b, p, j]]


def test_dog_hands_the_lead_to_the_partner():
    st = _one()
    hands = st.hands.at[0, 1].set(False).at[0, 1, CARD_TO_IDX["Hu"]].set(True) \
        .at[0, 1, CARD_TO_IDX["G5"]].set(True)
    st = st._replace(hands=hands, turn=_col(1))
    st = E.play(st, _cards("Hu"), _col(1), _col(0), _col(1))
    assert int(st.turn[0]) == 3 and int(st.trick_owner[0]) == 3
    assert int(st.trick_type[0]) == 0 and not st.trick_cards.any()
    assert not st.hands[0, 1, CARD_TO_IDX["Hu"]] and st.played[0, 1, CARD_TO_IDX["Hu"]]


def test_wish_is_cleared_by_the_play_that_makes_it():
    st = _one()
    holder = int(jnp.argmax(st.hands[0, :, CARD_TO_IDX["Ma"]]))
    st = st._replace(turn=_col(holder))
    ma, king = RANK_TO_RI["Ma"], RANK_TO_RI["K"]
    a = E.play(st, _cards("Ma"), _col(1), _col(ma), _col(1), wish=_col(ma))
    b = E.play(st, _cards("Ma"), _col(1), _col(ma), _col(1), wish=_col(king))
    assert int(a.wish[0]) == -1 and int(b.wish[0]) == king


def test_phoenix_keeps_the_rank_underneath():
    st = _one()
    st = st._replace(hands=st.hands.at[0, 0, CARD_TO_IDX["GK"]].set(True))
    st = E.play(st, _cards("GK"), _col(1), _col(RANK_TO_RI["K"]), _col(1))
    st = st._replace(hands=st.hands.at[0, int(st.turn[0]), CARD_TO_IDX["Ph"]].set(True))
    st = E.play(st, _cards("Ph"), _col(1), _col(14), _col(1))
    assert int(st.trick_rank[0]) == RANK_TO_RI["K"]
    fresh = _one()
    fresh = fresh._replace(hands=fresh.hands.at[0, 0, CARD_TO_IDX["Ph"]].set(True))
    fresh = E.play(fresh, _cards("Ph"), _col(1), _col(14), _col(1))
    assert int(fresh.trick_rank[0]) == RANK_TO_RI["Ma"]


def test_masked_transitions_are_no_ops():
    st = E.start_play(S.from_hands(S.hand_masks(S.deal_hands_host(range(6)))))
    off = jnp.zeros(6, jnp.bool_)
    out = E.skip_seat(st, off)
    out = E.call_tichu(out, off)
    out = E.player_pass(out, off)
    z = jnp.zeros(6, jnp.int32)
    out = E.play(out, jnp.zeros((6, 56), jnp.bool_), z, z, z, mask=off)
    out = E.done(out, off)
    for a, b in zip(jax.tree.leaves(out), jax.tree.leaves(st)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    one = off.at[3].set(True)
    moved = np.flatnonzero(np.asarray(E.skip_seat(st, one).turn != st.turn))
    assert moved.tolist() == [3]


# ------------------------------------------------------------ whole rounds

@pytest.fixture(scope="module")
def rounds():
    seeds = list(range(ROUNDS))
    return run(seeds), [O.play_round(s, O.NpHashChooser()) for s in seeds]


def test_rounds_match_the_reference_decision_by_decision(rounds):
    (c, fin, score), refs = rounds
    assert not bool(c.overflow.any())
    assert bool((c.phase == D.PHASE_OVER).all())
    seat, cards = np.asarray(c.trace.seat), np.asarray(c.trace.cards)
    wish, count = np.asarray(c.trace.wish), np.asarray(c.trace.count)
    for i, r in enumerate(refs):
        n = len(r.plays)
        assert int(c.plies[i]) == n, f"round {i}: {int(c.plies[i])} plies vs {n}"
        assert n < seat.shape[1]
        for j, p in enumerate(r.plays):
            got = (int(seat[i, j]), tuple(np.flatnonzero(cards[i, j]).tolist()),
                   int(wish[i, j]), int(count[i, j]))
            assert got == (p.seat, p.cards, p.wish, p.count), f"round {i} ply {j}"
        assert np.asarray(c.trace.tichu_ply[i]).tolist() == r.tichu_ply


def test_rounds_end_like_the_reference(rounds):
    (c, fin, score), refs = rounds
    rank = np.asarray(fin.finish_rank)
    for i, r in enumerate(refs):
        order = [int(s) for s in np.argsort(np.where(rank[i] < 0, 9, rank[i]))
                 if rank[i, s] >= 0]
        assert order == r.finish_order, f"round {i}"
        assert tuple(np.asarray(score[i]).tolist()) == O.score(r.tichu, r.finish_order)
        for p in range(4):
            np.testing.assert_array_equal(np.asarray(fin.won[i, p]),
                                          O.cards_mask(r.tichu.won_tricks[p]))
        assert np.asarray(fin.grand_calls[i]).tolist() == [bool(x) for x in r.grand]
        assert np.asarray(fin.tichu_calls[i]).tolist() == [bool(x) for x in r.tichu.tichu_calls]
        assert not fin.hands[i].any()


def test_rounds_cover_the_awkward_rules(rounds):
    _, refs = rounds
    seen = dict.fromkeys(("dog", "dragon", "phoenix", "wish", "bomb", "double", "tichu",
                          "grand"), 0)
    dog, dr, ph = CARD_TO_IDX["Hu"], CARD_TO_IDX["Dr"], CARD_TO_IDX["Ph"]
    for r in refs:
        for p in r.plays:
            seen["dog"] += p.cards == (dog,)
            seen["dragon"] += p.cards == (dr,)
            seen["phoenix"] += ph in p.cards
            seen["wish"] += p.wish >= 0
        seen["double"] += (len(r.finish_order) == 2)
        seen["tichu"] += any(x >= 0 for x in r.tichu_ply)
        seen["grand"] += any(r.grand)
        seen["bomb"] += sum(detect_combo([CARD_ORDER[i] for i in p.cards])[0].value in (4, 6)
                            for p in r.plays if p.cards)
    missing = [k for k, v in seen.items() if v == 0]
    assert not missing, f"never exercised: {missing} ({seen})"


def test_second_batch_does_not_recompile(rounds):
    with assert_no_recompile():
        c, _, _ = run(list(range(ROUNDS, 2 * ROUNDS)))
        jax.block_until_ready(c)


def test_driver_has_no_oob_index():
    seeds = np.arange(4, dtype=np.int32)
    dealt = S.deal_hands_host(seeds)
    checkified(_play_out)(seeds, dealt)


# ------------------------------------------------- pins against torch code

def test_oracle_matches_round_generator():
    pytest.importorskip("torch")
    from tichubot.env.env import round_generator
    from tichubot.eval.simulate import score as ref_score

    ch = O.NpHashChooser()
    for seed in range(12):
        log = []
        gen = round_generator(seed, log=log)
        d = next(gen)
        plies = lambda: sum(1 for p in log if p.kind == "play")
        try:
            while True:
                if d.kind == "grand":
                    choice = ch.grand(seed, d.seat)
                elif d.kind == "schupf":
                    choice = ch.schupf(seed, d.seat, d.tichu.cards[d.seat])
                elif d.kind == "tichu":
                    choice = ch.tichu(seed, d.seat, plies())
                else:
                    choice = ch.play(seed, plies(), d.actions)
                d = gen.send(choice)
        except StopIteration as stop:
            t, finish_order = stop.value
        mine = O.play_round(seed, ch)
        got = [(p.seat, tuple(sorted(p.action.cards)), p.action.mahjong_wish)
               for p in log if p.kind == "play"]
        assert got == [(p.seat, p.cards, p.wish) for p in mine.plays]
        assert finish_order == mine.finish_order
        assert ref_score(t, finish_order) == O.score(mine.tichu, mine.finish_order)


def test_copied_constants_match_simulate():
    pytest.importorskip("torch")
    from tichubot.eval import simulate
    from tichubot_jax import tables
    assert tables.CARD_POINTS == simulate.CARD_POINTS
    assert tables.GRAND_TICHU_BONUS == simulate.GRAND_TICHU_BONUS
    assert tables.TICHU_BONUS == simulate.TICHU_BONUS
    assert O.STEP_CAP == simulate.STEP_CAP
