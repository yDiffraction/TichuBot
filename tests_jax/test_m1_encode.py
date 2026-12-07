"""M1: the 245 / 403 encoders vs ``get_state`` / ``get_perfect_information_state``
at every decision point of self-played rounds (all four kinds)."""
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tichubot.data.preprocess import pre_round_state
from tichubot.game.cards import ORDER, card_rank
from tichubot.game.state import _combo_availability, get_perfect_information_state, get_state
from tichubot_jax.game import encode as EN
from tichubot_jax.game.state import from_hands
from tichubot_jax.actions.moves import value_counts

from tests_jax import oracle as O

ROUNDS = int(os.environ.get("TICHU_JAX_ENCODE_ROUNDS", "16"))
RTOL = 1e-6


def to_state(games):
    f = O.batch_fields(games)
    s = from_hands(f.pop("hands"))
    return s._replace(**{k: jnp.asarray(v) for k, v in f.items()})


@pytest.fixture(scope="module")
def corpus():
    """(game, seat, pre_round, obs, pstate) at every decision; grand rows twice
    (eight-card game for the head, full deal for the critic)."""
    rows = []
    for seed in range(ROUNDS):
        r = O.play_round(seed, O.NpHashChooser(), snapshots=True)
        for d in r.decisions:
            games = [d["game"]] + ([d["full"]] if d["kind"] == "grand" else [])
            pre = d["kind"] in ("grand", "schupf")
            for g in games:
                obs = pre_round_state(g, d["seat"]) if pre else get_state(g, d["seat"])
                rows.append((g, d["seat"], pre, obs, get_perfect_information_state(g, d["seat"])))
    return rows


@jax.jit
def _encode(state, seat, pre):
    owner = jnp.where(pre, seat, state.trick_owner)
    return (EN.encode_state(state, seat, trick_owner=owner),
            EN.encode_perfect_state(state, seat, trick_owner=owner))


def test_corpus_matches_the_reference(corpus):
    state = to_state([r[0] for r in corpus])
    seat = jnp.asarray([r[1] for r in corpus], jnp.int32)
    pre = jnp.asarray([r[2] for r in corpus])
    obs, pstate = map(np.asarray, _encode(state, seat, pre))
    np.testing.assert_allclose(obs, np.stack([r[3] for r in corpus]), rtol=RTOL, atol=0)
    np.testing.assert_allclose(pstate, np.stack([r[4] for r in corpus]), rtol=RTOL, atol=0)
    kinds = {(r[2], bool(r[0].trick), bool(r[0].wish)) for r in corpus}
    assert (False, True, True) in kinds and (True, False, False) in kinds


def test_pre_round_helpers_neutralise_the_owner(corpus):
    rows = [r for r in corpus if r[2]][:32]
    state = to_state([r[0] for r in rows])
    seat = jnp.asarray([r[1] for r in rows], jnp.int32)
    np.testing.assert_allclose(np.asarray(EN.encode_pre_round_state(state, seat)),
                               np.stack([r[3] for r in rows]), rtol=RTOL, atol=0)
    np.testing.assert_allclose(np.asarray(EN.encode_pre_round_perfect_state(state, seat)),
                               np.stack([r[4] for r in rows]), rtol=RTOL, atol=0)


@pytest.mark.parametrize("with_phoenix", [False, True])
def test_combo_availability_over_its_whole_input_space(with_phoenix):
    hands = [[("Ma" if ORDER[ri] == "Ma" else f"G{ORDER[ri]}")
              for ri in range(1, 15) if (mask << 1) >> ri & 1] + (["Ph"] if with_phoenix else [])
             for mask in range(1 << 14)]
    masks = np.array([O.cards_mask(h) for h in hands])
    flags, bombs = jax.jit(lambda m: EN._combo_availability(value_counts(m)))(masks)
    flags, bombs = np.asarray(flags), np.asarray(bombs)
    for row, hand in enumerate(hands):
        counts = {}
        for c in hand:
            counts[card_rank(c)] = counts.get(card_rank(c), 0) + 1
        want, want_bombs = _combo_availability(counts)
        np.testing.assert_array_equal(flags[row], np.array(want, np.float32), err_msg=str(hand))
        assert int(bombs[row]) == want_bombs


def test_schupf_block_reads_the_partners_second_card():
    g = O.pre_round_tichu([["G2"], ["G3"], ["G4"], ["G5"]], [0] * 4, [0] * 4)
    g.schupfs = [["G2", "SK", "G3"] for _ in range(4)]
    obs = np.asarray(EN.encode_state(to_state([g]), 0))
    assert obs[0, 73] == pytest.approx(get_state(g, 0)[73]) and obs[0, 73] > 0
