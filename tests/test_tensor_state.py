"""Differential test for the batched observation encoders.

The oracle is ``game/state.py`` itself, reached at **real decision points**:
drive ``round_generator`` with a random chooser, deep-copy the game at every
point it stops, and encode that copy both ways.  Then push all of those states
through :class:`BatchState` in one batch and compare per element with
``rtol=1e-6`` — the reference divides in float64 and casts, the tensor path
divides in float32, so the last bit of ``3/14`` is allowed to differ and nothing
else is.

A mismatch is reported by the *name of the block it falls in*: 245 anonymous
floats say nothing, "opp_played[91]" says which of the thirteen blocks to look
at.  :func:`mismatch` does that, and ``test_the_reporter_names_the_block`` says
it works.

Three things are checked against something other than the corpus, because the
corpus cannot reach them:

* the combo-availability block over its **whole** input space — 2**14 rank
  subsets with and without the Phoenix, which is the sweep
  ``test_state_combo_avail.py`` already runs against the pre-rewrite oracle;
* the span quirk itself, pinned on the tables rather than on their output;
* rotation invariance, which says no absolute seat leaks into either vector.

Sample sizes stay small enough for the suite to be fast.  Soak before trusting
the encoders for Phase 5::

    TICHU_ENCODE_ROUNDS=2000 pytest tests/test_tensor_state.py
"""
import copy
import os
import random

import numpy as np
import pytest
import torch

from tichubot.actions.enumerate import _CT_MAP
from tichubot.data.preprocess import pre_round_state
from tichubot.data.schema import (
    BOMB_COUNT_SLICE,
    COMBO_AVAIL_SLICE,
    HAND_SLICE,
    OPP_COUNT_SLICE,
    OPP_IN_PLAY_SLICE,
    OPP_PLAYED_SLICE,
    OWN_COUNT_SLICE,
    SCHUPF_SLICE,
    TICHU_CALL_SLICE,
    TRICK_LEN_SLICE,
    TRICK_OWNER_SLICE,
    TRICK_RANK_SLICE,
    TRICK_TYPE_SLICE,
    VAL_COUNT_SLICE,
    WISH_SLICE,
)
from tichubot.game import tensor_state as TS
from tichubot.game.cards import (
    CARD_ORDER,
    CARD_TO_IDX,
    ORDER,
    RANK_TO_RI,
    STRAIGHT_RANKS,
    VALUE_ORDER,
    card_rank,
)
from tichubot.game.engine import Tichu, detect_combo, trick_top_rank
from tichubot.game.state import (
    PERFECT_STATE_DIM,
    STATE_DIM,
    _AVAIL_ROWS,
    _WINDOW_MASKS,
    _combo_availability,
    get_perfect_information_state,
    get_state,
)
from tichubot.game.tensor_engine import BatchState
from tichubot.rl.models import perfect_information_critic as PC
from tichubot.env.env import round_generator

ROUNDS = int(os.environ.get("TICHU_ENCODE_ROUNDS", "24"))

RTOL = 1e-6

# The two layouts, block by block, for reporting.  Order does not matter; the
# slices tile their vector, which ``test_blocks_tile_both_layouts`` checks.
STATE_BLOCKS = (
    ("hand", HAND_SLICE), ("val_counts", VAL_COUNT_SLICE), ("schupf", SCHUPF_SLICE),
    ("opp_played", OPP_PLAYED_SLICE), ("opp_counts", OPP_COUNT_SLICE),
    ("own_count", OWN_COUNT_SLICE), ("trick_owner", TRICK_OWNER_SLICE),
    ("wish", WISH_SLICE), ("calls", TICHU_CALL_SLICE),
    ("opp_in_play", OPP_IN_PLAY_SLICE), ("combo_avail", COMBO_AVAIL_SLICE),
    ("bomb_count", BOMB_COUNT_SLICE), ("trick_type", TRICK_TYPE_SLICE),
    ("trick_rank", TRICK_RANK_SLICE), ("trick_len", TRICK_LEN_SLICE),
)
PERFECT_BLOCKS = (
    ("hands", PC.HAND_SLICE), ("schupf", PC.SCHUPF_SLICE),
    ("opp_played", PC.OPP_PLAYED_SLICE), ("opp_counts", PC.OPP_COUNT_SLICE),
    ("own_count", PC.OWN_COUNT_SLICE), ("trick_owner", PC.TRICK_OWNER_SLICE),
    ("wish", PC.WISH_SLICE), ("tichu_calls", PC.TICHU_CALL_SLICE),
    ("grand_calls", PC.GRAND_CALL_SLICE), ("opp_in_play", PC.OPP_IN_PLAY_SLICE),
    ("combo_avail", PC.COMBO_AVAIL_SLICE), ("bomb_counts", PC.BOMB_COUNT_SLICE),
    ("trick_type", PC.TRICK_TYPE_SLICE), ("trick_rank", PC.TRICK_RANK_SLICE),
    ("trick_len", PC.TRICK_LEN_SLICE),
)


# ------------------------------------------------------------------- helpers

def cards_mask(cards) -> np.ndarray:
    mask = np.zeros(len(CARD_ORDER), dtype=bool)
    for card in cards:
        mask[CARD_TO_IDX[card]] = True
    return mask


def trick_scalars(t: Tichu) -> tuple[int, int, int]:
    """(type, resolved rank, length) — what :class:`BatchState` stores."""
    if not t.trick:
        return 0, 0, 0
    combo, _, length = detect_combo(t.trick[-1])
    return _CT_MAP[combo], trick_top_rank(t.trick), length


def batch_from_games(games: list[Tichu]) -> BatchState:
    """A :class:`BatchState` carrying what the two encoders read.

    Everything else — ``won``, ``finish``, ``pass_counter`` — is left as dealt:
    no block of either layout looks at it, and leaving it wrong is a cheap check
    that none of them starts to.
    """
    state = BatchState.deal(range(len(games)))

    def stack(rows, dtype):
        return torch.from_numpy(np.array(rows)).to(dtype)

    state.hands.copy_(stack([[cards_mask(g.cards[p]) for p in range(4)]
                             for g in games], torch.bool))
    state.played.copy_(stack([[cards_mask(g.played_by[p]) for p in range(4)]
                              for g in games], torch.bool))
    scalars = [trick_scalars(g) for g in games]
    state.trick_type.copy_(stack([s[0] for s in scalars], torch.int8))
    state.trick_rank.copy_(stack([s[1] for s in scalars], torch.int8))
    state.trick_len.copy_(stack([s[2] for s in scalars], torch.int8))
    state.trick_owner.copy_(stack([g.trick_owner for g in games], torch.int8))
    state.wish.copy_(stack([RANK_TO_RI[g.wish] if g.wish else -1 for g in games],
                           torch.int8))
    state.grand_calls.copy_(stack([[bool(c) for c in g.grand_tichu_calls]
                                   for g in games], torch.bool))
    state.tichu_calls.copy_(stack([[bool(c) for c in g.tichu_calls]
                                   for g in games], torch.bool))
    state.schupfs.copy_(stack(
        [[[CARD_TO_IDX[c] if c else -1 for c in seat] for seat in g.schupfs]
         for g in games], torch.int8))
    return state


def seat_column(rows) -> torch.Tensor:
    return torch.tensor([r["seat"] for r in rows], dtype=torch.int8)


def block_of(index: int, blocks) -> str:
    for name, span in blocks:
        if span.start <= index < span.stop:
            return name
    return "?"


def mismatch(got: np.ndarray, want: np.ndarray, blocks, limit: int = 6) -> str:
    """The first few disagreements, each named by the block it falls in."""
    bad = np.flatnonzero(~np.isclose(got, want, rtol=RTOL, atol=0.0))
    if not len(bad):
        return ""
    return f"{len(bad)} elements differ: " + ", ".join(
        f"{block_of(int(i), blocks)}[{int(i)}] {got[i]!r} != {want[i]!r}"
        for i in bad[:limit])


def make_game(hands, *, trick=None, trick_owner=None, wish="", schupfs=None) -> Tichu:
    """A playable game whose schupf records are filled in — ``get_state`` reads
    ``schupfs[teammate][1]`` unconditionally."""
    t = Tichu()
    padded = [list(h) for h in hands] + [[] for _ in range(4 - len(hands))]
    t.assign_cards(padded)
    t.schupfs = schupfs or [["G2", "G3", "G4"] for _ in range(4)]
    t.trick = [list(play) for play in trick] if trick else []
    t.trick_owner = trick_owner if trick_owner is not None else (1 if trick else 0)
    t.wish = wish
    return t


def deal(seed: int) -> list[list[str]]:
    deck = CARD_ORDER[:]
    random.Random(seed).shuffle(deck)
    return [deck[i * 14: (i + 1) * 14] for i in range(4)]


def encode_pair(games, seats):
    """Both encoders over a list of games, as numpy."""
    state = batch_from_games(games)
    seat = torch.tensor(list(seats), dtype=torch.int8)
    return (TS.encode_state(state, seat).numpy(),
            TS.encode_perfect_state(state, seat).numpy())


# ---------------------------------------------------- the corpus of decisions

def snapshot(t: Tichu, seat: int, kind: str, *, pre_round: bool) -> dict:
    """One decision point: the game, frozen, and both reference vectors.

    The copy is what gets encoded, so ``pre_round_state``'s mutation of
    ``trick_owner`` lands on it rather than on the round still being played — and
    the perfect-information vector is taken *after* that mutation, which is the
    order ``env.py`` takes them in.
    """
    game = copy.deepcopy(t)
    obs = pre_round_state(game, seat) if pre_round else get_state(game, seat)
    return {
        "game": game,
        "seat": seat,
        "kind": kind,
        "pre_round": pre_round,
        "obs": obs,
        "pstate": get_perfect_information_state(game, seat),
    }


@pytest.fixture(scope="module")
def corpus() -> list[dict]:
    """Every decision point of ``ROUNDS`` self-played rounds, random chooser.

    All four kinds, not just the play: the grand tichu is decided on eight cards
    over a game with no schupf records at all, which is a state no mid-round
    sample can stand in for.
    """
    rng = random.Random(11)
    rows: list[dict] = []
    for seed in range(ROUNDS):
        gen = round_generator(seed)
        decision = next(gen)
        try:
            while True:
                d = decision
                if d.kind == "grand":
                    rows.append(snapshot(d.tichu, d.seat, "grand", pre_round=True))
                    # The critic sees the whole deal for the same decision.
                    rows.append(snapshot(d.pstate_tichu, d.seat, "grand_critic",
                                         pre_round=True))
                    choice = rng.random() < 0.15
                elif d.kind == "schupf":
                    rows.append(snapshot(d.tichu, d.seat, "schupf", pre_round=True))
                    hand = sorted(d.tichu.cards[d.seat], key=CARD_TO_IDX.__getitem__)
                    choice = rng.sample(hand, 3)
                elif d.kind == "tichu":
                    rows.append(snapshot(d.tichu, d.seat, "tichu", pre_round=False))
                    choice = rng.random() < 0.1
                else:
                    rows.append(snapshot(d.tichu, d.seat, "play", pre_round=False))
                    choice = rng.choice(d.actions)
                decision = gen.send(choice)
        except StopIteration:
            pass
    return rows


@pytest.fixture(scope="module")
def corpus_encoded(corpus):
    """One batch over every recorded decision, both layouts.

    The pre-round rows carry ``trick_owner == seat`` already, because that is
    what ``pre_round_state`` left on the copy — so one call encodes all of them
    and :func:`encode_pre_round_state` is checked separately.
    """
    return encode_pair([r["game"] for r in corpus], [r["seat"] for r in corpus])


def test_corpus_state_matches_the_reference(corpus, corpus_encoded):
    """The 245-dim observation, element by element, at every decision point."""
    obs, _ = corpus_encoded
    for row, got in zip(corpus, obs):
        assert not mismatch(got, row["obs"], STATE_BLOCKS), mismatch(
            got, row["obs"], STATE_BLOCKS)


def test_corpus_perfect_state_matches_the_reference(corpus, corpus_encoded):
    """The 403-dim critic view, same states, same tolerance."""
    _, pstate = corpus_encoded
    for row, got in zip(corpus, pstate):
        assert not mismatch(got, row["pstate"], PERFECT_BLOCKS), mismatch(
            got, row["pstate"], PERFECT_BLOCKS)


def test_corpus_covers_the_cases_that_matter(corpus):
    """A corpus that never held a wish proves nothing about the wish block."""
    seen = {
        "pre_round": sum(r["pre_round"] for r in corpus),
        "mid_round": sum(not r["pre_round"] for r in corpus),
        "wish": sum(bool(r["game"].wish) for r in corpus),
        "trick": sum(bool(r["game"].trick) for r in corpus),
        "lead": sum(not r["game"].trick and not r["pre_round"] for r in corpus),
        "tichu_call": sum(any(r["game"].tichu_calls) for r in corpus),
        "grand_call": sum(any(r["game"].grand_tichu_calls) for r in corpus),
        "played": sum(any(r["game"].played_by) for r in corpus),
        "no_schupfs": sum(not any(r["game"].schupfs[0]) for r in corpus),
        "bomb": sum(any(v >= 4 for v in _counts(r["game"].cards[r["seat"]]).values())
                    for r in corpus),
    }
    for name, count in seen.items():
        assert count > 0, f"corpus never reached {name}: {seen}"
    types = {trick_scalars(r["game"])[0] for r in corpus}
    assert types >= {0, 1, 2, 3}, types      # bombs and long combos are rarer


def _counts(cards) -> dict:
    out: dict = {}
    for card in cards:
        v = card_rank(card)
        out[v] = out.get(v, 0) + 1
    return out


# ------------------------------------------------------------- the pre-round

def test_pre_round_encoders_neutralise_the_trick_owner(corpus):
    """``pre_round_state`` without the mutation.

    The reference points ``trick_owner`` at the seat being encoded and leaves it
    there, which is why the perfect-information state had to be taken afterwards.
    Here it is an argument, so the same two vectors come out of a state whose
    ``trick_owner`` is whatever it was.
    """
    rows = [r for r in corpus if r["pre_round"]][:64]
    assert rows, "corpus has no pre-round decisions"
    games = [copy.deepcopy(r["game"]) for r in rows]
    for game in games:
        game.trick_owner = 3      # anything but the seat, to prove it is ignored
    state = batch_from_games(games)
    seat = seat_column(rows)

    obs = TS.encode_pre_round_state(state, seat).numpy()
    pstate = TS.encode_pre_round_perfect_state(state, seat).numpy()
    for row, got, got_p in zip(rows, obs, pstate):
        assert not mismatch(got, row["obs"], STATE_BLOCKS), mismatch(
            got, row["obs"], STATE_BLOCKS)
        assert not mismatch(got_p, row["pstate"], PERFECT_BLOCKS), mismatch(
            got_p, row["pstate"], PERFECT_BLOCKS)


def test_head_inputs_match_what_the_reference_feeds_each_head(corpus):
    """What Phase 5 will actually hand the four networks.

    ``head_input`` is the last step between an encoder and a forward pass, and
    for the schupf head it is a *gather*: 141 of the 245 dims, dropping
    everything about a round that has not started.  Slicing the batched vector
    has to land on the same numbers.
    """
    from tichubot.env.env import head_input
    from tichubot.rl.models.schupfen import SCHUPF_FEATURE_IDX

    for kind in ("grand", "schupf", "tichu", "play"):
        rows = [r for r in corpus if r["kind"] == kind][:48]
        assert rows, f"corpus has no {kind} decisions"
        state = batch_from_games([r["game"] for r in rows])
        seat = seat_column(rows)
        encoder = TS.encode_pre_round_state if rows[0]["pre_round"] else TS.encode_state
        got = encoder(state, seat).numpy()
        if kind == "schupf":
            got = got[:, SCHUPF_FEATURE_IDX]
        for row, vec in zip(rows, got):
            want = head_input(kind, copy.deepcopy(row["game"]), row["seat"])
            assert vec.shape == want.shape, kind
            assert np.allclose(vec, want, rtol=RTOL, atol=0.0), (
                kind, np.flatnonzero(~np.isclose(vec, want, rtol=RTOL, atol=0.0))[:8])


def test_pre_round_leaves_the_state_untouched():
    """The point of the argument: no encoder writes to the batch it reads."""
    games = [make_game(deal(3), trick_owner=2)]
    state = batch_from_games(games)
    before = state.clone()
    TS.encode_pre_round_state(state, 0)
    TS.encode_perfect_state(state, 0)
    assert torch.equal(state.trick_owner, before.trick_owner)
    assert torch.equal(state.hands, before.hands)


# --------------------------------------------------------- synthetic states

def test_every_seat_of_a_real_deal_matches():
    for seed in range(6):
        hands = deal(seed)
        t = make_game(hands, trick=[["G5", "S5"]], trick_owner=2, wish="K")
        t.played_by = [["G2"], ["S3", "B3"], [], ["R4", "R5", "R6"]]
        t.tichu_calls = [1, 0, 0, 1]
        t.grand_tichu_calls = [0, 0, 1, 0]
        for card in ("G2", "S3", "B3", "R4", "R5", "R6"):
            for seat in range(4):
                if card in t.cards[seat]:
                    t.cards[seat].remove(card)
        obs, pstate = encode_pair([t] * 4, range(4))
        for seat in range(4):
            want = get_state(t, seat)
            assert not mismatch(obs[seat], want, STATE_BLOCKS), mismatch(
                obs[seat], want, STATE_BLOCKS)
            want_p = get_perfect_information_state(t, seat)
            assert not mismatch(pstate[seat], want_p, PERFECT_BLOCKS), mismatch(
                pstate[seat], want_p, PERFECT_BLOCKS)


TRICKS = [
    [],                                               # leading
    [["GA"]],                                         # single
    [["GK"], ["Ph"]],                                 # Phoenix half a rank up
    [["Dr"]],                                         # the Dragon
    [["G5", "S5"]],                                   # pair
    [["G5", "S5", "B5"]],                             # triple
    [["G5", "S5", "B5", "G7", "S7"]],                 # full house
    [["G5", "S6", "B7", "R8", "G9"]],                 # straight
    [["G5", "S5", "G6", "S6"]],                       # pair straight
    [["G7", "S7", "B7", "R7"]],                       # four-bomb
    [["G2", "G3", "G4", "G5", "G6"]],                 # straight flush
]


def test_every_trick_type_matches():
    """The 234:245 tail over every combo type, including the Phoenix resolution."""
    games = [make_game(deal(seed % 4), trick=trick, trick_owner=1)
             for seed, trick in enumerate(TRICKS)]
    obs, pstate = encode_pair(games, [0] * len(games))
    seen = set()
    for game, got, got_p in zip(games, obs, pstate):
        seen.add(trick_scalars(game)[0])
        want = get_state(game, 0)
        assert not mismatch(got, want, STATE_BLOCKS), (
            game.trick, mismatch(got, want, STATE_BLOCKS))
        want_p = get_perfect_information_state(game, 0)
        assert not mismatch(got_p, want_p, PERFECT_BLOCKS), (
            game.trick, mismatch(got_p, want_p, PERFECT_BLOCKS))
    assert seen == set(range(9))


EDGE_HANDS = [
    [],                                                    # out of cards
    ["Hu", "Dr", "Ph", "Ma"],                              # only specials
    ["Ph"],                                                # the Phoenix alone
    [f"{s}{r}" for r in ("5", "9", "K") for s in "GSBR"],  # three four-bombs
    ["G2", "G3", "G4", "G5", "G6"],                        # a bare straight
    ["Ma", "S2", "B3", "R4", "G5", "Ph"],                  # Mahjong + Phoenix run
    CARD_ORDER[:14],
]


@pytest.mark.parametrize("hand", EDGE_HANDS, ids=range(len(EDGE_HANDS)))
@pytest.mark.parametrize("wish", ["", "K"])
def test_edge_hands_match(hand, wish):
    game = make_game([hand], wish=wish)
    obs, pstate = encode_pair([game], [0])
    want = get_state(game, 0)
    assert not mismatch(obs[0], want, STATE_BLOCKS), mismatch(obs[0], want, STATE_BLOCKS)
    want_p = get_perfect_information_state(game, 0)
    assert not mismatch(pstate[0], want_p, PERFECT_BLOCKS), mismatch(
        pstate[0], want_p, PERFECT_BLOCKS)


def test_missing_schupfs_encode_as_zero():
    """Before the exchange the column is -1, and the reference's ``NO_SCHUPFS``
    of empty strings lands on ``VALUE_TO_IDX.get("", 0)`` — both are 0.0."""
    game = make_game([deal(1)[0]], schupfs=[["", "", ""] for _ in range(4)])
    obs, pstate = encode_pair([game], [0])
    assert obs[0][SCHUPF_SLICE][0] == 0.0
    assert pstate[0][PC.SCHUPF_SLICE][0] == 0.0
    assert obs[0][SCHUPF_SLICE][0] == get_state(game, 0)[SCHUPF_SLICE][0]


def test_every_wish_rank_matches():
    """All 14 wish ranks plus no wish, against the 14-hot the reference builds."""
    ranks = [""] + [ORDER[ri] for ri in range(1, 15)]
    games = [make_game(deal(2), wish=rank) for rank in ranks]
    obs, pstate = encode_pair(games, [0] * len(games))
    for rank, game, got, got_p in zip(ranks, games, obs, pstate):
        assert list(got[WISH_SLICE]) == list(get_state(game, 0)[WISH_SLICE]), rank
        assert list(got_p[PC.WISH_SLICE]) == list(
            get_perfect_information_state(game, 0)[PC.WISH_SLICE]), rank
    assert obs[0][WISH_SLICE].sum() == 0.0        # no wish is all-zero
    assert obs[1:, WISH_SLICE].sum() == len(ranks) - 1


def test_rotating_all_seats_leaves_both_vectors_unchanged():
    """No absolute seat leaks: the same relative situation encodes identically."""
    hands = deal(7)
    base = make_game(hands, trick=[["G5", "S5"]], trick_owner=2, wish="K")
    base.schupfs = [[f"{c}{i + 2}" for c in "GSB"] for i in range(4)]
    base.tichu_calls = [1, 0, 0, 1]
    base.grand_tichu_calls = [0, 0, 1, 0]

    def rotate(t, k):
        r = make_game([[] for _ in range(4)])
        for attr in ("cards", "played_by", "schupfs", "tichu_calls",
                     "grand_tichu_calls"):
            setattr(r, attr, [getattr(t, attr)[(i - k) % 4] for i in range(4)])
        r.trick = [list(p) for p in t.trick]
        r.trick_owner = (t.trick_owner + k) % 4
        r.wish = t.wish
        return r

    ref_obs, ref_pstate = encode_pair([base] * 4, range(4))
    for k in (1, 2, 3):
        turned = rotate(base, k)
        obs, pstate = encode_pair([turned] * 4, [(p + k) % 4 for p in range(4)])
        assert np.array_equal(obs, ref_obs), k
        assert np.array_equal(pstate, ref_pstate), k


def test_rounds_are_independent():
    """Batching must not leak: a mixed batch equals the one-round answers.

    Different seats, different tricks, different wishes, one kernel each — which
    is the point of the encoders and also the way a broadcast bug would hide.
    """
    games = [make_game(deal(i), trick=TRICKS[i % len(TRICKS)], trick_owner=i % 4,
                       wish="7" if i % 3 else "")
             for i in range(12)]
    seats = [i % 4 for i in range(len(games))]
    obs, pstate = encode_pair(games, seats)
    for i, game in enumerate(games):
        alone_obs, alone_pstate = encode_pair([game], [seats[i]])
        assert np.array_equal(alone_obs[0], obs[i]), i
        assert np.array_equal(alone_pstate[0], pstate[i]), i


# -------------------------------------------------- the combo-availability block

def hand_from_rank_mask(mask: int, with_phoenix: bool) -> list[str]:
    """One card per rank bit set in *mask*, plus the Phoenix on request."""
    hand = [("Ma" if ORDER[ri] == "Ma" else f"G{ORDER[ri]}")
            for ri in range(1, 15) if mask >> ri & 1]
    return hand + (["Ph"] if with_phoenix else [])


@pytest.mark.parametrize("with_phoenix", [False, True])
def test_combo_availability_over_its_whole_input_space(with_phoenix):
    """All 2**14 rank subsets, batched, against the reference's own block.

    The straight flag depends only on (which ranks the hand holds, whether it
    holds the Phoenix), so this is the entire input space rather than a sample of
    it — the same sweep ``test_state_combo_avail.py`` runs on the CPU path.
    """
    hands = [hand_from_rank_mask(mask << 1, with_phoenix) for mask in range(1 << 14)]
    counts = TS._value_counts(
        torch.from_numpy(np.array([cards_mask(h) for h in hands])))
    flags, bombs = TS._combo_availability(counts)

    got = flags.numpy()
    for row, hand in enumerate(hands):
        want, want_bombs = _combo_availability(_counts(hand))
        if not np.array_equal(got[row], np.array(want, dtype=np.float32)):
            pytest.fail(f"hand={hand}\nmissing={np.flatnonzero(got[row] != want)[:8]}")
        assert int(bombs[row]) == want_bombs
    assert set(got[:, 0::4].flatten()) == {0.0, 1.0}    # the flag is not constant


def test_combo_availability_lands_in_its_slice():
    """The block is checked in isolation above; this says it is wired in."""
    hand = [f"{s}{r}" for r in ("5", "9") for s in "GSBR"] + ["G2", "G3", "G4"]
    game = make_game([hand])
    obs, pstate = encode_pair([game], [0])
    want, want_bombs = _combo_availability(_counts(hand))
    assert list(obs[0][COMBO_AVAIL_SLICE]) == want
    assert list(pstate[0][PC.COMBO_AVAIL_SLICE]) == want
    assert obs[0][BOMB_COUNT_SLICE][0] == pytest.approx(want_bombs / 3.0)
    assert pstate[0][PC.BOMB_COUNT_SLICE][0] == pytest.approx(want_bombs / 3.0)


def test_windows_are_the_reference_windows():
    """``WINDOWS`` is built from ``_WINDOW_MASKS``; this reads it back."""
    assert TS.WINDOWS.shape == (10, len(VALUE_ORDER))
    for w, mask in enumerate(_WINDOW_MASKS):
        ranks = [VALUE_ORDER[v] for v in np.flatnonzero(TS.WINDOWS[w])]
        assert ranks == [ORDER[ri] for ri in range(16) if mask >> ri & 1]
        assert len(ranks) == TS.WINDOW_LEN


def test_span_deliberately_includes_windows_not_containing_the_value():
    """The quirk the checkpoints were trained on, pinned on the tensor table.

    ``_AVAIL_ROWS`` scans ``[v-9, v]``, not ``[v-4, v]``, so the Ace scans windows
    5..10 and five of those end below the Ace.  The flag means "this hand holds a
    run at or below this value"; do not "fix" the span.
    """
    for v, (span, is_regular) in enumerate(_AVAIL_ROWS):
        assert bool(TS.REGULAR[v]) == is_regular
        if span is None:
            assert not TS.STRAIGHT_ELIGIBLE[v]
            assert TS.AVAIL_SPAN[v].sum() == 0
            continue
        assert TS.STRAIGHT_ELIGIBLE[v]
        assert list(np.flatnonzero(TS.AVAIL_SPAN[v])) == list(range(*span))

    ace = VALUE_ORDER.index("A")
    starts = [w + 1 for w in np.flatnonzero(TS.AVAIL_SPAN[ace])]
    assert starts == list(range(5, 11))
    assert [ws for ws in starts if ws + 4 < STRAIGHT_RANKS["A"]] == [5, 6, 7, 8, 9]


# --------------------------------------------------------- shapes and reporting

def test_shapes_and_dtypes():
    state = batch_from_games([make_game(deal(0)) for _ in range(3)])
    obs = TS.encode_state(state, 0)
    pstate = TS.encode_perfect_state(state, 0)
    assert obs.shape == (3, STATE_DIM) and obs.dtype == torch.float32
    assert pstate.shape == (3, PERFECT_STATE_DIM) and pstate.dtype == torch.float32
    assert PERFECT_STATE_DIM == PC.PERFECT_INFORMATION_CRITIC_STATE_DIM
    # An int seat is the whole batch; a column is one seat per round.
    assert torch.equal(obs, TS.encode_state(state, torch.zeros(3, dtype=torch.int8)))


def test_blocks_tile_both_layouts():
    """The reporter can only name a block if the blocks cover the vector."""
    for blocks, dim in ((STATE_BLOCKS, STATE_DIM), (PERFECT_BLOCKS, PERFECT_STATE_DIM)):
        covered = sorted(i for _, span in blocks for i in range(span.start, span.stop))
        assert covered == list(range(dim))


def test_the_reporter_names_the_block():
    """A reporter that cannot fail says nothing about the failures it reports."""
    want = np.zeros(STATE_DIM, dtype=np.float32)
    got = want.copy()
    got[COMBO_AVAIL_SLICE.start + 3] = 1.0
    message = mismatch(got, want, STATE_BLOCKS)
    assert "combo_avail" in message and str(COMBO_AVAIL_SLICE.start + 3) in message
    assert mismatch(want, want, STATE_BLOCKS) == ""
    # Inside the tolerance is not a mismatch; outside it is.
    near = want.copy()
    near[0] = 1.0
    assert mismatch(near, want, STATE_BLOCKS)


# --------------------------------------------------------------------- device

@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_agrees_with_cpu():
    games = [make_game(deal(i), trick=TRICKS[i % len(TRICKS)], trick_owner=i % 4,
                       wish="7" if i % 2 else "") for i in range(16)]
    state = batch_from_games(games)
    seat = torch.tensor([i % 4 for i in range(len(games))], dtype=torch.int8)
    gpu = BatchState(**{f: getattr(state, f).cuda()
                        for f in state.__dataclass_fields__})
    assert torch.equal(TS.encode_state(state, seat),
                       TS.encode_state(gpu, seat.cuda()).cpu())
    assert torch.equal(TS.encode_perfect_state(state, seat),
                       TS.encode_perfect_state(gpu, seat.cuda()).cpu())
