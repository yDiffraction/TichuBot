"""M1: legal sets and action vectors vs ``enumerate_legal_actions`` /
``canonical_to_vector`` at real decision points and adversarial hands."""
import os
import random

import jax
import numpy as np
import pytest

from tichubot.actions.canonical import CanonicalAction
from tichubot.actions.encode import canonical_to_vector
from tichubot.actions.enumerate import enumerate_legal_actions
from tichubot.game.cards import CARD_ORDER, RANK_TO_RI
from tichubot.game.engine import Tichu
from tichubot_jax.actions import moves as M
from tichubot_jax.debug import assert_no_recompile, checkified
from tichubot_jax.tables import MAX_CANDIDATES

from tests_jax import oracle as O

ROUNDS = int(os.environ.get("TICHU_JAX_MOVE_ROUNDS", "24"))


@jax.jit
def _enumerate(hands, tt, tr, tl, wish):
    ids, count = M.enumerate_moves(hands, tt, tr, tl, wish, MAX_CANDIDATES)
    return ids, count


@jax.jit
def _expand(hands, ids):
    cards = M.materialise(hands, ids)
    return cards, M.candidate_fields(ids), M.action_features(hands, ids, cards)


def run(hands, tt, tr, tl, wish):
    """Enumerate, trim to the batch's widest set, materialise; all numpy."""
    ids, count = _enumerate(hands, tt, tr, tl, wish)
    width = max(2, int(count.max()))
    ids = ids[:, :width]
    cards, fields, feats = _expand(hands, ids)
    return (np.asarray(ids), np.asarray(count), np.asarray(cards),
            {k: np.asarray(v) for k, v in fields.items()}, np.asarray(feats))


def decode(ids, cards, fields, row) -> list[CanonicalAction]:
    return [
        CanonicalAction(
            cards=tuple(int(i) for i in np.flatnonzero(cards[row, s])),
            combo_type=int(fields["combo_type"][row, s]),
            combo_length=int(fields["combo_length"][row, s]),
            combo_rank=int(fields["combo_rank"][row, s]),
            phoenix_role=int(fields["phoenix_role"][row, s]),
            phoenix_substitute_rank=int(fields["phoenix_substitute_rank"][row, s]),
            mahjong_wish=int(fields["mahjong_wish"][row, s]),
            dragon_recipient=-1,
        )
        for s in np.flatnonzero(ids[row] >= 0)
    ]


def batch(cases):
    """cases: (hand list[str], trick list[list[str]], wish str) -> run() inputs."""
    hands = np.array([O.cards_mask(h) for h, _, _ in cases])
    ctx = []
    for _, trick, _ in cases:
        t = Tichu()
        t.trick = [list(p) for p in trick]
        ctx.append(O.trick_scalars(t))
    ctx = np.array(ctx, np.int32).reshape(-1, 3)
    wish = np.array([RANK_TO_RI[w] if w else -1 for _, _, w in cases], np.int32)
    return hands, ctx[:, 0], ctx[:, 1], ctx[:, 2], wish


def reference(hand, trick, wish=""):
    t = Tichu()
    t.cards[0] = list(hand)
    t.trick = [list(p) for p in trick]
    t.trick_owner = 1 if trick else 0
    t.wish = wish
    return enumerate_legal_actions(t, 0)


def check(cases):
    ids, count, cards, fields, feats = run(*batch(cases))
    for row, (hand, trick, wish) in enumerate(cases):
        ref = reference(hand, trick, wish)
        got = decode(ids, cards, fields, row)
        assert len(got) == int(count[row])
        assert set(got) == set(ref), (
            f"hand={hand} trick={trick} wish={wish}\n"
            f"missing={sorted(set(ref) - set(got), key=lambda a: a.sort_key())[:4]}\n"
            f"extra={sorted(set(got) - set(ref), key=lambda a: a.sort_key())[:4]}")
        assert len(set(got)) == len(got), "duplicate candidate"
        for s, a in enumerate(got):
            np.testing.assert_array_equal(feats[row, s], canonical_to_vector(a))
        assert not feats[row, len(got):].any(), "padding rows must be zero"


# ------------------------------------------------------------------ corpus

@pytest.fixture(scope="module")
def corpus():
    rows = []
    for seed in range(ROUNDS):
        r = O.play_round(seed, O.NpHashChooser(), snapshots=True)
        for d in r.decisions:
            if d["kind"] == "play":
                g = d["game"]
                rows.append((list(g.cards[d["seat"]]), [list(p) for p in g.trick], g.wish))
    return rows


def test_corpus_legal_sets_and_features_match(corpus):
    check(corpus)


def test_corpus_covers_the_cases_that_matter(corpus):
    assert any(w for _, _, w in corpus), "no outstanding wish"
    assert any("Ma" in h and not t for h, t, _ in corpus), "no Mahjong lead"
    assert any("Ph" in h and t for h, t, _ in corpus), "no Phoenix follow"
    assert sum(1 for _, t, _ in corpus if t) > len(corpus) // 3


ADVERSARIAL_HANDS = [
    ["G2", "G3", "G4", "G5", "G6", "S3"],
    ["G2", "G3", "G4", "G5", "G6"],
    ["G2", "G3", "G4", "G5", "G6", "G7", "S7"],
    ["G2", "G3", "G4", "G5", "G6", "G7", "G8", "S4", "SD"],
    ["Ph", "G5", "S5", "G6", "S6", "G7", "G8", "G9"],
    ["Ma", "S2", "B3", "R4", "G5", "Ph"],
    ["G7", "S7", "B7", "R7", "G8", "G9", "G10", "GB", "GD"],
    ["Hu", "Dr", "Ph", "Ma"],
    ["G5", "S5", "G6", "S6", "G7", "S7", "G8", "Ph"],
    ["G9", "S9", "B9", "R9", "Ph"],
    ["G10", "SB", "BD", "RK", "GA", "Ph"],
    ["Ma", "Ph", "G2", "G3", "G4", "G5", "G6", "G7", "GB", "GD", "GK", "R8", "R9", "B10"],
]

TRICKS = [
    [["GA"]], [["GK"], ["Ph"]], [["G5", "S5"]], [["G5", "S5", "B5"]],
    [["G5", "S5", "B5", "G7", "S7"]], [["G5", "S6", "B7", "R8", "G9"]],
    [["G5", "S5", "G6", "S6"]], [["G7", "S7", "B7", "R7"]],
    [["G2", "G3", "G4", "G5", "G6"]],
]


def test_adversarial_leads():
    check([(h, [], "") for h in ADVERSARIAL_HANDS])


def test_every_trick_type_and_wish_on_random_hands():
    rng = random.Random(3)
    cases = []
    for trick in TRICKS:
        used = {c for p in trick for c in p}
        pool = [c for c in CARD_ORDER if c not in used]
        for _ in range(40):
            wish = rng.choice(["", "", "5", "7", "K", "A"])
            cases.append((rng.sample(pool, rng.randint(1, 14)), trick, wish))
    check(cases)


def test_monochrome_straight_emits_the_bomb_and_the_swap():
    hand = ["G2", "G3", "G4", "G5", "G6", "S3"]
    ids, _, cards, fields, _ = run(*batch([(hand, [], "")]))
    five = [a for a in decode(ids, cards, fields, 0) if a.combo_length == 5]
    assert sorted((a.combo_type, tuple(CARD_ORDER[i] for i in a.cards)) for a in five) == [
        (5, ("G2", "G4", "G5", "G6", "S3")),
        (8, ("G2", "G3", "G4", "G5", "G6")),
    ]


def test_max_candidates_hand_fits_and_overflow_is_reported():
    hand = ADVERSARIAL_HANDS[-1]
    hands, tt, tr, tl, wish = batch([(hand, [], "")])
    ids, count = _enumerate(hands, tt, tr, tl, wish)
    assert int(count[0]) == MAX_CANDIDATES - 1
    small, c2 = jax.jit(M.enumerate_moves, static_argnums=5)(hands, tt, tr, tl, wish, 64)
    assert int(c2[0]) > 64
    np.testing.assert_array_equal(np.asarray(small), np.asarray(ids)[:, :64])


def test_compaction_is_sorted_and_padded(corpus):
    ids, count, *_ = run(*batch(corpus[:64]))
    for row in range(len(ids)):
        n = int(count[row])
        assert (np.diff(ids[row, :n]) > 0).all()
        assert (ids[row, n:] == -1).all()


def test_no_recompile_and_no_oob(corpus):
    args = batch(corpus[:32])
    _enumerate(*args)
    with assert_no_recompile():
        _enumerate(*batch(corpus[32:64]))
    checked = checkified(lambda h, a, b, c, w: M.action_features(
        h, M.enumerate_moves(h, a, b, c, w, 128)[0]))
    checked(*args)


def test_matches_the_torch_port_on_random_hands():
    torch = pytest.importorskip("torch")
    from tichubot.actions import tensor_moves as TM

    rng = random.Random(9)
    n = 256
    hands = np.zeros((n, 56), bool)
    for b in range(n):
        hands[b, rng.sample(range(56), rng.randint(1, 14))] = True
    tt = np.array([rng.randrange(9) for _ in range(n)], np.int32)
    tr = np.where(tt > 0, np.array([rng.randint(1, 15) for _ in range(n)]), 0).astype(np.int32)
    tl = np.where(tt > 0, np.array([rng.randint(1, 14) for _ in range(n)]), 0).astype(np.int32)
    wish = np.array([rng.choice([-1] + list(range(1, 15))) for _ in range(n)], np.int32)
    dt = TM.get_device_table("cpu", torch.float32)
    t = lambda x: torch.from_numpy(x)
    want = TM.legal_mask(t(hands), t(tt), t(tr), t(tl), t(wish), dt=dt).numpy()
    got = np.asarray(jax.jit(M.legal_mask)(hands, tt, tr, tl, wish))
    np.testing.assert_array_equal(got, want)
