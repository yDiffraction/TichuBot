"""Tests for the static move table.

The oracle throughout is ``enumerate_legal_actions`` on the unmodified engine:
for a hand, the templates the table marks affordable — instantiated into
CanonicalActions — must be exactly the set the reference enumerates.  Set
equality, not sequence equality: candidate order is not load-bearing, because
ScorerStack scores each candidate independently under a segment softmax.

Sample size is a few hundred hands so the suite stays fast.  Set
``TICHU_TABLE_HANDS`` to soak it over millions before trusting the table for
Phase 3::

    TICHU_TABLE_HANDS=200000 pytest tests/test_actions/test_table.py -k oracle
"""
import os
import random

import numpy as np
import pytest

from tichubot.actions import table as T
from tichubot.actions.canonical import PASS_ACTION
from tichubot.actions.encode import canonical_to_vector
from tichubot.actions.enumerate import _CT_MAP, enumerate_legal_actions
from tichubot.game.cards import CARD_ORDER, CARD_TO_IDX, ORDER, WISH_RANKS
from tichubot.game.engine import Tichu, detect_combo, trick_top_rank

HANDS = int(os.environ.get("TICHU_TABLE_HANDS", "300"))


@pytest.fixture(scope="module")
def table():
    return T.get_move_table()


def lead_ref(hand: list[str]) -> set:
    t = Tichu()
    t.cards[0] = list(hand)
    return set(enumerate_legal_actions(t, 0))


def follow_ref(hand: list[str], trick: list[list[str]]) -> set:
    t = Tichu()
    t.cards[0] = list(hand)
    t.trick = [list(play) for play in trick]
    t.trick_owner = 1
    return set(enumerate_legal_actions(t, 0)) - {PASS_ACTION}


def trick_context(trick: list[list[str]]) -> tuple[int, int, int]:
    """(combo type, doubled resolved rank, length) — what the driver stores."""
    combo, _, length = detect_combo(trick[-1])
    return _CT_MAP[combo], 2 * trick_top_rank(trick), length


def deal(rng: random.Random, n: int = 14) -> list[str]:
    return rng.sample(CARD_ORDER, n)


def seat(cards: list[str]) -> Tichu:
    t = Tichu()
    t.cards[0] = list(cards)
    return t


def report(hand, ref, got) -> str:
    missing = sorted(ref - got, key=lambda a: a.sort_key())
    extra = sorted(got - ref, key=lambda a: a.sort_key())
    return (
        f"hand={sorted(hand)}\n"
        f"missing={missing[:5]}\n"
        f"extra={extra[:5]}"
    )


# ------------------------------------------------------------------ structure

def test_shapes_and_dtypes(table):
    m = len(table)
    assert table.take.shape == (m, T.N_VALUES) and table.take.dtype == np.int8
    assert table.pos.shape == (m, T.N_VALUES) and table.pos.dtype == np.uint8
    assert table.card_mask.shape == (m, 56) and table.card_mask.dtype == bool
    assert table.feat34.shape == (m, 34)
    assert table.beat.shape == (9, 9)
    assert table.wish_rows.shape == (table.n_base, 15)
    assert 0 < table.n_base <= m


def test_family_counts(table):
    """The families are fixed-size; a change here changes the action universe."""
    base = table.family[:table.n_base]
    counts = {name: int((base == fam).sum())
              for fam, name in enumerate(T.FAMILY_NAMES)}
    assert counts == {
        "pass": 1,
        "single": 56,            # one per physical card — singles are suit-specific
        "pair": 26,              # 13 ranks x {natural, Phoenix}
        "triple": 26,
        "bomb4": 13,
        "full_house": 390,       # 468 generated, 78 Phoenix-triple pairs collapse
        "straight": 495,         # 55 plain + 45 swapped + 395 Phoenix
        "pair_straight": 520,
        "bomb_straight": 180,    # 4 suits x 45 windows
    }


def test_take_and_pos_agree(table):
    """TAKE is the affordability requirement; POS is which copies get taken."""
    for tid in range(len(table)):
        for v in range(T.N_VALUES):
            bits = int(table.pos[tid, v])
            need = int(table.take[tid, v])
            if table.needs_card_mask[tid]:
                assert bits == 0  # suit is the identity; POS would be a lie
                continue
            assert need == (0 if bits == 0 else bits.bit_length())
            assert bits >> 4 == 0


def test_cards_taken_matches_combo_length(table):
    for tid in range(len(table)):
        taken = (
            int(table.card_mask[tid].sum())
            if table.needs_card_mask[tid]
            else sum(int(table.pos[tid, v]).bit_count() for v in range(T.N_VALUES))
        )
        assert taken == int(table.combo_length[tid])


def test_pass_is_row_zero(table):
    assert table.family[0] == T.FAM_PASS
    assert table.combo_type[0] == 0
    assert not table.take[0].any() and not table.pos[0].any()
    assert (table.family[1:] != T.FAM_PASS).all()


def test_bombs_never_carry_the_phoenix(table):
    bombs = np.isin(table.combo_type, (7, 8))
    assert not table.pos[bombs, T.V_PH].any()
    assert not table.card_mask[bombs][:, CARD_TO_IDX["Ph"]].any()


def test_feature_tail_matches_the_encoder(table):
    """The 34 non-card dims must be what canonical_to_vector would produce."""
    hand = CARD_ORDER[:]  # every card: instantiates every template
    for tid in range(len(table)):
        action = T.instantiate(tid, hand)
        assert np.array_equal(table.feat34[tid], canonical_to_vector(action)[56:])


def test_affordability_matmul_matches_the_comparison(table):
    """X @ Y.T == 17 is the form Phase 3 runs on device."""
    rng = random.Random(0)
    y = table.y_matrix(np.float32)
    for _ in range(20):
        counts = T.value_counts(deal(rng))
        x = np.zeros(T.N_VALUES * 5, dtype=np.float32)
        for v in range(T.N_VALUES):
            x[5 * v: 5 * v + int(counts[v]) + 1] = 1.0
        assert np.array_equal((x @ y.T) == T.N_VALUES, np.all(counts >= table.take, axis=1))


# ------------------------------------------------------------- mahjong wishes

def test_mahjong_expansion(table):
    """96 base moves contain the Mahjong; each gets one row per wish rank."""
    ma_bases = np.flatnonzero(table.take[:table.n_base, T.V_MA] > 0)
    assert len(ma_bases) == 96
    assert len(table) == table.n_base + 96 * 14

    assert np.array_equal(table.wish_rows[:, 0], np.arange(table.n_base))
    non_ma = np.setdiff1d(np.arange(table.n_base), ma_bases)
    assert (table.wish_rows[non_ma, 1:] == -1).all()

    for base in ma_bases:
        rows = table.wish_rows[base, 1:]
        assert (rows > 0).all()
        assert np.array_equal(table.mahjong_wish[rows],
                              [ORDER.index(r) for r in WISH_RANKS])
        # Everything except the wish is inherited from the base row.
        assert (table.base_id[rows] == base).all()
        assert np.array_equal(table.take[rows], np.tile(table.take[base], (14, 1)))
        assert (table.combo_rank[rows] == table.combo_rank[base]).all()
    assert table.mahjong_wish[:table.n_base].max() == -1


# -------------------------------------------------------------- the lead oracle

def test_lead_matches_enumerator_on_full_deals(table):
    rng = random.Random(12345)
    seen_families = set()
    for _ in range(HANDS):
        hand = deal(rng)
        got = T.lead_actions(hand)
        assert len(got) == len(set(got)), f"duplicate candidates: {sorted(hand)}"
        ref = lead_ref(hand)
        assert ref == set(got), report(hand, ref, set(got))
        seen_families |= {int(table.family[t]) for t in T.affordable_template_ids(hand)}
    # A sample that never produced a bomb would prove very little.
    assert seen_families == set(range(1, 9)), seen_families


def test_lead_matches_enumerator_on_partial_hands():
    """Short hands are the end of a round, and they are where the corner cases
    live — one card left, a lone Phoenix, a hand that is only specials."""
    rng = random.Random(999)
    for _ in range(HANDS):
        hand = deal(rng, rng.randint(1, 13))
        ref = lead_ref(hand)
        got = set(T.lead_actions(hand))
        assert ref == got, report(hand, ref, got)


ADVERSARIAL_HANDS = [
    # A monochrome canonical straight: detect_combo reads the canonical picks as
    # a straight-flush bomb, and the reference offers a suit-swapped variant.
    ["G2", "G3", "G4", "G5", "G6", "S3"],
    # Monochrome with no second copy anywhere: the swap is impossible, so only
    # the bomb reading survives.
    ["G2", "G3", "G4", "G5", "G6"],
    # Monochrome six-window where the only second copy is at the top.
    ["G2", "G3", "G4", "G5", "G6", "G7", "S7"],
    # Phoenix everywhere: pairs, triples, both full-house shapes, straight gaps.
    ["Ph", "G5", "S5", "G6", "S6", "G7", "G8", "G9"],
    # Mahjong-bearing straights, which expand into 15 actions each.
    ["Ma", "S2", "B3", "R4", "G5", "Ph"],
    # Four bombs and a straight flush at once.
    ["G7", "S7", "B7", "R7", "G8", "G9", "G10", "GB", "GD"],
    # Dog, Dragon, Phoenix, Mahjong together.
    ["Hu", "Dr", "Ph", "Ma"],
    # Long pair straight with a Phoenix that could complete any of the pairs.
    ["G5", "S5", "G6", "S6", "G7", "S7", "G8", "Ph"],
    # Every copy of one rank plus a Phoenix: bomb, triple, pair, and the
    # Phoenix variants that mean giving up the bomb.
    ["G9", "S9", "B9", "R9", "Ph"],
    # Ace-high straight and the Phoenix extension above it (rank clamps at 14).
    ["G10", "SB", "BD", "RK", "GA", "Ph"],
]


@pytest.mark.parametrize("hand", ADVERSARIAL_HANDS, ids=range(len(ADVERSARIAL_HANDS)))
def test_lead_matches_enumerator_on_adversarial_hands(hand):
    ref = lead_ref(hand)
    got = set(T.lead_actions(hand))
    assert ref == got, report(hand, ref, got)


def test_monochrome_straight_becomes_a_bomb_not_a_straight():
    """The trap in one assertion: the canonical picks of G2-G6 are all green, so
    the only five-card action is the bomb, plus the swapped plain straight the
    second copy of the 3 makes possible."""
    hand = ["G2", "G3", "G4", "G5", "G6", "S3"]
    five = [a for a in T.lead_actions(hand) if a.combo_length == 5]
    by_type = sorted((a.combo_type, tuple(CARD_ORDER[i] for i in a.cards)) for a in five)
    assert by_type == [
        # the straight uses the second copy of the 3; cards are index-sorted
        (5, ("G2", "G4", "G5", "G6", "S3")),
        (8, ("G2", "G3", "G4", "G5", "G6")),   # straight-flush bomb
    ]


# ------------------------------------------------------------ the beat matrix

def test_follow_matches_enumerator(table):
    """The 9x9 rule matrix plus half-rank comparison, against every trick type."""
    rng = random.Random(4242)
    seen_types = set()
    for _ in range(HANDS):
        deck = CARD_ORDER[:]
        rng.shuffle(deck)
        hand, other = deck[:14], deck[14:28]
        lead = rng.choice(seat(other).get_moves([], 0))
        if lead == ["Hu"]:
            continue  # the Dog never sits on a trick
        trick = [lead]
        if len(lead) == 1 and lead[0] != "Dr" and "Ph" in other:
            # A Phoenix on top is worth half a rank above the card below it.
            trick.append(["Ph"])
        ctx = trick_context(trick)
        seen_types.add(ctx[0])
        ref = follow_ref(hand, trick)
        got = set(T.follow_actions(hand, *ctx))
        assert ref == got, f"trick={trick}\n{report(hand, ref, got)}"
    assert seen_types == set(range(1, 9)), seen_types


FOLLOW_CASES = [
    # A Phoenix answers anything but the Dragon, including an Ace.
    (["Ph"], [["GA"]], True),
    (["Ph"], [["Dr"]], False),
    # ... and once it is on the trick, only a card above the one *under* it wins.
    (["GA"], [["GK"], ["Ph"]], True),
    (["G2"], [["GK"], ["Ph"]], False),
    # A leading Phoenix ranks just above the Mahjong, so any normal card beats it.
    (["G2"], [["Ph"]], True),
    # The Dog can never be played as an answer.
    (["Hu"], [["G2"]], False),
    # Any straight flush beats a four-bomb; a four-bomb never beats one.
    (["G2", "G3", "G4", "G5", "G6"], [["S7", "B7", "R7", "G7"]], True),
    (["S7", "B7", "R7", "G7"], [["G2", "G3", "G4", "G5", "G6"]], False),
    # Straight flushes: longer wins outright, otherwise higher rank.
    (["S2", "S3", "S4", "S5", "S6", "S7"], [["G9", "G10", "GB", "GD", "GK"]], True),
]


@pytest.mark.parametrize("hand,trick,playable", FOLLOW_CASES)
def test_beat_rules_named_cases(hand, trick, playable):
    got = T.follow_actions(hand, *trick_context(trick))
    assert bool(got) == playable
    assert follow_ref(hand, trick) == set(got)


def test_free_lead_row_allows_every_type_but_pass(table):
    assert table.beat[0, 0] == T.BEAT_NEVER
    assert (table.beat[0, 1:] == T.BEAT_ALWAYS).all()
    assert (table.beat[:, 0] == T.BEAT_NEVER).all()


def test_phoenix_single_sits_half_a_rank_above_the_ace(table):
    ace = next(t for t in range(len(table))
               if table.family[t] == T.FAM_SINGLE
               and table.card_mask[t].sum() == 0
               and table.combo_rank[t] == 14 and table.phoenix_role[t] == 0)
    phoenix = next(t for t in range(len(table))
                   if table.family[t] == T.FAM_SINGLE and table.phoenix_role[t] == 1)
    dragon = next(t for t in range(len(table))
                  if table.family[t] == T.FAM_SINGLE and table.combo_rank[t] == 15)
    assert table.beat_rank2[ace] < table.beat_rank2[phoenix] < table.beat_rank2[dragon]


# ------------------------------------------------------------------- the cache

def test_cache_roundtrips(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "CACHE_DIR", tmp_path)
    built = T.build_move_table()
    path = T._cache_path(built.source_hash)
    T._save(built, path)

    loaded = T._load(path, built.source_hash)
    assert loaded is not None
    for field in T.fields(T.MoveTable):
        a, b = getattr(built, field.name), getattr(loaded, field.name)
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and np.array_equal(a, b), field.name
        else:
            assert a == b, field.name

    # A source edit must miss rather than silently hand back a stale table.
    assert T._load(path, "0" * 16) is None
