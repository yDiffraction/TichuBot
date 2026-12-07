"""Differential test for the batched move enumerator.

The oracle is ``enumerate_legal_actions`` on the unmodified engine, reached three
ways, because each isolates a different class of bug:

* against :mod:`tichubot.actions.table`'s plain-Python path, which separates
  *tensor* bugs from *table* bugs — the table is already proven in Phase 1;
* against the reference on synthetic hands and tricks, which is where the
  adversarial cases (monochrome straights, lone Phoenix, Dog) can be aimed;
* against the reference at **real decision points**, harvested by driving
  ``round_generator`` with a random chooser.  That is the roadmap's "set equality
  against the corpus's legal set at every recorded decision", and it is the only
  one of the three that exercises outstanding wishes and pass insertion in the
  combinations the game actually produces.

Set equality throughout, never sequence equality: ``ScorerStack`` scores each
candidate independently under a segment softmax, so only the legal *set* is
load-bearing.

Sample sizes stay small enough for the suite to be fast.  Soak them before
trusting the enumerator for Phase 5::

    TICHU_TENSOR_HANDS=200000 TICHU_TENSOR_ROUNDS=2000 pytest tests/test_actions/test_tensor_moves.py
"""
import os
import random

import numpy as np
import pytest
import torch

from tichubot.actions import table as T
from tichubot.actions import tensor_moves as TM
from tichubot.actions.canonical import PASS_ACTION
from tichubot.actions.enumerate import _CT_MAP, enumerate_legal_actions
from tichubot.game.cards import CARD_ORDER, CARD_TO_IDX, RANK_TO_RI
from tichubot.game.engine import Tichu, detect_combo, trick_top_rank
from tichubot.env.env import round_generator

HANDS = int(os.environ.get("TICHU_TENSOR_HANDS", "256"))
ROUNDS = int(os.environ.get("TICHU_TENSOR_ROUNDS", "40"))

# Every test below enumerates with room to spare; overflow has its own test.
K = TM.MAX_CANDIDATES


# ------------------------------------------------------------------- helpers

def hand_tensor(hands: list[list[str]]) -> torch.Tensor:
    out = torch.zeros(len(hands), 56, dtype=torch.bool)
    for row, hand in enumerate(hands):
        out[row, [CARD_TO_IDX[c] for c in hand]] = True
    return out


def col(values, dtype=torch.int8) -> torch.Tensor:
    return torch.tensor(list(values), dtype=dtype)


def trick_context(trick: list[list[str]]) -> tuple[int, int, int]:
    """(combo type, resolved rank, length) — what ``BatchState`` stores."""
    if not trick:
        return 0, 0, 0
    combo, _, length = detect_combo(trick[-1])
    return _CT_MAP[combo], trick_top_rank(trick), length


def reference(hand: list[str], trick: list[list[str]], wish: str = "") -> set:
    t = Tichu()
    t.cards[0] = list(hand)
    t.trick = [list(play) for play in trick]
    t.trick_owner = 1 if trick else 0
    t.wish = wish
    return set(enumerate_legal_actions(t, 0))


def enumerate_batch(hands, contexts=None, wishes=None, k=K):
    """Run the whole pipeline over a batch and decode it back to actions."""
    n = len(hands)
    contexts = [(0, 0, 0)] * n if contexts is None else contexts
    wishes = [-1] * n if wishes is None else wishes
    tensor = hand_tensor(hands)
    cand = TM.enumerate_moves(
        tensor,
        col(c[0] for c in contexts),
        col(c[1] for c in contexts),
        col(c[2] for c in contexts),
        col(wishes),
        k=k,
    )
    # Materialising costs the padded width, not the real one, so trim to the
    # batch's own maximum first — the usage ``materialise`` documents.
    width = max(2, int(cand.count.max()))
    cand = TM.Candidates(tids=cand.tids[:, :width].contiguous(), count=cand.count)
    return cand, TM.materialise(tensor, cand.tids)


def decoded(cand, cards) -> list[set]:
    return [set(TM.decode_round(cards, cand.tids, row)) for row in range(len(cand))]


def report(hand, ref, got, extra="") -> str:
    missing = sorted(ref - got, key=lambda a: a.sort_key())
    dangling = sorted(got - ref, key=lambda a: a.sort_key())
    return (f"{extra}hand={sorted(hand)}\n"
            f"missing={missing[:5]}\nextra={dangling[:5]}")


def deal(rng: random.Random, n: int = 14) -> list[str]:
    return rng.sample(CARD_ORDER, n)


@pytest.fixture(scope="module")
def dt():
    return TM.get_device_table("cpu")


# ------------------------------------------------------------ the device table

def test_device_table_mirrors_the_move_table(dt):
    table = T.get_move_table()
    assert dt.n_templates == len(table)
    assert dt.y.shape == (len(table), 85)
    assert dt.beat.shape == (9, 9)
    assert np.array_equal(dt.combo_type.numpy(), table.combo_type)
    assert np.array_equal(dt.beat_rank2.numpy(), table.beat_rank2)
    assert np.array_equal(dt.card_mask.numpy(), table.card_mask)
    # The two families that need more than TAKE, and nothing else.
    assert int(dt.explicit_rows.numel()) == 180
    assert bool(dt.needs_card_mask[dt.explicit_rows].all())
    straights = (table.family == T.FAM_STRAIGHT) & (table.phoenix_role == 0)
    assert np.array_equal(dt.mono_rows.numpy(), np.flatnonzero(straights))


def test_device_table_is_built_once(dt):
    assert TM.get_device_table("cpu") is dt


# --------------------------------------------------- against the Phase 1 path

def test_legal_mask_matches_the_python_table():
    """Same rows as ``affordable_template_ids`` — tensor bugs, not table bugs.

    A failure here is in this module; a failure that reproduces in
    ``test_table.py`` as well is in the table.
    """
    rng = random.Random(0)
    hands = [deal(rng, rng.randint(1, 14)) for _ in range(HANDS)]
    zeros = torch.zeros(len(hands), dtype=torch.int8)
    ok = TM.legal_mask(hand_tensor(hands), zeros, zeros, zeros)
    for row, hand in enumerate(hands):
        got = {int(t) for t in torch.nonzero(ok[row]).flatten()}
        assert got == set(T.affordable_template_ids(hand)), sorted(hand)


def test_beat_filter_matches_the_python_rule():
    """The 9x9 matrix over synthetic trick scalars, including ones no real trick
    produces — every (type, rank, length) triple the driver could ever store.

    Composed with affordability, because that is how the tensor path composes it;
    the two are separated by the test above.
    """
    rng = random.Random(1)
    hands, contexts = [], []
    for ct in range(9):
        for _ in range(8):
            hands.append(deal(rng, rng.randint(4, 14)))
            contexts.append((ct, rng.randint(0, 15), rng.randint(1, 14)))
    ok = TM.legal_mask(hand_tensor(hands), col(c[0] for c in contexts),
                       col(c[1] for c in contexts), col(c[2] for c in contexts))
    for row, (hand, (ct, rank, length)) in enumerate(zip(hands, contexts)):
        want = {t for t in T.affordable_template_ids(hand)
                if T.template_beats(t, ct, 2 * rank, length)}
        got = {int(t) for t in torch.nonzero(ok[row]).flatten()} - {TM.PASS_ID}
        assert got == want, (sorted(hand), ct, rank, length)


# ------------------------------------------------------------- the lead oracle

def test_lead_matches_the_reference():
    rng = random.Random(12345)
    hands = [deal(rng) for _ in range(HANDS)]
    cand, cards = enumerate_batch(hands)
    for row, (hand, got) in enumerate(zip(hands, decoded(cand, cards))):
        assert reference(hand, []) == got, report(hand, reference(hand, []), got)
        assert int(cand.count[row]) == len(got)


def test_lead_matches_the_reference_on_partial_hands():
    """Short hands end a round, and that is where the corner cases live."""
    rng = random.Random(999)
    hands = [deal(rng, rng.randint(1, 13)) for _ in range(HANDS)]
    cand, cards = enumerate_batch(hands)
    for hand, got in zip(hands, decoded(cand, cards)):
        assert reference(hand, []) == got, report(hand, reference(hand, []), got)


ADVERSARIAL_HANDS = [
    # A monochrome canonical straight: detect_combo reads the canonical picks as
    # a straight-flush bomb, and the reference offers a suit-swapped variant.
    ["G2", "G3", "G4", "G5", "G6", "S3"],
    # Monochrome with no second copy anywhere: the swap is impossible.
    ["G2", "G3", "G4", "G5", "G6"],
    # Monochrome six-window where the only second copy is at the top.
    ["G2", "G3", "G4", "G5", "G6", "G7", "S7"],
    # Two monochrome windows at once, sharing ranks.
    ["G2", "G3", "G4", "G5", "G6", "G7", "G8", "S4", "SD"],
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
    # Every copy of one rank plus a Phoenix.
    ["G9", "S9", "B9", "R9", "Ph"],
    # Ace-high straight and the Phoenix extension above it (rank clamps at 14).
    ["G10", "SB", "BD", "RK", "GA", "Ph"],
    # The worst case for K: Mahjong and Phoenix over a wide monochrome spread.
    ["Ma", "Ph", "G2", "G3", "G4", "G5", "G6", "G7", "GB", "GD", "GK", "R8",
     "R9", "B10"],
]


@pytest.mark.parametrize("hand", ADVERSARIAL_HANDS, ids=range(len(ADVERSARIAL_HANDS)))
def test_adversarial_hands_lead(hand):
    cand, cards = enumerate_batch([hand])
    got = decoded(cand, cards)[0]
    assert reference(hand, []) == got, report(hand, reference(hand, []), got)


def test_monochrome_straight_emits_the_bomb_and_the_swap():
    """The trap in one assertion: the canonical picks of G2-G6 are all green, so
    the plain straight must be suppressed in favour of the bomb, and the swapped
    variant offered because the second 3 makes it possible."""
    hand = ["G2", "G3", "G4", "G5", "G6", "S3"]
    cand, cards = enumerate_batch([hand])
    five = [a for a in decoded(cand, cards)[0] if a.combo_length == 5]
    assert sorted((a.combo_type, tuple(CARD_ORDER[i] for i in a.cards))
                  for a in five) == [
        (5, ("G2", "G4", "G5", "G6", "S3")),   # the swap uses the second 3
        (8, ("G2", "G3", "G4", "G5", "G6")),   # straight-flush bomb
    ]


# ----------------------------------------------------------- the follow oracle

# One trick of every type.  A random lead almost never produces a four-bomb, so
# the eight are pinned here rather than hoped for.
TRICK_TYPES = [
    [["GA"]],                                         # single
    [["GK"], ["Ph"]],                                 # single, Phoenix on top
    [["G5", "S5"]],                                   # pair
    [["G5", "S5", "B5"]],                             # triple
    [["G5", "S5", "B5", "G7", "S7"]],                 # full house
    [["G5", "S6", "B7", "R8", "G9"]],                 # straight
    [["G5", "S5", "G6", "S6"]],                       # pair straight
    [["G7", "S7", "B7", "R7"]],                       # four-bomb
    [["G2", "G3", "G4", "G5", "G6"]],                 # straight flush
]


@pytest.fixture(scope="module")
def follow_cases():
    """(hand, trick) pairs: every trick type pinned, then random leads on top."""
    rng = random.Random(4242)
    cases = [(deal(rng), trick) for trick in TRICK_TYPES for _ in range(4)]
    while len(cases) < HANDS:
        deck = CARD_ORDER[:]
        rng.shuffle(deck)
        hand, other = deck[:14], deck[14:28]
        t = Tichu()
        t.cards[0] = other
        lead = rng.choice(t.get_moves([], 0))
        if lead == ["Hu"]:
            continue                    # the Dog never sits on a trick
        trick = [lead]
        if len(lead) == 1 and lead[0] != "Dr" and "Ph" in other:
            trick.append(["Ph"])        # half a rank above the card below it
        cases.append((hand, trick))
    return cases


def test_follow_matches_the_reference(follow_cases):
    hands = [hand for hand, _ in follow_cases]
    contexts = [trick_context(trick) for _, trick in follow_cases]
    cand, cards = enumerate_batch(hands, contexts)
    seen = set()
    for (hand, trick), ctx, got in zip(follow_cases, contexts, decoded(cand, cards)):
        seen.add(ctx[0])
        ref = reference(hand, trick)
        assert ref == got, report(hand, ref, got, extra=f"trick={trick}\n")
    assert seen == set(range(1, 9)), seen


def test_the_pass_is_offered_exactly_off_lead(follow_cases):
    hands = [hand for hand, _ in follow_cases]
    contexts = [trick_context(trick) for _, trick in follow_cases]
    cand, _ = enumerate_batch(hands, contexts)
    assert bool((cand.tids[:, 0] == TM.PASS_ID).all())

    lead, _ = enumerate_batch(hands)
    assert not bool((lead.tids == TM.PASS_ID).any())


# ------------------------------------------------------------- the wish filter

def wish_cases(rng, n):
    """Hands paired with a wish, weighted toward wishes the hand can meet."""
    cases = []
    for _ in range(n):
        hand = deal(rng, rng.randint(1, 14))
        held = [c for c in hand if RANK_TO_RI.get(
            c if len(c) <= 2 and c in ("Ma",) else c[1:], 0) in range(1, 15)]
        if held and rng.random() < 0.7:
            card = rng.choice(held)
            rank = "Ma" if card == "Ma" else card[1:]
        else:
            rank = rng.choice([r for r in ("Ma", "2", "7", "10", "D", "A")])
        cases.append((hand, rank))
    return cases


def test_wish_filter_matches_the_reference():
    """Both halves of ``_apply_wish_filter``: restrict when the wish can be met,
    restrict nothing when it cannot — and withhold the pass on exactly the first.
    """
    rng = random.Random(77)
    cases = wish_cases(rng, HANDS)
    tricks = [[["G8"]] if i % 3 else [] for i in range(len(cases))]
    hands = [hand for hand, _ in cases]
    contexts = [trick_context(trick) for trick in tricks]
    wishes = [RANK_TO_RI[rank] for _, rank in cases]

    cand, cards = enumerate_batch(hands, contexts, wishes)
    for (hand, rank), trick, got in zip(cases, tricks, decoded(cand, cards)):
        ref = reference(hand, trick, wish=rank)
        assert ref == got, report(hand, ref, got, extra=f"trick={trick} wish={rank}\n")


def test_a_forced_wish_withholds_the_pass():
    """A wish the hand can meet removes the pass; one it cannot leaves it."""
    hand = ["G8", "S2", "S3"]
    contexts = [trick_context([["G7"]])] * 2
    cand, cards = enumerate_batch([hand, hand], contexts, [RANK_TO_RI["8"], RANK_TO_RI["K"]])
    forced, free = decoded(cand, cards)
    assert PASS_ACTION not in forced and all(
        CARD_TO_IDX["G8"] in a.cards for a in forced)
    assert PASS_ACTION in free


def test_a_wish_binds_bombs_too():
    """``_apply_wish_filter`` runs after the bombs are generated, so a bomb that
    does not contain the wished rank is filtered out with everything else."""
    hand = ["G9", "S9", "B9", "R9", "G4", "S4"]
    trick = [["G3", "S3"]]
    cand, cards = enumerate_batch([hand], [trick_context(trick)], [RANK_TO_RI["4"]])
    got = decoded(cand, cards)[0]
    assert got == reference(hand, trick, wish="4")
    # The pair of 4s is the only move holding the wished rank, so the 9-bomb and
    # the pair of 9s — both legal answers — are gone, and so is the pass.
    assert {tuple(CARD_ORDER[i] for i in a.cards) for a in got} == {("G4", "S4")}


# ------------------------------------------------ real decision points (corpus)

@pytest.fixture(scope="module")
def corpus():
    """Every decision point of ``ROUNDS`` self-played rounds, random chooser.

    Phase 0's corpus in miniature: the states the game actually reaches, which is
    the only source of realistic wish/trick/pass combinations.
    """
    rng = random.Random(5)
    rows = []
    for seed in range(ROUNDS):
        gen = round_generator(seed)
        decision = next(gen)
        try:
            while True:
                if decision.kind == "grand":
                    choice = rng.random() < 0.15
                elif decision.kind == "schupf":
                    hand = sorted(decision.tichu.cards[decision.seat],
                                  key=CARD_TO_IDX.__getitem__)
                    choice = rng.sample(hand, 3)
                elif decision.kind == "tichu":
                    choice = rng.random() < 0.1
                else:
                    t = decision.tichu
                    rows.append({
                        "hand": list(t.cards[decision.seat]),
                        "context": trick_context(t.trick),
                        "wish": RANK_TO_RI[t.wish] if t.wish else -1,
                        "actions": set(decision.actions),
                    })
                    choice = rng.choice(decision.actions)
                decision = gen.send(choice)
        except StopIteration:
            pass
    return rows


@pytest.fixture(scope="module")
def corpus_result(corpus):
    return enumerate_batch([r["hand"] for r in corpus],
                           [r["context"] for r in corpus],
                           [r["wish"] for r in corpus])


def test_corpus_legal_sets_match(corpus, corpus_result):
    """The single most important test in the project."""
    cand, cards = corpus_result
    for row, got in zip(corpus, decoded(cand, cards)):
        assert row["actions"] == got, report(
            row["hand"], row["actions"], got,
            extra=f"trick={row['context']} wish={row['wish']}\n")


def test_corpus_covers_the_cases_that_matter(corpus):
    """A corpus that never held a wish proves nothing about the wish filter."""
    seen = {
        "lead": sum(r["context"][0] == 0 for r in corpus),
        "follow": sum(r["context"][0] != 0 for r in corpus),
        "wish": sum(r["wish"] >= 0 for r in corpus),
        "pass": sum(PASS_ACTION in r["actions"] for r in corpus),
        "forced": sum(r["context"][0] != 0 and PASS_ACTION not in r["actions"]
                      for r in corpus),
        "bomb": sum(any(a.combo_type in (7, 8) for a in r["actions"]) for r in corpus),
        "phoenix": sum(any(a.phoenix_role for a in r["actions"]) for r in corpus),
        "mahjong": sum(any(a.mahjong_wish >= 0 for a in r["actions"]) for r in corpus),
    }
    for name, count in seen.items():
        assert count > 0, f"corpus never reached {name}: {seen}"
    types = {a.combo_type for r in corpus for a in r["actions"]}
    assert types == set(range(9)), types


def test_corpus_offers_no_duplicates(corpus_result):
    """The table suppresses collisions by construction; this says it did."""
    cand, cards = corpus_result
    assert not bool(TM.duplicate_rounds(cards, cand.tids).any())


def test_corpus_never_leaves_a_seat_without_a_move(corpus_result):
    cand, _ = corpus_result
    assert int(cand.count.min()) >= 1


# ------------------------------------------------------ compaction and padding

def test_compaction_is_sorted_padded_and_counted():
    rng = random.Random(31)
    hands = [deal(rng, rng.randint(1, 14)) for _ in range(HANDS)]
    zeros = torch.zeros(len(hands), dtype=torch.int8)
    tensor = hand_tensor(hands)
    ok = TM.legal_mask(tensor, zeros, zeros, zeros)
    cand = TM.compact(ok, K)

    assert torch.equal(cand.count, ok.sum(dim=1).to(torch.int32))
    for row in range(len(hands)):
        n = int(cand.count[row])
        ids = cand.tids[row, :n]
        assert torch.equal(ids.sort().values, ids)                # ascending
        assert bool((cand.tids[row, n:] == -1).all())             # padded
        assert {int(t) for t in ids} == {int(t) for t in torch.nonzero(ok[row]).flatten()}
    assert torch.equal(cand.valid, cand.tids >= 0)


def test_overflow_raises_rather_than_truncating():
    """Silently dropping a legal move is a policy bias nothing would report."""
    hand = ADVERSARIAL_HANDS[-1]
    tensor = hand_tensor([hand])
    zeros = torch.zeros(1, dtype=torch.int8)
    ok = TM.legal_mask(tensor, zeros, zeros, zeros)
    total = int(ok.sum())
    assert total > 4, hand

    with pytest.raises(TM.CandidateOverflow):
        TM.compact(ok, total - 1)
    assert int(TM.compact(ok, total).count[0]) == total
    # Unchecked is the capture-region path, and it must not silently *report* a
    # wrong count either — only the ids past k are lost.
    assert int(TM.compact(ok, total - 1, check=False).count[0]) == total


def test_max_candidates_is_a_real_ceiling():
    """The K the roadmap asks to measure, pinned against its worst known hand."""
    tensor = hand_tensor(ADVERSARIAL_HANDS[-1:])
    zeros = torch.zeros(1, dtype=torch.int8)
    biggest = int(TM.legal_mask(tensor, zeros, zeros, zeros).sum())
    assert 0 < biggest <= TM.MAX_CANDIDATES
    assert TM.K_DEFAULT >= TM.MAX_CANDIDATES


def test_rounds_are_independent():
    """Batching must not leak: a mixed batch equals the one-round answers.

    Rounds sitting in different trick contexts share every kernel here, which is
    the whole point — and also the way a broadcast bug would hide.
    """
    rng = random.Random(808)
    hands = [deal(rng, rng.randint(1, 14)) for _ in range(24)]
    tricks = [[], [["GA"]], [["G5", "S5"]], [["G2", "G3", "G4", "G5", "G6"]]]
    contexts = [trick_context(tricks[i % len(tricks)]) for i in range(len(hands))]
    wishes = [-1 if i % 2 else RANK_TO_RI["7"] for i in range(len(hands))]

    batched, batched_cards = enumerate_batch(hands, contexts, wishes)
    together = decoded(batched, batched_cards)
    for row, hand in enumerate(hands):
        alone, alone_cards = enumerate_batch([hand], [contexts[row]], [wishes[row]])
        assert decoded(alone, alone_cards)[0] == together[row], sorted(hand)


# ------------------------------------------------------------- materialisation

def test_materialise_matches_the_python_instantiation():
    """Card sets, against the Phase 1 instantiation of the same template."""
    rng = random.Random(64)
    hands = [deal(rng, rng.randint(1, 14)) for _ in range(64)]
    cand, cards = enumerate_batch(hands)
    for row, hand in enumerate(hands):
        for slot in range(int(cand.count[row])):
            tid = int(cand.tids[row, slot])
            want = T.instantiate(tid, hand)
            got = tuple(int(i) for i in torch.nonzero(cards[row, slot]).flatten())
            assert got == want.cards, T.get_move_table().describe(tid)


def test_materialise_accepts_a_single_choice_per_round():
    """The shape Phase 5 feeds to ``BatchState.play``: ``[B]`` in, ``[B, 56]`` out."""
    rng = random.Random(65)
    hands = [deal(rng) for _ in range(16)]
    cand, cards = enumerate_batch(hands)
    picked = torch.tensor([int(cand.tids[row, row % int(cand.count[row])])
                           for row in range(len(hands))], dtype=torch.int32)
    one = TM.materialise(hand_tensor(hands), picked)
    assert one.shape == (len(hands), 56)
    for row, hand in enumerate(hands):
        assert tuple(int(i) for i in torch.nonzero(one[row]).flatten()) == \
            T.instantiate(int(picked[row]), hand).cards


def test_materialised_cards_are_always_held():
    """Nothing may be played out of a hand that does not hold it."""
    rng = random.Random(66)
    hands = [deal(rng, rng.randint(1, 14)) for _ in range(HANDS)]
    tensor = hand_tensor(hands)
    cand, cards = enumerate_batch(hands)
    assert not bool((cards & ~tensor.unsqueeze(1)).any())
    # ... and padding slots take nothing at all.
    assert not bool(cards[~cand.valid].any())


def test_candidate_fields_match_the_table(dt):
    rng = random.Random(67)
    hands = [deal(rng) for _ in range(16)]
    cand, cards = enumerate_batch(hands)
    fields = TM.candidate_fields(cand.tids, dt=dt)
    table = T.get_move_table()
    for row in range(len(hands)):
        for slot in range(int(cand.count[row])):
            tid = int(cand.tids[row, slot])
            for name, values in fields.items():
                assert int(values[row, slot]) == int(getattr(table, name)[tid])


def test_duplicate_rounds_sees_a_planted_duplicate():
    """The detector has to be able to fail, or the assertion means nothing."""
    hands = [deal(random.Random(9)) for _ in range(2)]
    cand, cards = enumerate_batch(hands)
    assert not bool(TM.duplicate_rounds(cards, cand.tids).any())

    planted = cand.tids.clone()
    planted[1, 1] = planted[1, 0]
    cards = TM.materialise(hand_tensor(hands), planted)
    assert TM.duplicate_rounds(cards, planted).tolist() == [False, True]


# --------------------------------------------------------------------- device

@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_agrees_with_cpu():
    rng = random.Random(4)
    hands = [deal(rng, rng.randint(1, 14)) for _ in range(64)]
    contexts = [trick_context([[], [["GA"]], [["G5", "S5"]]][i % 3])
                for i in range(len(hands))]
    tensor = hand_tensor(hands)
    args = (col(c[0] for c in contexts), col(c[1] for c in contexts),
            col(c[2] for c in contexts))
    cpu = TM.legal_mask(tensor, *args)
    gpu = TM.legal_mask(tensor.cuda(), *[a.cuda() for a in args])
    assert torch.equal(cpu, gpu.cpu())
