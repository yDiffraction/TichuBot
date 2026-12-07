"""Differential test for the batched action features.

The oracle is ``canonical_to_vector`` itself.  Every candidate the tensor path
offers is decoded back into a :class:`CanonicalAction` and handed to the
reference encoder, and the two 90-dim vectors must be **exactly** equal — not
close.  There is no arithmetic in the tensor path to lose a bit in: dims 56:90
are what the reference produced when Phase 1 built the table, and dims 0:56 are a
0/1 card mask.  A tolerance here would only hide a wrong lookup.

Two levels, because they fail differently:

* per candidate, against the action the tensor path says that row *is* — which
  catches a misaligned gather while taking the enumerator for granted;
* per state, as a *set* against ``enumerate_legal_actions`` encoded by the
  reference — which is Phase 3 and Phase 4 composed, i.e. what actually reaches
  ``ScorerStack``.

Soak with::

    TICHU_ENCODE_ROUNDS=2000 pytest tests/test_actions/test_tensor_encode.py
"""
import os
import random

import numpy as np
import pytest
import torch

from tichubot.actions import tensor_encode as TE
from tichubot.actions import tensor_moves as TM
from tichubot.actions.encode import canonical_to_vector
from tichubot.actions.enumerate import _CT_MAP, enumerate_legal_actions
from tichubot.data.schema import (
    ACT_BOMB_STR_IDX,
    ACT_CARDS_SLICE,
    ACT_DRAGON_SLICE,
    ACT_IS_BOMB_IDX,
    ACT_IS_PASS_IDX,
    ACT_LEN_IDX,
    ACT_PH_ROLE_SLICE,
    ACT_PH_SUB_IDX,
    ACT_RANK_IDX,
    ACT_TYPE_SLICE,
    ACT_WISH_SLICE,
    ACTION_DIM,
)
from tichubot.game.cards import CARD_ORDER, CARD_TO_IDX, RANK_TO_RI
from tichubot.game.engine import Tichu, detect_combo, trick_top_rank
from tichubot.env.env import round_generator

ROUNDS = int(os.environ.get("TICHU_ENCODE_ROUNDS", "24"))
HANDS = int(os.environ.get("TICHU_ENCODE_HANDS", "192"))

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


def encode_batch(hands, contexts=None, wishes=None):
    """Enumerate, materialise and encode — the whole Phase 3 + 4 pipeline."""
    n = len(hands)
    contexts = [(0, 0, 0)] * n if contexts is None else contexts
    wishes = [-1] * n if wishes is None else wishes
    tensor = hand_tensor(hands)
    cand = TM.enumerate_moves(tensor, col(c[0] for c in contexts),
                              col(c[1] for c in contexts),
                              col(c[2] for c in contexts), col(wishes), k=K)
    width = max(2, int(cand.count.max()))
    cand = TM.Candidates(tids=cand.tids[:, :width].contiguous(), count=cand.count)
    cards = TM.materialise(tensor, cand.tids)
    return cand, cards, TE.action_features(tensor, cand.tids, cards=cards)


def deal(rng: random.Random, n: int = 14) -> list[str]:
    return rng.sample(CARD_ORDER, n)


def check_rows(cand, cards, feats):
    """Every candidate against ``canonical_to_vector`` of the action it decodes to."""
    for row in range(len(cand)):
        actions = TM.decode_round(cards, cand.tids, row)
        assert len(actions) == int(cand.count[row])
        for slot, action in enumerate(actions):
            want = canonical_to_vector(action)
            got = feats[row, slot].numpy()
            assert np.array_equal(got, want), (
                action, np.flatnonzero(got != want)[:8])


# ----------------------------------------------------------- per-candidate

def test_lead_features_match_the_reference_encoder():
    rng = random.Random(1234)
    hands = [deal(rng, rng.randint(1, 14)) for _ in range(HANDS)]
    check_rows(*encode_batch(hands))


def test_follow_features_match_the_reference_encoder():
    """Off the lead, where the pass row and the bombs live."""
    rng = random.Random(4321)
    tricks = [[["GA"]], [["GK"], ["Ph"]], [["G5", "S5"]], [["G7", "S7", "B7", "R7"]],
              [["G5", "S6", "B7", "R8", "G9"]], [["G2", "G3", "G4", "G5", "G6"]]]
    hands = [deal(rng) for _ in range(HANDS)]
    contexts = [trick_context(tricks[i % len(tricks)]) for i in range(len(hands))]
    check_rows(*encode_batch(hands, contexts))


ADVERSARIAL_HANDS = [
    ["G2", "G3", "G4", "G5", "G6", "S3"],              # monochrome + the swap
    ["Ma", "S2", "B3", "R4", "G5", "Ph"],              # Mahjong straights × 15 wishes
    ["Ph", "G5", "S5", "G6", "S6", "G7", "G8", "G9"],  # every Phoenix role
    ["G9", "S9", "B9", "R9", "Ph"],                    # four-bomb and a Phoenix
    ["G10", "SB", "BD", "RK", "GA", "Ph"],             # the clamped straight rank
    ["Hu", "Dr", "Ph", "Ma"],                          # the four specials
]


@pytest.mark.parametrize("hand", ADVERSARIAL_HANDS, ids=range(len(ADVERSARIAL_HANDS)))
def test_adversarial_hands(hand):
    check_rows(*encode_batch([hand]))


# ------------------------------------------------------------- per-state sets

def test_the_encoded_legal_set_matches_the_reference():
    """Phase 3 and Phase 4 composed: the *set* of vectors ``ScorerStack`` scores.

    Order is not load-bearing — each candidate is scored independently under a
    segment softmax — so this is set equality, as everywhere else.
    """
    rng = random.Random(99)
    cases = [(deal(rng, rng.randint(1, 14)),
              [] if i % 3 == 0 else [["G8"]],
              "" if i % 2 else "7")
             for i in range(HANDS)]
    hands = [h for h, _, _ in cases]
    contexts = [trick_context(t) for _, t, _ in cases]
    wishes = [RANK_TO_RI[w] if w else -1 for _, _, w in cases]
    cand, _, feats = encode_batch(hands, contexts, wishes)

    for row, (hand, trick, wish) in enumerate(cases):
        want = {canonical_to_vector(a).tobytes() for a in reference(hand, trick, wish)}
        got = {feats[row, slot].numpy().tobytes()
               for slot in range(int(cand.count[row]))}
        assert got == want, (sorted(hand), trick, wish)


@pytest.fixture(scope="module")
def corpus():
    """Real decision points: the states the game actually reaches."""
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


def test_corpus_features_match_the_reference(corpus):
    cand, cards, feats = encode_batch([r["hand"] for r in corpus],
                                      [r["context"] for r in corpus],
                                      [r["wish"] for r in corpus])
    check_rows(cand, cards, feats)
    for row, r in enumerate(corpus):
        want = {canonical_to_vector(a).tobytes() for a in r["actions"]}
        got = {feats[row, slot].numpy().tobytes()
               for slot in range(int(cand.count[row]))}
        assert got == want, (sorted(r["hand"]), r["context"], r["wish"])


# ------------------------------------------------------------ layout and edges

def test_the_card_block_is_the_materialised_mask():
    """Dims 0:56 are the cards, dims 56:90 the template — the split this rests on."""
    rng = random.Random(7)
    hands = [deal(rng) for _ in range(32)]
    cand, cards, feats = encode_batch(hands)
    assert torch.equal(feats[..., ACT_CARDS_SLICE].bool(), cards)
    dt = TM.get_device_table("cpu")
    valid = cand.valid
    tail = dt.feat34[cand.tids.clamp(min=0).long()].to(torch.float32)
    assert torch.equal(feats[..., ACT_CARDS_SLICE.stop:][valid], tail[valid])


def test_padding_slots_are_all_zero():
    """Masked out of the softmax anyway — and a zero row cannot be mistaken for
    the pass, which is what a clamped -1 would give."""
    rng = random.Random(8)
    hands = [deal(rng, rng.randint(1, 6)) for _ in range(48)]
    cand, _, feats = encode_batch(hands)
    assert not bool(feats[~cand.valid].any())
    assert bool((feats[cand.valid].abs().sum(-1) > 0).all())


def test_a_single_choice_per_round_keeps_its_shape():
    """The shape a recorded decision needs: ``[B]`` ids in, ``[B, 90]`` out."""
    rng = random.Random(9)
    hands = [deal(rng) for _ in range(16)]
    tensor = hand_tensor(hands)
    cand, cards, feats = encode_batch(hands)
    picked = torch.tensor([int(cand.tids[row, row % int(cand.count[row])])
                           for row in range(len(hands))], dtype=torch.int32)
    one = TE.action_features(tensor, picked)
    assert one.shape == (len(hands), ACTION_DIM)
    for row in range(len(hands)):
        slot = row % int(cand.count[row])
        assert torch.equal(one[row], feats[row, slot])


def test_supplied_cards_and_recomputed_cards_agree():
    """The driver already has the card masks; passing them must change nothing."""
    rng = random.Random(10)
    hands = [deal(rng, rng.randint(1, 14)) for _ in range(32)]
    tensor = hand_tensor(hands)
    cand, cards, feats = encode_batch(hands)
    assert torch.equal(TE.action_features(tensor, cand.tids), feats)
    assert torch.equal(TE.action_features(tensor, cand.tids, cards=cards), feats)


def test_the_pass_row_is_the_pass_vector():
    """Row 0 of the table is the pass, and it must encode as ``PASS_ACTION``."""
    tensor = hand_tensor([["G2", "G3"]])
    got = TE.action_features(tensor, torch.tensor([TM.PASS_ID], dtype=torch.int32))[0]
    from tichubot.actions.canonical import PASS_ACTION
    assert np.array_equal(got.numpy(), canonical_to_vector(PASS_ACTION))
    assert got[ACT_IS_PASS_IDX] == 1.0 and got[ACT_IS_BOMB_IDX] == 0.0
    assert got[ACT_TYPE_SLICE][0] == 1.0
    assert not bool(got[ACT_CARDS_SLICE].any())


def test_the_flag_dims_say_what_they_mean():
    """A spot check on the blocks the nets lean on hardest, on one known hand."""
    hand = ["G9", "S9", "B9", "R9", "Ma", "Ph"]
    cand, cards, feats = encode_batch([hand])
    actions = TM.decode_round(cards, cand.tids, 0)
    bombs = [(a, feats[0, s]) for s, a in enumerate(actions) if a.combo_type == 7]
    assert bombs, "the four-bomb was not offered"
    for action, vec in bombs:
        assert vec[ACT_IS_BOMB_IDX] == 1.0
        assert vec[ACT_BOMB_STR_IDX] == pytest.approx(action.combo_rank / 15.0)
        assert vec[ACT_RANK_IDX] == pytest.approx(action.combo_rank / 15.0)
        assert vec[ACT_LEN_IDX] == pytest.approx(action.combo_length / 14.0)

    wished = [(a, feats[0, s]) for s, a in enumerate(actions) if a.mahjong_wish >= 0]
    assert wished, "the Mahjong never carried a wish"
    for action, vec in wished:
        assert vec[ACT_WISH_SLICE].sum() == 1.0
        assert vec[ACT_WISH_SLICE][action.mahjong_wish - 1] == 1.0

    phoenix = [(a, feats[0, s]) for s, a in enumerate(actions) if a.phoenix_role]
    assert phoenix, "the Phoenix was never played"
    for action, vec in phoenix:
        assert vec[ACT_PH_ROLE_SLICE][action.phoenix_role] == 1.0
        assert vec[ACT_PH_SUB_IDX] == pytest.approx(
            max(action.phoenix_substitute_rank, 0) / 14.0)

    # The Dragon give-away left the action; those two dims stay zero-filled.
    assert not bool(feats[..., ACT_DRAGON_SLICE].any())


# --------------------------------------------------------------------- device

@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_agrees_with_cpu():
    rng = random.Random(4)
    hands = [deal(rng, rng.randint(1, 14)) for _ in range(64)]
    tensor = hand_tensor(hands)
    cand, _, feats = encode_batch(hands)
    gpu = TE.action_features(tensor.cuda(), cand.tids.cuda())
    assert torch.equal(feats, gpu.cpu().to(feats.dtype))
