"""Contract for the BC scoring path.

Candidates are packed, not padded: one flat [N, ACTION_DIM] plus per-state
counts.  The scorer must agree across all three layouts (single, batched,
packed), and the segmented cross-entropy must equal a per-state loop.
"""
import numpy as np
import torch
import torch.nn.functional as F

from tichubot.data.schema import ACTION_DIM
from tichubot.game.cards import CARD_ORDER
from tichubot.game.engine import Tichu
from tichubot.game.state import STATE_DIM, get_state
from tichubot.rl.models.action_scoring import ScorerStack
from tichubot.rl.models.model_type import ModelType, Shape
from tichubot.rl.bc import (
    collate_candidates,
    encode_candidates,
    segment_cross_entropy,
    train_step,
)


def _states() -> torch.Tensor:
    deck = list(CARD_ORDER)
    np.random.default_rng(0).shuffle(deck)
    t = Tichu()
    t.assign_cards([deck[i * 14:(i + 1) * 14] for i in range(4)])
    t.schupfen([t.cards[i][:3] for i in range(4)])
    return torch.from_numpy(np.stack([get_state(t, p) for p in range(4)]))


def _model() -> ScorerStack:
    return ScorerStack(ModelType(Shape.SCORER_TINY))


def _blocks(cand_feats, counts):
    return list(torch.split(cand_feats, counts.tolist()))


def test_encode_candidates_is_packed():
    cand_feats, counts = encode_candidates(_states())
    assert counts.shape == (4,) and (counts > 0).all()
    assert cand_feats.shape == (int(counts.sum()), ACTION_DIM)
    assert cand_feats.dtype == torch.float32


def test_packed_scoring_matches_single():
    states, model = _states(), _model()
    cand_feats, counts = encode_candidates(states)
    seg = torch.repeat_interleave(torch.arange(4), counts)

    packed = model(states, cand_feats, seg)
    assert packed.shape == (int(counts.sum()),)

    for i, (block, logits) in enumerate(zip(_blocks(cand_feats, counts),
                                            torch.split(packed, counts.tolist()))):
        single = model(states[i], block)
        assert single.shape == (counts[i],)
        assert torch.allclose(single, logits, atol=1e-6)


def test_batched_scoring_matches_single():
    """The padded path still works — nothing in the model assumes packing."""
    states, model = _states(), _model()
    cand_feats, counts = encode_candidates(states)
    blocks = _blocks(cand_feats, counts)

    t = int(counts.min())
    batched = model(states, torch.stack([b[:t] for b in blocks]))
    assert batched.shape == (4, t)
    assert torch.allclose(batched[0], model(states[0], blocks[0])[:t], atol=1e-6)


def test_segment_cross_entropy_matches_per_state_loop():
    states, model = _states(), _model()
    cand_feats, counts = encode_candidates(states)
    seg = torch.repeat_interleave(torch.arange(4), counts)
    labels = torch.tensor([3, 0, 17, 20])

    packed = segment_cross_entropy(model(states, cand_feats, seg), seg, counts, labels)
    looped = torch.stack([
        F.cross_entropy(model(s, c).unsqueeze(0), y.view(1))
        for s, c, y in zip(states, _blocks(cand_feats, counts), labels)
    ]).mean()
    assert torch.allclose(packed, looped, atol=1e-6), (packed, looped)


def test_train_step_backprops():
    states, model = _states(), _model()
    cand_feats, counts = encode_candidates(states)
    seg = torch.repeat_interleave(torch.arange(counts.numel()), counts)
    loss = train_step(model, torch.optim.Adam(model.parameters()), states,
                      cand_feats, counts, seg, torch.zeros(4, dtype=torch.long))
    assert np.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_collate_candidates_feeds_train_step():
    """The worker-side collate must emit exactly what train_step consumes.

    seg is built there rather than per step, so a wrong ruler would misroute
    every state's candidates into the neighbouring softmax and still run.
    """
    states = _states()
    cand_feats, counts = encode_candidates(states)
    labels = torch.zeros(len(states), dtype=torch.long)
    # label 0 => the action played is each block's first candidate
    batch = {"state": states, "taken_idx": labels,
             "action_vec": torch.stack([b[0] for b in _blocks(cand_feats, counts)])}

    out = collate_candidates(batch)

    assert out["seg"].shape == (int(out["counts"].sum()),)
    assert torch.equal(out["seg"], torch.repeat_interleave(
        torch.arange(counts.numel()), counts))
    model = _model()
    loss = train_step(model, torch.optim.Adam(model.parameters()), out["state_feats"],
                      out["cand_feats"], out["counts"], out["seg"], out["labels"])
    assert np.isfinite(loss)
