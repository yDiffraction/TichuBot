"""Batched action features: ``canonical_to_vector`` as a gather and a concat.

Phase 4 of the on-device roadmap, action side.  The 90-dim vector splits cleanly
in two at dim 56:

* ``0:56`` is the card multi-hot, which depends on the *hand* — the template says
  "the second copy of every value in this window", the hand says which cards
  those are — and is what :func:`~tichubot.actions.tensor_moves.materialise`
  already produces;
* ``56:90`` depends only on the template, and Phase 1 stored it as ``feat34``
  by running ``canonical_to_vector`` over every synthesised move.  Nothing here
  re-derives a combo rank, a Phoenix substitute rank or a wish one-hot; they are
  read back out of the table that the reference encoder itself filled in.

So a candidate block is a concat of a mask this module asks for and 34 columns it
looks up, and there is no arithmetic left to get wrong.  Which is the point:
these vectors go straight into ``ScorerStack``, and every existing checkpoint was
trained on them.

Phase 5 stores candidate *template ids* rather than these vectors — 8 bytes
against 360 — and regenerates the features from the ids and the hand when the
update needs them.  That is this function, called a second time.
"""
from __future__ import annotations

import torch
from torch import Tensor

from tichubot.actions.tensor_moves import DeviceTable, get_device_table, materialise
from tichubot.data.schema import ACT_CARDS_SLICE, ACTION_DIM

__all__ = ["action_features", "ACTION_DIM"]


def action_features(
    hands: Tensor,
    tids: Tensor,
    *,
    cards: Tensor | None = None,
    dt: DeviceTable | None = None,
) -> Tensor:
    """``[B, K, 90]`` float32: the action vector of every candidate.

    *hands* is ``[B, 56]`` bool and *tids* the ``[B, K]`` template ids
    :func:`~tichubot.actions.tensor_moves.compact` produced, -1 for padding.  A
    ``[B]`` column of single choices comes back as ``[B, 90]``, which is the shape
    a recorded decision needs.

    Padding slots are all-zero rather than the pass row's vector: they are masked
    out of the segment softmax anyway, and a zero row is the one value that cannot
    be mistaken for a real action if a mask is ever wrong.

    *cards* is the output of :func:`materialise` when the caller already has it —
    the driver does, because it needs the chosen play's card mask for
    :meth:`BatchState.play <tichubot.game.tensor_engine.BatchState.play>` — and
    is recomputed here when it does not.  Every intermediate costs the width it
    is handed, so hand it the packed form: the driver passes ``[N, 56]`` hands
    against an ``[N]`` column of ids, one row per legal move, and the update
    passes the same shape out of the recorded blocks.
    """
    dt = get_device_table(hands.device) if dt is None else dt
    squeeze = tids.dim() == 1
    if squeeze:
        tids = tids.unsqueeze(1)

    if cards is None:
        cards = materialise(hands, tids, dt=dt)
    elif squeeze:
        cards = cards.unsqueeze(1)

    assert cards.shape[-1] == ACT_CARDS_SLICE.stop, "the card block is not dims 0:56"
    valid = (tids >= 0).unsqueeze(-1)
    tail = dt.feat34[tids.clamp(min=0).long()].to(torch.float32) * valid
    out = torch.cat([cards.to(torch.float32), tail], dim=-1)
    assert out.shape[-1] == ACTION_DIM, f"{out.shape[-1]} != {ACTION_DIM}"
    return out.squeeze(1) if squeeze else out
