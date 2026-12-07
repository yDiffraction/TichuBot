import numpy as np
import torch
from torch import nn
from typing import List, Sequence

# Aliased on import: the module-level slices below carry the same names but
# describe the *gathered* 146-dim vector, not the 245-dim state it comes from.
from tichubot.rl.models.model_type import ModelType, Shape, TypedModule, mlp
from tichubot.data.schema import (
    BOMB_COUNT_SLICE as STATE_BOMB_COUNT_SLICE,
    COMBO_AVAIL_SLICE as STATE_COMBO_AVAIL_SLICE,
    HAND_SLICE as STATE_HAND_SLICE,
    TICHU_CALL_SLICE as STATE_TICHU_CALL_SLICE,
    VAL_COUNT_SLICE as STATE_VAL_COUNT_SLICE,
)

SCHUPFEN_STATE_DIM = 146
HAND_SLICE         = slice(0,   56)    # own card multi-hot (56)
VAL_COUNT_SLICE    = slice(56,  73)    # value counts in hand (17)
TICHU_CALL_SLICE   = slice(73, 77)   # tichu/GT calls (4)
COMBO_AVAIL_SLICE  = slice(77, 145)   # combo availability (68 = 17×4)
BOMB_COUNT_SLICE   = slice(145, 146)   # bomb count (1)

SCHUPFEN_ACTION_DIM = 168
FIRST_CARD_SLICE    = slice(0,  56)   # first card multi-hot (56)
SECOND_CARD_SLICE   = slice(56, 112)  # second card multi-hot (56)
THIRD_CARD_SLICE    = slice(112, 168) # third card multi-hot (56)

N_CARDS = 56          # HAND_SLICE width; also each schupf block's width
N_SCHUPF_SLOTS = 3    # left / partner / right

# The Schupfer reads a subset of the full state: hand, value counts, the calls
# and the combo-availability block, dropping everything about the round in
# progress (there is none yet).  Gathering it here rather than encoding it
# separately keeps get_state the single source of both layouts.
SCHUPF_FEATURE_IDX = np.concatenate([
    np.arange(STATE_HAND_SLICE.start, STATE_VAL_COUNT_SLICE.stop),
    np.arange(STATE_TICHU_CALL_SLICE.start, STATE_TICHU_CALL_SLICE.stop),
    np.arange(STATE_COMBO_AVAIL_SLICE.start, STATE_BOMB_COUNT_SLICE.stop),
])
assert len(SCHUPF_FEATURE_IDX) == SCHUPFEN_STATE_DIM, (
    f"gather is {len(SCHUPF_FEATURE_IDX)} wide, but SCHUPFEN_STATE_DIM is {SCHUPFEN_STATE_DIM}"
)
assert SCHUPFEN_ACTION_DIM == N_SCHUPF_SLOTS * N_CARDS


def _schupf_slots(logits, states, picks=None, greedy=False):
    """The slot-by-slot pick both the greedy and the sampling entry points share.

    The loss lets the three blocks land on the same card; a legal schupf cannot,
    so the distinctness constraint is applied here — which is exactly what makes
    the slots dependent: slot k is conditioned on the cards slots 0..k-1 took.

    *states* are the gathered ``SCHUPFEN_STATE_DIM`` vectors, whose HAND_SLICE is
    the same 0:56 block as the full state's.
    """
    b = logits.shape[0]
    avail = (states[:, HAND_SLICE] > 0).clone()
    blocks = logits.view(b, N_SCHUPF_SLOTS, N_CARDS)
    chosen = []
    logp = logits.new_zeros(b)
    entropy = logits.new_zeros(b)
    for slot in range(N_SCHUPF_SLOTS):
        masked = blocks[:, slot].masked_fill(~avail, float("-inf"))
        if greedy:
            pick = masked.argmax(dim=1)
        else:
            # Categorical clamps the -inf logits before the entropy sum, so the
            # masked-out cards contribute 0 rather than nan.
            dist = torch.distributions.Categorical(logits=masked, validate_args=False)
            pick = dist.sample() if picks is None else picks[:, slot]
            logp = logp + dist.log_prob(pick)
            entropy = entropy + dist.entropy()
        avail.scatter_(1, pick.unsqueeze(1), False)
        chosen.append(pick)
    return torch.stack(chosen, dim=1), logp, entropy


def schupf_choose(logits, states):
    """Greedy left/partner/right pick, each card offered only once."""
    return _schupf_slots(logits, states, greedy=True)[0]


def schupf_dist(logits, states, picks=None):
    """Sample a schupf, or score one already made: ``(picks, logp, entropy)``.

    The joint is factored the way :func:`schupf_choose` picks — three masked
    categoricals, each conditioned on what the earlier slots took — so ``logp``
    is the sum of the three conditionals and is the exact log-probability of
    that ordered triple.

    Passing *picks* replays the identical masks instead of drawing, which is
    what makes the PPO ratio between an old and a new policy well defined.
    """
    return _schupf_slots(logits, states, picks=picks)



#: The one place the schupf head's widths are written down.
LAYOUTS = {
    Shape.SCHUPF_V1: dict(in_dim=SCHUPFEN_STATE_DIM, hidden=[256, 256],
                          out_dim=SCHUPFEN_ACTION_DIM),
    # Narrowed for the differential tests.
    Shape.SCHUPF_TINY: dict(in_dim=SCHUPFEN_STATE_DIM, hidden=[32],
                            out_dim=SCHUPFEN_ACTION_DIM),
    #Bigger one
    Shape.SCHUPF_V1_BIG: dict(in_dim=SCHUPFEN_STATE_DIM, hidden=[512, 1024, 1024, 512],
                              out_dim=SCHUPFEN_ACTION_DIM),
}

#: The ``V2`` parameterisation, same widths.  The output bias stays: these 168
#: logits are three masked categoricals over the hand, so the bias is a
#: per-*card* prior and not a constant a softmax would subtract again.
LAYOUTS.update({
    v2: LAYOUTS[v1] | dict(normed=True)
    for v1, v2 in ((Shape.SCHUPF_V1, Shape.SCHUPF_V2),
                   (Shape.SCHUPF_V1_BIG, Shape.SCHUPF_V2_BIG))
})


class Schupfer(TypedModule):
    """``[B, 146] -> [B, 168]``: three 56-wide blocks, in the declared dtype."""

    def __init__(self, model_type: ModelType = ModelType(Shape.SCHUPF_V1)):
        super().__init__(model_type)
        layout = LAYOUTS[model_type.shape]
        self.net = mlp(layout["in_dim"], layout["hidden"], layout["out_dim"],
                       layout.get("normed", False))

    def forward(self, state):
        return self.cast_out(self.net(self.cast_in(state)))