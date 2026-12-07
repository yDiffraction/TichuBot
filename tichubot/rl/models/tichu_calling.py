"""The two call heads: one logit each, on the two Tichu decisions.

Both are the same ``Linear -> ReLU`` stack over the same 245-dim state, and they
are two classes and two :class:`~tichubot.rl.models.model_type.Shape` members
because they are trained on two different labels — a grand Tichu is called on
eight cards and a Tichu on fourteen, so a checkpoint for one is not a checkpoint
for the other and the loader has to be able to say so.
"""
from typing import List, Sequence

import torch
from torch import nn

from tichubot.rl.models.model_type import ModelType, Shape, TypedModule, mlp

TICHU_STATE_DIM = 245
HAND_SLICE         = slice(0,   56)    # own card multi-hot (56)
VAL_COUNT_SLICE    = slice(56,  73)    # value counts in hand (17)
SCHUPF_SLICE       = slice(73,  74)    # teammate's schupf card (1)
OPP_PLAYED_SLICE   = slice(74,  125)   # 3 opponents × 17 played values (51)
OPP_COUNT_SLICE    = slice(125, 128)   # 3 opponent play counts (3)
OWN_COUNT_SLICE    = slice(128, 129)   # own play count (1)
TRICK_OWNER_SLICE  = slice(129, 130)   # relative trick owner (1)
WISH_SLICE         = slice(130, 144)   # wish one-hot (14)
TICHU_CALL_SLICE   = slice(144, 148)   # tichu/GT calls (4)
OPP_IN_PLAY_SLICE  = slice(148, 165)   # opponents' value counts in play (17)
COMBO_AVAIL_SLICE  = slice(165, 233)   # combo availability (68 = 17×4)
BOMB_COUNT_SLICE   = slice(233, 234)   # bomb count (1)
TRICK_TYPE_SLICE   = slice(234, 243)   # current trick combo type 9-hot (9)
TRICK_RANK_SLICE   = slice(243, 244)   # current trick top rank / 15 (1)
TRICK_LEN_SLICE    = slice(244, 245)   # current trick length / 14 (1)

TICHU_ACTION_DIM = 1
TICHU_CALL_IDX      = 0              # tichu/GT call (1)


#: The one place either caller's widths are written down.  Keyed by shape, so a
#: second architecture is a second entry rather than a constructor argument that
#: nothing records.
LAYOUTS = {
    Shape.TICHU_V1: dict(in_dim=TICHU_STATE_DIM, hidden=[256, 256],
                         out_dim=TICHU_ACTION_DIM),
    Shape.GRAND_V1: dict(in_dim=TICHU_STATE_DIM, hidden=[256, 256],
                         out_dim=TICHU_ACTION_DIM),
    # Narrowed for the differential tests.
    Shape.TICHU_TINY: dict(in_dim=TICHU_STATE_DIM, hidden=[32],
                           out_dim=TICHU_ACTION_DIM),
    Shape.GRAND_TINY: dict(in_dim=TICHU_STATE_DIM, hidden=[32],
                           out_dim=TICHU_ACTION_DIM),
    # Bigger one
    Shape.TICHU_V1_BIG: dict(in_dim=TICHU_STATE_DIM, hidden=[512, 1024, 1024, 512],
                             out_dim=TICHU_ACTION_DIM),
    Shape.GRAND_V1_BIG: dict(in_dim=TICHU_STATE_DIM, hidden=[512, 1024, 1024, 512],
                             out_dim=TICHU_ACTION_DIM),
}

#: The ``V2`` parameterisation of both, same widths.  The output bias stays: on
#: a caller it is the prior log-odds of announcing, which is a real number the
#: head is meant to learn, not the free constant it is on a play logit.
LAYOUTS.update({
    v2: LAYOUTS[v1] | dict(normed=True)
    for v1, v2 in ((Shape.TICHU_V1, Shape.TICHU_V2),
                   (Shape.GRAND_V1, Shape.GRAND_V2),
                   (Shape.TICHU_V1_BIG, Shape.TICHU_V2_BIG),
                   (Shape.GRAND_V1_BIG, Shape.GRAND_V2_BIG))
})


class _Caller(TypedModule):
    """[B, D_s] -> [B, 1], in the declared shape and dtype."""

    SHAPE: Shape

    def __init__(self, model_type: ModelType | None = None):
        model_type = model_type if model_type is not None else ModelType(self.SHAPE)
        super().__init__(model_type)
        layout = LAYOUTS[model_type.shape]
        self.net = mlp(layout["in_dim"], layout["hidden"], layout["out_dim"],
                       layout.get("normed", False))

    def forward(self, state):
        return self.cast_out(self.net(self.cast_in(state)))


class TichuCaller(_Caller):
    """The call on fourteen cards."""

    SHAPE = Shape.TICHU_V1


class GrandTichuCaller(_Caller):
    """The call on the first eight, before the schupf."""

    SHAPE = Shape.GRAND_V1