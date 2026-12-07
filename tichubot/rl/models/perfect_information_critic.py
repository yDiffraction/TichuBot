from typing import List, Sequence

import torch
from torch import nn

from tichubot.rl.models.model_type import ModelType, Shape, TypedModule, mlp

PERFECT_INFORMATION_CRITIC_STATE_DIM = 403
HAND_SLICE         = slice(0,   224)    # card multi-hot per person (56*4 = 224)
SCHUPF_SLICE       = slice(224, 225)    # teammate's schupf card (1)
OPP_PLAYED_SLICE   = slice(225, 276)   # 3 opponents × 17 played values (51)
OPP_COUNT_SLICE    = slice(276, 279)   # 3 opponent play counts (3)
OWN_COUNT_SLICE    = slice(279, 280)   # own play count (1)
TRICK_OWNER_SLICE  = slice(280, 281)   # relative trick owner (1)
WISH_SLICE         = slice(281, 295)   # wish one-hot (14)
TICHU_CALL_SLICE   = slice(295, 299)   # tichu calls (4)
GRAND_CALL_SLICE   = slice(299, 303)   # grand calls (4)
OPP_IN_PLAY_SLICE  = slice(303, 320)   # opponents' value counts in play (17)
COMBO_AVAIL_SLICE  = slice(320, 388)   # combo availability (68 = 17×4)
BOMB_COUNT_SLICE   = slice(388, 392)   # bomb count (4)
TRICK_TYPE_SLICE   = slice(392, 401)   # current trick combo type 9-hot (9)
TRICK_RANK_SLICE   = slice(401, 402)   # current trick top rank / 15 (1)
TRICK_LEN_SLICE    = slice(402, 403)   # current trick length / 14 (1)

PERFECT_INFORMATION_CRITIC_OUTPUT_DIM = 1


#: The one place the critic's widths are written down.  ``CRITIC_TINY`` is a
#: declared shape rather than a ``hidden`` constructor argument on purpose: a
#: width that is only ever passed in is also a width that can be saved and not
#: loaded back, which is exactly what ``train_critic.py --hidden`` used to warn
#: about in a ``print``.
LAYOUTS = {
    Shape.CRITIC1_V1: dict(hidden=[512, 512, 512, 512]),
    Shape.CRITIC1_TINY: dict(hidden=[64]),
    Shape.CRITIC1_V1_BIG: dict(hidden=[512, 1024, 2048, 1024, 512]),
}

#: The ``V2`` parameterisation, same widths.  The output bias stays: a critic's
#: is the value it predicts for a state it has learnt nothing about, which is
#: why :func:`~tichubot.rl.iql.zero_output_layer` sets it to zero rather than
#: deleting it.
LAYOUTS.update({
    v2: LAYOUTS[v1] | dict(normed=True)
    for v1, v2 in ((Shape.CRITIC1_V1, Shape.CRITIC1_V2),
                   (Shape.CRITIC1_V1_BIG, Shape.CRITIC1_V2_BIG))
})


class PerfectInformationCritic(TypedModule):
    """Critic for perfect information state, in the declared shape and dtype."""

    def __init__(self, model_type: ModelType = ModelType(Shape.CRITIC1_V1)) -> None:
        super().__init__(model_type)
        self.net = mlp(PERFECT_INFORMATION_CRITIC_STATE_DIM,
                       LAYOUTS[model_type.shape]["hidden"],
                       PERFECT_INFORMATION_CRITIC_OUTPUT_DIM,
                       LAYOUTS[model_type.shape].get("normed", False))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.cast_out(self.net(self.cast_in(state)).squeeze(-1))