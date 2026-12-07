from typing import List, Sequence

import torch
from torch import nn

from tichubot.rl.models.model_type import ModelType, Shape, TypedModule, mlp
from tichubot.game.state import STATE_DIM

IMPERFECT_INFORMATION_CRITIC_OUTPUT_DIM = 1


LAYOUTS = {
    Shape.CRITIC2_V1: dict(hidden=[512, 512, 512, 512]),
    Shape.CRITIC2_TINY: dict(hidden=[64]),
    Shape.CRITIC2_V1_BIG: dict(hidden=[512, 1024, 2048, 1024, 512]),
}

#: The ``V2`` parameterisation, same widths.  The output bias stays: a critic's
#: is the value it predicts for a state it has learnt nothing about, which is
#: why :func:`~tichubot.rl.iql.zero_output_layer` sets it to zero rather than
#: deleting it.
LAYOUTS.update({
    v2: LAYOUTS[v1] | dict(normed=True)
    for v1, v2 in ((Shape.CRITIC2_V1, Shape.CRITIC2_V2),
                   (Shape.CRITIC2_V1_BIG, Shape.CRITIC2_V2_BIG))
})


class ImperfectInformationCritic(TypedModule):
    """Critic for imperfect information state, in the declared shape and dtype."""

    def __init__(self, model_type: ModelType = ModelType(Shape.CRITIC2_V1)) -> None:
        super().__init__(model_type)
        self.net = mlp(STATE_DIM,
                       LAYOUTS[model_type.shape]["hidden"],
                       IMPERFECT_INFORMATION_CRITIC_OUTPUT_DIM,
                       LAYOUTS[model_type.shape].get("normed", False))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.cast_out(self.net(self.cast_in(state)).squeeze(-1))