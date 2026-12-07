"""The play head: state tower, action tower, and a scorer over the pair.

``ScorerStack`` is the network the run is made of — four 512-wide scorer layers
over a 384-dim concat, evaluated once per *candidate* rather than once per state,
which is ~39 of an iteration's ~44 TFLOP.  ``SCORER_V1`` is also the one network
here that neither half dtype can compute, and most of this docstring is why —
that fact is a property of :data:`~tichubot.rl.models.model_type.Shape` rather
than of a flag on the class, and ``SCORER_V2`` is the answer to it.

Why ``SCORER_V1`` is a float32 shape
------------------------------------

**Range.**  A plain ``Linear -> ReLU`` stack has nothing holding its layer gains
at 1, and ``rms(W) * sqrt(fan_in)`` on the trained checkpoints runs
``11 -> 12 -> 10`` through the state tower and ``13 -> 29 -> 8.9 -> 1.4 -> 0.47``
through the scorer, so the hidden activations reach
``5.9e4 -> 1.4e6 -> 1.1e7 -> 3.3e7``.  float16 holds 65504: the second scorer
layer saturates to ``inf`` and the third turns that into ``NaN``.  Note the last
two gains — the weights are ordinary, rms 0.4 to 1.3 throughout, and the network
has simply learned to shrink at the end what it blew up in the middle.

**Conditioning, which is the one that actually decides it.**  Those same
checkpoints carry a per-state common-mode offset on the logits: measured over one
tick of 64 real states, a standard deviation of 3e4 to 5e4 and a range to -1.8e5,
against a within-block spread the softmax has to resolve four to five orders of
magnitude below it.  In float32 the offset is free — a segment softmax is
shift-invariant and subtracts it — so nothing in training ever pushes back on it.
bfloat16 keeps 8 mantissa bits, which at a magnitude of 1e5 puts consecutive
representable values 512 apart, and the structure disappears into the gap.
Measured against float32: mean |dlogp| in the thousands of nats, a different
greedy move on ~1 decision in 6, and the two policies 5% apart in total
variation.  It never raises.  It plays a different policy.

Note what that rules out.  ReLU is positively homogeneous, so folding a constant
out of one layer's weights and into the next is exact, and it does fix the range
problem — but it cannot touch the second one.  The offset is not a factor sitting
outside the network; it is produced *inside* the final ``Linear(512, 1)`` as a
512-term dot product whose result is four orders of magnitude larger than the
differences between its own candidates.  That is catastrophic cancellation, and
resolving a spread four orders below a 1e5 pedestal needs ~14 mantissa bits
however the weights are folded.

What ``SCORER_V2`` changes
-------------------------

Two things, and they are the two failures above in order.  A ``LayerNorm``
between every ``Linear`` and its ``ReLU``, so a layer's output scale stops
depending on its input's and no gain compounds — the ``11 -> 12 -> 10`` and
``13 -> 29 -> 8.9`` chains cannot exist, whatever training does.  And an end
that cannot build a pedestal: ``LayerNorm -> Linear(d, 1)`` with **no output
bias** — on the trained ``SCORER_V1`` that one scalar is 71.9 — and the logits
centred within each state, so the common mode is pinned at zero by construction
rather than being left the one direction in parameter space that nothing
measures.  Same widths, same I/O, same split at :meth:`ScorerStack.encode_state`;
:func:`~tichubot.rl.models.model_type.mlp` and :func:`_centre` are the whole
of it, and every other head here takes the same treatment — see ``BUNDLES``.

The centring moves no policy — a segment softmax is shift-invariant, which is
exactly why nothing pushed back on the offset in the first place.  What it moves
is *where the shift lives*: at zero, where 8 mantissa bits spend all of
themselves on the structure the softmax has to resolve, instead of four orders
above it.

Neither shape is the other's checkpoint.  ``SCORER_V2`` has ``LayerNorm`` keys
``SCORER_V1`` does not and one bias fewer, so
:func:`~tichubot.rl.models.model_type.load_state_dict_strict` refuses the swap
in both directions and a V2 run is a run from cold.  What decides whether a
given head survives its dtype is still
:meth:`~tichubot.env.tensor_env.HeadActor._check_precision`, which measures the
policy against a float32 shadow rather than inferring anything from the shape.
"""
from typing import List, Sequence

import torch
from torch import nn

from tichubot.data.schema import ACTION_DIM
from tichubot.game.state import STATE_DIM
from tichubot.rl.models.model_type import ModelType, Shape, TypedModule, mlp

#: The one place the play head's widths are written down.  Keyed by shape, so a
#: second architecture is a second entry rather than a second constructor
#: argument that nothing records.
LAYOUTS = {
    Shape.SCORER_V1: dict(
        state_in_dim=STATE_DIM,
        action_in_dim=ACTION_DIM,
        emb_dim_state=256,
        emb_dim_action=128,
        state_hidden=(512, 512),
        action_hidden=(128, 128),
        scorer_hidden=(512, 512, 512, 512),
    ),
    # Narrowed for the differential tests; the real I/O dims, so the environment
    # and the action encoding do not have to know which one they are talking to.
    Shape.SCORER_TINY: dict(
        state_in_dim=STATE_DIM,
        action_in_dim=ACTION_DIM,
        emb_dim_state=32,
        emb_dim_action=16,
        state_hidden=(64,),
        action_hidden=(32,),
        scorer_hidden=(64,),
    ),
    #Bigger one
    Shape.SCORER_V1_BIG: dict(
        state_in_dim=STATE_DIM,
        action_in_dim=ACTION_DIM,
        emb_dim_state=512,
        emb_dim_action=256,
        state_hidden=(1024, 1024),
        action_hidden=(1024, 1024),
        scorer_hidden=(512, 1024, 2048, 1024, 512),
    ),
}

#: ``SCORER_V2``: the same widths, the other parameterisation.  ``normed`` is
#: the whole difference and :func:`~tichubot.rl.models.model_type.mlp` is
#: where it lands.
LAYOUTS.update({
    v2: LAYOUTS[v1] | dict(normed=True)
    for v1, v2 in ((Shape.SCORER_V1, Shape.SCORER_V2),
                   (Shape.SCORER_V1_BIG, Shape.SCORER_V2_BIG),
                   (Shape.SCORER_TINY, Shape.SCORER_V2_TINY))
})


def _centre(logits, seg, blocks):
    """The per-state mean out of *logits*, in float32.

    The second half of "an end that cannot build a pedestal".  A segment softmax
    is shift-invariant, so this moves no policy at all; what it moves is that the
    shift is now pinned at zero by construction instead of being the one
    direction in parameter space the loss never sees — and a common mode the
    forward removes is one an 8-bit mantissa cannot lose the policy under.

    Run after ``cast_out``, so the block sums accumulate in float32 whatever the
    parameters are made of, and so the padded candidates of the captured path —
    which ride a trailing state of their own — centre among themselves.
    """
    if seg is None:
        return logits - logits.mean(-1, keepdim=True)
    # blocks is given by every caller that runs in a tick; the fallback reads
    # the device, which is why it is a fallback.
    n = blocks if blocks is not None else int(seg.max()) + 1
    total = logits.new_zeros(n).index_add_(0, seg, logits)
    count = logits.new_zeros(n).index_add_(0, seg, torch.ones_like(logits))
    return logits - (total / count.clamp(min=1.0))[seg]


class _Tower(nn.Module):
    """An MLP with no marshalling of its own.

    Deliberately not a :class:`~tichubot.rl.models.model_type.TypedModule`: the
    towers are interior to :class:`ScorerStack`, which casts once at its own edge
    and must not have the result widened back to float32 halfway through.  Their
    parameters follow the stack's dtype because ``.to()`` reaches them.
    """

    def __init__(self, in_dim: int, hidden: Sequence[int], out_dim: int,
                 normed: bool = False):
        super().__init__()
        self.net = mlp(in_dim, hidden, out_dim, normed)

    def forward(self, x):
        return self.net(x)


class StateEncoder(_Tower):
    """[B, D_s] -> [B, E]. Swap in an LSTM/transformer over trick history here."""


class ActionEncoder(_Tower):
    """[T, D_a] -> [T, E]. Applied per legal move; weights shared across all of
    them, so a combination type never seen at a given list position still gets
    a sensible embedding."""


class Scorer(nn.Module):
    """Aligned pairs ([T, E], [T, E]) -> [T].  An MLP over [z_s | z_a]."""

    def __init__(self, emb_dim_state: int, emb_dim_action: int,
                 hidden: Sequence[int], normed: bool = False):
        super().__init__()
        # The one output projection in the repo with no bias, and the reason is
        # the reason this shape exists.  A constant added to every logit of a
        # state is subtracted straight back out by the segment softmax, so it
        # moves no policy, earns no gradient and is bounded by nothing: on the
        # trained ``SCORER_V1`` it is 71.9, and 71.9 of pedestal is 71.9 that an
        # 8-bit mantissa spends on nothing.  Every other head's output bias is a
        # quantity it is meant to learn — a caller's prior log-odds, a critic's
        # value at an unseen state, the schupf head's per-card prior — so only
        # this one goes.  See the module docstring.
        self.net = mlp(emb_dim_state + emb_dim_action, hidden, 1, normed,
                       out_bias=not normed)

    @property
    def output(self) -> nn.Linear:
        """The final projection.

        :func:`~tichubot.rl.iql.zero_output_layer` wants it by name — IQL starts
        Q at 0 — and where that layer lives is this class's business, not the
        caller's.
        """
        return self.net[-1]

    def forward(self, z_k):
        return self.net(z_k).squeeze(-1)


class ScorerStack(TypedModule):
    """State encoder, action encoder, scorer, in the declared shape and dtype.

    Takes a :class:`~tichubot.rl.models.model_type.ModelType` and reads its
    layout out of :data:`LAYOUTS`.  Nothing here inspects a ``state_dict`` to
    decide what to be: the declaration comes first and
    :func:`~tichubot.rl.models.model_type.load_state_dict_strict` refuses a file
    that is not it.
    """

    def __init__(self, model_type: ModelType = ModelType(Shape.SCORER_V1)):
        super().__init__(model_type)
        layout = LAYOUTS[model_type.shape]
        #: ``SCORER_V2``: normed layers, a bias-free output and centred logits.
    #: Read off the layout
        #: rather than taken as an argument, so which parameterisation a network
        #: is stays a property of its declared shape.
        self.normed = bool(layout.get("normed", False))
        self.state_encoder = StateEncoder(layout["state_in_dim"],
                                          layout["state_hidden"],
                                          layout["emb_dim_state"], self.normed)
        self.action_encoder = ActionEncoder(layout["action_in_dim"],
                                            layout["action_hidden"],
                                            layout["emb_dim_action"], self.normed)
        self.scorer = Scorer(layout["emb_dim_state"], layout["emb_dim_action"],
                             layout["scorer_hidden"], self.normed)

    def encode_state(self, state_feats):
        """``[..., D_s] -> [..., E]``: the half that runs once per *state*.

        Split out of :meth:`forward` because the two halves are sized by
        different numbers — one row per state against one row per candidate —
        and the tensor rollout captures them as separate device graphs so their
        shape ladders add rather than multiply.  See
        :class:`~tichubot.env.tensor_env._TickGraphs`.

        Hands back float32 even though ``z_s`` is an interior embedding
        :meth:`score` immediately casts back.  That is the point: the captured
        path parks ``z_s`` in ``_SideBuffers.p_zs``, a float32 buffer whose width
        it probes by *calling this*, so keeping every public edge float32 leaves
        the arena, the rollout buffers and the whole recording path alone.  The
        round trip is one ``[rows, 256]`` cast against four ``[N, 512] x [512, 512]``
        GEMMs per candidate.
        """
        return self.cast_out(self.state_encoder(self.cast_in(state_feats)))

    def score(self, z_s, cand_feats, seg=None, blocks=None):
        """``(z_s, [..., T, D_a]) -> [..., T]``: the half that runs per candidate.

        *blocks* is how many state rows *seg* may name — how many rows of *z_s*
        exist rather than how many hold a real state, because the captured path
        hands this a full-width buffer.  ``SCORER_V1`` ignores it; ``SCORER_V2``
        centres its logits within each of those blocks, which is what it is for.
        """
        z_s, cand_feats = self.cast_in(z_s, cand_feats)
        z_a = self.action_encoder(cand_feats)
        z_s = z_s[seg] if seg is not None else z_s.unsqueeze(-2).expand(*z_a.shape[:-1], -1)
        logits = self.cast_out(self.scorer(torch.cat([z_s, z_a], dim=-1)))
        return _centre(logits, seg, blocks) if self.normed else logits

    def forward(self, state_feats, cand_feats, seg=None):
        """([..., D_s], [..., T, D_a]) -> [..., T], one sample or a batch.

        With *seg* the candidates are packed instead of padded: ``cand_feats``
        is one flat [N, D_a] whose row i belongs to state ``seg[i]``, and the
        result is [N].  The state encoder still runs once per state — encode
        the [B, D_s] then gather, never gather then encode.
        """
        return self.score(self.encode_state(state_feats), cand_feats, seg,
                          None if seg is None else state_feats.shape[0])
