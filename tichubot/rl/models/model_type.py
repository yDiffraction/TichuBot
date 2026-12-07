"""What a network *is*, declared before it is built rather than inferred after.
Dtype dependent on parameters, shape and the card its being run on."""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

import torch
from torch import nn

__all__ = ["BUNDLES", "CheckpointMismatch", "DEFAULT_BUNDLE", "Dtype", "ModelType",
           "PrecisionOverflow", "Shape", "SUPPORTED", "TINY_BUNDLE", "TypedModule",
           "build", "bundle", "grad_scaler", "load_into",
           "load_state_dict_strict", "mlp", "require_supported"]


class Shape(Enum):
    """Which architecture a network is.  One member per implemented layout."""

    #: ``ScorerStack``: state tower, action tower, and a scorer MLP over the
    #: concatenated pair.  The play head, and ~39 of an iteration's ~44 TFLOP.
    SCORER_V1 = "scorer_v1"
    #: ``TichuCaller``: one logit, called after the first eight cards.
    TICHU_V1 = "tichu_v1"
    #: ``GrandTichuCaller``: the same stack on the pre-deal decision.
    GRAND_V1 = "grand_v1"
    #: ``Schupfer``: three 56-wide blocks over the 146 dims that exist pre-round.
    SCHUPF_V1 = "schupf_v1"
    #: ``PerfectInformationCritic`` over the 403-dim perfect state.
    CRITIC1_V1 = "critic1_v1"
    #: ``ImperfectInformationCritic`` over the 224-dim imperfect state.
    CRITIC2_V1 = "critic2_v1"
    #: ``iql.StateValue``: a state tower and a scalar head.  IQL's V.
    VALUE_V1 = "value_v1"

    # The same five networks narrowed until a wave costs a second, for the
    # differential tests
    SCORER_TINY = "scorer_tiny"
    TICHU_TINY = "tichu_tiny"
    GRAND_TINY = "grand_tiny"
    SCHUPF_TINY = "schupf_tiny"
    CRITIC1_TINY = "critic1_tiny"
    CRITIC2_TINY = "critic2_tiny"

    #: The ``V2`` parameterisation: a ``LayerNorm`` between every ``Linear`` and
    #: its ``ReLU``, and one in front of the output projection.  Same widths as
    #: the ``V1`` shape of the same name, same inputs and outputs, and not its
    #: checkpoint — the extra keys are what
    #: :func:`load_state_dict_strict` refuses the swap on.  All six, because a
    #: run in a half dtype is a run in a half dtype and the play head is only the
    #: one that was *measured* failing.
    SCORER_V2 = "scorer_v2"
    TICHU_V2 = "tichu_v2"
    GRAND_V2 = "grand_v2"
    SCHUPF_V2 = "schupf_v2"
    CRITIC1_V2 = "critic1_v2"
    CRITIC2_V2 = "critic2_v2"

    SCORER_V2_BIG = "scorer_v2_big"
    TICHU_V2_BIG = "tichu_v2_big"
    GRAND_V2_BIG = "grand_v2_big"
    SCHUPF_V2_BIG = "schupf_v2_big"
    CRITIC1_V2_BIG = "critic1_v2_big"
    CRITIC2_V2_BIG = "critic2_v2_big"

    SCORER_V2_TINY = "scorer_v2_tiny"

    #Bigger one
    SCORER_V1_BIG = "scorer_v1_big"
    TICHU_V1_BIG = "tichu_v1_big"
    GRAND_V1_BIG = "grand_v1_big"
    SCHUPF_V1_BIG = "schupf_v1_big"
    CRITIC1_V1_BIG = "critic1_v1_big"
    CRITIC2_V1_BIG = "critic2_v1_big"


class Dtype(Enum):
    """What the parameters are made of."""

    FP32 = "fp32"
    BF16 = "bf16"
    FP16 = "fp16"

    @property
    def torch(self) -> torch.dtype:
        return _TORCH_DTYPE[self]

    @classmethod
    def of(cls, dtype: torch.dtype) -> "Dtype":
        """The member for a ``torch.dtype``, for reporting what a file holds."""
        for member, mapped in _TORCH_DTYPE.items():
            if mapped is dtype:
                return member
        raise ValueError(f"{dtype} is not one of {[d.value for d in cls]}")


_TORCH_DTYPE = {Dtype.FP32: torch.float32, Dtype.BF16: torch.bfloat16,
                Dtype.FP16: torch.float16}


#: Which dtypes each shape admits, and the static half of "fails if it cannot".
SUPPORTED: dict[Shape, frozenset[Dtype]] = {
    shape: frozenset(Dtype) for shape in Shape
}


class CheckpointMismatch(RuntimeError):
    """A file on disk is not the model type it was asked to load into."""


class PrecisionOverflow(RuntimeError):
    """A model's dtype does not reproduce the float32 policy."""


@dataclass(frozen=True)
class ModelType:
    """One network's declaration: which architecture, in which dtype."""

    shape: Shape
    dtype: Dtype = Dtype.FP32

    def __post_init__(self) -> None:
        admitted = SUPPORTED[self.shape]
        if self.dtype not in admitted:
            raise ValueError(
                f"{self.shape.value} is not implemented in {self.dtype.value}; "
                f"it admits {sorted(d.value for d in admitted)}")

    def __str__(self) -> str:
        return f"{self.shape.value}/{self.dtype.value}"

    @property
    def torch_dtype(self) -> torch.dtype:
        return self.dtype.torch

    def build(self) -> nn.Module:
        return build(self)

    def scaler(self, device="cpu"):
        return grad_scaler(self.dtype, device)


# ------------------------------------------------------------ what they are made of

def mlp(in_dim: int, hidden, out_dim: int, normed: bool = False,
        out_bias: bool = True) -> nn.Module:
    """``Linear -> ReLU`` per hidden width, then the output projection.

    The one copy of it.  Every network here was the same five lines, which is
    also why ``normed`` — the ``V2`` parameterisation — is one argument rather
    than five edits.

    *normed* puts a ``LayerNorm`` between every ``Linear`` and its ``ReLU``, and
    another in front of the output projection.  The first is what stops a
    layer's output scale depending on its input's, so no gain compounds and the
    activations stay where a half dtype can hold them; the second is what stops
    the last hidden layer — all-positive, straight out of a ``ReLU``, so it has
    a large mean by construction — from handing the output projection a
    pedestal to sit on.  ``rl/models/action_scoring.py`` has the measurements.

    *out_bias* is separate because a bias on the output means something
    different in each network, and in exactly one of them it means nothing at
    all: see :class:`~tichubot.rl.models.action_scoring.Scorer`.
    """
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if normed:
            layers.append(nn.LayerNorm(h))
        layers.append(nn.ReLU())
        d = h
    if normed:
        layers.append(nn.LayerNorm(d))
    layers.append(nn.Linear(d, out_dim, bias=out_bias))
    return nn.Sequential(*layers)


# ----------------------------------------------------------------- the mixin

class TypedModule(nn.Module):
    """A network that knows its own :class:`ModelType`, and marshals its edges.

    The marshalling is what real parameter dtypes force and autocast used to
    hide.  The environment builds observations in float32 — ``tensor_env``'s
    arena and rollout buffers are float32 and stay that way — and every consumer
    of a network's output is written for float32: ``play_dist``'s ``logsumexp``,
    ``HeadActor._binary``'s Bernoulli, ``schupf_dist``'s three masked
    categoricals, the PPO loss.  A bfloat16 ``Linear`` handed a float32 input is
    a hard error, so *something* has to cast, and the model is the only place
    that knows what to.

    So the contract is **cast in, float32 out**, applied at the public entry
    points only.  Inner towers are left alone: ``ScorerStack.score`` runs on an
    already-cast ``z_s`` and must not be widened halfway through.  ``.to()`` is
    differentiable, so gradients cross both casts, and each module's parameter
    gradients come out uniformly in its own dtype — which is the property
    ``distributed._flat_views`` needs to keep its single flat buffer.
    """

    def __init__(self, model_type: ModelType):
        super().__init__()
        self.model_type = model_type

    @property
    def dtype(self) -> torch.dtype:
        return self.model_type.dtype.torch

    def cast_in(self, *tensors):
        """Floating inputs at the parameter dtype; ints, bools and None untouched."""
        want = self.dtype
        out = tuple(
            t if (t is None or not torch.is_floating_point(t) or t.dtype is want)
            else t.to(want)
            for t in tensors)
        return out[0] if len(out) == 1 else out

    @staticmethod
    def cast_out(x):
        """float32 on the way out, whatever the parameters were."""
        if isinstance(x, torch.Tensor):
            return x.float()
        return tuple(t.float() if isinstance(t, torch.Tensor) else t for t in x)

    def float32_shadow(self) -> "TypedModule":
        """A float32 copy of this network, for measuring the original against.

        Both halves matter and the second is easy to miss: .float() moves the
        parameters but leaves model_type saying bfloat16, so
        :meth: would go on casting the *input* down and hand a half
        tensor to a float32 Linear.  The declaration has to move with the
        weights, which is the whole reason this is a method here rather than a
        deepcopy().float() at the call site.

        Used by tensor_env.HeadActor._check_precision, which needs a float32
        reference and, now that the dtype reaches the parameters, no longer has
        one lying around.
        """
        shadow = copy.deepcopy(self)
        shadow.model_type = replace(self.model_type, dtype=Dtype.FP32)
        return shadow.float()


# --------------------------------------------------------------- construction

def build(model_type: ModelType) -> nn.Module:
    """The module *model_type* names, in the dtype it names.

    The import is inside the function on purpose: the model files import
    :class:`Shape` and :class:`ModelType` from here, so a module-level import of
    them would close the cycle.  Everything a caller wants is one call — nobody
    outside a model file should be writing a width down again.
    """
    from tichubot.rl.models.action_scoring import ScorerStack
    from tichubot.rl.models.imperfect_information_critic import ImperfectInformationCritic
    from tichubot.rl.models.perfect_information_critic import PerfectInformationCritic
    from tichubot.rl.models.schupfen import Schupfer
    from tichubot.rl.models.tichu_calling import GrandTichuCaller, TichuCaller

    if model_type.shape is Shape.VALUE_V1:
        # IQL's V lives with the algorithm rather than in models/, and importing
        # rl.iql at module scope here would drag the whole training module into
        # every process that builds a play head.
        from tichubot.rl.iql import StateValue
        return StateValue(model_type).to(model_type.torch_dtype)

    classes = {
        Shape.SCORER_V1: ScorerStack,
        Shape.SCORER_TINY: ScorerStack,
        Shape.SCORER_V1_BIG: ScorerStack,
        Shape.SCORER_V2: ScorerStack,
        Shape.SCORER_V2_BIG: ScorerStack,
        Shape.SCORER_V2_TINY: ScorerStack,
        Shape.TICHU_V2: TichuCaller,
        Shape.TICHU_V2_BIG: TichuCaller,
        Shape.GRAND_V2: GrandTichuCaller,
        Shape.GRAND_V2_BIG: GrandTichuCaller,
        Shape.SCHUPF_V2: Schupfer,
        Shape.SCHUPF_V2_BIG: Schupfer,
        Shape.CRITIC1_V2: PerfectInformationCritic,
        Shape.CRITIC1_V2_BIG: PerfectInformationCritic,
        Shape.CRITIC2_V2: ImperfectInformationCritic,
        Shape.CRITIC2_V2_BIG: ImperfectInformationCritic,
        Shape.TICHU_V1: TichuCaller,
        Shape.TICHU_TINY: TichuCaller,
        Shape.TICHU_V1_BIG: TichuCaller,
        Shape.GRAND_V1: GrandTichuCaller,
        Shape.GRAND_TINY: GrandTichuCaller,
        Shape.GRAND_V1_BIG: GrandTichuCaller,
        Shape.SCHUPF_V1: Schupfer,
        Shape.SCHUPF_TINY: Schupfer,
        Shape.SCHUPF_V1_BIG: Schupfer,
        Shape.CRITIC1_V1: PerfectInformationCritic,
        Shape.CRITIC1_TINY: PerfectInformationCritic,
        Shape.CRITIC1_V1_BIG: PerfectInformationCritic,
        Shape.CRITIC2_V1: ImperfectInformationCritic,
        Shape.CRITIC2_TINY: ImperfectInformationCritic,
        Shape.CRITIC2_V1_BIG: ImperfectInformationCritic,
    }
    return classes[model_type.shape](model_type).to(model_type.torch_dtype)


# ------------------------------------------------------------------- bundles

#: The named model types a CLI takes: one entry per network the run holds, so a
#: single ``--model`` names all of them and a bundle can mix dtypes across heads
#: if a shape ever needs it.  Adding an architecture is a new entry here, not a
#: new flag.
BUNDLES: dict[str, dict[str, ModelType]] = {
    name: {
        "play": ModelType(Shape.SCORER_V1, dtype),
        "tichu": ModelType(Shape.TICHU_V1, dtype),
        "grand": ModelType(Shape.GRAND_V1, dtype),
        "schupf": ModelType(Shape.SCHUPF_V1, dtype),
        "critic": ModelType(Shape.CRITIC1_V1, dtype),
        "critic2": ModelType(Shape.CRITIC2_V1, dtype),
    }
    for name, dtype in (("v1", Dtype.FP32), ("v1_bf16", Dtype.BF16),
                        ("v1_fp16", Dtype.FP16))
}

BUNDLES.update({
    name: {
        "play": ModelType(Shape.SCORER_V1_BIG, dtype),
        "tichu": ModelType(Shape.TICHU_V1_BIG, dtype),
        "grand": ModelType(Shape.GRAND_V1_BIG, dtype),
        "schupf": ModelType(Shape.SCHUPF_V1_BIG, dtype),
        "critic": ModelType(Shape.CRITIC1_V1_BIG, dtype),
        "critic2": ModelType(Shape.CRITIC2_V1_BIG, dtype),
    }
    for name, dtype in (("v1_big", Dtype.FP32), ("v1_big_bf16", Dtype.BF16),
                        ("v1_big_fp16", Dtype.FP16))
})

#: The ``V2`` bundles: all six networks normed, not just the play head.  The
#: play head is the only one that was *measured* failing a half dtype, but it is
#: also the only one anybody looked at, and "the five others carry no such
#: measurement" is an absence of evidence rather than the other thing.  Same
#: widths as the ``v1`` line throughout, so ``v2_big`` costs what ``v1_big``
#: costs, and ``v2_big_bf16`` is the full-bfloat16 run.
#:
#: Run ``v2`` (float32 weights) under ``amp: bf16`` for the other arrangement —
#: bfloat16 arithmetic against float32 weights, which is the one that keeps the
#: optimiser step.
#:
#: Note what a half *bundle* does and does not buy.  These are 4 to 26 M
#: parameters, so bfloat16 weights save 8 MB on ``v1`` and 53 MB on ``v1_big``
#: against the ~13 GB a wave holds; the memory is in the activations, and those
#: follow the arithmetic rather than the storage.  What the parameter dtype
#: decides instead is the *step*: a bfloat16 weight of 0.05 and an AdamW update
#: of ``lr_policy`` 1e-5 add to 0.05 exactly, because the representable values
#: there are 2e-4 apart.  A half bundle with no float32 master copy trains at
#: lr 3e-4 and stands still at 1e-5 — see :func:`grad_scaler`.
BUNDLES.update({
    f"v2{size}{suffix}": {
        kind: ModelType(shape, dtype)
        for kind, shape in zip(
            ("play", "tichu", "grand", "schupf", "critic", "critic2"), shapes)
    }
    for size, shapes in (
        ("", (Shape.SCORER_V2, Shape.TICHU_V2, Shape.GRAND_V2, Shape.SCHUPF_V2,
              Shape.CRITIC1_V2, Shape.CRITIC2_V2)),
        ("_big", (Shape.SCORER_V2_BIG, Shape.TICHU_V2_BIG, Shape.GRAND_V2_BIG,
                  Shape.SCHUPF_V2_BIG, Shape.CRITIC1_V2_BIG, Shape.CRITIC2_V2_BIG)))
    for suffix, dtype in (("", Dtype.FP32), ("_bf16", Dtype.BF16),
                          ("_fp16", Dtype.FP16))
})

#: The mixed bundles a TPU wants: the play head in float32, everything else in
#: bfloat16.  Not a compromise chosen for speed -- ``SCORER_V1`` is the one shape
#: here that *no* half dtype computes, and ``rl/models/action_scoring.py`` is the
#: measurement.  Its logits carry a per-state common-mode offset with a standard
#: deviation of ~4e4 while the structure the softmax has to resolve sits four
#: orders below it, so bfloat16's 8 mantissa bits quantise the policy away: a
#: different greedy move on one decision in six, 5% apart in total variation, and
#: it never raises.  :meth:`~tichubot.env.tensor_env.HeadActor._check_precision`
#: is what refuses it.
#:
#: The other five carry no such measurement and no pedestal, and between them
#: they are most of the parameter memory.  A ``SCORER_V2`` -- a norm between
#: every Linear and its ReLU, and logits centred within each state -- is what
#: would let the play head join them, and no checkpoint in this repo is written
#: in one.
BUNDLES.update({
    f"{name}_tpu": types | {"play": ModelType(shape, Dtype.FP32)}
    for name, types, shape in (
        ("v1", BUNDLES["v1_bf16"], Shape.SCORER_V1),
        ("v1_big", BUNDLES["v1_big_bf16"], Shape.SCORER_V1_BIG),
    )
})

#: The narrowed networks, as a bundle so a test asks for them by name the way a
#: run asks for the real ones.  Not offered on any CLI — ``ppo.py --model`` reads
#: :data:`BUNDLES`, which this is deliberately not in.
TINY_BUNDLE: dict[str, ModelType] = {
    "play": ModelType(Shape.SCORER_TINY),
    "tichu": ModelType(Shape.TICHU_TINY),
    "grand": ModelType(Shape.GRAND_TINY),
    "schupf": ModelType(Shape.SCHUPF_TINY),
    "critic": ModelType(Shape.CRITIC1_TINY),
    "critic2": ModelType(Shape.CRITIC2_TINY),
}

#: float32 everywhere, which is what every checkpoint under ``checkpoints/``
#: holds and what the run did before this file existed.
DEFAULT_BUNDLE = "v1"


def bundle(name: str = DEFAULT_BUNDLE) -> dict[str, ModelType]:
    """The named bundle, or a ``ValueError`` naming the ones that exist."""
    try:
        return BUNDLES[name]
    except KeyError:
        raise ValueError(
            f"--model {name!r} is not one of {sorted(BUNDLES)}") from None



# ------------------------------------------------------------- the warm start

def _model_dtype(module) -> torch.dtype | None:
    declared = getattr(module, "model_type", None)
    return None if declared is None else declared.torch_dtype


def load_state_dict_strict(module, state_dict: dict, *, source: str = "",
                           dtype: torch.dtype | None = None) -> None:
    """*state_dict* into *module*, or a :class:`CheckpointMismatch` saying why not.

    Three questions, in the order that makes the message useful.  Are these the
    same keys — a different architecture usually differs here first.  Is every
    tensor the same shape — same architecture, different widths.  Is every
    floating tensor the declared dtype — which ``load_state_dict`` would answer
    by quietly converting, and which is the half that has to be checked *before*
    the copy rather than after it.

    *dtype* overrides what the module declares, for the one caller that loads a
    slice of a checkpoint into a submodule: :func:`~tichubot.rl.iql.warm_start_v`
    takes the ``state_encoder.`` keys out of a play head and puts them in V's
    tower, which owns no :class:`ModelType` of its own.
    """
    where = f" from {source}" if source else ""
    declared = getattr(module, "model_type", None)
    named = f"{declared}" if declared is not None else type(module).__name__
    want = module.state_dict()

    missing = sorted(set(want) - set(state_dict))
    extra = sorted(set(state_dict) - set(want))
    if missing or extra:
        raise CheckpointMismatch(
            f"{named} cannot load{where}: this is not the same architecture."
            + (f"  Missing {len(missing)} key(s), first {missing[0]!r}." if missing else "")
            + (f"  Unexpected {len(extra)} key(s), first {extra[0]!r}." if extra else ""))

    for key, have in want.items():
        got = state_dict[key]
        if tuple(got.shape) != tuple(have.shape):
            raise CheckpointMismatch(
                f"{named} cannot load{where}: {key!r} is {tuple(got.shape)} on "
                f"disk and {tuple(have.shape)} in this shape")

    want_dtype = dtype if dtype is not None else _model_dtype(module)
    if want_dtype is not None:
        for key, got in state_dict.items():
            if torch.is_floating_point(got) and got.dtype is not want_dtype:
                raise CheckpointMismatch(
                    f"{named} cannot load{where}: {key!r} is {got.dtype} on disk "
                    f"and this model type is {want_dtype}.  load_state_dict would "
                    f"convert it silently, which is what this refuses.  Convert the "
                    f"file first:  python -m tichubot.scripts.convert_checkpoint "
                    f"{source or '<path>'} --dtype {Dtype.of(want_dtype).value}")

    module.load_state_dict(state_dict)


def detect_type(kind: str, path: str | Path) -> ModelType:
    """The float32 bundle entry for *kind* whose layout the file at *path* fits.

    Falls back to the default bundle when nothing fits or the file is missing,
    so :func:`load_into` reports the mismatch as before.
    """
    if not Path(path).exists():
        return BUNDLES[DEFAULT_BUNDLE][kind]
    state_dict = torch.load(str(path), map_location="cpu", weights_only=True)
    for name in ("v1", "v2", "v1_big", "v2_big"):
        model_type = BUNDLES[name][kind]
        try:
            load_state_dict_strict(model_type.build(), state_dict, source=str(path))
        except CheckpointMismatch:
            continue
        return model_type
    return BUNDLES[DEFAULT_BUNDLE][kind]


def load_into(module, path: str | Path, *, dtype: torch.dtype | None = None) -> None:
    """A checkpoint file into *module*, strictly.  See :func:`load_state_dict_strict`."""
    state_dict = torch.load(str(path), map_location="cpu")
    load_state_dict_strict(module, state_dict, source=str(path), dtype=dtype)


# --------------------------------------------------------- device and scaler

def require_supported(dtype: Dtype, device) -> None:
    """Raise unless *device* runs *dtype* on silicon rather than by emulation.

    The old ``precision._is_native``, kept but inverted in role: it used to pick
    a dtype and now it only checks the one that was declared.  Explicit rather
    than ``torch.cuda.is_bf16_supported()``, which answers yes on cards that
    emulate bfloat16 — slower than the float32 it would be replacing.

    CPU warns instead of raising, and that is not laziness.  The Python rollout
    path runs its workers on the CPU (see ``env/pool.py``) while the learner sits
    on the accelerator, so a strict CPU refusal would make every half bundle
    unusable with ``--env python``.  A half dtype on a CPU is correct and slow,
    which is a different thing from wrong.
    """
    if dtype is Dtype.FP32:
        return
    device_type = torch.device(device).type
    if device_type == "cpu":
        print(f"!! {dtype.value} on the cpu is emulated and slow - correct, but "
              f"not what this dtype is for")
        return
    if device_type == "cuda":
        # Ampere for bfloat16; Turing already has float16 tensor cores.
        want = 8 if dtype is Dtype.BF16 else 7
        have = torch.cuda.get_device_capability()[0]
        if have < want:
            raise ValueError(
                f"{dtype.value} needs compute capability {want}.x and this card "
                f"is {have}.x, so it would be emulated rather than native - "
                f"slower than the float32 it replaces")
        return
    if device_type == "xla":
        # A TPU's matrix unit is a bfloat16 one.  float16 there is emulated.
        if dtype is not Dtype.BF16:
            raise ValueError(f"{dtype.value} on a TPU is emulated; its matrix "
                             f"unit is a bfloat16 one")
        return
    if device_type != "xpu":
        # XPU exposes both throughout; there is no emulated tier to fall off.
        raise ValueError(f"{dtype.value} on {device_type} is not known to be native")


def grad_scaler(dtype: Dtype, device="cpu"):
    """A loss scaler, and under this policy it is always a disabled one.

    Worth being explicit about, because it is the one thing the move from
    autocast to real parameter dtypes *took away* rather than inverted.

    A ``GradScaler`` exists to stop float16 gradients underflowing to zero, and
    it works by unscaling them into the float32 master parameters the optimiser
    actually steps.  There is no master copy here: the model type puts the
    parameters themselves in float16, so the gradients are float16 too and
    ``GradScaler.unscale_`` refuses them outright — *"Attempting to unscale FP16
    gradients"* — because there is nowhere to put the result.  bfloat16 never
    needed one, carrying float32's exponent range.

    So a disabled scaler, returned rather than ``None`` so that ``update_head``,
    ``update_critic`` and ``train_bc`` keep the single code path they already
    have: ``scale``, ``unscale_`` and ``update`` are no-ops on it and ``step`` is
    a plain ``opt.step()``.  The consequence to know about is that a float16
    bundle has no underflow protection at all — its small gradients round to
    zero and stay there.  Reviving this means fp32 master weights, which is the
    same follow-up the module docstring names for bfloat16's step size.
    """
    return torch.amp.GradScaler(torch.device(device).type, enabled=False)
