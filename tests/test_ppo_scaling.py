"""The four things done to make an iteration cheaper, each pinned to a test.

None of these change what PPO computes, which is the whole claim and therefore
the whole thing to check.  ``tests/test_tensor_ppo.py`` already runs both
environments to the same weights and is what says the *arithmetic* is untouched;
this file covers the four mechanisms that arithmetic now runs through.

* **Model types** declare a network's architecture and dtype up front, and a
  warm start either matches the declaration or raises.  The dtype reaches the
  parameters, so what has to keep holding is that every network still hands
  float32 to the distributions downstream — the segment softmax and the
  log-probability ratio are what would go wrong first if it stopped — and that
  a play head whose declared dtype does not reproduce the float32 policy is
  refused where the reason is still in hand.
* **The rollout's scorer runs under no_grad.**  ``--graphs`` calls it as an
  argument expression, outside the actor method whose decorator was supposed to
  cover it, so the learner's play head was building a backward graph every tick
  of every wave and dropping it unused.
* **The diagnostics come back as device tensors** and are read once per head per
  iteration instead of four times per minibatch.  What the caller sees is still
  floats, which is what the test checks, because everything above ``update_head``
  formats them.
* **Two ranks train to the same weights.**  Gloo on CPU stands in for NCCL on two
  cards; the collectives, the shared minibatch schedule and the rank-0 gating of
  the evaluation are the same code either way, and this is the only place they
  can be exercised without the second card.
"""
import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path

import pytest
import torch

from tichubot.env import tensor_env as te
from tichubot.eval.simulate import build_model
from tichubot.rl.models.action_scoring import ScorerStack
from tichubot.rl.ppo import ppo
from tichubot.env import distributed
from tichubot.rl.models.perfect_information_critic import PerfectInformationCritic
from tichubot.env import env
from tichubot.rl.models.model_type import (
    CheckpointMismatch,
    Dtype,
    grad_scaler,
    ModelType,
    PrecisionOverflow,
    Shape,
    bundle,
    load_state_dict_strict,
    require_supported,
)
from tichubot.scripts.convert_checkpoint import convert

SEEDS = list(range(40, 56))


@pytest.fixture(scope="module")
def collected():
    """One small tensor iteration, shared by everything that needs a stream."""
    heads = ppo.build_heads()
    critic = PerfectInformationCritic(ModelType(Shape.CRITIC1_TINY))
    critic2 = ModelType(Shape.CRITIC2_TINY).build()
    return heads, critic, ppo.collect_tensor(heads, critic, critic2, SEEDS,
                                             parallel=16, device="cpu")


# ----------------------------------------------------------------- model types

def test_a_model_type_reaches_the_parameters_and_not_the_edges():
    """The inversion, in one assertion each way.

    The dtype is what the weights are *made of* — that is the change from the
    autocast policy this replaced — and the network still hands float32 to
    everything downstream, because a segment softmax, a Bernoulli and the PPO
    ratio are all written for float32 and none of them were touched.
    """
    for dtype in (Dtype.BF16, Dtype.FP16):
        model = ModelType(Shape.SCORER_V1, dtype).build()
        assert next(model.parameters()).dtype is dtype.torch, dtype
        states, cand, seg, _ = _packed()
        assert model(states, cand, seg).dtype is torch.float32, dtype


def test_every_network_in_a_bundle_answers_the_same_way():
    """All five, because all five are threaded through the same update."""
    for kind, model_type in bundle("v1_bf16").items():
        model = model_type.build()
        assert model.model_type is model_type, kind
        assert next(model.parameters()).dtype is torch.bfloat16, kind


def test_a_warm_start_refuses_the_wrong_shape():
    """A different architecture under the same name, which used to be absorbed.

    ``ScorerStack`` answered this by rebuilding itself to match the incoming
    ``state_dict``, so a run could warm start into a network nobody had asked for
    and never find out.  The error has to name the key, because "these are not
    the same architecture" is not actionable on its own.
    """
    # Same keys, different widths: the tichu caller and the schupf head are both
    # net.0/2/4 over three Linears, which is exactly the case a key-set check
    # alone would wave through.
    tichu = ModelType(Shape.TICHU_V1).build()
    with pytest.raises(CheckpointMismatch, match=r"net\.0\.weight"):
        load_state_dict_strict(tichu, ModelType(Shape.SCHUPF_V1).build().state_dict(),
                               source="a schupf head")

    # Different depth, so the key sets differ and the message says which key.
    critic = ModelType(Shape.CRITIC1_V1).build()
    with pytest.raises(CheckpointMismatch, match="not the same architecture"):
        load_state_dict_strict(critic, ModelType(Shape.CRITIC1_TINY).build().state_dict())


def test_a_warm_start_refuses_the_wrong_dtype():
    """The half of it ``load_state_dict`` would have done silently.

    Every checkpoint under ``checkpoints/`` is float32, so this is the case a
    half bundle actually meets, and converting is a step the user takes rather
    than one the run takes for them — the message says so.
    """
    half = ModelType(Shape.SCORER_V1, Dtype.BF16).build()
    fp32 = build_model().state_dict()
    with pytest.raises(CheckpointMismatch, match="convert_checkpoint"):
        load_state_dict_strict(half, fp32, source="checkpoints/bc.pt")
    # And the conversion is what gets it across.
    load_state_dict_strict(half, convert(fp32, Dtype.BF16))


def test_a_declared_dtype_the_device_would_emulate_is_refused():
    """Checked before anything is built, so a slow run says so on line one.

    ``xla`` and ``xpu`` answer from a string, so this pins the rule rather than
    the box the test happens to run on.  The CPU warns instead of raising: the
    Python rollout path runs its workers there while the learner is on the card,
    so refusing would make every half bundle unusable with ``--env python``.
    """
    with pytest.raises(ValueError, match="emulated"):
        require_supported(Dtype.FP16, "xla")
    require_supported(Dtype.BF16, "xla")
    require_supported(Dtype.FP16, "xpu")
    # float32 is never a question, on any device.
    require_supported(Dtype.FP32, "xla")
    # A warning, not a refusal.
    require_supported(Dtype.BF16, "cpu")


def _trained_play_head(dtype: Dtype):
    """The BC checkpoint at *dtype*, through the registry rather than by filename.

    Spelling the file out here is how this test silently skips forever the day
    ``checkpoints/models.py`` is repointed, which is the day it is most wanted.
    """
    from tichubot import checkpoints

    play = Path(checkpoints.resolve("bc"))
    if not play.exists():
        pytest.skip("no trained play head on disk")
    heads = ppo.build_heads()
    heads.play = ModelType(Shape.SCORER_V1, dtype).build()
    load_state_dict_strict(
        heads.play, convert(torch.load(str(play), map_location="cpu"), dtype))
    return heads


@pytest.mark.parametrize("dtype", [Dtype.FP16, Dtype.BF16])
def test_half_precision_on_the_play_head_is_refused(dtype):
    """The regression, and the wider finding underneath it.

    float16 was the crash: NaN logits make every row of a segment miss its own
    maximum, ``_seg_argmax``'s sentinel escaped into a gather, and CUDA killed the
    context somewhere else entirely with a traceback naming an unrelated line.
    bfloat16 never crashed at all, which is worse — it quietly played a different
    policy, disagreeing with float32 by ~5% in total variation.  Both are refused
    where the reason is still in hand.

    On the real weights, because both failures are a property of the
    parameterisation they were trained in and a randomly initialised head
    reproduces neither.  This is what makes ``SUPPORTED`` able to admit all three
    dtypes for ``SCORER_V1`` without that being a claim that all three work: the
    refusal is measured against a float32 shadow rather than declared.
    """
    with pytest.raises(PrecisionOverflow, match="does not reproduce"):
        ppo.collect_tensor(_trained_play_head(dtype),
                           ModelType(Shape.CRITIC1_TINY).build(),
                           ModelType(Shape.CRITIC2_TINY).build(),
                           list(range(300, 308)), parallel=8, device="cpu")


# --------------------------------------------------------------- SCORER_V2

def _blocks(shape, gain=1.0, seed=0, dtype=Dtype.FP32):
    """A play head of *shape* and one real tick's worth of packed blocks.

    *gain* scales every parameter, which is the crude stand-in for what training
    does to a network that has nothing holding its layer gains at 1.
    """
    torch.manual_seed(seed)
    model = ModelType(shape, dtype).build()
    if gain != 1.0:
        with torch.no_grad():
            for p in model.parameters():
                p.mul_(gain)
    states, cand, seg, counts = _packed()
    return model, states, cand, seg, counts


def _offsets(logits, seg, counts):
    """The per-state common mode — what a segment softmax throws away."""
    return logits.new_zeros(counts.numel()).index_add_(0, seg, logits) / counts


def test_the_v2_play_head_pins_its_common_mode_at_zero():
    """The half of ``SCORER_V2`` that makes a half dtype possible.

    Not "smaller than V1's" — *zero*, at any weight scale, because the forward
    subtracts it rather than because training was asked nicely.  That is the
    property the module docstring calls "an end that cannot build a pedestal",
    and it is what leaves all 8 of bfloat16's mantissa bits on the structure the
    softmax actually has to resolve.  ``SCORER_V1`` is the control: same states,
    same treatment, and its offset grows with the gain.
    """
    for gain in (1.0, 4.0):
        v2, states, cand, seg, counts = _blocks(Shape.SCORER_V2, gain)
        logits = v2(states, cand, seg)
        offset = _offsets(logits, seg, counts)
        spread = (logits - offset[seg]).abs().mean()
        assert offset.abs().max() < 1e-5 * spread.clamp(min=1.0), gain

        v1 = _blocks(Shape.SCORER_V1, gain)[0]
        assert _offsets(v1(states, cand, seg), seg, counts).abs().max() > 0


def test_centring_the_logits_moves_no_policy():
    """It had better not: shift-invariance is *why* nothing pushed back on the
    offset in the first place.  So the centring is free in the only sense that
    matters — the distribution, the log-probability of a taken move, and the
    entropy are the uncentred ones to float32's precision."""
    model, states, cand, seg, counts = _blocks(Shape.SCORER_V2, gain=4.0)
    logits = model(states, cand, seg)
    shifted = logits + torch.tensor([3.0, -7.0, 100.0, 0.5])[seg]
    taken = torch.tensor([1, 0, 3, 1])
    for name, a, b in zip(("taken", "logp", "entropy"),
                          env.play_dist(model, states, cand, seg, counts, taken),
                          _play_dist_of(shifted, seg, counts, taken)):
        assert torch.allclose(a, b, atol=1e-4), name


def _play_dist_of(logits, seg, counts, taken):
    """``env.play_dist``'s tail over logits already in hand."""
    from tichubot.rl.bc import segment_logsumexp, taken_offsets
    logp_all = logits - segment_logsumexp(logits, seg, counts.numel())[seg]
    entropy = -logp_all.new_zeros(counts.numel()).index_add_(
        0, seg, logp_all.exp() * logp_all)
    return taken, logp_all[taken_offsets(counts, taken)], entropy


def test_a_half_v2_play_head_is_not_refused():
    """The counterpart of ``test_half_precision_on_the_play_head_is_refused``.

    Same guard, same limit, same real rollout — and the point of the shape is
    that it passes.  What this does *not* claim is that bfloat16 is free: a nine
    layer stack rounds nine times and the measured disagreement with float32
    lands in the tenths of a percent, against the guard's 1%.  It claims the
    failure mode V1 has is gone, not that the arithmetic is exact.
    """
    heads = ppo.build_heads()
    heads.play = ModelType(Shape.SCORER_V2, Dtype.BF16).build()
    ppo.collect_tensor(heads, ModelType(Shape.CRITIC1_TINY).build(),
                       ModelType(Shape.CRITIC2_TINY).build(),
                       list(range(300, 308)), parallel=8, device="cpu")


def test_every_head_in_a_v2_bundle_is_normed_and_only_the_scorer_drops_its_bias():
    """The shape of the claim, in the one place it is cheap to check.

    A run in a half dtype is a run in a half dtype: the play head is the only
    one anybody *measured* failing, which is not the same as the only one that
    could.  So all six carry the norms — and exactly one of them drops its
    output bias, because on a play logit a constant is invisible to the softmax
    and on every other head it is a quantity the head is meant to learn.
    """
    from torch import nn
    for kind, model_type in bundle("v2").items():
        net = model_type.build()
        seq = net.scorer.net if kind == "play" else net.net
        relus = [i for i, m in enumerate(seq) if isinstance(m, nn.ReLU)]
        assert relus, kind
        for i in relus:
            assert isinstance(seq[i - 1], nn.LayerNorm), (kind, i)
        assert isinstance(seq[-2], nn.LayerNorm), kind
        assert (seq[-1].bias is None) == (kind == "play"), kind
    # and the towers keep theirs: a tower output is an embedding, not a logit
    assert bundle("v2")["play"].build().state_encoder.net[-1].bias is not None


def test_autocast_is_measured_and_not_trusted():
    """The hole autocast opens in the guard, and the patch for it.

    ``HeadActor`` used to exempt a float32 play head from
    ``_check_precision`` outright, which is right only while "float32" names
    the arithmetic as well as the storage.  Under an open autocast region it
    names neither, and the trained ``SCORER_V1`` — whose logits sit on a
    pedestal four orders above the structure the softmax has to resolve — plays
    a measurably different policy while every dtype in the run still reads
    float32.  A TPU does the same thing for a different reason; see
    ``tpu.set_matmul_precision``.
    """
    heads = _trained_play_head(Dtype.FP32)
    args = (ModelType(Shape.CRITIC1_TINY).build(),
            ModelType(Shape.CRITIC2_TINY).build(), list(range(300, 312)))
    kwargs = dict(parallel=12, device="cpu")

    ppo.collect_tensor(heads, *args, **kwargs)          # float32 arithmetic: fine
    with pytest.raises(PrecisionOverflow, match="does not reproduce"):
        with ppo.autocast("cpu", "bf16"):
            ppo.collect_tensor(heads, *args, **kwargs)

    # And the shape that exists so that this passes.
    heads.play = ModelType(Shape.SCORER_V2).build()
    with ppo.autocast("cpu", "bf16"):
        ppo.collect_tensor(heads, *args, **kwargs)


def test_amp_and_a_half_bundle_are_alternatives():
    """Both at once means somebody expected to be paid twice.  ``fp16`` is
    refused separately: it wants a live ``GradScaler`` and ``grad_scaler``
    builds a disabled one, for the reason its own docstring gives."""
    with pytest.raises(SystemExit, match="GradScaler"):
        ppo.autocast("cpu", "fp16")


def test_v2_is_not_v1s_checkpoint_in_either_direction():
    """Same widths and the same I/O, so nothing but the key check separates them
    — and a run that warm started across the two would be loading a network
    whose logits mean something else."""
    v1 = ModelType(Shape.SCORER_V1).build()
    v2 = ModelType(Shape.SCORER_V2).build()
    with pytest.raises(CheckpointMismatch, match="not the same architecture"):
        load_state_dict_strict(v2, v1.state_dict(), source="a v1 play head")
    with pytest.raises(CheckpointMismatch, match="not the same architecture"):
        load_state_dict_strict(v1, v2.state_dict(), source="a v2 play head")



# ------------------------------------------------ the parameterisation itself

def _packed():
    """Four states and eleven candidates cut into four blocks."""
    return (torch.randn(4, 245), torch.randn(11, 90),
            torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3]),
            torch.tensor([3, 2, 4, 2]))


def test_the_seg_argmax_sentinel_cannot_leave_as_an_index():
    """Whatever the scores are, the answer indexes inside its own block.

    The sentinel is unreachable while every segment holds a candidate and no
    score is NaN, which is every real rollout.  It is pinned anyway because the
    failure it caused was an out-of-bounds device read whose traceback pointed at
    an unrelated line.
    """
    seg, counts = torch.tensor([0, 0, 0, 1, 1]), torch.tensor([3, 2])
    for scores in (torch.tensor([1.0, 2.0, float("nan"), 0.5, 3.0]),
                   torch.tensor([float("nan")] * 5),
                   torch.tensor([1.0, float("inf"), float("inf"), 0.5, 3.0]),
                   torch.tensor([-float("inf")] * 5)):
        taken = te._seg_argmax(scores, seg, counts)
        assert bool(((taken >= 0) & (taken < counts)).all()), (scores, taken)


def test_a_healthy_block_still_picks_the_true_argmax():
    """And the clamp changed nothing for scores that are finite."""
    torch.manual_seed(0)
    counts = torch.tensor([3, 2, 4])
    seg = torch.repeat_interleave(torch.arange(3), counts)
    scores = torch.randn(int(counts.sum()))
    taken = te._seg_argmax(scores, seg, counts)
    starts = counts.cumsum(0) - counts
    for i, (start, n) in enumerate(zip(starts.tolist(), counts.tolist())):
        assert int(taken[i]) == int(scores[start : start + n].argmax())


def test_the_sorted_seg_argmax_is_the_scatter_one():
    """XLA's version: same index, ties to the first, empty blocks and bad scores in bounds."""
    g = torch.Generator().manual_seed(0)
    for trial in range(300):
        counts = torch.randint(0, 9, (int(torch.randint(1, 30, (1,), generator=g)),),
                               generator=g, dtype=torch.int32)
        seg = torch.repeat_interleave(torch.arange(counts.numel()), counts.long())
        scores = torch.randint(-2, 2, (seg.numel(),), generator=g).float()
        real = counts > 0
        assert torch.equal(te._seg_argmax_sorted(scores, seg, counts)[real],
                           te._seg_argmax(scores, seg, counts)[real]), trial
    seg, counts = torch.tensor([0, 0, 0, 1, 1]), torch.tensor([3, 2])
    for scores in (torch.tensor([float("nan")] * 5), torch.tensor([-float("inf")] * 5)):
        taken = te._seg_argmax_sorted(scores, seg, counts)
        assert bool(((taken >= 0) & (taken < counts)).all())


def test_the_dtype_stops_at_the_parameters(collected):
    """A half-dtype network hands back float32 however it computed.

    The property the ratio rests on, and the one thing that had to survive the
    move from autocast to real parameter dtypes.  ``play_dist``'s segment
    logsumexp, ``binary_dist``'s Bernoulli and the loss are all written for
    float32; what keeps them seeing it is now ``TypedModule``'s cast-in/cast-out
    at each network's own edge rather than a wrapper the caller had to remember
    to apply.
    """
    heads = ppo.build_heads("v1_bf16")
    obs = torch.randn(8, 245)

    assert next(heads.tichu.parameters()).dtype is torch.bfloat16
    assert heads.tichu(obs).dtype is torch.float32

    actor = te.HeadActor(heads, greedy=True)
    seat = torch.zeros(8, dtype=torch.long)
    for ask in (actor.grand, actor.tichu, actor.schupf):
        _, logp = ask(obs, seat)
        assert logp.dtype is torch.float32, ask


def test_a_half_dtype_head_still_takes_a_finite_step(collected):
    """The update running end to end on parameters that really are bfloat16.

    Both halves are the point.  Finite, because the loss, the ratio and the
    entropy are float32 either way and only the weights moved.  And *moved*,
    because bfloat16 keeps 8 mantissa bits and an update smaller than half the
    gap between two representable values rounds straight back to the weight it
    started from — which is silent, and is the failure mode
    ``rl/models/model_type.py`` warns about for a long run at ``--lr-policy 1e-5``.
    At the lr here it clears; this is what would say so if it stopped.
    """
    _, critic, data = collected
    heads = ppo.build_heads("v1_bf16")
    for kind in ppo.KINDS:
        head = heads.modules()[kind]
        before = [p.detach().clone() for p in head.parameters()]
        ppo.update_head(kind, head, torch.optim.SGD(head.parameters(), lr=1e-3),
                        data.streams[kind], 1, 64)
        assert all(torch.isfinite(p).all() for p in head.parameters()), kind
        assert any(not torch.equal(b, p) for b, p in zip(before, head.parameters())), \
            f"{kind} did not move in bfloat16"


def test_the_fp16_scaler_is_inert_and_the_update_runs_anyway(collected):
    """What real float16 parameters cost, pinned so it is not rediscovered.

    Under the autocast policy this replaced, the parameters stayed float32 and a
    live ``GradScaler`` unscaled the float16 gradients into them.  With the dtype
    on the parameters there is no float32 master copy to unscale *into*, and
    torch says so outright — ``unscale_`` raises "Attempting to unscale FP16
    gradients".  So :func:`~tichubot.rl.models.model_type.grad_scaler` returns a
    disabled scaler for every dtype, the update keeps its single code path, and
    a float16 bundle runs with no underflow protection.  That last part is a real
    cost and the reason this test says it out loud.
    """
    _, _, data = collected
    head = ppo.build_heads("v1_fp16").modules()["schupf"]
    opt = torch.optim.SGD(head.parameters(), lr=1e-3)
    scaler = grad_scaler(Dtype.FP16)
    assert not scaler.is_enabled(), "a live scaler cannot unscale fp16 parameters"

    start = [p.detach().clone() for p in head.parameters()]
    for _ in range(8):
        ppo.update_head("schupf", head, opt, data.streams["schupf"], 1, 64,
                        scaler=scaler)
    assert all(torch.isfinite(p).all() for p in head.parameters())
    assert any(not torch.equal(b, p) for b, p in zip(start, head.parameters())), \
        "the update never took a step"


# ------------------------------------------------------- the rollout's no_grad

def test_the_rollout_scorer_does_not_build_a_backward_graph():
    """The learner's play head has ``requires_grad`` parameters all through
    collection, so scoring a rollout with autograd on builds a backward graph per
    tick and drops it unread — and under ``--graphs`` its activations would be
    held in the retained pool for the life of the run.

    Both paths are checked, because the captured one reaches the head through
    :meth:`HeadActor.play_logits` rather than through ``play``, and that is a
    second ``@torch.no_grad()`` to have got right.
    """
    heads = ppo.build_heads()
    for module in heads.modules().values():
        module.train()
    seen = []
    inner = ScorerStack.score

    def spy(self, z_s, cand_feats, seg=None, blocks=None):
        out = inner(self, z_s, cand_feats, seg, blocks)
        seen.append((torch.is_grad_enabled(), out.requires_grad))
        return out

    seeds = list(range(8))
    ScorerStack.score = spy
    try:
        te.TensorDriver(te.HeadActor(heads), device="cpu").run(seeds)
        eager = len(seen)
        padded = te.TensorDriver(te.HeadActor(heads), device="cpu", graphs=True,
                                 graph_budget=3)
        padded.run(seeds)
        padded.run(seeds)
    finally:
        ScorerStack.score = inner

    assert eager and len(seen) > eager, "one of the two paths was never reached"
    assert not any(grad for grad, _ in seen), "the scorer ran with autograd enabled"
    assert not any(needs for _, needs in seen), "the rollout holds a backward graph"


# ---------------------------------------------------------------- the syncs

def test_the_loss_reports_tensors_and_the_update_reports_floats(collected):
    """Where the per-minibatch device-to-host reads went.

    ``ppo_loss`` is entered ~1000 times an iteration at ``--minibatch 1024``, and
    four ``.item()`` calls in it were four full pipeline drains apiece for
    numbers not read until the iteration ended.  They are accumulated on device
    now — but everything above ``update_head`` formats these, so that is where
    they have to turn back into floats.
    """
    logp = torch.randn(64).log_softmax(0)
    loss, stats = ppo.ppo_loss(logp, logp.clone(), torch.randn(64), torch.rand(64))
    assert all(isinstance(v, torch.Tensor) for v in stats.values()), stats
    # Still neutral at the first epoch, which is what the rescore buys.
    assert float(stats["kl"]) == pytest.approx(0.0, abs=1e-6)
    assert float(stats["clipfrac"]) == 0.0

    _, _, data = collected
    head = ppo.build_heads().modules()["play"]
    out = ppo.update_head("play", head, torch.optim.SGD(head.parameters(), lr=0.0),
                          data.streams["play"], 1, 64)
    for key in ("loss", "kl", "clipfrac", "entropy", "entropy0", "adv_std",
                "logp_drift", "ent_coef"):
        assert isinstance(out[key], float), (key, type(out[key]))
    assert isinstance(out["n"], int)


def test_the_gradient_norm_is_the_one_before_the_clip(collected, monkeypatch):
    """Both numbers, and the one property that makes them worth logging.

    ``GRAD_CLIP`` is a constant nobody retunes, so "20.0" on its own says
    nothing about whether it is a safety net or a permanent leash — only the
    norm it acts on does, and only if that norm is the *pre*-clip one.  So the
    reported value has to be identical whether the clip fired on every
    minibatch or on none, which is what forcing it to both ends checks.  lr 0
    and a fixed seed keep the two runs the same arithmetic.
    """
    _, critic, data = collected
    head = ppo.build_heads().modules()["play"]

    def run(limit):
        monkeypatch.setattr(ppo, "GRAD_CLIP", limit)
        torch.manual_seed(11)
        return (ppo.update_head("play", head,
                                torch.optim.SGD(head.parameters(), lr=0.0),
                                data.streams["play"], 1, 64),
                ppo.update_critic(critic,
                                  torch.optim.SGD(critic.parameters(), lr=0.0),
                                  data.pstates, data.returns, 1, 64))

    always, never = run(0.0), run(1e9)
    for a, n in zip(always, never):
        assert a["grad_clipped"] == 1.0 and n["grad_clipped"] == 0.0
        assert a["grad_norm"] > 0.0
        assert a["grad_norm"] == pytest.approx(n["grad_norm"], rel=1e-5)
        assert isinstance(a["grad_norm"], float)

    # and the line they go on, which stays empty for an update that never ran
    assert "|g|" in ppo._grad(always[0]) and ppo._grad({}) == ""


def test_the_advantage_scale_survived_being_moved(collected):
    """``adv_std`` is still the raw scale, ddof=1, before the unit normalisation.

    It moved into :func:`ppo._normalise` so that the distributed path could take
    the same moments off summed statistics.  The single-process branch still
    literally calls ``torch.std``, and this is what says so.
    """
    _, _, data = collected
    head = ppo.build_heads().modules()["play"]
    stream = data.streams["play"]
    out = ppo.update_head("play", head, torch.optim.SGD(head.parameters(), lr=0.0),
                          stream, 1, 64)
    assert out["adv_std"] == pytest.approx(float(stream.advantages.std()), abs=1e-6)
    assert out["n"] == len(stream)


# ------------------------------------------------------------------ two ranks

def test_the_no_op_process_group_is_genuinely_a_no_op():
    """Everything above ``main`` is written against ``Dist``, including one card."""
    solo = distributed.Dist()
    assert not solo.enabled and solo.is_main and solo.world == 1
    assert solo.min_int(7) == 7 and solo.sum_int(7) == 7
    assert solo.device("cuda") == "cuda", "a single-process run keeps its device"
    held = torch.ones(3)
    assert torch.equal(solo.sum_(held), torch.ones(3))
    assert solo.broadcast_object({"a": 1}) == {"a": 1}


def _probe_rank(rank, world, port):
    """One rank of :func:`test_the_collective_probe_and_the_byte_broadcast`."""
    import torch.distributed as tdist
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    from tichubot.env import distributed as dmod

    tdist.init_process_group(backend="gloo")
    try:
        group = dmod.Dist(rank=rank, world=world, local_rank=rank, backend="gloo")
        dmod._checked(group)
        mine = 5 if rank == 0 else 3
        assert (group.min_int(mine), group.sum_int(mine)) == (3, 8)
        obj ={"paths": {"policy": "runs/a.pt"}, "prefix": "run007", "iter": 12}
        assert group._broadcast_object_sums(obj if rank == 0 else None) == obj
    finally:
        tdist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_available(),
                    reason="no torch.distributed in this build")
@pytest.mark.skipif(sys.platform == "darwin",
                    reason="spawn + gloo is flaky on macOS runners")
def test_the_collective_probe_and_the_byte_broadcast():
    """The startup probe, and the packing the XLA path falls back on.

    Neither can be reached on the machine they exist for — a TPU run is the
    only way to take that path — but both are transport-agnostic, so gloo
    exercises the arithmetic: that the probe accepts a group that does reduce,
    and that the two sums carry rank 0's bytes across unchanged.
    """
    import torch.multiprocessing as mp

    mp.spawn(_probe_rank, args=(2, 29519), nprocs=2, join=True)


def _rank(rank, world, port, tmp, out):
    """One rank of :func:`test_two_ranks_train_to_the_same_weights`."""
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    from tichubot.env import distributed as dmod
    from tichubot.rl.ppo import ppo as pmod

    group = dmod.setup()
    try:
        torch.manual_seed(7)
        heads, critic = pmod.build_heads(), PerfectInformationCritic(
            ModelType(Shape.CRITIC1_TINY))
        critic2 = ModelType(Shape.CRITIC2_TINY).build()
        opts = {k: torch.optim.SGD(m.parameters(), lr=1e-2)
                for k, m in heads.modules().items()}
        old, pmod.CKPT_DIR = pmod.CKPT_DIR, Path(tmp)
        try:
            with contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                pmod.train_ppo(
                    heads, critic, critic2, opts,
                    torch.optim.SGD(critic.parameters(), lr=1e-2),
                    torch.optim.SGD(critic2.parameters(), lr=1e-2),
                    iters=3, parallel=16, rounds_per_iter=32, workers=0,
                    snapshot_every=0, critic_warmup=0, minibatch=16, epochs=1,
                    critic_epochs=1, device="cpu", seed=5, eval_every=3,
                    eval_games=1, env_kind="tensor", greedy=True, dist=group)
        finally:
            pmod.CKPT_DIR = old
        out[rank] = torch.cat(
            [p.detach().reshape(-1) for m in heads.modules().values()
             for p in m.parameters()]
            + [p.detach().reshape(-1) for p in critic.parameters()]).clone()
    finally:
        dmod.shutdown()


@pytest.mark.skipif(not torch.distributed.is_available(),
                    reason="no torch.distributed in this build")
@pytest.mark.skipif(sys.platform == "darwin",
                    reason="spawn + gloo is flaky on macOS runners")
def test_two_ranks_train_to_the_same_weights():
    """The invariant the whole scheme rests on, over three real iterations.

    Every rank steps on an averaged gradient, so they start identical and stay
    identical — which is what makes rank 0 the only one that has to write the
    checkpoints, and is also the thing that silently stops being true if a
    collective is ever added on one side of a branch and not the other.  Three
    iterations rather than one because the entropy floor and the snapshot only
    start moving after the first.

    Gloo on CPU, because NCCL wants a card per rank and the point under test is
    the bookkeeping, not the transport.
    """
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as tmp:
        out = mp.Manager().dict()
        mp.spawn(_rank, args=(2, 29517, tmp, out), nprocs=2, join=True)
        assert set(out) == {0, 1}
        assert torch.equal(out[0], out[1]), \
            f"ranks diverged by {float((out[0] - out[1]).abs().max()):.3e}"
        # Written once, by rank 0: four heads, the critic, and the sixth file
        # holding all five optimisers and the entropy floor.
        assert len(list(Path(tmp).glob("*.pt"))) == len(ppo.SAVED) + 1
