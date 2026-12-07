"""Differential test for the PPO rewire: the two environments, one update.

Phase 6's oracle is the same shape as Phase 5's but a level up.  Phase 5 asked
whether the two drivers *play* the same rounds; this asks whether the two paths
**train the same bot** — same seed, same warm start, same hyperparameters, one
run through ``--env python`` and one through ``--env tensor``, and the weights
compared at the end.

That is only a fair question because ``ppo.train_ppo`` was rewired so both paths
reduce to an :class:`~tichubot.rl.ppo.ppo.Iteration` and everything below it —
the critic fit, the four clipped surrogates, the entropy floor, the optimiser
loop — is literally the same code.  What differs is how the records were
produced, which is exactly what is under test.

Where the last bits go
----------------------
Two things stop the comparison from being bit-for-bit, and both are by design:

* **Candidate order.**  The roadmap says it plainly: ``ScorerStack`` scores each
  candidate independently under a segment softmax, so only the legal *set* is
  load-bearing and the tensor enumerator is free to emit it in template-id
  order.  A softmax over the same terms summed in a different order differs in
  the last bit of float32, so the two paths' log-probabilities agree to ~1e-6
  and not further.  :func:`test_the_candidate_sets_agree_but_not_their_order`
  pins that this is the *only* difference in the play records.
* **The optimiser.**  Adam normalises by the gradient's own running RMS, so a
  coordinate whose gradient is 1e-9 in one run and -1e-9 in the other takes a
  full step of +-``lr`` in opposite directions.  A last-bit difference in the
  stream therefore leaves an ``lr``-sized difference in the weights, and no
  tolerance on the weights can tell that apart from a real disagreement.
  :func:`test_the_two_environments_still_train_the_same_bot_under_adam`
  guards it;
  the headline comparison uses SGD, where a weight difference is proportional to
  the gradient difference and so is the number the question was actually about.

Collection is greedy throughout, for Phase 5's reason: two policies that sample
cannot be compared round by round — they do not even draw the same number of
random variates, one layout being packed and the other padded — and two that do
not, must.

``TICHU_PPO_ITERS`` and ``TICHU_PPO_ROUNDS`` soak the training comparison.
"""
import collections
import contextlib
import io
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from tichubot.rl.models.action_scoring import ScorerStack
from tichubot.rl.bc import taken_offsets
from tichubot.rl.ppo import ppo
from tichubot.env import distributed
from tichubot.env import tensor_env as te
from tichubot.rl.ppo import tensor_ppo as tp
from tichubot.rl.models.model_type import (
    TINY_BUNDLE,
    ModelType,
    Shape,
)
from tichubot.rl.models.imperfect_information_critic import ImperfectInformationCritic
from tichubot.rl.models.perfect_information_critic import PerfectInformationCritic
from tichubot.rl.models.schupfen import SCHUPFEN_ACTION_DIM, SCHUPFEN_STATE_DIM, Schupfer
from tichubot.rl.models.tichu_calling import TICHU_STATE_DIM, GrandTichuCaller, TichuCaller
from tichubot.env import env

# Autouse: every wave below plays under torch_xla's dtype rules as well as
# this box's.  See :mod:`tests.xla_rules` -- it costs nothing and it is the
# only place the TPU-only promotion gaps are reachable from a CPU.
from tests.xla_rules import enforce_xla_dtype_rules  # noqa: F401

ITERS = int(os.environ.get("TICHU_PPO_ITERS", "1"))
ROUNDS = int(os.environ.get("TICHU_PPO_ROUNDS", "10"))

# Wide enough that one wave does not cover the iteration: the replay baseline and
# the concatenation are only exercised when a deal can straddle a wave boundary.
PARALLEL = 8


def small_heads(seed: int = 0) -> env.Heads:
    """The real architectures, narrowed so a wave costs a second."""
    torch.manual_seed(seed)
    return env.Heads(
        **{kind: TINY_BUNDLE[kind].build()
           for kind in ("play", "tichu", "grand", "schupf")}
    )


def small_critic(seed: int = 4) -> PerfectInformationCritic:
    torch.manual_seed(seed)
    critic = PerfectInformationCritic(ModelType(Shape.CRITIC1_TINY))
    return critic.requires_grad_(False)


def small_critic2(seed: int = 5) -> ImperfectInformationCritic:
    """The imperfect-information critic, which is what the advantages come from."""
    torch.manual_seed(seed)
    critic = ImperfectInformationCritic(ModelType(Shape.CRITIC2_TINY))
    return critic.requires_grad_(False)


# ------------------------------------------------------------ the two streams

@pytest.fixture(scope="module")
def both():
    """One set of seeds collected by both environments under one greedy policy."""
    heads, critic, critic2 = small_heads(), small_critic(), small_critic2()
    seeds = list(range(ROUNDS))
    return (
        ppo.collect_python(heads, critic, critic2, seeds, parallel=PARALLEL, opponent=None,
                           greedy=True),
        ppo.collect_tensor(heads, critic, critic2, seeds, parallel=PARALLEL, greedy=True),
    )


def full(stream):
    """The whole stream as one minibatch, in its own order."""
    return stream.minibatch(torch.arange(len(stream), device=stream.device))


def blocks(extra):
    """A play minibatch cut back into one ``[count, 90]`` array per record."""
    feats = extra["cand_feats"].numpy()
    counts = extra["counts"].tolist()
    out, at = [], 0
    for count in counts:
        out.append(feats[at : at + count])
        at += count
    return out


def test_both_environments_record_the_same_decisions(both):
    """Same kinds, same count, same positions — before any of the arithmetic.

    The record stream is the whole contract between an environment and the
    update, so this is the comparison everything below rests on.  Note what is
    being asserted about *order*: the Python path sorts its steps into
    ``(round, seat, step)`` and the tensor path's padded buffers are already in
    it, so record *i* of one is record *i* of the other — which is what makes a
    shared ``torch.randperm`` cut the same minibatches on both sides.
    """
    py, ten = both
    assert py.rounds == ten.rounds
    assert py.n_records == ten.n_records > 0
    assert {kind: len(s) for kind, s in py.streams.items()} == \
           {kind: len(s) for kind, s in ten.streams.items()}

    assert np.allclose(py.pstates.numpy(), ten.pstates.numpy(), rtol=1e-6, atol=1e-6)
    for kind in env.KINDS:
        a, b = full(py.streams[kind])[0], full(ten.streams[kind])[0]
        assert np.allclose(a.numpy(), b.numpy(), rtol=1e-6, atol=1e-6), f"{kind}: obs"


def test_the_streams_line_up_record_for_record(both):
    """Record *i* of one path is record *i* of the other, per head and overall.

    The ordering claim, checked against the episode each record belongs to rather
    than inferred from the numbers agreeing.  It is what a shared
    ``torch.randperm`` rests on: the two updates cut the same minibatches only if
    position *i* means the same decision on both sides.
    """
    py, ten = both
    for kind in env.KINDS:
        here = [(step.round, step.seat) for step in py.streams[kind].steps]
        rows = ten.streams[kind].rows
        records = ten.streams[kind].records
        there = list(zip(records.round.index_select(0, rows).tolist(),
                         records.seat.index_select(0, rows).tolist()))
        assert here == there, kind
        # And in temporal order within a seat's episode, contiguous from 0.
        assert here == sorted(here), f"{kind}: out of (round, seat) order"


def test_the_calls_and_the_exchange_are_the_same_choices(both):
    py, ten = both
    for kind in ("grand", "tichu", "schupf"):
        a, b = full(py.streams[kind])[1]["taken"], full(ten.streams[kind])[1]["taken"]
        assert torch.equal(a, b), kind


def test_the_candidate_sets_agree_but_not_their_order(both):
    """The roadmap's rule, as an assertion: sets, not sequences.

    And the consequence, in the same place — the move actually taken is the same
    move, at a different index, so ``taken`` is *not* comparable while the vector
    it points at is.  Everything numerical downstream that fails to agree to the
    last bit fails here first, which is why the tolerance is set from this test
    rather than guessed.
    """
    py, ten = both
    _, a = full(py.streams["play"])
    _, b = full(ten.streams["play"])
    assert torch.equal(a["counts"], b["counts"])

    here, there = blocks(a), blocks(b)
    picked_a = a["cand_feats"][taken_offsets(a["counts"], a["taken"])]
    picked_b = b["cand_feats"][taken_offsets(b["counts"], b["taken"])]
    assert torch.equal(picked_a, picked_b), "a different move was played"

    reordered = 0
    for one, two in zip(here, there):
        assert sorted(map(tuple, one.tolist())) == sorted(map(tuple, two.tolist()))
        reordered += not np.array_equal(one, two)
    # If nothing were ever reordered the tolerances below would be untested.
    assert reordered > 0, "the two enumerators agreed on the order everywhere"


def test_the_log_probabilities_agree_to_the_reordering(both):
    """A padded softmax and a packed one over the same set, term for term."""
    py, ten = both
    for kind in env.KINDS:
        a = py.streams[kind].logp_rollout
        b = ten.streams[kind].logp_rollout
        assert torch.allclose(a, b, atol=1e-5), kind


def test_both_environments_produce_the_same_advantage_stream(both):
    """The GAE reverse scan against the reference's per-episode Python loop."""
    py, ten = both
    assert py.ev == pytest.approx(ten.ev, abs=1e-6)
    assert torch.allclose(py.returns, ten.returns, atol=1e-6)
    for kind in env.KINDS:
        assert torch.allclose(py.streams[kind].advantages,
                              ten.streams[kind].advantages, atol=1e-6), kind


def test_both_environments_agree_on_the_second_critic_s_samples_and_target(both):
    """The imperfect critic's half of the stream, record for record.

    Its samples are the 245-dim observation rather than the 403-dim perfect
    state, and its target is the perfect critic's value at the same record plus
    that seat-episode's centred return — three more columns that have to line up
    across the two paths for a differential run to mean anything.
    """
    py, ten = both
    assert py.ev2 == pytest.approx(ten.ev2, abs=1e-6)
    assert np.allclose(py.istates.numpy(), ten.istates.numpy(), rtol=1e-6, atol=1e-6)
    assert torch.allclose(py.v1, ten.v1, atol=1e-6)
    assert torch.allclose(py.mc, ten.mc, atol=1e-6)


def test_the_advantage_follows_the_imperfect_critic_and_the_target_the_perfect_one():
    """Which critic feeds which half of the update, pinned by moving one at a time.

    The heads are fitted against critic2 alone and critic1 only ever teaches it,
    so swapping critic2 has to move the advantages and leave the perfect critic's
    own target where it was — and swapping critic1 exactly the other way round.
    """
    heads, critic, critic2 = small_heads(), small_critic(), small_critic2()
    seeds = list(range(90, 90 + 6))
    data = ppo.collect_tensor(heads, critic, critic2, seeds, parallel=6, greedy=True)

    # v1 is critic1 read at the record it was taken from, nothing else.
    with torch.no_grad():
        assert torch.allclose(data.v1, critic(data.pstates), atol=1e-6)

    other = ppo.collect_tensor(heads, critic, small_critic2(9), seeds,
                               parallel=6, greedy=True)
    assert torch.allclose(other.returns, data.returns, atol=1e-6)
    assert torch.allclose(other.v1, data.v1, atol=1e-6)
    assert not torch.allclose(other.streams["play"].advantages,
                              data.streams["play"].advantages, atol=1e-6)

    taught = ppo.collect_tensor(heads, small_critic(9), critic2, seeds,
                                parallel=6, greedy=True)
    assert torch.allclose(taught.streams["play"].advantages,
                          data.streams["play"].advantages, atol=1e-6)
    assert not torch.allclose(taught.v1, data.v1, atol=1e-6)


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.95, 1.0])
def test_the_reverse_scan_tracks_the_reference_at_every_horizon(lam):
    """*lam* is what decides how much of the terminal reward reaches a decision.

    At 0 the advantage is one step's ``delta`` and at 1 it telescopes to the
    return minus the value, so the two ends pin the scan's boundaries — the
    terminal step's ``reward`` and the zero it reads past the end of an episode —
    and getting either wrong changes the answer at only one of them.
    """
    heads, critic, critic2 = small_heads(), small_critic(), small_critic2()
    seeds = list(range(40, 40 + 6))
    py = ppo.collect_python(heads, critic, critic2, seeds, parallel=4, opponent=None,
                            lam=lam, greedy=True)
    ten = ppo.collect_tensor(heads, critic, critic2, seeds, parallel=4, lam=lam, greedy=True)
    for kind in env.KINDS:
        assert torch.allclose(py.streams[kind].advantages,
                              ten.streams[kind].advantages, atol=1e-6), kind


# --------------------------------------------------------- the tensor pieces

def test_terminal_rewards_match_the_reference():
    """``sign * (p02 - p13) / 800``, against the dict :mod:`env` builds.

    Read off rounds the two drivers actually played rather than a synthetic
    scoreboard: the reward is the one number every advantage below is built out
    of, so it is worth taking from the same place the run takes it.
    """
    heads = small_heads()
    seeds = list(range(100, 100 + 6))
    _, outcomes = env.rollout(env.PolicyActor(heads, greedy=True), seeds)
    wave = te.rollout(te.HeadActor(heads, greedy=True), seeds, record=False)

    want = env.terminal_rewards(outcomes)
    got = tp.terminal_rewards(wave.state)
    assert got.shape == (len(seeds), 4)
    for r in range(len(seeds)):
        for seat in range(4):
            assert float(got[r, seat]) == pytest.approx(want[(r, seat)], abs=1e-6)
    # Zero-sum by construction, and the same number for both seats of a team.
    assert torch.allclose(got[:, 0], got[:, 2])
    assert torch.allclose(got[:, 0], -got[:, 1])


def test_the_replay_baseline_leaves_its_own_round_out():
    """The tensor segment sum against :func:`env.replay_baseline`, term for term.

    Checked on made-up rewards rather than on a rollout, because the thing it has
    to get right — that a round's own outcome is excluded from its baseline, and
    that a deal played once gets none at all — is invisible whenever the replays
    of a deal happen to agree, which under a greedy policy they always do.
    """
    seeds = [11, 11, 11, 22, 22, 33]
    rng = np.random.default_rng(0)
    reward = torch.as_tensor(rng.normal(size=(len(seeds), 4)), dtype=torch.float32)

    outcomes = {r: None for r in range(len(seeds))}
    rewards = {(r, seat): float(reward[r, seat]) for r in outcomes for seat in range(4)}
    with contextlib.ExitStack() as patched:
        patched.enter_context(_patched(env, "terminal_rewards", lambda _: rewards))
        want = env.replay_baseline(seeds, outcomes)

    got = tp.replay_baseline(torch.as_tensor(seeds), reward)
    for r in range(len(seeds)):
        for seat in range(4):
            assert float(got[r, seat]) == pytest.approx(
                want.get((r, seat), 0.0), abs=1e-6), (r, seat)
    # The deal played once is the one that gets nothing, not zero-by-accident.
    assert not got[5].any()


@contextlib.contextmanager
def _patched(module, name, value):
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, original)


def test_the_waves_of_an_iteration_concatenate_into_one_block():
    """``--parallel`` splits collection; the update still sees one stream.

    The packed candidate table is the part that cannot simply be stacked — each
    wave's ``cand_off`` indexes its own table — so this is where a wave boundary
    would show up as a record pointing at somebody else's legal moves.
    """
    heads, critic, critic2 = small_heads(), small_critic(), small_critic2()
    seeds = list(range(60, 60 + 10))
    one = ppo.collect_tensor(heads, critic, critic2, seeds, parallel=len(seeds), greedy=True)
    many = ppo.collect_tensor(heads, critic, critic2, seeds, parallel=3, greedy=True)

    assert one.n_records == many.n_records
    for kind in env.KINDS:
        a, b = full(one.streams[kind]), full(many.streams[kind])
        assert torch.equal(a[0], b[0]), f"{kind}: obs"
        if kind == "play":
            assert torch.equal(a[1]["cand_feats"], b[1]["cand_feats"])
            assert torch.equal(a[1]["taken"], b[1]["taken"])


# ----------------------------------------------------------- the denominator

def test_the_ratio_is_neutral_although_the_recorded_log_prob_is_not(both):
    """The roadmap's precision note, as the thing it was there to protect.

    ``update_head`` rescores the whole stream under the frozen weights and uses
    that as PPO's denominator, so ``kl`` and ``clipfrac`` start at exactly zero
    on both paths — even though the log-probability the tensor actor *recorded*
    differs from the rescore, which is what ``logp_drift`` reports.  Reading the
    denominator back off the rollout instead would put that drift straight into
    the two numbers a run is watched through.
    """
    heads = small_heads()
    for path in both:
        stats = ppo.update_head("play", heads.play,
                                torch.optim.SGD(heads.play.parameters(), lr=0.0),
                                path.streams["play"], epochs=1,
                                minibatch=len(path.streams["play"]))
        assert stats["kl"] == pytest.approx(0.0, abs=1e-7)
        assert stats["clipfrac"] == 0.0
        assert stats["logp_drift"] < 1e-4


def test_the_two_streams_give_the_same_gradient(both):
    """Before any optimiser sees it: the gradient is what the environments owe.

    The weights are the optimiser's opinion about the gradient, and Adam's
    opinion is not continuous in it — see the test below.  This is the
    comparison that is, and the tolerance is the one the reordered softmax
    imposes rather than one chosen to make it pass.
    """
    py, ten = both
    for kind in env.KINDS:
        grads = []
        for path in (py, ten):
            head = small_heads().modules()[kind]
            stream = path.streams[kind]
            sel = torch.arange(len(stream))
            advantage = stream.advantages
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

            logp_old, _ = ppo._prescore(kind, head, stream)
            logp, entropy = ppo._rescore(kind, head, *stream.minibatch(sel))
            loss, _ = ppo.ppo_loss(logp, logp_old, advantage, entropy)
            head.zero_grad(set_to_none=True)
            loss.backward()
            grads.append([p.grad.detach().clone() for p in head.parameters()])

        scale = max(float(g.abs().max()) for g in grads[0]) or 1.0
        worst = max(float((a - b).abs().max()) for a, b in zip(*grads))
        assert worst < 1e-5 * scale, f"{kind}: {worst:.3e} against a scale of {scale:.3e}"


# ------------------------------------------------------------- the whole run

def train(env_kind: str, iters: int, rounds: int, optimiser, seed: int = 1):
    """A run of *iters* iterations under one environment, weights returned."""
    torch.manual_seed(7)
    heads, critic = small_heads(), PerfectInformationCritic(ModelType(Shape.CRITIC1_TINY))
    critic2 = ImperfectInformationCritic(ModelType(Shape.CRITIC2_TINY))
    opts = {kind: optimiser(module.parameters())
            for kind, module in heads.modules().items()}

    with tempfile.TemporaryDirectory() as tmp:
        with _patched(ppo, "CKPT_DIR", Path(tmp)):
            # tqdm and the duel report both go to stdout; neither is under test.
            with contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                ppo.train_ppo(
                    heads, critic, critic2, opts, optimiser(critic.parameters()),
                    optimiser(critic2.parameters()),
                    iters=iters, parallel=PARALLEL, rounds_per_iter=rounds,
                    workers=0, snapshot_every=0, critic_warmup=0, minibatch=64,
                    epochs=1, critic_epochs=1, device="cpu", seed=seed,
                    eval_every=10 ** 6, eval_games=1, env_kind=env_kind,
                    greedy=True)
    return heads, critic


def weights(heads, critic) -> dict:
    named = {f"critic.{k}": v for k, v in critic.named_parameters()}
    for kind, module in heads.modules().items():
        named |= {f"{kind}.{k}": v for k, v in module.named_parameters()}
    return {k: v.detach() for k, v in named.items()}


def test_the_two_environments_train_to_the_same_weights():
    """The headline: one seed, one warm start, two environments, one bot.

    Under plain SGD, so that a difference in the weights is the accumulated
    difference in the gradients and nothing else.  What comes out is a few
    units in the last place of float32 — the reordered softmax, propagated
    through ``--iters`` updates — against weights of order 0.1, and it does not
    grow with the iteration count because the streams themselves stay identical:
    the rollout is greedy, and a 1e-9 perturbation does not move an argmax.

    A failure here is not a rounding question.  It means the two environments
    disagreed about a legal move, an observation, an episode boundary or the
    order of the record stream, all of which show up as a divergence orders of
    magnitude above this bound.

    Relative to each tensor's own scale, with an absolute floor under it.  The
    floor is not slack: ``ScorerStack``'s norms start at gain 1 and shift 0, and
    a few SGD steps leave the shifts at ~1e-6, where a purely relative bound
    would be asking two float32 accumulations to agree to 1e-11.  A tenth of
    float32's resolution near 1 is the smallest difference that could mean
    anything at all.
    """
    optimiser = lambda params: torch.optim.SGD(params, lr=1e-3)
    py = weights(*train("python", ITERS, ROUNDS, optimiser))
    ten = weights(*train("tensor", ITERS, ROUNDS, optimiser))

    assert py.keys() == ten.keys()
    for name, want in py.items():
        got = ten[name]
        worst = float((want - got).abs().max())
        scale = float(want.abs().max())
        assert worst <= 1e-5 * scale + 1e-8, \
            f"{name}: {worst:.3e} against a weight scale of {scale:.3e}"


def test_the_two_environments_still_train_the_same_bot_under_adam():
    """The same run under the optimiser the CLI actually uses, and its caveat.

    Adam's first step is ``lr * m / (sqrt(v) + eps)``, which at step one is
    ``lr * g / |g|`` — the *sign* of the gradient, scaled by ``lr``, whatever its
    magnitude.  So a coordinate whose gradient is +1e-9 on one path and -1e-9 on
    the other does not take two nearly equal steps, it takes two opposite ones of
    the full ``lr``.  The environments agree to 1e-8 on that gradient and the
    weights still end up ``lr`` apart, which is why the comparison above uses SGD
    and why no tolerance on Adam-trained weights could separate a last-bit
    difference from a real one.

    What is still worth pinning is that the divergence stays inside the
    optimiser's own step budget rather than compounding into a different policy:
    it is bounded by what Adam could have moved in the updates it took.
    """
    lr, iters = 1e-3, 2
    optimiser = lambda params: torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    py = weights(*train("python", iters, ROUNDS, optimiser))
    ten = weights(*train("tensor", iters, ROUNDS, optimiser))

    # A guard rather than an oracle, and the docstring says why it can only be
    # one: what it rules out is the two runs walking off in different directions,
    # not a last-bit difference, which no bound on Adam-trained weights can see.
    budget = 50 * lr
    for name, want in py.items():
        assert torch.isfinite(want).all() and torch.isfinite(ten[name]).all(), name
        worst = float((want - ten[name]).abs().max())
        assert worst <= budget, f"{name}: {worst:.3e} over a step budget of {budget:.3e}"


# ---------------------------------------------------------------- the wiring


def test_a_rule_opponent_is_refused_rather_than_silently_slow():
    """Phase 7's decision, not Phase 6's: the rule trees do not vectorise."""
    with pytest.raises(ValueError, match="does not"):
        ppo.resolve_opponent("rule", "cpu", "tensor")
    assert ppo.resolve_opponent("rule", "cpu", "python") is not None
    assert ppo.resolve_opponent("", "cpu", "tensor") is None


# ------------------------------------------------------------- opponent pools

def _pool(shares=(0.5, 0.25, 0.25), seeds=(5, 6, 7)):
    """A pool of frozen policies that genuinely differ from one another."""
    return ppo.OpponentPool(
        names=tuple(f"m{s}" for s in seeds), shares=tuple(shares),
        members=[ppo.freeze_heads(small_heads(s)) for s in seeds])


def test_the_pool_spec_parses_into_normalised_shares():
    """Percentages, fractions and a stem with a colon in it all read the same."""
    assert env.parse_pool("") == []
    assert env.parse_pool("snapshot:0.5,start:0.5") == [("snapshot", 0.5),
                                                       ("start", 0.5)]
    got = env.parse_pool("snapshot:60,start:20,checkpoints/ppo_20:20")
    assert [name for name, _ in got] == ["snapshot", "start", "checkpoints/ppo_20"]
    assert [round(share, 6) for _, share in got] == [0.6, 0.2, 0.2]
    # A Windows stem carries a colon of its own, so the split is on the last one.
    assert env.parse_pool(r"C:\ckpt\ppo_3:1") == [(r"C:\ckpt\ppo_3", 1.0)]

    for bad, match in (("snapshot", "carries no weight"),
                       ("snapshot:x", "not a number"),
                       ("snapshot:0", "belongs out of the pool"),
                       ("snapshot:1,snapshot:1", "twice"),
                       (":1", "names no opponent")):
        with pytest.raises(ValueError, match=match):
            env.parse_pool(bad)


def test_the_assignment_hits_the_requested_split_exactly():
    """Quotas, not draws — the share asked for is the share played, every time.

    An iteration is a few hundred deals a member; sampling each one independently
    would leave the realised split several points off the requested one about as
    often as not, which is precisely what a curriculum knob must not do.
    """
    shares = (0.5, 0.25, 0.25)
    for n in (4, 7, 100, 997):
        got = env.assign_opponents(n, shares, random.Random(n))
        counts = [got.count(member) for member in range(3)]
        assert sum(counts) == n
        assert counts == env.quotas(n, shares)
        for member, count in enumerate(counts):
            assert abs(count - n * shares[member]) < 1.0
    # Shuffled, or the first wave of an iteration would be one member's alone.
    assert env.assign_opponents(60, shares, random.Random(0))[:20] != [0] * 20


def test_a_deals_replays_all_meet_the_same_member():
    """Otherwise ``replay_baseline`` averages two different distributions.

    The leave-one-out mean is only an unbiased control variate if a deal's other
    replays are draws from the *same* policy pair; splitting them across opponents
    would put a biased baseline under the advantage of every replayed round.
    """
    pool = _pool()
    heads, critic, critic2 = small_heads(), small_critic(), small_critic2()
    replays = 3
    members = env.assign_opponents(4, pool.shares, random.Random(1))
    seeds, assign = [], []
    for member, deal in zip(members, (11, 12, 13, 14)):
        seeds += [deal] * replays
        assign += [member] * replays

    by_deal = {}
    for seed, member in zip(seeds, assign):
        by_deal.setdefault(seed, set()).add(member)
    assert all(len(seen) == 1 for seen in by_deal.values())

    data = ppo.collect_tensor(heads, critic, critic2, seeds, parallel=6, greedy=True,
                              opponent_pool=pool, assign=assign, replays=replays)
    labels = data.streams["grand"].records
    for round_index, member in enumerate(assign):
        rows = (labels.round == round_index).nonzero(as_tuple=True)[0]
        assert set(labels.opp.index_select(0, rows).tolist()) <= {member}


def test_a_pool_plays_and_labels_the_same_rounds_on_both_paths():
    """The pool's differential test, and the one that pins the S-way split.

    Three policies in seats 1 and 3, a different one per round, through the
    generator and through the tensor driver.  The tensor path groups its rows by
    ``phase * sides + side`` and hands each policy a span of them; the Python path
    keys a ``defaultdict`` on the same pair.  If those two ever disagreed about
    which round belongs to whom, the records would still have the right *shapes* —
    which is why this compares their contents.
    """
    pool = _pool()
    heads, critic, critic2 = small_heads(), small_critic(), small_critic2()
    seeds = list(range(80, 80 + 16))
    assign = [i % 3 for i in range(len(seeds))]

    py = ppo.collect_python(heads, critic, critic2, seeds, parallel=5, opponent=None,
                            greedy=True, opponent_pool=pool, assign=assign)
    ten = ppo.collect_tensor(heads, critic, critic2, seeds, parallel=5, greedy=True,
                             opponent_pool=pool, assign=assign)

    assert py.n_records == ten.n_records
    assert py.tichu_rate == pytest.approx(ten.tichu_rate)
    assert py.grand_rate == pytest.approx(ten.grand_rate)
    for kind in env.KINDS:
        assert torch.allclose(full(py.streams[kind])[0], full(ten.streams[kind])[0],
                              atol=1e-6), kind
        # A pooled round is 2v2, so the opponent's seats are recorded by neither.
        assert set(ten.streams[kind].records.seat.tolist()) <= {0, 2}, kind
        # And every record carries the member its round actually met.
        rows = ten.streams[kind].rows
        rounds = ten.streams[kind].records.round.index_select(0, rows).tolist()
        assert ten.streams[kind].opp.tolist() == [assign[r] for r in rounds], kind
        assert py.streams[kind].opp.tolist() == [assign[s.round]
                                                 for s in py.streams[kind].steps], kind


def test_a_pool_of_one_collects_what_a_snapshot_does():
    """The generalisation has to have left the single-opponent case alone."""
    heads, critic, critic2 = small_heads(), small_critic(), small_critic2()
    snapshot = ppo.freeze_heads(small_heads(5))
    pool = ppo.OpponentPool(names=("snapshot",), shares=(1.0,), members=[snapshot])
    seeds = list(range(80, 80 + 8))

    one = ppo.collect_tensor(heads, critic, critic2, seeds, parallel=4, snapshot=snapshot,
                             greedy=True)
    many = ppo.collect_tensor(heads, critic, critic2, seeds, parallel=4, greedy=True,
                              opponent_pool=pool, assign=[0] * len(seeds))
    assert one.n_records == many.n_records
    for kind in env.KINDS:
        assert torch.equal(full(one.streams[kind])[0], full(many.streams[kind])[0]), kind


def test_a_rule_member_is_refused_on_the_tensor_path():
    """Same refusal ``--opponent`` already makes, and for the same reason."""
    with pytest.raises(ValueError, match="does not vectorise"):
        ppo.resolve_pool("rule:1", "cpu", "tensor", start=small_heads())
    assert ppo.resolve_pool("rule:1", "cpu", "python", start=small_heads()) is not None
    assert ppo.resolve_pool("", "cpu", "tensor") is None
    with pytest.raises(ValueError, match="does not hold"):
        ppo.resolve_pool("snapshot:1", "cpu", "tensor", start=small_heads())


def test_every_minibatch_holds_the_requested_mix_of_opponents():
    """The second half of what ``--opponent-pool`` promises.

    A plain shuffle already gets the mix right *on average* — the records are one
    pool and a uniform draw from it is hypergeometric around the true split — but
    the spread is several points a minibatch at these sizes, and a gradient step
    that saw 60/20/20 instead of 50/25/25 is a step taken against a different
    curriculum than the one asked for.
    """
    shares = (0.5, 0.25, 0.25)
    opp = torch.cat([torch.zeros(2000), torch.ones(1000),
                     torch.full((1000,), 2.0)]).to(torch.int8)
    perm = ppo._stratified_perm(opp, shares, per_epoch=4, minibatch=1000)
    assert perm.numel() == 4000
    for step in range(4):
        got = opp.index_select(0, perm[step * 1000 : (step + 1) * 1000])
        assert [int((got == m).sum()) for m in range(3)] == [500, 250, 250]


def test_a_member_short_on_records_still_fills_its_share():
    """A round is not a record: a member that ends its rounds fast collects fewer.

    Its rows are then dealt more than once an epoch rather than its quota being
    quietly shrunk, because the mix is a statement about the gradient and not
    about the buffer.  A member that collected *nothing* has its share spread over
    the rest instead, since there is nothing of it to repeat.
    """
    shares = (0.5, 0.25, 0.25)
    thin = torch.cat([torch.zeros(3800), torch.ones(100),
                      torch.full((100,), 2.0)]).to(torch.int8)
    perm = ppo._stratified_perm(thin, shares, per_epoch=4, minibatch=1000)
    for step in range(4):
        got = thin.index_select(0, perm[step * 1000 : (step + 1) * 1000])
        assert [int((got == m).sum()) for m in range(3)] == [500, 250, 250]

    absent = torch.cat([torch.zeros(2000), torch.full((2000,), 2.0)]).to(torch.int8)
    perm = ppo._stratified_perm(absent, shares, per_epoch=2, minibatch=900)
    for step in range(2):
        got = absent.index_select(0, perm[step * 900 : (step + 1) * 900])
        counts = [int((got == m).sum()) for m in range(3)]
        assert counts[1] == 0 and sum(counts) == 900
        # 0.5 and 0.25 renormalised to 2:1 over the members that showed up.
        assert counts == [600, 0, 300]

    # A share below one row in a minibatch is given a row rather than dropped.
    rare = torch.cat([torch.zeros(3990), torch.ones(10)]).to(torch.int8)
    perm = ppo._stratified_perm(rare, (0.9999, 0.0001), per_epoch=4, minibatch=100)
    for step in range(4):
        got = rare.index_select(0, perm[step * 100 : (step + 1) * 100])
        assert [int((got == m).sum()) for m in range(2)] == [99, 1]


def test_without_a_pool_the_epoch_is_the_plain_shuffle_it_always_was():
    """The backwards-compatibility guarantee, said out loud.

    ``--opponent-pool`` is opt-in and an existing run must be unchanged to the
    bit, which means the stratified path has to be unreachable without it — and
    the plain path has to keep seeing every record exactly once per epoch.
    """
    opp = torch.zeros(500, dtype=torch.int8)
    assert ppo._strata(None, None, 500) is None
    assert ppo._strata(opp, None, 500) is None
    # A one-member pool has no mix to hold, so it takes the plain path too.
    assert ppo._strata(opp, (1.0,), 500) is None
    # And with a pool it does not: every minibatch is dealt from the quotas.
    assert ppo._strata(opp, (0.5, 0.5), 500) is not None


def test_a_pool_trains_through_both_paths():
    """End to end: three iterations of the real loop, on each environment.

    The pool touches collection, the record stream, the critic fit and all four
    head updates, and the pieces are only worth anything together — so this runs
    the loop rather than the parts, on both environments and with the padded tick
    on for one of them.
    """
    for env_kind, graphs in (("tensor", False), ("tensor", True), ("python", False)):
        heads = small_heads()
        critic = small_critic().requires_grad_(True)
        critic2 = small_critic2().requires_grad_(True)
        before = [p.detach().clone() for p in heads.play.parameters()]
        opts = {kind: torch.optim.SGD(module.parameters(), lr=1e-2)
                for kind, module in heads.modules().items()}
        with tempfile.TemporaryDirectory() as tmp:
            saved, ppo.CKPT_DIR = ppo.CKPT_DIR, Path(tmp)
            try:
                with contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    ppo.train_ppo(
                        heads, critic, critic2, opts,
                        torch.optim.SGD(critic.parameters(), lr=1e-2),
                        torch.optim.SGD(critic2.parameters(), lr=1e-2),
                        iters=3, parallel=8, rounds_per_iter=16, replays=2,
                        pool_spec="snapshot:0.5,start:0.5", snapshot_every=2,
                        minibatch=16, epochs=2, critic_epochs=1, critic_warmup=0,
                        eval_every=99, eval_games=2, env_kind=env_kind,
                        graphs=graphs, deal="cpu", workers=0, device="cpu", seed=7)
            finally:
                ppo.CKPT_DIR = saved
        assert any(not torch.equal(was, now) for was, now
                   in zip(before, heads.play.parameters())), \
            f"{env_kind} graphs={graphs} left the policy where it was"


def test_a_pool_is_refused_where_it_cannot_be_honoured():
    """Two up-front errors, both about a config that would otherwise half-work.

    The worker pool ships exactly one snapshot per task, so a pool under it would
    silently collect against whichever member happened to be sent; and naming both
    ``--opponent`` and ``--opponent-pool`` is two answers to one question.
    """
    def train(**kwargs):
        heads = small_heads()
        ppo.train_ppo(
            heads, small_critic().requires_grad_(True),
            small_critic2().requires_grad_(True),
            {kind: torch.optim.SGD(module.parameters(), lr=1e-3)
             for kind, module in heads.modules().items()},
            torch.optim.SGD(small_critic().requires_grad_(True).parameters(), lr=1e-3),
            torch.optim.SGD(small_critic2().requires_grad_(True).parameters(), lr=1e-3),
            iters=1, env_kind="python", **kwargs)

    with pytest.raises(ValueError, match="worker pool"):
        train(pool_spec="snapshot:0.5,start:0.5", workers=4)
    with pytest.raises(ValueError, match="both name"):
        train(pool_spec="snapshot:0.5,start:0.5", opponent_spec="rule")


def test_a_frozen_snapshot_takes_the_same_two_seats_on_both_paths():
    """``--snapshot-every`` puts a frozen copy in seats 1 and 3, and records neither."""
    heads, critic, critic2 = small_heads(), small_critic(), small_critic2()
    snapshot = ppo.freeze_heads(small_heads(5))
    seeds = list(range(80, 80 + 8))

    py = ppo.collect_python(heads, critic, critic2, seeds, parallel=4, opponent=None,
                            snapshot=snapshot, greedy=True)
    ten = ppo.collect_tensor(heads, critic, critic2, seeds, parallel=4, snapshot=snapshot,
                             greedy=True)

    assert py.n_records == ten.n_records
    assert py.tichu_rate == pytest.approx(ten.tichu_rate)
    assert py.grand_rate == pytest.approx(ten.grand_rate)
    for kind in env.KINDS:
        assert torch.allclose(full(py.streams[kind])[0], full(ten.streams[kind])[0],
                              atol=1e-6), kind


# ------------------------------------------------------------- static shapes
#
# A TPU compiles a fresh program for every tensor shape it meets, so the update
# rounds four sizes up to a bucket rather than letting them move with the draw:
# the step axis, the record stream, the packed candidate table and one
# minibatch's own packed total.  What is checked here is that the rounding is
# **invisible** — the same records, the same log-probabilities, the same
# entropy — because nothing else about it is worth having if it is not.
#
# None of it fires on a CPU or a card, so ``static=True`` is passed by hand.


@pytest.fixture(scope="module")
def both_streams():
    """One set of waves, turned into records twice: exact, and rounded up."""
    heads, critic, critic2 = small_heads(), small_critic(), small_critic2()
    seeds = list(range(24))
    driver = te.TensorDriver(te.HeadActor(heads, greedy=False), device="cpu")
    waves = [driver.run(seeds[:12]), driver.run(seeds[12:])]
    seed_t = torch.as_tensor(seeds, dtype=torch.int64)
    loose, ev, _ = tp.iteration_records(waves, critic, critic2, seed_t, static=False)
    tight, ev_static, _ = tp.iteration_records(waves, critic, critic2, seed_t,
                                               static=True)
    return heads, loose, tight, ev, ev_static


def test_the_padded_record_stream_holds_the_same_records(both_streams):
    """``N`` and ``C`` round up, and the rows that invents are marked spent."""
    _, loose, tight, ev, ev_static = both_streams

    assert len(tight) % tp.RECORD_PAD == 0
    assert tight.cand_tids.numel() % tp.CAND_PAD == 0
    # The tail repeats the last real record, so it is there — and it is dead,
    # because ``compact`` stamped kind -1 on it.
    assert int((tight.kind >= 0).sum()) == len(loose)
    assert torch.equal(tight.kind[: len(loose)], loose.kind)
    # ``explained_variance`` runs before the compaction and must not have moved.
    # Not to the last bit, though, and that is the weighted form's doing rather
    # than the padding's: it reduces over the whole ``[B, 4, T]`` block, and the
    # static block carries more (zero-weight) columns, so the same terms are
    # summed in a different order.  Content would move this by far more than
    # float32 reduction noise does.
    assert ev == pytest.approx(ev_static, abs=1e-5)

    for kind in env.KINDS:
        exact = tp.TensorStream(kind, loose, static=False)
        padded = tp.TensorStream(kind, tight, static=True)
        assert len(exact) == len(padded), kind
        assert torch.equal(exact.rows, padded.rows), kind
        assert torch.allclose(exact.advantages, padded.advantages), kind


def test_a_bucketed_minibatch_scores_exactly_what_an_exact_one_does(both_streams):
    """The sink block the packed axis is padded with must not reach the loss.

    It is a segment of its own, so the softmax over a real state's moves cannot
    see it — but ``play_dist`` returns one row *per block*, and if the trimming
    in ``_rescore`` were off by one the surrogate would be scoring a different
    record than it thinks and the entropy mean would carry a state nobody
    played.
    """
    heads, loose, tight, _, _ = both_streams
    for kind in env.KINDS:
        exact = tp.TensorStream(kind, loose, static=False)
        padded = tp.TensorStream(kind, tight, static=True)
        sel = torch.arange(min(len(exact), 64))

        obs_a, extra_a = exact.minibatch(sel)
        obs_b, extra_b = padded.minibatch(sel)
        logp_a, ent_a = ppo._rescore(kind, heads.modules()[kind], obs_a, extra_a)
        logp_b, ent_b = ppo._rescore(kind, heads.modules()[kind], obs_b, extra_b)

        assert logp_a.shape == logp_b.shape == sel.shape, kind
        assert torch.allclose(logp_a, logp_b, atol=1e-5), kind
        assert torch.allclose(ent_a, ent_b, atol=1e-5), kind

        if kind == "play":
            # The padding is real padding: a wider table and one more block.
            assert extra_b["cand_feats"].shape[0] % tp.PACK_PAD == 0
            assert extra_b["cand_feats"].shape[0] > extra_a["cand_feats"].shape[0]
            assert extra_b["counts"].numel() == extra_a["counts"].numel() + 1
            assert extra_b["pad_blocks"] == 1
        else:
            assert "pad_blocks" not in extra_b


def test_a_bucketed_minibatch_gives_the_same_gradient(both_streams):
    """Equal numbers out of two different graphs is not yet equal training.

    The sink block is forward work whose output is sliced away, and a slice is
    where a leak would hide: if the trim were wrong, or if the sink shared a
    softmax with a real state, the *values* could still agree while the
    gradient carried a state nobody played.
    """
    _, loose, tight, _, _ = both_streams
    heads = small_heads(11)
    grads = []
    for records, static in ((loose, False), (tight, True)):
        head = heads.play
        head.zero_grad(set_to_none=True)
        stream = tp.TensorStream("play", records, static=static)
        sel = torch.arange(64)
        obs, extra = stream.minibatch(sel)
        logp, entropy = ppo._rescore("play", head, obs, extra)
        adv = torch.linspace(-1.0, 1.0, sel.numel())
        loss, _ = ppo.ppo_loss(logp, logp.detach() * 0.9, adv, entropy)
        loss.backward()
        grads.append([p.grad.clone() for p in head.parameters()])

    for a, b in zip(*grads):
        assert torch.allclose(a, b, atol=1e-6), (a - b).abs().max()


def test_the_prescore_pads_its_last_chunk_without_changing_the_answer(both_streams):
    """A short tail chunk is a shape of its own; rounding it up must be inert."""
    heads, loose, tight, _, _ = both_streams
    chunk = 128
    exact = tp.TensorStream("play", loose, static=False)
    padded = tp.TensorStream("play", tight, static=True)
    assert len(exact) % chunk, "pick a chunk that leaves a tail, or this proves nothing"

    logp_a, ent_a = ppo._prescore("play", heads.play, exact, chunk)
    logp_b, ent_b = ppo._prescore("play", heads.play, padded, chunk, static=True)
    assert torch.allclose(logp_a, logp_b, atol=1e-5)
    # The repeated rows must not be counted twice in the entropy sum.
    assert torch.allclose(ent_a, ent_b, atol=1e-4)


def test_the_static_schedule_drops_the_tail_minibatch_and_nothing_else():
    """``n // minibatch`` rather than ``ceil``, and the record count untouched."""
    dist = distributed.Dist()
    assert ppo._schedule(1000, 256, dist) == (4, 1000)
    assert ppo._schedule(1000, 256, dist, True) == (3, 1000)
    # An exact fit loses nothing either way, which is the case that says the
    # drop is about the ragged tail and not about being conservative.
    assert ppo._schedule(1024, 256, dist) == ppo._schedule(1024, 256, dist, True)
    assert ppo._schedule(0, 256, dist, True) == (0, 0)
    # ... but never down to dropping the only one there is.
    assert ppo._schedule(100, 256, dist, True) == (1, 100)


def test_the_padded_stream_trains_a_head_and_both_critics(both_streams):
    """End to end: the rounded stream has to be usable, not merely equal."""
    _, loose, tight, _, _ = both_streams
    stream = tp.TensorStream("play", tight, static=True)
    head = TINY_BUNDLE["play"].build()
    stats = ppo.update_head("play", head, torch.optim.AdamW(head.parameters(), lr=1e-4),
                            stream, epochs=1, minibatch=128)
    assert stats["n"] == len(stream)
    assert np.isfinite(stats["loss"]) and np.isfinite(stats["entropy0"])

    # The critic reads the stream whole, so the invented rows are weighted out
    # rather than filtered.  The target's spread is over the real rows alone,
    # which is how it can equal the unpadded run's exactly.
    critic = small_critic().requires_grad_(True)
    opt = torch.optim.AdamW(critic.parameters(), lr=1e-4)
    masked = ppo.update_critic(critic, opt, tight.pstate, tight.ret, 1, 128,
                               valid=tight.kind >= 0)
    plain = ppo.update_critic(small_critic().requires_grad_(True),
                              torch.optim.AdamW(small_critic().parameters(), lr=1e-4),
                              loose.pstate, loose.ret, 1, 128)
    assert masked["target_std"] == pytest.approx(plain["target_std"], abs=1e-6)
    assert np.isfinite(masked["loss"])


class _Sizes(TorchDispatchMode):
    """Every 1-D length any op saw, and which ops saw it."""

    def __init__(self):
        super().__init__()
        self.by_len = collections.defaultdict(set)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        flat, _ = tree_flatten((args, out))
        for t in flat:
            if isinstance(t, torch.Tensor) and t.dim() == 1:
                self.by_len[int(t.numel())].add(str(func))
        return out


def test_the_raw_record_count_never_reaches_the_update(both_streams):
    """The whole point of the bucket: one head's ``n`` must not shape the graph.

    ``RECORD_PAD`` rounds the iteration's stream, but ``rows_of`` then cuts it
    up by kind and those counts are raw — so without ``ppo._bucket`` the
    prescore buffer, the advantage column, the epoch's ``randperm`` and every
    gather the minibatch loop makes out of them are a shape the compiler has
    never seen, once per head per iteration, for a whole run.  That is not
    something a value assertion can catch, so this one watches the shapes.

    No pool, so it is ``update_head``'s own shapes under test rather than
    ``_Strata``'s.
    """
    _, _, tight, _, _ = both_streams
    minibatch = 32
    for kind in ("play", "tichu"):
        stream = tp.TensorStream(kind, tight, static=True)
        raw = len(stream)
        bucket = ppo._bucket(raw, minibatch, static=True)
        assert raw % minibatch and bucket > raw, f"{kind}: want a ragged stream"
        # Rounded up, so there are invented rows and therefore a weight to
        # multiply them out with; a bucket that did not round would prove
        # nothing below.
        assert stream.pad_to(bucket).weight is not None

        head = TINY_BUNDLE[kind].build()
        watch = _Sizes()
        with watch:
            ppo.update_head(kind, head,
                            torch.optim.SGD(head.parameters(), lr=0.0),
                            stream, epochs=1, minibatch=minibatch, shares=None)

        # Nothing at all, which is what ``Records.order_of`` buys: the row list
        # arrives as the padded stream's order and is cut to the bucket by a
        # clamped gather, so the raw count is only ever a Python integer.
        assert not watch.by_len[raw], (
            f"{kind}: the raw count {raw} reaches {sorted(watch.by_len[raw])}")
        assert bucket in watch.by_len, f"{kind}: nothing is shaped by the bucket"


def test_the_bucket_holds_one_shape_while_the_record_count_drifts():
    """A step that is a fraction of the stream, so a run does not walk the ladder.

    The play head carries hundreds of minibatches and tichu tens, which is why
    the step cannot be a constant: one sized for the first invents more rows
    than the second has records.
    """
    minibatch = 4096
    for base, want in ((100 * minibatch, 2), (16 * minibatch, 2)):
        seen = {ppo._bucket(int(base * (1 + drift / 4000.0)), minibatch, True)
                for drift in range(-40, 41)}          # +-1%, the count's own wobble
        assert len(seen) <= want, f"{base // minibatch} minibatches -> {sorted(seen)}"
        assert all(b % minibatch == 0 for b in seen), sorted(seen)
        assert all(b >= base * 0.99 for b in seen), sorted(seen)

    # Off a device that compiles per shape nothing is rounded at all, which is
    # what keeps a CUDA or XPU run byte for byte what it was.
    assert [ppo._bucket(n, 32, False) for n in (0, 33, 4000)] == [0, 33, 4000]
    assert ppo._bucket(0, 32, True) == 0
