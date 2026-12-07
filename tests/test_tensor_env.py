"""Differential test for the batched round driver.

The oracle the roadmap names: **same seeds, same greedy policy, same outcome**.
Two drivers — ``env.round_generator`` fed one decision at a time, and
``tensor_env.TensorDriver`` advancing the whole batch by one micro-step per tick
— play the same deals with the same four networks and argmax everywhere, and the
finish orders and the scores have to match.  Two policies that *sample* cannot be
compared round by round; two that do not, can.

Greedy also buys the much stronger check underneath it.  If the two drivers make
the same choices then they must have been *asked* the same questions, in the same
order, from the same positions — so the recorded decisions line up one for one,
and :func:`assert_same_decisions` compares the observation, the
perfect-information state, the log-probability and the action taken at every one
of them.  That is where a sequencing bug shows: a driver that asks for the tichu
after the collect check rather than before it still finishes most rounds
identically and diverges only on the seats that announce on a forced pass.

Which is why the comparison runs twice, on two policies.  Random weights leave
the grand-tichu head saying yes almost everywhere, and a seat that has called
grand is never asked for a tichu again — so
:func:`test_the_tichu_ask_inside_the_loop_agrees_too` pins the heads the other
way round and makes every seat announce instead.

The sampling path cannot be compared decision by decision, so it is checked the
way the roadmap says: on distributional statistics, each averaged over enough
decisions that a real divergence clears the noise between two draws.

``TICHU_DRIVER_ROUNDS`` soaks the greedy comparison, ``TICHU_DRIVER_SAMPLES`` the
stochastic one.
"""
import os
import random
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from tichubot.rl.iql import resolve_device

from tichubot.actions.encode import canonical_to_vector
from tichubot.actions.tensor_encode import action_features
from tichubot.actions.tensor_moves import PASS_ID, get_device_table, materialise
from tichubot.eval.simulate import score as ref_score
from tichubot.game.cards import CARD_ORDER, CARD_TO_IDX
from tichubot.game.state import get_perfect_information_state
from tichubot.game.tensor_engine import (
    BatchState,
    deal_hands,
    deal_hands_device,
    hand_masks,
    hand_masks_device,
)
from tichubot.rl.models.action_scoring import ScorerStack
from tichubot.rl.bc import segment_logsumexp, taken_offsets
from tichubot.rl.iql import seg_argmax
from tichubot.rl.models.model_type import TINY_BUNDLE
from tichubot.env import env
from tichubot.env import tensor_env as te
from tichubot.env.formats import get_format
from tichubot.rl.ppo import tensor_ppo as tp
from tichubot.rl.models.schupfen import (
    SCHUPF_FEATURE_IDX,
    SCHUPFEN_ACTION_DIM,
    SCHUPFEN_STATE_DIM,
    Schupfer,
    schupf_choose,
    schupf_dist,
)
from tichubot.rl.models.tichu_calling import TICHU_STATE_DIM, GrandTichuCaller, TichuCaller

# Autouse: every wave below plays under torch_xla's dtype rules as well as
# this box's.  See :mod:`tests.xla_rules` -- it costs nothing and it is the
# only place the TPU-only promotion gaps are reachable from a CPU.
from tests.xla_rules import enforce_xla_dtype_rules  # noqa: F401

#: How many rounds the two comparisons run over, and both are sized by the
#: *policy* rather than by the driver.  small_heads used to build the
#: normalised ScorerStack — its LayerNorms bound the logits, so a random init
#: came out reasonably sharp (logit std ~0.4) and 6 rounds was enough.  The only
#: play-head shape left is the plain one the checkpoints are actually in, whose
#: random init is nearly flat (std ~0.04), and that moves both numbers:
#:
#: * greedy needs more rounds to *reach* the awkward paths, because an argmax
#:   decided by 0.04-wide differences is arbitrary and a double victory is rare
#:   under it — 16 rounds never produces one and 20 does;
#: * sampling needs more rounds to *converge*, because a near-uniform policy lets
#:   two independent draws wander apart, so the aggregate over 12 rounds is noise
#:   where the aggregate over 24 is not.
#:
#: Set with margin over both thresholds.  The env vars soak them further.
ROUNDS = int(os.environ.get("TICHU_DRIVER_ROUNDS", "24"))
SAMPLES = int(os.environ.get("TICHU_DRIVER_SAMPLES", "48"))

MA, HU, PH, DR = 0, 1, 2, 3      # CARD_ORDER indices of the four specials


def small_heads(seed: int = 0) -> env.Heads:
    """The real architectures, narrowed so a wave costs a second.

    Random weights are the right policy for a differential test: an untrained
    net spreads its argmax over combo types a trained one would never reach for,
    and what is under test is the driver, not the play.
    """
    torch.manual_seed(seed)
    return env.Heads(
        **{kind: TINY_BUNDLE[kind].build()
           for kind in ("play", "tichu", "grand", "schupf")}
    )


def calling_heads() -> env.Heads:
    """Heads that never call grand and always announce a tichu.

    A grand call closes the tichu ask for that seat, so the default weights
    leave the in-loop ask barely exercised.  Saturating the two biases the other
    way turns every seat's first turn into an announcement — including the
    forced passes, which is the case the ask sits inside the loop for.
    """
    heads = small_heads(3)
    heads.grand.net[-1].bias.data.fill_(-12.0)
    heads.tichu.net[-1].bias.data.fill_(12.0)
    return heads


# ------------------------------------------------------- the reference driver

class ReferenceGreedy:
    """``env.PolicyActor`` with every sample replaced by its argmax.

    Deliberately built out of the same distribution helpers the sampling actor
    uses — ``seg_argmax`` is the packed layout's ``argmax``, and ``schupf_choose``
    is the greedy path ``schupf_dist`` shares its masks with — so the only thing
    that differs between this and :class:`~tichubot.rl.ppo.tensor_env.HeadActor`
    is the layout the candidates arrive in.
    """

    def __init__(self, heads: env.Heads):
        self.heads = heads
        self.steps: list[env.Step] = []

    @torch.no_grad()
    def act(self, kind: str, decisions: list, rounds: list) -> list:
        obs = np.stack([env.head_input(kind, d.tichu, d.seat) for d in decisions])
        x = torch.from_numpy(obs)
        cand = None

        if kind == "play":
            cand = [np.stack([canonical_to_vector(a) for a in d.actions]) for d in decisions]
            counts = torch.tensor([len(c) for c in cand])
            seg = torch.repeat_interleave(torch.arange(len(cand)), counts)
            flat = torch.from_numpy(np.concatenate(cand))
            logits = self.heads.play(x, flat, seg)
            logp_all = logits - segment_logsumexp(logits, seg, counts.numel())[seg]
            taken = seg_argmax(logits, seg, counts)
            logp = logp_all[taken_offsets(counts, taken)]
            picked = taken.numpy()
            choices = [d.actions[int(i)] for d, i in zip(decisions, picked)]
        elif kind == "schupf":
            logits = self.heads.schupf(x)
            taken = schupf_choose(logits, x)
            logp = schupf_dist(logits, x, taken)[1]
            picked = taken.numpy()
            choices = [[CARD_ORDER[int(i)] for i in row] for row in picked]
        else:
            head = self.heads.grand if kind == "grand" else self.heads.tichu
            logits = head(x).squeeze(-1)
            taken = (logits > 0).to(logits.dtype)
            logp = torch.distributions.Bernoulli(logits=logits).log_prob(taken)
            picked = taken.numpy()
            choices = [bool(v) for v in picked]

        pstate = [get_perfect_information_state(d.pstate_tichu or d.tichu, d.seat)
                  for d in decisions]
        for k, d in enumerate(decisions):
            self.steps.append(env.Step(
                kind=kind, seat=d.seat, round=rounds[k], obs=obs[k],
                cand=cand[k] if cand is not None else None,
                taken=picked[k], logp=float(logp[k]), pstate=pstate[k]))
        return choices


# --------------------------------------------------------------- the two runs

@dataclass
class Corpus:
    """One set of seeds played by both drivers under the same greedy policy."""

    seeds: list[int]
    steps: list[env.Step]                # the reference's, in temporal order
    outcomes: dict                       # round -> (Tichu, finish_order)
    chosen: dict                         # index into ``steps`` -> action vector
    wave: te.Wave
    #: What the output format made of the wave's trace, and where each padded
    #: slot landed in it.  The driver no longer encodes anything during the
    #: round, so this is the step the comparison below has to go through too.
    encoded: object = None
    at: dict = None

    def episode(self, rnd: int, seat: int) -> list[env.Step]:
        """One seat's reference decisions in one round, in temporal order."""
        return [s for s in self.steps if s.round == rnd and s.seat == seat]

    def recorded(self, rnd: int, seat: int) -> list[dict]:
        """The same episode, read out of the padded (round, seat, step) block."""
        roll = self.wave.rollout
        width = roll.kind.shape[2]
        out = []
        for t in range(int(roll.n_steps[rnd, seat])):
            off = int(roll.cand_off[rnd, seat, t])
            length = int(roll.cand_len[rnd, seat, t])
            row = self.at[(rnd * 4 + seat) * width + t]
            out.append({
                "kind": env.KINDS[int(roll.kind[rnd, seat, t])],
                "obs": self.encoded.state[row].numpy(),
                "pstate": self.encoded.pstate[row].numpy(),
                "hand": roll.view[rnd, seat, t],
                "logp": float(roll.logp[rnd, seat, t]),
                "taken": int(roll.taken[rnd, seat, t]),
                "schupf": roll.schupf[rnd, seat, t].tolist(),
                "tids": roll.cand_tids[off: off + length],
            })
        return out


def run_both(heads: env.Heads, seeds) -> Corpus:
    """The same deals through both drivers, argmax on each side."""
    seeds = list(seeds)
    actor = ReferenceGreedy(heads)
    steps, outcomes = env.rollout(actor, seeds)
    # The generator drops a decision's action list once it has been answered, so
    # the chosen move is captured here rather than reconstructed afterwards.
    chosen = {i: s.cand[int(s.taken)] for i, s in enumerate(steps) if s.kind == "play"}
    wave = te.rollout(te.HeadActor(heads, greedy=True), seeds)
    # The driver records a trace; the states the comparison wants are what the
    # output format makes of it, which is the step ``iteration_records`` takes.
    rows = tp.valid_rows(wave.rollout)
    encoded = get_format(None).tensor(tp.trace_of(wave.rollout, rows))
    at = {int(flat): i for i, flat in enumerate(rows.tolist())}
    return Corpus(seeds, steps, outcomes, chosen, wave, encoded, at)


def played_cards(step: dict) -> tuple:
    """The card set a recorded play step chose, from its template id and its hand.

    ``obs[:56]`` *is* the hand — which is the whole reason the 90-dim candidate
    vectors do not have to be recorded alongside the ids.
    """
    hand = torch.from_numpy(step["obs"][None, :56] > 0)
    tid = torch.tensor([step["tids"][step["taken"]]], dtype=torch.int32)
    cards = materialise(hand, tid)
    return tuple(int(i) for i in torch.nonzero(cards[0]).flatten())


# ---------------------------------------------------------- the three asserts

def assert_same_outcome(c: Corpus) -> None:
    order = c.wave.finish_order().numpy()
    points = c.wave.score().numpy()
    for r, seed in enumerate(c.seeds):
        ref_tichu, ref_order = c.outcomes[r]
        got = [s for s in order[r].tolist() if s >= 0]
        assert got == ref_order, f"seed {seed}: finish order {got} != {ref_order}"
        assert tuple(points[r]) == ref_score(ref_tichu, ref_order), f"seed {seed}: score"


def assert_same_cards(c: Corpus) -> None:
    """Not just the scoreboard: who won which trick, who played what, who called.

    Two rounds can score the same having been played differently, and the play
    is the whole point of a driver.
    """
    state = c.wave.state
    for r, seed in enumerate(c.seeds):
        ref_tichu, _ = c.outcomes[r]
        for seat in range(4):
            for name, ref in (("won", ref_tichu.won_tricks[seat]),
                              ("played", ref_tichu.played_by[seat])):
                want = np.zeros(56, dtype=bool)
                want[[CARD_TO_IDX[card] for card in ref]] = True
                assert np.array_equal(getattr(state, name)[r, seat].numpy(), want), \
                    f"seed {seed} seat {seat}: {name}"
        assert state.tichu_calls[r].tolist() == [bool(v) for v in ref_tichu.tichu_calls]
        assert state.grand_calls[r].tolist() == [bool(v) for v in ref_tichu.grand_tichu_calls]


def assert_same_decisions(c: Corpus) -> None:
    """Every recorded step against the reference's own.

    This is what says the phase register reproduces the ``while`` body rather
    than something that merely finishes in the same place: the kinds, their order
    within a seat's episode, and the position each was taken from.
    """
    index = {id(s): i for i, s in enumerate(c.steps)}
    for r, seed in enumerate(c.seeds):
        for seat in range(4):
            want, got = c.episode(r, seat), c.recorded(r, seat)
            assert [s.kind for s in want] == [s["kind"] for s in got], \
                f"seed {seed} seat {seat}: decision sequence"

            for step, rec in zip(want, got):
                where = f"seed {seed} seat {seat} {step.kind}"
                obs = rec["obs"]
                if step.kind == "schupf":
                    # The head reads 146 of the 245 the driver stores; that
                    # gather is the whole difference between the two layouts.
                    obs = obs[SCHUPF_FEATURE_IDX]
                assert np.allclose(obs, step.obs, rtol=1e-6, atol=1e-6), f"{where}: obs"
                assert np.allclose(rec["pstate"], step.pstate, rtol=1e-6, atol=1e-6), \
                    f"{where}: pstate"
                assert rec["logp"] == pytest.approx(step.logp, abs=1e-5), f"{where}: logp"

                if step.kind == "play":
                    action = c.chosen[index[id(step)]]
                    assert len(rec["tids"]) == len(step.cand), f"{where}: candidate count"
                    assert played_cards(rec) == tuple(np.flatnonzero(action[:56] > 0)), \
                        f"{where}: card set"
                elif step.kind == "schupf":
                    assert rec["schupf"] == [int(card) for card in step.taken], \
                        f"{where}: cards"
                else:
                    assert rec["taken"] == int(step.taken), f"{where}: call"


@pytest.fixture(scope="module")
def greedy() -> Corpus:
    return run_both(small_heads(), range(ROUNDS))


# ------------------------------------------------------------------- the oracle

def test_greedy_drivers_agree_on_every_round(greedy):
    """The roadmap's oracle: same seeds, same greedy policy, same outcome."""
    assert_same_outcome(greedy)


def test_greedy_drivers_agree_on_every_card(greedy):
    assert_same_cards(greedy)


def test_the_same_decisions_are_asked_in_the_same_order(greedy):
    assert_same_decisions(greedy)


def test_the_tichu_ask_inside_the_loop_agrees_too():
    """The same comparison on a policy that actually announces.

    The reference asks for a tichu at the top of every iteration a seat has not
    yet played a card in — a forced pass included — and applies the call before
    the collect check and before the observation the play head then reads.  Under
    heads that always say yes, getting any of that in the wrong order moves the
    ``144:148`` call block of somebody's very next observation.
    """
    corpus = run_both(calling_heads(), range(200, 200 + 8))
    assert int(corpus.wave.state.tichu_calls.sum()) > 0, "the ask never fired"
    assert not corpus.wave.state.grand_calls.any(), "a grand call closes the ask"
    assert sum(s.kind == "tichu" for s in corpus.steps) >= 4 * 8, \
        "every seat should have been asked at least once"
    assert_same_outcome(corpus)
    assert_same_cards(corpus)
    assert_same_decisions(corpus)


def test_the_corpus_exercises_the_awkward_paths(greedy):
    """A comparison that never played a Dog proves nothing about the Dog."""
    seen = Counter()
    for i, step in enumerate(greedy.steps):
        seen[step.kind] += 1
        if step.kind in ("grand", "tichu"):
            seen[step.kind + "_yes"] += int(step.taken)
        if step.kind == "play":
            cards = set(np.flatnonzero(greedy.chosen[i][:56] > 0).tolist())
            seen["pass"] += not cards
            seen["dog"] += cards == {HU}
            seen["dragon"] += cards == {DR}
            seen["phoenix"] += PH in cards
            seen["long"] += len(cards) >= 5
    for _, order in greedy.outcomes.values():
        seen["double_victory"] += len(order) == 2 and order[0] % 2 == order[1] % 2

    for path in ("grand", "grand_yes", "schupf", "tichu", "play",
                 "pass", "dog", "dragon", "phoenix", "long", "double_victory"):
        assert seen[path] > 0, f"the corpus never exercised {path}: {dict(seen)}"


# --------------------------------------------------------------- the recording

def test_recorded_candidates_regenerate_their_features(greedy):
    """The ids and the hand are enough: that is why the vectors are not stored."""
    checked = 0
    for r in range(len(greedy.seeds)):
        for seat in range(4):
            for rec in greedy.recorded(r, seat):
                if rec["kind"] != "play":
                    continue
                # Off the trace, not off dims 0:56 of an encoding: that the
                # hand is there at all is a fact about ``v1``, not about the
                # recording.
                hand = rec["hand"].unsqueeze(0)
                feats = action_features(hand, rec["tids"].unsqueeze(0))
                assert feats.shape == (1, len(rec["tids"]), 90)
                # Dims 0:56 are the cards the template takes out of *that* hand,
                # so a candidate consuming nothing was regenerated against the
                # wrong hand — except the pass, which really does take none.
                takes = feats[0, :, :56].sum(dim=1)
                assert ((takes > 0) | (rec["tids"] == PASS_ID)).all()
                checked += 1
    assert checked > 0


def test_padding_is_empty_and_episodes_are_contiguous(greedy):
    """Nothing is recorded past ``n_steps``, and nothing is skipped before it."""
    roll = greedy.wave.rollout
    steps = torch.arange(roll.kind.shape[2])
    assert torch.equal(roll.valid, steps.view(1, 1, -1) < roll.n_steps.unsqueeze(2))
    assert int(roll.cand_len[roll.kind == te.PLAY].sum()) == len(roll.cand_tids)
    assert (roll.cand_len[roll.kind != te.PLAY] == 0).all()
    assert (roll.cand_tids >= 0).all(), "a padding slot leaked into the packed block"


def test_overflow_is_raised_when_asked_to_be():
    """A dropped decision is a hole GAE would silently close up."""
    actor = te.HeadActor(small_heads(), greedy=True)
    with pytest.raises(te.RolloutOverflow, match="more than 3 steps"):
        te.rollout(actor, range(4), steps_per_seat=3, overflow="raise")
    with pytest.raises(te.RolloutOverflow, match="more than 8 candidates"):
        te.rollout(actor, range(4), cand_capacity=8, overflow="raise")
    with pytest.raises(ValueError, match="overflow"):
        te.rollout(actor, range(4), overflow="truncate")


@pytest.mark.parametrize("kwargs", [{"steps_per_seat": 3}, {"steps_per_seat": 16},
                                    {"cand_capacity": 8}])
def test_overflow_drops_whole_episodes(kwargs):
    """The default keeps the wave and throws away the episodes with holes in.

    Which is the invariant the raise was protecting: what survives is still
    ``valid == t < n_steps`` per seat, so nothing downstream sees a gap — and the
    episodes that did not fit are gone rather than half there.
    """
    actor = te.HeadActor(small_heads(), greedy=True)
    with pytest.warns(RuntimeWarning, match="dropped"):
        wave = te.rollout(actor, range(4), **kwargs)
    roll = wave.rollout
    assert wave.dropped > 0
    steps = torch.arange(roll.kind.shape[2])
    assert torch.equal(roll.valid, steps.view(1, 1, -1) < roll.n_steps.unsqueeze(2))
    kept = roll.n_steps > 0
    assert int((~kept).sum()) == wave.dropped
    # A surviving PLAY still points at candidates that are really in the block.
    live = roll.valid & (roll.kind == te.PLAY)
    if int(live.sum()):
        ends = roll.cand_off[live] + roll.cand_len[live]
        assert int(ends.max()) <= len(roll.cand_tids)
        assert (roll.cand_tids >= 0).all()


def test_a_partial_overflow_keeps_the_episodes_that_fit():
    """Only the seats that ran long go; the rest of the wave is still there."""
    actor = te.HeadActor(small_heads(), greedy=True)
    with pytest.warns(RuntimeWarning, match="more than 16 steps"):
        wave = te.rollout(actor, range(64), steps_per_seat=16)
    assert 0 < wave.dropped < wave.rollout.n_steps.numel()
    assert int((wave.rollout.n_steps > 0).sum()) == wave.rollout.n_steps.numel() - wave.dropped


def test_a_narrow_k_must_be_checked():
    """The Phase 3 note, as a constructor guard.

    ``check`` costs a device sync per tick, so the default is a width that cannot
    overflow and no check at all.  Asking for a narrower one *without* turning
    the check back on is the combination that silently loses legal moves.
    """
    with pytest.raises(ValueError, match="MAX_CANDIDATES"):
        te.TensorDriver(te.HeadActor(small_heads()), k=64)
    driver = te.TensorDriver(te.HeadActor(small_heads(), greedy=True), k=64, check=True)
    assert driver.run([0]).ticks > 0


def test_not_recording_changes_nothing_but_the_buffers(greedy):
    wave = te.rollout(te.HeadActor(small_heads(), greedy=True), greedy.seeds, record=False)
    assert wave.rollout is None
    assert torch.equal(wave.state.won, greedy.wave.state.won)
    assert torch.equal(wave.finish_order(), greedy.wave.finish_order())


def test_the_carry_width_does_not_reach_the_head(greedy):
    """*k* is storage between ENUMERATE and PLAY, and nothing else.

    The head is handed a packed block — one row per legal move, under a segment
    softmax — so the width of the padded carry it was packed out of cannot show
    up in a choice.  It used to: the block went to ``ScorerStack`` padded, and
    the padding was masked rather than absent.  Two very different *k* playing
    the same rounds is what says the masking is gone rather than merely correct.
    """
    seeds = greedy.seeds[:4]
    wide = te.rollout(te.HeadActor(small_heads(), greedy=True), seeds)
    narrow = te.rollout(te.HeadActor(small_heads(), greedy=True), seeds,
                        k=256, check=True)
    assert torch.equal(wide.finish_order(), narrow.finish_order())
    assert torch.equal(wide.state.won, narrow.state.won)
    assert torch.equal(wide.rollout.taken, narrow.rollout.taken)


def _graphed(seeds, *, budget=8, greedy=True, device="cpu", opponent=False,
             pool=0, assign=None, **kwargs):
    """A driver whose first wave measures the ladders and captures, then a wave.

    The measured wave is a real one and is returned too — nothing is played
    twice to build the ladders — but the wave the assertions are about is the
    second, which is the one that runs padded.

    *pool* is how many frozen opponents to seat instead of the one *opponent*
    gives, and *assign* which of them plays each round.  Both waves are handed
    the same assignment, because the ladders a capture is fitted to are the ones
    the measured wave asked for.
    """
    def actor(seed=0):
        heads = small_heads(seed)
        if device != "cpu":
            heads = env.Heads(**{k: v.to(device) for k, v in heads.modules().items()})
        return te.HeadActor(heads, greedy=greedy)

    if pool:
        side = te.MixActor(actor(), [actor(i + 1) for i in range(pool)])
    else:
        side = te.SplitActor(actor(), actor(1)) if opponent else actor()
    driver = te.TensorDriver(side, device=device, graphs=True,
                             graph_budget=budget, **kwargs)
    driver.run(seeds, assign)
    return driver, driver.run(seeds, assign)


def _same_wave(eager, padded, *, atol=1e-3) -> None:
    """Everything a wave leaves behind, on both paths.

    The log-probabilities are allowed to move in the last bits and, on a device
    that really captures, do: padding changes the batch a matmul is tiled over,
    so four 512-wide layers come out ~1e-5 apart — the same order as the
    CPU-worker-to-GPU gap that ``dlogp`` already reports, and PPO takes its
    denominator from a rescore in any case.
    """
    assert torch.equal(eager.finish_order(), padded.finish_order())
    assert torch.equal(eager.state.won, padded.state.won)
    assert torch.equal(eager.state.hands, padded.state.hands)
    assert torch.equal(eager.score(), padded.score())
    # The trace is the game, not an encoding of it, so there is no arithmetic in
    # it to drift: every column has to agree exactly on both paths.
    for name in ("kind", "taken", "n_steps", "cand_off", "cand_len", "cand_tids",
                 "schupf") + te.TRACE_FIELDS:
        assert torch.equal(getattr(eager.rollout, name),
                           getattr(padded.rollout, name)), name
    assert torch.allclose(eager.rollout.logp, padded.rollout.logp, atol=atol)


@pytest.mark.parametrize("pool", [0, 1, 3],
                         ids=["one side", "two sides", "four sides"])
def test_the_padded_tick_plays_the_same_rounds(greedy, pool):
    """The padding must be invisible from outside, and this is where that is said.

    Every size in the tick is rounded up to a bucket, and the rows that rounding
    invents point at a round nobody reads.  If that sink ever leaked — into a
    ``_spread`` landing on a real round, into a recorded episode, into the packed
    candidate cursor — this is what would show it: same finish order, same cards
    won, same recorded decisions, and the same packed candidate table.

    On the CPU it is the padding alone, since there is nothing to capture there;
    the arithmetic is identical, so the two agree exactly rather than nearly.
    """
    seeds = greedy.seeds[:11]
    seats = (0, 2) if pool else (0, 1, 2, 3)
    # Every member on some round and two of them interleaved, so the grouping has
    # to survive rows of one phase belonging to three different policies at once.
    assign = [i % pool for i in range(len(seeds))] if pool else None

    def sides():
        if not pool:
            return te.HeadActor(small_heads(), greedy=True)
        return te.MixActor(
            te.HeadActor(small_heads(), greedy=True),
            [te.HeadActor(small_heads(i + 1), greedy=True) for i in range(pool)])

    _, padded = _graphed(seeds, pool=pool, assign=assign, record_seats=seats)
    eager = te.TensorDriver(sides(), record_seats=seats).run(seeds, assign)
    _same_wave(eager, padded)


def test_a_pooled_round_meets_the_member_it_was_assigned(greedy):
    """Which policy holds seats 1 and 3 is a property of the *round*, not the wave.

    Two waves over the same deals, with the assignment reversed between them, must
    play differently — and each round must match the one-opponent wave in which
    that same member held every seat 1 and 3.  That is the whole claim
    ``--opponent-pool`` makes, and nothing else in this file would notice if the
    driver quietly seated member 0 everywhere.
    """
    seeds = greedy.seeds[:8]
    learner = lambda: te.HeadActor(small_heads(), greedy=True)
    members = [te.HeadActor(small_heads(1), greedy=True),
               te.HeadActor(small_heads(2), greedy=True)]
    assign = [i % 2 for i in range(len(seeds))]

    mixed = te.TensorDriver(te.MixActor(learner(), members),
                            record_seats=(0, 2)).run(seeds, assign)
    alone = [te.TensorDriver(te.SplitActor(learner(), member),
                             record_seats=(0, 2)).run(seeds)
             for member in members]

    for rnd, member in enumerate(assign):
        assert torch.equal(mixed.state.won[rnd], alone[member].state.won[rnd])
        assert torch.equal(mixed.rollout.taken[rnd], alone[member].rollout.taken[rnd])
    # And the two members really do play differently, or the above proves nothing.
    assert not torch.equal(alone[0].state.won, alone[1].state.won)


def test_a_pool_of_one_is_the_split_it_replaced(greedy):
    """``MixActor`` with a single opponent has to be ``SplitActor`` exactly.

    The generalisation is only safe if it left the two-side case where it was, and
    this is the wave that says so — same cards won, same decisions, same buffers.
    """
    seeds = greedy.seeds[:9]
    learner = lambda: te.HeadActor(small_heads(), greedy=True)
    other = lambda: te.HeadActor(small_heads(1), greedy=True)

    split = te.TensorDriver(te.SplitActor(learner(), other()),
                            record_seats=(0, 2)).run(seeds)
    mixed = te.TensorDriver(te.MixActor(learner(), [other()]),
                            record_seats=(0, 2)).run(seeds, [0] * len(seeds))
    _same_wave(split, mixed, atol=0.0)


def test_an_assignment_that_does_not_fit_the_pool_is_refused(greedy):
    """A member index out of range, or one per round of a different wave."""
    seeds = greedy.seeds[:4]
    driver = te.TensorDriver(
        te.MixActor(te.HeadActor(small_heads(), greedy=True),
                    [te.HeadActor(small_heads(1), greedy=True)]),
        record_seats=(0, 2))
    with pytest.raises(ValueError, match="outside"):
        driver.run(seeds, [0, 1, 0, 0])
    with pytest.raises(ValueError, match="entries"):
        driver.run(seeds, [0, 0])
    with pytest.raises(ValueError, match="no opponents"):
        te.TensorDriver(te.HeadActor(small_heads(), greedy=True)).run(seeds, [1] * 4)


def test_the_sink_round_is_never_recorded(greedy):
    """The padded tick plays a round more than it was asked for, and drops it.

    Worth asserting on its own: a sink round that reached the recorder would not
    crash, it would add a seat-episode of noise to the stream, and the shapes
    would all still be right.
    """
    seeds = greedy.seeds[:9]
    _, padded = _graphed(seeds)
    assert padded.rollout.kind.shape[0] == len(seeds)
    assert padded.state.batch_size == len(seeds)
    assert padded.dropped == 0, "a real episode was thrown away"
    # The sink overflows its own episodes several hundred times a wave, so the
    # accounting has to have been sliced off before the tally, not after.
    assert not bool((padded.rollout.n_steps == 0).all())


def test_a_bucket_is_never_below_what_it_was_asked_for():
    """The ladder rounds *up*, always, and its top covers what it never saw."""
    samples = [3, 3, 4, 40, 41, 900]
    ladder = te._ladder(samples, budget=3, floor=2, top=1024)
    assert ladder == tuple(sorted(ladder)) and ladder[-1] == 1024
    assert len(ladder) <= 4
    region = te._Region("x", lambda n: None, ladder)
    for n in samples + [1, 2, 500, 1024]:
        assert region.bucket(n) >= n
    assert region.bucket(1025) is None, "above the top is the eager fallback"


def test_a_ladder_with_nothing_measured_still_covers_its_range():
    assert te._ladder([], budget=4, floor=32, top=64) == (64,)
    assert te._ladder([5], budget=4, floor=99, top=8) == (8,)


def test_the_fixed_ladder_doubles_up_to_its_top():
    assert te._fixed_ladder(32, 200) == (32, 64, 128, 200)
    assert te._fixed_ladder(32, 64) == (32, 64)
    assert te._fixed_ladder(64, 10) == (10,)
    assert te._fixed_ladder(32, 2049) == (32, 64, 128, 256, 512, 1024, 2049)


def _fixed_pool_driver():
    return te.TensorDriver(
        te.MixActor(te.HeadActor(small_heads(), greedy=True),
                    [te.HeadActor(small_heads(1), greedy=True)]),
        graphs=True, fixed_ladder=True, record_seats=(0, 2))


def test_the_fixed_ladder_pads_the_first_wave_and_changes_nothing():
    """What XLA runs: no measuring wave, padded from the first tick."""
    seeds = list(range(9))
    driver = _fixed_pool_driver()
    padded = driver.run(seeds, [0] * len(seeds))
    assert driver._graphs is not None and driver._graphs.backend is None
    eager = te.TensorDriver(
        te.MixActor(te.HeadActor(small_heads(), greedy=True),
                    [te.HeadActor(small_heads(1), greedy=True)]),
        record_seats=(0, 2)).run(seeds, [0] * len(seeds))
    _same_wave(eager, padded)
    top = driver._graphs.regions[("play_cand", 0)].ladder
    width = len(seeds) + 1
    assert top[-2:] == (48 * width, 64 * width)
    # The same graphs serve the next wave, whatever the cards do.
    before = driver._graphs
    driver.run(list(range(9, 18)), [0] * len(seeds))
    assert driver._graphs is before


def test_a_padded_tick_has_one_shape_per_bucket_combination():
    """XLA compiles per shape, so a tick's ops may only depend on its buckets.

    Every op's argument shapes are recorded per padded tick; two ticks that ran
    the same buckets must have run the same shapes, or each is its own compile.
    """
    from torch.utils._python_dispatch import TorchDispatchMode

    class Shapes(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.seen = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.seen.append((str(func), tuple(
                tuple(a.shape) for a in args if isinstance(a, torch.Tensor))))
            return func(*args, **(kwargs or {}))

    driver = _fixed_pool_driver()
    seen: dict = {}
    real = driver._tick_padded

    def tick(arena, rounds, rec, groups):
        g = driver._graphs
        key = tuple(g.bucket(name, side, n) if n else 0
                    for side in range(driver.n_sides)
                    for name, n in (("tichu", groups.side_size(te.PHASE_TICHU, side)),
                                    ("enum", groups.side_size(te.PHASE_ENUMERATE, side)),
                                    ("play_state", groups.side_size(te.PHASE_PLAY, side)),
                                    ("play_cand", groups.packed_at(side))))
        with Shapes() as mode:
            real(arena, rounds, rec, groups)
        seen.setdefault(key, set()).add(tuple(mode.seen))

    driver._tick_padded = tick
    driver.run(list(range(9)), [0] * 9)
    assert len(seen) > 3
    assert all(len(shapes) == 1 for shapes in seen.values()), \
        "a padded tick ran a shape its buckets do not determine"


def test_a_wave_of_another_size_falls_back(greedy):
    """A capture is bound to the batch it was taken at, and says so by not lying.

    ``--rounds-per-iter`` need not be a multiple of ``--parallel``, so the last
    wave of an iteration can be short.  It runs eagerly, and what matters is that
    it runs *correctly*.
    """
    seeds = greedy.seeds[:9]
    driver, _ = _graphed(seeds)
    short = driver.run(seeds[:5])
    eager = te.TensorDriver(te.HeadActor(small_heads(), greedy=True)).run(seeds[:5])
    _same_wave(eager, short)


def test_a_checked_k_cannot_be_captured():
    """A checked ``k`` is a sync per tick, and a sync cannot be inside a capture."""
    with pytest.raises(ValueError, match="cannot be captured"):
        te.TensorDriver(te.HeadActor(small_heads(), greedy=True),
                        k=256, check=True, graphs=True)


@pytest.mark.slow
def test_the_captured_tick_plays_the_same_rounds(greedy):
    """The same thing again, with the replay actually happening.

    Skipped everywhere but on a card, and it is the one place the capture itself
    — the memory pool, the noise drawn outside it, the parameters a graph is
    bound to — is under test rather than only the padding.
    """
    device = resolve_device("auto")
    if device not in te.GRAPH_DEVICES:
        pytest.skip(f"no graph capture on {device}")
    seeds = greedy.seeds[:11]
    driver, padded = _graphed(seeds, device=device)
    assert driver.graph_stats()["replays"] > 0, "nothing was replayed"

    heads = env.Heads(**{k: v.to(device) for k, v in small_heads().modules().items()})
    eager = te.TensorDriver(te.HeadActor(heads, greedy=True), device=device).run(seeds)
    _same_wave(eager, padded)


@pytest.mark.slow
def test_a_capture_is_bound_to_the_head_that_took_it():
    """Two sides, one tick, one bucket — and they must not share a graph.

    A capture bakes in the parameters it was taken over, so a region cached on
    shape alone would hand the second side the first side's policy — silently,
    and with every shape it was keyed on right.  Which is also why a driver kept
    across iterations has to notice that ``--snapshot-every`` moved the opponent's
    weights: :meth:`TensorDriver._weights` is that, and this is the fixture it
    exists for.
    """
    device = resolve_device("auto")
    if device not in te.GRAPH_DEVICES:
        pytest.skip(f"no graph capture on {device}")

    def scorer():
        return env.Heads(**{k: v.to(device)
                            for k, v in small_heads().modules().items()})

    # ``small_heads`` is seeded, so the two start identical and one is jogged off
    # it.  With *noise* rather than a constant: a head whose every weight is the
    # same number gives every candidate the same score, and two of those agree
    # for a reason that has nothing to do with which graph ran.
    mine, yours = scorer(), scorer()
    with torch.no_grad():
        for param in yours.play.parameters():
            param.add_(torch.randn_like(param) * 0.2)

    seeds = list(range(9))
    actor = te.SplitActor(te.HeadActor(mine, greedy=True),
                          te.HeadActor(yours, greedy=True))
    driver = te.TensorDriver(actor, device=device, graphs=True,
                             record_seats=(0, 2))
    driver.run(seeds)
    padded = driver.run(seeds)

    eager = te.TensorDriver(
        te.SplitActor(te.HeadActor(mine, greedy=True),
                      te.HeadActor(yours, greedy=True)),
        device=device, record_seats=(0, 2)).run(seeds)
    _same_wave(eager, padded)

    # And a driver whose opponent has been replaced must not replay the old one.
    before = driver.graph_stats()["held"]
    driver.retarget(te.SplitActor(te.HeadActor(mine, greedy=True),
                                  te.HeadActor(scorer(), greedy=True)))
    driver.run(seeds)
    assert driver.graph_stats()["held"] >= before, "the capture was not retaken"
    assert driver._graphs.weights == driver._weights()


def test_only_the_recorded_seats_are_recorded(greedy):
    """``record_seats`` gates the buffers, not the play."""
    wave = te.rollout(te.HeadActor(small_heads(), greedy=True), greedy.seeds,
                      record_seats=(0, 2))
    assert torch.equal(wave.finish_order(), greedy.wave.finish_order())
    assert (wave.rollout.n_steps[:, 1::2] == 0).all()
    assert torch.equal(wave.rollout.n_steps[:, ::2], greedy.wave.rollout.n_steps[:, ::2])


# ----------------------------------------------------------- the sampling path

@pytest.fixture(scope="module")
def sampled():
    """The same seeds through both drivers, sampling, for the statistics below."""
    heads = small_heads(1)
    seeds = list(range(1000, 1000 + SAMPLES))

    torch.manual_seed(99)
    ref_steps, ref_outcomes = env.rollout(env.PolicyActor(heads, device="cpu"), seeds)

    torch.manual_seed(99)
    wave = te.rollout(te.HeadActor(heads), seeds)
    return ref_steps, ref_outcomes, wave


def test_sampling_drivers_agree_on_the_distribution(sampled):
    """Round by round they cannot agree; in aggregate they have to.

    Every statistic here is an average over thousands of decisions rather than
    over the few dozen rounds, which is what makes the tolerances mean something:
    a driver that enumerated at the wrong moment, or dropped the wish filter,
    moves the legal-set size and the decision mix well outside them, where the
    noise between two independent draws of one policy does not.
    """
    ref_steps, ref_outcomes, wave = sampled
    roll = wave.rollout
    ref_plays = [s for s in ref_steps if s.kind == "play"]

    assert int((roll.kind == te.PLAY).sum()) == pytest.approx(len(ref_plays), rel=0.15)
    assert int((roll.kind == te.TICHU).sum()) == pytest.approx(
        sum(s.kind == "tichu" for s in ref_steps), rel=0.4)
    assert float(roll.n_steps.float().mean()) == pytest.approx(
        len(ref_steps) / (4 * len(wave.seeds)), rel=0.15)

    # The legal-set size at an unforced decision is the enumerator's signature,
    # and the first number a mistimed filter moves.
    ref_counts = np.array([len(s.cand) for s in ref_plays], dtype=np.float64)
    got_counts = roll.cand_len[roll.kind == te.PLAY].numpy().astype(np.float64)
    assert got_counts.mean() == pytest.approx(ref_counts.mean(), rel=0.15)
    assert np.median(got_counts) == pytest.approx(np.median(ref_counts), abs=1.0)

    ref_double = np.mean([len(o) == 2 and o[0] % 2 == o[1] % 2
                          for _, o in ref_outcomes.values()])
    assert float(wave.state.double_victory().float().mean()) == pytest.approx(
        ref_double, abs=0.15)


def test_sampling_stays_inside_the_rules(sampled):
    """Whatever it sampled, it sampled something legal and finished the round."""
    state = sampled[2].state
    assert bool(state.is_over().all())
    assert not state.hands.any(), "done() sweeps every hand into a pile"

    # No card is won twice, and the only one that can go missing is the Dog: it
    # leaves the hand, wins no trick and never joins the pile on the table, so
    # the reference loses it too — which is harmless, because it is worth 0.
    assert int(state.won.sum()) == int(state.won.any(dim=1).sum())
    missing = ~state.won.any(dim=1)
    assert not missing[:, [c for c in range(56) if c != HU]].any()

    for row in sampled[2].finish_order().tolist():
        out = [s for s in row if s >= 0]
        assert len(out) == len(set(out)) and 2 <= len(out) <= 3


# ------------------------------------------------------------------ the deal

def test_the_deal_and_the_grand_view_share_one_shuffle():
    """The grand tichu is asked on the first eight cards *of the deal*.

    Not on the eight lowest indices — the reference slices the shuffled deck, so
    the prefix only exists while the deal is still in order, which is why
    ``deal_hands`` returns indices and ``hand_masks`` is a separate step.
    """
    seeds = range(6)
    dealt = deal_hands(seeds)
    assert np.array_equal(hand_masks(dealt), BatchState.deal(seeds).hands.numpy())

    eight = hand_masks(dealt[:, :, :8])
    assert eight.sum() == 6 * 4 * 8
    for row, seed in enumerate(seeds):
        deck = CARD_ORDER[:]
        random.Random(seed).shuffle(deck)
        for seat in range(4):
            want = [CARD_TO_IDX[c] for c in deck[seat * 14: seat * 14 + 8]]
            assert sorted(np.flatnonzero(eight[row, seat])) == sorted(want)


def test_the_device_deal_names_a_deal_by_seed_alone():
    """What ``deal="device"`` gives up, and the two things it must not.

    It does not reproduce the reference's Mersenne shuffle — that is the point of
    the option and the reason ``"cpu"`` stays the library default.  What it has
    to keep is the property the rest of the system leans on without saying so:
    a seed names one deal, whatever else is in the batch.  ``--replays`` puts the
    same seed in a batch several times over and every copy has to be dealt the
    same, or ``replay_baseline``'s leave-one-out mean is averaging different
    deals; and waves are cut at ``--parallel``, so a round's cards must not
    depend on which wave it landed in.
    """
    seeds = [7, 7, 3, 99, 3]
    dealt = deal_hands_device(seeds)
    assert dealt.shape == (5, 4, 14)

    # A deal is a permutation: 56 distinct cards, 14 to a seat.
    for row in dealt:
        assert sorted(row.flatten().tolist()) == list(range(56))
    assert not torch.equal(dealt[0], dealt[2])                  # different seeds

    # The same seed, three ways: twice in one batch, and alone in another.
    assert torch.equal(dealt[0], dealt[1])
    assert torch.equal(dealt[2], dealt[4])
    for position, seed in enumerate(seeds):
        assert torch.equal(deal_hands_device([seed])[0], dealt[position])

    masks = hand_masks_device(dealt)
    assert masks.dtype == torch.bool and masks.sum().item() == 5 * 4 * 14
    # The prefix is a slice of the deck order here exactly as it is on the CPU
    # path, which is what the grand-tichu view needs.
    assert hand_masks_device(dealt[:, :, :8]).sum().item() == 5 * 4 * 8
    assert torch.equal(BatchState.deal(seeds, shuffle="device").hands, masks)


def test_the_two_shuffles_are_both_reachable_and_disagree():
    """``deal`` picks one and the driver refuses anything else."""
    seeds = range(4)
    cpu = BatchState.deal(seeds).hands
    assert not torch.equal(BatchState.deal(seeds, shuffle="device").hands, cpu)
    with pytest.raises(ValueError, match="cpu"):
        BatchState.deal(seeds, shuffle="numpy")
    with pytest.raises(ValueError, match="cpu"):
        te.TensorDriver(te.HeadActor(small_heads()), deal="numpy")

    # A wave plays the deal it was handed, whichever one that is.
    actor = te.HeadActor(small_heads(), greedy=True)
    wave = te.rollout(actor, seeds, deal="device", record=False)
    assert not torch.equal(wave.state.hands | wave.state.played, cpu)


def test_the_device_table_is_shared_not_rebuilt():
    """One upload per device: the driver holds the table every tick reuses."""
    driver = te.TensorDriver(te.HeadActor(small_heads()))
    assert driver.table is get_device_table(torch.device("cpu"))
