"""The seam between a played round and what the update reads.

Neither environment encodes anything while a round is running any more: both
accumulate a trace — the position each recorded decision was made at — and an
:mod:`~tichubot.env.formats` format turns the whole iteration's worth of it
into the arrays the heads and the critics see.  This file pins the two halves of
that.

**The layout has not moved.**  ``v1`` is what every checkpoint in the repo was
trained on, so the Python path's recorded states are compared to ``get_state``
and ``get_perfect_information_state`` taken off the *live* game at the same
decision, exactly — ``array_equal`` and not ``allclose``.  That is what catches
the failure this refactor makes possible and the old code could not have: a
snapshot taken a moment too late, which reads plausible and is a different
position.  The tensor path is pinned to the same reference through
``tests/test_tensor_env.py``, which compares it against this one decision by
decision.

**The seam is real.**  A format that returns something else has to reach the
stream unaltered, or ``v1`` is not a choice but the only thing that works.  And
the trace has to arrive in episode order with the step index on it, because that
— not the position alone — is what a recurrent format will be built from.
"""
import numpy as np
import pytest
import torch

from tichubot.env import env
from tichubot.env import tensor_env as te
from tichubot.env.formats import FORMATS, Encoded, get_format
from tichubot.game.state import (
    PERFECT_STATE_DIM,
    STATE_DIM,
    get_perfect_information_state,
)
from tichubot.rl.models.model_type import TINY_BUNDLE
from tichubot.rl.ppo import tensor_ppo as tp

SEEDS = list(range(6))


def small_heads(seed: int = 0) -> env.Heads:
    torch.manual_seed(seed)
    return env.Heads(**{kind: TINY_BUNDLE[kind].build()
                        for kind in ("play", "tichu", "grand", "schupf")})


class LiveReference:
    """Wraps an actor and encodes every decision off the game as it stands.

    The old inline path, kept alive as the oracle: ``full_input`` and then
    ``get_perfect_information_state``, in that order, because the first mutates
    ``trick_owner`` on the two pre-round rows and the second has to see the
    result.  It runs *before* the wrapped actor, so what it reads is the same
    position the snapshot is about to be taken from.
    """

    def __init__(self, inner):
        self.inner = inner
        self.istate: list = []
        self.obs: list = []
        self.pstate: list = []

    @property
    def steps(self):
        return self.inner.steps

    def encode(self):
        self.inner.encode()

    def act(self, kind, decisions, rounds):
        for d in decisions:
            self.istate.append(env.full_input(kind, d.tichu, d.seat))
            self.obs.append(env.head_input(kind, d.tichu, d.seat))
            self.pstate.append(
                get_perfect_information_state(d.pstate_tichu or d.tichu, d.seat))
        return self.inner.act(kind, decisions, rounds)


@pytest.fixture(scope="module")
def played():
    """One set of deals through the Python path, with the oracle alongside."""
    actor = env.PolicyActor(small_heads(), greedy=True)
    reference = LiveReference(actor)
    steps, outcomes = env.rollout(reference, SEEDS)
    assert steps and len(steps) == len(reference.obs)
    return actor, reference, steps, outcomes


@pytest.fixture(scope="module")
def wave():
    return te.rollout(te.HeadActor(small_heads(), greedy=True), SEEDS)


# ------------------------------------------------- the layout has not moved

def test_recorded_states_are_the_live_reference_bit_for_bit(played):
    """Every array ``v1`` builds from a snapshot, against the game it was taken from.

    ``rollout`` answers a decision in the order it was asked, and so does the
    oracle, so the two lists line up without a key.
    """
    _, reference, steps, _ = played
    for i, step in enumerate(steps):
        where = f"{step.kind} round {step.round} seat {step.seat}"
        assert np.array_equal(step.istate, reference.istate[i]), f"{where}: istate"
        assert np.array_equal(step.obs, reference.obs[i]), f"{where}: obs"
        assert np.array_equal(step.pstate, reference.pstate[i]), f"{where}: pstate"


def test_the_head_input_is_the_state_for_everything_but_the_schupf(played):
    _, _, steps, _ = played
    for step in steps:
        want = STATE_DIM if step.kind != "schupf" else 146
        assert step.obs.shape == (want,), step.kind
        assert step.istate.shape == (STATE_DIM,)
        assert step.pstate.shape == (PERFECT_STATE_DIM,)


def test_nothing_is_encoded_until_the_rounds_are_over():
    """The whole point: a step carries a position while its round is being played.

    Driven through the generator by hand rather than through ``rollout``, which
    encodes on the way out.
    """
    actor = env.PolicyActor(small_heads(), greedy=True)
    gen = env.round_generator(SEEDS[0])
    decision = next(gen)
    actor.act(decision.kind, [decision], [0])
    step = actor.steps[0]
    assert step.snap is not None
    assert step.obs is None and step.pstate is None and step.istate is None

    actor.encode()
    assert step.snap is None, "the position outweighs what it encodes to"
    assert step.obs is not None and step.pstate is not None


def test_the_grand_row_keeps_both_hands(played, wave):
    """The one record where the head and the critic read different hands.

    Eight cards for the call, fourteen for the baseline — a perfect-information
    state built from eight is neither perfect nor information.  It is the reason
    the trace carries ``view`` alongside ``hands`` at all, so it is worth saying
    out loud on both paths.
    """
    _, _, steps, _ = played
    grands = [s for s in steps if s.kind == "grand"]
    assert len(grands) == 4 * len(SEEDS)
    for step in grands:
        assert step.istate[:56].sum() == 8.0
        # 0:224 is all four hands, self first.
        assert step.pstate[:224].sum() == 56.0

    trace = tp.trace_of(wave.rollout, tp.valid_rows(wave.rollout))
    kind = wave.rollout.kind.reshape(-1)[tp.valid_rows(wave.rollout)]
    rows = kind == te.GRAND
    assert int(rows.sum()) == 4 * len(SEEDS)
    assert torch.equal(trace.view[rows].sum(1),
                       torch.full((int(rows.sum()),), 8))
    assert torch.equal(trace.hands[rows].sum((1, 2)),
                       torch.full((int(rows.sum()),), 56))


# ------------------------------------------------------------ the seam is real

def test_the_trace_arrives_in_episode_order_with_its_step_index(wave):
    """What a recurrent format will be built from.

    An episode is a contiguous run of the stream and its steps are numbered from
    zero, so a format that wants a decision's whole history can take it as a
    slice instead of a sort.
    """
    trace = tp.trace_of(wave.rollout, tp.valid_rows(wave.rollout))
    key = trace.round.long() * 4 + trace.seat.long()
    assert torch.equal(key, key.sort(stable=True).values), "episodes interleave"

    for episode in key.unique().tolist():
        rows = (key == episode).nonzero().flatten()
        assert torch.equal(rows, torch.arange(int(rows[0]), int(rows[-1]) + 1)), \
            "an episode is not contiguous"
        assert torch.equal(trace.step[rows],
                           torch.arange(rows.numel(), dtype=torch.int32))


class Marker:
    """A format that encodes nothing, so that what reaches the stream is its own.

    The widths are ``v1``'s only because the two critics are fitted to them in
    the same call; every value is a constant no encoder would ever produce.
    """

    name = "marker"
    calls = 0

    def tensor(self, trace):
        Marker.calls += 1
        n = len(trace)
        return Encoded(state=torch.full((n, STATE_DIM), 7.0),
                       pstate=torch.full((n, PERFECT_STATE_DIM), 3.0))

    def python(self, snaps):
        Marker.calls += 1
        return Encoded(state=np.full((len(snaps), STATE_DIM), 7.0, np.float32),
                       pstate=np.full((len(snaps), PERFECT_STATE_DIM), 3.0,
                                      np.float32))

    def observe(self, snaps, kind):
        # ``v1``'s, so the policy still makes legal moves: what is under test is
        # what the format hands the *update*, not what it hands the actor.
        return FORMATS["v1"].observe(snaps, kind)

    def head_input(self, state, kind):
        return FORMATS["v1"].head_input(state, kind)


def test_a_format_is_the_only_thing_that_decides_the_stream(wave):
    """Nothing between the recorder and the update re-derives a state."""
    Marker.calls = 0
    critic = TINY_BUNDLE["critic"].build()
    critic2 = TINY_BUNDLE["critic2"].build()
    records, _, _ = tp.iteration_records(
        [wave], critic, critic2, torch.as_tensor(SEEDS, dtype=torch.int64),
        fmt=Marker())
    assert Marker.calls == 1, "the format runs once an iteration, not once a record"
    assert bool((records.obs == 7.0).all())
    assert bool((records.pstate == 3.0).all())
    # The hand the candidate features are regenerated from comes off the trace,
    # so it survives a format that puts no hand anywhere.
    assert records.hand.dtype == torch.bool
    assert int(records.hand.sum()) > 0


def test_the_python_path_takes_its_format_too():
    actor = env.PolicyActor(small_heads(), greedy=True, fmt=Marker())
    steps, _ = env.rollout(actor, SEEDS[:2])
    assert steps
    for step in steps:
        assert bool((step.istate == 7.0).all())
        assert bool((step.pstate == 3.0).all())


def test_an_unknown_format_is_refused():
    with pytest.raises(ValueError, match="unknown output format"):
        get_format("lstm")
    assert get_format(None) is FORMATS["v1"]
