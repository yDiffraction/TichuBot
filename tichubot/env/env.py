"""Self-play environment: whole Tichu rounds in, PPO trajectories out.

A round is driven by :func:`round_generator`, which is
``tichubot.eval.simulate.play_round`` turned inside out — instead of calling an
agent it ``yield``s a :class:`Decision` and receives the choice back.  That one
change is what buys the vectorisation: :func:`rollout` keeps *K* rounds in flight
and advances them in lockstep, so at each tick every round waiting on the same
kind of decision is answered by a single batched forward pass.  Sequentially the
policy would be called once per decision with a batch of one, which on this net
is almost entirely launch overhead.

Four decisions are learned, each by its own network, and one round is one
episode per seat::

    grand tichu  ->  schupf  ->  [tichu?, play]*  ->  terminal reward

The reward is the one the offline pipeline already uses
(``data/preprocess.py``): ``sign * (p02 - p13) / 800`` at the last decision of
the seat and zero everywhere else, with ``gamma=1`` because a step spans a
variable number of plies.  ``simulate.score`` folds the tichu and grand-tichu
bonuses in, which is what gives the two calling heads a gradient at all.

Two things are deliberately *not* decisions here:

* **Forced plays.**  When a seat has exactly one legal action the generator
  takes it without yielding.  Roughly two thirds of turns are forced (usually a
  bare pass); they carry no gradient and no entropy, so recording them would
  only pad every trajectory.
* **The Dragon give-away.**  It is not part of ``CanonicalAction`` by design —
  it is decided when the trick is awarded, not when the Dragon is played — so it
  stays on ``play_round``'s hardcoded "give it to the left opponent".

The critic sees all four hands (``get_perfect_information_state``), so
``A = r + V(s') - V(s)`` is not the imperfect-information advantage: the
baseline is conditioned on cards the actor cannot see.  That is the usual
asymmetric actor-critic trade (OpenAI Five, Suphx) — a large cut in variance for
some bias — and it is why the critic is never used as an actor.
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from tichubot.actions.encode import canonical_to_vector
from tichubot.actions.enumerate import enumerate_legal_actions
from tichubot.data.preprocess import pre_round_state, pre_round_tichu
from tichubot.env.formats import Ply, Snapshot, get_format
from tichubot.eval.simulate import STEP_CAP, score
from tichubot.game.cards import CARD_ORDER, CARD_TO_IDX, ORDER
from tichubot.game.engine import Tichu
from tichubot.game.state import get_state
from tichubot.rl.bc import segment_logsumexp, taken_offsets
from tichubot.rl.iql import seg_argmax
from tichubot.rl.models.schupfen import SCHUPF_FEATURE_IDX, schupf_choose, schupf_dist

KINDS = ("grand", "schupf", "tichu", "play")

# The scale data/preprocess.py records terminal rewards on; kept identical so a
# PPO critic and an IQL critic are talking about the same numbers.
REWARD_SCALE = 800.0


@dataclass
class Decision:
    """A point where a round is waiting to be told what a seat does."""

    kind: str                 # one of KINDS
    tichu: Tichu              # the game the decision is made on
    seat: int
    actions: list | None = None   # enumerate_legal_actions result; "play" only
    # The game the *critic* is encoded from, when that is not the one the head
    # reads: the grand tichu is decided on eight cards, but a perfect-information
    # baseline built from eight cards is neither perfect nor information.
    pstate_tichu: Tichu | None = None
    #: The round's ply history so far, when ``round_generator`` was given a
    #: ``log`` to keep one in — the *same list*, so it goes on growing behind
    #: this reference.  None when it was not.  A policy that searches needs it
    #: and cannot reconstruct it from ``tichu`` (the passes are not in there);
    #: see :class:`tichubot.mcts.agent.MctsActor`.
    log: list | None = None


@dataclass
class Step:
    """One recorded decision, with everything needed to rescore it later.

    The three encoded fields are **empty until the rounds are over**: what is
    kept during play is ``snap``, and :meth:`PolicyActor.encode` fills them from
    it through the run's output format — see :mod:`tichubot.env.formats`.
    """

    kind: str
    seat: int
    round: int
    cand: np.ndarray | None = None   # [T, ACTION_DIM] candidate features, "play" only
    taken: object = None             # candidate index / 0.0-1.0 call / 3 card indices
    logp: float = 0.0                # under the policy that acted — PPO's denominator
    #: The position the decision was made at, as the format reads it.  Dropped
    #: once it has been encoded, because it is the larger of the two.
    snap: object = None
    obs: np.ndarray = None        # the head's own input (245 / 146 / 245)
    pstate: np.ndarray = None     # [403] perfect-information state, for critic1
    #: [245] the seat's own imperfect state, for critic2.  The same array as
    #: ``obs`` for every kind but schupf, whose head reads 146 of these dims.
    istate: np.ndarray = None


# ----------------------------------------------------------------- the round

def round_generator(seed: int, stats: list[dict] | None = None,
                    log: list | None = None):
    """One round as a coroutine: yields :class:`Decision`, is sent the choice.

    Returns ``(tichu, finish_order)`` through ``StopIteration.value``.  This is
    ``simulate.play_round`` with the four ``agents[p].x(...)`` calls replaced by
    yields; ``tests/test_ppo.py`` pins the two against each other on shared
    seeds, because everything below is rules and every line of it is
    load-bearing.

    *stats* are four ``simulate._new_stats()`` dicts to tally the per-seat
    counters into, which is what lets ``simulate.duel`` run its rounds through
    this driver and still report its diagnostics table.  Left None — the PPO
    rollout path, which has no use for them — nothing is counted and the
    generator behaves exactly as it did before the hook existed.  Only the
    in-round counters are filled here; the announcement columns are read off the
    finished game by ``simulate._final_stats``.

    *log* is a list to append one :class:`~tichubot.env.formats.Ply` to per
    decision, which is the same hook in the same shape and with the same
    contract: left None, nothing is appended and this behaves exactly as it did
    before the hook existed.  What it records that the two recorders do not is
    the **forced** plays — the ones taken below without yielding — because how
    many moves a seat had is a function of the hand it held, so a replay under a
    hypothesised hand cannot tell which turns were choices and needs them all.
    The two steps the rules settle on their own (stepping over a finished seat,
    and the owner passing to collect) are left out and reconstructed by whoever
    replays it.
    """
    def note(kind: str, seat: int, action) -> None:
        if log is not None:
            log.append(Ply(kind, seat, action))

    deck = CARD_ORDER[:]
    random.Random(seed).shuffle(deck)
    hands = [deck[i * 14 : (i + 1) * 14] for i in range(4)]

    # The grand tichu is called on the first eight cards, on a throwaway game —
    # and nobody's calls are shown, so all four slots stay zero (simulate's
    # _deal_and_call_grand, which matches how preprocess recorded them).
    gt = pre_round_tichu([h[:8] for h in hands], [0, 0, 0, 0], [0, 0, 0, 0])
    # The critic gets the whole deal for the same decision; trick_owner is set to
    # the seat being asked for the same reason pre_round_state does it, since
    # nothing has been led and the feature would otherwise encode a seat id.
    full = pre_round_tichu(hands, [0, 0, 0, 0], [0, 0, 0, 0])
    grand = []
    for p in range(4):
        full.trick_owner = p
        called = yield Decision("grand", gt, p, pstate_tichu=full, log=log)
        grand.append(int(bool(called)))
        note("grand", p, bool(called))

    t = pre_round_tichu(hands, grand, [0, 0, 0, 0])

    # All four asked before any is applied, so every seat sees the same
    # pre-exchange hands — the position the schupf head was trained on.
    choices = []
    for p in range(4):
        given = yield Decision("schupf", t, p, log=log)
        choices.append(list(given))
        note("schupf", p, tuple(CARD_TO_IDX[c] for c in given))
    for p, given in enumerate(choices):
        assert len(given) == 3 and len(set(given)) == 3, \
            f"seat {p} schupfed {given}, which is not three distinct cards"
        assert set(given) <= set(t.cards[p]), \
            f"seat {p} schupfed {given}, which it does not all hold"
    t.schupfen(choices)

    # The Mahjong leads, and the exchange decides who holds it.
    t.turn = next(p for p in range(4) if "Ma" in t.cards[p])
    # pre_round_state left trick_owner pointing at whichever seat was encoded
    # last; nothing has been led, so put it back to what a fresh Tichu carries
    # into the first trick.
    t.trick_owner = 0

    finish_order: list[int] = []
    pending_dragon: int | None = None
    steps = 0

    def collect(player):
        # player_pass awards the whole trick once everyone still in has passed.
        nonlocal pending_dragon
        recipient = pending_dragon if pending_dragon is not None else t.trick_owner
        had_trick = bool(t.trick)
        t.player_pass(player, pending_dragon)
        if had_trick and not t.trick:
            if stats is not None:
                stats[recipient]["tricks"] += 1
            pending_dragon = None

    while len(finish_order) < 3 and steps < STEP_CAP:
        steps += 1
        player = t.turn

        if t.finish[player]:
            t.next_player(False, player)
            continue

        # A tichu may be announced at any turn the seat gets before it plays its
        # first card — including the forced pass below.  A grand tichu rules it
        # out.  Asked before the collect branch, exactly as play_round does.
        if (not t.grand_tichu_calls[player] and not t.tichu_calls[player]
                and not t.played_by[player]):
            announced = bool((yield Decision("tichu", t, player, log=log)))
            note("tichu", player, announced)
            if announced:
                t.call_tichu(player)

        # The trick is back with its owner: everyone else answered or passed, so
        # the owner passes to collect it.
        if t.trick and player == t.trick_owner:
            collect(player)
            continue

        actions = enumerate_legal_actions(t, player)
        if len(actions) == 1:
            # Forced move: no choice to make, so no decision to record.  Still
            # tallied, because it is a turn the policy never saw and that is
            # exactly what simulate's probe reports as ``forced_frac``.
            action = actions[0]
            if stats is not None:
                stats[player]["forced"] += 1
        else:
            action = yield Decision("play", t, player, actions, log=log)
        note("play", player, action)

        if action.combo_type == 0:
            if stats is not None:
                stats[player]["passes"] += 1
            collect(player)
            continue

        move = [CARD_ORDER[i] for i in action.cards]
        wish = ORDER[action.mahjong_wish] if action.mahjong_wish >= 0 else ""

        if stats is not None:
            s = stats[player]
            s["plays"] += 1
            s["combos"][action.combo_type] += 1
            s["bombs"] += action.combo_type in (7, 8)
            s["dog"] += move == ["Hu"]
            s["dragon"] += move == ["Dr"]
            s["phoenix"] += action.phoenix_role != 0
            s["wish"] += bool(wish)

        # The Dragon give-away is not part of the action, so the left opponent
        # takes it.  It only counts while the Dragon is still the top play.
        pending_dragon = (player + 1) % 4 if move == ["Dr"] else None

        t.play(player, move, wish)

        for seat in range(4):
            if t.finish[seat] and seat not in finish_order:
                finish_order.append(seat)
        if len(finish_order) == 2 and finish_order[0] % 2 == finish_order[1] % 2:
            break  # double victory: the round ends the moment both partners are out

    assert steps < STEP_CAP, f"round {seed} did not finish in {STEP_CAP} steps"
    t.done()
    return t, finish_order


# ------------------------------------------------------ per-head distributions
#
# Each returns (taken, logp, entropy) and does double duty: with *taken* left
# None it samples, which is what the rollout needs, and with *taken* given it
# rescores that same choice under the current weights, which is what the PPO
# ratio needs.  Keeping both directions in one function is what stops the two
# from drifting apart.

def play_dist(model, states, cand_feats, seg, counts, taken=None, greedy=False):
    """Softmax over each state's packed legal moves. *taken* indexes its block."""
    logits = model(states, cand_feats, seg)
    logp_all = logits - segment_logsumexp(logits, seg, counts.numel())[seg]
    if taken is None:
        if greedy:
            taken = seg_argmax(logits.detach(), seg, counts)
        else:
            # Gumbel-max: argmax(logit + Gumbel) is an exact categorical draw,
            # and it is the one form of sampling that works on the packed layout
            # unchanged.
            gumbel = -torch.empty_like(logits).exponential_().log()
            taken = seg_argmax(logits.detach() + gumbel, seg, counts)
    logp = logp_all[taken_offsets(counts, taken)]
    entropy = -logp_all.new_zeros(counts.numel()).index_add_(0, seg, logp_all.exp() * logp_all)
    return taken, logp, entropy


def binary_dist(model, states, taken=None, greedy=False):
    """Bernoulli over a caller head's single logit; serves tichu and grand alike.

    ``validate_args=False`` as everywhere else here -- see
    :meth:`~tichubot.env.tensor_env.HeadActor._binary` and ``schupf_dist``.
    The validation is an ``.all().item()`` over the logits, so leaving it on
    puts a host read in the middle of every minibatch of the tichu and grand
    updates, which on XLA is a graph cut for a check nothing can fail.
    """
    logits = model(states).squeeze(-1)
    dist = torch.distributions.Bernoulli(logits=logits, validate_args=False)
    if taken is None:
        taken = (logits > 0).to(logits.dtype) if greedy else dist.sample()
    return taken, dist.log_prob(taken), dist.entropy()


def schupf_head_dist(model, states, taken=None, greedy=False):
    """Three masked categoricals over the hand; see :func:`schupfen.schupf_dist`.

    The greedy pick is ``schupf_choose``'s own, so the three slots stay dependent
    — slot k still cannot take a card slots 0..k-1 already did — and scoring it
    is the same replay of the masks a rescore does.
    """
    logits = model(states)
    if taken is None and greedy:
        taken = schupf_choose(logits, states)
    return schupf_dist(logits, states, taken)


# -------------------------------------------------------------------- actors

@dataclass
class Heads:
    """The four networks one side plays a round with."""

    play: object       # ScorerStack
    tichu: object      # TichuCaller
    grand: object      # GrandTichuCaller
    schupf: object     # Schupfer

    def modules(self) -> dict:
        return {"play": self.play, "tichu": self.tichu,
                "grand": self.grand, "schupf": self.schupf}


def full_input(kind: str, tichu, seat: int) -> np.ndarray:
    """The whole 245-dim imperfect state behind *kind*'s decision.

    What :func:`head_input` gathers the schupf head's 146 dims out of, and what
    the imperfect-information critic reads whole — every dim of it comes from
    what the seat can see, so the wider view is still a legal baseline.

    Note the pre-round encodings go through ``pre_round_state``, which *mutates*
    ``trick_owner`` — harmless here (it is reset before the first trick) but it
    means the perfect-information state has to be taken afterwards, so both see
    the same game.
    """
    if kind in ("tichu", "play"):
        return get_state(tichu, seat)
    return pre_round_state(tichu, seat)


def head_input(kind: str, tichu, seat: int) -> np.ndarray:
    """The vector the head for *kind* reads, exactly as ``simulate`` feeds it."""
    state = full_input(kind, tichu, seat)
    return state[SCHUPF_FEATURE_IDX] if kind == "schupf" else state


def snapshot(kind: str, tichu, seat: int, pstate_tichu=None) -> Snapshot:
    """The position a decision is made at, copied out of the live game.

    Everything the engine mutates in place — the hands, the played areas, the
    two call rows — is copied; everything it rebinds instead (``schupfs``, the
    plays inside ``trick``) is shared, because a rebind cannot reach back.

    *pstate_tichu* is the game the critic is encoded from where that is not the
    one the head reads: the grand tichu is asked on eight cards, so the whole
    deal comes from there and ``view`` keeps the eight.

    ``trick_owner`` is neutralised here rather than by mutating the game, which
    is what ``pre_round_state`` does and what the caller then has to sequence
    around: nothing has been led before the exchange, so ``(seat - owner) % 4``
    would encode nothing but the distance to seat 0.
    """
    full = tichu if pstate_tichu is None else pstate_tichu
    pre_round = kind in ("grand", "schupf")
    return Snapshot(
        cards=[list(hand) for hand in full.cards],
        view=list(tichu.cards[seat]),
        played_by=[list(played) for played in full.played_by],
        schupfs=full.schupfs,
        grand_tichu_calls=list(full.grand_tichu_calls),
        tichu_calls=list(full.tichu_calls),
        wish=full.wish,
        # trick_top_rank never looks further back than the play under the top one.
        trick=list(full.trick[-2:]),
        trick_owner=seat if pre_round else full.trick_owner,
        seat=seat)


class PolicyActor:
    """Answers a batch of same-kind decisions with one forward pass per head.

    With *greedy* every sample becomes its argmax, which is the one setting under
    which this path and :class:`~tichubot.rl.ppo.tensor_env.HeadActor` can be
    compared decision by decision: two policies that sample cannot agree round by
    round — they do not even draw the same number of random variates, since one
    layout is packed and the other padded — and two that do not, must.

    What is recorded during a round is the *position*, not an encoding of it:
    :meth:`encode` turns the accumulated snapshots into whatever the run's
    output format is, once :func:`rollout` has played every round out.
    """

    def __init__(self, heads: Heads, device="cpu", record=True, greedy=False,
                 fmt=None):
        self.heads = heads
        self.device = device
        self.record = record
        self.greedy = greedy
        self.format = get_format(fmt)
        self.steps: list[Step] = []
        #: Where :meth:`encode` left off, so several waves may share one actor.
        self._encoded = 0

    def encode(self) -> None:
        """Fill in the recorded steps' arrays, for the rounds just played.

        The seam this whole module is built around: an episode is complete by
        the time this runs, so a format is free to read a decision's whole
        history and not only the position it was taken from.
        """
        pending = self.steps[self._encoded:]
        self._encoded = len(self.steps)
        if not pending:
            return
        enc = self.format.python([step.snap for step in pending])
        for i, step in enumerate(pending):
            step.istate = enc.state[i]
            step.obs = self.format.head_input(enc.state[i], step.kind)
            step.pstate = enc.pstate[i]
            # The snapshot is the larger of the two, and nothing reads it again.
            step.snap = None

    @torch.no_grad()
    def act(self, kind: str, decisions: list[Decision], rounds: list[int]) -> list:
        snaps = [snapshot(kind, d.tichu, d.seat, d.pstate_tichu) for d in decisions]
        obs = self.format.observe(snaps, kind)
        x = torch.from_numpy(obs).to(self.device)
        cand = None

        if kind == "play":
            cand = [np.stack([canonical_to_vector(a) for a in d.actions]) for d in decisions]
            counts = torch.tensor([len(c) for c in cand], device=self.device)
            seg = torch.repeat_interleave(
                torch.arange(len(cand), device=self.device), counts)
            flat = torch.from_numpy(np.concatenate(cand)).to(self.device)
            taken, logp, _ = play_dist(self.heads.play, x, flat, seg, counts,
                                       greedy=self.greedy)
            picked = taken.cpu().numpy()
            choices = [d.actions[int(i)] for d, i in zip(decisions, picked)]
        elif kind == "schupf":
            taken, logp, _ = schupf_head_dist(self.heads.schupf, x, greedy=self.greedy)
            picked = taken.cpu().numpy()
            choices = [[CARD_ORDER[int(i)] for i in row] for row in picked]
        else:
            head = self.heads.grand if kind == "grand" else self.heads.tichu
            taken, logp, _ = binary_dist(head, x, greedy=self.greedy)
            picked = taken.cpu().numpy()
            choices = [bool(v) for v in picked]

        if self.record:
            # Only the position, and only on the learner's side; a frozen
            # opponent's states never reach the critic.
            logp = logp.cpu().numpy()
            for k, d in enumerate(decisions):
                self.steps.append(Step(
                    kind=kind, seat=d.seat, round=rounds[k], snap=snaps[k],
                    cand=cand[k] if cand is not None else None,
                    taken=picked[k], logp=float(logp[k])))
        return choices


class BaselineActor:
    """A ``simulate.Agent`` (``rule``, ...) behind the same interface.

    One call per decision — these are Python rules, there is nothing to batch —
    and nothing recorded, which is the whole point of a frozen opponent.
    """

    def __init__(self, agent):
        self.agent = agent

    def act(self, kind: str, decisions: list[Decision], rounds: list[int]) -> list:
        fn = {"play": self.agent.play, "schupf": self.agent.schupf,
              "tichu": self.agent.tichu, "grand": self.agent.grand}[kind]
        return [fn(d.tichu, d.seat) for d in decisions]


# ------------------------------------------------------------ opponent pools
#
# A pool is an ordered list of frozen policies plus the share of deals each one
# plays.  Side 0 is always the learner and is not in it, so a member's index here
# is one less than the side index everything downstream groups its rows by.

#: Members that name something the run already holds rather than a file on disk.
#: ``snapshot`` is the rolling freeze ``--snapshot-every`` refreshes; ``start`` is
#: the weights the run began with, which ``train_ppo`` already keeps frozen as its
#: evaluation anchor.  Every other name is a checkpoint stem.
RESERVED_MEMBERS = ("snapshot", "start")


def parse_pool(spec: str) -> list[tuple[str, float]]:
    """``"snapshot:0.5,start:0.25,checkpoints/ppo_20:0.25"`` -> ``[(name, share)]``.

    The shares are normalised, so ``60,20,20`` says the same thing as
    ``0.6,0.2,0.2`` and neither has to add up to anything in particular.  An entry
    splits on its *last* colon, because a checkpoint stem may carry one of its own.

    An empty spec is an empty list, which is the no-pool path: everything below
    reads that as "behave exactly as this did before pools existed".
    """
    if not spec or not spec.strip():
        return []
    members: list[tuple[str, float]] = []
    seen: set[str] = set()
    for entry in spec.split(","):
        entry = entry.strip()
        if not entry:
            continue
        name, sep, share = entry.rpartition(":")
        if not sep:
            raise ValueError(
                f"--opponent-pool entry {entry!r} carries no weight; write it as "
                f"'{entry}:0.5'")
        name = name.strip()
        if not name:
            raise ValueError(f"--opponent-pool entry {entry!r} names no opponent")
        try:
            weight = float(share)
        except ValueError:
            raise ValueError(
                f"--opponent-pool entry {entry!r} has weight {share!r}, which is "
                "not a number") from None
        if weight <= 0:
            raise ValueError(
                f"--opponent-pool entry {entry!r} has weight {weight}; a member "
                "that plays no rounds belongs out of the pool, not in it at zero")
        if name in seen:
            raise ValueError(f"--opponent-pool names {name!r} twice")
        seen.add(name)
        members.append((name, weight))
    if not members:
        raise ValueError(f"--opponent-pool {spec!r} names no members")
    total = sum(weight for _, weight in members)
    return [(name, weight / total) for name, weight in members]


def quotas(n: int, shares) -> list[int]:
    """*n* split by *shares*, largest remainders rounded up.  Sums to *n* exactly.

    Deterministic counts rather than *n* independent draws.  The share a run is
    given is then the share it plays — every iteration, not in the limit — and at
    a few hundred deals a member that is a difference of several points.
    """
    shares = list(shares)
    if n <= 0 or not shares:
        return [0] * len(shares)
    exact = [n * share for share in shares]
    out = [int(x) for x in exact]
    # Whoever the floor cut by the most takes the leftovers, one each.
    order = sorted(range(len(shares)),
                   key=lambda g: (exact[g] - out[g], shares[g]), reverse=True)
    for g in order[: n - sum(out)]:
        out[g] += 1
    return out


def assign_opponents(n_deals: int, shares, rng) -> list[int]:
    """One pool index per deal, in the requested proportions, shuffled.

    Shuffled because the deals reach the environment in order and are cut into
    waves by ``--parallel``: an unshuffled block assignment would hand the first
    wave one member and the last another, and the per-batch split this exists for
    would hold only across the whole iteration.
    """
    out: list[int] = []
    for member, count in enumerate(quotas(n_deals, shares)):
        out += [member] * count
    rng.shuffle(out)
    return out


# ------------------------------------------------------------- the lockstep

def rollout(learner, seeds, opponent=None, opponent_seats=(1, 3), round_offset=0,
            opponents=None, assign=None):
    """Play every seed to the end, all rounds advancing together.

    *learner* and *opponent* are actors; without an *opponent* the learner sits
    in all four seats, which is the default self-play and yields four episodes
    per round instead of two.

    *opponents* is the pool spelling of the same argument — several frozen actors,
    with *assign* naming one of them per seed — and ``opponent=x`` is the
    one-member case every caller but the pool still writes.  A round's opponent is
    settled before the deal is played and does not move, so all this costs is a
    wider key on the grouping the loop already does.

    Returns ``(steps, outcomes)`` — the learner's recorded decisions in temporal
    order per seat, and ``{round index: (tichu, finish_order)}``.  *round_offset*
    numbers those rounds, so several waves can share one actor and still key
    their episodes apart.
    """
    if opponents is None:
        opponents = [] if opponent is None else [opponent]
    if assign is None:
        assign = [0] * len(seeds)
    elif len(assign) != len(seeds):
        raise ValueError(f"assign has {len(assign)} entries for {len(seeds)} rounds")
    opp_seats = set(opponent_seats) if opponents else set()
    # Indexed by side, learner first — the order the tensor driver groups in too.
    sides = [learner, *opponents]
    gens = [round_generator(s) for s in seeds]
    # Every round opens with a grand-tichu decision, so none of these can finish.
    pending = [next(g) for g in gens]
    alive = list(range(len(gens)))
    outcomes: dict[int, tuple] = {}

    while alive:
        # One group per (decision kind, side) — a handful in total, and each is
        # answered by a single batched forward.  Which side owns a row is the
        # round's own pool member when an opponent seat is to move and the learner
        # otherwise; with no pool every round names member 0, and this is the two
        # groups it always was.
        groups: dict[tuple, list[int]] = defaultdict(list)
        for i in alive:
            theirs = pending[i].seat in opp_seats
            groups[(pending[i].kind, assign[i] + 1 if theirs else 0)].append(i)

        choices: dict[int, object] = {}
        for (kind, side), idxs in groups.items():
            answers = sides[side].act(kind, [pending[i] for i in idxs],
                                      [round_offset + i for i in idxs])
            choices.update(zip(idxs, answers))

        still = []
        for i in alive:
            try:
                pending[i] = gens[i].send(choices[i])
                still.append(i)
            except StopIteration as stop:
                outcomes[round_offset + i] = stop.value
        alive = still

    # Every round here is over, so this is where the recorded positions become
    # whatever the output format makes of them.  An episode never straddles two
    # calls, which is what lets a format that reads a decision's history work
    # wave by wave.  Not every actor records — a rule opponent has nothing to
    # encode — so the hook is asked for rather than assumed.
    encode = getattr(learner, "encode", None)
    if encode is not None:
        encode()

    return learner.steps, outcomes


# --------------------------------------------------------- reward, advantage

def terminal_rewards(outcomes: dict) -> dict:
    """``{(round, seat): reward}`` on ``data/preprocess.py``'s scale."""
    rewards = {}
    for r, (tichu, finish_order) in outcomes.items():
        p02, p13 = score(tichu, finish_order)
        for seat in range(4):
            sign = 1.0 if seat % 2 == 0 else -1.0
            rewards[(r, seat)] = sign * float(p02 - p13) / REWARD_SCALE
    return rewards


def replay_baseline(seeds, outcomes: dict) -> dict:
    """``{(round, seat): b}``: the mean outcome of a deal's *other* replays.

    With ``--replays K`` the same seed is played K times in one iteration, and
    since the weights do not move during collection those K rounds are draws
    from the same policy on the same cards.  Their leave-one-out mean is an
    unbiased estimate of what the deal is worth, and subtracting it is a control
    variate: it cannot bias the gradient, because a round's own return is the
    one excluded from its baseline.

    What it removes is *deal* luck, which is about a fifth of the outcome
    variance here.  The rest is which moves the four seats happened to sample,
    and no baseline conditioned on the start of the round can touch that — the
    replays differ from each other by exactly that noise.  So this is a real but
    bounded win, and it is not a substitute for collecting more rounds.

    Deals played once get no entry, which makes ``--replays 1`` a no-op.
    """
    rewards = terminal_rewards(outcomes)
    by_deal: dict[int, list[int]] = defaultdict(list)
    for r in outcomes:
        by_deal[seeds[r]].append(r)

    baseline: dict[tuple, float] = {}
    for rounds in by_deal.values():
        if len(rounds) < 2:
            continue
        for seat in range(4):
            total = sum(rewards[(r, seat)] for r in rounds)
            for r in rounds:
                baseline[(r, seat)] = (total - rewards[(r, seat)]) / (len(rounds) - 1)
    return baseline


def monte_carlo(steps, outcomes, baseline=None) -> np.ndarray:
    """``[N]``: each step's own seat-episode terminal return, replay-centred.

    The anchor ``--critic2-blend`` mixes into the imperfect critic's target, and
    what :func:`explained_variance` measures a critic against.
    """
    rewards = terminal_rewards(outcomes)
    base = baseline or {}
    return np.array([rewards[(s.round, s.seat)] - base.get((s.round, s.seat), 0.0)
                     for s in steps], dtype=np.float32)


def explained_variance(values, steps, outcomes, baseline=None) -> float:
    """``1 - Var(R - V) / Var(R)`` against the Monte-Carlo return.

    Not against the lambda-return the critic helped build, which is what a raw
    value loss reports and which says nothing: a critic that has learned only
    the mean can drive its own bootstrapped target's MSE down while explaining
    none of the actual outcome.  This is the number that says whether the
    baseline is doing anything, so it belongs in the per-iteration log.
    """
    if len(steps) == 0:
        return float("nan")
    mc = monte_carlo(steps, outcomes, baseline)
    var = float(np.var(mc))
    return float("nan") if var == 0.0 else float(1.0 - np.var(mc - values) / var)


@torch.no_grad()
def state_values(critic, steps, device="cpu", batch=4096,
                 field="pstate") -> np.ndarray:
    """V of every recorded step.  *field* is ``pstate`` for the perfect critic and
    ``istate`` for the imperfect one."""
    if not steps:
        return np.zeros(0, dtype=np.float32)
    out = []
    for start in range(0, len(steps), batch):
        chunk = np.stack([getattr(s, field) for s in steps[start : start + batch]])
        out.append(critic(torch.from_numpy(chunk).to(device)).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def advantages(steps, outcomes, values, gamma=1.0, lam=0.95, baseline=None):
    """GAE down each seat's own decision sequence -> ``(adv, returns)``.

    The reward is terminal-only, so every ``delta`` but the last is
    ``gamma*V(s') - V(s)``; at the last one ``V`` of the terminal state is 0 by
    definition rather than by a query.  ``gamma`` is 1 because a step here spans
    a variable number of plies — forced moves are not recorded — so discounting
    by step count would penalise seats for the shape of the trick, not for play.

    *lam* is the knob that decides how much of the terminal reward reaches a
    given decision.  At 0.95 with a dozen decisions to a seat-episode the
    effective horizon is longer than the episode, which makes the advantage very
    nearly the raw Monte-Carlo return — and that return is mostly other seats'
    sampling.  Lowering it leans on the critic instead: more bias, far less
    variance, and here the variance is what was stopping the run.

    *baseline*, from :func:`replay_baseline`, is subtracted from the terminal
    reward before any of this, so both the advantage and the value target it
    produces are centred on the same number.
    """
    rewards = terminal_rewards(outcomes)
    base = baseline or {}
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, s in enumerate(steps):
        groups[(s.round, s.seat)].append(i)

    adv = np.zeros(len(steps), dtype=np.float32)
    ret = np.zeros(len(steps), dtype=np.float32)
    for key, idxs in groups.items():
        gae, next_v = 0.0, 0.0
        terminal = rewards[key] - base.get(key, 0.0)
        for k in reversed(range(len(idxs))):
            i = idxs[k]
            reward = terminal if k == len(idxs) - 1 else 0.0
            delta = reward + gamma * next_v - values[i]
            gae = delta + gamma * lam * gae
            adv[i] = gae
            ret[i] = gae + values[i]
            next_v = values[i]
    return adv, ret
