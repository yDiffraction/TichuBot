"""The search as a ``simulate.Agent``, so it can be dueled like any policy.

A play policy in this repo is ``(Tichu, seat) -> CanonicalAction``, and that
signature is the whole problem: a search needs the round's **ply history** --
who passed, who announced, who was forced -- and a ``Tichu`` does not carry
one.  ``played_by`` says what left each hand, never in what order and never
that a seat passed.  So the actor here reads ``Decision.log``, the list
``round_generator`` fills when it is given one, which means it works through
:func:`~tichubot.eval.simulate.duel` (whose driver is that generator) and not
through :func:`~tichubot.eval.simulate.play_round` (which has no generator and
no log).  Asking for it is one flag: ``wants_log``.

One decision is one whole pipeline -- sample deals, weigh them against the log,
search the survivors -- so this is **seconds per move**, not milliseconds.  Two
things follow.  The defaults below are sized for a handful of deals rather than
for an evaluation run, and the search does not run at every turn:
``unseen_below`` holds it back until the hidden pool is small enough to be
worth a belief, and :meth:`MctsActor.summary` reports ``active_frac``, the
share of turns it did run at.  See :class:`SearchConfig`.

    from tichubot.eval.simulate import duel, report, resolve_actor
    from tichubot.mcts.agent import SearchConfig, load_heads, mcts_agent

    heads = load_heads("ppo", "xpu")
    a = mcts_agent(heads, SearchConfig(keep=8, simulations=64))
    print(report(duel(a, resolve_actor("ppo")[0], n_games=2, parallel=4)))

or from ``simulate.yaml``, where a side spelled ``mcts:<run>`` builds exactly
that -- see :func:`~tichubot.eval.simulate.resolve_actor`.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass

import numpy as np
import torch

from tichubot import checkpoints
from tichubot.actions.encode import canonical_to_vector
from tichubot.actions.enumerate import enumerate_legal_actions
from tichubot.env.env import Heads
from tichubot.env.tensor_env import HeadActor, TensorDriver, _seg_argmax
from tichubot.eval.simulate import (
    Agent,
    model_caller,
    model_schupfer,
)
from tichubot.game.state import get_state
from tichubot.mcts.belief import action_key, believe, heads_device
from tichubot.mcts.log import observe, unseen_count
from tichubot.mcts.search import C_PUCT, Result, Search
from tichubot.rl.bc import segment_logsumexp
from tichubot.rl.models.model_type import DEFAULT_BUNDLE, bundle

__all__ = ["SearchConfig", "MctsActor", "mcts_agent", "load_heads",
           "load_critic", "KINDS"]

KINDS = ("play", "tichu", "grand", "schupf")


@dataclass(frozen=True)
class SearchConfig:
    """What one decision's search costs, and how it is spent.

    The defaults are a *duel* budget, not the search's own:
    ``tichubot.mcts.run``'s (2048 / 128 / 256) are what the thing is meant to
    be run at, and are minutes a move -- over a match, days.

    There is a floor below which this is not worth running at all.  A Tichu
    turn offers something like ten candidates and the trained prior puts ~0.8
    on its favourite, so a PUCT root with sixteen visits spends nearly all of
    them confirming it: measured over 33 decisions of ``ppo_r5_3600``, sixteen
    simulations changed the move **zero** times.  ``simulations`` wants to be
    an order of magnitude past the candidate count before the search is
    deciding anything, which is what the default below is set to --
    ``changed_frac`` in :meth:`MctsActor.summary` is how to tell.
    """

    #: Search only while **fewer than this many** cards are unseen -- take
    #: the policy's move at every turn before that.  Two reasons to gate, and
    #: they point the same way.  The cost is flat in the position but the
    #: value is not: a full 42-card pool is a belief over more deals than any
    #: sample covers and playouts a dozen tricks deep, where the search is
    #: averaging noise; by the endgame the pool is small enough that the
    #: hypotheses are nearly the position and the playouts are short.  And the
    #: turns are not equally worth deciding -- the round is won or lost on who
    #: gets out, which is settled late.  56 searches every turn, 0 never.
    unseen_below: int = 24
    #: And only while the policy is **unsure**: search when the play head's
    #: softmax over the legal moves puts less than this on its favourite.  A
    #: decided prior is one a PUCT root spends its visits confirming, so the
    #: turns worth the seconds are the close ones.  1.0 searches whenever
    #: ``unseen_below`` lets it through, 0.0 never.
    top_prob_below: float = 1.0
    #: Deals drawn from the observation before any are weighed.
    samples: int = 512
    #: How many of them the search runs on: one tree each.
    keep: int = 16
    #: Simulations per hypothesis.
    simulations: int = 128
    #: How many of those share one batched wave.  A wave costs its ticks
    #: whatever its width, so this is nearly free throughput -- see
    #: :class:`~tichubot.mcts.search.Search`.
    sims_per_wave: int = 32
    #: How many new nodes one simulation may add before it drops out of the
    #: tree and plays the rest of the round under the bare policy.  0 is no
    #: limit, which means a simulation descends to the end of the round -- see
    #: :class:`~tichubot.mcts.search.Search`.
    expansions_per_sim: int = 0
    #: Plies a simulation has to have descended before the perfect-information
    #: critic is allowed to cut it short and be backed up in place of a
    #: played-out score.  0 is the whole feature off, and nothing below is read;
    #: anything else has to be at least 1, since depth 0 is the root.  See
    #: :class:`~tichubot.mcts.search.Search`.
    truncate_min_steps: int = 0
    #: And how far the critic's value at the leaf has to have moved from its
    #: value at that hypothesis' own root before the cut is taken -- on
    #: ``terminal_rewards``' scale, so 0.05 is forty points of swing.  A leaf
    #: the critic scores like the root has said nothing, and playing on is the
    #: only way to learn anything there.  0.0 makes the cut a flat depth limit.
    truncate_min_deviation: float = 0.0
    #: Which run the critic is loaded from.  Empty is the run the heads came
    #: from, which is the one saved beside them.
    critic_run: str = ""
    c_puct: float = C_PUCT
    #: Playouts sample from the policy by default, which is what makes several
    #: simulations of one leaf worth more than one.
    greedy_playout: bool = False
    virtual_loss: float = 1.0
    seed: int = 0
    #: Print a line to stderr every this many searches; 0 is silent.  A match
    #: with a searching side otherwise looks hung for minutes at a time.
    progress: int = 0


def load_heads(spec: str, device, model: str = DEFAULT_BUNDLE) -> Heads:
    """The four heads of a saved run, or untrained ones when it is not on disk.

    :func:`~tichubot.checkpoints.load_head` warns and carries on with random
    weights for a path that is missing, which is what lets this run at all in a
    fresh clone -- the checkpoint folder is gitignored.
    """
    shapes = bundle(model)
    run = checkpoints.resolve_run(spec) or spec
    base = checkpoints.checkpoint_dir()
    return Heads(**{
        kind: checkpoints.load_head(shapes[kind].build,
                                    str(base / f"{run}_{kind}.pt"),
                                    device=device).eval()
        for kind in KINDS})


def load_critic(spec: str, device, model: str = DEFAULT_BUNDLE):
    """The run's perfect-information critic, the one saved beside its heads.

    Same strictness as :func:`load_heads`: a missing file warns and comes back
    untrained, which keeps a fresh clone able to run the harness -- though a
    truncating search over an untrained critic is measuring noise, so a run that
    means it should check the warning did not fire.
    """
    run = checkpoints.resolve_run(spec) or spec
    base = checkpoints.checkpoint_dir()
    return checkpoints.load_head(bundle(model)["critic"].build,
                                 str(base / f"{run}_critic.pt"),
                                 device=device).eval()


class MctsActor:
    """A play policy that searches, drop-in wherever a batched actor goes.

    ``duel`` finds :meth:`batch` through ``_policy_batch`` and hands it whole
    groups of decisions; they are answered one at a time, because two searches
    have different root positions and share nothing but the heads.  Widening
    happens *inside* one search instead (``sims_per_wave``), which is the only
    place it is nearly free.
    """

    #: Read by ``simulate._side_policies``: keep the round's ply history.
    wants_log = True

    def __init__(self, heads: Heads, config: SearchConfig | None = None,
                 device=None, critic=None):
        self.heads = heads
        self.config = config or SearchConfig()
        #: The perfect-information critic the search truncates with, or None.
        self.critic = critic
        self.device = heads_device(heads, device)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(self.config.seed)
        self.asked = 0
        self.searches = 0
        self.confident = 0
        self.fallbacks = 0
        self.changed = 0
        self.simulations = 0
        self.truncated = 0.0
        self.seconds = 0.0
        #: Built at the first search and kept; see :meth:`search`.
        self.driver: TensorDriver | None = None

    # ------------------------------------------------------------- decisions

    def __call__(self, tichu, seat: int):
        raise TypeError(
            "MctsActor needs the round's ply history and so only works "
            "through a driver that keeps one: simulate.duel does, "
            "simulate.play_round does not.  Use duel(), or call decide() on a "
            "Decision that carries a log.")

    def batch(self, decisions: list) -> list:
        """A whole group of decisions, gated in one forward and then searched.

        ``duel`` hands this up to ``parallel`` decisions at a time.  The
        *searches* among them are still answered one at a time -- two searches
        have different root positions and share nothing but the heads, and the
        widening that is nearly free happens inside one search instead
        (``sims_per_wave``).  What is answered together is everything *before*
        a search: the policy's own move and how sure it is, which both gates
        read and which most turns are answered by outright.  That used to be a
        single-state forward pass per decision, and at the gate settings that
        make a searching side affordable at all it was most of what the actor
        cost.
        """
        return self._answer(decisions, [_offered(d) for d in decisions])

    def decide(self, decision):
        """One decision, searched -- or taken outright when there is no choice."""
        return self._answer([decision], [_offered(decision)])[0]

    def _answer(self, decisions: list, offered: list) -> list:
        out: list = [None] * len(decisions)
        ask = []
        for i, actions in enumerate(offered):
            if len(actions) == 1:
                out[i] = actions[0]
            else:
                ask.append(i)
        if not ask:
            return out
        self.asked += len(ask)

        picks, tops = self._policy_batch([decisions[i] for i in ask],
                                         [offered[i] for i in ask])
        for at, i in enumerate(ask):
            decision, actions, pick = decisions[i], offered[i], picks[at]
            if unseen_count(decision.tichu,
                            decision.seat) >= self.config.unseen_below:
                out[i] = pick
            elif tops[at] >= self.config.top_prob_below:
                # The policy's move is wanted either way -- as the answer when
                # it is sure enough, as the fallback when the belief comes back
                # empty, and as the baseline ``changed`` counts against.
                self.confident += 1
                out[i] = pick
            else:
                out[i] = self._searched(decision, actions, pick)
        return out

    def _searched(self, decision, actions, policy_pick):
        """One decision the gates let through, and what it cost."""
        if decision.log is None:
            raise ValueError(
                "this decision carries no ply history; round_generator was "
                "not given a log to keep one in")

        start = time.time()
        result = self.search(decision)
        self.seconds += time.time() - start
        self.searches += 1

        if result is None:
            self.fallbacks += 1
            picked = policy_pick
        else:
            self.simulations += result.simulations
            self.truncated += result.truncated
            picked = _match(result.actions[0].action, actions)
            favourite = max(result.actions, key=lambda a: a.prior).action
            self.changed += picked is not _match(favourite, actions)
        self._report()
        return picked

    @torch.no_grad()
    def _policy_batch(self, decisions: list, offered: list) -> tuple:
        """Every decision's greedy move and the softmax weight on it, packed.

        Scored over the rounds' own actions rather than through ``model_actor``,
        which enumerates for itself and so hands back an equal action and not
        one of these -- and because the gate needs the distribution and not just
        its argmax.  The packing is ``model_actor``'s batched path: one state
        per decision, the candidate blocks end to end, ``seg`` saying which
        block is whose.  No probe: the search's own forwards would flood it.
        """
        counts = torch.tensor([len(a) for a in offered], device=self.device)
        state = torch.from_numpy(
            np.stack([get_state(d.tichu, d.seat) for d in decisions])
        ).to(self.device)
        cand = torch.from_numpy(np.concatenate([
            np.stack([canonical_to_vector(a) for a in actions])
            for actions in offered])).to(self.device)
        seg = torch.repeat_interleave(
            torch.arange(len(offered), device=self.device), counts)
        logits = self.heads.play(state, cand, seg)
        blocks = len(offered)
        # ``_seg_argmax`` breaks ties toward the first candidate just as
        # ``argmax`` does, which is what keeps this picking the same move a
        # single-decision score would and not merely an equal-scoring one.
        taken = _seg_argmax(logits, seg, counts)
        best = logits.new_full((blocks,), float("-inf")).scatter_reduce_(
            0, seg, logits, reduce="amax")
        host = torch.cat([taken.to(torch.float32),
                          (best - segment_logsumexp(logits, seg, blocks)).exp()
                          ]).cpu().numpy()
        return ([actions[int(i)] for actions, i in zip(offered, host[:blocks])],
                [float(p) for p in host[blocks:]])

    def search(self, decision) -> Result | None:
        """The belief and the trees for one decision; None if nothing survived.

        An empty belief is not a bug: every drawn deal can be ruled out by the
        replay -- an outstanding Mahjong wish does most of it -- and drawing
        more is the only fix.  The caller falls back to the policy, and counts
        it, rather than spending a second draw mid-match.
        """
        cfg = self.config
        obs = observe(decision.tichu, decision.seat, decision.log)
        belief = believe(obs, self.heads, n_samples=cfg.samples,
                         n_keep=cfg.keep, generator=self.generator,
                         device=self.device)
        if len(belief) == 0:
            return None
        if self.driver is None:
            # Kept across decisions so that its arena is: ``run_from`` plays
            # every wave of every search at the same width, and a fresh state
            # and a [width, MAX_CANDIDATES] carry per wave is churn and nothing
            # else.  The actor it is built with is replaced by each search's own.
            self.driver = TensorDriver(HeadActor(self.heads),
                                       device=self.device, record=False)
        engine = Search(obs, belief, self.heads, c_puct=cfg.c_puct,
                        greedy_playout=cfg.greedy_playout,
                        virtual_loss=cfg.virtual_loss,
                        expansions_per_sim=cfg.expansions_per_sim,
                        critic=self.critic,
                        truncate_min_steps=cfg.truncate_min_steps,
                        truncate_min_deviation=cfg.truncate_min_deviation,
                        sims_per_wave=min(cfg.sims_per_wave, cfg.simulations),
                        driver=self.driver)
        return engine.run(-(-cfg.simulations // engine.sims_per_wave))

    # ------------------------------------------------------------- reporting

    def _report(self) -> None:
        every = self.config.progress
        if every and self.searches % every == 0:
            print(f"[mcts] {self.searches}/{self.asked} turns searched, "
                  f"{self.seconds:.0f}s ({self.seconds / self.searches:.1f}s "
                  f"each), {self.changed} moves changed, "
                  f"{self.fallbacks} fallbacks", file=sys.stderr, flush=True)

    def summary(self) -> dict:
        """What the searching cost, and what it bought."""
        n = max(self.searches, 1)
        return {
            "turns": self.asked,
            "searches": self.searches,
            # The gate, as one number: what share of the turns the actor was
            # asked about it actually searched (see SearchConfig.unseen_below).
            "active_frac": self.searches / max(self.asked, 1),
            # Turns the pool was small enough but the policy was already
            # decided (see SearchConfig.top_prob_below).
            "confident_frac": self.confident / max(self.asked, 1),
            "seconds": self.seconds,
            "seconds_per_search": self.seconds / n,
            "simulations": self.simulations,
            # Of those, the share the critic cut short rather than played out
            # (see SearchConfig.truncate_min_steps).  0 with the feature off.
            "truncated_frac": self.truncated / n,
            # How often the search landed somewhere the bare policy would not
            # have: the whole point of it, as one number.
            "changed_frac": self.changed / n,
            "fallback_frac": self.fallbacks / n,
        }


def _offered(decision):
    """The decision's legal moves, enumerated only if the driver did not."""
    if decision.actions is not None:
        return decision.actions
    return enumerate_legal_actions(decision.tichu, decision.seat)


def _match(wanted, actions):
    """The caller's own legal action equal to *wanted*.

    The search decodes its moves off the tensor move table and the round driver
    enumerates them in Python, so the two name the same move with different
    card *copies* -- a pair of Kings is a pair of Kings whichever two the
    template took.  :func:`~tichubot.mcts.belief.action_key` is the
    equivalence the belief already matches plies on, so it is the one used
    here, and handing the engine back one of its own actions keeps every
    downstream assert about "an action it offered" true.
    """
    key = action_key(wanted)
    for action in actions:
        if action_key(action) == key:
            return action
    raise RuntimeError(
        f"the search returned a move the round does not offer: {wanted}")


def mcts_agent(heads: Heads, config: SearchConfig | None = None,
               device=None, critic=None) -> Agent:
    """A whole side: the search for plays, *heads* for the other three."""
    return Agent(
        play=MctsActor(heads, config, device, critic),
        schupf=model_schupfer(heads.schupf),
        tichu=model_caller(heads.tichu),
        grand=model_caller(heads.grand, pre_round=True))
