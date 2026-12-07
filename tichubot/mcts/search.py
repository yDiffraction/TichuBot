"""Determinized PUCT over the hypotheses the belief kept.

Perfect-information Monte Carlo, in the form the literature calls *ensemble
PIMC*: each hypothesis is a whole deal, so inside it the game is perfect
information and an ordinary tree search applies; what is imperfect about Tichu
is handled by running one tree per hypothesis and merging their roots under the
belief's weights.  All four seats are decision nodes, each maximising its own
team, which is the right assumption in a game where the partner is a policy and
not an adversary.

The shape of it is the point: **one iteration is one wave**.  Every tree takes
one step of selection per tick of the same
:class:`~tichubot.env.tensor_env.TensorDriver` wave, and a row that has left
its tree just keeps playing under the policy until the round is over.  So
descent and playout are the same loop, and "play each hypothesis out to the
end" is not something this module implements -- it is what the driver already
does once the chooser stops interfering.

That works because the driver has a seam for it.  ``chooser=`` replaces the one
line of the PLAY micro-step that asks the actor which candidate to take;
everything else -- the enumeration, the encoders, the move table, the other
three heads, the whole tick order -- is the environment the policy was trained
in, unchanged.  The alternative would have been a second copy of the round
driver here, and the repo already says what it thinks of those: two
implementations are worth having when they are *compared*, and a third nobody
compares is just a place for the rules to drift.

What a node is
--------------
Edge statistics, as in AlphaZero: per candidate a visit count, a value sum and
a policy prior, with the value always stored from team ``(0, 2)``'s point of
view so a seat reads ``+Q`` or ``-Q`` off it by its own parity and nothing has
to be negated on the way up.  A node is expanded the first time a row arrives
at it -- that is where the priors come from, since the candidate list is not
known until the driver has enumerated it.

What a node is *not* is the whole position.  It is the path of plays that led
there inside one determinization; the tichu announcements the heads make along
the way are not part of its identity, so two simulations that arrive with
different announcements behind them share its statistics.  Deliberate, and the
usual PIMC simplification: an announcement changes the score and so the values
that come back, which is what the search averages over rather than something it
has to branch on.

Where the time goes
-------------------
Three things, and none of them is arithmetic.

**Expanding does not end the descent.**  A simulation that reaches a new node
gives it its priors and then *takes an edge out of it*, so one wave grows a
whole path rather than one level.  It used to stop there and play the rest of
the round under the bare policy, which at any sane budget left the tree one
level deep and PUCT with nothing to decide.  The cost is that every row is
in-tree at every tick, which is why the statistics below are arrays and not
objects.  ``expansions_per_sim`` puts the old shape back.

**The tree is flat arrays, not objects.**  One block of candidate slots per
node, so a tick's PUCT is a handful of segmented numpy reductions over the
blocks the rows are standing in -- not a Python loop per row and per candidate,
which at a few hundred rows and a few hundred ticks a wave was over a million
interpreter iterations.  Rows that share a node still select *one after the
other*, so the virtual loss separates them exactly as the loop did; they are
grouped by multiplicity and it is the groups that iterate, which is one pass
when no two rows agree and a handful when they do.

**A row that needs nothing from the network is not sent through it.**  Of the
rows at PLAY in a tick, only two kinds need logits: one representative per
*new* node, for its priors, and a row that has left the tree, to sample with.
A row at an already-expanded node reads the priors it stored, and a forced turn
has one candidate and so a prior of 1.  What is left is a gather over the packed
candidate block and a subset forward, and the whole tick is two device-to-host
reads -- the sizes, then the frontier -- against the eight it used to make.

Stopping early
--------------
A simulation does not have to reach the end of the round to be worth backing
up.  Given a **perfect-information critic** -- the PPO one, which reads the
whole deal and so is exactly the right network to ask inside a determinization,
where the deal is known -- a simulation standing at a leaf can be scored there
instead of played out.  ``truncate_min_steps`` and ``truncate_min_deviation``
are the two conditions, and both have to hold: the simulation has descended at
least that many plies, *and* the critic's value at the leaf has moved at least
that far from its value at this hypothesis' own root.  The second is what keeps
the cut from being a flat depth limit -- a leaf the critic still scores like the
root has told the search nothing, so it keeps playing.

The cut costs one critic forward and one host read a tick, and buys two things.
The backed-up value is the critic's rather than one noisy playout's, and a wave
in which *every* row has been cut is a wave with nothing left to play: it ends
where it stands, through ``TensorDriver.halt``.  Rows that drop out of the tree
under ``expansions_per_sim`` are playing for a real score and so hold the wave
open, which is why the two knobs pull against each other.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from tichubot.actions.canonical import CanonicalAction
from tichubot.actions.tensor_moves import decode_round, get_device_table
from tichubot.env.env import REWARD_SCALE
from tichubot.env.tensor_env import (
    HeadActor,
    PlayContext,
    TensorDriver,
    _seg_argmax,
)
from tichubot.game.tensor_state import encode_perfect_state
from tichubot.mcts.belief import Belief, believe, heads_device
from tichubot.mcts.log import Observation
from tichubot.rl.bc import segment_logsumexp

__all__ = ["Tree", "NodeView", "RootAction", "Result", "Search", "search",
           "C_PUCT"]

#: Exploration weight.  AlphaZero's 1.25 is tuned against a trained prior over a
#: few hundred moves; a Tichu decision offers a handful of candidates and the
#: playouts are noisy, so the default leans a little further toward exploring.
C_PUCT = 1.5

#: Edges one node may have, for the int key that packs ``(node, edge)``.
#: :data:`~tichubot.actions.tensor_moves.MAX_CANDIDATES` is 1544.
_EDGE_BITS = 12


def _grow(column: np.ndarray, cap: int, fill=0) -> np.ndarray:
    """*column* in a longer array, the tail filled rather than repeated.

    ``np.resize`` tiles what it is given, which for a visit count would be a
    silent fabrication; this is the reason it is not used.
    """
    out = np.full(cap, fill, dtype=column.dtype)
    out[: column.shape[0]] = column
    return out


# ------------------------------------------------------------------- the tree

class NodeView:
    """One node's slice of a :class:`Tree`, under the names a node once had.

    Views, not copies, so writing through ``n`` or ``w`` writes the tree.  This
    exists for tests and for reading a tree at a prompt; the search never builds
    one, because building one per row per tick is the cost the arrays are for.
    """

    __slots__ = ("tree", "id")

    def __init__(self, tree: "Tree", node: int):
        self.tree, self.id = tree, int(node)

    def _block(self, column: np.ndarray) -> np.ndarray:
        off = int(self.tree.off[self.id])
        return column[off : off + int(self.tree.cnt[self.id])]

    @property
    def expanded(self) -> bool:
        return bool(self.tree.cnt[self.id])

    @property
    def seat(self) -> int:
        return int(self.tree.seat[self.id])

    @property
    def tids(self) -> np.ndarray:
        return self._block(self.tree.tids)

    @property
    def prior(self) -> np.ndarray:
        return self._block(self.tree.prior)

    @property
    def n(self) -> np.ndarray:
        return self._block(self.tree.n)

    @property
    def w(self) -> np.ndarray:
        return self._block(self.tree.w)


class Tree:
    """Every node of every hypothesis' tree, as one set of flat arrays.

    A node owns a contiguous block of *slots* -- one slot per candidate -- and
    is otherwise three numbers: where its block starts, how long it is, and
    whose decision it is.  Children live in one dict keyed by
    ``node << 12 | edge``, which is the only per-row Python left in a tick.

    Nothing here knows about hypotheses: the roots are simply nodes ``0`` to
    ``trees - 1``, allocated up front so that a root's id is its tree's index.
    """

    __slots__ = ("off", "cnt", "seat", "sign", "children",
                 "tids", "prior", "n", "w", "nodes", "used")

    def __init__(self, roots: int):
        cap = max(4 * roots, 1024)
        self.off = np.zeros(cap, np.int64)
        self.cnt = np.zeros(cap, np.int64)
        self.seat = np.full(cap, -1, np.int8)
        self.children: dict[int, int] = {}
        self.nodes = roots

        room = 4096
        self.tids = np.full(room, -1, np.int32)
        self.prior = np.zeros(room, np.float32)
        self.n = np.zeros(room, np.float32)
        self.w = np.zeros(room, np.float32)
        #: Per slot, its node's team sign.  Kept per slot rather than looked up
        #: through the node because selection and backup both index slots.
        self.sign = np.zeros(room, np.float32)
        self.used = 0

    # ---- growth, by doubling, so a node costs amortised O(1)

    def _room_nodes(self, want: int) -> None:
        if want <= self.off.shape[0]:
            return
        cap = max(want, 2 * self.off.shape[0])
        self.off = _grow(self.off, cap)
        self.cnt = _grow(self.cnt, cap)
        self.seat = _grow(self.seat, cap, -1)

    def _room_slots(self, want: int) -> None:
        if want <= self.tids.shape[0]:
            return
        cap = max(want, 2 * self.tids.shape[0])
        self.tids = _grow(self.tids, cap, -1)
        self.prior = _grow(self.prior, cap)
        self.sign = _grow(self.sign, cap)
        self.n = _grow(self.n, cap)
        self.w = _grow(self.w, cap)

    def new_nodes(self, count: int) -> np.ndarray:
        first = self.nodes
        self._room_nodes(first + count)
        self.nodes = first + count
        return np.arange(first, self.nodes, dtype=np.int64)

    def child(self, nodes: np.ndarray, edges: np.ndarray) -> np.ndarray:
        """The nodes the edges lead to, created unexpanded and seatless.

        A node's seat is filled in when a simulation arrives, because only the
        driver knows whose turn the position turns out to be -- a pass, a Dog
        and a finished seat all move the turn differently.
        """
        kids = self.children
        out = np.empty(nodes.shape[0], np.int64)
        keys = (nodes << _EDGE_BITS) | edges
        missing = 0
        for i, key in enumerate(keys.tolist()):
            got = kids.get(key, -1)
            out[i] = got
            missing += got < 0
        if missing:
            made = self.new_nodes(missing).tolist()
            at = 0
            for i, key in enumerate(keys.tolist()):
                if out[i] < 0:
                    out[i] = kids[key] = made[at]
                    at += 1
        return out

    def expand(self, nodes: np.ndarray, seats: np.ndarray, counts: np.ndarray,
               tids: np.ndarray, prior: np.ndarray) -> None:
        """Give each of *nodes* its candidate block, in one allocation.

        *tids* and *prior* are packed in *nodes* order, ``counts[i]`` entries
        apiece -- the layout the tick hands everything else around in.
        """
        total = int(counts.sum())
        first = self.used
        self._room_slots(first + total)
        self.used = first + total
        self.off[nodes] = first + np.cumsum(counts) - counts
        self.cnt[nodes] = counts
        self.seat[nodes] = seats
        block = slice(first, first + total)
        self.tids[block] = tids
        self.prior[block] = prior
        self.n[block] = 0.0
        self.w[block] = 0.0
        self.sign[block] = np.repeat(
            np.where(seats % 2 == 0, 1.0, -1.0).astype(np.float32), counts)

    # ---- selection

    def select(self, nodes: np.ndarray, c_puct: float) -> tuple:
        """``(edge, slot)`` per row: the PUCT pick, for *distinct* nodes.

        ``Q`` is kept for team ``(0, 2)``; an odd seat maximises its negation.
        An unvisited edge has no ``Q`` of its own and takes the node's, which is
        the usual first-play-urgency choice -- zero would make an unvisited edge
        look like a draw and drown a node whose every child is bad.

        The exploration term divides by ``sqrt(max(visits, 1))`` rather than by
        ``sqrt(visits)``.  That changes nothing once a node has been visited and
        settles what happens before: a node whose every edge is unvisited scores
        by its prior, where ``sqrt(0)`` scored every edge zero and took the
        first one.  The case barely arose while expanding ended the descent, and
        is now the commonest there is.
        """
        off = self.off[nodes]
        cnt = self.cnt[nodes]
        total = int(cnt.sum())
        starts = np.cumsum(cnt) - cnt
        seg = np.repeat(np.arange(nodes.shape[0], dtype=np.int64), cnt)
        rel = np.arange(total, dtype=np.int64) - starts[seg]
        pos = off[seg] + rel

        n = self.n[pos]
        w = self.w[pos]
        visits = np.add.reduceat(n, starts)
        parent = np.where(visits > 0,
                          self.sign[off] * np.add.reduceat(w, starts)
                          / np.maximum(visits, 1.0), 0.0)
        q = np.where(n > 0, self.sign[pos] * w / np.maximum(n, 1.0), parent[seg])
        score = q + (c_puct * self.prior[pos]
                     * np.sqrt(np.maximum(visits, 1.0))[seg] / (1.0 + n))

        best = np.maximum.reduceat(score, starts)
        edges = np.minimum.reduceat(np.where(score >= best[seg], rel, total),
                                    starts)
        return edges, off + edges

    def charge(self, slots: np.ndarray, virtual_loss: float) -> None:
        """A visit and a bad result, the moment an edge is picked.

        Refunded in :meth:`Search._backup`, where the real result replaces it.
        ``add.at`` rather than ``+=`` because two rows of one wave may land on
        the same slot, and that is the case the whole mechanism is for.
        """
        np.add.at(self.n, slots, 1.0)
        np.add.at(self.w, slots, -virtual_loss * self.sign[slots])


# ------------------------------------------------------------ packing helpers

def _first_of(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """*mask* cut down to the first row carrying each distinct value."""
    out = np.zeros(mask.shape[0], bool)
    idx = np.flatnonzero(mask)
    if idx.size:
        order = idx[np.argsort(values[idx], kind="stable")]
        seen = values[order]
        keep = np.empty(order.shape[0], bool)
        keep[0] = True
        keep[1:] = seen[1:] != seen[:-1]
        out[order[keep]] = True
    return out


def _ranks(values: np.ndarray) -> np.ndarray:
    """How many earlier rows carry each row's value.

    Rows sharing a node have to select one after another, so that each sees the
    virtual loss the one before it left; this is what turns that sequence into
    ``max(rank) + 1`` vectorised passes over rows that are all distinct.  Stable,
    so the order within a node is row order -- which is what the loop did.
    """
    order = np.argsort(values, kind="stable")
    srt = values[order]
    fresh = np.empty(srt.shape[0], bool)
    fresh[0] = True
    fresh[1:] = srt[1:] != srt[:-1]
    group = np.cumsum(fresh) - 1
    out = np.empty(values.shape[0], np.int64)
    out[order] = (np.arange(srt.shape[0], dtype=np.int64)
                  - np.flatnonzero(fresh)[group])
    return out


def _blocks(starts: np.ndarray, counts: np.ndarray, rows: np.ndarray) -> tuple:
    """``(packed rows, segment ids, counts, offsets)`` for *rows*' blocks."""
    cnt = counts[rows]
    total = int(cnt.sum())
    off = np.cumsum(cnt) - cnt
    seg = np.repeat(np.arange(rows.shape[0], dtype=np.int64), cnt)
    sel = starts[rows][seg] + (np.arange(total, dtype=np.int64) - off[seg])
    return sel, seg, cnt, off


# ----------------------------------------------------------------- the result

@dataclass
class RootAction:
    """One of the observer's legal moves, as the search came to see it."""

    action: CanonicalAction
    tid: int
    #: Visits summed over the trees, each weighted by its hypothesis' weight,
    #: so this is "share of the search's attention" and sums to 1 across moves.
    visits: float
    raw_visits: int
    #: Weighted mean outcome, on ``env.terminal_rewards``' scale and from the
    #: observer's own team's point of view.
    value: float
    #: The policy's own prior, weighted the same way -- what the bot would have
    #: done without a search, next to what it does with one.
    prior: float


@dataclass
class Result:
    actions: list[RootAction]
    belief: Belief
    #: How many simulations were run in total, over every tree.
    simulations: int
    #: Simulations that never reached a play decision, i.e. hypotheses whose
    #: round was already over.  Zero in any position worth searching.
    stillborn: int = 0
    #: The share of the simulations the critic cut short instead of playing
    #: out, over every tree.  0.0 with the feature off.
    truncated: float = 0.0

    @property
    def best(self) -> CanonicalAction:
        return self.actions[0].action

    def table(self) -> str:
        head = f"{'move':<34}{'visits':>9}{'value':>9}{'prior':>8}"
        rows = [f"{_name(a.action):<34}{a.visits:>9.3f}{a.value:>9.3f}"
                f"{a.prior:>8.3f}" for a in self.actions]
        return "\n".join([head, *rows])


def search(obs: Observation, heads, *, n_samples: int = 2048,
           n_keep: int = 128, simulations: int = 256,
           sims_per_wave: int = 16, c_puct: float = C_PUCT,
           seed: int | None = None, device=None, greedy_playout: bool = False,
           virtual_loss: float = 1.0, belief: Belief | None = None,
           expansions_per_sim: int = 0, critic=None,
           truncate_min_steps: int = 0,
           truncate_min_deviation: float = 0.0) -> Result:
    """Believe, then search: the whole pipeline behind one call.

    *simulations* is per hypothesis, so the total work is that times
    *n_keep*; *sims_per_wave* is how many of them share a wave, and costs
    batch width rather than wall clock -- see :class:`Search`.
    """
    device = heads_device(heads, device)
    generator = None
    if seed is not None:
        torch.manual_seed(seed)
        generator = torch.Generator(device=device).manual_seed(seed)
    if belief is None:
        belief = believe(obs, heads, n_samples=n_samples, n_keep=n_keep,
                         generator=generator, device=device)
    engine = Search(obs, belief, heads, c_puct=c_puct,
                    greedy_playout=greedy_playout, virtual_loss=virtual_loss,
                    expansions_per_sim=expansions_per_sim,
                    critic=critic, truncate_min_steps=truncate_min_steps,
                    truncate_min_deviation=truncate_min_deviation,
                    sims_per_wave=min(sims_per_wave, simulations))
    return engine.run(-(-simulations // engine.sims_per_wave))


class Search:
    """The trees, the chooser that drives them, and the loop over iterations."""

    def __init__(self, obs: Observation, belief: Belief, heads, *,
                 c_puct: float = C_PUCT, greedy_playout: bool = False,
                 sims_per_wave: int = 1, virtual_loss: float = 1.0,
                 expansions_per_sim: int = 0, critic=None,
                 truncate_min_steps: int = 0,
                 truncate_min_deviation: float = 0.0,
                 driver: TensorDriver | None = None):
        """*sims_per_wave* is how many simulations share one wave.

        Worth a word, because it is the difference between a search that is
        usable and one that is not.  A wave costs what its *ticks* cost, and a
        round is a few hundred ticks however many rounds are in the batch -- so
        a wave of 128 rounds and a wave of 2048 take nearly the same wall clock
        and the second does sixteen times the search.  Each hypothesis is
        simply put into the batch *m* times.

        What that needs is a **virtual loss**: the copies of one tree descend
        in the same tick, so without one they would all take the same PUCT pick
        and the extra width would buy only repeated playouts of a single leaf.
        An edge is therefore charged a visit and a bad result the moment it is
        picked, and the charge is refunded when the real result comes back --
        so what the wave leaves behind is what a sequential search would have
        left, minus the order the simulations happened to interleave in.

        *expansions_per_sim* is how many new nodes one simulation may add
        before it drops out of the tree and plays the rest of the round under
        the bare policy.  ``0`` is no limit, which is the default and means a
        simulation descends to the end of the round: expanding a node and then
        taking an edge out of it is what makes one wave grow a path rather than
        a level.  ``1`` is roughly the shape this had before, where a wave of
        *m* simulations could reach no further than depth one.

        *critic* is a
        :class:`~tichubot.rl.models.perfect_information_critic.PerfectInformationCritic`,
        and with one the search may stop a simulation before the round is over
        and back up the critic's value instead of a played-out score.  Two
        conditions, both of which have to hold: *truncate_min_steps* plies
        descended inside the tree, and the critic's value at the leaf at least
        *truncate_min_deviation* away from its value at this hypothesis' own
        root.  ``truncate_min_steps`` 0 is the whole feature off, and it has to
        be at least 1 when it is on -- cutting at depth 0 is cutting at the
        root, which is the one node whose statistics the result is read off.

        Both values are on ``env.terminal_rewards``' scale, i.e. the score
        difference over 800, so a deviation of ``0.05`` is forty points of
        swing.  0.0 asks for no deviation at all, which makes the cut a flat
        depth limit at *truncate_min_steps*.

        *driver* lets a caller hand in a :class:`TensorDriver` to reuse --
        :class:`~tichubot.mcts.agent.MctsActor` keeps one across decisions so
        that its arena survives -- and its chooser is pointed here.  The default
        builds one per search, which is what a one-off call wants.
        """
        if len(belief) == 0:
            raise ValueError("a search needs at least one hypothesis")
        if sims_per_wave < 1:
            raise ValueError(
                f"sims_per_wave must be at least 1, not {sims_per_wave}")
        if truncate_min_steps < 0:
            raise ValueError(
                f"truncate_min_steps cannot be negative: {truncate_min_steps}")
        if truncate_min_steps and critic is None:
            raise ValueError(
                "truncate_min_steps asks for an early cut but no critic was "
                "given to cut with")
        if truncate_min_deviation < 0.0:
            raise ValueError(
                "truncate_min_deviation is a distance and cannot be negative: "
                f"{truncate_min_deviation}")
        self.obs = obs
        self.belief = belief
        self.c_puct = c_puct
        self.sims_per_wave = sims_per_wave
        self.virtual_loss = virtual_loss
        self.expansions_per_sim = expansions_per_sim
        self.critic = critic
        self.truncate_min_steps = truncate_min_steps
        self.truncate_min_deviation = truncate_min_deviation
        self.truncating = bool(truncate_min_steps) and critic is not None
        self.actor = HeadActor(heads, greedy=greedy_playout)
        self.play = self.actor.nets["play"]
        self.device = belief.state.device
        self.table = get_device_table(self.device)
        if driver is None:
            driver = TensorDriver(self.actor, device=self.device, record=False)
        else:
            driver.retarget(self.actor)
        driver.chooser = self._choose
        # Always assigned, never merely left: a driver is kept across decisions
        # by :class:`~tichubot.mcts.agent.MctsActor`, so a search that does not
        # truncate has to take the previous one's halt back off.
        driver.halt = self._halt if self.truncating else None
        self.driver = driver

        self.trees = len(belief)
        self.tree = Tree(self.trees)
        #: Which hypothesis each row of a wave is a simulation of.
        self.row_tree = np.tile(np.arange(self.trees, dtype=np.int64),
                                sims_per_wave)
        self.width = int(self.row_tree.shape[0])
        self.batch = belief.state.select(
            torch.as_tensor(self.row_tree, device=self.device))
        #: Decoded once, at the first PLAY of the first wave: every tree's root
        #: offers the observer the same moves, because the observer holds the
        #: same cards in every hypothesis.
        self.root_tids: list[int] | None = None
        self.root_actions: list[CanonicalAction] = []
        self.stillborn = 0
        self.truncated = 0
        self._node = np.zeros(self.width, np.int64)
        self._in_tree = np.zeros(self.width, bool)
        self._reached = np.zeros(self.width, bool)
        self._grown = np.zeros(self.width, np.int64)
        #: Plies a row has taken inside its tree this wave, forced turns and
        #: all -- "how far into the round the simulation has looked", which is
        #: what ``truncate_min_steps`` is counting and a different question
        #: from ``_grown``'s "how much of the tree it has built".
        self._steps = np.zeros(self.width, np.int64)
        #: Rows the critic cut short, and the value it cut them at.
        self._cut = np.zeros(self.width, bool)
        self._cut_value = np.zeros(self.width, np.float32)
        #: The wave's whole backup, as two flat columns appended to per tick.
        self._path_row: list[int] = []
        self._path_slot: list[int] = []
        if self.truncating:
            with torch.inference_mode():
                #: Per hypothesis, the critic at the position the belief
                #: replayed to.  Encoded from seat 0, so the value is team
                #: ``(0, 2)``'s -- the same side of the score the tree keeps and
                #: :meth:`_backup` hands it, and so directly comparable with a
                #: leaf's without a sign anywhere.
                self._v_root = critic(
                    encode_perfect_state(belief.state, 0)).cpu().numpy()
            #: Rows whose round was already over before the wave began.  They
            #: never reach PLAY and so can never be cut, and without this they
            #: would hold :meth:`_halt` open for the whole round.
            self._dead = belief.state.is_over().cpu().numpy()[self.row_tree]
        else:
            self._v_root = np.zeros(self.trees, np.float32)
            self._dead = np.zeros(self.width, bool)

    @property
    def roots(self) -> list[NodeView]:
        """The trees' roots, under the names a node object used to have."""
        return [NodeView(self.tree, i) for i in range(self.trees)]

    # ------------------------------------------------------------- the loop

    def run(self, waves: int) -> Result:
        # Inference mode and not merely no-grad: a wave is a few hundred ticks
        # of small kernels, and every play-head forward among them was building
        # an autograd graph through parameters nothing ever backs through.
        with torch.inference_mode():
            for _ in range(waves):
                self._begin()
                wave = self.driver.run_from(self.batch)
                self._backup(wave.score())
        return self._result(waves * self.sims_per_wave)

    def _begin(self) -> None:
        self._node[:] = self.row_tree
        self._in_tree[:] = True
        self._reached[:] = False
        self._grown[:] = 0
        self._steps[:] = 0
        self._cut[:] = False
        self._path_row.clear()
        self._path_slot.clear()

    def _halt(self) -> bool:
        """Whether the wave has nothing left to play, asked once a tick.

        Every row either cut -- its value already in hand -- or a round that was
        over before the wave started.  A row still playing out, whether under
        ``expansions_per_sim`` or because the critic never saw enough movement,
        is a row whose real score the backup is waiting for, so one of those
        keeps the whole wave going.
        """
        return bool((self._cut | self._dead).all())

    def _backup(self, score: Tensor) -> None:
        """The round's outcome, up every path that was walked to reach it.

        The visit each edge was charged at selection stands; what is undone is
        the virtual loss that came with it, replaced by the real result.  One
        scatter-add over the wave's whole backup rather than a Python loop per
        row and per edge -- ``add.at`` because rows share slots, which is the
        case the virtual loss exists for in the first place.
        """
        value = ((score[:, 0] - score[:, 1]).to(torch.float32)
                 / REWARD_SCALE).cpu().numpy()
        # A cut row's score is whatever the driver happened to leave on the
        # board -- it stopped choosing at the cut, and the wave may have been
        # halted mid-round besides.  The critic's value at the leaf is what the
        # simulation is actually worth, and it replaces the score outright.
        if self.truncating:
            self.truncated += int(self._cut.sum())
            value = np.where(self._cut, self._cut_value, value)
        self.stillborn += int((~self._reached).sum())
        if not self._path_slot:
            return
        slots = np.asarray(self._path_slot, np.int64)
        rows = np.asarray(self._path_row, np.int64)
        np.add.at(self.tree.w, slots,
                  value[rows] + self.virtual_loss * self.tree.sign[slots])

    # ---------------------------------------------------------- the chooser

    def _choose(self, ctx: PlayContext) -> tuple[Tensor, Tensor]:
        """Which candidate each row at PLAY takes, this tick.

        Four kinds of row, and only two of them cost a forward pass:

        * in-tree at a node that is already there -- nothing, PUCT reads the
          priors the node stored;
        * in-tree at a *new* node -- one row per node, for its priors;
        * in-tree with one candidate -- nothing, a forced turn's prior is 1;
        * out of tree -- the policy's own sample, which is the playout.

        The driver is built with ``record=False``, so the log-probability it
        takes back is never read and nothing here computes one.
        """
        device = ctx.obs.device
        # The tick's first host read, and the only one every tick makes: how
        # many candidates each row has, whose turn it is, and which row of the
        # wave it is.  One transfer, where this used to make seven.
        head = torch.stack([ctx.counts.to(torch.int64),
                            ctx.turn.to(torch.int64),
                            ctx.rounds.to(torch.int64)]).cpu().numpy()
        counts, seats, rows = head[0], head[1], head[2]
        width = counts.shape[0]
        starts = np.cumsum(counts) - counts
        taken = np.zeros(width, np.int64)

        tree = self.tree
        in_tree = self._in_tree[rows]
        self._reached[rows[in_tree]] = True
        nodes = self._node[rows]

        # Rows already cut in an earlier tick, plus the ones cut here.  A cut
        # row is out of the tree *and* out of the playout: it takes candidate 0
        # and is never sent through a network again, because nothing it does
        # from here is read.  It keeps ticking only because the wave does.
        if self.truncating:
            in_tree = self._cut_here(ctx, rows, in_tree)
        gone = self._cut[rows]

        fresh = in_tree & (tree.cnt[nodes] == 0)
        reps = _first_of(nodes, fresh)          # one row per distinct new node
        scored = reps & (counts > 1)            # ...of which these need priors
        loose = (~in_tree) & (~gone) & (counts > 1)   # playouts: need a sample

        rep_rows = np.flatnonzero(reps)
        want_rows = np.flatnonzero(scored | loose)
        tids, prior, picks = self._frontier(ctx, starts, counts, rep_rows,
                                            want_rows)

        if rep_rows.size:
            self._open(ctx, nodes, seats, counts, starts, rep_rows, want_rows,
                       tids, prior)
        if want_rows.size:
            sampled = loose[want_rows]
            taken[want_rows[sampled]] = picks[sampled].astype(np.int64)
        if in_tree.any():
            taken[in_tree] = self._descend(rows[in_tree], nodes[in_tree],
                                           counts[in_tree])

        return (torch.as_tensor(taken, device=device),
                torch.zeros(width, dtype=torch.float32, device=device))

    def _cut_here(self, ctx: PlayContext, rows, in_tree) -> np.ndarray:
        """Score the ripe leaves with the critic and drop the ones that moved.

        *in_tree*, with the rows this tick cuts taken out of it.  Only rows that
        are in the tree are candidates -- a row already playing out has left the
        tree for a reason the critic does not overrule -- and of those, only the
        ones past ``truncate_min_steps``.  The critic runs on the position the
        row is *standing in*, before it picks anything, which is the leaf the
        value is being attributed to.

        One critic forward and one host read, both over the ripe rows alone.
        That is a third device-to-host read in a tick the rest of this module
        works hard to keep at two, and it is the price of the feature; the leaf
        values have to be on the host, because the cut decides what the host-side
        masks below do next.
        """
        ripe = in_tree & (self._steps[rows] >= self.truncate_min_steps)
        at = np.flatnonzero(ripe)
        if not at.size:
            return in_tree
        wave_rows = rows[at]
        leaf = ctx.state.select(torch.as_tensor(wave_rows, device=self.device))
        value = self.critic(encode_perfect_state(leaf, 0)).cpu().numpy()
        moved = (np.abs(value - self._v_root[self.row_tree[wave_rows]])
                 >= self.truncate_min_deviation)
        if not moved.any():
            return in_tree
        cut = wave_rows[moved]
        self._cut[cut] = True
        self._cut_value[cut] = value[moved]
        self._in_tree[cut] = False
        in_tree = in_tree.copy()
        in_tree[at[moved]] = False
        return in_tree

    def _frontier(self, ctx: PlayContext, starts, counts, rep_rows, want_rows):
        """The tick's second host read: the new nodes, and nothing else.

        *rep_rows* want their template ids, which is a gather and no network.
        *want_rows* want the play head -- for a new node's priors, or to sample
        a playout with.  Both come back in one ``float32`` copy: a template id
        is a small integer and survives the round trip exactly, and paying one
        transfer instead of three is what the tick is short of.
        """
        device = ctx.obs.device
        if not rep_rows.size and not want_rows.size:
            empty = np.zeros(0, np.float32)
            return empty, empty, empty

        none = np.zeros(0, np.int64)
        sel_r = _blocks(starts, counts, rep_rows)[0] if rep_rows.size else none
        if want_rows.size:
            sel_w, seg_w, cnt_w, _ = _blocks(starts, counts, want_rows)
        else:
            sel_w = seg_w = cnt_w = none
        # Every index this tick needs, in one host-to-device copy and cut up
        # again on the far side.  Five small transfers a tick measured as a few
        # per cent of the wave; a slice of one is free.
        edge = np.cumsum([sel_r.size, want_rows.size, sel_w.size, seg_w.size,
                          cnt_w.size])
        flat = torch.as_tensor(
            np.concatenate([sel_r, want_rows, sel_w, seg_w, cnt_w]),
            device=device)

        parts, n_tids, n_prior = [], 0, 0
        if rep_rows.size:
            n_tids = sel_r.shape[0]
            parts.append(
                ctx.tids.index_select(0, flat[:edge[0]]).to(torch.float32))
        if want_rows.size:
            seg_t = flat[edge[2]:edge[3]]
            logits = self.play(ctx.obs.index_select(0, flat[edge[0]:edge[1]]),
                               ctx.feats.index_select(0, flat[edge[1]:edge[2]]),
                               seg_t)
            blocks = want_rows.shape[0]
            n_prior = sel_w.shape[0]
            parts.append(
                (logits - segment_logsumexp(logits, seg_t, blocks)[seg_t]).exp())
            # Gumbel-max, as ``HeadActor.play_pick`` draws it: argmax(logit +
            # Gumbel) is an exact categorical draw, and the one form of sampling
            # the packed layout takes unchanged.
            scores = logits if self.actor.greedy else (
                logits - torch.empty_like(logits).exponential_().log())
            parts.append(_seg_argmax(scores, seg_t,
                                     flat[edge[3]:edge[4]]).to(torch.float32))
        host = torch.cat(parts).cpu().numpy()
        return (host[:n_tids], host[n_tids : n_tids + n_prior],
                host[n_tids + n_prior:])

    def _open(self, ctx: PlayContext, nodes, seats, counts, starts, rep_rows,
              want_rows, tids, prior) -> None:
        """Give every new node of this tick its candidate block.

        A node learns whose decision it is here, because the driver is the only
        thing that knows the turn order.  Rows that share the node take no part:
        the priors are a property of the position, and a position is what a node
        *is* -- which is also why one row of each was enough to run the head on.
        """
        cnt = counts[rep_rows]
        at = np.cumsum(cnt) - cnt
        # Where each representative's priors sit inside the ``want`` packing,
        # which is a different and shorter list than the ``reps`` one.
        seen = {int(row): i for i, row in enumerate(want_rows.tolist())}
        wcnt = counts[want_rows]
        woff = np.cumsum(wcnt) - wcnt
        # A forced turn offers one move, so its prior is 1 and it never went
        # through the head; every other block takes the softmax that did.
        weights = np.ones(int(cnt.sum()), np.float32)
        for i, row in enumerate(rep_rows.tolist()):
            if counts[row] > 1:
                j = seen[row]
                weights[at[i] : at[i] + cnt[i]] = prior[woff[j] : woff[j] + wcnt[j]]
        self.tree.expand(nodes[rep_rows], seats[rep_rows], cnt,
                         tids.astype(np.int32), weights)
        for i, row in enumerate(rep_rows.tolist()):
            if nodes[row] < self.trees:
                self._remember_root(ctx, int(seats[row]), int(starts[row]),
                                    int(counts[row]), tids[at[i] : at[i] + cnt[i]])

    def _descend(self, rows, nodes, counts) -> np.ndarray:
        """PUCT for every in-tree row, and the bookkeeping that follows it.

        Rows standing on the same node select one after the other, so that each
        sees the virtual loss the one before it left; they are grouped by how
        many rows share their node, and it is the groups that iterate.  With no
        two rows on one node -- the common case past the first few ticks -- that
        is a single vectorised pass.
        """
        tree = self.tree
        edges = np.empty(rows.shape[0], np.int64)
        slots = np.empty(rows.shape[0], np.int64)
        rank = _ranks(nodes)
        for turn in range(int(rank.max()) + 1):
            at = np.flatnonzero(rank == turn)
            edge, slot = tree.select(nodes[at], self.c_puct)
            tree.charge(slot, self.virtual_loss)
            edges[at], slots[at] = edge, slot
        self._path_row.extend(rows.tolist())
        self._path_slot.extend(slots.tolist())
        self._node[rows] = tree.child(nodes, edges)
        self._steps[rows] += 1
        # A forced turn is not an expansion worth charging to the budget: it
        # offered nothing to decide, and the node it made holds one edge.
        self._grown[rows] += counts > 1
        if self.expansions_per_sim:
            spent = self._grown[rows] >= self.expansions_per_sim
            self._in_tree[rows[spent]] = False
        return edges

    def _remember_root(self, ctx: PlayContext, seat: int, lo: int, count: int,
                       tids) -> None:
        """Pin the root's legal set the first time any tree reaches it."""
        block = [int(tid) for tid in tids]
        if self.root_tids is None:
            self.root_tids = block
            self.root_actions = decode_round(
                ctx.cards[lo:lo + count].unsqueeze(0),
                ctx.tids[lo:lo + count].unsqueeze(0), 0, dt=self.table)
            if seat != self.obs.seat:
                raise RuntimeError(
                    f"the search's root is seat {seat}'s decision, not the "
                    f"observer's ({self.obs.seat})")
        elif block != self.root_tids:
            raise RuntimeError(
                "two hypotheses disagree about the observer's own legal moves, "
                "which cannot happen: it holds the same cards in both")

    # -------------------------------------------------------------- results

    def _result(self, simulations: int) -> Result:
        if self.root_tids is None:
            raise RuntimeError(
                "no simulation ever reached a play decision; the position the "
                "belief replayed to is not one the observer moves in")
        tree = self.tree
        weight = self.belief.weight.cpu().numpy()
        sign = 1.0 if self.obs.seat % 2 == 0 else -1.0
        width = len(self.root_tids)

        visits = np.zeros(width, np.float64)
        raw = np.zeros(width, np.int64)
        value = np.zeros(width, np.float64)
        prior = np.zeros(width, np.float64)
        for root in range(self.trees):
            if not tree.cnt[root]:
                continue
            off = int(tree.off[root])
            block = slice(off, off + width)
            share = float(weight[root])
            visits += share * tree.n[block]
            raw += tree.n[block].astype(np.int64)
            value += share * sign * tree.w[block]
            prior += share * tree.prior[block]

        actions = [
            RootAction(action=self.root_actions[edge], tid=self.root_tids[edge],
                       visits=float(visits[edge]) / max(simulations, 1),
                       raw_visits=int(raw[edge]),
                       value=(float(value[edge] / visits[edge])
                              if visits[edge] else 0.0),
                       prior=float(prior[edge]))
            for edge in range(width)]
        actions.sort(key=lambda a: (-a.visits, -a.value))
        return Result(actions=actions, belief=self.belief,
                      simulations=simulations, stillborn=self.stillborn,
                      truncated=self.truncated
                      / max(simulations * self.trees, 1))


def _name(action: CanonicalAction) -> str:
    from tichubot.game.cards import CARD_ORDER
    if action.combo_type == 0:
        return "pass"
    cards = " ".join(CARD_ORDER[i] for i in action.cards)
    wish = f" wish={action.mahjong_wish}" if action.mahjong_wish >= 0 else ""
    return f"{cards}{wish}"
