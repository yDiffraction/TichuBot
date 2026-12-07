"""What one seat can see: the position it is in, and the plies that led there.

A search over hidden hands needs two things a self-play recorder does not, and
this is where both are named.

The first is the **whole ply stream**.  Both environments record only decisions
that had a choice, which is right for an update and wrong here: how many moves a
seat had is a function of the hand it held, so a turn that was forced for the
real deal is a choice under a hypothesised one.
:func:`~tichubot.env.env.round_generator`'s ``log`` hook records every ply for
exactly that reason, and :class:`~tichubot.env.formats.Ply` is its vocabulary --
the same ``taken`` spelling the recorders use.

The second is a position with the hidden parts **actually hidden**.  The trace
format's :class:`~tichubot.env.formats.Snapshot` is a position shaped like a
``Tichu``, so the encoders read it without knowing it is not a live game; here
the three hands the observer cannot see are empty and
:attr:`Observation.hand_sizes` carries what is known about them instead.
:func:`observe` empties them rather than filling in plausible cards, because a
wrong answer nobody notices is the failure mode this module exists to avoid.
"""
from __future__ import annotations

from dataclasses import dataclass

from tichubot.env.formats import GameLog, Ply, Snapshot
from tichubot.game.cards import CARD_ORDER, CARD_TO_IDX

__all__ = ["Ply", "GameLog", "Observation", "observe", "unseen_count",
           "UNKNOWN", "N_CARDS", "HAND_SIZE", "cards_to_idx", "idx_to_cards"]

N_CARDS = len(CARD_ORDER)
HAND_SIZE = 14

#: A schupf slot the observer may not see.  ``get_state`` reads it through
#: ``VALUE_TO_IDX.get(card_rank(""), 0)``, so the empty string is already the
#: reference's own spelling of "nothing was passed here".
UNKNOWN = ""


@dataclass
class Observation:
    """The round as one seat sees it, plus every ply it has watched.

    *root* is the current position in the trace format, with the three unseen
    hands emptied.  *won* is not part of that format -- neither encoder reads a
    won pile -- but the points already off the table decide the final score, so
    a search that plays the round out needs it.
    """

    seat: int
    root: Snapshot
    hand_sizes: tuple[int, int, int, int]
    won: list[list[str]]
    turn: int
    log: list[Ply]

    # ------------------------------------------------------------ what is seen

    @property
    def hand(self) -> list[str]:
        """The observer's own cards."""
        return list(self.root.cards[self.seat])

    def played(self, seat: int) -> list[str]:
        return list(self.root.played_by[seat])

    def unseen(self) -> list[str]:
        """Every card the observer cannot place: not its own, not yet played.

        Exactly what the three other hands are made of, so the pool's size is
        the sum of their sizes -- asserted, because the two are counted from
        opposite ends and a mismatch means the position does not add up.
        """
        placed = set(self.hand)
        for seat in range(4):
            placed.update(self.root.played_by[seat])
        pool = [card for card in CARD_ORDER if card not in placed]
        want = sum(size for seat, size in enumerate(self.hand_sizes)
                   if seat != self.seat)
        if len(pool) != want:
            raise ValueError(
                f"{len(pool)} cards unaccounted for but the three other hands "
                f"hold {want}; the observation is inconsistent")
        return pool

    def given(self) -> dict[int, str]:
        """``{seat: card}`` -- what the observer passed to each other seat."""
        row = self.root.schupfs[self.seat]
        return {(self.seat + offset + 1) % 4: row[offset]
                for offset in range(len(row)) if row[offset]}

    def received(self) -> dict[int, str]:
        """``{seat: card}`` -- what each other seat passed to the observer."""
        out: dict[int, str] = {}
        for other in range(4):
            if other == self.seat:
                continue
            offset = (self.seat - other - 1) % 4
            row = self.root.schupfs[other]
            if offset < len(row) and row[offset]:
                out[other] = row[offset]
        return out

    def partner_gift(self, seat: int) -> str:
        """The card *seat* was passed by its partner, or ``""`` when unseen.

        The one schupf slot either encoder reads (``get_state`` 73:74).  The
        observer knows two of the four: its own, and its teammate's -- which is
        the card the observer itself passed two seats on.
        """
        row = self.root.schupfs[(seat + 2) % 4]
        return row[1] if len(row) > 1 and row[1] else UNKNOWN

    def first_leader(self) -> int:
        """The seat that led the first trick, i.e. the one holding the Mahjong.

        Before any card is played that is the seat on turn, which is the same
        statement about the same card: the Mahjong leads.
        """
        for ply in self.log:
            if ply.kind == "play":
                return ply.seat
        return self.turn

    # ------------------------------------------------------------ consistency

    def validate(self) -> None:
        """Everything about an observation that can be checked without a deal."""
        if not 0 <= self.seat < 4:
            raise ValueError(f"seat {self.seat} is not a seat")
        for other in range(4):
            if other != self.seat and self.root.cards[other]:
                raise ValueError(
                    f"seat {other}'s hand is not hidden from seat {self.seat}")
        for seat, size in enumerate(self.hand_sizes):
            played = len(self.root.played_by[seat])
            if size + played != HAND_SIZE:
                raise ValueError(
                    f"seat {seat} holds {size} and has played {played}, which "
                    f"is not the {HAND_SIZE} cards it was dealt")
        if len(self.hand) != self.hand_sizes[self.seat]:
            raise ValueError(
                f"the observer holds {len(self.hand)} cards but its size says "
                f"{self.hand_sizes[self.seat]}")
        self.unseen()


def unseen_count(tichu, seat: int) -> int:
    """How many cards *seat* cannot place, off the live game.

    The same number as ``len(Observation.unseen())`` -- the pool is exactly
    the three other hands -- but read without building an observation,
    because it is asked before anything expensive has been decided.
    """
    return sum(len(hand) for other, hand in enumerate(tichu.cards)
               if other != seat)


def observe(tichu, seat: int, log: list[Ply]) -> Observation:
    """What *seat* may see of a live ``Tichu``, in the trace format.

    Everything is copied, so the observation does not move when the game does.
    """
    hidden = [list(hand) if other == seat else []
              for other, hand in enumerate(tichu.cards)]
    schupfs = [[card if _seen_by(giver, offset, seat) else UNKNOWN
                for offset, card in enumerate(row)]
               for giver, row in enumerate(tichu.schupfs)]
    root = Snapshot(
        cards=hidden,
        view=list(tichu.cards[seat]),
        played_by=[list(played) for played in tichu.played_by],
        schupfs=schupfs,
        grand_tichu_calls=list(tichu.grand_tichu_calls),
        tichu_calls=list(tichu.tichu_calls),
        wish=tichu.wish,
        # As the trace keeps it: the top play and the one underneath it, which
        # is as far back as trick_top_rank ever looks.
        trick=[list(play) for play in tichu.trick[-2:]],
        trick_owner=tichu.trick_owner,
        seat=seat)
    obs = Observation(
        seat=seat,
        root=root,
        hand_sizes=tuple(len(hand) for hand in tichu.cards),
        won=[list(pile) for pile in tichu.won_tricks],
        turn=int(tichu.turn),
        log=list(log))
    obs.validate()
    return obs


def _seen_by(giver: int, offset: int, seat: int) -> bool:
    """Whether *seat* knows what *giver* passed in slot *offset*.

    Its own row, and whatever was passed to it.  The two cards an opponent
    passed to the *other* two seats are not shown, which is the whole reason a
    hypothesis about post-exchange hands cannot be turned back into one about
    pre-exchange hands -- and so why the exchange is not scored in
    :mod:`tichubot.mcts.belief`.
    """
    return giver == seat or (giver + offset + 1) % 4 == seat


def cards_to_idx(cards) -> tuple[int, ...]:
    return tuple(CARD_TO_IDX[card] for card in cards)


def idx_to_cards(idx) -> list[str]:
    return [CARD_ORDER[int(i)] for i in idx]


def watch_round(seed: int, heads, seat: int, *, stop: int = 0, greedy: bool = True):
    """Play a round with *heads* in all four seats, stopping to look at *seat*.

    Returns ``(observation, decision)`` at that seat's ``stop``-th play
    decision, or ``(None, None)`` when the round ends before it gets that many.
    The answering is :class:`~tichubot.env.env.PolicyActor`'s -- the same actor
    the Python rollout uses, asked one decision at a time -- so what a search
    is handed here is a position the environment itself produced.

    This is how a log is *made* for a test or for the demo script.  A bot
    playing a real game gets the same thing from the table instead.
    """
    from tichubot.env.env import PolicyActor, round_generator

    # Follow the heads rather than defaulting to the CPU: they may have been
    # loaded onto an accelerator, and PolicyActor moves its inputs to whatever
    # device it was told about, not to whatever the weights are on.
    device = next(heads.play.parameters()).device
    actor = PolicyActor(heads, device=device, record=False, greedy=greedy)
    log: list[Ply] = []
    gen = round_generator(seed, log=log)
    decision = next(gen)
    seen = 0
    while True:
        if decision.kind == "play" and decision.seat == seat:
            if seen == stop:
                return observe(decision.tichu, seat, list(log)), decision
            seen += 1
        choice = actor.act(decision.kind, [decision], [0])[0]
        try:
            decision = gen.send(choice)
        except StopIteration:
            return None, None
