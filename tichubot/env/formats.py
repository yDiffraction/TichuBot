"""What a recorded decision is turned into, once the rounds have been played.

Both environments used to encode in the middle of the round: the tick called
``encode_state``/``encode_perfect_state`` at every decision and the recorder
stored the two vectors, and ``PolicyActor`` did the same with ``get_state`` and
``get_perfect_information_state``.  That fixes one output format into the
environment, and it cannot serve a recurrent one at all - an LSTM record is
built from the whole seat-episode, not from the position the seat was asked at.

So the environments accumulate a **trace** instead: per recorded decision, the
handful of game fields every encoding is a function of, and nothing that is
already a choice about layout.  The format below turns a whole iteration's trace
into the arrays the update reads, once, after the last round is over - which is
also where a format that wants the previous states can find them, since the
stream is in ``(round, seat, step)`` order and an episode is a contiguous run of
it.

Adding a format is a class with the three methods and an entry in
:data:`FORMATS`.  There are two builders rather than one because there are two
environments and they are deliberately independent implementations -
``tests/test_tensor_env.py`` and ``tests/test_tensor_ppo.py`` pin them against
each other decision by decision, and one shared encoder would make that
comparison say nothing.

:class:`StateV1` is the layout every checkpoint in the repo is trained on, and
it is transcription only: it calls the same encoders the environments used to
call inline, unchanged, so what it produces is bit-identical to what the inline
path produced.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Protocol

import numpy as np
import torch
from torch import Tensor

from tichubot.actions.canonical import CanonicalAction
from tichubot.game.state import (
    PERFECT_STATE_DIM,
    STATE_DIM,
    get_perfect_information_state,
    get_state,
)
from tichubot.game.tensor_engine import N_CARDS, N_SEATS, BatchState
from tichubot.game.tensor_state import encode_perfect_state, encode_state
from tichubot.rl.models.schupfen import SCHUPF_FEATURE_IDX

__all__ = [
    "Trace", "Snapshot", "Encoded", "OutputFormat", "Ply", "GameLog",
    "StateV1", "FORMATS", "DEFAULT_FORMAT", "get_format",
]


# ------------------------------------------------------------------- the trace

@dataclass
class Trace:
    """One row per recorded decision, in ``(round, seat, step)`` order.

    Every field is something the *game* holds, not something an encoding wants:
    the two card planes, the exchange, the calls and the four trick scalars.

    Two of them are worth a word.  ``view`` is the hand the seat actually saw,
    which is ``hands[seat]`` everywhere but the grand tichu - that one is decided
    on the first eight cards while the critic sees all fourteen, so the two
    encodings read different hands at the same record.  And ``trick_owner`` is
    stored *already neutralised*: on the two pre-round rows it is the seat
    itself, which is what ``pre_round_state``'s mutation and
    ``encode_pre_round_state``'s argument both come to.

    ``hands`` and ``played`` are seat-disjoint and would pack into one int8
    owner plane each, a third of the bytes; left as planes because the padded
    buffers already weigh a fifth of what the two encoded vectors did.
    """

    hands: Tensor         # [N, 4, 56] bool
    view: Tensor          # [N, 56] bool
    played: Tensor        # [N, 4, 56] bool
    schupfs: Tensor       # [N, 4, 3] int8
    wish: Tensor          # [N] int8
    grand_calls: Tensor   # [N, 4] bool
    tichu_calls: Tensor   # [N, 4] bool
    trick_type: Tensor    # [N] int8
    trick_rank: Tensor    # [N] int8
    trick_len: Tensor     # [N] int8
    trick_owner: Tensor   # [N] int8, neutralised on the pre-round rows
    seat: Tensor          # [N] int8
    round: Tensor         # [N] int32
    step: Tensor          # [N] int32, the seat's own decision index in the round

    def __len__(self) -> int:
        return int(self.seat.numel())

    def to(self, device) -> "Trace":
        return Trace(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})


class Snapshot:
    """The Python path's trace row: a position, shaped like a :class:`Tichu`.

    The attribute names are the engine's on purpose - ``get_state`` and
    ``get_perfect_information_state`` read exactly these and nothing else, so
    they encode a snapshot without knowing it is not a live game.

    ``trick`` keeps at most the last two plays, which is all ``trick_top_rank``
    and ``detect_combo`` between them ever look at.
    """

    __slots__ = ("cards", "view", "played_by", "schupfs", "grand_tichu_calls",
                 "tichu_calls", "wish", "trick", "trick_owner", "seat")

    def __init__(self, cards, view, played_by, schupfs, grand_tichu_calls,
                 tichu_calls, wish, trick, trick_owner, seat):
        self.cards = cards
        self.view = view
        self.played_by = played_by
        self.schupfs = schupfs
        self.grand_tichu_calls = grand_tichu_calls
        self.tichu_calls = tichu_calls
        self.wish = wish
        self.trick = trick
        self.trick_owner = trick_owner
        self.seat = seat

    def seen(self) -> "Snapshot":
        """The same position with the hand the seat was actually shown in it.

        Itself on every row but the grand tichu, where ``view`` is the first
        eight cards and ``cards`` is the whole deal.
        """
        if self.view is self.cards[self.seat]:
            return self
        other = Snapshot.__new__(Snapshot)
        for name in Snapshot.__slots__:
            setattr(other, name, getattr(self, name))
        other.cards = list(self.cards)
        other.cards[self.seat] = self.view
        return other


@dataclass(frozen=True)
class Ply:
    """One decision of a round, in the order it was made.

    The trace above is what a *recorded* decision keeps; this is the other half
    of the same vocabulary — which seat was asked what, and what it answered —
    and it is the one thing neither environment keeps, because neither needs it:
    a decision carries its own position, so the order the positions arrived in
    is redundant to an update.

    It is not redundant to a search.  Replaying the round under a *hypothesis*
    about the hidden hands needs every ply, forced ones included: how many moves
    a seat had is a function of the hand it held, so a move that was forced for
    the real deal is a choice under a hypothesised one.  That is why
    ``round_generator``'s ``log`` hook records the forced plays the recorders
    skip.

    *action* is spelled exactly as the environments spell ``taken``: a
    :class:`~tichubot.actions.canonical.CanonicalAction` for a play (``PASS_ACTION``
    for a pass, and it carries the wish and the dragon recipient), a bool for
    either call, three card indices for the exchange.
    """

    kind: str        # grand | schupf | tichu | play, i.e. ``env.KINDS``
    seat: int
    action: "CanonicalAction | bool | tuple[int, int, int]"


#: A round's plies in temporal order.  Not every step of the round: the two the
#: rules settle on their own — stepping over a seat that is out, and the owner
#: passing to collect a trick that came back to it — are reconstructed by
#: whoever replays the log, exactly as the drivers reconstruct them.
GameLog = list


@dataclass
class Encoded:
    """What a format owes the update, one row per record of the trace."""

    state: Tensor | np.ndarray     # [N, ...] the seat's own view, for the heads
    pstate: Tensor | np.ndarray    # [N, ...] the perfect-information critic's


class OutputFormat(Protocol):
    """One layout, in both environments.

    *observe* is the odd one out: the Python path has to encode to *act*, before
    there is any trace to build from, so a format says there what a head is
    handed at a single decision.  The tensor path has its own acting encode in
    the tick and does not come through here.
    """

    name: str

    def tensor(self, trace: Trace) -> Encoded: ...

    def python(self, snaps: list) -> Encoded: ...

    def observe(self, snaps: list, kind: str) -> np.ndarray: ...


# ----------------------------------------------------------------- the layout

#: Fields of :class:`BatchState` neither encoder reads.  Rebuilt empty rather
#: than zeroed, which is what ``BatchState.select`` does with the fields a caller
#: did not ask for: anything that starts reading one fails on the first op
#: instead of quietly answering with a plausible constant.
_UNREAD = {
    "won": ((N_SEATS, N_CARDS), torch.bool),
    "trick_cards": ((N_CARDS,), torch.bool),
    "pass_counter": ((), torch.int8),
    "pending_dragon": ((), torch.int8),
    "finish": ((N_SEATS,), torch.bool),
    "finish_rank": ((N_SEATS,), torch.int8),
    "n_finished": ((), torch.int8),
}


def _as_state(trace: Trace, hands: Tensor) -> BatchState:
    """The trace as a batch of ``N`` one-decision positions."""
    blank = {name: torch.empty((0,) + shape, dtype=dtype, device=trace.seat.device)
             for name, (shape, dtype) in _UNREAD.items()}
    return BatchState(
        hands=hands,
        played=trace.played,
        trick_type=trace.trick_type,
        trick_rank=trace.trick_rank,
        trick_len=trace.trick_len,
        # Already neutralised where it had to be, so neither encoder below needs
        # the ``trick_owner=`` override the inline path passed.
        trick_owner=trace.trick_owner,
        turn=trace.seat,
        wish=trace.wish,
        grand_calls=trace.grand_calls,
        tichu_calls=trace.tichu_calls,
        schupfs=trace.schupfs,
        **blank)


class StateV1:
    """The 245-dim seat state and the 403-dim critic state, as the repo has them.

    Every head and both critics are trained on this pair, so it is the default
    and it is transcription: the encoders it calls are the ones the two
    environments used to call inline, untouched.
    """

    name = "v1"
    state_dim = STATE_DIM
    pstate_dim = PERFECT_STATE_DIM

    # ---- the tensor environment

    def tensor(self, trace: Trace) -> Encoded:
        seat = trace.seat.long()
        pstate = encode_perfect_state(_as_state(trace, trace.hands), seat)
        # The seat's own row swapped for what it was shown, which is the whole
        # difference between the grand tichu's two encodings.
        hands = trace.hands.clone()
        hands.scatter_(1, seat.view(-1, 1, 1).expand(-1, 1, N_CARDS),
                       trace.view.unsqueeze(1))
        return Encoded(state=encode_state(_as_state(trace, hands), seat),
                       pstate=pstate)

    # ---- the Python environment

    def python(self, snaps: list) -> Encoded:
        n = len(snaps)
        state = np.empty((n, STATE_DIM), dtype=np.float32)
        pstate = np.empty((n, PERFECT_STATE_DIM), dtype=np.float32)
        for i, snap in enumerate(snaps):
            state[i] = get_state(snap.seen(), snap.seat)
            pstate[i] = get_perfect_information_state(snap, snap.seat)
        return Encoded(state=state, pstate=pstate)

    def observe(self, snaps: list, kind: str) -> np.ndarray:
        """What the head for *kind* is handed at these decisions.

        The schupf head reads 146 of the 245 dims; that gather is the only thing
        separating a head's input from the state the critic reads.
        """
        out = np.stack([get_state(snap.seen(), snap.seat) for snap in snaps])
        return self.head_input(out, kind)

    def head_input(self, state: np.ndarray, kind: str) -> np.ndarray:
        """The same gather, over an already-encoded ``[..., 245]`` state."""
        return state[..., SCHUPF_FEATURE_IDX] if kind == "schupf" else state


FORMATS: dict = {"v1": StateV1()}
DEFAULT_FORMAT = "v1"


def get_format(fmt) -> OutputFormat:
    """The named format, or the default when there is no name.

    An already-built format passes through, so a caller that resolved one once
    per run can hand it down instead of the name.
    """
    if fmt is None:
        return FORMATS[DEFAULT_FORMAT]
    if not isinstance(fmt, str):
        return fmt
    if fmt not in FORMATS:
        raise ValueError(f"unknown output format {fmt!r}; have {sorted(FORMATS)}")
    return FORMATS[fmt]
