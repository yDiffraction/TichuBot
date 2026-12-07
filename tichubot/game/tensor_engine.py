"""Batched Tichu state machine: B rounds advanced in lockstep, on device.

Phase 2 of the on-device roadmap.  This is ``game/engine.py``'s ``Tichu`` turned
inside out — every ``list[str]`` becomes a plane of a tensor, every scalar a
``[B]`` column — plus the two rules ``play_round`` keeps as locals rather than on
the game object (the Dragon give-away and the finish order), because a batched
round has nowhere else to put them.

Every transition is **masked**: it applies to the rounds its ``mask`` selects and
is a no-op everywhere else.  That is what lets rounds sitting in different phases
share one kernel launch, and it is why nothing here branches on a Python ``if``
over batch contents.  Shapes are static; no operation depends on how many rounds
its mask selected.

    hands / played / won      [B, 4, 56] bool
    trick_cards               [B, 56]    bool   the pile on the table
    trick_type/rank/len       [B]        int8   what any rule actually reads
    turn, trick_owner, wish   [B]        int8
    pass_counter              [B]        int8
    pending_dragon            [B]        int8   seat, or -1
    finish, calls             [B, 4]     bool
    finish_rank               [B, 4]     int8   0 = went out first, -1 = still in
    schupfs                   [B, 4, 3]  int8   card seat i passes to (i+1+j)%4

The trick is stored as (type, rank, length) rather than as cards because that is
all any rule reads — except awarding it, which is what ``trick_cards`` is for.
``trick_rank`` is the *resolved* rank, i.e. what ``trick_top_rank`` returns: a
Phoenix played as a single is worth half a rank above the card underneath it, so
what gets stored when one lands on the trick is the rank it was played on, not
the 14 ``detect_combo`` reports for it in isolation.

Three rules are worth naming because each is one branch in the reference and
several tensor writes here:

* **Dog.**  ``["Hu"]`` skips a seat, hands the lead to the partner, wins no
  trick, and still leaves the hand — and it returns *before* the wish handling,
  so a Dog never clears an outstanding wish.
* **Dragon.**  The give-away is decided when the trick is *awarded*, not when the
  Dragon is played, and any later play resets it.  ``pending_dragon`` carries it,
  exactly as ``play_round`` carries the local.
* **Wish.**  Cleared while looping over the cards just played, *after* this
  play's own wish is stored — so playing the Mahjong and wishing "Ma" satisfies
  the wish immediately, and a multi-card play can both satisfy and be filtered by
  the same wish.

Dealing comes in two forms and the default is the CPU one:
``random.Random(seed).shuffle(deck)``, which is what every cross-check against
the reference rests on.  :func:`deal_hands_device` is the training path's
alternative — a keyed hash per (seed, card) argsorted on device, which is eight
kernels for a whole wave against a Python Fisher-Yates per round.  It does *not*
reproduce the Mersenne shuffle and is not meant to; what it does preserve is the
property the rest of the system actually depends on, that a seed names a deal
independently of where it sits in the batch and of how wide the batch is.
"""
from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, fields
from functools import lru_cache

import numpy as np
import torch
from torch import Tensor

# The scoring constants live in eval/simulate.py, which makes this an upward
# import.  A second copy of the point values here is exactly the kind of
# divergence that shows up as a reward bias.
from tichubot.eval.simulate import CARD_POINTS, GRAND_TICHU_BONUS, TICHU_BONUS
from tichubot.game.cards import (
    CARD_ORDER,
    CARD_TO_IDX,
    RANK_TO_RI,
    VALUE_TO_IDX,
    card_rank,
)

N_SEATS = 4
N_CARDS = len(CARD_ORDER)       # 56
HAND_SIZE = 14

MA, HU, PH, DR = 0, 1, 2, 3     # CARD_ORDER indices of the four specials
MA_RANK = RANK_TO_RI["Ma"]      # what a leading Phoenix ranks just above

# Value (== ORDER) index of every card, for comparing a played card against an
# outstanding wish.  Hu, Dr and Ph land outside the 1..14 wish range and so can
# never satisfy one, which is the behaviour ``card_rank(c) == self.wish`` has.
CARD_VALUE_NP = np.array(
    [VALUE_TO_IDX[card_rank(c)] for c in CARD_ORDER], dtype=np.int8
)
CARD_POINTS_NP = np.array(
    [CARD_POINTS.get(card_rank(c), 0) for c in CARD_ORDER], dtype=np.int16
)
_CONSTANTS = {"card_value": CARD_VALUE_NP, "card_points": CARD_POINTS_NP}


# --------------------------------------------------------------------- helpers

def _broadcast(mask: Tensor, like: Tensor) -> Tensor:
    """Line a ``[B]`` round mask up with a ``[B, ...]`` field.

    The early return is not a style choice.  Most fields on this state are ``[B]``
    columns, so most calls asked for a reshape to the shape the mask already had
    — and a no-op reshape is still three dispatches (``reshape``, ``view``,
    ``as_strided``) on a host that is the thing the card is waiting for.  The
    tick makes this call on the order of twenty times.
    """
    if like.dim() == mask.dim():
        return mask
    return mask.reshape(mask.shape + (1,) * (like.dim() - mask.dim()))


def _assign(dst: Tensor, mask: Tensor, new: Tensor) -> None:
    """``dst = new`` on the selected rounds, in place, without a data-dependent
    shape: unselected rounds keep what they had.

    The cast is guarded for the same reason :func:`_broadcast`'s reshape is:
    ``Tensor.to`` returns *self* when the dtype already matches, which is the
    common case here, but it dispatches to find that out.  Every transition in
    this file goes through this line several times per tick.
    """
    if new.dtype is not dst.dtype:
        new = new.to(dst.dtype)
    dst.copy_(torch.where(_broadcast(mask, dst), new, dst))


def _seat_onehot(seat: Tensor) -> Tensor:
    """``[B, 4]`` bool: which seat a ``[B]`` column of seat ids names."""
    return arange(N_SEATS, seat.device) == seat.long().unsqueeze(1)


def _gather_seat(field: Tensor, seat: Tensor) -> Tensor:
    """``field[b, seat[b]]`` for a ``[B, 4]`` field."""
    return field.gather(1, seat.long().reshape(-1, 1)).squeeze(1)


#: The longest ``arange`` each device has been asked for, grown on demand.  Not
#: an lru_cache: the lengths a tick asks for are the *row counts* of its
#: micro-steps, which are different almost every tick, so a cache keyed on the
#: length would hold hundreds of rows and hit none of them.  One row and a slice
#: hits every time.
_ARANGE: dict[torch.device, Tensor] = {}

#: Every row this has ever handed out, kept alive forever.  That is the point of
#: it, not a leak: a graph capture records the *address* a kernel reads from, and
#: :class:`~tichubot.rl.ppo.tensor_env._TickGraphs` captures regions that call
#: :func:`arange` — the state encoders reach it twice.  If growing the cache let
#: the previous row be collected, its memory would go back to the allocator and a
#: replayed graph would read whatever landed there next: silent, and only under
#: ``--graphs``.  The rows double, so everything ever retired is bounded by the
#: largest one and is a few hundred kilobytes.  ``--graphs`` grows it past the
#: largest bucket before it captures anything, so no capture is ever the call
#: that grows it.
_RETIRED: list[Tensor] = []


def arange(n: int, device) -> Tensor:
    """``torch.arange(n)`` on *device*, as a view of one cached row.

    Read-only by contract — the caller holds a view into a buffer everything
    else on the device shares, so writing through it corrupts the next caller.
    Every use is an index or a comparand, which is what makes that safe here.

    Worth having because the tick builds five or six of these per pass over
    ~740 passes, and an allocation plus a fill is two launches the host cannot
    afford when it is already the thing the card is waiting for.
    """
    held = _ARANGE.get(device)
    if held is None or held.numel() < n:
        if held is not None:
            _RETIRED.append(held)               # see the note on _RETIRED
        held = _ARANGE[device] = torch.arange(
            max(n, 1024, 2 * (0 if held is None else held.numel())), device=device)
    return held[:n]


@lru_cache(maxsize=None)
def _const(name: str, device: torch.device, dtype: torch.dtype) -> Tensor:
    """A static lookup vector, uploaded once per device rather than per call."""
    return torch.from_numpy(_CONSTANTS[name]).to(device=device, dtype=dtype)


def deal_hands(seeds) -> np.ndarray:
    """``[B, 4, 14]`` int16: the cards each seat is dealt, **in deck order**.

    The shuffle every comparison against the reference rests on, kept as one
    function because the order is not incidental: the grand tichu is called on
    the first eight cards of a seat's block, so a caller that needs that view
    needs the deal *before* it collapses into a set.
    """
    seeds = list(seeds)
    out = np.zeros((len(seeds), N_SEATS, HAND_SIZE), dtype=np.int16)
    for row, seed in enumerate(seeds):
        deck = CARD_ORDER[:]
        random.Random(seed).shuffle(deck)
        for seat in range(N_SEATS):
            block = deck[seat * HAND_SIZE: (seat + 1) * HAND_SIZE]
            out[row, seat] = [CARD_TO_IDX[c] for c in block]
    return out


# 32-bit mixing constants, both under 2**30 so that every product below stays
# inside int64's safe range without a single wrap.  Overflow here would not raise
# — it would quietly change the deal on one backend and not another.
_MASK32 = 0xFFFFFFFF
_MIX_A = 0x2C1B3C6D
_MIX_B = 0x297A2D39
_GOLDEN = 0x9E3779B1


def _mix32(h: Tensor) -> Tensor:
    """One 32-bit avalanche round.  Values stay in ``[0, 2**32)`` throughout.

    Masked after every step, which is what makes the right shifts logical: torch
    shifts int64 arithmetically, and that is only the same thing while the value
    is known non-negative.
    """
    h = (h ^ (h >> 15)) & _MASK32
    h = (h * _MIX_A) & _MASK32
    h = (h ^ (h >> 12)) & _MASK32
    h = (h * _MIX_B) & _MASK32
    return h ^ (h >> 15)


def deal_hands_device(seeds, device=None) -> Tensor:
    """``[B, 4, 14]`` int64 on device: the cards each seat is dealt, in deck order.

    :func:`deal_hands`'s shape and meaning, without its Python loop.  The deck
    order is an ``argsort`` of one 62-bit key per (round, card), and the key is a
    hash of the *seed* rather than a draw from a stream — which is the whole
    design, not an implementation detail:

    * ``--replays`` puts the same seed in the batch several times over and every
      copy has to be dealt identically, or the leave-one-out control variate in
      :func:`~tichubot.rl.ppo.tensor_ppo.replay_baseline` is comparing different
      deals.
    * A deal must not depend on batch position or on ``--parallel``, or splitting
      an iteration into waves would change what it plays.

    A stream-based generator has neither property; a keyed hash has both for
    free.  Two independent 32-bit mixes are combined because one alone leaves a
    birthday collision every few million rounds — harmless (``stable=True`` makes
    a tie deterministic) but avoidable for one extra kernel.
    """
    seeds = torch.as_tensor(seeds, dtype=torch.int64, device=device)
    device = seeds.device
    key = (seeds & _MASK32).unsqueeze(1)                         # [B, 1]
    idx = torch.arange(N_CARDS, dtype=torch.int64, device=device)

    lo = _mix32(key ^ ((idx * _GOLDEN) & _MASK32))
    hi = _mix32(key ^ ((idx * _GOLDEN + _MIX_A) & _MASK32))
    # A clean 62-bit key: both halves masked to 31 bits so the shift does not
    # land one of them on top of the other, and the whole thing well inside
    # int64 so nothing wraps.
    order = (((hi & 0x7FFFFFFF) << 31) | (lo & 0x7FFFFFFF)).argsort(dim=1, stable=True)
    return order.view(-1, N_SEATS, HAND_SIZE)


def hand_masks_device(dealt: Tensor) -> Tensor:
    """:func:`hand_masks` for the device deal.  Slice *dealt* first for a prefix."""
    mask = torch.zeros(dealt.shape[:2] + (N_CARDS,), dtype=torch.bool,
                       device=dealt.device)
    return mask.scatter_(2, dealt, True)


def hand_masks(dealt: np.ndarray) -> np.ndarray:
    """``[B, 4, n]`` card indices -> ``[B, 4, 56]`` bool.

    Slice *dealt* before calling to get a prefix of the deal — ``[..., :8]`` is
    the eight cards the grand-tichu head is asked on.
    """
    mask = np.zeros(dealt.shape[:2] + (N_CARDS,), dtype=bool)
    np.put_along_axis(mask, dealt.astype(np.intp), True, axis=2)
    return mask


# ----------------------------------------------------------------- batch state

@dataclass
class BatchState:
    """B Tichu rounds as struct-of-arrays.  Fields are documented on the module."""

    hands: Tensor            # [B, 4, 56] bool
    played: Tensor           # [B, 4, 56] bool
    won: Tensor              # [B, 4, 56] bool
    trick_cards: Tensor      # [B, 56]    bool
    trick_type: Tensor       # [B] int8   0 = no trick
    trick_rank: Tensor       # [B] int8   resolved, see trick_top_rank
    trick_len: Tensor        # [B] int8
    trick_owner: Tensor      # [B] int8
    turn: Tensor             # [B] int8
    pass_counter: Tensor     # [B] int8
    wish: Tensor             # [B] int8   ORDER index 1..14, -1 = none
    pending_dragon: Tensor   # [B] int8   seat the Dragon is promised to, -1 = no
    finish: Tensor           # [B, 4] bool
    finish_rank: Tensor      # [B, 4] int8   -1 = still in
    n_finished: Tensor       # [B] int8
    grand_calls: Tensor      # [B, 4] bool
    tichu_calls: Tensor      # [B, 4] bool
    schupfs: Tensor          # [B, 4, 3] int8  card index, -1 before the exchange

    # ------------------------------------------------------------------ setup

    @classmethod
    def deal(cls, seeds, device="cpu", *, shuffle="cpu") -> "BatchState":
        """One round per seed, dealt exactly as ``round_generator`` deals it.

        *shuffle* defaults to ``"cpu"`` on purpose, and the default is the
        contract: it is :func:`deal_hands`, which reproduces the reference's
        Mersenne shuffle, and every cross-check in ``tests/`` rests on it.
        ``"device"`` is :func:`deal_hands_device` instead — the same shape and the
        same guarantees about *which* seed gets *which* deal, but not the same
        cards.  It is what a training run wants and what nothing being compared
        to the reference may use.
        """
        if shuffle == "device":
            return cls.from_hands(
                hand_masks_device(deal_hands_device(seeds, device)), device=device)
        if shuffle != "cpu":
            raise ValueError(f'shuffle must be "cpu" or "device", not {shuffle!r}')
        return cls.from_hands(hand_masks(deal_hands(seeds)), device=device)

    @classmethod
    def from_hands(cls, hands: np.ndarray, device="cpu") -> "BatchState":
        """A round per row of a ``[B, 4, 56]`` deal, before anything has happened.

        The half of :meth:`deal` that is not the shuffle.  A caller that already
        needs the deal in order — the grand tichu is asked on the first eight
        cards of a seat's block — takes :func:`deal_hands` once and comes here,
        rather than shuffling a second time to get the same fourteen cards.
        """
        b = len(hands)

        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device)

        # Either half of the deal: numpy from :func:`hand_masks`, or a tensor
        # already on the card from :func:`hand_masks_device`.
        dealt = (hands if isinstance(hands, Tensor)
                 else torch.from_numpy(hands)).to(device)

        return cls(
            hands=dealt,
            played=zeros((b, N_SEATS, N_CARDS), torch.bool),
            won=zeros((b, N_SEATS, N_CARDS), torch.bool),
            trick_cards=zeros((b, N_CARDS), torch.bool),
            trick_type=zeros(b, torch.int8),
            trick_rank=zeros(b, torch.int8),
            trick_len=zeros(b, torch.int8),
            trick_owner=zeros(b, torch.int8),
            turn=zeros(b, torch.int8),
            pass_counter=zeros(b, torch.int8),
            wish=torch.full((b,), -1, dtype=torch.int8, device=device),
            pending_dragon=torch.full((b,), -1, dtype=torch.int8, device=device),
            finish=zeros((b, N_SEATS), torch.bool),
            finish_rank=torch.full((b, N_SEATS), -1, dtype=torch.int8, device=device),
            n_finished=zeros(b, torch.int8),
            grand_calls=zeros((b, N_SEATS), torch.bool),
            tichu_calls=zeros((b, N_SEATS), torch.bool),
            schupfs=torch.full((b, N_SEATS, 3), -1, dtype=torch.int8, device=device),
        )

    def refill_(self, hands) -> None:
        """:meth:`from_hands`'s starting position, written into these tensors.

        The addresses stay put, which is the whole point: a wave that allocated
        its own state would move every buffer that a captured device graph baked
        an address of, so the tensor driver keeps one state for the run and
        resets it here.  Every field is written — nothing is left holding the
        last wave's rounds — and the four that mean "none" go back to -1 rather
        than to zero, exactly as :meth:`from_hands` sets them.
        """
        dealt = hands if isinstance(hands, Tensor) else torch.from_numpy(hands)
        self.hands.copy_(dealt.to(device=self.hands.device, dtype=self.hands.dtype))
        for name in ("played", "won", "trick_cards", "trick_type", "trick_rank",
                     "trick_len", "trick_owner", "turn", "pass_counter", "finish",
                     "n_finished", "grand_calls", "tichu_calls"):
            getattr(self, name).zero_()
        for name in ("wish", "pending_dragon", "finish_rank", "schupfs"):
            getattr(self, name).fill_(-1)

    @property
    def batch_size(self) -> int:
        return int(self.turn.shape[0])

    @property
    def device(self) -> torch.device:
        return self.turn.device

    def clone(self) -> "BatchState":
        return BatchState(**{f.name: getattr(self, f.name).clone() for f in fields(self)})

    def select(self, rows: Tensor, keep: Sequence[str] | None = None) -> "BatchState":
        """The rounds *rows* names, as a batch of their own.

        A copy, not a view: writing to the result does not reach back, which is
        exactly what it is for.  The driver's tick is five micro-steps and a
        round is at one of them, so the read-only half of a micro-step — the
        encoders and the move table — is gathered down to the rounds that asked
        for it rather than run over the whole batch and thrown away.  Eighteen
        index_selects of a fifth of the batch buy back four fifths of the work
        inside them.

        *keep* names the fields the caller is actually going to read.  The rest
        come back **empty**, not stale: a ``[0, ...]`` tensor of the right dtype,
        so a field that was not asked for fails on the first op that touches it
        rather than quietly answering with somebody else's rounds.  It is worth
        naming because two of the eighteen are ``[B, 4, 56]`` planes — ``won`` is
        the same size as ``hands`` and no encoder reads it — so this is a
        bandwidth question and not only a launch count.
        """
        wanted = None if keep is None else set(keep)
        picked = {}
        for f in fields(self):
            field = getattr(self, f.name)
            picked[f.name] = (field.index_select(0, rows)
                              if wanted is None or f.name in wanted
                              else field.new_empty((0,) + field.shape[1:]))
        return BatchState(**picked)

    def _mask(self, mask: Tensor | None) -> Tensor:
        if mask is None:
            return torch.ones(self.batch_size, dtype=torch.bool, device=self.device)
        return mask

    # ------------------------------------------------------------ pre-round

    def call_grand(self, calls: Tensor, mask: Tensor | None = None) -> None:
        """Set the grand-tichu flags from a ``[B, 4]`` bool tensor."""
        _assign(self.grand_calls, self._mask(mask), calls)

    def call_tichu(self, mask: Tensor | None = None) -> None:
        """The seat on turn announces a tichu, where *mask* selects."""
        m = self._mask(mask)
        _assign(self.tichu_calls, m, self.tichu_calls | _seat_onehot(self.turn))

    def schupfen(self, given: Tensor, mask: Tensor | None = None) -> None:
        """Exchange three cards per seat.  ``given[b, i, j]`` is the card index
        seat *i* passes to seat ``(i + j + 1) % 4``, matching ``Tichu.schupfen``.
        """
        m = self._mask(mask)
        b = self.batch_size
        out = torch.zeros_like(self.hands)   # what each seat gives away
        inc = torch.zeros_like(self.hands)   # what each seat receives
        seats = torch.arange(N_SEATS, device=self.device).view(1, N_SEATS, 1)
        rows = torch.arange(b, device=self.device).view(b, 1, 1).expand_as(given)
        offs = torch.arange(3, device=self.device).view(1, 1, 3).expand_as(given)
        target = ((seats + offs + 1) % N_SEATS).expand_as(given)
        out[rows.reshape(-1), seats.expand_as(given).reshape(-1),
            given.long().reshape(-1)] = True
        inc[rows.reshape(-1), target.reshape(-1), given.long().reshape(-1)] = True

        _assign(self.hands, m, (self.hands & ~out) | inc)
        _assign(self.schupfs, m, given)

    def start_play(self, mask: Tensor | None = None) -> None:
        """Hand the lead to whoever holds the Mahjong after the exchange.

        ``play_round`` and ``round_generator`` both open the trick phase with
        these two lines; the trick owner goes back to 0 because nothing has been
        led and the pre-round encoders left it pointing at the last seat encoded.
        """
        m = self._mask(mask)
        holder = self.hands[:, :, MA].float().argmax(dim=1).to(torch.int8)
        _assign(self.turn, m, holder)
        _assign(self.trick_owner, m, torch.zeros_like(self.trick_owner))

    # -------------------------------------------------------------- the trick

    def _next_player(self, seat: Tensor, dog: Tensor) -> Tensor:
        """``Tichu.next_player``: one seat on, two for the Dog, skipping finished."""
        turn = (seat.long() + 1 + dog.long()) % N_SEATS
        for _ in range(N_SEATS - 1):
            # Bounded unroll rather than a while loop: at most three seats can be
            # sitting out, and a static trip count is what stays capturable.
            turn = torch.where(_gather_seat(self.finish, turn), (turn + 1) % N_SEATS, turn)
        return turn.to(torch.int8)

    def _mark_finished(self, mask: Tensor) -> None:
        """``Tichu._mark_finished`` plus the finish *order* ``play_round`` keeps."""
        empty = ~self.hands.any(dim=2)
        newly = empty & ~self.finish & _broadcast(mask, self.finish)
        # Rank in the order seats went out; only one seat can empty its hand per
        # transition, but the cumsum keeps that an assumption rather than a bug.
        rank = (self.n_finished.long().unsqueeze(1)
                + newly.cumsum(dim=1, dtype=torch.int32) - 1)
        self.finish_rank.copy_(
            torch.where(newly, rank.to(torch.int8), self.finish_rank))
        self.finish |= newly
        self.n_finished += newly.sum(dim=1).to(torch.int8)

    def skip_seat(self, mask: Tensor | None = None) -> None:
        """Move the turn on one seat without playing.

        The driver's ``if t.finish[player]: t.next_player(False, player)`` — a
        seat that is out still comes around in the turn order and has to be
        stepped over.  Phase 5's SKIP_FINISHED micro-step.
        """
        m = self._mask(mask)
        _assign(self.turn, m,
                self._next_player(self.turn, torch.zeros_like(self.finish[:, 0])))

    def play(
        self,
        cards: Tensor,
        combo_type: Tensor,
        combo_rank: Tensor,
        combo_length: Tensor,
        wish: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> None:
        """The seat on turn plays *cards*.  ``Tichu.play`` plus the driver's
        Dragon line.

        *cards* is ``[B, 56]`` bool, *wish* a ``[B]`` ORDER index or -1.  The
        combo scalars come from the move table; the Phoenix-as-single resolution
        is applied here, because only the trick knows what it was played on.
        """
        m = self._mask(mask)
        player = self.turn.clone()
        n_cards = cards.sum(dim=1)
        is_dog = cards[:, HU] & (n_cards == 1)
        is_lone_phoenix = cards[:, PH] & (n_cards == 1)
        is_dragon = cards[:, DR] & (n_cards == 1)
        wish = torch.full_like(self.wish, -1) if wish is None else wish

        # next_player runs before the cards leave the hand, so the finished-seat
        # skip sees the flags the reference sees.
        turn_next = self._next_player(player, is_dog)

        seat_cards = _seat_onehot(player).unsqueeze(2) & cards.unsqueeze(1)
        _assign(self.hands, m, self.hands & ~seat_cards)
        _assign(self.played, m, self.played | seat_cards)

        # The Dog wins no trick and hands the lead to the partner; every other
        # play takes the trick over.
        _assign(self.turn, m, turn_next)
        _assign(self.trick_owner, m, torch.where(is_dog, turn_next, player))

        on_trick = m & ~is_dog
        had_trick = self.trick_type != 0
        _assign(self.pass_counter, on_trick, torch.zeros_like(self.pass_counter))
        _assign(self.trick_cards, on_trick, self.trick_cards | cards)
        _assign(self.trick_type, on_trick, combo_type)
        _assign(self.trick_len, on_trick, combo_length)
        _assign(self.trick_rank, on_trick, torch.where(
            is_lone_phoenix,
            # Half a rank above the card underneath — or just above the Mahjong
            # when it leads, which is what makes a Phoenix lead beatable.
            torch.where(had_trick, self.trick_rank,
                        torch.full_like(self.trick_rank, MA_RANK)),
            combo_rank.to(self.trick_rank.dtype),
        ))

        # The wish is stored first and cleared second, so a Mahjong that wishes
        # its own rank satisfies the wish on the spot.
        wished = torch.where(wish >= 0, wish, self.wish)
        values = _const("card_value", self.device, torch.int8)
        satisfied = (cards & (values.unsqueeze(0) == wished.unsqueeze(1))).any(dim=1)
        _assign(self.wish, on_trick, torch.where(
            satisfied, torch.full_like(wished, -1), wished))

        # Reset on every play, Dog included: the give-away only stands while the
        # Dragon is still the top of the trick.
        _assign(self.pending_dragon, m, torch.where(
            is_dragon, ((player.long() + 1) % N_SEATS).to(torch.int8),
            torch.full_like(self.pending_dragon, -1)))

        self._mark_finished(m)

    def player_pass(self, mask: Tensor | None = None) -> None:
        """The seat on turn passes; the trick is awarded once everyone still in
        has passed.  ``Tichu.player_pass`` with the driver's ``collect``."""
        m = self._mask(mask)
        counter = self.pass_counter + 1
        alive = N_SEATS - self.n_finished
        collects = m & (counter == alive)

        recipient = torch.where(
            self.pending_dragon >= 0, self.pending_dragon, self.trick_owner)
        awarded = _seat_onehot(recipient).unsqueeze(2) & self.trick_cards.unsqueeze(1)
        _assign(self.won, collects, self.won | awarded)
        _assign(self.trick_cards, collects, torch.zeros_like(self.trick_cards))
        for field in (self.trick_type, self.trick_rank, self.trick_len):
            _assign(field, collects, torch.zeros_like(field))
        _assign(self.pending_dragon, collects, torch.full_like(self.pending_dragon, -1))

        # Collecting leaves the turn with the owner, who leads the next trick;
        # an owner already out hands the lead to the next seat still in.
        _assign(self.pass_counter, m, counter)
        _assign(self.pass_counter, collects, torch.zeros_like(counter))
        no_dog = torch.zeros_like(self.finish[:, 0])
        moves_on = m & ~collects
        _assign(self.turn, moves_on, self._next_player(self.turn, no_dog))
        owner_out = collects & _gather_seat(self.finish, self.trick_owner)
        _assign(self.turn, owner_out, self._next_player(self.trick_owner, no_dog))

    # ------------------------------------------------------------- round end

    def is_over(self) -> Tensor:
        """``[B]`` bool: three seats out, or both partners of a team out.

        The loop condition ``play_round`` runs on, so the driver does not have to
        rediscover it.
        """
        return (self.n_finished >= 3) | self.double_victory()

    def double_victory(self) -> Tensor:
        """``[B]`` bool: the first two seats out are partners.

        Read off the finish order rather than off a 200 in the score: with the
        announcement bonuses in, 200 is neither necessary nor sufficient.
        """
        first = self._seat_out(0)
        second = self._seat_out(1)
        return (self.n_finished >= 2) & ((first % 2) == (second % 2))

    def _seat_out(self, place: int) -> Tensor:
        """``[B]`` int8: the seat that went out *place*-th, or -1."""
        hit = self.finish_rank == place
        return torch.where(
            hit.any(dim=1), hit.float().argmax(dim=1).to(torch.int8),
            torch.full_like(self.turn, -1))

    def done(self, mask: Tensor | None = None) -> None:
        """``Tichu.done``: award the pile, sweep the hands, settle the loser.

        The pile on the table goes to its owner — not to ``pending_dragon``; the
        reference awards it to ``trick_owner`` here, and a round that ends mid
        trick is common enough that the difference is not academic.
        """
        m = self._mask(mask)
        owner_hot = _seat_onehot(self.trick_owner).unsqueeze(2)
        _assign(self.won, m, self.won | (owner_hot & self.trick_cards.unsqueeze(1)))
        _assign(self.trick_cards, m, torch.zeros_like(self.trick_cards))

        # Three out: the last seat's hand goes to the opponents (the seat after
        # it), its pile to whoever went out first.
        settle = m & (self.n_finished == 3)
        loser_hot = ~self.finish
        loser_hand = (self.hands & loser_hot.unsqueeze(2)).any(dim=1)
        opp_hot = loser_hot.roll(1, dims=1)
        _assign(self.won, settle, self.won | (opp_hot.unsqueeze(2) & loser_hand.unsqueeze(1)))
        _assign(self.hands, settle, self.hands & ~loser_hot.unsqueeze(2))
        _assign(self.won, m, self.won | self.hands)
        _assign(self.hands, m, torch.zeros_like(self.hands))

        first_hot = _seat_onehot(self._seat_out(0))
        loser_pile = (self.won & loser_hot.unsqueeze(2)).any(dim=1)
        _assign(self.won, settle,
                (self.won | (first_hot.unsqueeze(2) & loser_pile.unsqueeze(1)))
                & ~loser_hot.unsqueeze(2))

    def card_points(self) -> Tensor:
        """``[B, 4]`` int16: the points in each seat's won pile.

        A matvec against a static 56-vector of card points — every value is a
        small exact integer, so float32 carries it without rounding.
        """
        points = _const("card_points", self.device, torch.float32)
        return (self.won.to(torch.float32) @ points).to(torch.int16)

    def call_bonus(self) -> Tensor:
        """``[B, 4]`` int16: each seat's signed announcement bonus.

        A grand tichu supersedes a tichu rather than adding to it.
        """
        first_out = self._seat_out(0).unsqueeze(1)
        seats = torch.arange(N_SEATS, device=self.device).unsqueeze(0)
        sign = torch.where(seats == first_out, 1, -1).to(torch.int16)
        return torch.where(
            self.grand_calls, sign * GRAND_TICHU_BONUS,
            torch.where(self.tichu_calls, sign * TICHU_BONUS,
                        torch.zeros_like(sign)))

    def score(self) -> Tensor:
        """``[B, 2]`` int16 round points, ``(seats 0+2, seats 1+3)``.

        The bonuses ride on top of the card points — or on top of the 200 for a
        double victory, where the cards are not counted at all.
        """
        pts = self.card_points()
        cards = torch.stack([pts[:, 0] + pts[:, 2], pts[:, 1] + pts[:, 3]], dim=1)
        winner = (self._seat_out(0) % 2).long().unsqueeze(1)
        teams = torch.arange(2, device=self.device).unsqueeze(0)
        double = torch.where(teams == winner, 200, 0).to(torch.int16)
        table = torch.where(self.double_victory().unsqueeze(1), double, cards)

        bonus = self.call_bonus()
        table = table + torch.stack(
            [bonus[:, 0] + bonus[:, 2], bonus[:, 1] + bonus[:, 3]], dim=1)
        return table
