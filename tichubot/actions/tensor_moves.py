"""Batched legal-move enumeration: ``enumerate_legal_actions`` as five matmuls.

Phase 3 of the on-device roadmap.  Phase 1 built the universe of move *templates*
(:mod:`tichubot.actions.table`) and proved it against the reference in plain
Python; this module runs that table over ``B`` rounds at once, on device, with no
Python branch anywhere in the path.

The pipeline is four masks over one ``[B, M]`` bool plane, applied in the order
``get_moves`` applies them — the order is load-bearing, because the pass depends
on what the wish filter did:

    afford   X @ Y.T == 17          can the hand pay for the template
    beat     BEAT[trick, move]      does it answer the trick
    wish     TAKE[:, wish] > 0      does an outstanding wish forbid it
    pass     row 0                  legal iff following *and* the wish did not bite

Then :func:`compact` turns the plane into a padded ``[B, K]`` matrix of template
ids with a ``[B]`` count.  Padded rather than packed, and every intermediate has
a static shape: nothing here depends on how many moves a round happened to have,
which is what lets the tensor rollout capture this as part of a device graph —
see :class:`~tichubot.rl.ppo.tensor_env._TickGraphs`.

Three things are more than a broadcast, and each is the reference's own trap:

* **Monochrome straights.**  ``get_moves`` picks the lowest ``CARD_TO_IDX`` copy
  of each rank, so an all-green run is common rather than exotic — and
  ``detect_combo`` then reads the plain straight as a straight-flush bomb.  The
  reference answers by suppressing nothing and instead offering a suit-*swapped*
  variant when some window rank holds a second copy.  Here that is a per-suit
  window matmul over the hand's first copies: ``mono`` selects between the plain
  row and its swapped twin, and the bomb template covers the card set the plain
  row would otherwise duplicate.
* **The pass.**  Appended only when not leading *and* the wish cannot be met, so
  it lands after the wish filter and reads that filter's own result.
* **Dedup.**  The reference ends with a dedup pass and therefore tolerates
  collisions the table must not produce.  The table suppresses them by
  construction; :func:`duplicate_rounds` is the debug-mode assertion that says so.

Materialising cards is the mirror image of affordability: ``POS[m, v]`` is a
bitmask over copy positions, ``copy_index`` is each held card's rank among the
copies of its own value, and the taken set is one shift-and-test.  Straight-flush
bombs carry an explicit card mask instead, because suit is their identity; the
swapped straight rewrites one value's bitmask to "the second copy", which is the
one place a template's card set depends on the hand beyond the copy count.

Sizing
------
``K`` must be a ceiling, never a truncation: silently dropping a legal move is a
policy bias no diagnostic in ``ppo.py`` would show.  A hill-climb over 14-card
hands maxes out at **1543** affordable templates — a hand holding both the
Mahjong and the Phoenix, where every straight window is offered once per Phoenix
slot and again once per wish rank — so :data:`MAX_CANDIDATES` is that plus the
pass.  Real decision points are nowhere near it (mean ~6, p99 ~41 over random
self-play), so a driver may pass a smaller ``k`` and rely on the overflow check.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import Tensor

from tichubot.actions import table as T
from tichubot.actions.canonical import CanonicalAction
from tichubot.game.cards import CARD_ORDER, SPECIAL_CARDS, SUITS

__all__ = [
    "Candidates",
    "DeviceTable",
    "get_device_table",
    "legal_mask",
    "compact",
    "enumerate_moves",
    "materialise",
    "candidate_fields",
    "decode_round",
    "duplicate_rounds",
    "K_DEFAULT",
    "MAX_CANDIDATES",
    "PASS_ID",
]

N_CARDS = T.N_CARDS                  # 56
N_VALUES = T.N_VALUES                # 17
MAX_COPIES = T.MAX_COPIES            # 4
N_SUITS = len(SUITS)                 # 4
N_LEVELS = MAX_COPIES + 1            # the 0..4 buckets of the affordability factor

PASS_ID = 0                          # the pass is row 0 of the move table

# The most legal actions any state can offer: 1543 affordable templates (found by
# hill-climbing over 14-card hands; the optimum is a Mahjong-and-Phoenix hand
# whose straights expand over both Phoenix slots and all 14 wish ranks) plus the
# pass.  A ``k`` at or above this can never overflow.
MAX_CANDIDATES = 1544
K_DEFAULT = 1600


def _default_dtype(device: torch.device) -> torch.dtype:
    """fp16 where it is free, fp32 where it is not.

    Every product here is a sum of at most 56 ones, so fp16 is exact for all of
    them; on CPU it is merely slow, and the tests run on CPU.
    """
    return torch.float16 if device.type == "cuda" else torch.float32


# ------------------------------------------------------------- device mirror

@dataclass(frozen=True)
class DeviceTable:
    """The :class:`~tichubot.actions.table.MoveTable` as device tensors.

    Built once per (device, dtype) and shared by every call.  Columns that only
    ever index something are int64 so they can be used as indices directly.
    """

    y: Tensor                    # [M, 85]  affordability factor
    take_gt0_t: Tensor           # [17, M]  bool, transposed for the wish gather
    take_gt0: Tensor             # [M, 17]  bool, the template's rank window
    pos: Tensor                  # [M, 17]  int16 bitmask over copy positions
    card_mask: Tensor            # [M, 56]  bool, explicit cards (SF bombs)
    needs_card_mask: Tensor      # [M] bool
    combo_type: Tensor           # [M] int64
    combo_rank: Tensor           # [M] int16
    combo_length: Tensor         # [M] int16
    phoenix_role: Tensor         # [M] int16
    phoenix_substitute_rank: Tensor  # [M] int16
    mahjong_wish: Tensor         # [M] int16
    beat_rank2: Tensor           # [M] int16
    beat: Tensor                 # [9, 9] int8
    feat34: Tensor               # [M, 34]
    variant_swapped: Tensor      # [M] bool, the suit-swapped straight variant

    # Straight-flush bombs: suit is the identity, so affordability is a submask
    # test against 180 explicit masks rather than a count comparison.
    explicit_rows: Tensor        # [E] int64
    explicit_factor: Tensor      # [56, E]
    explicit_popcount: Tensor    # [E]

    # Plain and swapped straight rows, the only ones the monochrome rule touches.
    mono_rows: Tensor            # [S] int64
    mono_swapped: Tensor         # [S] bool
    mono_window: Tensor          # [S, 17]  window indicator, as a matmul factor
    mono_len: Tensor             # [S]      ranks in the window

    # Card-shaped constants.
    card_value: Tensor           # [56] int64   which of the 17 values a card is
    value_factor: Tensor         # [56, 17]     card mask -> value counts
    lower_same_value: Tensor     # [56, 56]     card mask -> copy index
    suit_factor: Tensor          # [56, 68]     first copies -> [suit, value]

    dtype: torch.dtype
    n_templates: int

    @property
    def device(self) -> torch.device:
        return self.y.device


def _suit_of(card: str) -> int:
    """Suit index of a card, or -1 for the four specials (which have none)."""
    return -1 if card in SPECIAL_CARDS else SUITS.index(card[0])


@lru_cache(maxsize=None)
def get_device_table(
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> DeviceTable:
    """Upload the move table to *device*, once per process and per dtype."""
    device = torch.device(device)
    dtype = _default_dtype(device) if dtype is None else dtype
    table = T.get_move_table()
    m = len(table)

    def col(arr: np.ndarray, torch_dtype: torch.dtype) -> Tensor:
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=torch_dtype)

    # Straight-flush bombs.  ``card_mask`` is a submask of the hand exactly when
    # the two share ``popcount`` cards, which is a matmul against the hand.
    explicit = np.flatnonzero(table.needs_card_mask)
    explicit_mask = table.card_mask[explicit]

    # Plain and swapped straights, wish expansions included: the monochrome rule
    # applies per *row*, and a Mahjong-bearing straight has fifteen of them.
    mono = np.flatnonzero(
        (table.family == T.FAM_STRAIGHT) & (table.phoenix_role == 0)
    )
    mono_window = table.take[mono] > 0

    # Value bookkeeping.  ``lower_same_value[d, c]`` is 1 when d is a lower-index
    # copy of c's own value, so ``hand @ lower_same_value`` is each card's index
    # among the copies of its value that the hand actually holds.
    value_factor = np.zeros((N_CARDS, N_VALUES), dtype=np.float32)
    value_factor[np.arange(N_CARDS), T.CARD_VALUE] = 1.0
    lower = np.zeros((N_CARDS, N_CARDS), dtype=np.float32)
    suit_factor = np.zeros((N_CARDS, N_SUITS * N_VALUES), dtype=np.float32)
    for c, card in enumerate(CARD_ORDER):
        v = int(T.CARD_VALUE[c])
        for d in range(c):
            if int(T.CARD_VALUE[d]) == v:
                lower[d, c] = 1.0
        suit = _suit_of(card)
        if suit >= 0:
            # Specials stay zero: "Ma" has no suit, so a straight window through
            # it can never come out monochrome — which is what the reference's
            # ``len({c[0] for c in plain}) == 1`` says about the string "Ma".
            suit_factor[c, suit * N_VALUES + v] = 1.0

    return DeviceTable(
        y=col(table.y_matrix(np.float32), dtype),
        take_gt0_t=col((table.take > 0).T, torch.bool),
        take_gt0=col(table.take > 0, torch.bool),
        pos=col(table.pos, torch.int16),
        card_mask=col(table.card_mask, torch.bool),
        needs_card_mask=col(table.needs_card_mask, torch.bool),
        combo_type=col(table.combo_type, torch.int64),
        combo_rank=col(table.combo_rank, torch.int16),
        combo_length=col(table.combo_length, torch.int16),
        phoenix_role=col(table.phoenix_role, torch.int16),
        phoenix_substitute_rank=col(table.phoenix_substitute_rank, torch.int16),
        mahjong_wish=col(table.mahjong_wish, torch.int16),
        beat_rank2=col(table.beat_rank2, torch.int16),
        beat=col(table.beat, torch.int8),
        feat34=col(table.feat34, torch.float32),
        variant_swapped=col(table.variant == T.VARIANT_SWAPPED, torch.bool),
        explicit_rows=col(explicit, torch.int64),
        explicit_factor=col(explicit_mask.T, dtype),
        explicit_popcount=col(explicit_mask.sum(axis=1), dtype),
        mono_rows=col(mono, torch.int64),
        mono_swapped=col(table.variant[mono] == T.VARIANT_SWAPPED, torch.bool),
        mono_window=col(mono_window, dtype),
        mono_len=col(mono_window.sum(axis=1), dtype),
        card_value=col(T.CARD_VALUE, torch.int64),
        value_factor=col(value_factor, dtype),
        lower_same_value=col(lower, dtype),
        suit_factor=col(suit_factor, dtype),
        dtype=dtype,
        n_templates=m,
    )


# ------------------------------------------------------------------ the masks

def _counts(hands: Tensor, dt: DeviceTable) -> Tensor:
    """``[B, 17]``: copies of each value the hand holds, as the table's dtype."""
    return hands.to(dt.dtype) @ dt.value_factor


def _afford(hands: Tensor, counts: Tensor, dt: DeviceTable) -> Tensor:
    """``[B, M]`` bool: templates the hand can pay for.

    ``X[b, 5v + k] = 1 iff counts[b, v] >= k`` against ``Y[m, 5v + k] = 1 iff
    TAKE[m, v] == k``, so each product entry counts satisfied values and 17 means
    all of them.  For straight-flush bombs that is necessary but not sufficient,
    so those columns are overwritten by the submask test.
    """
    levels = torch.arange(N_LEVELS, device=counts.device, dtype=counts.dtype)
    x = (counts.unsqueeze(2) >= levels).to(dt.dtype).flatten(1)
    ok = (x @ dt.y.T) == N_VALUES

    submask = (hands.to(dt.dtype) @ dt.explicit_factor) == dt.explicit_popcount
    ok[:, dt.explicit_rows] = submask

    ok[:, PASS_ID] = False       # the pass is not something a hand affords
    return ok


def _monochrome(hands: Tensor, counts: Tensor, ok: Tensor, dt: DeviceTable) -> None:
    """Choose between each straight window's plain row and its swapped twin.

    In place, on the straight rows only.  A window is monochrome when the hand's
    *first* copy of every rank in it shares one suit — which is when
    ``detect_combo`` reads the canonical picks as a straight-flush bomb, and when
    the reference swaps in a second copy instead.
    """
    copy_index = hands.to(dt.dtype) @ dt.lower_same_value          # [B, 56]
    first = (hands & (copy_index == 0)).to(dt.dtype)               # [B, 56]
    by_suit = (first @ dt.suit_factor).reshape(-1, N_VALUES)       # [B*4, 17]

    b = hands.shape[0]
    covered = (by_suit @ dt.mono_window.T).reshape(b, N_SUITS, -1)
    mono = (covered == dt.mono_len).any(dim=1)                     # [B, S]
    # The swap needs somewhere to go: the lowest window rank holding a second
    # copy (engine.py:383-392).  Without one the bomb reading is the only one.
    has_second = ((counts >= 2).to(dt.dtype) @ dt.mono_window.T) > 0

    rows = ok[:, dt.mono_rows]
    ok[:, dt.mono_rows] = torch.where(
        dt.mono_swapped, rows & mono & has_second, rows & ~mono)


def _beats(ok: Tensor, trick_type: Tensor, trick_rank: Tensor,
           trick_len: Tensor, dt: DeviceTable) -> None:
    """Apply the 9x9 rule matrix in place.  *trick_rank* is the resolved rank."""
    rules = dt.beat[trick_type.long()][:, dt.combo_type]            # [B, M] int8

    rank2 = trick_rank.to(torch.int16).unsqueeze(1) * 2
    higher = dt.beat_rank2.unsqueeze(0) > rank2
    length = dt.combo_length.unsqueeze(0)
    want = trick_len.to(torch.int16).unsqueeze(1)
    same_len = length == want

    allow = rules == T.BEAT_ALWAYS
    allow |= (rules == T.BEAT_HIGHER_RANK) & higher
    allow |= (rules == T.BEAT_SAME_LEN_HIGHER_RANK) & same_len & higher
    allow |= (rules == T.BEAT_LONGER_OR_HIGHER) & ((length > want) | (same_len & higher))
    ok &= allow


def _wish_and_pass(ok: Tensor, trick_type: Tensor, wish: Tensor,
                   dt: DeviceTable) -> None:
    """The Mahjong wish, then the pass — in that order, in place.

    ``_apply_wish_filter`` restricts only when the wish *can* be met, and
    ``enumerate_legal_actions`` withholds the pass on exactly that condition, so
    the pass reads the filter's own result rather than recomputing it.
    """
    satisfies = dt.take_gt0_t[wish.clamp(min=0).long()]             # [B, M] bool
    bites = (wish >= 0) & (ok & satisfies).any(dim=1)
    ok &= satisfies | ~bites.unsqueeze(1)
    ok[:, PASS_ID] = (trick_type != 0) & ~bites


def legal_mask(
    hands: Tensor,
    trick_type: Tensor,
    trick_rank: Tensor,
    trick_len: Tensor,
    wish: Tensor | None = None,
    *,
    dt: DeviceTable | None = None,
) -> Tensor:
    """``[B, M]`` bool: every template each round may legally play.

    *hands* is ``[B, 56]`` bool.  *trick_type* is 0 for a free lead; *trick_rank*
    is the **resolved** top rank, i.e. what :attr:`BatchState.trick_rank
    <tichubot.game.tensor_engine.BatchState.trick_rank>` stores, so a Phoenix on
    top compares as half a rank above the card underneath it.  *wish* is an ORDER
    index 1..14, or -1 for none; ``None`` means no round has an outstanding wish.
    """
    dt = get_device_table(hands.device) if dt is None else dt
    if wish is None:
        wish = torch.full_like(trick_type, -1)

    counts = _counts(hands, dt)
    ok = _afford(hands, counts, dt)
    _monochrome(hands, counts, ok, dt)
    _beats(ok, trick_type, trick_rank, trick_len, dt)
    _wish_and_pass(ok, trick_type, wish, dt)
    return ok


# ----------------------------------------------------------------- compaction

@dataclass(frozen=True)
class Candidates:
    """A padded ``[B, K]`` block of template ids with a ``[B]`` count.

    Ids are ascending within a round and the padding is -1.  Order is not
    load-bearing — ``ScorerStack`` scores each candidate independently under a
    segment softmax — but being sorted makes the debug output readable.
    """

    tids: Tensor                 # [B, K] int32, -1 padding
    count: Tensor                # [B] int32

    @property
    def valid(self) -> Tensor:
        """``[B, K]`` bool: which slots hold a real candidate."""
        return self.tids >= 0

    @property
    def capacity(self) -> int:
        return int(self.tids.shape[1])

    def __len__(self) -> int:
        return int(self.tids.shape[0])


class CandidateOverflow(RuntimeError):
    """More legal moves than ``k`` slots.

    Raised rather than truncated: dropping a legal move silently biases the
    policy toward whatever survived, and nothing downstream would report it.
    """


def compact(ok: Tensor, k: int = K_DEFAULT, *, check: bool = True) -> Candidates:
    """Turn a ``[B, M]`` legality plane into ``[B, K]`` template ids.

    Every shape here is static: the scatter writes overflowing and unselected
    entries into a throwaway ``k``-th column instead of selecting rows, so the
    kernel sequence does not depend on how many moves a round found.

    *check* costs one device-to-host sync per call.  Leave it on outside the
    capture region — see :class:`CandidateOverflow` for why.
    """
    b, m = ok.shape
    order = ok.cumsum(dim=1, dtype=torch.int32) - 1
    count = order[:, -1] + 1

    if check:
        overflow = int(count.max())
        if overflow > k:
            raise CandidateOverflow(
                f"{overflow} legal moves in a round but only {k} slots; "
                f"raise k (MAX_CANDIDATES = {MAX_CANDIDATES} can never overflow)")

    col = torch.where(ok, order, torch.full_like(order, k)).clamp_(max=k).long()
    ids = torch.arange(m, dtype=torch.int32, device=ok.device).expand(b, m)
    buf = torch.full((b, k + 1), -1, dtype=torch.int32, device=ok.device)
    buf.scatter_(1, col, ids)
    return Candidates(tids=buf[:, :k].contiguous(), count=count)


def enumerate_moves(
    hands: Tensor,
    trick_type: Tensor,
    trick_rank: Tensor,
    trick_len: Tensor,
    wish: Tensor | None = None,
    *,
    k: int = K_DEFAULT,
    dt: DeviceTable | None = None,
    check: bool = True,
) -> Candidates:
    """:func:`legal_mask` followed by :func:`compact` — the Phase 5 entry point."""
    ok = legal_mask(hands, trick_type, trick_rank, trick_len, wish, dt=dt)
    return compact(ok, k, check=check)


# -------------------------------------------------------------- materialising

def materialise(hands: Tensor, tids: Tensor, *, dt: DeviceTable | None = None) -> Tensor:
    """``[B, K, 56]`` bool: the cards each template takes out of its hand.

    The inverse of affordability.  ``POS[m, v]`` says which copies of value *v*
    the template consumes, ``copy_index`` says which copy each held card is, and
    the taken set is one shift-and-test.  Two families need more:

    * straight-flush bombs carry explicit cards, because suit is their identity;
    * the swapped straight variant moves one value's pick to its second copy —
      the lowest window rank that has one, exactly as ``get_moves`` picks it.

    Padding slots (``tids < 0``) come back empty.

    Every intermediate here is ``[B, K, 56]``, so this is the one step whose cost
    is the *padded* width rather than the real one: call it on a block compacted
    to the batch's own maximum, not to :data:`K_DEFAULT`.
    """
    dt = get_device_table(hands.device) if dt is None else dt
    squeeze = tids.dim() == 1
    if squeeze:
        tids = tids.unsqueeze(1)

    safe = tids.clamp(min=0).long()                                 # [B, K]
    counts = _counts(hands, dt)
    copy_index = (hands.to(dt.dtype) @ dt.lower_same_value).to(torch.int16)

    bits = dt.pos[safe]                                             # [B, K, 17]
    # Where the swap lands: the lowest rank of the window with a second copy.
    # ``argmax`` over a 0/1 row returns the first hit, which is that rank — and a
    # swapped row is only ever *selected* when such a rank exists, so the all-zero
    # fallback of 0 is only reached on rows the ``where`` below discards anyway.
    reachable = (dt.take_gt0[safe] & (counts >= 2).unsqueeze(1)).to(torch.int8)
    swap_at = reachable.argmax(dim=-1, keepdim=True)                # [B, K, 1]
    swapped = bits.scatter(-1, swap_at, torch.full_like(swap_at, 2, dtype=bits.dtype))
    bits = torch.where(dt.variant_swapped[safe].unsqueeze(-1), swapped, bits)

    per_card = bits[..., dt.card_value]                             # [B, K, 56]
    taken = hands.unsqueeze(1) & (
        (torch.bitwise_right_shift(per_card, copy_index.unsqueeze(1)) & 1) != 0)

    taken = torch.where(
        dt.needs_card_mask[safe].unsqueeze(-1), dt.card_mask[safe], taken)
    taken &= (tids >= 0).unsqueeze(-1)
    return taken.squeeze(1) if squeeze else taken


def candidate_fields(tids: Tensor, *, dt: DeviceTable | None = None) -> dict[str, Tensor]:
    """The CanonicalAction scalars of each candidate, gathered from the table.

    Everything except the cards, which :func:`materialise` produces, and the
    dragon recipient, which is not part of a play decision at all.
    """
    dt = get_device_table(tids.device) if dt is None else dt
    safe = tids.clamp(min=0).long()
    return {
        name: getattr(dt, name)[safe]
        for name in ("combo_type", "combo_rank", "combo_length", "phoenix_role",
                     "phoenix_substitute_rank", "mahjong_wish")
    }


# ------------------------------------------------------ host-side debug tools
#
# These leave the device and are not part of any hot path.  They exist so a
# divergence can be read as CanonicalActions rather than as row numbers.

def decode_round(cards: Tensor, tids: Tensor, row: int,
                 *, dt: DeviceTable | None = None) -> list[CanonicalAction]:
    """The CanonicalActions of one round, from a ``[B, K, 56]`` card block.

    One host transfer per round, then numpy: a per-candidate ``torch.nonzero``
    costs more than the whole enumeration it is checking, which matters because
    this is what the differential tests call a few million times.
    """
    dt = get_device_table(tids.device) if dt is None else dt
    ids = tids[row]
    fields = {name: value.cpu().numpy()
              for name, value in candidate_fields(ids, dt=dt).items()}
    taken = cards[row].cpu().numpy()
    return [
        CanonicalAction(
            cards=tuple(int(i) for i in np.flatnonzero(taken[slot])),
            combo_type=int(fields["combo_type"][slot]),
            combo_length=int(fields["combo_length"][slot]),
            combo_rank=int(fields["combo_rank"][slot]),
            phoenix_role=int(fields["phoenix_role"][slot]),
            phoenix_substitute_rank=int(fields["phoenix_substitute_rank"][slot]),
            mahjong_wish=int(fields["mahjong_wish"][slot]),
            dragon_recipient=-1,
        )
        for slot in np.flatnonzero(ids.cpu().numpy() >= 0)
    ]


def duplicate_rounds(cards: Tensor, tids: Tensor,
                     *, dt: DeviceTable | None = None) -> Tensor:
    """``[B]`` bool: rounds offering the same action twice.

    The reference dedups after enumerating and so tolerates collisions; the table
    suppresses them by construction, and this is the assertion that says it did.
    An action is identified by its cards plus its wish — every other field is a
    function of the cards.  The key is exact rather than a hash: 56 card bits and
    a wish in ``-1..14`` fit an int64 with three bits to spare.
    """
    dt = get_device_table(tids.device) if dt is None else dt
    wish = dt.mahjong_wish[tids.clamp(min=0).long()].to(torch.int64) + 1
    power = (1 << torch.arange(N_CARDS, device=tids.device, dtype=torch.int64))
    key = (cards.to(torch.int64) * power).sum(-1) * 16 + wish

    # Padding must never collide with anything, including other padding.
    slots = torch.arange(tids.shape[1], device=tids.device, dtype=torch.int64)
    key = torch.where(tids >= 0, key, torch.iinfo(torch.int64).max - slots)
    ordered, _ = key.sort(dim=1)
    return (ordered[:, 1:] == ordered[:, :-1]).any(dim=1)
