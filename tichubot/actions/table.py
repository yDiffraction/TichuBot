"""Static move table: the whole universe of playable move *shapes*, built once.

Phase 1 of the on-device roadmap.  Pure Python and NumPy — no torch, no device.
Everything here is a compile-time artefact that the tensor enumerator (Phase 3)
consumes; nothing in this module runs per decision.

The idea
--------
``get_moves`` looks combinatorial but is not: it collapses suit-equivalent moves
onto one canonical representative per rank (the lowest ``CARD_TO_IDX`` copy), so
stripping suit leaves a fixed, small universe of *templates*.  A template says
which copies of which of the 17 values it consumes:

    POS[m, v]  bitmask over copy positions 0..3 of value v that the move takes
    TAKE[m, v] how many copies of v the hand must hold  = (highest bit of POS)+1

"Can this hand afford template m" is then ``all(counts >= TAKE[m])``, which has
the matmul form the roadmap describes (see :meth:`MoveTable.y_matrix`).
Materialising the cards is the mirror image: take the POS-th copies of each
value out of the hand, in ``CARD_TO_IDX`` order.

Three families do not fit that mould, and each is flagged rather than fudged:

* **Singles** are suit-specific in the reference — holding G5 and S5 yields two
  distinct actions (``engine.py:472``), unlike pairs and triples.  They are
  represented positionally (``the k-th copy I hold of this rank``), which is one
  template per (value, copy) pair = 56, and reproduces the reference exactly.
* **Straight-flush bombs** are the one family where suit *is* the identity, so
  those 180 templates carry an explicit ``[56]`` card mask and are affordable
  iff that mask is a submask of the hand.  ``needs_card_mask`` marks them.
* **Plain straights** may come out monochrome, because the canonical pick is the
  lowest-index copy and an all-``G`` run is common.  ``detect_combo`` then reads
  them as a straight-flush bomb, and the reference answers by additionally
  offering a suit-swapped variant.  Every straight window therefore gets two
  rows: ``variant=0`` (plain, *suppressed* when the picks are monochrome — the
  card set it would produce is already covered by the bomb template) and
  ``variant=1`` (the swap, affordable *only* when monochrome and some window
  rank holds a second copy).  See :func:`affordable_template_ids`.

Fields are never hand-derived: every template synthesises a concrete card list
and hands it to ``_move_to_canonical`` / ``canonical_to_vector``, so the table is
by construction consistent with ``detect_combo`` and ``CanonicalAction`` — the
Phoenix-extended straight's ``min(14, max(ris) + 1)`` rank included.

Beating the trick
-----------------
``BEAT[trick_type, move_type]`` reduces the whole ``ct == Combo.X`` ladder of
``get_moves`` to one of five comparison rules, and ``beat_rank2`` carries each
template's rank in *half* units so the Phoenix single — worth half a rank above
whatever it was played on — is an ordinary number rather than a branch.  The
trick side supplies ``2 * trick_top_rank(trick)``, the already-resolved rank the
roadmap says to store.

Layout of the emitted arrays is documented on :class:`MoveTable`.  Row 0 is the
pass; rows ``[1, n_base)`` are the wishless templates; rows ``[n_base, M)`` are
the Mahjong-wish expansions, which differ from their base only in
``mahjong_wish`` and the wish block of the feature tail.
"""
from __future__ import annotations

import hashlib
import importlib
from dataclasses import dataclass, fields, replace
from functools import cache
from pathlib import Path

import numpy as np

from tichubot.actions.canonical import PASS_ACTION, CanonicalAction
from tichubot.actions.encode import canonical_to_vector
# The roadmap is explicit that the table must be built by running the CPU code
# rather than by re-deriving combo_rank / phoenix_substitute_rank here, so the
# enumerator's private converter is the intended dependency.
from tichubot.actions.enumerate import _move_to_canonical
from tichubot.game.cards import (
    CARD_ORDER,
    CARD_TO_IDX,
    ORDER,
    ORDER2,
    RANK_TO_RI,
    SPECIAL_CARDS,
    SUITS,
    VALUE_ORDER,
    VALUE_TO_IDX,
    WISH_RANKS,
    card_rank,
)
from tichubot.data.schema import ACTION_DIM, ACT_CARDS_SLICE

__all__ = [
    "MoveTable",
    "build_move_table",
    "get_move_table",
    "affordable_template_ids",
    "instantiate",
    "lead_actions",
    "follow_actions",
    "template_beats",
    "value_counts",
    "CARD_VALUE",
    "N_VALUES",
    "FEATURE_TAIL",
    "FAMILY_NAMES",
]

# --------------------------------------------------------------------- layout

N_VALUES = len(VALUE_ORDER)          # 17
N_CARDS = len(CARD_ORDER)            # 56
MAX_COPIES = 4                       # copies of any one value in the deck
FEATURE_TAIL = ACTION_DIM - ACT_CARDS_SLICE.stop   # 34 non-card action dims

# Value index of each card, i.e. which of the 17 VALUE_ORDER buckets it lands in.
CARD_VALUE = np.array(
    [VALUE_TO_IDX[card_rank(c)] for c in CARD_ORDER], dtype=np.int8
)

V_MA = VALUE_TO_IDX["Ma"]
V_PH = VALUE_TO_IDX["Ph"]

# Template families.  The order is also the order ids are handed out in.
FAM_PASS, FAM_SINGLE, FAM_PAIR, FAM_TRIPLE, FAM_BOMB4 = 0, 1, 2, 3, 4
FAM_FULL_HOUSE, FAM_STRAIGHT, FAM_PAIR_STRAIGHT, FAM_BOMB_STRAIGHT = 5, 6, 7, 8
FAMILY_NAMES = (
    "pass", "single", "pair", "triple", "bomb4",
    "full_house", "straight", "pair_straight", "bomb_straight",
)

# Straight variants — see the module docstring.
VARIANT_PLAIN = 0
VARIANT_SWAPPED = 1

# Comparison rules in the 9x9 beat matrix.
BEAT_NEVER = 0
BEAT_ALWAYS = 1
BEAT_HIGHER_RANK = 2
BEAT_SAME_LEN_HIGHER_RANK = 3
BEAT_LONGER_OR_HIGHER = 4
BEAT_RULE_NAMES = ("never", "always", "higher_rank", "same_len_higher_rank",
                   "longer_or_higher")

# Combo-type ids, as CanonicalAction numbers them.
CT_PASS, CT_SINGLE, CT_PAIR, CT_TRIPLE, CT_FULL_HOUSE = 0, 1, 2, 3, 4
CT_STRAIGHT, CT_PAIR_STRAIGHT, CT_BOMB4, CT_BOMB_STRAIGHT = 5, 6, 7, 8
N_COMBO_TYPES = 9

# ORDER indices that can appear in a straight (Ma=1 .. A=14).  Same numbers as
# the VALUE_ORDER indices for those ranks, which is what lets TAKE be indexed by
# ORDER index directly for everything except Hu/Ph.
STRAIGHT_RIS = tuple(range(1, 15))
RANKS_13 = tuple(ORDER2)             # "2".."A", the suited ranks
MIN_STRAIGHT = 5

TABLE_VERSION = 1


# ---------------------------------------------------------------- the artefact

@dataclass(frozen=True)
class MoveTable:
    """Every move shape in the game, as static arrays.

    ``M`` rows.  Row 0 is the pass; ``[1, n_base)`` are wishless templates;
    ``[n_base, M)`` are Mahjong-wish expansions of the Ma-bearing bases.
    """

    # Cards the template consumes.
    take: np.ndarray                 # [M, 17] int8   copies of each value needed
    pos: np.ndarray                  # [M, 17] uint8  bitmask of copy positions
    card_mask: np.ndarray            # [M, 56] bool   explicit cards (SF bombs)
    needs_card_mask: np.ndarray      # [M] bool       use card_mask, not pos/take

    # CanonicalAction fields, straight off _move_to_canonical.
    combo_type: np.ndarray           # [M] int8
    combo_rank: np.ndarray           # [M] int8
    combo_length: np.ndarray         # [M] int8
    phoenix_role: np.ndarray         # [M] int8
    phoenix_substitute_rank: np.ndarray  # [M] int8
    mahjong_wish: np.ndarray         # [M] int8       ORDER index, -1 = no wish

    # Derived helpers.
    beat_rank2: np.ndarray           # [M] int16  2*combo_rank; Phoenix single 29
    family: np.ndarray               # [M] int8   FAM_*
    variant: np.ndarray              # [M] int8   VARIANT_*
    base_id: np.ndarray              # [M] int32  wishless row this came from
    wish_rows: np.ndarray            # [n_base, 15] int32  base -> wish rows, -1
    feat34: np.ndarray               # [M, 34] float32  action vector dims 56:90
    beat: np.ndarray                 # [9, 9] int8      BEAT[trick_ct, move_ct]

    source_hash: str

    def __len__(self) -> int:
        return int(self.take.shape[0])

    @property
    def n_base(self) -> int:
        """Number of wishless rows, pass included."""
        return int(self.wish_rows.shape[0])

    def y_matrix(self, dtype=np.float16) -> np.ndarray:
        """``Y[m, 5*v + k] = 1`` iff ``take[m, v] == k`` — the [M, 85] factor.

        Paired with ``X[b, 5*v + k] = 1 iff counts[b, v] >= k``, ``X @ Y.T``
        counts satisfied values per template, so ``== 17`` is affordability.
        Rows with ``needs_card_mask`` are a *necessary* condition only; their
        real test is the submask check against :attr:`card_mask`.
        """
        m = len(self)
        y = np.zeros((m, N_VALUES * (MAX_COPIES + 1)), dtype=dtype)
        rows = np.repeat(np.arange(m), N_VALUES)
        vals = np.tile(np.arange(N_VALUES), m)
        y[rows, vals * (MAX_COPIES + 1) + self.take.reshape(-1)] = 1
        return y

    def describe(self, tid: int) -> str:
        """One-line human description of a row — for test failure messages."""
        if self.needs_card_mask[tid]:
            taken = [CARD_ORDER[i] for i in np.flatnonzero(self.card_mask[tid])]
        else:
            taken = [
                f"{VALUE_ORDER[v]}x{int(self.pos[tid, v]).bit_count()}"
                for v in range(N_VALUES)
                if self.pos[tid, v]
            ]
        wish = int(self.mahjong_wish[tid])
        return (
            f"#{tid} {FAMILY_NAMES[int(self.family[tid])]}"
            f"{'/swap' if self.variant[tid] else ''} "
            f"[{' '.join(taken)}] ct={int(self.combo_type[tid])} "
            f"rank={int(self.combo_rank[tid])} len={int(self.combo_length[tid])} "
            f"ph={int(self.phoenix_role[tid])}/"
            f"{int(self.phoenix_substitute_rank[tid])} "
            f"wish={ORDER[wish] if wish > 0 else '-'}"
        )


# ------------------------------------------------------------- draft templates

@dataclass(frozen=True)
class _Draft:
    """A template under construction, before ids and fields are assigned."""

    picks: tuple[tuple[int, int], ...]   # (value index, copy position)
    family: int
    synth: tuple[str, ...]               # concrete cards, for field derivation
    variant: int = VARIANT_PLAIN
    cards: tuple[int, ...] = ()          # explicit card ids (SF bombs only)

    @property
    def key(self):
        """Identity for dedup.

        ``get_moves`` produces genuine collisions the reference tolerates
        because ``enumerate_legal_actions`` ends with a dedup pass — a Phoenix
        at the bottom of one straight window is the same move as a Phoenix at
        the top of the next, and a Phoenix-triple full house names the same five
        cards read from either rank.  The table must not emit those twice, so
        they collapse here, by construction.
        """
        if self.cards:
            return ("cards", self.cards)
        return ("picks", tuple(sorted(self.picks)), self.variant)


def _synth(value_idx: int, copy_pos: int) -> str:
    """A concrete card standing in for "copy *copy_pos* of this value"."""
    name = VALUE_ORDER[value_idx]
    if name in SPECIAL_CARDS:
        return name
    return SUITS[copy_pos] + name


def _copies(value_idx: int, n: int) -> tuple[tuple[int, int], ...]:
    """The lowest *n* copies of a value — the canonical pick ``get_moves`` makes."""
    return tuple((value_idx, k) for k in range(n))


def _generate_drafts() -> list[_Draft]:
    """Enumerate every template family, mirroring ``Tichu.get_moves``."""
    out: list[_Draft] = []

    # ---- pass ----
    # Always "affordable"; whether it is *legal* is decided by the driver after
    # the wish filter, exactly as enumerate_legal_actions does it.
    out.append(_Draft(picks=(), family=FAM_PASS, synth=()))

    # ---- singles: one per physical card (engine.py:472) ----
    for idx, card in enumerate(CARD_ORDER):
        v = int(CARD_VALUE[idx])
        copy_pos = 0 if card in SPECIAL_CARDS else SUITS.index(card[0])
        out.append(_Draft(picks=((v, copy_pos),), family=FAM_SINGLE, synth=(card,)))

    # ---- pairs / triples / four-bombs ----
    for rank in RANKS_13:
        v = VALUE_TO_IDX[rank]
        out.append(_Draft(
            picks=_copies(v, 2), family=FAM_PAIR,
            synth=(_synth(v, 0), _synth(v, 1)),
        ))
        out.append(_Draft(
            picks=((v, 0), (V_PH, 0)), family=FAM_PAIR,
            synth=(_synth(v, 0), "Ph"),
        ))
        out.append(_Draft(
            picks=_copies(v, 3), family=FAM_TRIPLE,
            synth=(_synth(v, 0), _synth(v, 1), _synth(v, 2)),
        ))
        out.append(_Draft(
            picks=((v, 0), (v, 1), (V_PH, 0)), family=FAM_TRIPLE,
            synth=(_synth(v, 0), _synth(v, 1), "Ph"),
        ))
        out.append(_Draft(
            picks=_copies(v, 4), family=FAM_BOMB4,
            synth=tuple(_synth(v, k) for k in range(4)),
        ))

    # ---- full houses ----
    for tri in RANKS_13:
        tv = VALUE_TO_IDX[tri]
        triples = [
            (_copies(tv, 3), tuple(_synth(tv, k) for k in range(3))),
            (((tv, 0), (tv, 1), (V_PH, 0)), (_synth(tv, 0), _synth(tv, 1), "Ph")),
        ]
        for t_picks, t_synth in triples:
            ph_spent = "Ph" in t_synth
            for pair in RANKS_13:
                if pair == tri:
                    continue
                pv = VALUE_TO_IDX[pair]
                out.append(_Draft(
                    picks=t_picks + _copies(pv, 2), family=FAM_FULL_HOUSE,
                    synth=t_synth + (_synth(pv, 0), _synth(pv, 1)),
                ))
                if not ph_spent:
                    out.append(_Draft(
                        picks=t_picks + ((pv, 0), (V_PH, 0)),
                        family=FAM_FULL_HOUSE,
                        synth=t_synth + (_synth(pv, 0), "Ph"),
                    ))

    # ---- straights ----
    for start in STRAIGHT_RIS:
        for length in range(MIN_STRAIGHT, 15 - start + 1):
            window = tuple(range(start, start + length))
            plain_picks = tuple((ri, 0) for ri in window)
            # Suits rotate so the synthesised cards read as a plain straight and
            # not as a straight-flush bomb.
            plain_synth = tuple(_synth(ri, i % len(SUITS)) for i, ri in enumerate(window))
            out.append(_Draft(
                picks=plain_picks, family=FAM_STRAIGHT, synth=plain_synth,
            ))
            if start > V_MA:
                # A window containing the Mahjong can never come out monochrome
                # ("Ma"[0] is not a suit), so it needs no swapped twin.
                out.append(_Draft(
                    picks=plain_picks, family=FAM_STRAIGHT, synth=plain_synth,
                    variant=VARIANT_SWAPPED,
                ))
            for slot in range(length):
                # One row covers both readings: the Phoenix filling a rank the
                # hand is missing, and the Phoenix standing in for one it holds
                # but wants to keep.  Both need every *other* rank in the window.
                rest = tuple(ri for i, ri in enumerate(window) if i != slot)
                out.append(_Draft(
                    picks=tuple((ri, 0) for ri in rest) + ((V_PH, 0),),
                    family=FAM_STRAIGHT,
                    synth=tuple(
                        "Ph" if i == slot else _synth(ri, i % len(SUITS))
                        for i, ri in enumerate(window)
                    ),
                ))

    # ---- pair straights ----
    # Ma is a special card and is skipped by gen_pair_straights, so windows run
    # over ranks 2..A only.
    for start in range(VALUE_TO_IDX["2"], 15):
        for n_pairs in range(2, 15):
            window = tuple(range(start, start + n_pairs))
            if window[-1] > 14:
                break
            for slot in (None, *window):
                picks: tuple[tuple[int, int], ...] = ()
                synth: tuple[str, ...] = ()
                for ri in window:
                    if ri == slot:
                        picks += ((ri, 0), (V_PH, 0))
                        synth += (_synth(ri, 0), "Ph")
                    else:
                        picks += _copies(ri, 2)
                        synth += (_synth(ri, 0), _synth(ri, 1))
                out.append(_Draft(
                    picks=picks, family=FAM_PAIR_STRAIGHT, synth=synth,
                ))

    # ---- straight-flush bombs: suit is the identity ----
    for suit in SUITS:
        for lo in range(len(RANKS_13)):
            for length in range(MIN_STRAIGHT, len(RANKS_13) - lo + 1):
                ranks = RANKS_13[lo:lo + length]
                cards = tuple(suit + r for r in ranks)
                out.append(_Draft(
                    picks=tuple((VALUE_TO_IDX[r], 0) for r in ranks),
                    family=FAM_BOMB_STRAIGHT,
                    synth=cards,
                    cards=tuple(sorted(CARD_TO_IDX[c] for c in cards)),
                ))

    return out


# ------------------------------------------------------------------- the build

def _beat_matrix() -> np.ndarray:
    """The 9x9 rule table behind the ``ct == Combo.X`` ladder of get_moves.

    Rows are the trick's combo type (0 = no trick, i.e. a free lead), columns
    the candidate's.  Column 0 (pass) is NEVER throughout: the pass is appended
    by the driver after the wish filter, because its legality depends on the
    enumeration result rather than on beating anything.
    """
    beat = np.full((N_COMBO_TYPES, N_COMBO_TYPES), BEAT_NEVER, dtype=np.int8)

    # Free lead — everything playable, nothing to beat.
    beat[0, CT_SINGLE:] = BEAT_ALWAYS

    # Same type, higher rank.  Length is implied by the type for these four.
    for ct in (CT_SINGLE, CT_PAIR, CT_TRIPLE, CT_FULL_HOUSE):
        beat[ct, ct] = BEAT_HIGHER_RANK
    # Straights and pair straights must match the trick's length exactly.
    for ct in (CT_STRAIGHT, CT_PAIR_STRAIGHT):
        beat[ct, ct] = BEAT_SAME_LEN_HIGHER_RANK
    # Any bomb beats any non-bomb.
    beat[CT_SINGLE:CT_BOMB4, CT_BOMB4] = BEAT_ALWAYS
    beat[CT_SINGLE:CT_BOMB4, CT_BOMB_STRAIGHT] = BEAT_ALWAYS
    # Four-bomb on four-bomb by rank; any straight flush beats a four-bomb.
    beat[CT_BOMB4, CT_BOMB4] = BEAT_HIGHER_RANK
    beat[CT_BOMB4, CT_BOMB_STRAIGHT] = BEAT_ALWAYS
    # Straight flushes compare length first, then rank.  Nothing else touches one.
    beat[CT_BOMB_STRAIGHT, CT_BOMB_STRAIGHT] = BEAT_LONGER_OR_HIGHER
    return beat


def _action_of(draft: _Draft) -> CanonicalAction:
    if draft.family == FAM_PASS:
        return PASS_ACTION
    return _move_to_canonical(list(draft.synth))


def build_move_table() -> MoveTable:
    """Build the table from scratch.  A few seconds; use :func:`get_move_table`."""
    drafts: list[_Draft] = []
    seen: dict[tuple, int] = {}
    for draft in _generate_drafts():
        if draft.key in seen:
            continue
        seen[draft.key] = len(drafts)
        drafts.append(draft)

    n_base = len(drafts)
    actions = [_action_of(d) for d in drafts]

    # Mahjong-wish expansion: enumerate_legal_actions turns every Ma-bearing
    # move into one action per wish rank plus one for making no wish at all.
    wish_ris = [RANK_TO_RI[r] for r in WISH_RANKS]
    wish_rows = np.full((n_base, 1 + len(wish_ris)), -1, dtype=np.int32)
    wish_rows[:, 0] = np.arange(n_base, dtype=np.int32)
    base_of: list[int] = list(range(n_base))
    for base in range(n_base):
        if not any(v == V_MA for v, _ in drafts[base].picks):
            continue
        for col, ri in enumerate(wish_ris, start=1):
            wish_rows[base, col] = len(drafts)
            drafts.append(drafts[base])
            actions.append(replace(actions[base], mahjong_wish=ri))
            base_of.append(base)

    m = len(drafts)
    take = np.zeros((m, N_VALUES), dtype=np.int8)
    pos = np.zeros((m, N_VALUES), dtype=np.uint8)
    card_mask = np.zeros((m, N_CARDS), dtype=bool)
    needs_mask = np.zeros(m, dtype=bool)
    feat34 = np.zeros((m, FEATURE_TAIL), dtype=np.float32)
    scalars = {
        name: np.zeros(m, dtype=np.int8) for name in (
            "combo_type", "combo_rank", "combo_length",
            "phoenix_role", "phoenix_substitute_rank", "mahjong_wish",
        )
    }
    beat_rank2 = np.zeros(m, dtype=np.int16)
    family = np.zeros(m, dtype=np.int8)
    variant = np.zeros(m, dtype=np.int8)

    for tid, (draft, action) in enumerate(zip(drafts, actions)):
        for v, copy_pos in draft.picks:
            pos[tid, v] |= np.uint8(1 << copy_pos)
            take[tid, v] = max(int(take[tid, v]), copy_pos + 1)
        if draft.cards:
            needs_mask[tid] = True
            card_mask[tid, list(draft.cards)] = True
            # Suit is the identity here, so the positional pick is meaningless;
            # keep TAKE as the (necessary, not sufficient) count requirement and
            # zero POS so no one materialises from it by accident.
            pos[tid] = 0
        for name, arr in scalars.items():
            arr[tid] = getattr(action, name)
        family[tid] = draft.family
        variant[tid] = draft.variant
        feat34[tid] = canonical_to_vector(action)[ACT_CARDS_SLICE.stop:]

        # Half-rank units: the Phoenix played as a single is worth half a rank
        # above whatever it was played on, so it beats an Ace and loses to the
        # Dragon.  Everything else is an ordinary doubled ORDER index.
        rank2 = 2 * int(action.combo_rank)
        if action.combo_type == CT_SINGLE and action.phoenix_role == 1:
            rank2 = 2 * RANK_TO_RI["A"] + 1
        beat_rank2[tid] = rank2

        # Consistency: the shape the table stores must be the shape the
        # reference read off the synthesised cards.
        n_taken = (
            int(card_mask[tid].sum()) if needs_mask[tid]
            else sum(int(pos[tid, v]).bit_count() for v in range(N_VALUES))
        )
        assert n_taken == len(draft.synth) == int(action.combo_length), (
            f"template {tid} shape mismatch: {draft}"
        )

    table = MoveTable(
        take=take,
        pos=pos,
        card_mask=card_mask,
        needs_card_mask=needs_mask,
        beat_rank2=beat_rank2,
        family=family,
        variant=variant,
        base_id=np.array(base_of, dtype=np.int32),
        wish_rows=wish_rows,
        feat34=feat34,
        beat=_beat_matrix(),
        source_hash=_source_hash(),
        **scalars,
    )
    return table


# ------------------------------------------------------------------ .npz cache

_SOURCE_MODULES = (
    "tichubot.game.cards",
    "tichubot.game.engine",
    "tichubot.data.schema",
    "tichubot.actions.canonical",
    "tichubot.actions.encode",
    "tichubot.actions.enumerate",
    "tichubot.actions.phoenix",
    __name__,
)

CACHE_DIR = Path(__file__).with_name("_cache")


def _source_hash() -> str:
    """Hash every source the table's contents depend on.

    A table built by stale code is the worst failure mode available here,
    because nothing about it looks wrong.  Keying the cache file on the sources
    makes an edit to any rule a cache miss rather than a silent divergence.
    """
    h = hashlib.sha256()
    h.update(f"v{TABLE_VERSION}\n".encode())
    for name in _SOURCE_MODULES:
        module = importlib.import_module(name)
        h.update(Path(module.__file__).read_bytes())
    return h.hexdigest()[:16]


def _cache_path(source_hash: str) -> Path:
    return CACHE_DIR / f"move_table_{source_hash}.npz"


def _save(table: MoveTable, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        f.name: getattr(table, f.name)
        for f in fields(table) if f.name != "source_hash"
    }
    # np.savez_compressed appends ".npz" unless the name already ends in it, so
    # the temp name has to keep the extension last.
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, source_hash=np.array(table.source_hash), **arrays)
    tmp.replace(path)


def _load(path: Path, source_hash: str) -> MoveTable | None:
    try:
        with np.load(path) as data:
            if str(data["source_hash"]) != source_hash:
                return None
            kwargs = {
                f.name: data[f.name]
                for f in fields(MoveTable) if f.name != "source_hash"
            }
    except (OSError, ValueError, KeyError):
        return None
    return MoveTable(source_hash=source_hash, **kwargs)


@cache
def get_move_table(*, use_cache: bool = True) -> MoveTable:
    """The move table, built once per process and cached to ``.npz`` on disk."""
    source_hash = _source_hash()
    if use_cache:
        cached = _load(_cache_path(source_hash), source_hash)
        if cached is not None:
            return cached
    table = build_move_table()
    if use_cache:
        try:
            _save(table, _cache_path(source_hash))
        except OSError:
            pass  # read-only install: rebuilding each process is only slow
    return table


# ------------------------------------------------- plain-Python reference paths
#
# Phase 3 reimplements all of this in tensors.  These versions exist so the
# table can be tested against enumerate_legal_actions *before* any tensor code
# exists, which is what isolates table bugs from tensor bugs.

def value_counts(hand: list[str]) -> np.ndarray:
    """Copies of each of the 17 values in *hand*.  [17] int8, 0..4."""
    counts = np.zeros(N_VALUES, dtype=np.int8)
    for card in hand:
        counts[CARD_VALUE[CARD_TO_IDX[card]]] += 1
    return counts


def _by_value(hand: list[str]) -> list[list[str]]:
    """Cards of each value, in CARD_TO_IDX order — the canonical pick order."""
    buckets: list[list[str]] = [[] for _ in range(N_VALUES)]
    for card in sorted(hand, key=CARD_TO_IDX.__getitem__):
        buckets[CARD_VALUE[CARD_TO_IDX[card]]].append(card)
    return buckets


def _straight_window(table: MoveTable, tid: int) -> list[int]:
    """ORDER indices of the ranks a straight template spans, ascending."""
    return [v for v in STRAIGHT_RIS if table.take[tid, v] > 0]


def affordable_template_ids(hand: list[str]) -> list[int]:
    """Every template *hand* can pay for, ignoring trick and wish.

    The pass is excluded: it is not something a hand affords.
    """
    table = get_move_table()
    counts = value_counts(hand)
    ok = np.all(counts[None, :] >= table.take, axis=1)
    ok[table.family == FAM_PASS] = False

    # Straight-flush bombs: suit is the identity, so it is a submask test.
    present = np.zeros(N_CARDS, dtype=bool)
    present[[CARD_TO_IDX[c] for c in hand]] = True
    explicit = table.needs_card_mask
    ok[explicit] &= ~(table.card_mask[explicit] & ~present).any(axis=1)

    # Plain straights: the canonical picks may come out monochrome, in which
    # case detect_combo reads them as a bomb.  Suppress the plain row (the bomb
    # template already covers that card set) and enable the swapped twin.
    buckets = _by_value(hand)
    straights = np.flatnonzero(
        ok & (table.family == FAM_STRAIGHT) & (table.phoenix_role == 0)
    )
    for tid in straights:
        window = _straight_window(table, int(tid))
        picks = [buckets[v][0] for v in window]
        monochrome = len({c[0] for c in picks}) == 1
        if table.variant[tid] == VARIANT_PLAIN:
            ok[tid] = not monochrome
        else:
            ok[tid] = monochrome and any(len(buckets[v]) > 1 for v in window)

    return [int(t) for t in np.flatnonzero(ok)]


def instantiate(tid: int, hand: list[str]) -> CanonicalAction:
    """Turn template *tid* into a CanonicalAction against a concrete *hand*."""
    table = get_move_table()
    if table.family[tid] == FAM_PASS:
        return PASS_ACTION

    if table.needs_card_mask[tid]:
        card_ids = [int(i) for i in np.flatnonzero(table.card_mask[tid])]
    else:
        buckets = _by_value(hand)
        swap_at = -1
        if table.variant[tid] == VARIANT_SWAPPED:
            # The reference swaps the lowest window rank that has a second copy,
            # so the straight stops being monochrome (engine.py:383-392).
            window = _straight_window(table, tid)
            swap_at = next(v for v in window if len(buckets[v]) > 1)
        card_ids = []
        for v in range(N_VALUES):
            bits = int(table.pos[tid, v])
            for k in range(MAX_COPIES):
                if bits >> k & 1:
                    card_ids.append(CARD_TO_IDX[buckets[v][k + (v == swap_at)]])

    return CanonicalAction(
        cards=tuple(sorted(card_ids)),
        combo_type=int(table.combo_type[tid]),
        combo_length=int(table.combo_length[tid]),
        combo_rank=int(table.combo_rank[tid]),
        phoenix_role=int(table.phoenix_role[tid]),
        phoenix_substitute_rank=int(table.phoenix_substitute_rank[tid]),
        mahjong_wish=int(table.mahjong_wish[tid]),
        dragon_recipient=-1,
    )


def template_beats(
    tid: int,
    trick_type: int,
    trick_rank2: int = 0,
    trick_length: int = 0,
) -> bool:
    """Does template *tid* beat the trick, per the 9x9 rule matrix?

    *trick_type* is 0 for a free lead.  *trick_rank2* is twice the *resolved*
    top rank — ``2 * trick_top_rank(trick)``, which is what makes a Phoenix on
    top compare as half a rank above the card underneath it.
    """
    table = get_move_table()
    rule = int(table.beat[trick_type, table.combo_type[tid]])
    if rule == BEAT_NEVER:
        return False
    if rule == BEAT_ALWAYS:
        return True
    rank2 = int(table.beat_rank2[tid])
    if rule == BEAT_HIGHER_RANK:
        return rank2 > trick_rank2
    length = int(table.combo_length[tid])
    if rule == BEAT_SAME_LEN_HIGHER_RANK:
        return length == trick_length and rank2 > trick_rank2
    if rule == BEAT_LONGER_OR_HIGHER:
        return length > trick_length or (
            length == trick_length and rank2 > trick_rank2
        )
    raise AssertionError(f"unknown beat rule {rule}")


def lead_actions(hand: list[str]) -> list[CanonicalAction]:
    """Table-driven legal actions for a free lead — the Phase 1 oracle target."""
    return [instantiate(tid, hand) for tid in affordable_template_ids(hand)]


def follow_actions(
    hand: list[str],
    trick_type: int,
    trick_rank2: int,
    trick_length: int,
) -> list[CanonicalAction]:
    """Table-driven legal plays against a trick.  Excludes the pass.

    The pass and the Mahjong-wish restriction are the driver's job (Phase 3):
    both depend on the enumeration result rather than on any one candidate.
    """
    return [
        instantiate(tid, hand)
        for tid in affordable_template_ids(hand)
        if template_beats(tid, trick_type, trick_rank2, trick_length)
    ]
