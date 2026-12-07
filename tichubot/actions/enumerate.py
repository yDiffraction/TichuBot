"""Legal-action enumerator.

Single source of truth used by preprocessing and DataLoader workers.

Two entry points:
  enumerate_legal_actions(tichu, player)
      → used at preprocessing time (Tichu instance available).
  enumerate_legal_actions_from_state(state_vec)
      → used at worker time (decodes hand + trick info from the state vector).

Both return the same sorted list of CanonicalAction objects.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from tichubot.game.cards import (
    CARD_ORDER,
    CARD_TO_IDX,
    ORDER,
    STRAIGHT_RANKS,
    SUITS,
    WISH_RANKS,
    card_rank,
)
from tichubot.game.engine import Combo, Tichu, detect_combo
from tichubot.actions.canonical import CanonicalAction, PASS_ACTION
from tichubot.actions.phoenix import phoenix_substitute_rank


_CT_MAP = {
    Combo.SINGLE:        1,
    Combo.PAIR:          2,
    Combo.TRIPLE:        3,
    Combo.FULL_HOUSE:    4,
    Combo.STRAIGHT:      5,
    Combo.PAIR_STRAIGHT: 6,
    Combo.BOMB:          7,
    Combo.BOMB_STRAIGHT: 8,
}


def _move_to_canonical(
    move: list[str],
    *,
    mahjong_wish: int = -1,
) -> CanonicalAction:
    """Convert a raw card-string list to a CanonicalAction."""
    return _canonical_cached(tuple(move), mahjong_wish)


# The same few thousand (move, wish) pairs recur across every round of self-play
# — a pair of Kings is a pair of Kings — and each miss re-runs detect_combo on a
# move get_moves has already classified.  CanonicalAction is frozen, so handing
# the same instance to several callers is safe.
@lru_cache(maxsize=200_000)
def _canonical_cached(move_t: tuple[str, ...], mahjong_wish: int) -> CanonicalAction:
    move = list(move_t)
    ct, top_ri, top_len = detect_combo(move)
    ct_idx = _CT_MAP[ct]

    card_indices = tuple(sorted(CARD_TO_IDX[c] for c in move))

    has_ph = "Ph" in move
    if has_ph:
        ph_role = 1 if (len(move) == 1 and move[0] == "Ph") else 2
        ph_sub = phoenix_substitute_rank(move, ct)
        if ph_sub < 0:
            ph_sub = -1
    else:
        ph_role = 0
        ph_sub = -1

    return CanonicalAction(
        cards=card_indices,
        combo_type=ct_idx,
        combo_length=top_len,
        combo_rank=top_ri,
        phoenix_role=ph_role,
        phoenix_substitute_rank=ph_sub,
        mahjong_wish=mahjong_wish,
        dragon_recipient=-1,
    )


# -1 first: making a wish is optional, and "played the Mahjong, wished nothing"
# is the commonest Mahjong play of all.  Without it every wishless Mahjong in a
# game log fails to match any enumerated action.
_WISH_OPTIONS = [-1] + [ORDER.index(r) for r in WISH_RANKS]


def _expand_actions(
    raw_moves: list[list[str]],
    has_mahjong: bool,
) -> list[CanonicalAction]:
    """Expand raw move lists into CanonicalActions, one per Mahjong wish."""
    actions: list[CanonicalAction] = []
    for move in raw_moves:
        if has_mahjong and "Ma" in set(move):
            actions.extend(_move_to_canonical(move, mahjong_wish=w) for w in _WISH_OPTIONS)
        else:
            actions.append(_move_to_canonical(move))
    return actions


def enumerate_legal_actions(tichu: Tichu, player: int) -> list[CanonicalAction]:
    """Enumerate all legal CanonicalActions for *player* in deterministic order.

    Includes pass (when not leading).  Expands moves containing the Mahjong into
    one action per wish rank, plus one for making no wish at all.

    The Dragon give-away is deliberately *not* part of the action: it is decided
    when the trick is awarded, not when the Dragon is played, so it cannot be a
    component of the play decision.  See Tichu.player_pass(player, dragon).
    """
    raw_moves = tichu.get_moves(tichu.trick, player)
    has_mahjong = "Ma" in set(tichu.cards[player])
    is_leading = not tichu.trick

    actions = _expand_actions(raw_moves, has_mahjong=has_mahjong)

    if not is_leading:
        wish_must_be_played = bool(tichu.wish) and any(
            card_rank(c) == tichu.wish for m in raw_moves for c in m
        )
        if not wish_must_be_played:
            actions.append(PASS_ACTION)

    # Deduplicate (suit-equivalent cards can produce duplicates in some paths)
    seen: set[CanonicalAction] = set()
    unique: list[CanonicalAction] = []
    for a in actions:
        if a not in seen:
            seen.add(a)
            unique.append(a)

    unique.sort(key=lambda a: a.sort_key())
    return unique


def enumerate_legal_actions_from_state(state_vec: np.ndarray) -> list[CanonicalAction]:
    """Enumerate legal actions from a 245-dim state vector (for DataLoader workers).

    Decodes hand and trick from the state vector, reconstructs a minimal Tichu
    instance, and delegates to enumerate_legal_actions.
    """
    from tichubot.data.schema import (
        HAND_SLICE,
        WISH_SLICE,
        TRICK_TYPE_SLICE,
        TRICK_RANK_SLICE,
        TRICK_LEN_SLICE,
    )

    # Decode hand
    hand_hot = state_vec[HAND_SLICE]
    hand = [CARD_ORDER[i] for i in range(56) if hand_hot[i] > 0.5]

    # Decode wish
    wish_hot = state_vec[WISH_SLICE]
    wish_idx = int(np.argmax(wish_hot))
    wish_val = float(wish_hot[wish_idx])
    wish = WISH_RANKS[wish_idx] if wish_val > 0.5 else ""

    # Decode current trick combo type
    trick_type_hot = state_vec[TRICK_TYPE_SLICE]
    trick_type_idx = int(np.argmax(trick_type_hot))  # 0 = no trick

    tichu = Tichu()
    tichu.cards[0] = hand
    tichu.wish = wish

    if trick_type_idx == 0:
        # Leading — no current trick
        tichu.trick = []
        tichu.trick_owner = 0
    else:
        # Reconstruct a synthetic top-trick card matching type/rank/length
        trick_rank = round(float(state_vec[TRICK_RANK_SLICE].item()) * 15)
        trick_len = max(1, round(float(state_vec[TRICK_LEN_SLICE].item()) * 14))
        tichu.trick = [_synthetic_trick_play(trick_type_idx, trick_rank, trick_len)]
        tichu.trick_owner = 1  # not player 0, so player 0 must follow

    return enumerate_legal_actions(tichu, 0)


# Mapping from trick-type index to Combo enum (for synthetic trick reconstruction)
_IDX_TO_COMBO = {
    1: Combo.SINGLE,
    2: Combo.PAIR,
    3: Combo.TRIPLE,
    4: Combo.FULL_HOUSE,
    5: Combo.STRAIGHT,
    6: Combo.PAIR_STRAIGHT,
    7: Combo.BOMB,
    8: Combo.BOMB_STRAIGHT,
}


def _synthetic_trick_play(trick_type_idx: int, top_ri: int, length: int) -> list[str]:
    """Build a minimal card list that detect_combo will classify correctly.

    Used only to reconstruct trick info from the state vector at worker time.
    The actual card identities don't matter; only combo type/rank/length do.
    """
    ct = _IDX_TO_COMBO.get(trick_type_idx, Combo.SINGLE)
    rank = ORDER[max(1, min(top_ri, 15))] if 1 <= top_ri <= 15 else "2"

    if ct == Combo.SINGLE:
        if rank == "Dr":
            return ["Dr"]
        suit_card = f"G{rank}" if rank not in ("Ma", "Hu", "Ph", "Dr") else rank
        return [suit_card]

    if ct == Combo.PAIR:
        suit_card = f"G{rank}"
        return [suit_card, f"S{rank}"]

    if ct == Combo.TRIPLE:
        suit_card = f"G{rank}"
        return [suit_card, f"S{rank}", f"B{rank}"]

    if ct == Combo.FULL_HOUSE:
        # 3+2 of different ranks
        pair_rank = ORDER[max(1, top_ri - 1)] if top_ri > 1 else ORDER[2]
        return [f"G{rank}", f"S{rank}", f"B{rank}", f"G{pair_rank}", f"S{pair_rank}"]

    if ct in (Combo.STRAIGHT, Combo.BOMB_STRAIGHT):
        # Build a straight ending at top_ri.  A plain straight must cycle suits:
        # five same-suit cards would be detected as a straight-flush bomb.
        suits = ("G",) if ct == Combo.BOMB_STRAIGHT else SUITS
        cards = []
        for k, i in enumerate(range(top_ri - length + 1, top_ri + 1)):
            if 1 <= i <= 14:
                r = ORDER[i]
                cards.append(f"{suits[k % len(suits)]}{r}")
        if len(cards) < length:
            cards = [
                f"{suits[k % len(suits)]}{ORDER[max(2, top_ri - j)]}"
                for k, j in enumerate(range(length - 1, -1, -1))
            ]
        return cards[:length]

    if ct == Combo.PAIR_STRAIGHT:
        pairs = length // 2
        cards = []
        for i in range(top_ri - pairs + 1, top_ri + 1):
            if 1 <= i <= 14:
                r = ORDER[i]
                cards.extend([f"G{r}", f"S{r}"])
        return cards[:length]

    if ct == Combo.BOMB:
        return [f"G{rank}", f"S{rank}", f"B{rank}", f"R{rank}"]

    return [f"G{rank}"]
