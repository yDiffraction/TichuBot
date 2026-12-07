"""Action encoding: CanonicalAction ↔ 90-dim dense vector.

Layout (90 dims):
  0:56   cards_played multi-hot
  56:65  combo_type 9-hot (0=pass,1=single,2=pair,3=triple,4=fh,5=str,6=ps,7=b4,8=bsf)
  65     combo_length / 14
  66     combo_rank / 15
  67     bomb_strength / 15  (same as combo_rank when is_bomb, else 0)
  68:71  phoenix_role 3-hot (0=not_played, 1=single, 2=substituting)
  71     phoenix_substitute_rank / 14  (0 if not substituting)
  72:86  mahjong_wish 14-hot (all-zero if no wish)
  86:88  dragon_recipient 2-hot — now always all-zero, see ACT_DRAGON_SLICE
  88     is_bomb flag
  89     is_pass flag
"""
from functools import lru_cache

import numpy as np

from tichubot.game.cards import (
    CARD_ORDER,
    CARD_TO_IDX,
    ORDER,
    WISH_RANKS,
    WISH_RANK_TO_IDX,
    card_rank,
)
from tichubot.game.engine import Combo, detect_combo
from tichubot.actions.canonical import CanonicalAction, PASS_ACTION
from tichubot.actions.phoenix import phoenix_substitute_rank
from tichubot.data.schema import ACTION_DIM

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


@lru_cache(maxsize=200_000)
def canonical_to_vector(action: CanonicalAction) -> np.ndarray:
    """Build the 90-dim float32 action vector from a CanonicalAction.

    Memoised: self-play re-encodes the same actions thousands of times, and
    CanonicalAction is frozen so it keys a cache directly.  The result is handed
    out read-only rather than copied — every caller either ``np.stack``s it or
    assigns it into a row, both of which copy, and the flag turns any future
    in-place writer into a loud error instead of a poisoned cache entry.
    """
    vec = np.zeros(ACTION_DIM, dtype=np.float32)

    # 0:56 — cards played
    for idx in action.cards:
        vec[idx] = 1.0

    # 56:65 — combo type
    vec[56 + action.combo_type] = 1.0

    # 65 — combo length
    vec[65] = action.combo_length / 14.0

    # 66 — combo rank
    vec[66] = action.combo_rank / 15.0

    # 67 — bomb strength
    if action.combo_type in (7, 8):
        vec[67] = action.combo_rank / 15.0

    # 68:71 — phoenix role
    vec[68 + action.phoenix_role] = 1.0

    # 71 — phoenix substitute rank
    if action.phoenix_substitute_rank > 0:
        vec[71] = action.phoenix_substitute_rank / 14.0

    # 72:86 — mahjong wish
    if action.mahjong_wish >= 0:
        wish_order_idx = action.mahjong_wish  # this is an ORDER index
        # Map ORDER index → WISH_RANKS index
        rank_str = ORDER[wish_order_idx] if 0 < wish_order_idx < len(ORDER) else None
        if rank_str and rank_str in WISH_RANK_TO_IDX:
            vec[72 + WISH_RANK_TO_IDX[rank_str]] = 1.0

    # 86:88 — dragon recipient
    if action.dragon_recipient >= 0:
        vec[86 + action.dragon_recipient] = 1.0

    # 88 — is_bomb
    vec[88] = 1.0 if action.combo_type in (7, 8) else 0.0

    # 89 — is_pass
    vec[89] = 1.0 if action.combo_type == 0 else 0.0

    vec.flags.writeable = False
    return vec


def canonicalize_dataset_action(
    move: list[str] | None,
    *,
    mahjong_wish: str = "",
) -> CanonicalAction:
    """Parse a recorded move (card string list) into its CanonicalAction form.

    *move* is None for a pass.
    *mahjong_wish* is a rank string (e.g. "K", "10") or "" if no wish was made.

    The Dragon give-away is not part of the action — see enumerate_legal_actions.
    """
    if move is None:
        return PASS_ACTION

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

    wish_ri = -1
    if mahjong_wish and mahjong_wish in ORDER:
        wish_ri = ORDER.index(mahjong_wish)

    return CanonicalAction(
        cards=card_indices,
        combo_type=ct_idx,
        combo_length=top_len,
        combo_rank=top_ri,
        phoenix_role=ph_role,
        phoenix_substitute_rank=ph_sub,
        mahjong_wish=wish_ri,
        dragon_recipient=-1,
    )
