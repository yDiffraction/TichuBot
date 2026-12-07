"""Slice indices into the 245-dim state vector.  Single source of truth."""

from tichubot.game.state import STATE_DIM  # re-export

# ---- state vector slices ----
HAND_SLICE         = slice(0,   56)    # own card multi-hot (56)
VAL_COUNT_SLICE    = slice(56,  73)    # value counts in hand (17)
SCHUPF_SLICE       = slice(73,  74)    # teammate's schupf card (1)
OPP_PLAYED_SLICE   = slice(74,  125)   # 3 opponents × 17 played values (51)
OPP_COUNT_SLICE    = slice(125, 128)   # 3 opponent play counts (3)
OWN_COUNT_SLICE    = slice(128, 129)   # own play count (1)
TRICK_OWNER_SLICE  = slice(129, 130)   # relative trick owner (1)
WISH_SLICE         = slice(130, 144)   # wish one-hot (14)
TICHU_CALL_SLICE   = slice(144, 148)   # tichu/GT calls (4)
OPP_IN_PLAY_SLICE  = slice(148, 165)   # opponents' value counts in play (17)
COMBO_AVAIL_SLICE  = slice(165, 233)   # combo availability (68 = 17×4)
BOMB_COUNT_SLICE   = slice(233, 234)   # bomb count (1)
TRICK_TYPE_SLICE   = slice(234, 243)   # current trick combo type 9-hot (9)
TRICK_RANK_SLICE   = slice(243, 244)   # current trick top rank / 15 (1)
TRICK_LEN_SLICE    = slice(244, 245)   # current trick length / 14 (1)

assert TRICK_LEN_SLICE.stop == STATE_DIM, "schema / STATE_DIM mismatch"

# ---- action vector layout (90 dims) ----
ACTION_DIM = 90

ACT_CARDS_SLICE    = slice(0,  56)   # cards played multi-hot (56)
ACT_TYPE_SLICE     = slice(56, 65)   # combo type 9-hot (9)
ACT_LEN_IDX        = 65              # combo length / 14 (1)
ACT_RANK_IDX       = 66             # combo rank / 15 (1)
ACT_BOMB_STR_IDX   = 67             # bomb strength / 15 (1)
ACT_PH_ROLE_SLICE  = slice(68, 71)   # phoenix role 3-hot (3)
ACT_PH_SUB_IDX     = 71             # phoenix substitute rank / 14 (1)
ACT_WISH_SLICE     = slice(72, 86)   # mahjong wish 14-hot (14)
# ponytail: dims 86:88 went dead when the Dragon give-away left the action (it
# is decided at trick-award time, not at play time).  Kept zero-filled rather
# than shrinking ACTION_DIM, which would invalidate every checkpoint for two
# floats; reclaim them on the next ACTION_DIM change.
ACT_DRAGON_SLICE   = slice(86, 88)   # dragon recipient 2-hot (2) — always zero
ACT_IS_BOMB_IDX    = 88             # is_bomb flag (1)
ACT_IS_PASS_IDX    = 89             # is_pass flag (1)
