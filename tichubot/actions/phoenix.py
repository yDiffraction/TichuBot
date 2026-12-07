"""Phoenix substitution helpers.

Determines what rank Phoenix is substituting for in a given combo,
returning the ORDER index of that rank.
Returns -1 if Phoenix is not in the move.
Returns 0 if Phoenix plays as a single (no substitute rank needed).
"""
from collections import Counter

from tichubot.game.cards import RANK_TO_RI, card_rank
from tichubot.game.engine import Combo


def phoenix_substitute_rank(move: list[str], combo_type: Combo) -> int:
    """Return the ORDER index of the rank Phoenix is substituting for.

    -1  → Phoenix not in move
     0  → Phoenix played as single (combo_type == SINGLE, len==1)
    1-14 → ORDER index of the rank Phoenix impersonates
    """
    if "Ph" not in move:
        return -1
    if len(move) == 1:
        return 0  # Phoenix as single

    non_ph = [c for c in move if c != "Ph"]
    ranks = [card_rank(c) for c in non_ph if card_rank(c) not in {"Hu", "Dr"}]
    order_ranks = [r for r in ranks if r in RANK_TO_RI]

    if combo_type == Combo.PAIR:
        # Phoenix impersonates the named rank
        if order_ranks:
            return RANK_TO_RI[order_ranks[0]]

    elif combo_type == Combo.TRIPLE:
        if order_ranks:
            return RANK_TO_RI[order_ranks[0]]

    elif combo_type == Combo.FULL_HOUSE:
        # Phoenix fills the minority group
        cnt = Counter(ranks)
        filtered = {r: c for r, c in cnt.items() if r in RANK_TO_RI}
        if filtered:
            minority = min(filtered, key=lambda r: (filtered[r], -RANK_TO_RI[r]))
            return RANK_TO_RI[minority]

    elif combo_type == Combo.STRAIGHT:
        # Find the gap rank in the sequence
        seq_ris = sorted(RANK_TO_RI[r] for r in order_ranks)
        if seq_ris:
            expected = set(range(seq_ris[0], seq_ris[-1] + 1))
            missing = expected - set(seq_ris)
            if missing:
                return list(missing)[0]
            # Phoenix extends the sequence
            if seq_ris[-1] < 14:
                return seq_ris[-1] + 1
            if seq_ris[0] > 1:
                return seq_ris[0] - 1

    elif combo_type == Combo.PAIR_STRAIGHT:
        # Phoenix fills the single card of an incomplete pair
        cnt = Counter(ranks)
        for r, c in cnt.items():
            if c == 1 and r in RANK_TO_RI:
                return RANK_TO_RI[r]

    return -1
