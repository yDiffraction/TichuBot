"""Deliberately weak rule-based baselines, to have something to evaluate against.

Three policies, one per decision ``eval/simulate.py`` asks a seat to make:

* :func:`rule_actor`  — ``(Tichu, seat) -> CanonicalAction``, shared with
  ``simulate.model_actor``.
* :func:`rule_schupf` — ``(Tichu, seat) -> [card to left, to partner, to right]``.
* :func:`never_call`  — ``(Tichu, seat) -> bool``, for both the tichu and the
  grand-tichu slot.

The play rule is "always play the lowest you can, but do not take the trick off
your own teammate — unless they only put down a low single, which is cheap to
beat".  That makes it predictable and easy to beat, which is the point: a model
that cannot outscore this is not playing Tichu yet.
"""
from tichubot.actions.canonical import PASS_ACTION, CanonicalAction
from tichubot.actions.enumerate import enumerate_legal_actions
from tichubot.game.cards import CARD_TO_IDX, RANK_TO_RI, card_rank
from tichubot.game.engine import Combo, Tichu, detect_combo, trick_top_rank

# ORDER index of the rank "10"; ranks at or below it are cheap enough to overtake
# a teammate for.  Mahjong (1) and the Dog (0) fall under it too, correctly.
LOW_SINGLE_RANK = 10

# "Lowest" for the schupf baseline.  CARD_TO_IDX will not do: it sorts the four
# specials first, so the three lowest cards by that key would hand the Phoenix
# and the Dragon away.  ORDER already ranks Ma=1 .. Dr=15; the Dog goes below the
# Mahjong and the Phoenix just under the Dragon, which is roughly what they are
# worth to keep.
_SCHUPF_RANK = {"Hu": 0.0, "Ph": 14.5} | {r: float(i) for r, i in RANK_TO_RI.items()}


def _teammate_holds_the_trick(tichu: Tichu, player: int) -> bool:
    if not tichu.trick:
        return False
    if tichu.trick_owner != (player + 2) % 4:
        return False
    combo, _, _ = detect_combo(tichu.trick[-1])
    # A low single is cheap to beat, so overtake the teammate anyway.  Rank comes
    # from trick_top_rank, not detect_combo: a Phoenix single is worth half a rank
    # above the card it landed on, which the top play alone does not say.
    return not (combo is Combo.SINGLE and trick_top_rank(tichu.trick) <= LOW_SINGLE_RANK)


def rule_actor(tichu: Tichu, player: int) -> CanonicalAction:
    """Lowest legal play, except pass when a teammate owns a non-cheap trick."""
    actions = enumerate_legal_actions(tichu, player)

    # An outstanding Mahjong wish can make passing illegal, in which case pass is
    # not in the list at all and the actor has to play whether it wants to or not.
    if _teammate_holds_the_trick(tichu, player) and PASS_ACTION in actions:
        return PASS_ACTION

    # enumerate_legal_actions returns the list sorted by sort_key, which starts
    # (combo_type, combo_rank, ...), so the first non-pass entry *is* the lowest
    # play — and bombs (types 7/8) sort last, so they only come out when nothing
    # else is legal.  Leading, this means it always dumps its lowest single and
    # never opens with a pair or a straight.  That is the spec, and it is what
    # keeps the baseline weak.
    return next((a for a in actions if a.combo_type != 0), PASS_ACTION)


def _schupf_key(card: str) -> tuple[float, int]:
    # CARD_TO_IDX breaks rank ties, so the choice does not depend on the order
    # the cards happen to sit in the hand.
    return _SCHUPF_RANK[card_rank(card)], CARD_TO_IDX[card]


def rule_schupf(tichu: Tichu, player: int) -> list[str]:
    """Give away the three lowest cards, ascending, to left / partner / right.

    No seat reasoning at all: the partner gets the middle card of the three
    purely because it is the middle one.  Like :func:`rule_actor` this is a floor
    to clear, not an opponent to study.
    """
    hand = sorted(tichu.cards[player], key=_schupf_key)
    return hand[:3]


def never_call(tichu: Tichu, player: int) -> bool:
    """The baseline announces nothing, so its round score is the card points."""
    return False


def _demo():
    from tichubot.game.cards import CARD_ORDER

    def game(hand, trick=None, trick_owner=0):
        t = Tichu()
        t.assign_cards([hand if p == 0 else ["G2"] for p in range(4)])
        t.trick = [list(p) for p in trick] if trick else []
        t.trick_owner = trick_owner
        return t

    hand = ["G3", "S3", "G7", "SK", "RA"]

    # Leading: lowest single, not the pair of 3s.
    a = rule_actor(game(hand), 0)
    assert [CARD_ORDER[i] for i in a.cards] == ["G3"], a

    # Teammate (seat 2) owns a pair: stay out of it.
    assert rule_actor(game(hand, [["G5", "S5"]], trick_owner=2), 0) == PASS_ACTION

    # Teammate owns a low single: cheap, so overtake it with the lowest beater.
    a = rule_actor(game(hand, [["G6"]], trick_owner=2), 0)
    assert [CARD_ORDER[i] for i in a.cards] == ["G7"], a

    # Teammate owns a high single: leave it alone.
    assert rule_actor(game(hand, [["RD"]], trick_owner=2), 0) == PASS_ACTION

    # Opponent owns the same low single: beat it, teammate rule does not apply.
    a = rule_actor(game(hand, [["G6"]], trick_owner=1), 0)
    assert [CARD_ORDER[i] for i in a.cards] == ["G7"], a

    # Opponent owns a high single: nothing cheap beats it, so play the lowest
    # thing that does rather than passing on a beatable trick.
    a = rule_actor(game(hand, [["RD"]], trick_owner=1), 0)
    assert [CARD_ORDER[i] for i in a.cards] == ["SK"], a

    # Nothing beats the Dragon: pass.
    assert rule_actor(game(hand, [["Dr"]], trick_owner=1), 0) == PASS_ACTION

    # Schupf: the three lowest by rank, and the specials sorted where they belong
    # rather than where CARD_TO_IDX puts them.
    t = game(["Hu", "Ph", "Dr", "Ma", "G3", "SK", "RA"])
    assert rule_schupf(t, 0) == ["Hu", "Ma", "G3"], rule_schupf(t, 0)
    t = game(["Ph", "Dr", "SK", "RA", "G9", "S9", "B4"])
    assert rule_schupf(t, 0) == ["B4", "G9", "S9"], rule_schupf(t, 0)

    assert never_call(game(hand), 0) is False

    print("rule_actor self-check passed")


if __name__ == "__main__":
    _demo()
