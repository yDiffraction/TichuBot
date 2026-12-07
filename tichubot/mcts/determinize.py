"""Hands the three unseen seats could be holding, sampled under what is known.

A determinization is a whole deal: one hand per seat, the observer's own being
the one it actually holds.  What makes a deal *possible* is settled here, in two
kinds of statement:

* **Hard constraints**, which cut the pool before anything is sampled.  There
  are only three, and each is a card whose owner is known even though the card
  was never shown -- what the observer passed to a seat, the Mahjong when it has
  not been played, and every card already played, which is not in the pool at
  all.
* **Everything else**, which is a uniform deal of what is left.  That is the
  prior; the posterior is :mod:`tichubot.mcts.belief`'s business, and it is
  where soft evidence ("nobody bombed, so probably nobody could") belongs.

One rules constraint is deliberately *not* applied here: a seat that passed
while a Mahjong wish was outstanding cannot have held a card satisfying it.
Checking that needs the legal set at that ply, which the replay computes anyway,
so a hypothesis that breaks it simply scores a log-likelihood of ``-inf`` there
instead of being rejected here.

The sampling is one ``argsort`` over ``[n, pool]`` random keys -- the shape
:func:`~tichubot.game.tensor_engine.deal_hands_device` uses, for the same
reason: a Python shuffle per hypothesis is the whole cost at ``n = 2048``.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from tichubot.game.cards import CARD_ORDER, CARD_TO_IDX
from tichubot.mcts.log import HAND_SIZE, N_CARDS, Observation

__all__ = ["Constraints", "Hypotheses", "constraints", "sample_hands",
           "mask_of", "hands_of", "check_hands"]

MA = CARD_TO_IDX["Ma"]


def mask_of(cards, device=None) -> Tensor:
    """``[56]`` bool over :data:`CARD_ORDER`, from card strings or indices."""
    out = torch.zeros(N_CARDS, dtype=torch.bool, device=device)
    for card in cards:
        out[CARD_TO_IDX[card] if isinstance(card, str) else int(card)] = True
    return out


def hands_of(tichu, device=None) -> Tensor:
    """``[4, 56]`` bool: the four hands of a live game, for injecting a truth."""
    return torch.stack([mask_of(hand, device) for hand in tichu.cards])


@dataclass(frozen=True)
class Constraints:
    """What is known about the three unseen hands before any card is guessed."""

    seat: int
    #: Card indices free to be dealt, ascending.
    pool: tuple[int, ...]
    #: ``{card index: seat}`` -- cards whose owner is known although unseen.
    forced: dict
    #: ``{seat: how many pool cards it still takes}``; sums to ``len(pool)``.
    deficit: dict
    #: ``[4, 56]`` bool, the public played areas.
    played: Tensor

    def post_exchange(self, hands: Tensor) -> Tensor:
        """``[n, 4, 56]``: current hands plus what each seat has already played.

        The position the round *started* from under a hypothesis, which is where
        a replay has to begin -- and it is exactly a hypothesis about the
        current hands, because a card leaves a hand only by being played.
        """
        return hands | self.played.to(hands.device).unsqueeze(0)


@dataclass
class Hypotheses:
    """``n`` whole deals, plus the one exchange slot the encoders read."""

    hands: Tensor      # [n, 4, 56] bool, the *current* hands
    #: ``[n, 4]`` int8: the card each seat was passed by its partner, -1 when
    #: there is none.  ``get_state`` 73:74 reads exactly this and nothing else
    #: of the exchange.  Two of the four columns are known and constant -- the
    #: observer's own and its teammate's, which is the card the observer passed
    #: two seats on -- and the two opponents' are part of the determinization,
    #: drawn uniformly from the post-exchange hand the hypothesis gives them.
    gifts: Tensor

    def __len__(self) -> int:
        return int(self.hands.shape[0])


def constraints(obs: Observation) -> Constraints:
    """The hard part of the belief: what the observation pins down outright."""
    obs.validate()
    device = None
    played = torch.stack([mask_of(obs.played(seat), device) for seat in range(4)])
    pool = [CARD_TO_IDX[card] for card in obs.unseen()]
    free = set(pool)

    forced: dict[int, int] = {}
    # What the observer passed away.  A card leaves a hand only by being played,
    # so one that is not in a played area is still in the hand it was passed to.
    for target, card in obs.given().items():
        idx = CARD_TO_IDX[card]
        if idx not in free:
            if not played[target, idx]:
                raise ValueError(
                    f"{card} was passed to seat {target} but has surfaced "
                    "somewhere else; the observation is inconsistent")
            continue
        forced[idx] = target

    # The Mahjong leads the first trick, so an unplayed Mahjong is held by
    # whoever led it.  The strongest single constraint there is, and it is free.
    if MA in free:
        leader = obs.first_leader()
        if leader != obs.seat:
            forced[MA] = leader

    deficit = {seat: obs.hand_sizes[seat] for seat in range(4) if seat != obs.seat}
    for seat in forced.values():
        deficit[seat] -= 1
    for seat, left in deficit.items():
        if left < 0:
            raise ValueError(
                f"seat {seat} is known to hold more cards than the "
                f"{obs.hand_sizes[seat]} it has; the observation is inconsistent")

    rest = tuple(sorted(free - set(forced)))
    assert sum(deficit.values()) == len(rest), (
        f"{len(rest)} cards to deal against {sum(deficit.values())} places")
    return Constraints(seat=obs.seat, pool=rest, forced=dict(forced),
                       deficit=deficit, played=played)


def sample_hands(obs: Observation, n: int = 2048, *, generator=None,
                 device=None) -> Hypotheses:
    """*n* deals drawn uniformly from the ones the observation allows.

    Uniform over *consistent deals*, which is the right prior and not the right
    posterior: it says a seat is as likely to hold the Dragon as any other card
    it could hold, and says nothing about the fact that it did not play it.  The
    policy says that, in :mod:`tichubot.mcts.belief`.
    """
    con = constraints(obs)
    played = con.played.to(device)
    hands = torch.zeros((n, 4, N_CARDS), dtype=torch.bool, device=device)

    # The observer's own hand is not a hypothesis; every row holds it.
    hands[:, con.seat] = mask_of(obs.hand, device)
    for card, seat in con.forced.items():
        hands[:, seat, card] = True

    if con.pool:
        cards = torch.as_tensor(con.pool, dtype=torch.int64, device=device)
        keys = torch.rand((n, len(con.pool)), generator=generator, device=device)
        dealt = cards[keys.argsort(dim=1)]                       # [n, |pool|]
        cut = 0
        for seat in sorted(con.deficit):
            take = con.deficit[seat]
            if take:
                hands[:, seat].scatter_(1, dealt[:, cut:cut + take], True)
            cut += take

    return Hypotheses(hands=hands,
                      gifts=_gifts(obs, con, hands, played, generator))


def _gifts(obs: Observation, con: Constraints, hands: Tensor, played: Tensor,
           generator) -> Tensor:
    """``[n, 4]`` int8: who was passed what by their partner, sampled where unseen.

    Known for the observer and its teammate.  For the two opponents it is one of
    the fourteen cards their hypothesised post-exchange hand is made of, and the
    card the *observer* gave them is not it -- that one came from the observer.
    Feeding the head a placeholder instead would be feeding it a feature the
    reference never produces.
    """
    n = int(hands.shape[0])
    out = torch.full((n, 4), -1, dtype=torch.int8, device=hands.device)
    post = hands | played.unsqueeze(0)
    given = {target: CARD_TO_IDX[card] for target, card in obs.given().items()}

    for seat in range(4):
        known = obs.partner_gift(seat)
        if known:
            out[:, seat] = CARD_TO_IDX[known]
            continue
        eligible = post[:, seat].clone()
        if seat in given:
            eligible[:, given[seat]] = False
        if not bool(eligible.any()):
            continue
        # A uniform pick among the set bits: rand is positive almost surely, so
        # the largest masked key is one of them, and it is any of them equally.
        keys = torch.rand((n, N_CARDS), generator=generator, device=hands.device)
        pick = (keys * eligible).argmax(dim=1)
        out[:, seat] = torch.where(eligible.any(dim=1), pick,
                                   torch.full_like(pick, -1)).to(torch.int8)
    return out


def check_hands(obs: Observation, hands: Tensor) -> None:
    """Raise unless every row of ``[n, 4, 56]`` is a deal the observation allows.

    The predicate :func:`sample_hands` is built to satisfy, written out
    separately so a *given* deal -- the true one, in a test -- can be held to the
    same standard as a drawn one.
    """
    con = constraints(obs)
    if hands.shape[1:] != (4, N_CARDS):
        raise ValueError(f"{tuple(hands.shape)} is not [n, 4, {N_CARDS}]")

    sizes = hands.sum(dim=2)
    want = torch.as_tensor(obs.hand_sizes, device=hands.device,
                           dtype=sizes.dtype)
    if not torch.equal(sizes, want.expand_as(sizes)):
        raise ValueError(f"hand sizes {sizes.tolist()} against {obs.hand_sizes}")
    if int(hands.sum(dim=1).max()) > 1:
        raise ValueError("a card is in two hands at once")

    own = mask_of(obs.hand, hands.device)
    if not bool((hands[:, obs.seat] == own).all()):
        raise ValueError("the observer's own hand was changed")
    played = con.played.to(hands.device)
    if bool((hands & played.unsqueeze(0)).any()):
        raise ValueError("a played card was dealt back into a hand")
    for card, seat in con.forced.items():
        if not bool(hands[:, seat, card].all()):
            raise ValueError(
                f"{CARD_ORDER[card]} is known to be seat {seat}'s and is not")
    if int(hands.sum(dim=(1, 2)).min()) != int(hands.sum(dim=(1, 2)).max()):
        raise ValueError("rows hold different numbers of cards")
    total = int(hands[0].sum())
    if total + int(played.sum()) != 4 * HAND_SIZE:
        raise ValueError(
            f"{total} cards in hand and {int(played.sum())} played is not "
            f"the {4 * HAND_SIZE} in a deck")
