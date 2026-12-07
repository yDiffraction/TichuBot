"""Tichu game engine: Combo enum, detect_combo, and the Tichu state machine.

Ported from WebSynthese.ipynb with the following fixes:
- detect_combo extracted as a standalone function.
- Straight-flush detection excludes special cards from suit check.
- Wish stored/compared as a plain rank string (no [1:] slice bug).
"""
from enum import Enum
from collections import Counter

from tichubot.game.cards import (
    CARD_TO_IDX,
    ORDER,
    ORDER2,
    ORDER2_TO_IDX,
    RANK_TO_RI,
    SPECIAL_CARDS,
    card_rank,
)

# ``ORDER.index(r)`` scans a 16-element list; ``RANK_TO_RI[r]`` is the same map as
# a dict.  get_moves and detect_combo between them did ~500k of those scans per
# PPO iteration, which made it the third-largest line item in self-play.


class Combo(Enum):
    SINGLE = 1
    PAIR = 2
    TRIPLE = 3
    BOMB = 4
    STRAIGHT = 5
    BOMB_STRAIGHT = 6
    FULL_HOUSE = 7
    PAIR_STRAIGHT = 8


def detect_combo(play: list[str]) -> tuple[Combo, int, int]:
    """Return (combo_type, top_rank_idx, length) for a played card list.

    top_rank_idx uses ORDER indices (Ma=1 .. Dr=15).
    Phoenix played as single → top_rank_idx=14 (beats Ace, loses to Dragon).
    """
    n = len(play)
    non_ph = [c for c in play if c != "Ph"]
    ranks = [c if c in ("Dr", "Ma", "Hu") else c[1:] for c in non_ph]
    ris = [RANK_TO_RI[r] for r in ranks if r in RANK_TO_RI]
    ph_count = n - len(non_ph)

    if n == 1:
        if play[0] == "Ph":
            return Combo.SINGLE, 14, 1
        r = card_rank(play[0])
        return Combo.SINGLE, RANK_TO_RI.get(r, 0), 1

    # 4-of-a-kind bomb (no Phoenix allowed)
    if n == 4 and ph_count == 0 and len(set(ranks)) == 1 and ranks[0] not in SPECIAL_CARDS:
        return Combo.BOMB, ris[0], 4

    # Straight flush: 5+ cards, same suit, no specials
    if n >= 5 and ph_count == 0:
        normal = [c for c in play if c not in SPECIAL_CARDS]
        if len(normal) == n:
            suits = {c[0] for c in normal}
            if len(suits) == 1:
                return Combo.BOMB_STRAIGHT, max(ris) if ris else 0, n

    if n == 2:
        return Combo.PAIR, max(ris) if ris else 0, 2

    if n == 3:
        return Combo.TRIPLE, max(ris) if ris else 0, 3

    # Full house: 5 cards
    if n == 5:
        cnt = Counter(ranks)
        filtered = {r: c for r, c in cnt.items() if r in RANK_TO_RI}
        if filtered and len(filtered) <= 2 and max(filtered.values()) + ph_count >= 3:
            max_count = max(filtered.values())
            # Rank(s) that reach 3-of-a-kind (with Phoenix if needed) form the triple.
            # On a tie (two pairs + Phoenix), Phoenix joins the higher pair for the
            # stronger triple.
            triple_candidates = [r for r, c in filtered.items() if c == max_count]
            triple_rank = max(triple_candidates, key=RANK_TO_RI.__getitem__)
            return Combo.FULL_HOUSE, RANK_TO_RI[triple_rank], 5

    # Pair straight: even length >=4, consecutive pairs; Phoenix may complete one pair
    if n >= 4 and n % 2 == 0 and ph_count <= 1:
        cnt = Counter(r for r in ranks if r in RANK_TO_RI)
        sranks = sorted(cnt, key=RANK_TO_RI.__getitem__)
        if (
            len(sranks) == n // 2
            and all(c in (1, 2) for c in cnt.values())
            and sum(1 for c in cnt.values() if c == 1) == ph_count
            and all(
                RANK_TO_RI[sranks[i + 1]] - RANK_TO_RI[sranks[i]] == 1
                for i in range(len(sranks) - 1)
            )
        ):
            return Combo.PAIR_STRAIGHT, max(ris) if ris else 0, n

    if n >= 5:
        ranks = [RANK_TO_RI[r] for r in ranks if r in RANK_TO_RI]
        sranks = sorted(ranks)
        if (max(sranks) - min(sranks) < n - 1):
            return Combo.STRAIGHT, min(14, max(ris)+1) if ris else 0, n
        else:
            return Combo.STRAIGHT, max(ris) if ris else 0, n

    return Combo.SINGLE, max(ris) if ris else 0, 1


def trick_top_rank(trick: list[list[str]]) -> int:
    """Rank the next play has to beat, given the *whole* trick.

    Only the Phoenix played as a single needs more than the top play to score:
    it is worth half a rank above whatever it was played on (1.5 when it leads),
    so a play beats it exactly when its rank exceeds the card underneath.
    detect_combo sees one play at a time and cannot know that, and hardcoding it
    at 14 both blocks legal answers (an Ace over a Phoenix played on a King) and
    lets a Phoenix lead sit unbeatable by anything but the Dragon.
    """
    if trick[-1] == ["Ph"]:
        # Leading Phoenix ranks just above the Mahjong, so any normal card beats it.
        return detect_combo(trick[-2])[1] if len(trick) > 1 else RANK_TO_RI["Ma"]
    return detect_combo(trick[-1])[1]


def canonical_suits(move: list[str], hand: list[str]) -> list[str]:
    """Rewrite *move* onto the lowest-CARD_TO_IDX card of each rank in *hand*.

    get_moves offers one fixed suit representative per rank, so a recorded move
    that used a different copy of the same rank never compares equal to the
    enumerated one.  Normalising both sides onto the same representative is what
    makes the comparison meaningful — suit carries no strategic information
    outside straight-flush bombs.

    Returned unchanged when the rewrite would change the combo: a plain straight
    whose canonical picks all share a suit would turn into a straight-flush bomb,
    and for bombs the suit *is* the identity.
    """
    by_rank: dict[str, list[str]] = {}
    for card in sorted(hand, key=CARD_TO_IDX.__getitem__):
        by_rank.setdefault(card_rank(card), []).append(card)

    used: Counter = Counter()
    out: list[str] = []
    for card in move:
        r = card_rank(card)
        pool = by_rank.get(r, [])
        i = used[r]
        used[r] += 1
        out.append(pool[i] if i < len(pool) else card)

    return out if detect_combo(out) == detect_combo(move) else list(move)


class Tichu:
    """Minimal Tichu game-state machine.  Ported verbatim from the notebook
    with the wish-storage bug fixed (wish stored as plain rank string).
    """

    def __init__(self):
        self.grand_tichu_calls = [0, 0, 0, 0]
        self.tichu_calls = [0, 0, 0, 0]
        self.finish = [0, 0, 0, 0]
        self.first_finish = None
        self.turn = 0
        self.cards = [[], [], [], []]
        self.won_tricks = [[], [], [], []]
        self.trick = []
        self.trick_owner = 0
        self.schupfs = [[], [], [], []]
        self.wish = ""       # plain rank string, e.g. "K", "10", "Ma"
        self.pass_counter = 0
        self.played_by = [[], [], [], []]
        self.order = ORDER
        self.order2 = ORDER2

    # ------------------------------------------------------------------ setup

    def assign_cards(self, cards):
        self.cards = cards

    def assign_grand_tichu_calls(self, calls):
        self.grand_tichu_calls = calls

    def assign_tichu_calls(self, calls):
        self.tichu_calls = calls

    def schupfen(self, schupfs):
        self.schupfs = schupfs
        for i1 in range(4):
            for i2 in range(3):
                self.cards[i1].remove(schupfs[i1][i2])
                self.cards[(i1 + i2 + 1) % 4].append(schupfs[i1][i2])

    def call_tichu(self, player):
        self.tichu_calls[int(player)] = 1

    # ----------------------------------------------------------------- helpers

    def next_player(self, dog: bool, player: int):
        self.turn = (player + 1 + dog) % 4
        while self.finish[self.turn]:
            self.turn = (self.turn + 1) % 4

    # ------------------------------------------------------------------ moves

    def player_pass(self, player: int, dragon=None):
        self.pass_counter += 1
        if self.pass_counter == self.finish.count(0):
            recipient = dragon if dragon is not None else self.trick_owner
            for cards_in_trick in self.trick:
                self.won_tricks[recipient].extend(cards_in_trick)
            self.trick = []
            self.pass_counter = 0
            # A winner who is already out hands the lead to the next seat still in.
            if self.finish[self.trick_owner]:
                self.next_player(False, self.trick_owner)
        else:
            self.next_player(False, player)

    def play(self, player: int, play: list[str], wish: str = ""):
        if play == ["Hu"]:
            # Dog: passes the lead to the teammate and wins no trick, but it
            # still leaves the hand like any other played card.
            self.next_player(True, player)
            self.trick_owner = self.turn
            self.cards[player].remove("Hu")
            self.played_by[player].append("Hu")
            self._mark_finished()
            return
        self.next_player(False, player)
        self.trick_owner = player
        self.pass_counter = 0
        self.trick.append(play)
        self.played_by[player].extend(play)
        if wish:
            self.wish = wish
        for card in play:
            self.cards[player].remove(card)
            if card_rank(card) == self.wish:
                self.wish = ""
        self._mark_finished()

    def _mark_finished(self):
        for i in range(4):
            if len(self.cards[i]) == 0 and not self.finish[i]:
                self.finish[i] = 1
                if self.first_finish is None:
                    self.first_finish = i

    def done(self):
        for cards_in_trick in self.trick:
            self.won_tricks[self.trick_owner].extend(cards_in_trick)
        self.trick = []
        if self.finish.count(1) == 3:
            # The last seat's hand goes to the opponents, its tricks to the first out.
            loser = self.finish.index(0)
            self.won_tricks[(loser + 1) % 4].extend(self.cards[loser])
            self.cards[loser] = []
            self.won_tricks[self.first_finish].extend(self.won_tricks[loser])
            self.won_tricks[loser] = []
        for i in range(4):
            self.won_tricks[i].extend(self.cards[i])
        self.cards = [[], [], [], []]

    # ------------------------------------------------------------ enumeration

    def get_moves(self, trick: list, player: int) -> list[list[str]]:
        """Return all legal moves for *player* given the current *trick*.

        Returns a list of card-string lists.  Pass is represented by an
        explicit ``["PASS"]`` entry when not leading (callers may filter).
        Empty trick → free lead (no pass returned).
        """
        # Canonical card order: enumeration must not depend on the order cards
        # happen to sit in the hand, or preprocessing and the DataLoader (which
        # rebuilds the hand from the state vector) pick different suits for the
        # same straight and taken_idx stops matching.
        hand = sorted(self.cards[player], key=CARD_TO_IDX.__getitem__)
        moves = []

        rank_cards: dict[str, list[str]] = {}
        for card in hand:
            r = card_rank(card)
            rank_cards.setdefault(r, []).append(card)
        has_ph = "Ph" in rank_cards
        ph = rank_cards["Ph"][0] if has_ph else ""  # only ever read under has_ph

        # ---- generators ----

        # Suit-equivalent variants are collapsed onto one canonical
        # representative per rank (the lowest CARD_TO_IDX copy, i.e. cards[:k]
        # of the already-sorted hand).  Playing G5 or S5 in a pair is the same
        # decision, so enumerating both only splits the policy's probability
        # mass.  canonical_suits() normalises recorded moves the same way.
        def gen_pairs(min_ri: int = 0):
            res = []
            for r, cards in rank_cards.items():
                if r in SPECIAL_CARDS:
                    continue
                if RANK_TO_RI[r] <= min_ri:
                    continue
                if len(cards) >= 2:
                    res.append(cards[:2])
                if has_ph:
                    res.append([cards[0], ph])
            return res

        def gen_triples(min_ri: int = 0):
            res = []
            for r, cards in rank_cards.items():
                if r in SPECIAL_CARDS:
                    continue
                if RANK_TO_RI[r] <= min_ri:
                    continue
                if len(cards) >= 3:
                    res.append(cards[:3])
                if has_ph and len(cards) >= 2:
                    res.append(cards[:2] + [ph])
            return res

        def gen_bombs_4(min_ri: int = 0):
            res = []
            for r, cards in rank_cards.items():
                if r in SPECIAL_CARDS:
                    continue
                ri = RANK_TO_RI.get(r, 0)
                if ri > min_ri and len(cards) == 4:
                    res.append(cards[:])
            return res

        def gen_full_houses(min_tri_ri: int = 0):
            res = []
            for tri_r, tri_cards in rank_cards.items():
                if tri_r in SPECIAL_CARDS:
                    continue
                if RANK_TO_RI[tri_r] <= min_tri_ri:
                    continue
                triples = []
                if len(tri_cards) >= 3:
                    triples.append(tri_cards[:3])
                if has_ph and len(tri_cards) >= 2:
                    triples.append(tri_cards[:2] + [ph])
                for triple in triples:
                    ph_spent = ph in triple
                    for pair_r, pair_cards in rank_cards.items():
                        if pair_r in SPECIAL_CARDS or pair_r == tri_r:
                            continue
                        if len(pair_cards) >= 2:
                            res.append(triple + pair_cards[:2])
                        if has_ph and not ph_spent:
                            res.append(triple + [pair_cards[0], ph])
            return res

        def gen_straights(min_ri: int = 0, exact_len=None):
            res = []
            req = exact_len or 5
            avail: dict[int, str] = {}
            for r, cards in rank_cards.items():
                if r in ("Hu", "Dr", "Ph"):
                    continue
                ri = STRAIGHT_RANKS.get(r)
                if ri is not None:
                    avail[ri] = cards[0]
            for start in range(1, 15):
                lengths = [exact_len] if exact_len else range(req, 15 - start + 1)
                for length in lengths:
                    end = start + length - 1
                    if end > 14:
                        break
                    needed = list(range(start, end + 1))
                    missing = [ri for ri in needed if ri not in avail]
                    if len(missing) > 1:
                        continue
                    cand: list[list[str]] = []
                    if missing:
                        if not has_ph:
                            continue
                        cand.append([avail[ri] if ri in avail else ph for ri in needed])
                    else:
                        plain = [avail[ri] for ri in needed]
                        cand.append(plain)
                        if len({c[0] for c in plain}) == 1:
                            # The canonical picks happen to be all one suit, so
                            # detect_combo reads them as a straight-flush bomb.
                            # Swap in a second copy so the plain straight the
                            # human may have played stays reachable.
                            alt = next(
                                (i for i, ri in enumerate(needed)
                                 if len(rank_cards[ORDER[ri]]) > 1),
                                None,
                            )
                            if alt is not None:
                                swapped = plain[:]
                                swapped[alt] = rank_cards[ORDER[needed[alt]]][1]
                                cand.append(swapped)
                        if has_ph:
                            # Phoenix may stand in for a rank the player holds
                            # but wants to keep (e.g. the fourth card of a bomb).
                            for i in range(len(plain)):
                                cand.append([ph if j == i else c
                                             for j, c in enumerate(plain)])
                    # Ranked per move, not per window: a Phoenix standing in at
                    # the bottom is indistinguishable from one extending the top,
                    # so detect_combo scores it one above the window's end.
                    res.extend(m for m in cand if detect_combo(m)[1] > min_ri)
            return res

        def gen_pair_straights(min_ri: int = 0, exact_len=None):
            res = []
            req_pairs = (exact_len // 2) if exact_len else 2
            pair_at: dict[int, list[str]] = {}
            single_at: dict[int, str] = {}
            for r, cards in rank_cards.items():
                if r in SPECIAL_CARDS or r not in RANK_TO_RI:
                    continue
                ri = RANK_TO_RI[r]
                single_at[ri] = cards[0]
                if len(cards) >= 2:
                    pair_at[ri] = cards[:2]
            for start in sorted(single_at):
                n_pairs_range = [req_pairs] if exact_len else range(2, 15)
                for n_pairs in n_pairs_range:
                    window = list(range(start, start + n_pairs))
                    if window[-1] > 14:
                        break
                    if not all(ri in single_at for ri in window):
                        break
                    # Phoenix may complete exactly one of the pairs.
                    gaps = [ri for ri in window if ri not in pair_at]
                    if len(gaps) > 1 or (gaps and not has_ph):
                        continue
                    if window[-1] <= min_ri:
                        continue
                    # With a gap the Phoenix is forced into it; without one it
                    # may still stand in for a card the player would rather keep.
                    slots = [gaps[0]] if gaps else [None] + (window if has_ph else [])
                    for slot in slots:
                        move: list[str] = []
                        for ri in window:
                            move.extend([single_at[ri], ph] if ri == slot else pair_at[ri])
                        res.append(move)
            return res

        def gen_bomb_straights(min_ri: int = 0, exact_len=None, min_len=None):
            res = []
            req_len = exact_len or min_len or 5
            suit_avail: dict[str, dict[int, str]] = {s: {} for s in ("G", "S", "B", "R")}
            for card in hand:
                if card in SPECIAL_CARDS:
                    continue
                s, r = card[0], card[1:]
                if r in ORDER2_TO_IDX:
                    suit_avail[s][ORDER2_TO_IDX[r]] = card
            for s, avail in suit_avail.items():
                indices = sorted(avail)
                m = len(indices)
                for i in range(m):
                    run = [indices[i]]
                    for j in range(i + 1, m):
                        if indices[j] != run[-1] + 1:
                            break
                        run.append(indices[j])
                        if len(run) < req_len:
                            continue
                        if exact_len and len(run) != exact_len:
                            continue
                        top = RANK_TO_RI.get(self.order2[run[-1]], 0)
                        if top <= min_ri:
                            continue
                        res.append([avail[ri] for ri in run])
            return res

        # ---- free lead ----
        if not trick:
            for card in hand:
                moves.append([card])
            moves.extend(gen_pairs())
            moves.extend(gen_triples())
            moves.extend(gen_bombs_4())
            moves.extend(gen_full_houses())
            moves.extend(gen_straights())
            moves.extend(gen_pair_straights())
            moves.extend(gen_bomb_straights())
            return self._apply_wish_filter(moves)

        # ---- must beat top ----
        top_play = trick[-1]
        ct, top_ri, top_len = detect_combo(top_play)

        if ct == Combo.SINGLE:
            top_is_dragon = len(top_play) == 1 and top_play[0] == "Dr"
            # A Phoenix on top is worth half a rank above the card below it, not
            # the flat 14 detect_combo reports for it in isolation.
            single_ri = trick_top_rank(trick)
            for r, cards in rank_cards.items():
                if r == "Hu":
                    continue
                if r == "Ph":
                    if not top_is_dragon:
                        moves.append([ph])
                    continue
                if r not in RANK_TO_RI:
                    continue
                if RANK_TO_RI[r] > single_ri:
                    for card in cards:
                        moves.append([card])
            moves.extend(gen_bombs_4())
            moves.extend(gen_bomb_straights())

        elif ct == Combo.PAIR:
            moves.extend(gen_pairs(min_ri=top_ri))
            moves.extend(gen_bombs_4())
            moves.extend(gen_bomb_straights())

        elif ct == Combo.TRIPLE:
            moves.extend(gen_triples(min_ri=top_ri))
            moves.extend(gen_bombs_4())
            moves.extend(gen_bomb_straights())

        elif ct == Combo.FULL_HOUSE:
            moves.extend(gen_full_houses(min_tri_ri=top_ri))
            moves.extend(gen_bombs_4())
            moves.extend(gen_bomb_straights())

        elif ct == Combo.STRAIGHT:
            moves.extend(gen_straights(min_ri=top_ri, exact_len=top_len))
            moves.extend(gen_bombs_4())
            moves.extend(gen_bomb_straights())

        elif ct == Combo.PAIR_STRAIGHT:
            moves.extend(gen_pair_straights(min_ri=top_ri, exact_len=top_len))
            moves.extend(gen_bombs_4())
            moves.extend(gen_bomb_straights())

        elif ct == Combo.BOMB:
            moves.extend(gen_bombs_4(min_ri=top_ri))
            # Any straight flush beats a four-of-a-kind, whatever the ranks.
            moves.extend(gen_bomb_straights())

        elif ct == Combo.BOMB_STRAIGHT:
            # Straight flushes compare by length first, then by rank: a longer
            # one beats a shorter one outright.
            moves.extend(gen_bomb_straights(min_ri=top_ri, exact_len=top_len))
            moves.extend(gen_bomb_straights(min_len=top_len + 1))

        return self._apply_wish_filter(moves)

    def _apply_wish_filter(self, moves: list[list[str]]) -> list[list[str]]:
        """Restrict *moves* to those fulfilling an outstanding Mahjong wish.

        Bombs are bound by the wish too.  If the wish cannot be met at all,
        nothing is restricted.
        """
        if not self.wish:
            return moves
        matching = [m for m in moves if any(card_rank(c) == self.wish for c in m)]
        return matching if matching else moves

    def get_rest_cards(self, player: int) -> dict[str, list[str]]:
        store = []
        for i in range(4):
            if i != player:
                store.extend(self.cards[i])
        rank_cards: dict[str, list[str]] = {}
        for card in store:
            r = card_rank(card)
            rank_cards.setdefault(r, []).append(card)
        return rank_cards


# import needed inside gen_straights
from tichubot.game.cards import STRAIGHT_RANKS  # noqa: E402
