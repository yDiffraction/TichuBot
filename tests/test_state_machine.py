"""Tests for the Tichu state machine: setup, turn order, plays, passes, scoring pile."""
import pytest

from tichubot.game.cards import CARD_ORDER
from tichubot.game.engine import Tichu

from tests.helpers import deal, make_game


# ------------------------------------------------------------------ fresh state

def test_fresh_game_is_empty():
    t = Tichu()
    assert t.cards == [[], [], [], []]
    assert t.won_tricks == [[], [], [], []]
    assert t.played_by == [[], [], [], []]
    assert t.trick == []
    assert t.finish == [0, 0, 0, 0]
    assert t.first_finish is None
    assert t.wish == ""
    assert t.pass_counter == 0
    assert t.turn == 0


def test_assign_calls():
    t = Tichu()
    t.assign_grand_tichu_calls([1, 0, 0, 0])
    t.assign_tichu_calls([0, 1, 0, 0])
    t.call_tichu(3)
    assert t.grand_tichu_calls == [1, 0, 0, 0]
    assert t.tichu_calls == [0, 1, 0, 1]


def test_call_tichu_accepts_a_string_seat():
    # preprocess feeds seats parsed out of log lines.
    t = Tichu()
    t.call_tichu("2")
    assert t.tichu_calls == [0, 0, 1, 0]


# --------------------------------------------------------------------- schupfen

def test_schupfen_moves_each_card_to_the_right_seat():
    t = Tichu()
    t.assign_cards([["G2", "G3", "G4"], ["S2", "S3", "S4"],
                    ["B2", "B3", "B4"], ["R2", "R3", "R4"]])
    t.schupfen([["G2", "G3", "G4"], ["S2", "S3", "S4"],
                ["B2", "B3", "B4"], ["R2", "R3", "R4"]])
    # Seat 0 gave G2 left (seat 1), G3 to the teammate (seat 2), G4 right (seat 3).
    assert "G2" in t.cards[1]
    assert "G3" in t.cards[2]
    assert "G4" in t.cards[3]
    # And received one card from each of the other three seats.
    assert sorted(t.cards[0]) == sorted(["R2", "B3", "S4"])


def test_schupfen_preserves_hand_sizes_and_the_whole_deck():
    hands = deal(1)
    t = Tichu()
    t.assign_cards([h[:] for h in hands])
    t.schupfen([h[:3] for h in hands])
    assert [len(h) for h in t.cards] == [14, 14, 14, 14]
    assert sorted(c for h in t.cards for c in h) == sorted(CARD_ORDER)


def test_schupfen_rejects_a_card_the_seat_does_not_hold():
    t = make_game([["G2", "G3", "G4"], ["S2"], ["B2"], ["R2"]])
    with pytest.raises(ValueError):
        t.schupfen([["G2", "G3", "GA"], ["S2", "S3", "S4"],
                    ["B2", "B3", "B4"], ["R2", "R3", "R4"]])


# ------------------------------------------------------------------ turn order

def test_next_player_goes_clockwise():
    t = Tichu()
    t.next_player(False, 2)
    assert t.turn == 3
    t.next_player(False, 3)
    assert t.turn == 0


def test_next_player_with_dog_skips_to_the_teammate():
    t = Tichu()
    t.next_player(True, 1)
    assert t.turn == 3


def test_next_player_skips_finished_seats():
    t = Tichu()
    t.finish = [0, 1, 1, 0]
    t.next_player(False, 0)
    assert t.turn == 3


def test_next_player_wraps_around_finished_seats():
    t = Tichu()
    t.finish = [0, 0, 1, 1]
    t.next_player(False, 1)
    assert t.turn == 0


# ------------------------------------------------------------------------ play

def test_play_removes_cards_and_records_them():
    t = make_game([["G5", "S5", "GA"], ["G6"], ["G7"], ["G8"]])
    t.play(0, ["G5", "S5"])
    assert t.cards[0] == ["GA"]
    assert t.played_by[0] == ["G5", "S5"]
    assert t.trick == [["G5", "S5"]]
    assert t.trick_owner == 0
    assert t.turn == 1


def test_play_rejects_a_card_not_in_hand():
    t = make_game([["G5"], ["G6"], ["G7"], ["G8"]])
    with pytest.raises(ValueError):
        t.play(0, ["GA"])


def test_play_stacks_onto_the_open_trick():
    t = make_game([["G5"], ["GK"], ["G7"], ["G8"]])
    t.play(0, ["G5"])
    t.play(1, ["GK"])
    assert t.trick == [["G5"], ["GK"]]
    assert t.trick_owner == 1


def test_play_resets_the_pass_counter():
    t = make_game([["G5", "G9"], ["GK"], ["G7"], ["G8"]])
    t.play(0, ["G5"])
    t.player_pass(1)
    assert t.pass_counter == 1
    t.play(2, ["G7"])
    assert t.pass_counter == 0


def test_playing_the_last_card_finishes_the_seat():
    t = make_game([["G5"], ["G6", "G9"], ["G7"], ["G8"]])
    t.play(0, ["G5"])
    assert t.finish == [1, 0, 0, 0]
    assert t.first_finish == 0


def test_first_finish_records_only_the_first_seat_out():
    t = make_game([["G5"], ["GK"], ["G7"], ["G8"]])
    t.play(0, ["G5"])
    t.play(1, ["GK"])
    assert t.finish == [1, 1, 0, 0]
    assert t.first_finish == 0


def test_finished_seats_are_skipped_on_the_next_turn():
    t = make_game([["G5", "G9"], ["GK"], ["G7"], ["G8"]])
    t.play(1, ["GK"])   # seat 1 finishes
    t.play(2, ["G7"])   # turn advances from 2 → 3
    assert t.turn == 3
    t.play(3, ["G8"])   # 3 finishes; next active seat is 0, not 1
    assert t.turn == 0


# ------------------------------------------------------------------------- dog

def test_dog_leaves_the_hand_and_hands_the_lead_to_the_teammate():
    t = make_game([["Hu", "G5"], ["G6"], ["G7"], ["G8"]])
    t.play(0, ["Hu"])
    assert t.cards[0] == ["G5"]
    assert t.played_by[0] == ["Hu"]
    assert t.turn == 2
    assert t.trick_owner == 2
    # The Dog wins nothing, so it never enters the trick.
    assert t.trick == []


def test_dog_can_be_a_seats_last_card():
    t = make_game([["Hu"], ["G6"], ["G7"], ["G8"]])
    t.play(0, ["Hu"])
    assert t.cards[0] == []
    assert t.finish == [1, 0, 0, 0]
    assert t.first_finish == 0


def test_dog_cannot_be_played_twice():
    t = make_game([["Hu", "G5"], ["G6"], ["G7"], ["G8"]])
    t.play(0, ["Hu"])
    with pytest.raises(ValueError):
        t.play(0, ["Hu"])


def test_dog_passes_the_lead_on_when_the_teammate_is_out():
    t = make_game([["Hu", "G5"], ["G6"], [], ["G8"]])
    t.finish = [0, 0, 1, 0]
    t.play(0, ["Hu"])
    assert t.turn == 3
    assert t.trick_owner == 3


# ------------------------------------------------------------------------ wish

def test_play_records_a_wish():
    t = make_game([["Ma", "G5"], ["S5"], ["G7"], ["G8"]])
    t.play(0, ["Ma"], wish="5")
    assert t.wish == "5"


def test_wish_clears_once_the_rank_is_played():
    t = make_game([["Ma", "G9"], ["S5"], ["G7"], ["G8"]])
    t.play(0, ["Ma"], wish="5")
    t.play(1, ["S5"])
    assert t.wish == ""


def test_wish_survives_plays_of_other_ranks():
    t = make_game([["Ma", "G9"], ["S7"], ["G7"], ["G8"]])
    t.play(0, ["Ma"], wish="5")
    t.play(1, ["S7"])
    assert t.wish == "5"


def test_two_char_rank_wish_is_stored_verbatim():
    # The 10 rank is two characters; storing a sliced rank was an old bug.
    t = make_game([["Ma", "G9"], ["S10"], ["G7"], ["G8"]])
    t.play(0, ["Ma"], wish="10")
    assert t.wish == "10"
    t.play(1, ["S10"])
    assert t.wish == ""


# ------------------------------------------------------------------------ pass

def test_open_trick_just_advances_the_turn():
    t = make_game([["G5", "G9"], ["G6"], ["G7"], ["G8"]])
    t.play(0, ["G5"])
    t.player_pass(1)
    assert t.turn == 2
    assert t.trick == [["G5"]]
    assert t.won_tricks == [[], [], [], []]


def test_trick_goes_to_its_owner_once_every_active_seat_has_passed():
    # The engine's convention (matching the replay logs): the trick closes when
    # the pass count reaches the number of unfinished seats, the winner included.
    t = make_game([["G5", "G9"], ["G6"], ["G7"], ["G8"]])
    t.play(0, ["G5"])
    for seat in (1, 2, 3):
        t.player_pass(seat)
        assert t.trick == [["G5"]]
    t.player_pass(0)
    assert t.trick == []
    assert t.won_tricks[0] == ["G5"]
    assert t.pass_counter == 0


def test_whole_trick_including_beaten_plays_goes_to_the_winner():
    t = make_game([["G5", "G9"], ["GK", "SK"], ["G7"], ["G8"]])
    t.play(0, ["G5"])
    t.play(1, ["GK"])
    for seat in (2, 3, 0, 1):
        t.player_pass(seat)
    assert t.won_tricks[1] == ["G5", "GK"]
    assert t.won_tricks[0] == []


def test_finished_seats_do_not_have_to_pass():
    t = make_game([["G5"], ["G6", "G9"], ["G7"], ["G8"]])
    t.play(0, ["G5"])   # seat 0 finishes with this card
    for seat in (1, 2, 3):
        t.player_pass(seat)
    # Three passes close the trick because only three seats are still in.
    assert t.trick == []
    assert t.won_tricks[0] == ["G5"]
    # The winner is out, so the lead goes to the next seat still in.
    assert t.turn == 1


def test_lead_after_a_finished_winner_skips_finished_seats():
    t = make_game([["G9"], ["G5"], ["G7", "G8"], ["G6", "S6"]])
    t.finish[1] = 1
    t.play(0, ["G9"])   # seat 0 goes out; seat 1 is already out
    for seat in (2, 3):
        t.player_pass(seat)
    assert t.trick == []
    assert t.turn == 2


def test_dragon_recipient_overrides_the_trick_owner():
    t = make_game([["Dr", "G9"], ["G6"], ["G7"], ["G8"]])
    t.play(0, ["Dr"])
    t.player_pass(1)
    t.player_pass(2)
    t.player_pass(3)
    t.player_pass(0, dragon=1)
    assert t.won_tricks[1] == ["Dr"]
    assert t.won_tricks[0] == []


def test_dragon_recipient_zero_is_not_treated_as_no_recipient():
    # The recipient is an absolute seat, so seat 0 must survive the
    # "if dragon is not None" check rather than falling back to the owner.
    t = make_game([["G5", "G9"], ["G6"], ["Dr", "S9"], ["G8"]])
    t.play(2, ["Dr"])
    for seat in (3, 0, 1):
        t.player_pass(seat)
    t.player_pass(2, dragon=0)
    assert t.won_tricks[0] == ["Dr"]
    assert t.won_tricks[2] == []


# ------------------------------------------------------------------------ done

def test_done_awards_the_open_trick_and_the_leftover_hands():
    t = make_game([["G5", "G9"], ["G6"], ["G7"], ["G8"]])
    t.play(0, ["G5"])
    t.done()
    assert t.trick == []
    assert t.cards == [[], [], [], []]
    assert sorted(t.won_tricks[0]) == ["G5", "G9"]
    assert t.won_tricks[1] == ["G6"]


def test_done_gives_the_losers_pile_to_the_first_finisher():
    t = make_game([["G5"], ["G6"], ["G7"], ["GA"]])
    t.won_tricks[3] = ["S5", "S10"]
    t.play(0, ["G5"])
    t.play(1, ["G6"])
    t.play(2, ["G7"])
    t.done()
    assert t.finish == [1, 1, 1, 0]
    # Seat 3 loses its pile plus the hand it was still holding.
    assert t.won_tricks[3] == []
    assert sorted(t.won_tricks[0]) == sorted(["S5", "S10", "GA"])
    # The still-open trick went to whoever owned it, untouched by the transfer.
    assert t.won_tricks[2] == ["G5", "G6", "G7"]


def test_done_gives_the_losers_hand_to_the_opponents_when_its_partner_went_out_first():
    t = make_game([["G5"], ["G6"], ["G7"], ["GA", "SK"]])
    t.won_tricks[3] = ["S5", "S10"]
    t.play(1, ["G6"])   # seat 1, partner of the loser, goes out first
    t.play(2, ["G7"])
    t.play(0, ["G5"])
    t.done()
    assert t.first_finish == 1
    # The pile goes to the first out, the hand to the opponents (seat 0).
    assert sorted(t.won_tricks[1]) == ["S10", "S5"]
    assert sorted(t.won_tricks[0]) == sorted(["G6", "G7", "G5", "GA", "SK"])
    assert t.won_tricks[3] == []


def test_done_leaves_piles_alone_when_fewer_than_three_seats_finished():
    t = make_game([["G5"], ["G6"], ["G7", "G9"], ["GA"]])
    t.won_tricks[3] = ["S5"]
    t.play(0, ["G5"])
    t.play(1, ["G6"])
    t.done()
    assert t.finish == [1, 1, 0, 0]
    assert sorted(t.won_tricks[3]) == ["GA", "S5"]


def test_done_conserves_every_dealt_card():
    hands = deal(2)
    t = Tichu()
    t.assign_cards([h[:] for h in hands])
    t.play(0, hands[0][:1])
    t.play(1, hands[1][:1])
    t.done()
    assert sorted(c for pile in t.won_tricks for c in pile) == sorted(CARD_ORDER)


# -------------------------------------------------------------- rest of the deck

def test_get_rest_cards_groups_the_other_hands_by_rank():
    t = make_game([["G5"], ["S5", "Dr"], ["G7"], ["Ph"]])
    assert t.get_rest_cards(0) == {"5": ["S5"], "Dr": ["Dr"], "7": ["G7"], "Ph": ["Ph"]}


def test_get_rest_cards_excludes_the_asking_seat():
    t = make_game([["G5", "S5"], ["B5"], [], []])
    assert t.get_rest_cards(0) == {"5": ["B5"]}
    assert sorted(t.get_rest_cards(1)["5"]) == ["G5", "S5"]
