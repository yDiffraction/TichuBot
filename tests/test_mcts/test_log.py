"""The ``log`` hook on ``round_generator``, and what an observation hides.

Two things have to be true of the hook or nothing built on it means anything.
It has to be **inert** -- a round played with a log is the same round -- and it
has to be **complete**, including the forced plays the two recorders drop,
because a replay under a hypothesised hand cannot tell which turns were forced
and so needs every one of them.
"""
from tichubot.actions.enumerate import enumerate_legal_actions
from tichubot.env import env
from tichubot.eval.simulate import score
from tichubot.game.cards import CARD_ORDER
from tichubot.mcts.log import UNKNOWN, watch_round
from tests.test_mcts.common import ROUNDS, small_heads


def play(seed: int, heads, log=None):
    """One round, greedy, answered by the Python actor the rollout uses."""
    actor = env.PolicyActor(heads, record=False, greedy=True)
    gen = env.round_generator(seed, log=log)
    decision = next(gen)
    while True:
        try:
            decision = gen.send(actor.act(decision.kind, [decision], [0])[0])
        except StopIteration as stop:
            return stop.value


def test_the_hook_is_inert():
    """A round played with a log is the same round, ply for ply."""
    heads = small_heads()
    for seed in range(ROUNDS):
        plain, plain_order = play(seed, heads)
        log = []
        logged, logged_order = play(seed, heads, log)
        assert plain_order == logged_order
        assert score(plain, plain_order) == score(logged, logged_order)
        assert plain.played_by == logged.played_by
        assert plain.won_tricks == logged.won_tricks
        assert log, "the hook recorded nothing"


def test_the_opening_is_recorded_once_per_seat():
    heads = small_heads()
    log = []
    tichu, _ = play(0, heads, log)
    grand = [ply for ply in log if ply.kind == "grand"]
    schupf = [ply for ply in log if ply.kind == "schupf"]
    assert [ply.seat for ply in grand] == [0, 1, 2, 3]
    assert [ply.seat for ply in schupf] == [0, 1, 2, 3]
    assert [bool(ply.action) for ply in grand] == [bool(c) for c in
                                                   tichu.grand_tichu_calls]
    for ply in schupf:
        assert len(set(ply.action)) == 3, "a schupf is three distinct cards"


def test_every_play_is_recorded_forced_ones_included():
    """The plays in the log account for every card that left a hand.

    The recorders keep only the decisions that had a choice; this hook keeps
    the forced ones too, and the way to see that it does is that the cards the
    logged plays name are exactly the cards the finished game says were played.
    """
    heads = small_heads()
    for seed in range(ROUNDS):
        log = []
        tichu, _ = play(seed, heads, log)
        by_seat = [[] for _ in range(4)]
        for ply in log:
            if ply.kind == "play" and ply.action.combo_type != 0:
                by_seat[ply.seat].extend(CARD_ORDER[i] for i in ply.action.cards)
        for seat in range(4):
            assert sorted(by_seat[seat]) == sorted(tichu.played_by[seat]), (
                f"seed {seed}, seat {seat}: the log and the game disagree "
                "about what was played")


def test_a_tichu_ask_is_recorded_whether_or_not_it_was_taken():
    """The declines are evidence too, so the hook keeps them.

    A seat that could have announced and did not has told the table something
    about its hand; a log that kept only the announcements would throw that
    away, and the belief scores exactly these.
    """
    heads = small_heads()
    seen = {True: 0, False: 0}
    for seed in range(ROUNDS * 4):
        log = []
        play(seed, heads, log)
        for ply in log:
            if ply.kind == "tichu":
                seen[bool(ply.action)] += 1
    assert seen[False], "no declined tichu was ever recorded"


def test_an_observation_hides_the_other_hands():
    heads = small_heads()
    obs, decision = watch_round(1, heads, seat=2, stop=0, greedy=True)
    assert obs is not None
    assert obs.seat == 2
    assert sorted(obs.hand) == sorted(decision.tichu.cards[2])
    for other in (0, 1, 3):
        assert obs.root.cards[other] == []
        assert obs.hand_sizes[other] == len(decision.tichu.cards[other])
    # Its own row and whatever was passed to it, and nothing else.
    for giver in range(4):
        for offset in range(3):
            shown = obs.root.schupfs[giver][offset]
            visible = giver == 2 or (giver + offset + 1) % 4 == 2
            assert (shown != UNKNOWN) == visible


def test_an_observation_adds_up():
    """The unseen pool is exactly as big as the three hidden hands together."""
    heads = small_heads()
    for seed in range(ROUNDS):
        for seat in range(4):
            obs, _ = watch_round(seed, heads, seat, stop=0, greedy=True)
            if obs is None:
                continue
            obs.validate()
            hidden = sum(size for s, size in enumerate(obs.hand_sizes)
                         if s != seat)
            assert len(obs.unseen()) == hidden
            assert not set(obs.unseen()) & set(obs.hand)


def test_the_observer_is_on_turn_with_a_real_choice():
    """A position worth searching is one the observer was actually asked in."""
    heads = small_heads()
    for seed in range(ROUNDS):
        obs, decision = watch_round(seed, heads, seat=0, stop=0, greedy=True)
        if obs is None:
            continue
        assert obs.turn == 0 == decision.tichu.turn
        assert len(enumerate_legal_actions(decision.tichu, 0)) > 1
