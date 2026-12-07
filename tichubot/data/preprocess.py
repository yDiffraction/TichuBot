"""Preprocessing: .tch game-log files → Parquet shards of Transition records.

.tch file layout (Brettspielwelt format):
  Sections delimited by GAME_DELIMITER; each section is one game.
  Within a game:
    lines[0..3]  — four players' first eight cards, the ones a grand tichu is
                   called on: " card1 ... card8 "
    lines[4]      — "Startkarten" header
    lines[5..8]  — four players' hands: " card1 card2 ... "
    lines[9+]    — tichu/grand-tichu calls (2- or 3-token lines) until first "("
    4 lines       — schupf: "(p) schupft (d1) c1 - (d2) c2 - (d3) c3"
    skip to "-"  — delimiter between schupf and play sequence
    play lines    — "(player) card1 ..." or "(player) passt."
                    optionally followed by "W rank_str" (wish) or "D ... (abs_player)"
    "E p02 : p13" — final score line
"""

from __future__ import annotations

import re
import urllib.request
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from tichubot.game.cards import CARD_TO_IDX
from tichubot.game.engine import Tichu, canonical_suits
from tichubot.game.state import get_state, STATE_DIM
from tichubot.actions.canonical import PASS_ACTION
from tichubot.actions.enumerate import enumerate_legal_actions
from tichubot.actions.encode import canonical_to_vector, canonicalize_dataset_action
from tichubot.data.schema import ACTION_DIM, TICHU_CALL_SLICE

GAME_DELIMITER = "---------------Gr.Tichukarten------------------"


@dataclass
class Transition:
    state: np.ndarray        # float32 (STATE_DIM,)
    action_vec: np.ndarray   # float32 (ACTION_DIM,)
    next_state: np.ndarray   # float32 (STATE_DIM,)
    reward: float
    done: bool
    taken_idx: int
    game_id: int = 0         # source game; train/val must split on this, see game_key


def game_key(source: str, index: int) -> int:
    """Stable id for the *index*-th game in file *source*.

    crc32 rather than ``hash()`` because Python salts string hashing per
    process: the same game would land in train on one run and val on the next,
    which silently destroys the split whenever preprocessing is re-run or run
    incrementally over new files.  crc32 collisions only put two games in the
    same split, which is harmless.
    """
    return zlib.crc32(f"{Path(source).name}:{index}".encode())


# ---------------------------------------------------------------------------
# Loading

def split_tch_text(text: str) -> list[list[str]]:
    """Split one .tch file's text into per-game line lists.

    Empty lines are preserved so that fixed-index parsing matches the notebook.
    Separate from :func:`load_tch_file` because callers that read the text
    themselves (:class:`tichubot.data.dataset.TchStream`) need this exact split.
    """
    matches: list[list[str]] = []
    for part in text.split(GAME_DELIMITER)[1:]:
        lines = part.split("\n")
        lines = lines[1:-1]  # notebook strips leading blank + trailing empty from split
        if len(lines) >= 12:
            matches.append(lines)
    return matches


def load_tch_file(path_or_url: str) -> list[list[str]]:
    """Load a .tch file from disk or HTTP.

    Returns a list of per-game line lists (one list per game in the file).
    """
    if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
        with urllib.request.urlopen(path_or_url, timeout=30) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    else:
        text = Path(path_or_url).read_text(encoding="utf-8", errors="replace")
    return split_tch_text(text)


# ---------------------------------------------------------------------------
# Parsing

def parse_game(match_lines: list[str]) -> Optional[dict]:
    """Parse one game from its line list.

    Returns a dict:
      hands            — list[list[str]]  4 × card names
      gt_hands         — list[list[str]]  4 × the first eight of those cards
      grand_tichu_calls — list[int]        4 flags (0/1)
      tichu_calls      — list[int]        4 flags (0/1)
      schupfs          — list[tuple]      4 × (card_to_left, card_to_partner, card_to_right)
      plays            — list[dict]       ordered events (see below)
      points02         — int
      points13         — int

    play event keys:
      type  — "tichu_call" | "pass" | "play"
      player — int seat index
      cards  — list[str]               (play only)
      wish   — str rank or ""          (play only)
      dragon_abs — int|None            (pass only; absolute seat of trick recipient)

    Returns None on any parsing error.
    """
    try:
        if len(match_lines) < 12:
            return None

        # Lines 5-8: player hands — format "(player_num)nickname card1 card2 ... "
        # Notebook: match[li].split(" ")[1:-1] → skip player-tag and trailing empty token
        hands: list[list[str]] = []
        for li in range(5, 9):
            raw = match_lines[li] if li < len(match_lines) else ""
            hands.append(raw.split(" ")[1:-1])

        # Lines 0-3: the same players' first eight cards, the hand a grand tichu
        # is decided on.  Not validated here: this function feeds the Parquet
        # pipeline too, and rejecting a game over a block that pipeline never
        # reads would quietly shrink that corpus.  Consumers check the length.
        gt_hands: list[list[str]] = []
        for li in range(0, 4):
            raw = match_lines[li] if li < len(match_lines) else ""
            gt_hands.append(raw.split(" ")[1:-1])

        # Lines 9+: tichu/grand-tichu calls until first "(" line
        grand_tichu_calls = [0, 0, 0, 0]
        tichu_calls = [0, 0, 0, 0]
        i = 9
        while i < len(match_lines):
            line = match_lines[i]
            if not line:
                i += 1
                continue
            if line[0] == "(":
                break
            parts = line.split(" ")
            try:
                if len(parts) == 3:
                    grand_tichu_calls[int(parts[-1][1])] = 1
                elif len(parts) == 2:
                    tichu_calls[int(parts[-1][1])] = 1
            except (ValueError, IndexError):
                pass
            i += 1

        # 4 schupf lines starting at i: "(p) schupft (d1) c1 - (d2) c2 - (d3) c3"
        schupfs: list[tuple] = []
        for _ in range(4):
            if i >= len(match_lines):
                return None
            parts = match_lines[i].split(" ")
            if len(parts) < 10:
                return None
            schupfs.append((parts[3], parts[6], parts[9]))
            i += 1

        # Skip to "-" delimiter separating schupfs from play sequence
        while i < len(match_lines) and (not match_lines[i] or match_lines[i][0] != "-"):
            i += 1
        i += 1  # step past the "-" line

        # Parse play events
        plays: list[dict] = []

        while i < len(match_lines):
            line = match_lines[i]
            if not line:
                i += 1
                continue

            c = line[0]
            if c == "E":
                break

            if c == "T":
                # In-game tichu call: "Tichu p[X]" — character at index 8 is seat digit
                try:
                    player = int(line[8])
                    plays.append({"type": "tichu_call", "player": player})
                except (ValueError, IndexError):
                    pass
                i += 1
                continue

            if c != "(":
                # Wish or Dragon lines that were not consumed via lookahead
                i += 1
                continue

            # Play or pass line: "(seat) card1 card2 ..." or "(seat) passt."
            try:
                player = int(line[1])
            except (ValueError, IndexError):
                i += 1
                continue

            parts = line.split(" ")
            if len(parts) < 2:
                i += 1
                continue

            if parts[1] == "passt.":
                # Look ahead for a Dragon-recipient line "D ... (abs_seat)".
                # Only used to award the trick to the right seat during replay;
                # it is not part of the Dragon player's action.
                dragon_abs: Optional[int] = None
                j = i + 1
                while j < len(match_lines) and not match_lines[j]:
                    j += 1
                if j < len(match_lines) and match_lines[j][0] == "D":
                    d_parts = match_lines[j].split(" ")
                    try:
                        dragon_abs = int(d_parts[2][1])
                    except (ValueError, IndexError):
                        pass

                plays.append({"type": "pass", "player": player, "dragon_abs": dragon_abs})

            else:
                # Regular play: cards are all tokens between seat and trailing space
                cards = parts[1:-1]
                if not cards:
                    cards = parts[1:]

                # Look ahead for a Wish line "W <rank>"
                wish = ""
                j = i + 1
                while j < len(match_lines) and not match_lines[j]:
                    j += 1
                if j < len(match_lines) and match_lines[j][0] == "W":
                    wish = match_lines[j][7:].strip()

                plays.append({
                    "type": "play",
                    "player": player,
                    "cards": cards,
                    "wish": wish,
                })

            i += 1

        # Find and parse the "E p02 : p13" score line
        while i < len(match_lines):
            if match_lines[i] and match_lines[i][0] == "E":
                break
            i += 1
        if i >= len(match_lines):
            return None
        e_parts = match_lines[i].split(" ")
        if len(e_parts) < 4:
            return None
        points02 = int(e_parts[1])
        points13 = int(e_parts[3])

        return {
            "hands": hands,
            "gt_hands": gt_hands,
            "grand_tichu_calls": grand_tichu_calls,
            "tichu_calls": tichu_calls,
            "schupfs": schupfs,
            "plays": plays,
            "points02": points02,
            "points13": points13,
        }
    except Exception as e:
        print("Error processing game:", str(e))
        return None


def match_winner_seats(games: list[dict]) -> Optional[tuple[int, int]]:
    """Seats of the team that won the *match*, or None if the totals tie.

    One .tch file is one match: many rounds, each scored on its own "E" line.
    The match goes to the higher total, so a team can lose most rounds and
    still win — round scores would label those the wrong way round.
    """
    total02 = sum(g["points02"] for g in games)
    total13 = sum(g["points13"] for g in games)
    if total02 == total13:
        return None
    return (0, 2) if total02 > total13 else (1, 3)


# ---------------------------------------------------------------------------
# Replay + transition collection

def process_game(
    game: dict,
    game_id: int = 0,
    stats: Optional[Counter] = None,
    keep_seats: tuple[int, ...] = (0, 1, 2, 3),
) -> Optional[list[Transition]]:
    """Replay a parsed game through the Tichu engine and collect Transitions.

    Each seat's trajectory becomes a sequence of Transitions with:
    - reward = 0.0 on all but the last transition
    - reward = ±(points_diff / 800) on the last transition (terminal)
    - done = True only on the last transition
    - taken_idx = index of the taken CanonicalAction in enumerate_legal_actions()

    Forced moves are skipped — no transition recorded.

    Args:
        game:    parsed game dict from :func:`parse_game`.
        game_id: stable source id (see :func:`game_key`), stored on every
                 Transition so the train/val split can key on whole games.
        stats:   optional Counter that accumulates ``decisions``,
                 ``unmatched_action`` and ``game_error``.  Without it a
                 desynced enumerator drops transitions with no trace, which at
                 scale looks identical to simply having less data.
        keep_seats: seats to emit Transitions for.  All four seats are still
                 replayed — the others' moves are what produce the game state —
                 only their decisions are dropped.
    """
    try:
        tichu = Tichu()
        tichu.assign_cards([list(h) for h in game["hands"]])
        tichu.assign_grand_tichu_calls(list(game["grand_tichu_calls"]))
        tichu.assign_tichu_calls(list(game["tichu_calls"]))
        tichu.schupfen([list(s) for s in game["schupfs"]])

        # trajectory[seat] = list of [state, action_vec, taken_idx, next_state_or_None]
        trajectory: list[list[list]] = [[] for _ in range(4)]
        first_play = True

        for event in game["plays"]:
            if event["type"] == "tichu_call":
                tichu.call_tichu(event["player"])
                continue

            player: int = event["player"]

            if first_play:
                tichu.turn = player
                first_play = False

            # ---- record decision if not forced ----
            legal_actions = enumerate_legal_actions(tichu, player)

            if len(legal_actions) > 1:
                s = get_state(tichu, player)

                # Fill next_state of this player's most recent unresolved
                # transition — same position, so the same vector.
                if trajectory[player] and trajectory[player][-1][3] is None:
                    trajectory[player][-1][3] = s

                if event["type"] == "pass":
                    taken_action = PASS_ACTION
                else:
                    # The enumerator offers one canonical suit per rank, so the
                    # recorded cards have to be mapped onto the same
                    # representatives before they can compare equal.
                    taken_action = canonicalize_dataset_action(
                        canonical_suits(event["cards"], tichu.cards[player]),
                        mahjong_wish=event.get("wish", ""),
                    )

                taken_idx = next(
                    (idx for idx, a in enumerate(legal_actions) if a == taken_action),
                    -1,
                )

                if stats is not None:
                    stats["decisions"] += 1

                if taken_idx >= 0:
                    # Encode the matched action, not the recorded one: taken_idx
                    # is what training indexes with, so the two must not disagree.
                    vec = canonical_to_vector(legal_actions[taken_idx])
                    trajectory[player].append([s, vec, taken_idx, None])
                elif stats is not None:
                    # The move a human actually played is not in the enumerated
                    # legal set — an enumerator/parser desync.  Counted, because
                    # such drops are biased toward whatever situation triggers
                    # the desync rather than being a random sample.
                    stats["unmatched_action"] += 1

            # ---- apply move ----
            if event["type"] == "pass":
                tichu.player_pass(player, event.get("dragon_abs"))
            else:
                tichu.play(player, event["cards"], event.get("wish", ""))

        tichu.done()

        # ---- emit Transition objects ----
        p02, p13 = game["points02"], game["points13"]
        transitions: list[Transition] = []

        for seat in keep_seats:
            sign = 1.0 if seat in (0, 2) else -1.0
            terminal_reward = sign * float(p02 - p13) / 800.0
            seat_traj = trajectory[seat]

            for i_t, (s, av, ti, ns) in enumerate(seat_traj):
                is_last = i_t == len(seat_traj) - 1
                if ns is None:
                    ns = np.zeros(STATE_DIM, dtype=np.float32)
                transitions.append(Transition(
                    state=s,
                    action_vec=av,
                    next_state=ns,
                    reward=terminal_reward if is_last else 0.0,
                    done=is_last,
                    taken_idx=ti,
                    game_id=game_id,
                ))

        return transitions if transitions else None

    except Exception as e:
        if stats is not None:
            stats["game_error"] += 1
        print("Error processing game:", str(e))
        return None


# ---------------------------------------------------------------------------
# Schupf / tichu / grand-tichu decisions
#
# These three are not plays, so process_game never sees them: each happens once,
# at a fixed point of the round, and only while the seat is still allowed to make
# it.  They are collected here for the behavioural cloning in
# tichubot.scripts.train_aux_bc, which streams them straight off the logs
# without a Parquet stage.

# Every seat received nothing yet at the points below, and get_state reads
# schupfs[teammate][1] unconditionally.  card_rank("") is "", which is not in
# VALUE_ORDER, so the schupf feature reads 0.0 — the encoding for "unknown" —
# instead of raising.  eval/simulate.py hits the same constraint.
NO_SCHUPFS = (("", "", ""), ("", "", ""), ("", "", ""), ("", "", ""))

_SELF_CALL_IDX = TICHU_CALL_SLICE.start  # get_state writes the call block self-first


@dataclass
class AuxSamples:
    """Behavioural-cloning samples for the three non-play heads.

    States are full ``STATE_DIM`` vectors throughout, including the schupf ones:
    ``TICHU_STATE_DIM`` already *is* ``STATE_DIM``, and ``SCHUPFEN_STATE_DIM`` is
    a gather of the same vector, applied once on the training side.  So all three
    heads are fed by :func:`tichubot.game.state.get_state` verbatim rather than
    by a second encoder that could drift away from it.
    """

    gt_state: list[np.ndarray]      # (STATE_DIM,) each — hand of eight
    gt_label: list[float]           # 1.0 if this seat called grand tichu
    tichu_state: list[np.ndarray]   # (STATE_DIM,) each — one per eligible turn
    tichu_label: list[float]        # 1.0 at the turn the call was announced
    schupf_state: list[np.ndarray]  # (STATE_DIM,) each — hand of fourteen
    schupf_target: list[tuple[int, int, int]]  # CARD_ORDER indices, left/partner/right

    @classmethod
    def empty(cls) -> "AuxSamples":
        return cls([], [], [], [], [], [])

    def extend(self, other: "AuxSamples") -> None:
        for field in ("gt_state", "gt_label", "tichu_state", "tichu_label",
                      "schupf_state", "schupf_target"):
            getattr(self, field).extend(getattr(other, field))


def pre_round_tichu(hands: list[list[str]], grand_tichu_calls, tichu_calls) -> Tichu:
    """A Tichu positioned before any card is played, for get_state's sake."""
    t = Tichu()
    t.assign_cards([list(h) for h in hands])
    t.assign_grand_tichu_calls(list(grand_tichu_calls))
    t.assign_tichu_calls(list(tichu_calls))
    t.schupfs = [list(s) for s in NO_SCHUPFS]
    return t


def pre_round_state(t: Tichu, seat: int) -> np.ndarray:
    """get_state(t, seat) with the trick-owner feature neutralised.

    Nothing has been led yet, so ``(seat - trick_owner) % 4`` would encode
    nothing but the distance to seat 0 — a seat id dressed up as a game feature.
    Pointing trick_owner at the seat being encoded makes it a constant 0.
    """
    t.trick_owner = seat
    return get_state(t, seat)


def aux_decisions(
    game: dict,
    keep_seats: tuple[int, ...] = (0, 1, 2, 3),
    stats: Optional[Counter] = None,
) -> AuxSamples:
    """Collect the grand-tichu, schupf and tichu decisions of *keep_seats*.

    Grand tichu is decided on the first eight cards, schupfing on all fourteen,
    and a tichu at any turn the seat gets before it plays its first card — so
    the tichu head gets a variable number of samples per seat and the other two
    get exactly one each.

    A seat that announced its tichu in the log header called it *before*
    schupfing, which is not one of those turns, so it contributes no tichu
    samples at all.  That drops the hands strong enough to be called on sight;
    the head therefore models the late call, not the whole distribution.
    """
    out = AuxSamples.empty()
    try:
        gt_calls = game["grand_tichu_calls"]
        tichu_calls = game["tichu_calls"]

        # ---- grand tichu: the eight-card hand, nobody's calls shown ----
        # The log records who called but not in which order, and a caller is
        # only visible to the seats that decide after them — so showing any of
        # them would leak into some fraction of the samples.  All four slots
        # stay zero.
        gt_hands = game["gt_hands"]
        gt = pre_round_tichu(gt_hands, [0, 0, 0, 0], [0, 0, 0, 0])
        for seat in keep_seats:
            if len(gt_hands[seat]) != 8 or not set(gt_hands[seat]) <= set(game["hands"][seat]):
                if stats is not None:
                    stats["gt_hand_mismatch"] += 1
                continue
            out.gt_state.append(pre_round_state(gt, seat))
            out.gt_label.append(float(gt_calls[seat]))

        # ---- schupf: all fourteen cards, before the exchange ----
        # Both call arrays are assigned: grand tichus and the header tichus were
        # announced before schupfing, so they are on the table when this choice
        # is made.
        sc = pre_round_tichu(game["hands"], gt_calls, tichu_calls)
        for seat in keep_seats:
            given = game["schupfs"][seat]
            if len(given) != 3 or any(c not in CARD_TO_IDX for c in given):
                if stats is not None:
                    stats["schupf_unparsed"] += 1
                continue
            out.schupf_state.append(pre_round_state(sc, seat))
            out.schupf_target.append(tuple(CARD_TO_IDX[c] for c in given))

        # ---- tichu: every turn the seat gets before playing a card ----
        _tichu_turns(game, keep_seats, out.tichu_state, out.tichu_label)

        if stats is not None:
            stats["aux_games"] += 1
        return out

    except Exception as e:
        if stats is not None:
            stats["aux_error"] += 1
        print("Error collecting aux decisions:", str(e))
        return AuxSamples.empty()


def _tichu_turns(game: dict, keep_seats, states: list, labels: list) -> None:
    """Replay only as far as the last eligible seat's first card.

    A seat drops out of ``eligible`` the moment it calls or plays, so this
    almost always stops within the first trick rather than replaying the round.
    """
    t = Tichu()
    t.assign_cards([list(h) for h in game["hands"]])
    t.assign_grand_tichu_calls(list(game["grand_tichu_calls"]))
    t.assign_tichu_calls(list(game["tichu_calls"]))
    t.schupfen([list(s) for s in game["schupfs"]])

    # A grand tichu rules a tichu out, and a header call was already made before
    # schupfing — neither seat ever faces this decision at a turn.
    eligible = {
        s for s in keep_seats
        if not game["grand_tichu_calls"][s] and not game["tichu_calls"][s]
    }
    called: set[int] = set()
    first_play = True

    for event in game["plays"]:
        if not eligible:
            return
        if event["type"] == "tichu_call":
            called.add(event["player"])
            t.call_tichu(event["player"])
            continue

        player: int = event["player"]
        if first_play:
            t.turn = player
            first_play = False

        if player in eligible:
            s = get_state(t, player)
            # call_tichu has already flipped this seat's own call slot, which
            # would hand the label to the model as an input feature.
            s[_SELF_CALL_IDX] = 0.0
            states.append(s)
            labels.append(1.0 if player in called else 0.0)
            if player in called:
                eligible.discard(player)

        if event["type"] == "pass":
            t.player_pass(player, event.get("dragon_abs"))
        else:
            t.play(player, event["cards"], event.get("wish", ""))
            eligible.discard(player)  # a played card ends the right to call


# ---------------------------------------------------------------------------
# Parquet output

def next_shard_index(output_dir: str | Path, prefix: str) -> int:
    """First unused shard index in *output_dir*, so repeated runs append.

    ``\\d{4,}``, not ``\\d{4}``: past shard 9999 the names grow a digit, and a
    pattern that stops matching them silently restarts numbering at 0 and
    overwrites earlier shards.
    """
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return 0
    pat = re.compile(rf"^{re.escape(prefix)}-(\d{{4,}})\.parquet$")
    existing = [int(m.group(1)) for f in output_dir.iterdir() if (m := pat.match(f.name))]
    return max(existing) + 1 if existing else 0


def write_shards(
    transitions: list[Transition],
    output_dir: str | Path,
    shard_size: int = 50_000,
    prefix: str = "shard",
    start_idx: Optional[int] = None,
) -> list[Path]:
    """Write Transition objects to zstd-3-compressed Parquet shards.

    *start_idx* skips the scan for existing shards — pass it when the caller
    already owns an index range (parallel writers staging into private dirs).

    Returns list of written file paths.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    next_idx = next_shard_index(output_dir, prefix) if start_idx is None else start_idx

    schema = pa.schema([
        ("state",      pa.list_(pa.float32())),
        ("action_vec", pa.list_(pa.float32())),
        ("next_state", pa.list_(pa.float32())),
        ("reward",     pa.float32()),
        ("done",       pa.bool_()),
        ("taken_idx",  pa.int32()),
        ("game_id",    pa.int64()),
    ])
    def _vec_col(arrays: list[np.ndarray]):
        """list<float32> column from equal-length vectors.

        Via ListArray on one flat buffer rather than .tolist(): the round trip
        through millions of Python floats dominated the whole preprocessing
        pass, several times the cost of replaying the games.
        """
        flat = np.concatenate(arrays).astype(np.float32, copy=False)
        offsets = np.arange(0, len(flat) + 1, len(arrays[0]), dtype=np.int32)
        return pa.ListArray.from_arrays(pa.array(offsets), pa.array(flat))

    written: list[Path] = []
    for offset, start in enumerate(range(0, len(transitions), shard_size)):
        shard_idx = next_idx + offset
        chunk = transitions[start: start + shard_size]

        table = pa.table(
            {
                "state":      _vec_col([t.state for t in chunk]),
                "action_vec": _vec_col([t.action_vec for t in chunk]),
                "next_state": _vec_col([t.next_state for t in chunk]),
                "reward":     pa.array([t.reward for t in chunk],     type=pa.float32()),
                "done":       pa.array([t.done for t in chunk],       type=pa.bool_()),
                "taken_idx":  pa.array([t.taken_idx for t in chunk],  type=pa.int32()),
                "game_id":    pa.array([t.game_id for t in chunk],    type=pa.int64()),
            },
            schema=schema,
        )

        out_path = output_dir / f"{prefix}-{shard_idx:04d}.parquet"
        pq.write_table(table, out_path, compression="zstd", compression_level=3)
        written.append(out_path)

    return written
