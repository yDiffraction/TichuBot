"""M4: the rollout vs the Python engine, sampling vs rescoring, and the TPU
properties (no recompiles, no implicit transfers, no OOB index)."""
import os
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tichubot.data.preprocess import pre_round_state
from tichubot.game.cards import CARD_TO_IDX
from tichubot.game.state import get_perfect_information_state, get_state
from tichubot_jax.actions import moves as M
from tichubot_jax.debug import assert_no_recompile, checkified, no_transfers
from tichubot_jax.env import rollout as R
from tichubot_jax.game import engine as E
from tichubot_jax.game import state as S
from tichubot_jax.models import nets as N
from tichubot_jax.ppo import update as U

from tests_jax import oracle as O

ROUNDS = int(os.environ.get("TICHU_JAX_ROLLOUT_ROUNDS", "24"))
ROOT = Path(__file__).resolve().parents[1]
HEADS = ("play", "tichu", "grand", "schupf")
run_wave = jax.jit(R.run_wave, static_argnames="cfg")


def tiny_actor(sides=2, seed=1, greedy=False, cd=jnp.float32):
    p = N.init_bundle(jax.random.key(seed), "v2_tiny")
    stack = jax.tree.map(lambda a: jnp.stack([a] * sides), {k: p[k] for k in HEADS})
    return R.PolicyActor(stack, cd=cd, greedy=greedy, ladder=(32, 128, 512, 4096)), p


def deal(seeds):
    seeds = np.asarray(seeds, np.int32)
    return seeds, S.deal_hands_host(seeds)


# ------------------------------------------------------ differential (hash)

@pytest.fixture(scope="module")
def hashed():
    seeds, dealt = deal(range(ROUNDS))
    cfg = R.WaveConfig(record_seats=(0, 1, 2, 3))
    w = run_wave(R.HashActor(), dealt, seeds, np.zeros((ROUNDS, 4), np.int32),
                 jax.random.key(0), cfg)
    refs = [O.play_round(int(s), O.NpHashChooser(), snapshots=True) for s in seeds]
    return w, refs


def _expected(d):
    """(kind code, obs, pstate) the reference gives for one decision."""
    g, seat = d["game"], d["seat"]
    if d["kind"] == "grand":
        full = d["full"]
        full.trick_owner = seat            # what pre_round_state does to the critic's game
        return R.GRAND, pre_round_state(g, seat), get_perfect_information_state(full, seat)
    if d["kind"] == "schupf":
        obs = pre_round_state(g, seat)
        return R.SCHUPF, obs, get_perfect_information_state(g, seat)
    code = R.TICHU if d["kind"] == "tichu" else R.PLAY
    return code, get_state(g, seat), get_perfect_information_state(g, seat)


def test_rollout_matches_the_reference_record_by_record(hashed):
    w, refs = hashed
    roll = w.rollout
    assert int(w.overflow) == 0 and not bool(roll.bad.any())
    kind, n_steps = np.asarray(roll.kind), np.asarray(roll.n_steps)
    b, r, t = kind.shape
    flat = lambda x: jax.tree.map(lambda a: a.reshape((b * r * t,) + a.shape[3:]), x)
    obs, pst = jax.jit(R.encode_records)(flat(roll.pos),
                                         jnp.tile(jnp.repeat(jnp.arange(4, dtype=jnp.int32), t), b))
    obs, pst = np.asarray(obs).reshape(b, r, t, -1), np.asarray(pst).reshape(b, r, t, -1)
    taken, cand_off, cand_len = map(np.asarray, (roll.taken, roll.cand_off, roll.cand_len))
    cand, view = np.asarray(roll.cand), np.asarray(roll.pos.view)
    for i, ref in enumerate(refs):
        for seat in range(4):
            ds = [d for d in ref.decisions if d["seat"] == seat
                  and not (d["kind"] == "play" and len(d["actions"]) == 1)]
            assert n_steps[i, seat] == len(ds), (i, seat)
            plays = iter(p for p in ref.plays if p.seat == seat and p.count > 1)
            for j, d in enumerate(ds):
                code, want_obs, want_pst = _expected(d)
                assert kind[i, seat, j] == code, (i, seat, j)
                np.testing.assert_allclose(obs[i, seat, j], want_obs, rtol=1e-6, atol=0)
                np.testing.assert_allclose(pst[i, seat, j], want_pst, rtol=1e-6, atol=0)
                if code == R.PLAY:
                    assert cand_len[i, seat, j] == len(d["actions"])
                    tid = cand[i, cand_off[i, seat, j] + taken[i, seat, j]]
                    cards = M.materialise(view[i, seat, j][None], jnp.asarray([[tid]]))
                    p = next(plays)
                    assert tuple(np.flatnonzero(np.asarray(cards)[0, 0])) == p.cards
                    assert int(M.candidate_fields(jnp.asarray([tid]))["mahjong_wish"][0]) == p.wish
                if code == R.GRAND:
                    assert taken[i, seat, j] == ref.grand[seat]
                if code == R.SCHUPF:
                    got = np.asarray(roll.schupf)[i, seat, j].tolist()
                    assert got == [CARD_TO_IDX[c] for c in ref.schupf[seat]]
        assert tuple(np.asarray(E.score(w.state)[i])) == O.score(ref.tichu, ref.finish_order)
        np.testing.assert_array_equal(np.asarray(w.state.tichu_calls[i]),
                                      [bool(x) for x in ref.tichu.tichu_calls])


# --------------------------------------------------------- policy actors

@pytest.fixture(scope="module")
def policy_wave():
    actor, params = tiny_actor()
    seeds, dealt = deal(range(100, 132))
    side = np.tile(np.array([0, 1, 0, 1], np.int32), (32, 1))
    cfg = R.WaveConfig()
    w = run_wave(actor, dealt, seeds, side, jax.random.key(7), cfg)
    return actor, params, w, cfg, side


def test_recorded_logp_equals_a_fresh_rescore(policy_wave):
    actor, params, w, cfg, _ = policy_wave
    hp = U.HParams(minibatch=128, cand_cap=4096, chunk=128)
    rec, _, _ = jax.jit(U.prepare, static_argnames=("record_seats", "hp", "replays", "cd"))(
        w.rollout, w.state, N.init_bundle(jax.random.key(3), "v2_tiny")["critic"],
        cfg.record_seats, hp, cd=jnp.float32)
    for kind in HEADS:
        rows = np.flatnonzero(np.asarray(rec.kind) == U.KIND_CODE[kind])
        assert len(rows), kind
        idx = jnp.asarray(rows, jnp.int32)
        cap = int(np.asarray(rec.cand_len)[rows].sum()) + 1
        lp, _, ok = jax.jit(partial(U.rescore, kind, cd=jnp.float32, cand_cap=cap))(
            params[kind], rec, idx, jnp.ones(len(rows), jnp.bool_))
        assert bool(ok.all())
        np.testing.assert_allclose(np.asarray(lp), np.asarray(rec.logp)[rows],
                                   rtol=1e-5, atol=1e-5, err_msg=kind)


def test_only_learner_seats_are_recorded(policy_wave):
    _, _, w, _, _ = policy_wave
    n = np.asarray(w.rollout.n_steps)
    assert n.shape[1] == 2 and (n >= 3).all()
    kinds = np.asarray(w.rollout.kind)
    assert ((kinds == R.GRAND).sum(-1) == 1).all() and ((kinds == R.SCHUPF).sum(-1) == 1).all()


def test_sides_are_routed_by_seat():
    actor, _ = tiny_actor()
    # side 1 always calls grand, side 0 never
    g = actor.params["grand"]
    bias = jnp.asarray([-100.0, 100.0])[:, None]
    actor.params["grand"] = g | {"out_b": bias, "out_w": jnp.zeros_like(g["out_w"])}
    seeds, dealt = deal(range(8))
    side = np.tile(np.array([0, 1, 0, 1], np.int32), (8, 1))
    w = run_wave(actor, dealt, seeds, side, jax.random.key(0),
                 R.WaveConfig(record_seats=(0, 1, 2, 3)))
    np.testing.assert_array_equal(np.asarray(w.state.grand_calls), side == 1)


def test_new_seeds_compile_nothing(policy_wave):
    actor, _, _, cfg, side = policy_wave
    with assert_no_recompile():
        for k in range(3):
            seeds, dealt = deal(range(200 + 32 * k, 232 + 32 * k))
            jax.block_until_ready(run_wave(actor, dealt, seeds, side, jax.random.key(k), cfg))


def test_wave_runs_without_transfers_or_oob():
    actor, _ = tiny_actor()
    seeds, dealt = deal(range(4))
    side = np.zeros((4, 4), np.int32)
    cfg = R.WaveConfig(max_ticks=2000)
    args = [jax.device_put(x) for x in (dealt, seeds, side)]
    key = jax.random.key(0)
    jax.block_until_ready(run_wave(actor, *args, key, cfg))
    with no_transfers():
        jax.block_until_ready(run_wave(actor, *args, key, cfg))
    checkified(partial(R.run_wave, cfg=cfg))(actor, *args, key)


def test_overflowing_episodes_are_dropped_and_counted():
    actor, _ = tiny_actor()
    seeds, dealt = deal(range(8))
    cfg = R.WaveConfig(steps=6, cands_per_round=40)
    w = run_wave(actor, dealt, seeds, np.zeros((8, 4), np.int32), jax.random.key(1), cfg)
    bad = np.asarray(w.rollout.bad)
    assert bad.any()
    assert (np.asarray(w.rollout.kind)[bad] == -1).all()
    assert (np.asarray(w.rollout.n_steps)[bad] == 0).all()


# ---------------------------------------------------- bf16 on real states

def test_r7_bf16_policy_is_within_one_percent_tv(hashed):
    if not (ROOT / "checkpoints" / "ppo_r7_000_play.pt").exists():
        pytest.skip("no r7 checkpoint")
    from tichubot_jax.models.convert import load_stem
    play = load_stem(ROOT / "checkpoints" / "ppo_r7_000", "v2_big")["play"]
    w, _ = hashed
    rec = U.flatten(w.rollout, (0, 1, 2, 3), jnp.zeros((ROUNDS, 4)),
                    *(jnp.zeros(w.rollout.kind.shape),) * 3)
    rows = jnp.asarray(np.flatnonzero(np.asarray(rec.kind) == R.PLAY), jnp.int32)
    live = jnp.ones(rows.shape[0], jnp.bool_)
    out = {}
    for cd in (jnp.float32, jnp.bfloat16):
        out[cd] = jax.jit(partial(_play_probs, cd=cd))(play, rec, rows, live)
    p32, seg = out[jnp.float32]
    p16, _ = out[jnp.bfloat16]
    n = rows.shape[0]
    tv = 0.5 * jax.ops.segment_sum(jnp.abs(p32 - p16), seg, n + 1)[:n]
    assert float(tv.mean()) < 0.01, float(tv.mean())


def _play_probs(params, rec, idx, live, cd):
    """Per-candidate probabilities of records *idx* (as U.rescore packs them)."""
    from tichubot_jax.models import dists as DI
    obs, _ = U.encode(rec, idx)
    rows = idx.shape[0]
    counts = jnp.where(live, rec.cand_len[idx], 0)
    cap = 64 * rows
    seg, within, _, _ = U._pack(counts, cap)
    row = jnp.minimum(seg, rows - 1)
    tid = jnp.where(seg < rows, rec.cand[jnp.clip(rec.cand_off[idx][row] + within, 0)], 0)
    feats = M.action_features(rec.pos.view[idx][row], tid[:, None])[:, 0]
    logits = N.score_packed(params, N.encode_state(params, obs, cd), feats, seg, rows, True, cd)
    return jnp.where(seg < rows, jnp.exp(DI.segment_logsoftmax(logits, seg, rows)), 0.0), seg
