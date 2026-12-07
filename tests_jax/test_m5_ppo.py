"""M5: returns and GAE vs tensor_ppo, the update's invariants, the entropy floor."""
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tichubot_jax.debug import assert_no_recompile
from tichubot_jax.env import rollout as R
from tichubot_jax.game import state as S
from tichubot_jax.models import nets as N
from tichubot_jax.ppo import returns as RET
from tichubot_jax.ppo import update as U

HEADS = ("play", "tichu", "grand", "schupf")
HP = U.HParams(minibatch=128, cand_cap=4096, chunk=128, epochs=2, critic_epochs=1)
ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------- returns

def _block(seed=0, b=6, r=2, t=9):
    rng = np.random.default_rng(seed)
    n_steps = rng.integers(0, t + 1, size=(b, r)).astype(np.int32)
    valid = np.arange(t)[None, None, :] < n_steps[..., None]
    values = np.where(valid, rng.normal(size=(b, r, t)), 0.0).astype(np.float32)
    reward = rng.normal(size=(b, r)).astype(np.float32)
    return valid, n_steps, reward, values


def _gae_reference(valid, n_steps, reward, values, gamma, lam):
    adv = np.zeros_like(values)
    for b in range(valid.shape[0]):
        for r in range(valid.shape[1]):
            n, carry = int(n_steps[b, r]), 0.0
            for t in reversed(range(n)):
                nxt = values[b, r, t + 1] if t + 1 < n else 0.0
                rew = reward[b, r] if t == n - 1 else 0.0
                carry = rew + gamma * nxt - values[b, r, t] + gamma * lam * carry
                adv[b, r, t] = carry
    return adv, adv + values


@pytest.mark.parametrize("gamma,lam", [(1.0, 0.95), (0.9, 0.8)])
def test_gae_matches_a_loop(gamma, lam):
    valid, n_steps, reward, values = _block()
    adv, ret = RET.gae(valid, n_steps, reward, values, gamma, lam)
    want_adv, want_ret = _gae_reference(valid, n_steps, reward, values, gamma, lam)
    np.testing.assert_allclose(np.asarray(adv), want_adv, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(ret), want_ret, rtol=1e-5, atol=1e-6)


def test_returns_match_tensor_ppo():
    torch = pytest.importorskip("torch")
    from tichubot.rl.ppo import tensor_ppo as TP
    valid, n_steps, reward, values = _block(1)
    roll = SimpleNamespace(valid=torch.from_numpy(valid), n_steps=torch.from_numpy(n_steps))
    t = torch.from_numpy
    adv, ret = TP.advantages(roll, t(reward), t(values), 1.0, 0.95)
    got = RET.gae(valid, n_steps, reward, values, 1.0, 0.95)
    np.testing.assert_allclose(np.asarray(got[0]), adv.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(got[1]), ret.numpy(), rtol=1e-5, atol=1e-6)
    ev = TP.explained_variance(t(values), roll, t(reward))
    assert float(RET.explained_variance(values, valid, reward)) == pytest.approx(ev, rel=1e-5)
    seeds = np.array([3, 5, 3, 3, 9, 5])
    r4 = np.random.default_rng(2).normal(size=(6, 4)).astype(np.float32)
    np.testing.assert_allclose(np.asarray(RET.replay_baseline(seeds, r4)),
                               TP.replay_baseline(t(seeds), t(r4)).numpy(), rtol=1e-6)


def test_terminal_rewards_are_zero_sum_by_team():
    seeds = np.arange(4, dtype=np.int32)
    from tichubot_jax.game import engine as E, driver as D
    dealt = S.deal_hands_host(seeds)
    st = D.opening(S.from_hands(S.hand_masks(dealt)), seeds, dealt, D.HashChooser())
    st = E.done(D.run_rounds(st, seeds, D.HashChooser()).state)
    r = np.asarray(RET.terminal_rewards(st))
    np.testing.assert_allclose(r[:, 0], r[:, 2]) and np.testing.assert_allclose(r[:, 0], -r[:, 1])
    sc = np.asarray(E.score(st))
    np.testing.assert_allclose(r[:, 0], (sc[:, 0] - sc[:, 1]) / 800.0)


# --------------------------------------------------------------- update

@pytest.fixture(scope="module")
def setup():
    p = N.init_bundle(jax.random.key(1), "v2_tiny")
    stack = jax.tree.map(lambda a: jnp.stack([a, a]), {k: p[k] for k in HEADS})
    actor = R.PolicyActor(stack, cd=jnp.float32, ladder=(32, 128, 512, 4096))
    cfg = R.WaveConfig()
    side = np.tile(np.array([0, 1, 0, 1], np.int32), (32, 1))
    run = jax.jit(R.run_wave, static_argnames="cfg")
    prep = jax.jit(U.prepare, static_argnames=("record_seats", "hp", "replays", "cd"))

    def records(seeds, key, critic2=None):
        seeds = np.asarray(seeds, np.int32)
        w = run(actor, S.deal_hands_host(seeds), seeds, side, jax.random.key(key), cfg)
        return prep(w.rollout, w.state, p["critic"], cfg.record_seats, HP, cd=jnp.float32,
                    critic2_params=critic2)[0]

    return p, records


def _updater(kind, lr):
    opt = U.optimizer(lr)
    fn = jax.jit(partial(U.update_head, kind, opt=opt, hp=HP, normed=True, cd=jnp.float32))
    return fn, opt


@pytest.mark.parametrize("kind", HEADS)
def test_ratio_is_one_while_the_weights_do_not_move(setup, kind):
    p, records = setup
    rec = records(range(32), 0)
    fn, opt = _updater(kind, 0.0)
    params, _, st = fn(p[kind], opt.init(p[kind]), rec, jax.random.key(0), 0.0)
    assert abs(float(st["kl"])) < 1e-6 and float(st["clipfrac"]) == 0.0
    assert float(st["logp_drift"]) < 1e-5 and int(st["unusable"]) == 0
    for a, b in zip(jax.tree.leaves(params), jax.tree.leaves(p[kind])):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("kind", HEADS)
def test_padding_rows_change_no_gradient(setup, kind):
    p, records = setup
    rec = records(range(32), 0)
    rows = np.flatnonzero(np.asarray(rec.kind) == U.KIND_CODE[kind])[:20]
    adv = jnp.asarray(np.random.default_rng(0).normal(size=len(rows)).astype(np.float32))

    def grads(idx, live, adv):
        def loss(q):
            lp, ent, ok = U.rescore(kind, q, rec, idx, live, cd=jnp.float32, cand_cap=2048)
            return U.ppo_loss(lp, jax.lax.stop_gradient(lp) - 0.05, adv, ent,
                              ok.astype(jnp.float32), 0.2, 0.01)[0]
        return jax.grad(loss)(p[kind])

    idx = jnp.asarray(rows, jnp.int32)
    plain = grads(idx, jnp.ones(len(rows), jnp.bool_), adv)
    pad_idx = jnp.concatenate([idx, jnp.full(12, int(rows[0]), jnp.int32)])
    live = jnp.arange(len(rows) + 12) < len(rows)
    padded = grads(pad_idx, live, jnp.concatenate([adv, jnp.full(12, 5.0)]))
    for a, b in zip(jax.tree.leaves(plain), jax.tree.leaves(padded)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-7)


def test_updates_learn_and_new_record_counts_compile_nothing(setup):
    p, records = setup
    rec = records(range(32), 0)
    fns = {k: _updater(k, 1e-3) for k in HEADS}
    copt = U.optimizer(3e-4)
    ucrit = jax.jit(partial(U.update_critic, opt=copt, hp=HP, cd=jnp.float32))

    def iteration(rec, params, states):
        out = {}
        for k in HEADS:
            fn, _ = fns[k]
            params[k], states[k], out[k] = fn(params[k], states[k], rec, jax.random.key(1), 0.01)
        params["critic"], states["critic"], out["critic"] = ucrit(
            params["critic"], states["critic"], rec, jax.random.key(2))
        return out

    params = dict(p)
    states = {k: fns[k][1].init(p[k]) for k in HEADS} | {"critic": copt.init(p["critic"])}
    first = iteration(rec, params, states)
    for k in HEADS:
        assert np.isfinite(float(first[k]["loss"])) and float(first[k]["kl"]) > 0
    rec2 = records(range(500, 532), 3)
    assert int((rec2.kind >= 0).sum()) != int((rec.kind >= 0).sum())
    with assert_no_recompile():
        second = iteration(rec2, params, states)
        jax.block_until_ready(second)
    # The critic, fitted twice on similar data, gets better at it.
    again = iteration(rec2, params, states)
    assert float(again["critic"]["loss"]) < float(second["critic"]["loss"])


def test_entropy_floor_matches_ppo():
    pytest.importorskip("torch")
    from tichubot.rl.ppo.ppo import EntropyFloor
    a, b = U.EntropyFloor(1.0, 0.1, 0.01), EntropyFloor(1.0, 0.1, 0.01)
    for h in (0.9, 0.7, 0.5, 1.2, 0.95, float("nan"), 0.6):
        a.observe("play", h)
        b.observe("play", h)
        assert a.coef == b.coef and a.target == b.target


# ------------------------------------------------- golden (r7, opt-in)

@pytest.mark.skipif(not os.environ.get("TICHU_JAX_GOLDEN"), reason="set TICHU_JAX_GOLDEN=1")
def test_r7_first_iteration_matches_the_tpu_run():
    from tichubot_jax.ppo.golden import run
    s = run(rounds=int(os.environ.get("TICHU_JAX_GOLDEN_ROUNDS", "256")))
    assert 24 <= s["records_per_round"] <= 29            # 54137 / 2048 = 26.4
    assert 6.5 <= s["cands_per_play_record"] <= 10.5     # 8.5
    assert 0.2 <= s["pass_frac"] <= 0.32                 # 0.26
    assert s["ev"] > 0.25                                # 0.46
    assert 0.35 <= s["play"]["entropy0"] <= 0.7          # 0.52
    assert 2.8 <= s["schupf"]["entropy0"] <= 3.5         # 3.14


def test_critic2_feeds_the_heads_and_fits_its_blend(setup):
    p, records = setup
    c2 = N.init_bundle(jax.random.key(9), "v2_tiny", critic2=True)["critic2"]
    rec1, rec2 = records(range(32), 0), records(range(32), 0, critic2=c2)
    np.testing.assert_array_equal(np.asarray(rec1.ret), np.asarray(rec2.ret))
    assert not np.allclose(np.asarray(rec1.adv), np.asarray(rec2.adv))
    target = 0.9 * rec2.value + 0.1 * rec2.mc
    opt = U.optimizer(3e-4)
    fn = jax.jit(partial(U.update_critic, opt=opt, hp=HP, cd=jnp.float32, view="state"))
    _, _, st = fn(c2, opt.init(c2), rec2, jax.random.key(0), target)
    assert np.isfinite(float(st["loss"])) and float(st["target_std"]) > 0
