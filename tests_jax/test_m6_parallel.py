"""M6: rollout and update under shard_map on 8 fake CPU devices."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tichubot_jax import parallel as PL
from tichubot_jax.env import rollout as R
from tichubot_jax.models import nets as N
from tichubot_jax.ppo import update as U

B = 8                      # rounds per device
CFG = R.WaveConfig()
LRS = {"critic": 3e-4, "play": 1e-4, "tichu": 1e-4, "grand": 1e-4, "schupf": 1e-4}
ENT = np.full(4, 0.01, np.float32)


def _params(seed=0):
    p = N.init_bundle(jax.random.key(seed), "tiny")
    p["critic"] = N.zero_output(p["critic"])
    return p


def _actor(params, b, greedy=False):
    stack = jax.tree.map(lambda a: jnp.stack([a, a]), {k: params[k] for k in PL.HEADS})
    return R.PolicyActor(stack, normed=False, cd=jnp.float32, greedy=greedy,
                         ladder=(max(b // 4, 1), b, 4 * b, max(48 * b, 2048)))


def _inputs(rounds, seed=0):
    seeds = np.random.default_rng(seed).integers(0, 2**31, rounds).astype(np.int32)
    return seeds, np.tile(np.array([0, 1, 0, 1], np.int32), (rounds, 1))


def _opt_states(params):
    return {k: U.optimizer(lr).init(params[k]) for k, lr in LRS.items()}


def _copy(tree):
    return jax.tree.map(jnp.copy, tree)


@pytest.fixture(scope="module")
def mesh8():
    return PL.make_mesh(8)


@pytest.fixture(scope="module")
def wave8(mesh8):
    params = _params()
    w = PL.rollout_program(mesh8, CFG)(_actor(params, B), *_inputs(8 * B), jax.random.key(1))
    return params, jax.device_get(w)


def _learn(mesh, hp, params, wave, key=2):
    learn, _ = PL.learn_program(mesh, CFG, hp, LRS, cd=jnp.float32, normed=False)
    return learn(_copy(params), _opt_states(params), wave, jax.random.key(key), ENT)


def test_params_stay_identical_across_devices(mesh8):
    params = _params()
    roll = PL.rollout_program(mesh8, CFG)
    learn, opts = PL.learn_program(mesh8, CFG, U.HParams(minibatch=64, cand_cap=4096, chunk=64),
                                   LRS, cd=jnp.float32, normed=False)
    ost = _opt_states(params)
    p = _copy(params)
    for it in range(3):
        w = roll(_actor(p, B), *_inputs(8 * B, it), jax.random.key(it))
        p, ost, st = learn(p, ost, w, jax.random.key(100 + it), ENT)
    for k in PL.HEADS + ("critic",):
        assert st[k]["nonfinite_params"] == 0 and st[k]["nonfinite_local"] == 0
    copies = PL.per_device(mesh8, p)
    for x in jax.tree.leaves(copies):
        assert (np.asarray(x) == np.asarray(x[:1])).all()
    moved = jax.tree.leaves(jax.tree.map(lambda a, b: float(jnp.abs(a - b).max()), p, params))
    assert max(moved) > 0


def _uneven(wave):
    """Device 0 keeps every record, devices 1-3 one round each, 4-7 none."""
    kind = np.array(wave.rollout.kind)
    rows = np.arange(kind.shape[0])
    dev, local = rows // B, rows % B
    keep = (dev == 0) | ((dev <= 3) & (local == 0))
    kind[~keep] = -1
    return wave._replace(rollout=wave.rollout._replace(kind=kind))


def test_uneven_devices_weigh_every_record_alike(mesh8, wave8):
    """One minibatch per epoch: 8 uneven devices and 1 device see the same mean loss."""
    params, wave = wave8
    wave = _uneven(wave)
    hp = U.HParams(minibatch=1024, cand_cap=16384, chunk=256, epochs=1, critic_epochs=1)
    _, _, s8 = _learn(mesh8, hp, params, wave)
    _, _, s1 = _learn(PL.make_mesh(1), hp, params, wave)
    s8, s1 = jax.device_get(s8), jax.device_get(s1)
    assert s8["wave"] == s1["wave"]
    assert s8["play"]["n"] == s1["play"]["n"] > 0
    for k in PL.HEADS + ("critic",):
        for name in ("loss", "grad_norm") + (() if k == "critic" else ("entropy0", "adv_std")):
            np.testing.assert_allclose(s8[k][name], s1[k][name], rtol=2e-4, err_msg=f"{k} {name}")
    np.testing.assert_allclose(s8["ev"], s1["ev"], rtol=1e-4, atol=1e-6)


def test_uneven_step_counts_do_not_hang(mesh8, wave8):
    params, wave = wave8
    hp = U.HParams(minibatch=16, cand_cap=2048, chunk=64, epochs=2, critic_epochs=1)
    p, _, st = _learn(mesh8, hp, params, _uneven(wave))
    st = jax.device_get(st)
    for k in PL.HEADS:
        assert st[k]["nonfinite_grad"] == 0 and st[k]["unusable"] == 0
    for x in jax.tree.leaves(PL.per_device(mesh8, p)):
        assert (np.asarray(x) == np.asarray(x[:1])).all()


def test_rerun_is_bitwise_identical(mesh8):
    params = _params(3)
    roll = PL.rollout_program(mesh8, CFG)
    hp = U.HParams(minibatch=64, cand_cap=4096, chunk=64, epochs=1, critic_epochs=1)
    outs = []
    for _ in range(2):
        w = roll(_actor(params, B), *_inputs(8 * B, 5), jax.random.key(7))
        outs.append((w, _learn(mesh8, hp, params, w, key=9)))
    (wa, a), (wb, b) = outs
    for x, y in zip(jax.tree.leaves((wa, a)), jax.tree.leaves((wb, b))):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_one_device_and_eight_agree(mesh8):
    params = _params(4)
    seeds, side = _inputs(8 * B, 11)
    one = PL.make_mesh(1)
    # Greedy: the same deals give the same rounds, whatever the split.
    w8 = PL.rollout_program(mesh8, CFG)(_actor(params, B, True), seeds, side, jax.random.key(0))
    w1 = PL.rollout_program(one, CFG)(_actor(params, 8 * B, True), seeds, side, jax.random.key(0))
    for x, y in zip(jax.tree.leaves(w8.rollout._replace(logp=0)),
                    jax.tree.leaves(w1.rollout._replace(logp=0))):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    np.testing.assert_allclose(np.asarray(w8.rollout.logp), np.asarray(w1.rollout.logp),
                               atol=1e-5)
    np.testing.assert_array_equal(np.asarray(w8.state.won), np.asarray(w1.state.won))
    # Sampling: different noise per device, the same statistics.
    seeds, side = _inputs(16 * B, 12)
    s8 = PL.rollout_program(mesh8, CFG)(_actor(params, 2 * B), seeds, side, jax.random.key(1))
    s1 = PL.rollout_program(one, CFG)(_actor(params, 16 * B), seeds, side, jax.random.key(1))
    k8, k1 = np.asarray(s8.rollout.kind), np.asarray(s1.rollout.kind)
    assert not (k8 == k1).all()
    for c in (R.TICHU, R.PLAY):
        a, b = (k8 == c).sum(), (k1 == c).sum()
        assert abs(a - b) < 0.15 * max(a, b), (c, a, b)
