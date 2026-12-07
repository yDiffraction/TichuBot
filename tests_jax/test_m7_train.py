"""M7: driver, save/resume, the on-device duel, .pt export."""
import os

import jax
import numpy as np
import pytest

from tichubot_jax import ckpt
from tichubot_jax import config as C
from tichubot_jax import eval as EV
from tichubot_jax.ppo.train import Trainer


def _cfg(tmp_path, **kw):
    base = dict(model="tiny", amp="", start="", devices=2, parallel=16, rounds_per_iter=32,
                seed=3, minibatch=64, cand_cap=2048, snapshot_every=3, eval_every=10**6,
                eval_games=32, out_dir=str(tmp_path), export_pt=False, lr_policy=1e-3,
                lr_head=1e-3)
    return C.load(None, **(base | kw))


def _host(t: Trainer):
    return jax.device_get((t.params, t.opt_states, t.snapshot)), t.floor.state_dict()


def test_config_file_and_checks():
    cfg = C.load()
    assert (cfg.model, cfg.start, cfg.rounds_per_iter, cfg.parallel) == (
        "v2_big", "checkpoints/ppo_r7_000", 16384, 2048)
    cfg.check(8)
    with pytest.raises(ValueError):
        cfg.check(4)
    with pytest.raises(ValueError):
        C.load(None, bogus=1)
    assert C.parse_overrides(["iters=3", "amp=''"]) == {"iters": 3, "amp": ""}


def test_four_iterations_equal_two_resume_two(tmp_path):
    straight = Trainer(_cfg(tmp_path / "a"), log=lambda *_: None)
    for _ in range(4):
        straight.step()          # raises if iterations 3-4 compile anything
    want = _host(straight)

    first = Trainer(_cfg(tmp_path / "b"), log=lambda *_: None)
    first.step(), first.step()
    first.save()
    second = Trainer(_cfg(tmp_path / "b", resume="auto"), log=lambda *_: None)
    assert second.it == 2
    second.step(), second.step()
    got = _host(second)
    assert got[1] == want[1]
    for x, y in zip(jax.tree.leaves(got[0]), jax.tree.leaves(want[0])):
        np.testing.assert_array_equal(x, y)
    moved = [float(np.abs(a - b).max()) for a, b in
             zip(jax.tree.leaves(want[0][0]), jax.tree.leaves(jax.device_get(first.reference)))
             if a.shape == b.shape]
    assert max(moved) > 0


def test_checkpoint_rejects_a_different_layout(tmp_path):
    t = Trainer(_cfg(tmp_path), log=lambda *_: None)
    path = t.save()
    assert ckpt.latest(tmp_path, "ppo_jax") == path
    other = Trainer(_cfg(tmp_path / "x", model="v2_tiny"), log=lambda *_: None)
    with pytest.raises((KeyError, ValueError)):
        ckpt.load(path, params=other.params, opt_states=other.opt_states,
                  snapshot=other.snapshot)


def test_duel_of_a_policy_with_itself_is_even(tmp_path):
    t = Trainer(_cfg(tmp_path), log=lambda *_: None)
    r = t.evaluate(32)
    assert r["rounds"] == 64 and r["margin"] == 0.0
    assert r["wins"] == r["losses"]
    assert r["points_per_round"]["now"] == r["points_per_round"]["start"]
    assert "margin" in EV.report(r)


def test_export_loads_back(tmp_path):
    pytest.importorskip("torch")
    from tichubot_jax.models.convert import load_stem
    t = Trainer(_cfg(tmp_path, export_pt=True), log=lambda *_: None)
    path = t.save()
    back = load_stem(path / "ppo_jax", "tiny")
    assert set(back) == {"play", "tichu", "grand", "schupf", "critic"}
    for x, y in zip(jax.tree.leaves(back), jax.tree.leaves(jax.device_get(t.params))):
        np.testing.assert_array_equal(np.asarray(x), y)


@pytest.mark.skipif(not os.environ.get("TICHU_JAX_SLOW"), reason="set TICHU_JAX_SLOW=1")
def test_tiny_run_beats_its_start(tmp_path):
    t = Trainer(_cfg(tmp_path, devices=4, parallel=64, rounds_per_iter=256, minibatch=256,
                     cand_cap=4096, snapshot_every=10), log=lambda *_: None)
    for _ in range(30):
        t.step()
    r = t.evaluate(500)
    assert r["margin"] > 3 * r["margin_stderr"], EV.report(r)
