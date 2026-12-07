"""M8: programs compile and fit; full-size config runs; TPU deviceless compile."""
import dataclasses
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tichubot_jax import aot
from tichubot_jax import config as C
from tichubot_jax import parallel as PL

ROOT = Path(__file__).resolve().parents[1]
R7 = ROOT / "checkpoints" / "ppo_r7_000_play.pt"


def _small(n, **kw):
    base = dict(model="tiny", seed=0, devices=n, parallel=32, rounds_per_iter=32 * n,
                minibatch=256, cand_cap=4096, eval_games=64)
    return C.load(None, **(base | kw))


def test_programs_compile_and_fit_on_8_devices():
    res = aot.analyse(_small(8), PL.make_mesh(8), log=lambda *_: None)
    assert set(res) == {"rollout", "learn", "duel"}
    assert all(r["fits"] for r in res.values())


@pytest.mark.skipif(importlib.util.find_spec("libtpu") is None, reason="needs libtpu")
def test_tpu_deviceless_compile():
    """The real config (~3 min). Below ~2048 rounds per chip the TPU layout pass
    stalls on the rollout loop, so this is the size that is checked."""
    mesh = aot.tpu_mesh("v5e:2x4")
    cfg = dataclasses.replace(C.load(C.CONFIG_PATH, seed=0), devices=8)
    res = aot.analyse(cfg, mesh, scale=1.0, log=print)
    assert all(r["fits"] for r in res.values())


@pytest.mark.skipif(not os.environ.get("TICHU_JAX_FULL"), reason="set TICHU_JAX_FULL=1")
def test_full_config_iteration_on_cpu(tmp_path):
    """The real recipe (v2_big from r7, bf16) for one small iteration; the learn
    program takes ~9 GiB of host RAM per CPU device, hence one."""
    from tichubot_jax.ppo.train import Trainer
    cfg = C.load(C.CONFIG_PATH, devices=1, parallel=128, rounds_per_iter=128, seed=0,
                 out_dir=str(tmp_path), export_pt=False)
    t = Trainer(cfg, log=print)
    s = t.step()
    print(t.line(s))
    w = s["wave"]
    per_round = sum(int(w[k]) for k in ("play", "tichu", "grand", "schupf")) / int(w["rounds"])
    assert 22 < per_round < 31 and int(w["dropped"]) <= 2
    assert 0.3 < s["play"]["entropy0"] < 0.8 and s["play"]["unusable"] == 0
    r = t.evaluate(64)
    assert abs(r["margin"]) < 4 * r["margin_stderr"] + 1
    assert t.save().exists()


@pytest.mark.skipif(not (os.environ.get("TICHU_JAX_GOLDEN") and R7.exists()),
                    reason="set TICHU_JAX_GOLDEN=1")
def test_fingerprint_matches_the_record():
    from tichubot_jax.ppo import golden
    want = json.loads(golden.RECORD.read_text())["fingerprint"]
    got = golden.fingerprint(want["rounds"], want["seed"])
    assert got == want
