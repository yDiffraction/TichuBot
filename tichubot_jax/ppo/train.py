"""The run: rollout, critic, four heads, entropy floor, snapshot, eval, save.

    python -m tichubot_jax.ppo.train [--config tichubot_jax/ppo_jax.yaml] [key=value ...]

One process drives every device. Each iteration is two programs (rollout,
learn) and one host read of the metrics. Deal seeds and keys depend only on
``(seed, iteration)``, so a resumed run continues bit for bit.
"""
from __future__ import annotations

import argparse
import dataclasses
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from tichubot_jax import ckpt, config as C, debug
from tichubot_jax import eval as EV
from tichubot_jax import parallel as PL
from tichubot_jax.env import rollout as R
from tichubot_jax.models import nets as N
from tichubot_jax.models.convert import load_stem, save_stem
from tichubot_jax.ppo import update as U

HEADS = C.HEADS
ROOT = Path(__file__).resolve().parents[2]


def _path(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def start_params(cfg: C.Config) -> dict:
    """The start stem's networks; any it lacks (and a cold start) from the seed."""
    cold = N.init_bundle(jax.random.key(cfg.seed), cfg.model)
    cold["critic"] = N.zero_output(cold["critic"])
    loaded = load_stem(_path(cfg.start), cfg.model) if cfg.start else {}
    return {k: jax.tree.map(jnp.asarray, loaded.get(k, cold[k])) for k in HEADS + ("critic",)}


class Trainer:
    def __init__(self, cfg: C.Config, mesh=None, log=print):
        self.mesh = mesh or PL.make_mesh(cfg.devices or None)
        self.n = self.mesh.devices.size
        self.cfg = cfg.check(self.n)
        self.log = log
        self.cd = jnp.bfloat16 if cfg.amp == "bf16" else jnp.float32
        self.normed = N.BUNDLES[cfg.model]["play"].normed
        self.wave_cfg = R.WaveConfig(steps=cfg.steps)
        self.hp = U.HParams(minibatch=cfg.minibatch, cand_cap=cfg.cand_cap, epochs=cfg.epochs,
                            critic_epochs=cfg.critic_epochs, clip=cfg.clip, gamma=cfg.gamma,
                            lam=cfg.lam)
        rep = PL.replicated(self.mesh)
        start = start_params(cfg)
        # Copies: params are donated, and device_put may alias what it is given.
        own = lambda t: jax.tree.map(jnp.copy, jax.device_put(t, rep))
        self.reference = own({k: start[k] for k in HEADS})
        self.rollout = PL.rollout_program(self.mesh, self.wave_cfg)
        self.learn, opts = PL.learn_program(self.mesh, self.wave_cfg, self.hp, cfg.lrs,
                                            cd=self.cd, normed=self.normed)
        self.duel = EV.duel_program(self.mesh)
        params = start
        opt_states = {k: opts[k].init(params[k]) for k in cfg.lrs}
        snapshot = {k: params[k] for k in HEADS}
        self.floor = U.EntropyFloor(cfg.entropy_target, cfg.ent_lr, cfg.ent_coef,
                                    enabled=cfg.entropy_floor)
        self.it = 0
        resume = self._resume_path()
        if resume is not None:
            params, opt_states, snapshot, state = ckpt.load(
                resume, params=params, opt_states=opt_states, snapshot=snapshot)
            self.floor.load_state_dict(state["floor"])
            self.it = int(state["iter"])
            log(f"resumed {resume} at iteration {self.it}")
        self.params, self.opt_states = own(params), own(opt_states)
        self.snapshot = own(snapshot)
        self.side = jax.device_put(
            np.tile(np.array([0, 1, 0, 1], np.int32), (cfg.rounds_per_iter, 1)),
            PL.sharded(self.mesh))
        self._steps_here = 0

    def _resume_path(self):
        r = self.cfg.resume
        if not r:
            return None
        if r == "auto":
            return ckpt.latest(_path(self.cfg.out_dir), self.cfg.prefix)
        return _path(r)

    def _actor(self, a, b, greedy=False, rounds=None):
        stack = jax.tree.map(lambda x, y: jnp.stack([x, y]), a, b)
        return R.PolicyActor(stack, normed=self.normed, cd=self.cd, greedy=greedy,
                             ladder=self.cfg.ladder_for(rounds or self.cfg.parallel))

    def keys(self, it: int):
        return jax.random.split(jax.random.fold_in(jax.random.key(self.cfg.seed), it))

    def seeds(self, it: int) -> np.ndarray:
        rng = np.random.default_rng([self.cfg.seed, it])
        return rng.integers(0, 2**31, self.cfg.rounds_per_iter).astype(np.int32)

    def step(self) -> dict:
        """One iteration; returns the host-side metrics."""
        cfg, it = self.cfg, self.it
        t0 = time.time()
        if cfg.snapshot_every and it % cfg.snapshot_every == 0:
            self.snapshot = jax.tree.map(jnp.copy, {k: self.params[k] for k in HEADS})
        compiles = debug.compile_count()
        kr, kl = self.keys(it)
        seeds = jax.device_put(self.seeds(it), PL.sharded(self.mesh))
        wave = self.rollout(self._actor({k: self.params[k] for k in HEADS}, self.snapshot),
                            seeds, self.side, kr)
        ent = jax.device_put(np.array([self.floor.coef[k] for k in HEADS], np.float32),
                             PL.replicated(self.mesh))
        coefs = dict(self.floor.coef)
        self.params, self.opt_states, stats = self.learn(
            self.params, self.opt_states, wave, kl, ent)
        stats = jax.device_get(stats)
        stats["ticks"], stats["rungs"] = int(wave.ticks), np.asarray(wave.rungs).tolist()
        stats["overflow"] = int(wave.overflow)
        for k in HEADS:
            stats[k] = {n: float(v) for n, v in stats[k].items()} | {"ent_coef": coefs[k]}
            if stats[k]["n"]:
                self.floor.observe(k, stats[k]["entropy0"])
        stats["seconds"] = time.time() - t0
        stats["compiles"] = debug.compile_count() - compiles
        self.it += 1
        self._steps_here += 1
        if self._steps_here > 2 and stats["compiles"]:
            raise RuntimeError(f"iteration {it} compiled {stats['compiles']} programs; "
                               "shapes are leaking into the trace")
        self._check_finite(stats)
        return stats

    @staticmethod
    def _check_finite(stats):
        for k in HEADS + ("critic",):
            bad = {f: stats[k][f] for f in U.FLAGS[2:] if stats[k][f]}
            if bad:
                raise FloatingPointError(f"{k}: non-finite update {bad}")

    def line(self, s: dict) -> str:
        w = s["wave"]
        rounds = max(int(w["rounds"]), 1)
        records = sum(int(w[k]) for k in U.KIND_CODE)
        c = s["critic"]
        out = [f"iter {self.it} - {records} decisions over {rounds} rounds - critic1 "
               f"{float(c['loss']):.5f} ev {float(s['ev']):+.3f} (target sd "
               f"{float(c['target_std']):.3f}, |g| {float(c['grad_norm']):.2f} "
               f"({float(c['grad_clipped']):.0%} clipped)) - calls/round tichu "
               f"{int(w['tichu_calls']) / rounds:.2f} grand {int(w['grand_calls']) / rounds:.2f}"
               + (f" - dropped {int(w['dropped'])} seat-episodes" if int(w["dropped"]) else "")
               + f" - {s['ticks']} ticks, {s['seconds']:.1f}s"]
        for k in HEADS:
            h = s[k]
            tgt = (f"/{self.floor.target.get(k, float('nan')):.4f}" if self.floor.enabled else "")
            out.append(f"  {k:<7}n {int(h['n']):>6}  kl {h['kl']:+.5f}  clip {h['clipfrac']:.3f}  "
                       f"H {h['entropy0']:.4f}{tgt}  ent_coef {h['ent_coef']:.4f}  "
                       f"adv_sd {h['adv_std']:.4f}  dlogp {h['logp_drift']:.2e}  "
                       f"|g| {h['grad_norm']:.2f} ({h['grad_clipped']:.0%} clipped)"
                       + (f"  unusable {int(h['unusable'])}" if h["unusable"] else ""))
        return "\n".join(out)

    def evaluate(self, games: int | None = None) -> dict:
        """Greedy duel, current heads (side 0) vs the start params, on device."""
        seeds, side, rows = EV.deals(self.n, games or self.cfg.eval_games, self.cfg.parallel)
        sh = PL.sharded(self.mesh)
        actor = self._actor({k: self.params[k] for k in HEADS}, self.reference, greedy=True,
                            rounds=rows // self.n)
        outs = [jax.device_get(self.duel(actor, jax.device_put(seeds[i:i + rows], sh),
                                         jax.device_put(side[i:i + rows], sh),
                                         jax.random.key(0)))
                for i in range(0, len(seeds), rows)]
        return EV.summarise(jax.tree.map(lambda *x: np.concatenate(x), *outs))

    def save(self) -> Path:
        cfg = self.cfg
        path = ckpt.save(_path(cfg.out_dir), cfg.prefix, self.it, params=self.params,
                         opt_states=self.opt_states, snapshot=self.snapshot,
                         state={"floor": self.floor.state_dict(),
                                "config": dataclasses.asdict(cfg)})
        if cfg.export_pt:
            try:
                save_stem(jax.device_get(self.params), path / cfg.prefix, cfg.model)
            except ImportError:
                pass
        return path

    def run(self, iters: int | None = None, stop=None):
        cfg = self.cfg
        last = cfg.iters if iters is None else self.it + iters
        while self.it < last:
            stats = self.step()
            self.log(self.line(stats))
            if self.it % cfg.eval_every == 0 or self.it == last:
                self.log(EV.report(self.evaluate()))
                self.log(f"saved {self.save()}")
            if stop is not None and stop(self.it, stats):
                break


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(C.CONFIG_PATH))
    ap.add_argument("overrides", nargs="*", help="key=value")
    a = ap.parse_args(argv)
    cfg = C.load(a.config, **C.parse_overrides(a.overrides))
    print(f"devices {jax.devices()}")
    t = Trainer(cfg)
    print(f"run {cfg.prefix}: seed {cfg.seed}, iterations {t.it + 1}-{cfg.iters}, "
          f"start {cfg.start or 'cold'}, {t.n} devices x {cfg.parallel} rounds")
    t.run()


if __name__ == "__main__":
    main()
