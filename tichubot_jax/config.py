"""Run settings: ``ppo_jax.yaml`` (same keys as ``ppo.yaml`` where they still apply)."""
from __future__ import annotations

import dataclasses
import random
from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).with_name("ppo_jax.yaml")
HEADS = ("play", "tichu", "grand", "schupf")


@dataclass(frozen=True)
class Config:
    model: str = "v2_big"
    amp: str = "bf16"                 # "" for fp32 compute
    start: str = "checkpoints/ppo_r7_000"   # stem of .pt files; "" starts cold
    resume: str = ""                  # "auto", a JAX checkpoint dir, or ""
    iters: int = 1000
    devices: int = 0                  # 0: every device
    parallel: int = 2048              # rounds per device per iteration
    rounds_per_iter: int = 16384      # must equal devices * parallel
    snapshot_every: int = 10
    seed: int | None = None
    steps: int = 48                   # T, decisions per seat-episode
    ladder: tuple[int, ...] = ()      # scorer capacities; () = (B/4, B, 4B, 48B)
    gamma: float = 1.0
    lam: float = 0.95
    clip: float = 0.2
    entropy_floor: bool = True
    ent_coef: float = 0.01
    entropy_target: float = 1.0
    ent_lr: float = 0.1
    epochs: int = 4
    critic_epochs: int = 2
    minibatch: int = 4096
    cand_cap: int = 49152
    lr_policy: float = 1e-4
    lr_head: float = 1e-4
    lr_critic: float = 3e-4
    eval_every: int = 200
    eval_games: int = 5000
    prefix: str = "ppo_jax"
    out_dir: str = "checkpoints/jax"
    export_pt: bool = True            # also write .pt files for eval/simulate.py

    @property
    def lrs(self) -> dict:
        return {"critic": self.lr_critic, "play": self.lr_policy,
                **{k: self.lr_head for k in HEADS[1:]}}

    def ladder_for(self, b: int) -> tuple[int, ...]:
        return self.ladder or (max(b // 4, 1), b, 4 * b, max(48 * b, 16384))

    def check(self, n_devices: int) -> "Config":
        if self.rounds_per_iter != n_devices * self.parallel:
            raise ValueError(f"rounds_per_iter {self.rounds_per_iter} != {n_devices} devices "
                             f"x parallel {self.parallel}")
        if self.model not in ("v2_big", "v2", "tiny", "v2_tiny"):
            raise ValueError(f"unknown model {self.model}")
        return self


def load(path: Path | str | None = CONFIG_PATH, **overrides) -> Config:
    raw = {}
    if path:
        raw = yaml.safe_load(Path(path).read_text()) or {}
    raw |= overrides
    names = {f.name for f in dataclasses.fields(Config)}
    unknown = set(raw) - names
    if unknown:
        raise ValueError(f"unknown config keys {sorted(unknown)}")
    if "ladder" in raw:
        raw["ladder"] = tuple(raw["ladder"] or ())
    cfg = Config(**raw)
    if cfg.seed is None:
        cfg = dataclasses.replace(cfg, seed=random.randrange(2**31))
    return cfg


def parse_overrides(items) -> dict:
    """``key=value`` strings, values read as YAML."""
    out = {}
    for item in items:
        key, _, value = item.partition("=")
        out[key] = yaml.safe_load(value)
    return out
