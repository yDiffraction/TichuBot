"""Behavioural cloning for the three non-play heads, straight off the logs.
    python -m tichubot.scripts.train_aux_bc --train-dir data/input/train \
        --val-dir data/input/val --steps 200000

Trains :class:`GrandTichuCaller`, :class:`TichuCaller` and :class:`Schupfer` in
one pass.  They share no parameters, but they do share the expensive part — the
replay — so splitting them into three runs would mean replaying the corpus three
times for three MLPs that together are smaller than one layer of the play policy.

No Parquet stage: :class:`TchStream` reads ``.tch`` logs in the DataLoader
workers, replays them and hands over finished batches.  See
``tichubot.data.preprocess.aux_decisions`` for what counts as a decision — in
particular a tichu is a per-turn choice that exists only while a seat has not
played a card, so its samples are neither one-per-game nor one-per-seat.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from tichubot.data.dataset import TchStream, make_dataloader
from tichubot.data.schema import HAND_SLICE, STATE_DIM
from tichubot.rl.models.model_type import bundle as model_bundle
from tichubot.rl.models.schupfen import (
    N_CARDS,
    N_SCHUPF_SLOTS,
    SCHUPF_FEATURE_IDX,
    SCHUPFEN_ACTION_DIM,
    SCHUPFEN_STATE_DIM,
    Schupfer,
    schupf_choose,
)
from tichubot.rl.models.tichu_calling import (
    TICHU_ACTION_DIM,
    TICHU_STATE_DIM,
    GrandTichuCaller,
    TichuCaller,
)

#: Which architecture and dtype the three aux heads are, by the same
#: bundle name ``ppo.py --model`` takes.  See ``rl/models/model_type.py``.
MODEL = "v1"

CKPT_DIR = Path("checkpoints")

# The gather and the greedy pick live in rl/schupfen.py, next to the widths they
# have to agree with: eval/simulate.py runs the trained Schupfer and needs both,
# and importing them from a training script would drag the streaming DataLoader
# into the evaluator.
assert TICHU_STATE_DIM == STATE_DIM, "the callers read the whole state vector"


# --------------------------------------------------------------------- losses

def schupf_loss(logits, states, targets):
    """Three 56-way softmaxes over the cards actually held.

    The blocks are independent: they pick for fixed recipients, not in sequence,
    and nothing in the 146-dim state says what the earlier blocks chose.  The
    three cards must of course be distinct, which is enforced at selection time
    (:func:`schupf_choose`) rather than in the loss.
    """
    b = logits.shape[0]
    hand = states[:, HAND_SLICE] > 0                       # [B, 56]
    masked = logits.view(b, N_SCHUPF_SLOTS, N_CARDS).masked_fill(
        ~hand.unsqueeze(1), float("-inf")
    )
    return F.cross_entropy(masked.reshape(-1, N_CARDS), targets.reshape(-1)), masked


def caller_metrics(logits, labels) -> dict:
    """Base rate, accuracy and precision/recall at the 0.5 threshold.

    Accuracy alone says nothing on a head whose positives are a few percent —
    predicting "never call" scores in the high nineties.
    """
    pred = logits.detach().squeeze(-1) > 0
    pos = labels > 0.5
    tp = (pred & pos).sum().item()
    return {
        "base": pos.float().mean().item(),
        "acc": (pred == pos).float().mean().item(),
        "prec": tp / max(pred.sum().item(), 1),
        "rec": tp / max(pos.sum().item(), 1),
    }


# ----------------------------------------------------------------------- step

class AuxHeads:
    """The three models, their gathers and the one optimizer over all of them.

    Summing the losses under a single AdamW is identical to three optimizers —
    the models share no parameters — and keeps the step to one backward pass.
    """

    def __init__(self, device: str, lr: float, weight_decay: float, fused: bool,
                 gt_pos_weight: float, tichu_pos_weight: float):
        # From the bundle rather than from constants: this used to be the
        # fourth copy of the same three widths, free to drift away from the
        # three that ppo.py loads them back into.
        types = model_bundle(MODEL)
        self.grand_tichu = types["grand"].build().to(device)
        self.tichu = types["tichu"].build().to(device)
        self.schupf = types["schupf"].build().to(device)
        self.models = {"grand_tichu": self.grand_tichu, "tichu": self.tichu, "schupf": self.schupf}

        params = [p for m in self.models.values() for p in m.parameters()]
        self.optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=fused)
        self.schupf_idx = torch.from_numpy(SCHUPF_FEATURE_IDX).to(device)
        self.gt_pos_weight = torch.tensor(gt_pos_weight, device=device)
        self.tichu_pos_weight = torch.tensor(tichu_pos_weight, device=device)

    def train(self):
        for m in self.models.values():
            m.train()

    def eval(self):
        for m in self.models.values():
            m.eval()

    def forward(self, batch: dict) -> tuple[torch.Tensor, dict]:
        gt_logits = self.grand_tichu(batch["gt_state"])
        tichu_logits = self.tichu(batch["tichu_state"])
        schupf_states = batch["schupf_state"].index_select(1, self.schupf_idx)
        schupf_logits = self.schupf(schupf_states)

        gt_loss = F.binary_cross_entropy_with_logits(
            gt_logits.squeeze(-1), batch["gt_label"], pos_weight=self.gt_pos_weight)
        tichu_loss = F.binary_cross_entropy_with_logits(
            tichu_logits.squeeze(-1), batch["tichu_label"], pos_weight=self.tichu_pos_weight)
        sc_loss, _ = schupf_loss(schupf_logits, schupf_states, batch["schupf_target"])

        stats = {"grand_tichu": gt_loss.item(), "tichu": tichu_loss.item(), "schupf": sc_loss.item()}
        for name, logits, labels in (("grand_tichu", gt_logits, batch["gt_label"]),
                                     ("tichu", tichu_logits, batch["tichu_label"])):
            stats.update({f"{name}_{k}": v for k, v in caller_metrics(logits, labels).items()})

        picks = schupf_choose(schupf_logits.detach(), schupf_states)
        hit = picks == batch["schupf_target"]
        stats["schupf_slot_acc"] = hit.float().mean().item()
        stats["schupf_exact"] = hit.all(dim=1).float().mean().item()

        return gt_loss + tichu_loss + sc_loss, stats

    def step(self, batch: dict) -> dict:
        self.optimizer.zero_grad(set_to_none=True)
        loss, stats = self.forward(batch)
        loss.backward()
        for m in self.models.values():
            torch.nn.utils.clip_grad_norm_(m.parameters(), 20.0)
        self.optimizer.step()
        return stats

    def save(self, out_dir: Path, suffix: str = "") -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, model in self.models.items():
            torch.save(model.state_dict(), out_dir / f"aux_{name}{suffix}.pt")


def _format(stats: dict) -> str:
    return (
        f"gt {stats['grand_tichu']:.4f} (base {stats['grand_tichu_base']:.3f} "
        f"acc {stats['grand_tichu_acc']:.3f} P {stats['grand_tichu_prec']:.3f} "
        f"R {stats['grand_tichu_rec']:.3f})  "
        f"tichu {stats['tichu']:.4f} (base {stats['tichu_base']:.3f} "
        f"acc {stats['tichu_acc']:.3f} P {stats['tichu_prec']:.3f} R {stats['tichu_rec']:.3f})  "
        f"schupf {stats['schupf']:.4f} (slot {stats['schupf_slot_acc']:.3f} "
        f"exact {stats['schupf_exact']:.3f})"
    )


def _mean(rows: list[dict]) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


# ------------------------------------------------------------------ train loop

def train(heads: AuxHeads, loader, steps: int, device: str, log_every: int,
          eval_every: int, val_batches: list[dict] | None, out_dir: Path) -> None:
    heads.train()
    pbar = tqdm(desc="aux bc", total=steps)
    window: list[dict] = []
    step = 0

    for batch in loader:
        # non_blocking pairs with the loader's pin_memory: the copy overlaps the
        # tail of the previous step instead of stalling on it.
        b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        window.append(heads.step(b))
        step += 1
        pbar.update(1)
        pbar.set_postfix(loss=window[-1]["grand_tichu"] + window[-1]["tichu"] + window[-1]["schupf"])

        if step % log_every == 0:
            pbar.write(f"step {step}  train  {_format(_mean(window))}")
            window = []

        if val_batches and step % eval_every == 0:
            pbar.write(f"step {step}  val    {_format(evaluate(heads, val_batches, device))}")
            heads.train()
            heads.save(out_dir)

        if step >= steps:
            break

    pbar.close()
    heads.save(out_dir)


@torch.no_grad()
def evaluate(heads: AuxHeads, val_batches: list[dict], device: str) -> dict:
    heads.eval()
    rows = []
    for batch in val_batches:
        b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        rows.append(heads.forward(b)[1])
    return _mean(rows)


def build_val(args) -> list[dict]:
    """Materialise the validation batches once, so evals are comparable.

    A fresh stream every eval would score each checkpoint on different games,
    and at these positive rates that noise is larger than the signal.
    """
    stream = TchStream(_tch_files(args.val_dir), batch_size=args.batch_size,
                       winners_only=not args.all_seats, shuffle=False,
                       threads=args.threads, seed=args.seed)
    batches = []
    for batch in stream:
        batches.append(batch)
        if len(batches) >= args.val_batches:
            break
    if not batches:
        raise RuntimeError(f"--val-dir {args.val_dir} produced no batches")
    return batches


def _tch_files(folder: str) -> list[str]:
    return sorted(str(f) for f in Path(folder).rglob("*.tch"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--train-dir", default="data/input/train", dest="train_dir",
                   help="folder of .tch logs to train on (searched recursively)")
    p.add_argument("--val-dir", default="data/input/val", dest="val_dir",
                   help="a disjoint folder of .tch logs to validate on")
    p.add_argument("--val-batches", type=int, default=8, dest="val_batches")
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--batch-size", type=int, default=1024, dest="batch_size")
    p.add_argument("--workers", type=int, default=2,
                   help="DataLoader processes; replay runs ~460 logs/s on a core")
    p.add_argument("--threads", type=int, default=4,
                   help="file reader threads per worker")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4, dest="weight_decay")
    p.add_argument("--gt-pos-weight", type=float, default=1.0, dest="gt_pos_weight",
                   help="BCE positive weight for the grand-tichu head. 1.0 keeps it "
                        "calibrated; raise it to trade precision for recall once the "
                        "logged base rate tells you how rare the calls are")
    p.add_argument("--tichu-pos-weight", type=float, default=1.0, dest="tichu_pos_weight")
    p.add_argument("--all-seats", action="store_true", dest="all_seats",
                   help="clone every seat instead of only the match winners' — twice "
                        "the samples per log, from weaker players")
    p.add_argument("--log-every", type=int, default=100, dest="log_every")
    p.add_argument("--eval-every", type=int, default=2_000, dest="eval_every")
    p.add_argument("--no-val", action="store_true", dest="no_val")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default=str(CKPT_DIR), dest="out_dir")
    p.add_argument("--accelerator", default="xpu", choices=("xpu", "cuda", "cpu"))
    args = p.parse_args()

    if args.accelerator == "xpu":
        device = "xpu" if torch.xpu.is_available() else "cpu"
    elif args.accelerator == "cuda":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = "cpu"
    print(f"device: {device}")

    stream = TchStream(_tch_files(args.train_dir), batch_size=args.batch_size,
                       winners_only=not args.all_seats, threads=args.threads,
                       seed=args.seed)
    loader = make_dataloader(stream, num_workers=args.workers)

    heads = AuxHeads(device, args.lr, args.weight_decay,
                     fused=device in ("cuda", "xpu"),
                     gt_pos_weight=args.gt_pos_weight,
                     tichu_pos_weight=args.tichu_pos_weight)

    val_batches = None if args.no_val else build_val(args)
    train(heads, loader, args.steps, device, args.log_every, args.eval_every,
          val_batches, Path(args.out_dir))


if __name__ == "__main__":
    main()
