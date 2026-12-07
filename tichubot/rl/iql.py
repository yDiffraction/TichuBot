"""Offline IQL on top of the behavioural-cloning action scorer.

    Kostrikov et al., "Offline Reinforcement Learning with Implicit Q-Learning"
    https://arxiv.org/abs/2110.06169

Trained in two stages, which is exact rather than a convenience: the critic
losses never mention the policy (``L_V`` needs Q_target at the dataset action,
``L_Q`` needs V at s'), so the critic can be trained to convergence first and
the policy extracted from a frozen one afterwards.

    stage A   python -m tichubot.rl.iql critic --bc bc
    (pick b)  python -m tichubot.rl.iql scale  --critic critic
    stage B   python -m tichubot.rl.iql policy --critic critic --bc bc --beta 0.02
    check     python -m tichubot.rl.iql agree  --a bc --b iql
    play      python -m tichubot.eval.simulate iql bc

``--bc``, ``--critic``, ``--a`` and ``--b`` take a name from
``checkpoints/models.py`` (``python -m tichubot.checkpoints`` lists them) or a
path, so the loss-suffixed filenames stay in that one file.

Two properties of the split are worth keeping in mind while reading:

*Stage A needs no legal-action enumeration.*  Q is only ever asked about the
action the dataset played and V is state-only, so the whole
``enumerate_legal_actions_from_state`` path that dominates the BC loader is
absent — the critic loader just hands Parquet columns to the GPU.

*Nothing here queries Q off the data.*  Every Q call in all three losses sits on
a behaviour action.  That is what stops IQL chasing extrapolation error, and it
is also why the actor must be the extracted policy and never ``argmax_a Q``:
at the ~40 legal moves the humans did not play, Q is unconstrained.

Stage B is behavioural cloning with a weight per transition, so it runs through
:func:`tichubot.rl.bc.train_bc` by default (``--loop bc``).  ``--loop iql``
runs :func:`train_awr` here instead — same losses and same data path, but a
lean epoch loop that skips the periodic self-play evaluation.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from tichubot import checkpoints
from tichubot.tpu import xla_available
from tichubot.data.dataset import TichuShards, make_dataloader
from tichubot.data.schema import ACTION_DIM
from tichubot.eval.simulate import build_model, load_model
from tichubot.game.state import STATE_DIM
from tichubot.rl.models.action_scoring import ScorerStack, StateEncoder
from tichubot.rl.models.model_type import mlp
from tichubot.rl.models.model_type import (
    ModelType,
    Shape,
    TypedModule,
    bundle as model_bundle,
    load_state_dict_strict,
)
from tichubot.rl.bc import collate_candidates, segment_cross_entropy, taken_offsets
from tichubot.rl.losses import awr_weights, iql_q_loss, iql_v_loss

# The state tower BC trains, so a BC checkpoint drops straight into V's encoder.
V_STATE_HIDDEN = [512, 512]
V_EMB_DIM = 256
V_HEAD_HIDDEN = [512, 512]

CKPT_DIR = Path("checkpoints")


# --------------------------------------------------------------------- networks

def zero_output_layer(net: "nn.Sequential | nn.Linear") -> None:
    """Zero the final Linear of an MLP so the whole net starts at 0.

    Takes the ``Sequential`` or the ``Linear`` itself, because where a shape
    keeps its output projection is that shape's business and not the caller's —
    see :attr:`~tichubot.rl.models.action_scoring.Scorer.output`, which is how
    this is reached for the play head.

    Both critics want this.  A default-initialised scalar head on a 256-wide
    embedding emits values of order 1, which against rewards of +-0.25 means the
    first few thousand steps are spent shrinking the output rather than learning
    anything — and while that happens Q is chasing r + V(s') targets that are
    mostly initialisation noise.  Zero is also the honest prior: the reward is a
    point difference in a symmetric zero-sum game, so the expected return from
    an unseen state is 0.
    """
    head = net if isinstance(net, nn.Linear) else net[-1]
    nn.init.zeros_(head.weight)
    if head.bias is not None:   # SCORER_V2's output projection has none
        nn.init.zeros_(head.bias)


#: The one place V's widths are written down.
V_LAYOUTS = {
    Shape.VALUE_V1: dict(state_in_dim=STATE_DIM, hidden=V_STATE_HIDDEN,
                         emb_dim_state=V_EMB_DIM, head_hidden=V_HEAD_HIDDEN),
}


class StateValue(TypedModule):
    """V(s): [B, D_s] -> [B].

    Deliberately the same tower as :class:`ScorerStack`'s state encoder plus a
    scalar head, so :func:`warm_start_v` can transplant a BC checkpoint.
    """

    def __init__(self, model_type: ModelType = ModelType(Shape.VALUE_V1)):
        super().__init__(model_type)
        layout = V_LAYOUTS[model_type.shape]
        self.state_encoder = StateEncoder(layout["state_in_dim"], layout["hidden"],
                                          layout["emb_dim_state"])
        self.head = mlp(layout["emb_dim_state"], layout["head_hidden"], 1)
        zero_output_layer(self.head)

    def forward(self, state_feats):
        return self.cast_out(
            self.head(self.state_encoder(self.cast_in(state_feats))).squeeze(-1))


def q_value(q, state_feats, action_feats):
    """Q(s, a) for one action per state: ([B, D_s], [B, D_a]) -> [B].

    ``ScorerStack`` scores a *set* of candidates per state; the critic only ever
    wants the one the dataset played, so it goes through as a set of size one.
    """
    return q(state_feats, action_feats.unsqueeze(-2)).squeeze(-1)


def build_q(model_type: ModelType | None = None) -> ScorerStack:
    """The architecture BC trains, scored one action at a time and starting at 0.

    Same model type as the play head on purpose: a Q checkpoint has to stay
    loadable by anything that loads a BC checkpoint, so it has to be the same
    shape *and* the same dtype — which the strict loader now enforces rather than
    leaving to whoever remembers.
    """
    q = (model_type or model_bundle()["play"]).build()
    zero_output_layer(q.scorer.output)
    return q


def build_v(model_type: ModelType = ModelType(Shape.VALUE_V1)) -> StateValue:
    return model_type.build()


def warm_start_q(q, bc_state_dict) -> None:
    """Load BC into Q, then zero the output layer again.

    The features are worth keeping — they were trained to tell good moves from
    bad ones at the same state — but the scale is not: BC's outputs are logits,
    while Q has to land on returns of roughly +-0.25 (the reward is a point
    difference over 800).  Warm-starting the head as well would spend the first
    few thousand Bellman steps unlearning it.
    """
    q.load_state_dict(bc_state_dict)
    zero_output_layer(q.scorer.output)


def warm_start_v(v, bc_state_dict) -> None:
    """Transplant BC's state tower into V, leaving the scalar head fresh.

    Worth knowing what this does *not* give you: BC's loss is a per-state
    softmax, so its scores are identified only up to a per-state constant and
    the encoder is under no pressure to represent "how good is this position",
    only "which move here is better".  The hand-strength features have to be in
    there to rank moves at all, so this is still the right start — but V has
    real work to do and the encoder must not be frozen.
    """
    prefix = "state_encoder."
    # V's tower carries no ModelType of its own — it is interior to StateValue —
    # so the dtype to check against is named explicitly.  Strict either way: a
    # transplant that half-matched used to load anyway.
    load_state_dict_strict(
        v.state_encoder,
        {k[len(prefix):]: t for k, t in bc_state_dict.items() if k.startswith(prefix)},
        source="the BC state tower", dtype=v.model_type.torch_dtype)


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, rate: float) -> None:
    for t, o in zip(target.parameters(), online.parameters()):
        t.lerp_(o, rate)


# ---------------------------------------------------------------- stage A: critic

def critic_step(q, q_target, v, opt_q, opt_v, batch, tau, gamma, ema, clip_grad=20.0):
    """One (V, Q) update.  Returns the diagnostics, not just the losses.

    V is fitted first, against the frozen target Q, and Q then bootstraps off
    the *current* V — that is the ordering in the paper: the target network
    exists to stabilise the expectile regression, not the Bellman backup.
    """
    state, action = batch["state"], batch["action_vec"]

    with torch.no_grad():
        q_t = q_value(q_target, state, action)
    v_pred = v(state)
    loss_v = iql_v_loss(v_pred, q_t, tau)
    opt_v.zero_grad(set_to_none=True)
    loss_v.backward()
    torch.nn.utils.clip_grad_norm_(v.parameters(), clip_grad)
    opt_v.step()

    with torch.no_grad():
        # next_state is an all-zeros vector on terminal rows (preprocess fills
        # it in only when the seat gets another decision), so this V is garbage
        # there — the (1-done) mask inside iql_q_loss is what keeps it out.
        v_next = v(batch["next_state"])
    q_pred = q_value(q, state, action)
    loss_q = iql_q_loss(q_pred, batch["reward"], gamma, batch["done"], v_next)
    opt_q.zero_grad(set_to_none=True)
    loss_q.backward()
    torch.nn.utils.clip_grad_norm_(q.parameters(), clip_grad)
    opt_q.step()

    ema_update(q_target, q, ema)

    return {
        "loss_v": loss_v.item(),
        "loss_q": loss_q.item(),
        "v_mean": v_pred.mean().item(),
        "q_mean": q_pred.mean().item(),
        # The spread of Q_target - V is what beta has to be scaled against in
        # stage B; watching it here says whether tau is producing any signal.
        "adv_std": (q_t - v_pred).std().item(),
    }


def train_critic(q, q_target, v, opt_q, opt_v, dataloader, epochs, device="cpu",
                 tau=0.7, gamma=1.0, ema=0.005, log_every=5_000, max_steps=None,
                 ckpt_prefix="iql_critic"):
    q.train()
    v.train()
    step = 0
    for epoch in range(epochs):
        pbar = tqdm(desc=f"critic epoch {epoch + 1}/{epochs}")
        # Same reason as train_bc: TichuShards is an IterableDataset, so there
        # is no length to divide by — accumulate on the way past.
        since, n_since = {}, 0
        for batch in dataloader:
            b = {k: t.to(device, non_blocking=True) for k, t in batch.items()}
            stats = critic_step(q, q_target, v, opt_q, opt_v, b, tau, gamma, ema)

            for key, value in stats.items():
                since[key] = since.get(key, 0.0) + value
            n_since += 1
            step += 1

            pbar.set_postfix(loss_v=stats["loss_v"], loss_q=stats["loss_q"])
            pbar.update(1)

            if step % log_every == 0:
                pbar.write(f"step {step}  " + "  ".join(
                    f"{key} {value / n_since:+.5f}" for key, value in since.items()))
                since, n_since = {}, 0

            if max_steps is not None and step >= max_steps:
                break

        CKPT_DIR.mkdir(exist_ok=True)
        torch.save({"q": q.state_dict(), "v": v.state_dict()},
                   CKPT_DIR / f"{ckpt_prefix}_{epoch + 1}.pt")
        pbar.close()
        if max_steps is not None and step >= max_steps:
            break


def critic_dataloader(shard_glob="data/output/train/*.parquet", batch_size=2048,
                      num_workers=4, shuffle=True):
    """Loader for stage A: five columns, no collate, no game logic.

    Fewer workers than BC uses on purpose — there is nothing for them to do
    beyond decoding Parquet, since the critic never enumerates legal actions.
    """
    dataset = TichuShards(
        shard_glob=shard_glob,
        batch_size=batch_size,
        shuffle=shuffle,
        columns=("state", "action_vec", "next_state", "reward", "done"),
    )
    return make_dataloader(dataset, num_workers=num_workers)


# ---------------------------------------------------- stage B: policy extraction

class AdvantageWeights:
    """exp((Q(s,a) - V(s)) / beta), clipped — the weight AWR puts on each row.

    Holds the frozen critic and the running diagnostics that say whether beta is
    set sensibly.  Two ways to get this wrong, both silent:

      * beta too large -> every weight is ~1.0 and stage B is a slow re-run of BC
      * beta too small -> a handful of rows carry the whole batch, and the policy
        is distilled from the luckiest deals rather than the best decisions

    ``ess`` (effective sample size / batch size) is the number that separates
    them; ``clipped`` catches the second case from the other side.

    *center* subtracts the batch-mean advantage first.  An undertrained critic
    leaves a constant offset between Q and V — half a sigma of it in practice —
    and that offset scales every weight by the same exp(mean/beta), which on the
    unclipped loss is just a learning rate but at the clip is destructive: it
    pushes rows into the ceiling where their advantages stop being distinguished
    at all.  Only the spread of the advantage carries policy information, so the
    offset is a nuisance parameter and is removed.
    """

    def __init__(self, q, v, beta: float, clip: float = 20.0, center: bool = True):
        self.q, self.v, self.beta, self.clip = q.eval(), v.eval(), beta, clip
        self.center = center
        for p in [*q.parameters(), *v.parameters()]:
            p.requires_grad_(False)
        self._reset()

    def _reset(self):
        self.n = 0
        self.sum_w = self.sum_w2 = self.sum_adv = self.n_clipped = 0.0

    @torch.no_grad()
    def __call__(self, state_feats, taken_feats):
        adv = q_value(self.q, state_feats, taken_feats) - self.v(state_feats)
        # Reported uncentred: the offset is dropped from the weights, but its
        # size is the thing that says how far the critic still has to go.
        self.sum_adv += adv.sum().item()
        w = (adv - adv.mean() if self.center else adv).div(self.beta).exp().clamp(max=self.clip)

        self.n += w.numel()
        self.sum_w += w.sum().item()
        self.sum_w2 += w.pow(2).sum().item()
        self.n_clipped += (w >= self.clip).sum().item()
        return w

    def report(self) -> str:
        if not self.n:
            return "  awr: no batches since last report"
        # ESS of the self-normalised weights, as a fraction of the rows seen.
        ess = self.sum_w ** 2 / (self.n * self.sum_w2) if self.sum_w2 else 0.0
        line = (f"  awr: beta {self.beta:g}  mean_w {self.sum_w / self.n:.3f}  "
                f"ess {ess:.3f}  clipped {self.n_clipped / self.n:.4f}  "
                f"mean_adv {self.sum_adv / self.n:+.5f}")
        self._reset()
        return line


def train_awr(policy, optimizer, dataloader, weight_fn, epochs, device="cpu",
              log_every=2_000, max_steps=None, ckpt_prefix="iql_policy"):
    """Stage B without :func:`tichubot.rl.bc.train_bc` — the ``--loop iql`` path.

    Same loss and same collate as BC (they are the data format, not the training
    loop); what is dropped is the periodic self-play evaluation, which costs
    real time and belongs in ``simulate`` once the run is over.
    """
    policy.train()
    step = 0
    for epoch in range(epochs):
        pbar = tqdm(desc=f"awr epoch {epoch + 1}/{epochs}")
        total, since, n_batches, n_since = 0.0, 0.0, 0, 0
        for batch in dataloader:
            b = {k: t.to(device, non_blocking=True) for k, t in batch.items()}
            taken = b["cand_feats"][taken_offsets(b["counts"], b["labels"])]
            weights = weight_fn(b["state_feats"], taken)

            optimizer.zero_grad(set_to_none=True)
            logits = policy(b["state_feats"], b["cand_feats"], b["seg"])
            loss = segment_cross_entropy(logits, b["seg"], b["counts"], b["labels"], weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 20.0)
            optimizer.step()

            total += loss.item()
            since += loss.item()
            n_batches += 1
            n_since += 1
            step += 1
            pbar.set_postfix(loss=loss.item())
            pbar.update(1)

            if step % log_every == 0:
                pbar.write(f"step {step}  loss {since / n_since:.4f}\n{weight_fn.report()}")
                since, n_since = 0.0, 0

            if max_steps is not None and step >= max_steps:
                break

        CKPT_DIR.mkdir(exist_ok=True)
        torch.save(policy.state_dict(),
                   CKPT_DIR / f"{ckpt_prefix}_{epoch + 1}_loss_{total / max(n_batches, 1):.4f}.pt")
        pbar.close()
        if max_steps is not None and step >= max_steps:
            break


def policy_dataloader(shard_glob="data/output/train/*.parquet", batch_size=2048,
                      num_workers=6, shuffle=True):
    """Loader for stage B — identical to the one BC trains on."""
    dataset = TichuShards(
        shard_glob=shard_glob,
        batch_size=batch_size,
        shuffle=shuffle,
        columns=("state", "action_vec", "taken_idx"),
    )
    return make_dataloader(dataset, num_workers=num_workers, collate_fn=collate_candidates)


# ------------------------------------------------------------------ diagnostics

def weight_ess(adv, beta, clip=20.0):
    """Effective sample size of the AWR weights, as a fraction of the rows.

    For a Gaussian advantage this is exp(-(sigma/beta)^2), so beta = sigma/2
    would leave an ESS of 0.02 — two percent of each batch doing all the work.
    Computed on the real advantages instead of that formula because the clip and
    the fat tail both matter.
    """
    w = (adv - adv.mean()).div(beta).exp().clamp(max=clip)
    return (w.sum() ** 2 / (w.numel() * w.pow(2).sum())).item()


@torch.no_grad()
def measure_advantages(q, v, dataloader, device="cpu", n_batches=20, clip=20.0):
    """Percentiles of Q(s,a) - V(s) over the data, and the beta they imply.

    Run this between the two stages.  beta is a temperature on the advantage,
    so it is only meaningful relative to the advantage's own scale, and that
    scale is set by the reward normalisation in preprocessing rather than by
    anything transferable from another domain.
    """
    q.eval()
    v.eval()
    adv, values = [], []
    for i, batch in enumerate(dataloader):
        if i >= n_batches:
            break
        b = {k: t.to(device, non_blocking=True) for k, t in batch.items()}
        v_pred = v(b["state"])
        adv.append((q_value(q, b["state"], b["action_vec"]) - v_pred).float().cpu())
        values.append(v_pred.float().cpu())

    adv = torch.cat(adv)
    values = torch.cat(values)
    qs = torch.tensor([0.01, 0.1, 0.5, 0.9, 0.99])
    sigma = adv.std().item()
    return {
        "n": adv.numel(),
        "adv_mean": adv.mean().item(),
        "adv_std": sigma,
        "adv_quantiles": dict(zip(qs.tolist(), torch.quantile(adv, qs).tolist())),
        "v_mean": values.mean().item(),
        "v_std": values.std().item(),
        "ess": {m * sigma: weight_ess(adv, m * sigma, clip) for m in (0.5, 1.0, 2.0, 4.0)},
        # One sigma: enough spread to reorder actions, while most of the batch
        # still contributes.  Read the ESS column before taking it — the right
        # beta depends on how much of the advantage is signal, and early in
        # training most of it is not.
        "beta_suggested": sigma,
    }


def seg_argmax(logits, seg, counts):
    """Index within each state's own candidate block of its top-scoring move."""
    b = counts.numel()
    m = logits.new_full((b,), float("-inf")).scatter_reduce_(0, seg, logits, reduce="amax")
    is_max = logits == m[seg]
    rel = torch.arange(logits.numel(), device=logits.device) - taken_offsets(counts, 0)[seg]
    # amin over the tied rows breaks ties toward the first candidate, the way
    # torch.argmax would on the unpacked tensor.
    return rel.new_full((b,), int(counts.max())).scatter_reduce_(
        0, seg[is_max], rel[is_max], reduce="amin")


@torch.no_grad()
def policy_agreement(model_a, model_b, dataloader, device="cpu", n_batches=20):
    """Fraction of states where two scorers pick the same move, and each one's
    agreement with the human.

    The number to watch after stage B: an AWR policy that agrees with BC on
    85-95% of states has been tilted, one that agrees on 40% has been broken —
    usually beta far too small, or a critic that never converged.
    """
    model_a.eval()
    model_b.eval()
    same = a_human = b_human = total = 0
    for i, batch in enumerate(dataloader):
        if i >= n_batches:
            break
        b = {k: t.to(device, non_blocking=True) for k, t in batch.items()}
        args = (b["state_feats"], b["cand_feats"], b["seg"])
        pick_a = seg_argmax(model_a(*args), b["seg"], b["counts"])
        pick_b = seg_argmax(model_b(*args), b["seg"], b["counts"])
        same += (pick_a == pick_b).sum().item()
        a_human += (pick_a == b["labels"]).sum().item()
        b_human += (pick_b == b["labels"]).sum().item()
        total += b["counts"].numel()

    return {"states": total, "agreement": same / max(total, 1),
            "a_matches_human": a_human / max(total, 1),
            "b_matches_human": b_human / max(total, 1)}


# --------------------------------------------------------------------------- cli

def resolve_device(name="auto") -> str:
    if name != "auto":
        return name
    if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
        return "xpu"
    if torch.cuda.is_available():
        return "cuda"
    return "xla" if xla_available() else "cpu"


def _maybe_load(path, consequence: str):
    """BC state dict for a warm start, or None — an absent one is a valid run.

    Warm-starting is an ablation knob (``--bc ''``), so a missing file says so
    out loud rather than raising: the alternative is a real configuration, just
    a worse one.
    """
    if not path:
        return None
    if not Path(path).exists():
        print(f"!! {path} not found - {consequence}")
        return None
    print(f"warm start from {path}")
    return torch.load(path, map_location="cpu")


def load_critic(path, device="cpu"):
    """(Q, V) from a stage-A checkpoint."""
    blob = torch.load(path, map_location="cpu")
    q, v = build_q(), build_v()
    q.load_state_dict(blob["q"])
    v.load_state_dict(blob["v"])
    return q.to(device), v.to(device)


def run_critic(args):
    device = resolve_device(args.device)
    q, v = build_q(), build_v()
    if bc_state := _maybe_load(args.bc, "the critic will start cold"):
        warm_start_q(q, bc_state)
        warm_start_v(v, bc_state)
    q, v = q.to(device), v.to(device)

    # The target starts as an exact copy; with a zeroed Q head that means both
    # are the constant 0, so the first expectile fits are against a flat target.
    q_target = build_q().to(device)
    q_target.load_state_dict(q.state_dict())
    q_target.requires_grad_(False)

    fused = device in ("cuda", "xpu")
    train_critic(
        q, q_target, v,
        opt_q=torch.optim.AdamW(q.parameters(), lr=args.lr, fused=fused, weight_decay=1e-4),
        opt_v=torch.optim.AdamW(v.parameters(), lr=args.lr, fused=fused, weight_decay=1e-4),
        dataloader=critic_dataloader(args.shards, args.batch_size, args.workers),
        epochs=args.epochs, device=device, tau=args.tau, gamma=args.gamma,
        ema=args.ema, log_every=args.log_every, max_steps=args.max_steps,
    )


def run_scale(args):
    device = resolve_device(args.device)
    q, v = load_critic(args.critic, device)
    stats = measure_advantages(
        q, v, critic_dataloader(args.shards, args.batch_size, args.workers, shuffle=True),
        device, args.batches)
    print(f"{stats['n']} transitions")
    print(f"  V        mean {stats['v_mean']:+.5f}  std {stats['v_std']:.5f}")
    print(f"  Q - V    mean {stats['adv_mean']:+.5f}  std {stats['adv_std']:.5f}")
    for quantile, value in stats["adv_quantiles"].items():
        print(f"    p{quantile * 100:<5.0f} {value:+.5f}")
    print("  beta        ess")
    for beta, ess in stats["ess"].items():
        print(f"    {beta:.5f}   {ess:.3f}")
    print(f"  --beta {stats['beta_suggested']:.4g}")


def run_policy(args):
    device = resolve_device(args.device)
    q, v = load_critic(args.critic, device)

    policy = build_model()
    if bc_state := _maybe_load(args.bc, "the policy will be extracted from scratch"):
        policy.load_state_dict(bc_state)
    policy = policy.to(device)

    weight_fn = AdvantageWeights(q, v, beta=args.beta, clip=args.clip,
                                 center=not args.no_center)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr,
                                  fused=device in ("cuda", "xpu"), weight_decay=1e-4)
    loader = policy_dataloader(args.shards, args.batch_size, args.workers)

    if args.loop == "bc":
        from tichubot.rl.bc import train_bc
        train_bc(policy, optimizer, loader, epochs=args.epochs, device=device,
                 eval_every=args.eval_every, eval_games=args.eval_games,
                 weight_fn=weight_fn, ckpt_prefix="iql", max_steps=args.max_steps)
    else:
        train_awr(policy, optimizer, loader, weight_fn, epochs=args.epochs,
                  device=device, log_every=args.log_every, max_steps=args.max_steps)


def run_agree(args):
    device = resolve_device(args.device)
    model_a = load_model(args.a).to(device)
    model_b = load_model(args.b).to(device)
    stats = policy_agreement(
        model_a, model_b,
        policy_dataloader(args.shards, args.batch_size, args.workers),
        device, args.batches)
    print(f"{stats['states']} states")
    print(f"  a == b          {stats['agreement']:.3f}")
    print(f"  a == human      {stats['a_matches_human']:.3f}")
    print(f"  b == human      {stats['b_matches_human']:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def shared(p, default_shards="data/output/train/*.parquet", workers=4):
        p.add_argument("--shards", default=default_shards)
        p.add_argument("--batch-size", type=int, default=2048)
        p.add_argument("--workers", type=int, default=workers)

    critic = sub.add_parser("critic", help="stage A: fit Q and V")
    shared(critic)
    critic.add_argument("--bc", default="bc", type=checkpoints.ckpt_arg,
                        help=f"warm start — {checkpoints.help_text('BC checkpoint')}; "
                             "'' to train cold")
    critic.add_argument("--epochs", type=int, default=1)
    critic.add_argument("--lr", type=float, default=2e-4)
    critic.add_argument("--tau", type=float, default=0.7,
                        help="expectile. 0.5 reproduces the behaviour policy; above "
                             "that V leans optimistic, and in a game this stochastic "
                             "it starts crediting lucky deals rather than good moves")
    critic.add_argument("--gamma", type=float, default=1.0,
                        help="1.0 by default: rewards are terminal-only and a "
                             "transition spans a variable number of plies, since "
                             "forced moves are not recorded")
    critic.add_argument("--ema", type=float, default=0.005)
    critic.add_argument("--log-every", type=int, default=5_000)
    critic.add_argument("--max-steps", type=int)
    critic.set_defaults(func=run_critic)

    scale = sub.add_parser("scale", help="advantage percentiles -> a value for --beta")
    shared(scale)
    scale.add_argument("--critic", required=True, type=checkpoints.ckpt_arg,
                       help=checkpoints.help_text("stage-A critic"))
    scale.add_argument("--batches", type=int, default=20)
    scale.set_defaults(func=run_scale)

    policy = sub.add_parser("policy", help="stage B: AWR policy extraction")
    shared(policy, workers=6)
    policy.add_argument("--critic", required=True, type=checkpoints.ckpt_arg,
                        help=checkpoints.help_text("stage-A critic"))
    policy.add_argument("--bc", default="bc", type=checkpoints.ckpt_arg,
                        help=f"policy warm start — {checkpoints.help_text('BC checkpoint')}; "
                             "'' to extract from scratch")
    policy.add_argument("--beta", type=float, required=True,
                        help="AWR temperature — take it from the 'scale' subcommand, "
                             "the paper's 3.0 is meaningless at this reward scale")
    policy.add_argument("--clip", type=float, default=20.0)
    policy.add_argument("--no-center", action="store_true",
                        help="keep the batch-mean advantage in the weights (the "
                             "literal AWR form); by default it is subtracted")
    policy.add_argument("--epochs", type=int, default=1)
    policy.add_argument("--lr", type=float, default=2e-5,
                        help="an order below BC's: this tilts a trained policy")
    policy.add_argument("--loop", choices=("bc", "iql"), default="bc",
                        help="'bc' reuses tichubot.rl.bc.train_bc (checkpointing and "
                             "periodic self-play eval); 'iql' uses the lean loop here")
    policy.add_argument("--eval-every", type=int, default=50_000,
                        help="self-play cadence, '--loop bc' only")
    policy.add_argument("--eval-games", type=int, default=100)
    policy.add_argument("--log-every", type=int, default=2_000,
                        help="AWR diagnostics cadence, '--loop iql' only")
    policy.add_argument("--max-steps", type=int, default=20_000)
    policy.set_defaults(func=run_policy)

    agree = sub.add_parser("agree", help="how often two scorers pick the same move")
    shared(agree, default_shards="data/output/val/*.parquet", workers=6)
    agree.add_argument("--a", required=True, type=checkpoints.ckpt_arg,
                       help=checkpoints.help_text("first policy"))
    agree.add_argument("--b", required=True, type=checkpoints.ckpt_arg,
                       help=checkpoints.help_text("second policy"))
    agree.add_argument("--batches", type=int, default=20)
    agree.set_defaults(func=run_agree)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
