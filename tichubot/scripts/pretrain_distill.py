"""Pretrain one model type on another: PPO self-play states, teacher targets.

    python -m tichubot.scripts.pretrain_distill --teacher checkpoints/ppo_r3_800 \
        --student-model v2

A second architecture starts where the first one started - knowing nothing - and
the first one's value is a thousand PPO iterations it would have to redo.  So it
is fitted to reproduce the old one first, and only then handed to ``ppo.py
--model``.

Three pieces, all of them already written elsewhere:

* **the states** come from the PPO collection loop itself.  ``ppo.collect_tensor``
  with the *teacher* in all four seats returns an ``Iteration`` whose per-head
  ``streams`` hand out minibatches in exactly the layout each head consumes, and
  whose ``v1`` column is the teacher critic's own output at every record.
* **the targets** are what the teacher would do there.  Not the action it happened
  to sample - the whole distribution, rescored under the frozen weights on each
  minibatch, so a play record carries the ~5 bits of a softmax over its legal
  moves rather than the ~1 bit of a hard label.
* **the loss** is ``KL(teacher || student)``, per head, plus a plain regression
  onto the teacher's value for the two critics (``ppo.update_critic`` unchanged,
  with the teacher's output substituted for PPO's bootstrapped target).

What lands on disk is a complete six-network checkpoint under the naming
``ppo.save_heads`` uses, so the follow-on run is ``ppo.py --model v2 --resume
<stem>`` with no conversion in between.

Two cards is ``torchrun``, exactly as in ``ppo.py`` and over the same
``env/distributed.py``:

    torchrun --nproc-per-node 2 -m tichubot.scripts.pretrain_distill \
        --teacher ppo_r4_2800 --rounds-per-iter 4096

Each rank collects its own share of ``--rounds-per-iter`` - which is the total
across ranks, so the deals an iteration fits over double while the wall clock
does not - and every step is taken on the gradient averaged over the ranks, so
the six students stay bit-identical on both cards without being broadcast.  Rank
0 alone duels, prints and writes the checkpoints.

Adding the second architecture is ``rl/models/model_type.py``'s business: new
``Shape`` members and one ``BUNDLES`` entry.  Nothing here changes when it
arrives - both sides are named by bundle, and ``--teacher-model v1
--student-model tiny`` already distils across two different shapes today.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from tichubot import checkpoints
from tichubot.env import distributed
from tichubot.env.env import KINDS, Heads
from tichubot.eval.simulate import duel, load_head, report, resolve_device
from tichubot.rl.bc import segment_logsumexp
from tichubot.rl.iql import seg_argmax, zero_output_layer
from tichubot.rl.models.model_type import (
    BUNDLES,
    DEFAULT_BUNDLE,
    TINY_BUNDLE,
    bundle as model_bundle,
    grad_scaler,
    require_supported,
)
from tichubot.rl.models.schupfen import HAND_SLICE, N_CARDS, N_SCHUPF_SLOTS
from tichubot.rl.ppo import ppo
from tichubot.tpu import randperm

#: Every network a run holds, in reading order.  The names are ``ppo.SAVED``'s,
#: which is what makes a save from here loadable by ``ppo.py --resume``.
NETWORKS = ("play", "tichu", "grand", "schupf", "critic", "critic2")

#: Where each teacher network comes from when no ``--teacher`` stem is given.
#: The four heads are ppo.py's own defaults; the critics have none, and a cold
#: critic is not a teacher, so they have to be named.
DEFAULT_TEACHER = {"play": "bc", "tichu": "aux_tichu", "grand": "aux_grand_tichu",
                   "schupf": "aux_schupf", "critic": "", "critic2": ""}


def _bundle(name: str) -> dict:
    """A named bundle, plus ``tiny`` - which is not on ppo.py's ``--model``.

    It is here because it is the cheapest real test of this script: the narrowed
    shapes have the same I/O dims and different widths, so a v1 teacher into a
    tiny student exercises every path a genuine second architecture will.
    """
    return TINY_BUNDLE if name == "tiny" else model_bundle(name)


BUNDLE_NAMES = sorted(BUNDLES) + ["tiny"]


# --------------------------------------------------------------- the KL losses
#
# Each returns ``(kl, agreement)`` as 0-dim tensors: the divergence the student
# is stepped on, and the fraction of records where its argmax is the teacher's,
# which is the number that says whether it would play the same game.  Nothing is
# read on the host here - see :func:`distill_head` for why.

def _play_kl(teacher, student, obs, extra):
    """Softmax over each record's packed legal moves, both sides on the same table."""
    seg, counts = extra["seg"], extra["counts"]
    cand, b = extra["cand_feats"], counts.numel()
    with torch.no_grad():
        zt = teacher(obs, cand, seg)
        lpt = zt - segment_logsumexp(zt, seg, b)[seg]
    zs = student(obs, cand, seg)
    lps = zs - segment_logsumexp(zs, seg, b)[seg]
    kl = zs.new_zeros(b).index_add_(0, seg, lpt.exp() * (lpt - lps)).mean()
    with torch.no_grad():
        agree = (seg_argmax(zs.detach(), seg, counts)
                 == seg_argmax(zt, seg, counts)).float().mean()
    return kl, agree


def _binary_kl(teacher, student, obs):
    """One Bernoulli each.  ``BCE(z_t, p_t)`` is the teacher's own entropy."""
    with torch.no_grad():
        zt = teacher(obs).squeeze(-1)
        pt = torch.sigmoid(zt)
        entropy = F.binary_cross_entropy_with_logits(zt, pt)
    zs = student(obs).squeeze(-1)
    kl = F.binary_cross_entropy_with_logits(zs, pt) - entropy
    with torch.no_grad():
        agree = ((zs > 0) == (zt > 0)).float().mean()
    return kl, agree


def _slot_logp(logits, states):
    """``[B, 3, 56]`` log-softmax over the cards held - train_aux_bc's mask."""
    b = logits.shape[0]
    hand = states[:, HAND_SLICE] > 0
    return logits.view(b, N_SCHUPF_SLOTS, N_CARDS).masked_fill(
        ~hand.unsqueeze(1), float("-inf")).log_softmax(-1)


def _schupf_kl(teacher, student, obs):
    """Three masked categoricals, independent per slot.

    The same view of the head that BC was trained under: the distinctness of the
    three cards is a selection-time rule (``schupf_choose``), not part of this
    loss.  Masked-out cards are dropped from the sum rather than left to produce
    ``0 * (-inf - -inf)``.
    """
    with torch.no_grad():
        lpt = _slot_logp(teacher(obs), obs)
        pt = lpt.exp()
    lps = _slot_logp(student(obs), obs)
    kl = torch.where(pt > 0, pt * (lpt - lps), torch.zeros_like(pt)).sum((1, 2)).mean()
    with torch.no_grad():
        agree = (lps.argmax(-1) == lpt.argmax(-1)).float().mean()
    return kl, agree


def head_kl(kind, teacher, student, obs, extra):
    if kind == "play":
        return _play_kl(teacher, student, obs, extra)
    if kind == "schupf":
        return _schupf_kl(teacher, student, obs)
    return _binary_kl(teacher, student, obs)


# ------------------------------------------------------------- the head update

def distill_head(kind, teacher, student, opt, stream, *, epochs=2,
                 minibatch=1024, scaler=None, dist=None):
    """Epochs of ``KL(teacher || student)`` over one head's record stream.

    Shaped like ``ppo.update_head`` and clipped the same way, minus everything
    PPO needs and this does not: no advantages, no ratio, no entropy bonus.  The
    two diagnostics are accumulated as device tensors and read once at the end,
    so a minibatch is not a synchronisation point.

    The first epoch's numbers come back separately.  The teacher is frozen, so
    every iteration is a fresh draw from a fixed distribution and epoch 0 is a
    held-out measurement of a student that has not seen these records.

    Under ``torchrun`` the step count is the smallest any rank holds and the
    gradient is averaged over them, which is ``ppo.update_head``'s arrangement
    and for its reasons: a rank that ran one extra minibatch would be a rank
    waiting on a collective that never comes.
    """
    dist = dist if dist is not None else distributed.Dist()
    scaler = scaler if scaler is not None else grad_scaler(student.model_type.dtype)
    n = len(stream)
    per_epoch, total = ppo._schedule(n, minibatch, dist)
    if not per_epoch:
        return {}
    student.train()

    totals = fresh = None
    batches = 0
    for epoch in range(epochs):
        perm = randperm(n, stream.device)
        for step in range(per_epoch):
            sel = perm[step * minibatch : (step + 1) * minibatch]
            obs, extra = stream.minibatch(sel)
            kl, agree = head_kl(kind, teacher, student, obs, extra)
            opt.zero_grad(set_to_none=True)
            scaler.scale(kl).backward()
            dist.average_grads(student)
            scaler.unscale_(opt)   # GRAD_CLIP is a norm in real units
            torch.nn.utils.clip_grad_norm_(student.parameters(), ppo.GRAD_CLIP)
            scaler.step(opt)
            scaler.update()

            stat = torch.stack([kl.detach(), agree])
            totals = stat if totals is None else totals + stat
            batches += 1
            if epoch == 0:
                fresh = stat if fresh is None else fresh + stat

    packed = dist.sum_(torch.stack([totals / batches,
                                    fresh / per_epoch]).float()).div_(dist.world)
    kl_all, agree_all, kl_0, agree_0 = packed.flatten().tolist()
    return {"n": total, "kl": kl_all, "agree": agree_all, "kl0": kl_0,
            "agree0": agree_0}


@torch.no_grad()
def teacher_values(critic, states, chunk=4096):
    """``[N]``: the teacher critic's output at every record, in chunks."""
    out = states.new_zeros(states.shape[0])
    for start in range(0, states.shape[0], chunk):
        out[start : start + chunk] = critic(states[start : start + chunk])
    return out


# ------------------------------------------------------------------ the wiring

def teacher_paths(args) -> dict:
    """``{network: path}``, from a save stem or from six individual names."""
    given = {"play": args.policy, "tichu": args.tichu, "grand": args.grand,
             "schupf": args.schupf, "critic": args.critic, "critic2": args.critic2}
    base = None
    if args.teacher:
        stem = Path(args.teacher)
        base = stem if stem.parent != Path(".") else ppo.CKPT_DIR / stem
    paths = {}
    for name, path in given.items():
        if path is not None:
            paths[name] = path
        elif base is not None:
            paths[name] = f"{base}_{name}.pt"
        else:
            paths[name] = checkpoints.ckpt_arg(DEFAULT_TEACHER[name])
    return paths


def load_teacher(paths: dict, model: str, device, selected) -> tuple:
    """The six teacher networks, frozen.  A missing one it needs is fatal.

    ``load_head`` only warns about a path that is not there - that is the harness
    smoke test - and a teacher that quietly did not load would teach a student to
    be untrained, which is the one failure that looks like success.
    """
    missing = [name for name in selected
               if not paths[name] or not Path(paths[name]).exists()]
    if missing:
        flag = "policy" if missing[0] == "play" else missing[0]
        raise SystemExit(
            "no teacher checkpoint for " + ", ".join(missing) + ".  Distilling an "
            "untrained network teaches nothing; name a complete save with "
            f"--teacher <stem>, or that network with --{flag} <name|path>, or "
            "drop it from --only")

    types = _bundle(model)
    heads = Heads(**{kind: load_head(types[kind].build, paths[kind], device)
                     for kind in KINDS})
    critics = {name: load_head(types[name].build, paths[name], device)
               for name in ("critic", "critic2")}
    for module in list(heads.modules().values()) + list(critics.values()):
        module.eval().requires_grad_(False)
    return heads, critics["critic"], critics["critic2"]


def build_students(model: str, device) -> dict:
    """All six, cold, with the critics' output layers zeroed as ppo.py zeroes them."""
    types = _bundle(model)
    built = {name: types[name].build().to(device) for name in NETWORKS}
    for name in ("critic", "critic2"):
        zero_output_layer(built[name].net)
    return built


def save_students(models: dict, prefix: str, tag) -> None:
    """``ppo.save_heads``' naming, over whichever networks this run trains."""
    ppo.CKPT_DIR.mkdir(exist_ok=True)
    for name, module in models.items():
        torch.save(module.state_dict(), ppo.CKPT_DIR / f"{prefix}_{tag}_{name}.pt")


def start_banner(paths, selected, prefix, args) -> str:
    """Every teacher this run reads, and the name the first save will take."""
    width = max(len(name) for name in NETWORKS) + 2
    lines = [f"run {prefix}: {args.teacher_model} -> {args.student_model}, "
             f"{args.iters} iterations of {args.rounds_per_iter} rounds, "
             f"saving every {args.eval_every}"]
    for name in NETWORKS:
        skipped = "" if name in selected else "   (not in --only)"
        lines.append(f"  {name:<{width}} <- {paths[name] or 'nothing'}{skipped}")
    first = min(args.eval_every, args.iters)
    lines.append(f"  {'next save':<{width}} -> {ppo.CKPT_DIR / f'{prefix}_{first}_'}"
                 f"{{{','.join(selected)}}}.pt")
    return "\n".join(lines)


def _format(name: str, stats: dict) -> str:
    if not stats:
        return f"  {name:<8} (no records)"
    if "kl" in stats:
        return (f"  {name:<8}n {stats['n']:>6}  kl {stats['kl']:.5f}  "
                f"fresh {stats['kl0']:.5f}  agree {stats['agree']:.4f}/"
                f"{stats['agree0']:.4f}")
    # A value loss on its own says nothing; r2 against the teacher's own spread
    # is the number that says the student reproduces it.
    var = max(stats["target_std"] ** 2, 1e-12)
    return (f"  {name:<8}mse {stats['loss']:.6f}  r2 {1.0 - stats['loss'] / var:+.4f}  "
            f"target sd {stats['target_std']:.4f}")


# --------------------------------------------------------------------- the run

def pretrain(teacher, teacher_c1, teacher_c2, students, opts, *, selected,
             iters=200, rounds_per_iter=2048, parallel=1024, epochs=2,
             minibatch=1024, device="cpu", env_kind="tensor", deal="device",
             seed=0, eval_every=10, eval_games=300, prefix="distill", dist=None):
    """Collect with the teacher, fit the students to it, checkpoint.

    *dist* is the process group when the run is spread over more than one card;
    ``rounds_per_iter`` is then the total over the ranks and each takes a stride
    of the same seed draw, so no two ranks fit the same deals.
    """
    dist = dist if dist is not None else distributed.Dist()
    rng = random.Random(seed)
    scalers = {name: grad_scaler(students[name].model_type.dtype, device)
               for name in NETWORKS}
    drivers: dict = {}
    heads = Heads(**{kind: students[kind] for kind in KINDS})
    # The duel is only meaningful with four trained heads on the student side.
    ref_agent = ppo.agent_from(teacher) if all(k in selected for k in KINDS) else None

    pbar = tqdm(range(iters), desc="distill", disable=not dist.is_main)
    for it in pbar:
        drawn = [rng.randrange(2**31) for _ in range(rounds_per_iter)]
        seeds = drawn[dist.rank::dist.world]
        if env_kind == "tensor":
            data = ppo.collect_tensor(teacher, teacher_c1, teacher_c2, seeds,
                                      parallel=parallel, device=device, deal=deal,
                                      drivers=drivers)
        else:
            data = ppo.collect_python(teacher, teacher_c1, teacher_c2, seeds,
                                      parallel=parallel, opponent=None,
                                      device=device)

        stats = {}
        for kind in KINDS:
            if kind in selected:
                stats[kind] = distill_head(
                    kind, teacher.modules()[kind], students[kind], opts[kind],
                    data.streams[kind], epochs=epochs, minibatch=minibatch,
                    scaler=scalers[kind], dist=dist)
        # The perfect critic's teacher output is already on the iteration - it is
        # what the GAE scan bootstrapped from - so only the imperfect one costs a
        # pass of its own.
        for name, x, target in (("critic", data.pstates, data.v1),
                                ("critic2", data.istates, None)):
            if name not in selected:
                continue
            if target is None:
                target = teacher_values(teacher_c2, x)
            stats[name] = ppo.update_critic(students[name], opts[name], x, target,
                                            epochs, minibatch,
                                            scaler=scalers[name], dist=dist)

        # After every update, because it is itself a collective: the counters the
        # log prints are the whole iteration's, not this rank's share.
        data = ppo._reduced(data, dist)
        play = stats.get("play") or {}
        pbar.set_postfix(records=data.n_records,
                         kl=f"{play.get('kl', float('nan')):.4f}",
                         agree=f"{play.get('agree', float('nan')):.3f}")

        if ((it + 1) % eval_every == 0 or it + 1 == iters) and dist.is_main:
            step = it + 1
            pbar.write(f"\niter {step} - {data.n_records} decisions over "
                       f"{data.rounds} rounds"
                       + (f" - dropped {data.dropped} seat-episodes"
                          if data.dropped else ""))
            for name in NETWORKS:
                if name in selected:
                    pbar.write(_format(name, stats[name]))
            if ref_agent is not None:
                pbar.write(report(duel(ppo.agent_from(heads), ref_agent,
                                       n_games=eval_games,
                                       labels=("student", "teacher"))))
            save_students({name: students[name] for name in selected}, prefix, step)
    pbar.close()


# --------------------------------------------------------------------- the cli

def build_parser() -> argparse.ArgumentParser:
    """Every flag the run takes, separated from ``main`` so a test can read it."""
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--teacher-model", default=DEFAULT_BUNDLE,
                        choices=BUNDLE_NAMES,
                        help="which bundle the teacher checkpoints are.  The load "
                             "is strict, so naming the wrong one raises rather "
                             "than reshaping or converting")
    parser.add_argument("--student-model", default="v2_big", choices=BUNDLE_NAMES,
                        help="the bundle to pretrain.  A second architecture is a "
                             "new entry in rl/models/model_type.py's BUNDLES and "
                             "nothing here")
    parser.add_argument("--only", default=",".join(NETWORKS),
                        help="which of the six networks to pretrain, comma "
                             "separated; the rest are neither trained nor saved")

    warm = parser.add_argument_group("the teacher")
    warm.add_argument("--teacher", default="ppo_r4_2800",
                      help="a complete save's stem, e.g. checkpoints/ppo_r3_800: "
                           "fills every network below that is not named explicitly")
    for name in NETWORKS:
        warm.add_argument(f"--{'policy' if name == 'play' else name}",
                          default=None, type=checkpoints.ckpt_arg,
                          help=checkpoints.help_text(f"teacher {name}"))

    roll = parser.add_argument_group("rollouts")
    roll.add_argument("--iters", type=int, default=200)
    roll.add_argument("--rounds-per-iter", type=int, default=2048,
                      help="rounds of teacher self-play per update.  The teacher "
                           "sits in all four seats, so every seat-episode of every "
                           "round is recorded")
    roll.add_argument("--parallel", type=int, default=2048,
                      help="the device batch under --env tensor")
    roll.add_argument("--env", default="tensor", choices=("python", "tensor"),
                      dest="env_kind")
    roll.add_argument("--deal", default="device", choices=("cpu", "device"))
    roll.add_argument("--seed", type=int, default=0)

    fit = parser.add_argument_group("the fit")
    fit.add_argument("--epochs", type=int, default=4,
                     help="passes over each iteration's records.  The data is "
                          "fresh every iteration, so this is the only place "
                          "anything is seen twice - and why the first epoch's "
                          "numbers are reported separately, as held-out ones")
    fit.add_argument("--minibatch", type=int, default=2048)
    fit.add_argument("--lr-play", type=float, default=7e-4)
    fit.add_argument("--lr-head", type=float, default=7e-4)
    fit.add_argument("--lr-critic", type=float, default=8e-4)

    out = parser.add_argument_group("output")
    out.add_argument("--eval-every", type=int, default=100,
                     help="iterations between a student-vs-teacher duel and a save")
    out.add_argument("--eval-games", type=int, default=1000)
    out.add_argument("--prefix", default="distill", help="checkpoint filename stem")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dist = distributed.setup()
    try:
        _run(args, dist)
    finally:
        distributed.shutdown()


def _run(args, dist) -> None:
    device = dist.device(resolve_device(args.device))
    if torch.device(device).type != "cpu":
        # One rank per card, one core per rank on the box this is aimed at.
        torch.set_num_threads(1)

    selected = [name for name in NETWORKS
                if name in {part.strip() for part in args.only.split(",")}]
    unknown = ({part.strip() for part in args.only.split(",") if part.strip()}
               - set(NETWORKS))
    if unknown or not selected:
        raise SystemExit(f"--only {args.only!r} does not name any of {list(NETWORKS)}"
                         + (f" ({sorted(unknown)} are not networks)" if unknown else ""))

    # Before anything is built: a declared dtype the card would only emulate is
    # slower than the float32 it replaces, on both sides of the distillation.
    for model in (args.teacher_model, args.student_model):
        for model_type in _bundle(model).values():
            require_supported(model_type.dtype, device)

    paths = teacher_paths(args)
    # Off the disk on rank 0 only: two ranks scanning for the next run number
    # would agree by luck, and the name has to be the one number they share.
    prefix = dist.broadcast_object(
        ppo.run_stem(args.prefix, ppo.next_run(args.prefix)) if dist.is_main else None)
    if dist.is_main:
        print(start_banner(paths, selected, prefix, args))
        print(f"device: {device}  env: {args.env_kind}"
              f"{f'  deal: {args.deal}' if args.env_kind == 'tensor' else ''}"
              f"{f'  ranks: {dist.world}' if dist.enabled else ''}")

    teacher, teacher_c1, teacher_c2 = load_teacher(paths, args.teacher_model,
                                                   device, selected)
    # Seeded, because a cold student is the one thing here that is not read off
    # the disk: the averaged gradient keeps the ranks identical but cannot make
    # them so, and two differently initialised students would train on the mean
    # of two different runs.  Restaggered afterwards so collection does not then
    # sample identically on both ranks as well.
    torch.manual_seed(args.seed)
    students = build_students(args.student_model, device)
    torch.manual_seed(args.seed + dist.rank)

    fused = torch.device(device).type in ("cuda", "xpu")
    lr = {"play": args.lr_play, "critic": args.lr_critic, "critic2": args.lr_critic}
    opts = {name: torch.optim.AdamW(students[name].parameters(),
                                    lr=lr.get(name, args.lr_head), fused=fused,
                                    weight_decay=1e-4)
            for name in NETWORKS}

    pretrain(teacher, teacher_c1, teacher_c2, students, opts, selected=selected,
             iters=args.iters, rounds_per_iter=args.rounds_per_iter,
             parallel=args.parallel, epochs=args.epochs, minibatch=args.minibatch,
             device=device, env_kind=args.env_kind, deal=args.deal, seed=args.seed,
             eval_every=args.eval_every, eval_games=args.eval_games, prefix=prefix,
             dist=dist)


if __name__ == "__main__":
    main()
