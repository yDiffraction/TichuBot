import numpy as np
import torch

from tichubot.data.dataset import TichuShards, make_dataloader

from tichubot.actions.encode import canonical_to_vector
from tichubot.actions.enumerate import enumerate_legal_actions_from_state
from tichubot.eval.simulate import evaluate, report, resolve_device
from tichubot.rl.models.model_type import bundle as model_bundle, grad_scaler

from tqdm import tqdm

#: Which architecture and dtype this run trains, by the same bundle name
#: ``ppo.py --model`` takes.  See ``rl/models/model_type.py``.
MODEL = "v1"

QUICKSAVE = True

def encode_candidates(state_feats):
    """[B, D_s] states -> ([N, ACTION_DIM] packed candidates, [B] counts).

    The legal-action count varies per state, so the candidates are concatenated
    into one flat tensor rather than padded to [B, T_max, D] — the enumeration
    is a few dozen moves against an action space orders of magnitude larger, so
    the padding would be mostly holes.  ``counts`` is the ruler that cuts the
    flat tensor back into per-state blocks.
    """
    legal = [enumerate_legal_actions_from_state(s) for s in state_feats.numpy()]
    # An empty enumeration would blow up in np.stack with a shape error that says
    # nothing about the state that caused it; every state has at least PASS.
    assert all(legal), "state with no legal actions"
    per_state = [np.stack([canonical_to_vector(a) for a in acts]) for acts in legal]
    counts = torch.tensor([len(c) for c in per_state])
    return torch.from_numpy(np.concatenate(per_state)), counts


def taken_offsets(counts, labels):
    """Row of the packed [N, ...] tensors holding each state's taken action.

    ``labels`` index each state's own candidate block; the block starts at that
    state's exclusive prefix sum of ``counts``.
    """
    return counts.cumsum(0) - counts + labels


def collate_candidates(batch):
    """DataLoader collate — runs in the worker.  Batch dict -> train_step inputs.

    Everything here used to sit on the training thread between two GPU calls.
    Only the tensors the loss needs are returned, so the columns BC ignores
    (``next_state`` above all, as wide as ``state``) are never pinned or copied.
    """
    state, labels = batch["state"], batch["taken_idx"]
    cand_feats, counts = encode_candidates(state)
    # taken_idx indexes the *preprocessing-time* enumeration order, and
    # enumerate_legal_actions_from_state rebuilds the trick from a synthetic
    # card.  If the two orders ever diverge the label silently points at the
    # wrong action, so check rather than trust.
    assert torch.allclose(
        cand_feats[taken_offsets(counts, labels)], batch["action_vec"]
    ), "taken_idx does not point at the action played"
    return {
        "state_feats": state,
        "cand_feats": cand_feats,
        "counts": counts,
        # Built here rather than per step: it depends only on counts.
        "seg": torch.repeat_interleave(torch.arange(counts.numel()), counts),
        "labels": labels,
    }


def segment_logsumexp(logits, seg, b):
    """Log-sum-exp of packed logits [N] within each of the ``b`` segments -> [b].

    The normaliser of the per-state softmax; PPO reuses it to turn the same
    packed scores into log-probabilities (:mod:`tichubot.rl.ppo.env`).
    """
    # Max-subtraction for overflow; it cancels analytically, so detaching it
    # only drops a backward path, it does not change the gradient.
    m = logits.new_full((b,), float("-inf")).scatter_reduce_(0, seg, logits, reduce="amax").detach()
    return m + logits.new_zeros(b).index_add_(0, seg, (logits - m[seg]).exp()).log()


def segment_cross_entropy(logits, seg, counts, labels, weights=None):
    """Mean cross-entropy over packed logits [N] cut into ``len(counts)`` softmaxes.

    ``labels`` index each state's own candidate block, so they are shifted onto
    the flat tensor by that block's offset.

    With *weights* [B] the per-state terms are scaled before averaging, which is
    all that separates behavioural cloning from IQL's AWR policy extraction —
    see :mod:`tichubot.rl.iql`.  The mean stays over B either way, so a weight
    vector of ones reproduces the unweighted loss exactly.
    """
    lse = segment_logsumexp(logits, seg, counts.numel())
    taken = logits[taken_offsets(counts, labels)]
    nll = lse - taken
    return nll.mean() if weights is None else (weights * nll).mean()


def train_step(model, optimizer, state_feats, cand_feats, counts, seg, labels,
               weights=None, *, scaler=None):
    """One clipped step.  *model* computes in its own dtype and returns float32.

    Where the dtype stops is the model's own business now, exactly as in PPO: it
    is built in whatever its :class:`~tichubot.rl.models.model_type.ModelType`
    declares and widens at its edge, so the segment cross-entropy below — a
    logsumexp with no normalisation of its own, which has no business being
    float16 — sees float32 whatever the weights are made of.

    *scaler* is always a disabled one under this policy and every one of its
    methods is a no-op; see
    :func:`~tichubot.rl.models.model_type.grad_scaler` for why float16
    parameters cannot have a live one.
    """
    optimizer.zero_grad(set_to_none=True)
    loss = segment_cross_entropy(model(state_feats, cand_feats, seg), seg, counts, labels, weights)
    if scaler is None:
        loss.backward()
    else:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)   # the clip below is a norm in real units
    torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0)   # median 5.9, p99 ~30, outlier 263
    if scaler is None:
        optimizer.step()
    else:
        scaler.step(optimizer)
        scaler.update()
    return loss.item()


def train_bc(model, optimizer, dataloader, epochs, device="cpu", eval_every=1000,
             eval_games=100, weight_fn=None, ckpt_prefix="bc", max_steps=None,
             model_type=None):
    """Maximum-likelihood fit of the scorer to the played actions.

    *model_type* defaults to the model's own declaration and is only read for
    its dtype: the model already *is* that dtype, having been built as one, and
    widens at its own edge, so nothing in the loop below changes with it.  What
    does change is what lands on disk — a half-dtype run saves a half-dtype
    ``state_dict``, which is the point, and is also why it will not load back
    into a float32 bundle without a pass through
    ``scripts/convert_checkpoint.py``.

    *weight_fn* turns this loop into IQL's stage B without changing anything
    else: given ``(state_feats [B, D_s], taken_feats [B, D_a])`` it returns a
    [B] weight per transition, and the loss becomes advantage-weighted
    regression instead of cloning.  Left at ``None`` — the default, and what
    :func:`main` uses — not a single tensor of this changes, so plain BC keeps
    running as before.  A *weight_fn* may expose ``report() -> str`` to get its
    own diagnostics printed on the eval cadence.

    *ckpt_prefix* names the per-epoch checkpoints, so a stage-B run does not
    overwrite the BC ones it was warm-started from.  *max_steps* stops early —
    one epoch is ~77k steps over the full corpus, and stage B only tilts an
    already-trained policy, so it wants a fraction of that.
    """
    model_type = model_type if model_type is not None else model.model_type
    scaler = grad_scaler(model_type.dtype, device)
    model.train()
    step = 0  # global, unlike n_batches, so the eval cadence survives epoch boundaries
    for epoch in range(epochs):
        # No total (IterableDataset), so tqdm shows the running iteration count
        # itself — no bar_format needed.
        pbar = tqdm(desc=f"epoch {epoch + 1}/{epochs}")

        # TichuShards is an IterableDataset, so len(dataloader) does not exist —
        # count the batches on the way past instead.
        avg_loss, n_batches = 0.0, 0
        since_eval, n_since_eval, since_max = 0.0, 0, 0.0
        for batch in dataloader:
            # non_blocking pairs with the loader's pin_memory: the copy overlaps
            # the tail of the previous step instead of stalling on it.
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            weights = None
            if weight_fn is not None:
                # The taken action's features are already in the packed
                # candidates, so the critic needs no extra column shipped from
                # the worker — action_vec is loaded only for the collate assert.
                taken = b["cand_feats"][taken_offsets(b["counts"], b["labels"])]
                weights = weight_fn(b["state_feats"], taken)

            loss = train_step(model, optimizer, b["state_feats"], b["cand_feats"],
                              b["counts"], b["seg"], b["labels"], weights,
                              scaler=scaler)
            avg_loss += loss
            since_eval += loss
            since_max = max(since_max, loss)
            n_batches += 1
            n_since_eval += 1
            step += 1

            pbar.set_postfix(loss=loss)
            pbar.update(1)

            if step % eval_every == 0:
                # Fixed seed: the same deals every time, so the numbers are
                # comparable across checkpoints rather than reshuffled noise.
                pbar.write(f"\nstep {step} - avg_loss: {since_eval / n_since_eval:.4f} - max_loss: {since_max:.4f} - self-play vs rule_actor")
                if (weight_report := getattr(weight_fn, "report", None)) is not None:
                    pbar.write(weight_report())
                pbar.write(report(evaluate(model, n_games=eval_games)))
                model.train()  # model_actor left it in eval mode
                since_eval, n_since_eval, since_max = 0.0, 0, 0.0
                if QUICKSAVE:
                    torch.save(model.state_dict(),
                                    f"checkpoints/{ckpt_prefix}_quicksave_loss_{avg_loss / max(n_batches, 1):.4f}.pt")

            if max_steps is not None and step >= max_steps:
                break
        torch.save(model.state_dict(),
                   f"checkpoints/{ckpt_prefix}_{epoch + 1}_loss_{avg_loss / max(n_batches, 1):.4f}.pt")
        pbar.close()
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss / max(n_batches, 1):.4f}")
        if max_steps is not None and step >= max_steps:
            break


def main():
    device = resolve_device("auto")

    # Only the three columns BC reads: next_state is as wide as state and would
    # be decoded, pinned and shipped across the worker boundary for nothing.
    train_dataset = TichuShards(
        shard_glob="data/output/train/*.parquet",
        batch_size=2048,
        shuffle=True,
        columns=("state", "action_vec", "taken_idx"),
    )
    # One worker per spare core; the training thread keeps the last for the GPU.
    train_dataloader = make_dataloader(
        train_dataset, num_workers=6, collate_fn=collate_candidates
    )

    # The architecture and the dtype, declared rather than sniffed off the card.
    # BC has no argparse, so this is the constant here; PPO takes the same name
    # as --model.  v1 is float32, which is what every checkpoint under
    # checkpoints/ holds.
    model_type = model_bundle(MODEL)["play"]
    model = model_type.build().to(device)
    print(f"device: {device}  model: {MODEL} ({model_type})")

    train_bc(
        model=model,
        # fused: this net is many small layers, so Adam is launch-bound rather
        # than compute-bound — one kernel for the whole step is ~1.7x at the
        # small end and free at the large.  lr is 1e-3 rather than 3e-4 because
        # batch_size went 32 -> 512; retune if you change the batch again.
        optimizer=torch.optim.AdamW(model.parameters(), lr=2e-4,
                                    fused=device in ("cuda", "xpu"),
                                    weight_decay=1e-4),
        dataloader=train_dataloader,
        epochs=10,
        device=device,
        model_type=model_type,
    )

    torch.save(model.state_dict(), "checkpoints/bc.pt")


if __name__ == "__main__":
    main()
