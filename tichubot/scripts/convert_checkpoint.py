"""Cast a checkpoint between dtypes, as a step you can see.

:func:`~tichubot.rl.models.model_type.load_state_dict_strict` refuses a float32
file for a bfloat16 model type, which is the whole point — ``load_state_dict``
would convert it silently and the run that followed would be a different run than
the one on disk.  So there has to be a way across, and this is it.

Deliberately separate, and deliberately writing a new filename.  A conversion
that happened inside a training run would be exactly the implicit behaviour the
model-type refactor removed: nothing on disk would say which dtype the weights
had been trained in, and ``checkpoints/models.py`` would be pointing a name at a
file whose contents had quietly changed underneath it.  A second file with
``_bf16`` in its name is a fact anyone can see with ``ls``.

    python -m tichubot.scripts.convert_checkpoint checkpoints/bc.pt --dtype bf16
    python -m tichubot.scripts.convert_checkpoint checkpoints/ppo_r1_100_play.pt \
        --dtype fp32 --out checkpoints/ppo_r1_100_play_fp32.pt

Note what a round trip does not give you back.  float32 -> bfloat16 -> float32
loses 16 mantissa bits and does not return the file you started with; converting
*down* is a one-way door, and the original is worth keeping.  What is written is
a bare ``state_dict``, the same form ``ppo.save_heads`` writes, so the result
drops straight into ``--policy`` / ``--critic`` and into ``checkpoints/models.py``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from tichubot.rl.models.model_type import Dtype


def convert(state_dict: dict, dtype: Dtype) -> dict:
    """Every floating tensor at *dtype*; integer and boolean buffers untouched."""
    want = dtype.torch
    return {key: (tensor.to(want) if torch.is_floating_point(tensor) else tensor)
            for key, tensor in state_dict.items()}


def default_out(path: Path, dtype: Dtype) -> Path:
    """``bc.pt`` -> ``bc_bf16.pt``, with the dtype already in the name left alone."""
    stem = path.stem
    for member in Dtype:
        if stem.endswith(f"_{member.value}"):
            stem = stem[: -len(member.value) - 1]
            break
    return path.with_name(f"{stem}_{dtype.value}{path.suffix}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", help="the .pt to read, a bare state_dict")
    parser.add_argument("--dtype", required=True,
                        choices=[member.value for member in Dtype],
                        help="what the floating tensors should come out as")
    parser.add_argument("--out", default="",
                        help="where to write it; default appends the dtype to "
                             "the stem, so bc.pt becomes bc_bf16.pt")
    args = parser.parse_args()

    path = Path(args.path)
    dtype = Dtype(args.dtype)
    out = Path(args.out) if args.out else default_out(path, dtype)
    if out == path:
        raise SystemExit(f"--out is the input file ({path}); this never "
                         f"overwrites in place")

    state_dict = torch.load(str(path), map_location="cpu")
    if not isinstance(state_dict, dict) or any(
            not isinstance(v, torch.Tensor) for v in state_dict.values()):
        # iql's stage-A critic is a {"q": ..., "v": ...} blob rather than a bare
        # state_dict, and silently writing half of one would be worse than this.
        raise SystemExit(f"{path} is not a bare state_dict of tensors; convert "
                         f"the networks inside it separately")

    before = {tensor.dtype for tensor in state_dict.values()
              if torch.is_floating_point(tensor)}
    converted = convert(state_dict, dtype)
    torch.save(converted, str(out))
    print(f"{path} ({'/'.join(sorted(str(d) for d in before)) or 'no float tensors'})"
          f"\n  -> {out} ({dtype.torch})")


if __name__ == "__main__":
    main()
