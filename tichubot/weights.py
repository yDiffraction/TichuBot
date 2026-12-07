"""Download the released model weights into ``checkpoints/``.

    python -m tichubot.weights --list
    python -m tichubot.weights ppo_r4_2800 bc
    python -m tichubot.weights --all

Each release asset is a zip of plain ``state_dict`` files (``torch.load`` with
``weights_only=True`` reads them), checked against a pinned sha256 before it is
unpacked.  Unpacked names are what ``eval.simulate`` and ``scripts.tournament``
resolve: a run stem such as ``ppo_r4_2800``, or ``bc`` from the registry.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

from tichubot.checkpoints import checkpoint_dir

REPO = "yDiffraction/TichuBot"
TAG = "weights-v1"
URL = f"https://github.com/{REPO}/releases/download/{TAG}/{{name}}.zip"

#: name -> (sha256 of the zip, description)
RELEASES = {
    "bc": ("e387ef15024c9b6a53d69c077b8bcb8df325d3257aa9046b88a03241df9e6b09",
           "behavioural cloning on human games, plus supervised call/exchange heads"),
    "ppo_r1_1250": ("5178f433469792463f8d9b9826bcbbb6fb00c9e50d46c100309fb854316d0e51",
                    "PPO run r1, lightly trained"),
    "ppo_r4_1000": ("9c03171a28efa027b6d3d40590dcc545d8c20f73d26844d8fba23e956a4e5f3c",
                    "PPO r4 (opponent pool, larger minibatches), iteration 1000"),
    "ppo_r4_2000": ("5262faf7664df34b13e9f15608e23c0094b9455dcc17a4ea0a1eaa97455d4336",
                    "PPO r4, iteration 2000"),
    "ppo_r4_2800": ("2dc251afa8e4c51afd3ea52d4fab02980cc76423b3aa5f9a8fe8c3d9fd681f0c",
                    "PPO r4, iteration 2800: the strongest model"),
    "ppo_r5_3600": ("7d2ece5cb013218bf6a338dbf292843aeeba6f02b8839e23e3b8c9d4fbcd5141",
                    "PPO r5, with the experimental imperfect-information critic"),
    "ppo_r6_000": ("dd063564100d226fa3a60d0ac8c6be714d2286cf3416304df095a61ccaab805f",
                   "a trained policy distilled into a much bigger MLP (start of run r6)"),
    "ppo_r7_000": ("a3a5975c0e37a29c67ac9efa9011e112fa644c7fdf4116594b6f4058ce71dd4a",
                   "a trained policy distilled into v2_big (start of r7 and of the JAX run)"),
}


def fetch(name: str, dest: Path | None = None, force: bool = False) -> list[Path]:
    """Download and unpack one release asset; returns the unpacked files."""
    if name not in RELEASES:
        raise KeyError(f"unknown release {name!r}; known: {', '.join(RELEASES)}")
    dest = Path(dest) if dest is not None else checkpoint_dir()
    dest.mkdir(parents=True, exist_ok=True)
    want, _ = RELEASES[name]
    marker = dest / f".{name}.sha256"
    if not force and marker.exists() and marker.read_text().strip() == want:
        return []
    with urllib.request.urlopen(URL.format(name=name), timeout=60) as resp:
        blob = resp.read()
    got = hashlib.sha256(blob).hexdigest()
    if got != want:
        raise ValueError(f"{name}.zip: sha256 {got} does not match the pinned {want}")
    out = []
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for member in z.namelist():
            if Path(member).name != member or not member.endswith(".pt"):
                raise ValueError(f"{name}.zip: unexpected member {member!r}")
            path = dest / member
            path.write_bytes(z.read(member))
            out.append(path)
    marker.write_text(want + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Download released tichubot weights.")
    ap.add_argument("names", nargs="*", help="release names (see --list)")
    ap.add_argument("--all", action="store_true", help="every release")
    ap.add_argument("--list", action="store_true", help="show the releases and exit")
    ap.add_argument("--dest", default=None, help="target folder (default: checkpoints/)")
    ap.add_argument("--force", action="store_true", help="download again even if present")
    args = ap.parse_args()
    if args.list or not (args.names or args.all):
        for name, (_, desc) in RELEASES.items():
            print(f"{name:14s} {desc}")
        return
    for name in (list(RELEASES) if args.all else args.names):
        files = fetch(name, args.dest, args.force)
        print(f"{name}: " + (", ".join(f.name for f in files) if files else "already present"))


if __name__ == "__main__":
    main()
