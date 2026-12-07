"""Moving the persistent XLA compile cache between Kaggle, Colab and Drive.

The cache travels as one ``xla_cache.tar`` holding ``<compile_cache_tag()>/...``
directories: Kaggle does not unpack a tar the way it unpacks a zip, and one file
is one upload.  Entries already on disk are never overwritten.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import tarfile
import tempfile

from tichubot.tpu import compile_cache_tag

__all__ = ["TAR", "find_tars", "pack", "publish_kaggle", "restore", "sync_kaggle"]

TAR = "xla_cache.tar"
#: Path-traversal guard where this Python has it (3.12, and 3.10.12/3.11.4 backports).
_SAFE = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}


def find_tars(base: str) -> list[str]:
    """Every ``xla_cache.tar`` below *base*, e.g. a Kaggle input mount."""
    return sorted(glob.glob(os.path.join(base, "**", TAR), recursive=True))


def restore(tars, root: str) -> None:
    """Unpack *tars* into *root*, keeping files that are already there."""
    os.makedirs(root, exist_ok=True)
    for path in tars:
        if not os.path.isfile(path):
            continue
        added = 0
        with tarfile.open(path) as tar:
            for member in tar:
                if member.isfile() and not os.path.exists(os.path.join(root, member.name)):
                    tar.extract(member, root, **_SAFE)
                    added += 1
        print(f"[xla_cache] {path}: {added} new files", flush=True)
    summary(root)


def summary(root: str) -> None:
    mine = compile_cache_tag()
    for tag in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        files = sum(len(f) for _, _, f in os.walk(os.path.join(root, tag)))
        print(f"[xla_cache]   {tag}: {files} files{'   <- this machine' if tag == mine else ''}")
    if not os.path.isdir(os.path.join(root, mine)):
        print(f"[xla_cache]   nothing yet for this machine ({mine}): expect full compiles")


def pack(root: str, out_tar: str) -> str | None:
    """Write *root* to *out_tar* (atomically).  None when there is nothing to pack."""
    if not os.path.isdir(root) or not os.listdir(root):
        print(f"[xla_cache] {root} is empty, nothing packed", flush=True)
        return None
    os.makedirs(os.path.dirname(out_tar) or ".", exist_ok=True)
    tmp = out_tar + ".tmp"
    with tarfile.open(tmp, "w") as tar:
        for tag in sorted(os.listdir(root)):
            tar.add(os.path.join(root, tag), arcname=tag)
    shutil.move(tmp, out_tar)
    print(f"[xla_cache] packed {root} -> {out_tar} "
          f"({os.path.getsize(out_tar) / 2**20:.0f} MiB)", flush=True)
    summary(root)
    return out_tar


def publish_kaggle(folder: str, dataset: str, message: str = "xla cache") -> bool:
    """Upload *folder* as a new version of the private Kaggle dataset *dataset*.

    Needs ``KAGGLE_USERNAME`` and ``KAGGLE_KEY`` in the environment.
    """
    owner, slug = dataset.split("/")
    with open(os.path.join(folder, "dataset-metadata.json"), "w") as f:
        json.dump({"title": slug, "id": dataset, "licenses": [{"name": "CC0-1.0"}]}, f)
    kaggle = shutil.which("kaggle") or "kaggle"
    run = lambda *a: subprocess.run([kaggle, "datasets", *a], capture_output=True, text=True)
    r = run("version", "-p", folder, "-m", message)
    out = (r.stdout + r.stderr).strip()
    if r.returncode or "404" in out or "error" in out.lower():
        print(out, flush=True)
        # First upload: the dataset does not exist yet.
        r = run("create", "-p", folder)
        out = (r.stdout + r.stderr).strip()
    print(out, flush=True)
    return r.returncode == 0 and "error" not in out.lower()


def _kaggle(*args) -> tuple[bool, str]:
    r = subprocess.run([shutil.which("kaggle") or "kaggle", "datasets", *args],
                       capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    return r.returncode == 0 and "404" not in out and "error" not in out.lower(), out


def sync_kaggle(root: str, dataset: str, message: str = "xla cache") -> bool:
    """Upload *root* merged into the dataset's latest version, so no machine drops another's entries.

    A dataset version replaces every file, so the latest one is downloaded first.
    Needs ``KAGGLE_USERNAME`` and ``KAGGLE_KEY`` in the environment.
    """
    with tempfile.TemporaryDirectory() as tmp:
        latest, merged, upload = (os.path.join(tmp, d) for d in ("latest", "merged", "upload"))
        ok, out = _kaggle("download", "-d", dataset, "-p", latest, "--unzip", "-o")
        if not ok and not ("404" in out or "not found" in out.lower()):
            # Uploading now would replace the dataset with this machine's files only.
            print(f"[xla_cache] could not fetch {dataset}, not uploading:\n{out[-2000:]}", flush=True)
            return False
        print(f"[xla_cache] latest {dataset}: {'downloaded' if ok else 'none yet'}", flush=True)
        restore(find_tars(latest) if ok else [], merged)
        added = 0
        for here, _, files in os.walk(root):
            for name in files:
                dst = os.path.join(merged, os.path.relpath(os.path.join(here, name), root))
                if not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(os.path.join(here, name), dst)
                    added += 1
        print(f"[xla_cache] {root}: {added} files not yet in {dataset}", flush=True)
        if not added:
            return True
        return bool(pack(merged, os.path.join(upload, TAR))) and publish_kaggle(upload, dataset,
                                                                               message)


if __name__ == "__main__":
    # In a subprocess, so the notebook kernel that launches the TPU ranks never imports torch_xla.
    import sys
    cmd, *rest = sys.argv[1:]
    if cmd == "restore":                    # restore ROOT SEARCH_DIR_OR_TAR...
        restore([t for p in rest[1:] for t in ([p] if p.endswith(".tar") else find_tars(p))],
                rest[0])
    elif cmd == "pack":                     # pack ROOT OUT_TAR
        pack(*rest)
    elif cmd == "publish":                  # publish FOLDER OWNER/SLUG
        sys.exit(0 if publish_kaggle(*rest) else 1)
    elif cmd == "sync":                     # sync ROOT OWNER/SLUG [MESSAGE]
        sys.exit(0 if sync_kaggle(*rest) else 1)
    else:
        sys.exit(f"unknown command {cmd!r}: restore | pack | publish | sync")
