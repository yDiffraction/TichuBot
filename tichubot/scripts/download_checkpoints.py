"""Download PPO checkpoints from the output of a Kaggle notebook.

Only files inside the notebook's checkpoints/ output directory are considered.
--prefix matches either a filename prefix (e.g. ppo_r4_) or a folder name
directly under checkpoints/ (e.g. tpu_debug downloads checkpoints/tpu_debug/**).

Usage:
    python -m tichubot.scripts.download_checkpoints
    python -m tichubot.scripts.download_checkpoints --kernel <user>/<slug> --prefix ppo_r4_ --out checkpoints
    python -m tichubot.scripts.download_checkpoints --prefix tpu_debug   # whole tpu_debug/ folder
    python -m tichubot.scripts.download_checkpoints --logs   # also fetch torchrun_logs/** and probe dumps

Credentials come from ~/.kaggle/kaggle.json (Kaggle account page -> Create New
Token) or from the KAGGLE_USERNAME / KAGGLE_KEY env vars. New-style tokens
(starting with KGAT) authenticate as bearer tokens, older ones as basic auth;
this picks whichever the API accepts.
"""
import argparse, base64, json, os, shutil, sys, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

API = "https://www.kaggle.com/api/v1"
DEFAULT_SLUG = "tichubot"
CKPT_ROOT = "checkpoints"


def get_credentials():
    user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    if user and key:
        return user, key
    path = os.path.join(os.path.expanduser("~"), ".kaggle", "kaggle.json")
    if not os.path.exists(path):
        sys.exit(f"No Kaggle credentials: set KAGGLE_USERNAME/KAGGLE_KEY or place kaggle.json at {path}")
    with open(path, "rb") as f:
        creds = json.loads(f.read().decode("utf-8-sig"))
    return creds["username"], creds["key"]


def pick_auth_header(user, key):
    """Return the Authorization header the API actually accepts for this token."""
    candidates = [
        {"Authorization": f"Bearer {key}"},
        {"Authorization": "Basic " + base64.b64encode(f"{user}:{key}".encode()).decode()},
    ]
    probe = f"{API}/kernels/list?{urllib.parse.urlencode({'user': user, 'pageSize': 1})}"
    for headers in candidates:
        try:
            urllib.request.urlopen(urllib.request.Request(probe, headers=headers), timeout=30).read()
            return headers
        except urllib.error.HTTPError as e:
            if e.code not in (401, 403):
                raise
    sys.exit("Kaggle rejected the credentials (401). Create a fresh API token and retry.")


def open_url(url, headers, timeout):
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)


def list_output_files(headers, user_name, kernel_slug):
    files, token = [], None
    while True:
        params = {"userName": user_name, "kernelSlug": kernel_slug}
        if token:
            params["pageToken"] = token
        with open_url(f"{API}/kernels/output?{urllib.parse.urlencode(params)}", headers, 60) as resp:
            payload = json.load(resp)
        files.extend(payload.get("files", []))
        token = payload.get("nextPageToken")
        if not token:
            return files


def log_path(file_name, log_dir):
    """The path from *log_dir* down, or None if the file is not under it."""
    parts = file_name.replace("\\", "/").split("/")
    return "/".join(parts[parts.index(log_dir):]) if log_dir in parts[:-1] else None


def rel_to_checkpoints(file_name):
    """The path relative to the checkpoints directory, or None if the file is
    not under one (it may be nested under a repo-clone prefix)."""
    parts = file_name.replace("\\", "/").split("/")
    return "/".join(parts[parts.index(CKPT_ROOT) + 1:]) if CKPT_ROOT in parts[:-1] else None


def download_file(headers, entry, out_dir, name, overwrite=False):
    path = os.path.join(out_dir, *name.split("/"))
    if os.path.exists(path) and not overwrite:
        return name, "skip"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    try:
        with open_url(entry["url"], headers, 300) as resp, open(tmp, "wb") as f:
            shutil.copyfileobj(resp, f, 1 << 20)
        os.replace(tmp, path)
        return name, "ok"
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        return name, f"error: {e}"


def main():
    parser = argparse.ArgumentParser(description="Download Kaggle notebook output checkpoints.")
    parser.add_argument("--kernel", default="", help="notebook as <user>/<kernel-slug> (default: <your user>/tichubot)")
    parser.add_argument("--prefix", default="tpu_debug",
                        help="only download files/folders inside the checkpoints directory whose "
                             "name starts with this (matches a folder name too, e.g. 'tpu_debug' "
                             "downloads the whole checkpoints/tpu_debug/ folder)")
    parser.add_argument("--out", default="checkpoints", help="local directory to write into")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--logs", action="store_true",
                        help="also download the torchrun logs under --log-dir and the probe "
                             "dumps (probe_<prefix>rank*.json)")
    parser.add_argument("--log-dir", default="torchrun_logs",
                        help="name of the directory torchrun --log-dir wrote into")
    args = parser.parse_args()

    user, key = get_credentials()
    kernel = args.kernel or f"{user}/{DEFAULT_SLUG}"
    if "/" not in kernel:
        sys.exit("--kernel must look like <user>/<kernel-slug>")
    user_name, kernel_slug = kernel.split("/", 1)
    headers = pick_auth_header(user, key)
    os.makedirs(args.out, exist_ok=True)

    files = list_output_files(headers, user_name, kernel_slug)
    # (entry, local name, overwrite). Logs change between runs, so they are refreshed.
    wanted = []
    for f in files:
        rel = rel_to_checkpoints(f["fileName"])
        if rel is not None:
            base = os.path.basename(rel)
            if base.startswith(args.prefix) or rel.startswith(args.prefix + "/"):
                wanted.append((f, rel, False))
            elif args.logs and base.startswith(f"probe_{args.prefix}"):
                wanted.append((f, rel, True))
        elif args.logs and (logrel := log_path(f["fileName"], args.log_dir)):
            wanted.append((f, logrel, True))
    n_logs = sum(o for _, _, o in wanted)
    print(f"{len(files)} output files in {kernel}, {len(wanted) - n_logs} match "
          f"'{args.prefix}'" + (f", {n_logs} log files" if args.logs else ""))
    if not wanted:
        return

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(download_file, headers, f, args.out, name, overwrite)
                   for f, name, overwrite in wanted]
        for done, future in enumerate(as_completed(futures), 1):
            name, status = future.result()
            print(f"  [{done}/{len(wanted)}] {name}: {status}")
            if status.startswith("error"):
                failures.append(name)
    if failures:
        sys.exit(f"{len(failures)} file(s) failed: {', '.join(failures)}")


if __name__ == "__main__":
    main()
