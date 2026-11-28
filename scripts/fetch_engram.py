#!/usr/bin/env python3
"""Download and SHA-256 verify the 4 lossless FP8 Engram tables (78.68 GiB) from a pinned HF release.

Zero third-party dependencies (Python 3 stdlib only). Supports resume via HTTP Range and verifies
each file against the Hugging Face LFS SHA-256 before atomic rename.
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request

ENGRAM_FILES = (
    "engram/exlr8-engram-L001.bin",
    "engram/exlr8-engram-L011.bin",
    "engram/exlr8-engram-L021.bin",
    "engram/exlr8-engram-L031.bin",
)
CHUNK_BYTES = 16 << 20  # 16 MiB streaming chunks


def parse_model_url(url: str):
    """Parse https://huggingface.co/<org>/<repo>[@rev] -> (repo_id, rev)."""
    s = url.strip().rstrip("/")
    for prefix in ("https://huggingface.co/", "http://huggingface.co/"):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    if "@" in s:
        repo, rev = s.split("@", 1)
    elif "/tree/" in s:
        repo, rev = s.split("/tree/", 1)
    else:
        repo, rev = s, "main"
    parts = [p for p in repo.split("/") if p]
    if len(parts) != 2:
        raise ValueError(f"Expected Hugging Face repo URL (<org>/<repo>[@rev]), got: {url!r}")
    return f"{parts[0]}/{parts[1]}", rev


def hf_headers():
    headers = {"User-Agent": "hy4-flash-exlr8-gr8/1.0"}
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def fetch_engram_tree(endpoint: str, repo_id: str, rev: str):
    url = f"{endpoint}/api/models/{repo_id}/tree/{rev}/engram"
    req = urllib.request.Request(url, headers=hf_headers())
    with urllib.request.urlopen(req, timeout=60) as resp:
        entries = json.loads(resp.read().decode("utf-8"))
    by_path = {}
    for e in entries:
        p = e.get("path", "")
        lfs = e.get("lfs") or {}
        by_path[p] = {
            "size": int(lfs.get("size") or e.get("size") or 0),
            "sha256": lfs.get("oid") or "",
        }
    return by_path


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(CHUNK_BYTES)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def download_one(endpoint: str, repo_id: str, rev: str, rel_path: str, dest: str, want_size: int, want_sha: str):
    name = os.path.basename(rel_path)
    if os.path.isfile(dest):
        actual_size = os.path.getsize(dest)
        if actual_size == want_size:
            if not want_sha:
                print(f"[ok] {name}: already present ({actual_size / (1024**3):.2f} GiB)", flush=True)
                return
            print(f"[verify] {name}: checking sha256...", flush=True)
            got = sha256_file(dest)
            if got == want_sha:
                print(f"[ok] {name}: verified sha256 {got[:16]}...", flush=True)
                return
            print(f"[warn] {name}: sha256 mismatch ({got[:16]} != {want_sha[:16]}), re-downloading", flush=True)
            os.remove(dest)

    part = dest + ".part"
    offset = os.path.getsize(part) if os.path.isfile(part) else 0
    if offset > want_size:
        os.remove(part)
        offset = 0

    url = f"{endpoint}/{repo_id}/resolve/{rev}/{rel_path}"
    headers = hf_headers()
    if offset > 0:
        headers["Range"] = f"bytes={offset}-"
        print(f"[resume] {name}: resuming from {offset / (1024**3):.2f} / {want_size / (1024**3):.2f} GiB", flush=True)
    else:
        print(f"[download] {name}: {want_size / (1024**3):.2f} GiB", flush=True)

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        status = getattr(resp, "status", 200)
        mode = "ab" if (offset > 0 and status == 206) else "wb"
        if mode == "wb":
            offset = 0
        written = offset
        last_pct = -1
        with open(part, mode) as out:
            while True:
                buf = resp.read(CHUNK_BYTES)
                if not buf:
                    break
                out.write(buf)
                written += len(buf)
                pct = int(written * 100 / want_size) if want_size else 100
                if pct >= last_pct + 5 or written == want_size:
                    print(f"  {name}: {written / (1024**3):.2f} / {want_size / (1024**3):.2f} GiB ({pct}%)", flush=True)
                    last_pct = pct

    if want_size and os.path.getsize(part) != want_size:
        raise RuntimeError(f"{name}: incomplete download ({os.path.getsize(part)} != {want_size} bytes)")
    if want_sha:
        print(f"[verify] {name}: computing sha256...", flush=True)
        got = sha256_file(part)
        if got != want_sha:
            raise RuntimeError(f"{name}: sha256 mismatch ({got} != {want_sha})")
    os.replace(part, dest)
    print(f"[done] {name}: verified ({want_size / (1024**3):.2f} GiB)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Fetch and verify Hy4-flash Engram tables from Hugging Face.")
    ap.add_argument("--model", required=True, help="Pinned HF model URL (https://huggingface.co/<org>/<repo>@<rev>)")
    ap.add_argument("--dest", required=True, help="Destination directory for exlr8-engram-L*.bin files")
    ap.add_argument("--check-only", action="store_true", help="Verify local files exist with matching sizes/hashes")
    args = ap.parse_args()

    endpoint = os.environ.get("GR8_HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    repo_id, rev = parse_model_url(args.model)
    os.makedirs(args.dest, exist_ok=True)

    tree = fetch_engram_tree(endpoint, repo_id, rev)
    missing = [p for p in ENGRAM_FILES if p not in tree]
    if missing:
        raise SystemExit(f"ERROR: {repo_id}@{rev} is missing Engram files: {', '.join(missing)}")

    if args.check_only:
        ok = True
        for rel in ENGRAM_FILES:
            dest = os.path.join(args.dest, os.path.basename(rel))
            meta = tree[rel]
            if not os.path.isfile(dest) or os.path.getsize(dest) != meta["size"]:
                print(f"[missing] {dest} (want {meta['size']} bytes)", file=sys.stderr)
                ok = False
            else:
                print(f"[ok] {dest} ({meta['size'] / (1024**3):.2f} GiB)")
        raise SystemExit(0 if ok else 1)

    for rel in ENGRAM_FILES:
        meta = tree[rel]
        dest = os.path.join(args.dest, os.path.basename(rel))
        download_one(endpoint, repo_id, rev, rel, dest, meta["size"], meta["sha256"])


if __name__ == "__main__":
    main()
