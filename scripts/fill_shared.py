#!/usr/bin/env python3
"""Fill the shared-expert tensors of every cached expert file from the pinned Hugging Face release.

gr8 `prepare` (hy4; v1.5.0 base, still in our build) fetches the routed-expert byte ranges of experts/exlr8-layer-NNN.kK.safetensors but
leaves the shared-expert tensors (shared.trellis.*, the last ~7 MiB of each file) as zeros, and the model then
decodes garbage. This writes those ranges from the pinned revision with HTTP Range requests (about 0.6 GB in total).
Run by ./fetch inside the gr8 container after prepare:  python3 - <release dir> <repo> <revision> < scripts/fill_shared.py
"""
import json, os, struct, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

if len(sys.argv) != 4:
    sys.exit("usage: fill_shared.py <release dir> <repo> <revision>")
D, REPO, REV = sys.argv[1:4]
EXP = os.path.join(D, "experts")


def fill(name):
    p = os.path.join(EXP, name)
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    ranges = sorted((8 + n + v["data_offsets"][0], 8 + n + v["data_offsets"][1])
                    for k, v in hdr.items() if k.startswith("shared."))
    url = f"https://huggingface.co/{REPO}/resolve/{REV}/experts/{name}"
    done = 0
    with open(p, "r+b") as f:
        for a, b in ranges:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": "hy4-recipe"})
            data = b""
            for attempt in range(4):
                try:
                    data = urllib.request.urlopen(req, timeout=300).read()
                    break
                except Exception:
                    if attempt == 3:
                        raise
            if len(data) != b - a:
                raise RuntimeError(f"{name}: short range {a}-{b}: {len(data)} bytes")
            f.seek(a)
            f.write(data)
            done += len(data)
    return name, done


if not os.path.isdir(EXP):
    sys.exit(f"fill_shared: no experts/ under {D}")
names = sorted(x for x in os.listdir(EXP) if x.endswith(".safetensors") and ".index." not in x)
with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(fill, names))
print(f"fill_shared: wrote shared-expert tensors for {len(res)} files ({sum(b for _, b in res) / 2**20:.1f} MiB)")
