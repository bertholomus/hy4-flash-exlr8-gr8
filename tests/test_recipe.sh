#!/usr/bin/env bash
# Offline CI checks for hy4-flash-exlr8-gr8 (no Docker daemon, GPU, or network required).
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== 1. Shell & Python syntax =="
bash -n hy4
bash -n fetch
bash -n tests/test_recipe.sh
python3 -m py_compile scripts/fetch_engram.py

echo "== 2. Pins & fetch --print =="
pins=$(./fetch --print)
echo "$pins" | grep -q '^MODEL=https://huggingface.co/bertholomus/Hy4-flash-exlr8-k2-k3-k4@'
echo "$pins" | grep -q '^GR8_IMAGE=ghcr.io/bertholomus/gr8:beta-hy4-vision-8c78640c@sha256:'

echo "== 3. Target/profile generation & check-env =="
tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT

for spec in \
  "1x-pro6000:quality" \
  "1x-pro6000:int4-2x1m" \
  "1x-pro6000:k4-2x1m" \
  "1x-pro6000:fp8-2x1m" \
  "1x-pro6000:max-conc" \
  "1x-spark:quality" \
  "1x-spark:k4-bf16" \
  "1x-spark:max-fp8" \
  "1x-spark:int4-5x1m" \
  "1x-spark:int4-6x1m" \
  "2x-spark:quality" \
  "2x-spark:int4-11x1m" \
  "2x-spark:int4-12x1m"; do
  target=${spec%%:*}
  profile=${spec##*:}
  envf="$tmpdir/${target}_${profile}.env"
  case "$profile" in
    k4-2x1m|max-conc|int4-*)
      # The pinned image (8c78640c) runs hy4 INT4 KV, so INT4-KV profiles must init and write KV_FORMAT=int4.
      HY4_ENV_FILE="$envf" ./hy4 init "$target" "$profile" >/dev/null
      grep -q '^KV_FORMAT=int4$' "$envf" || { echo "FAIL: $target/$profile must write KV_FORMAT=int4" >&2; exit 1; } ;;
    *) HY4_ENV_FILE="$envf" ./hy4 init "$target" "$profile" >/dev/null ;;
  esac
  if [ "$target" = "2x-spark" ]; then
    # Placeholder PEERS must fail check-env until user fills real IPs
    if HY4_ENV_FILE="$envf" ./hy4 check-env >/dev/null 2>&1; then
      echo "FAIL: 2x-spark placeholder PEERS unexpectedly passed check-env" >&2
      exit 1
    fi
    sed -i.bak 's/192\.0\.2\.1,192\.0\.2\.2/198.18.0.1,198.18.0.2/' "$envf" && rm -f "$envf.bak"
  fi
  HY4_ENV_FILE="$envf" ./hy4 check-env >/dev/null
  HY4_ENV_FILE="$envf" ./fetch --check >/dev/null
done

# Vision & BF16 dense are on by default with DFly2 on; --no-vision and --mx8/--no-mx8 override cleanly
HY4_ENV_FILE="$tmpdir/def_vis.env" ./hy4 init 1x-pro6000 >/dev/null
grep -q 'GR8_HY4_VISION=1' "$tmpdir/def_vis.env" && grep -q 'GR8_HY4_DFLY=1' "$tmpdir/def_vis.env" && grep -q 'GR8_HY4_MX8_DENSE=0' "$tmpdir/def_vis.env" && grep -q 'bit350-v3.json' "$tmpdir/def_vis.env"
HY4_ENV_FILE="$tmpdir/def_mx8.env" ./hy4 init 1x-pro6000 quality --mx8 >/dev/null
grep -q 'GR8_HY4_MX8_DENSE=1' "$tmpdir/def_mx8.env"
HY4_ENV_FILE="$tmpdir/novis.env" ./hy4 init 1x-pro6000 fp8-2x1m --no-vision >/dev/null
! grep -q 'GR8_HY4_VISION' "$tmpdir/novis.env" && grep -q 'GR8_HY4_DFLY=1' "$tmpdir/novis.env" && grep -q 'GR8_HY4_MX8_DENSE=1' "$tmpdir/novis.env" && grep -q 'bit350-v3.json' "$tmpdir/novis.env"
# Vision flag generation check
vis_env="$tmpdir/1x-spark_vis.env"
HY4_ENV_FILE="$vis_env" ./hy4 init 1x-spark quality --vision >/dev/null
grep -q 'GR8_HY4_VISION=1' "$vis_env"
HY4_ENV_FILE="$vis_env" ./hy4 check-env >/dev/null
HY4_ENV_FILE="$vis_env" ./fetch --check >/dev/null

echo "== 4. check-env negative cases =="
bad1="$tmpdir/bad_plain_gr8.env"
cp "$tmpdir/1x-pro6000_quality.env" "$bad1"
echo "GR8_HY4_DFLY=0" >> "$bad1"
if HY4_ENV_FILE="$bad1" ./hy4 check-env >/dev/null 2>&1; then
  echo "FAIL: plain GR8_HY4_DFLY line should have been rejected" >&2
  exit 1
fi

bad2="$tmpdir/bad_dup.env"
cp "$tmpdir/1x-pro6000_quality.env" "$bad2"
echo "SESS=2" >> "$bad2"
if HY4_ENV_FILE="$bad2" ./hy4 check-env >/dev/null 2>&1; then
  echo "FAIL: duplicate key SESS should have been rejected" >&2
  exit 1
fi

echo "== 5. fetch_engram URL parser unit check =="
python3 - <<'PY'
import importlib.util
spec = importlib.util.spec_from_file_location("fe", "scripts/fetch_engram.py")
fe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fe)
assert fe.parse_model_url("https://huggingface.co/bertholomus/Hy4-flash-exlr8-k2-k3-k4@deadbeef") == (
    "bertholomus/Hy4-flash-exlr8-k2-k3-k4", "deadbeef"
)
assert fe.parse_model_url("https://huggingface.co/bertholomus/Hy4-flash-exlr8-k2-k3-k4") == (
    "bertholomus/Hy4-flash-exlr8-k2-k3-k4", "main"
)
print("fetch_engram parser OK")
PY

echo "== 6. Privacy & placeholder check =="
python3 - <<'PY'
import os, re, subprocess, sys

BANNED = [
    r"frankennas|mastersim|stacknuc|crapbook|mac[-_]?mini|ascent-\d+",
    r"minime",
    r"\balbert\b",
    r"\bBert\b",
    r"DSH|dshlane",
    r"/tank/|(?<![a-z0-9_/])/home/|/var/tmp",
    r"discord",
    r"\b\d{17,19}\b",
    r"\b10\.\d+\.\d+\.\d+\b|\b192\.168\.\d+\.\d+\b|\b172\.(1[6-9]|2[0-9]|3[01])\.\d+\.\d+\b|\b100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b",
    r"hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]+|gho_[A-Za-z0-9]+|github_pat_[A-Za-z0-9_]+|Bearer\s+[A-Za-z0-9._-]{10,}",
]

if os.path.isdir(".git"):
    files = subprocess.check_output(["git", "ls-files"]).decode().split()
else:
    files = []
    for dp, dn, fn in os.walk("."):
        dn[:] = [d for d in dn if d not in (".git", "__pycache__")]
        for f in fn:
            files.append(os.path.relpath(os.path.join(dp, f), "."))

hits = 0
for fn in sorted(files):
    if fn == "tests/test_recipe.sh":
        continue
    text = open(fn, errors="replace").read()
    for i, line in enumerate(text.splitlines(), 1):
        for pat in BANNED:
            if re.search(pat, line, re.I):
                print(f"PRIVACY_HIT {fn}:{i}: {pat} -> {line.strip()[:100]}")
                hits += 1
        if "__HF_COMMIT_SHA__" in line:
            print(f"UNRESOLVED_PLACEHOLDER {fn}:{i}: {line.strip()[:100]}")
            hits += 1
print(f"SCAN_FILES={len(files)} HITS={hits}")
sys.exit(1 if hits else 0)
PY

echo "ALL RECIPE CHECKS PASSED"
