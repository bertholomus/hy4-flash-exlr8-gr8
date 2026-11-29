# For Agents: Boot Hy4-flash EXLR8 on `gr8` (v1.5.0 + #657: vision, DFly2)

Follow these steps in order and verify each check before moving on. If `compose.yaml` or `./hy4` ever disagrees with this file, follow `compose.yaml` and `./hy4` and tell the user.

## 1. Check the Host(s)

On every participating box (1 box for `1x-pro6000` or `1x-spark`; both boxes for `2x-spark`):

1. **GPU & driver:** `nvidia-smi` shows an RTX PRO 6000 Blackwell (96 GB, `sm_120a`) or NVIDIA DGX Spark / GB10 (128 GB, `sm_121a`) with CUDA 13+ driver, and no other large model is occupying VRAM.
2. **Docker + NVIDIA Container Toolkit:** `docker info | grep -i nvidia` shows the `nvidia` runtime, and `docker compose version` succeeds.
3. **Local NVMe disk space:** Check `df -h` on the target local NVMe filesystem:
   - `1x-pro6000` (`k4`): ~170 GB free (~85 GB rank shards + dense + DFly2 + 78.68 GiB Engram)
   - `1x-spark` (`k4`): ~170 GB free on local NVMe
   - `2x-spark` (`k4`, `TP=2`): ~130 GB free per box (~45 GB rank shards + dense + DFly2 + 78.68 GiB Engram)
   - Never put `GR8_ENGRAM` on NFS or spinning HDDs — Engram requires local NVMe with `O_DIRECT` + `io_uring`.
4. **DGX Spark (`1x-spark` / `2x-spark`) memory compaction:** Verify `sysctl vm.compaction_proactiveness` prints `0`. If not, set it once as root:
   ```bash
   echo 'vm.compaction_proactiveness = 0' > /etc/sysctl.d/90-gr8-no-proactive-compaction.conf
   sysctl -w vm.compaction_proactiveness=0
   ```
5. **2× DGX Spark (`2x-spark`) fabric:** Confirm `ls /dev/infiniband` lists ConnectX devices on both boxes, ports `7340` and `7341` are open between both boxes' LAN (`PEERS`) and RoCE (`IPS`/`IPS2`) addresses, and both boxes have identical `.env` files.
6. **Hub reachability:** `curl -sI https://huggingface.co` returns HTTP 200/301/302.

## 2. Configure `.env`

Generate `.env` for the target hardware:

```bash
# Pick one (vision is on by default with DFly2 off; --no-vision = text only with DFly2 on):
./hy4 init 1x-pro6000          # default: k4, 1x1M FP8 (also: fp8-2x1m = bit350-v2 2x1M FP8)
./hy4 init 1x-spark            # default: k4, 3x1M FP8 (also: max-fp8)
./hy4 init 2x-spark            # default: k4, 8x1M FP8
# The pinned image is gr8 v1.5.0 + kindlingai/gr8#657 (418449ba): native vision, the S2 DFly2 fix, prefill overhaul and the Hy4 chat dialect (structured tool calls).
# DFly2 + vision breaks image answers (1cae5dd5: "....."; 418449ba: runaway reasoning on 2 of 4, re-tested 2026-11-28), so init turns DFly2 off when vision is on. HY4_DFLY=0|1 forces it.
# INT4-KV profiles (k4-2x1m, max-conc, int4-5x1m, int4-6x1m, int4-12x1m) need an INT4-KV gr8 build:
# gr8 builds hy4 with FP8 KV only, so ./hy4 init refuses them unless HY4_ALLOW_INT4=1.
```

- **Host NVMe paths (recommended):** If Docker's default volume root is not on your fastest local NVMe, set `GR8_CACHE`, `GR8_HOME` (both owned by uid `1000`), and `GR8_ENGRAM` in `.env` to directories on local NVMe.
- **`2x-spark` addresses:** Replace the RFC 5737 placeholders in `PEERS`, `IPS`, and `IPS2` with the two Sparks' real LAN and dual-rail ConnectX addresses (head first, identical on both boxes).
- **Knob rule:** All `GR8_HY4_*` engine knobs must stay on the single `EXTRA_ENV=` line. Do not add top-level `GR8_HY4_*` lines.

Verify `.env`:

```bash
./hy4 check-env
./fetch --check
```

Both must exit `0`.

## 3. Fetch Weights & Engram Tables

On every box:

```bash
./fetch
```

This runs:
1. `docker compose run --rm gr8 prepare` — downloads and SHA-256 verifies only this box's TP rank shards, index slices, dense/vocab/DFly2 files, manifests, and tokenizer.
   Then `scripts/fill_shared.py` writes the shared-expert tensors of every expert file from the pinned release: gr8 `prepare` leaves them as zeros, and the model then answers with garbage.
2. `python3 scripts/fetch_engram.py` — downloads and LFS SHA-256 verifies the 4 lossless FP8 Engram tables (`exlr8-engram-L{001,011,021,031}.bin`, 78.68 GiB total) into `GR8_ENGRAM`. Resumes automatically if interrupted.

Verify all 4 Engram files exist before starting:

```bash
ls -lh "$(grep -E '^GR8_ENGRAM=' .env | cut -d= -f2-)"
```

## 4. Boot & Verify

Start the service (on `2x-spark`, run `./hy4 up` on both boxes within 10 minutes of each other):

```bash
./hy4 up
```

Expected warm boot times: ~39 s (`1x-pro6000`), ~50 s (`1x-spark`), ~29 s (`2x-spark`).

Run the end-to-end checks on the head box:

```bash
./hy4 health
./hy4 status
./hy4 smoke
# Vision check (GR8_HY4_VISION=1 is the default):
./hy4 smoke --vision
```

`./hy4 smoke` runs `/opt/gr8/smoketest/hy4.sh http://127.0.0.1:8100` (checks `/v1/models`, greedy `17 * 23 = 391`, deterministic repeat, and 4-session concurrent batch) and prints `HY4_SMOKETEST: ALL PASS`.

Test one direct chat request:

```bash
curl -fsS http://127.0.0.1:8100/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "hy4-flash",
    "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
    "temperature": 0,
    "max_tokens": 32
  }'
```

## 5. Stop or Change Profiles

```bash
./hy4 down
```

To switch profiles (e.g., from `1x-pro6000` `quality` to `fp8-2x1m`), run `./hy4 down`, re-run `./hy4 init <target> <profile>`, run `./fetch` if switching to a width not yet cached (e.g., `k3` or `bit350-v2`), and run `./hy4 up`.

## Troubleshooting

- **Container exits or restarts during boot:** Run `./hy4 error` to inspect `/var/lib/gr8/home/out/supervisor.log`.
- **Slow decode (`eng_io` high):** Confirm `GR8_ENGRAM` is on local NVMe (not NFS/HDD) and that `compose.yaml` keeps `seccomp=unconfined` so `io_uring` is active (`uring=1`).
- **Missing `/dev/infiniband` error on a single GPU:** Ensure `TP=1` in `.env`; `./hy4` only layers `compose.roce.yaml` when `TP=2` or `/dev/infiniband` exists.
