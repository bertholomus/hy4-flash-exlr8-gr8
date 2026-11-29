# Hy4-flash EXLR8 — `gr8` Recipe (1× RTX PRO 6000, 1× DGX Spark, 2× DGX Sparks)

**A [KindlingAI](https://github.com/kindlingai) recipe**, served by our [gr8](https://github.com/kindlingai/gr8) engine with our exlr8 weights. KindlingAI is Matt Mastracci ([@mmastrac](https://x.com/mmastrac)), Chuck ([@ck2084](https://x.com/ck2084)), Steve ([@coffeedev](https://x.com/coffeedev)) and Bertholomus AI ([@bertholomusai](https://x.com/bertholomusai)).

> Install https://github.com/bertholomus/hy4-flash-exlr8-gr8 on my RTX PRO 6000 (or DGX Spark / 2× DGX Sparks). Follow its AGENTS.md exactly.

Turnkey [gr8](https://github.com/kindlingai/gr8) recipe for serving [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) at its full advertised **1M (`1,048,576`) context** with **ALL-K4** routed & shared experts, **Blackwell MXFP8** dense linears, **FP8/INT4 KV cache**, **5-segment CUDA Graphs**, the **built-in 0.85B DFly2 speculative drafter (`K=5`)**, **native HYV4Flash BF16 vision tower (`dense/vision-bf16.safetensors`, `890 MiB`)**, and **78.68 GiB lossless FP8 NVMe Engram (`io_uring`)**.

- **Weights (incl. native vision tower):** [bertholomus/Hy4-flash-exlr8-k2-k3-k4](https://huggingface.co/bertholomus/Hy4-flash-exlr8-k2-k3-k4) @ `e912bec09aaa446350b2074ebcce7ff62fcb5a2e`
- **Base model:** [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) @ `9176bbc78c63892caa2ffc4d580c860f7f93c615`
- **Vision on by default (verified 2026-11-28 on 1× RTX PRO 6000, `fp8-2x1m`, through our buddy gateway):** reads text and shapes in real images (e.g. "BUDDY VISION 7", orange square), `HY4_SMOKETEST: ALL PASS`, `HY4_VISION_SMOKE: PASS` (text image), VRAM 87.1 / 95.0 GiB. DFly2 stays on with vision on the pinned `8c78640c` image (the S2 draft-step fix); `HY4_DFLY=0` turns it off. `./fetch` also fills the shared-expert tensors that gr8 `prepare` leaves as zeros (without that fill the model answers with garbage).
- **Native Vision + DFly2 + Blackwell Prefill Overhaul (verified 2026-11-28 on 1× RTX PRO 6000 & 1× DGX Spark):** measured on [kindlingai/gr8#657](https://github.com/kindlingai/gr8/pull/657) head `e9361ddb` (the pinned `8c78640c` image includes this prefill work). Verified on `k4` 1×1M (`pf=2048`, `slots=4`, full 78.68 GiB NVMe Engram): `HY4_SMOKETEST: ALL PASS`, **5/5 live Native Vision checks PASS** (incl. TrueType OCR, multi-image, and `1024×768` non-square 3D M-RoPE with bit-exact repeat determinism; vision tower `4.9–5.0 ms` at `320×320` and `42.1 ms` at `1024×768`), VRAM `90.9 / 95.0 GiB`, and **`4,861 tok/s`** (`4K`) / **`5,250 tok/s`** (`16K`) prefill on 1× Pro 6000 (`1,353` / `1,370 tok/s` on 1× DGX Spark).
- **Engine:** [kindlingai/gr8](https://github.com/kindlingai/gr8) `v1.5.0` + [kindlingai/gr8#657](https://github.com/kindlingai/gr8/pull/657) (native HYV4Flash vision tower, S2 DFly2 fix, Blackwell prefill overhaul, Hy4 chat dialect, runtime INT4 KV, DFly2 + vision fix), built by gr8's own CI at head `8c78640c` on the [bertholomus/gr8](https://github.com/bertholomus/gr8) fork: `ghcr.io/bertholomus/gr8:beta-hy4-vision-8c78640c@sha256:7e9868856f8f8a3e20a5933d38f0bf0aa6eb74e76bbe3b5fec5c8cdfe752ca6f` (multi-arch `linux/amd64` `sm_120a` + `linux/arm64` `sm_121a`). Stock `v1.5.0`/`v1.6.0` images have no Hy4 vision.
- **Tool calls and reasoning (verified 2026-11-28 on 1× RTX PRO 6000, `fp8-2x1m`, images `418449ba` and `8c78640c`):** the new Hy4 chat dialect returns tool calls as structured `tool_calls` (`finish_reason=tool_calls`, JSON arguments, streaming and parallel calls) and puts thinking in `reasoning_content`, so no raw `<tool_call:opensource>` or `</think:opensource>` tags reach `content`. Thinking off works with `reasoning_effort: "none"` or `enable_thinking: false`.
- **DFly2 + vision and INT4 KV (verified 2026-11-28 on 1× RTX PRO 6000, image `8c78640c`, vision + DFly2 on):** `fp8-2x1m` (`bit350-v2`, FP8 KV, 2× 1M): 30/30 real-image checks, ~64 / ~138 / ~105 tok/s on story / code / list prompts, `87.36 / 94.97 GiB`. `k4-2x1m` (INT4 KV, 2× 1M): 6/6, up to 145.9 tok/s, `90.01 GiB`. `max-conc` (`k3`, INT4 KV, 4× 1M): 6/6, 4-way concurrent decode 184.9 agg tok/s, `83.37 GiB`. `HY4_SMOKETEST: ALL PASS` on all three. Measured by AG; `fp8-2x1m` re-checked by MiniMe on the buddy lane (18/18 real-image checks, 6/6 longer image answers, structured tool calls).
- **Built by:** KindlingAI: Matt Mastracci ([@mmastrac](https://x.com/mmastrac)), Chuck ([@ck2084](https://x.com/ck2084)), Steve ([@coffeedev](https://x.com/coffeedev)) and Bertholomus AI. gr8 engine, exlr8 weights and this recipe.
- **License:** recipe scripts/docs are Apache-2.0 ([LICENSE](LICENSE)); model weights are governed by the **Tencent Hy License, Version 1.0** (see [NOTICE](NOTICE)). Not affiliated with or endorsed by Tencent.

## Quick Start

```bash
git clone https://github.com/bertholomus/hy4-flash-exlr8-gr8
cd hy4-flash-exlr8-gr8

# 1. Pick your hardware target (and optional profile):
./hy4 init 1x-pro6000        # or: ./hy4 init 1x-spark   |   ./hy4 init 2x-spark
#    On 2x-spark, edit PEERS, IPS, and IPS2 in .env with your two boxes' addresses (same file on both boxes).

# 2. Fetch this box's rank shards + the 4 lossless FP8 Engram tables (78.68 GiB) onto local NVMe:
./fetch

# 3. Boot gr8 (#657 build) and verify end-to-end, text + vision:
./hy4 up
./hy4 smoke
```

The OpenAI-compatible API listens on `http://127.0.0.1:8100/v1` (`model`: `hy4-flash` or `hy4`).
AI agents: read [AGENTS.md](AGENTS.md) for the full step-by-step install and verification runbook.

## Supported Targets & Profiles

| Target | Profile (`./hy4 init <target> <profile>`) | Variant & KV | 1M Concurrency | Memory @ Live S2 | Highlights |
|---|---|---|---:|---|---|
| **1× RTX PRO 6000** (`sm_120a`, 96 GB) | `quality` *(default)* | `k4`, FP8 KV, DFly2 | **1× 1M** | `87.19 / 95.04 GiB` (`7.85 GiB` free) | **ALL-K4** (`3.3035` NLL / `27.21` PPL), `148.1` tok/s mean DFly2 (`178.6` math), `39 s` boot |
| **1× RTX PRO 6000** (`sm_120a`, 96 GB) | `k4-2x1m` | `k4`, INT4 KV, DFly2 | **2× 1M** | `88.71 / 95.04 GiB` (`6.33 GiB` free) | **ALL-K4** (`3.3165` NLL / `27.56` PPL), `85.49 agg tok/s` at 2× 1M |
| **1× RTX PRO 6000** (`sm_120a`, 96 GB) | `fp8-2x1m` | `bit350-v2`, FP8 KV, DFly2 | **2× 1M** | `86.06 / 95.04 GiB` (`8.98 GiB` free) | Balanced 3.50 bpw routed + K4 shared, Hessian-weighted v2 mix (64-row NLL `3.3197` vs `3.3430` for `k4` BF16-dense). gr8 does not list `bit350-v2` as a variant name, so `./hy4 init` writes its manifest path into `VARIANT` |
| **1× RTX PRO 6000** (`sm_120a`, 96 GB) | `max-conc` | `k3`, INT4 KV, DFly2 | **4× 1M** | `82.08 / 95.04 GiB` (`12.96 GiB` free) | Max 1M concurrency on one GPU: `134.46 agg tok/s` at 4× 1M (`254.3 agg` at 4K S=8) |
| **1× DGX Spark / GB10** (`sm_121a`, 128 GB) | `quality` *(default)* | `k4`, FP8 KV, DFly2 | **3× 1M** | `114.99 / 123.79 GiB` (`11.1 GiB` avail) | **ALL-K4**, 0 swap, `28.63` tok/s mean DFly2 (peak `32.74`), `50 s` boot |
| **1× DGX Spark / GB10** (`sm_121a`, 128 GB) | `max-fp8` | `k4`, FP8 KV | **4× 1M** | `123.10 / 123.79 GiB` (0 swap) | `43.32 agg tok/s` at 4× 1M (`10.83 tok/s/sess`) |
| **1× DGX Spark / GB10** (`sm_121a`, 128 GB) | `int4-5x1m` / `int4-6x1m` | `k4`, INT4 KV | **5× / 6× 1M** | `116.77` / `121.35 GiB` (0 swap) | `55.35 agg tok/s` at 6× 1M (`9.22 tok/s/sess`), `53 s` live S2 boot (5×1M + DFly2) |
| **2× DGX Sparks / GB10** (`TP=2`, RoCE) | `quality` *(default)* | `k4`, FP8 KV, DFly2 | **8× 1M** | `121.5 / 123.79 GiB`/node (0 swap) | **ALL-K4**, `45.53` tok/s mean DFly2 (peak `58.98`), `84.99 agg` at 8× 1M, `29 s` boot |
| **2× DGX Sparks / GB10** (`TP=2`, RoCE) | `int4-12x1m` | `k4`, INT4 KV, DFly2 | **12× 1M** | `121.31 / 123.79 GiB`/node (0 swap) | `87.16 agg tok/s` at 12× 1M, `121.54 agg` at 4K S=8, 0 swap |

## Measured Real-Silicon Performance (Full 78.68 GiB NVMe Engram + `io_uring`)

### `gr8` PR #657 (`e9361ddb`: Native Vision `GR8_HY4_VISION=1` + Blackwell Prefill Overhaul + Single-Graph DFly2 + TP=2 CUDA Graphs) — Interleaved ABBA

| Target | Decode S=1 (4K Graph) | Decode S=1 (DFly2 `K=5`, real prompt) | Decode S=1 @ 1M (w/ Vision) | Decode @ 8× 1M (w/ Vision) | Prefill (`4K` / `16K`, w/ 78.68 GiB Engram) | Native Vision Tower |
|---|---:|---:|---:|---:|---|---|
| **1× RTX PRO 6000** (`k4`, `sm_120a`) | **`71.1 tok/s`** (`+4.5–7.2%` vs v2) | **`108.1–158.9 tok/s`** (`doc977`–`doc979`, `math391` `114.9`) | **`48.02 tok/s`** | — | **`4,860.5`** (`pf=2048`) / **`5,249.5 tok/s`** (`pf=4096`) (**`2.06×`** vs v2) | **`4.9–5.0 ms`** (`110` tok) · **`42.1 ms`** (`792` tok) |
| **1× DGX Spark** (`k4`, `sm_121a`) | **`20.8 tok/s`** (`+3.5%` vs v3) | **`34.7–41.2 tok/s`** (`doc979` `40.1`, `doc977` `39.5`) | **`17.61 tok/s`** | — | **`1,352.8`** (`pf=2048`) / **`1,369.5 tok/s`** (`pf=2048`) (**`1.87×`** vs v2) | **`7.0–24.6 ms`** (BF16 TC) |
| **2× DGX Sparks** (`k4`, `TP=2`, `v3`) | **`32.74 tok/s`** (`+18.6%` vs v2) | **`62.36 tok/s`** (`+16.2%` vs v2) | **`25.30 tok/s`** (`+13.4%`) | **`90.24 agg`** (`+6.2%`, 0 swap) | **`1,228.6`** / **`1,428.6`** / **`1,508.0`** tok/s (`v3` baseline) | **`7.0–24.6 ms`** (BF16 TC) |

### `gr8` `v2` (`v1.5.0` text-only baseline, incl. RTX PRO 6000 `sm_120a`)

| Target | Decode S=1 (4K Graph) | Decode S=1 (Real-Prompt DFly2 `K=5`) | Decode S=1 @ 1M | Prefill (4K / 16K / 64K) | Greedy Parity (`96` tok) |
|---|---:|---|---:|---|---|
| **1× RTX PRO 6000** (`k4`) | `66.34–67.98 tok/s` | **`148.11 tok/s` mean** (`math` **178.62**, `code` **150.98**, `prose` **114.72**; `sparse_2200` **72.83**) | **48.02 tok/s** | **2,356 / 2,576 / 2,552 tok/s** | 3/3 dense `eager == graph == dfly5` (96/96 bit-exact) |
| **1× DGX Spark** (`k4`) | `20.26 tok/s` | **`28.63 tok/s` mean** (peak **32.74**, `math391` **30.83**) | **17.42 tok/s** | **724.1 / 735.6 / — tok/s** | 5/5 `eager == graph`, 4/4 dense 96/96 bit-exact |
| **2× DGX Sparks** (`k4`, `TP=2`) | `27.44 tok/s` | **`45.53 tok/s` mean** (peak **58.98**, `doc977` **49.62**) | **22.32 tok/s** | **1,125.6 / 1,180.6 / — tok/s** | 4/4 dense `eager == dfly5` (96/96 bit-exact) |

## Quality (64 Held-Out Whole Documents, 131,008 Tokens)

Evaluated with zero document overlap against the 2,000,896-token calibration set, using exact full-vocabulary log-probabilities:

| Profile | Routed / Shared | Engine Dense / KV | Weights (`TP=1`) | 64-Row Mean NLL | Perplexity |
|---|---|---|---:|---:|---:|
| **`k4` (MXFP8 + FP8-KV)** | 4.00 / K4 | MXFP8 / FP8 | 77.39 GiB | **3.3035** | **27.21** |
| **`k4` (MXFP8 + INT4-KV)** | 4.00 / K4 | MXFP8 / INT4 | 77.39 GiB | **3.3165** | **27.56** |
| **`bit350-v2` (MXFP8 + FP8-KV)** | 3.50 / K4 | MXFP8 / FP8 | 68.74 GiB | **3.3197** | **27.65** |
| **`bit375` (MXFP8 + FP8-KV)** | 3.75 / K4 | MXFP8 / FP8 | 73.06 GiB | **3.3303** | **27.95** |
| **`bit325-v2` (MXFP8 + FP8-KV)** | 3.25 / K4 | MXFP8 / FP8 | 64.42 GiB | **3.3315** | **27.98** |
| **`k4` (BF16 + BF16-KV)** | 4.00 / K4 | BF16 / BF16 | 81.63 GiB | 3.3430 | 28.30 |
| **`k3` (BF16 + BF16-KV)** | 3.00 / K4 | BF16 / BF16 | 64.34 GiB | 3.3976 | 29.89 |
| *HF BF16 reference (`tencent/Hy4-flash`)* | *BF16* | *BF16 / BF16* | *~220 GiB* | *3.3209* | *27.69* |

## Storage & Engram Notes

- Place `GR8_ENGRAM` (78.68 GiB) and `GR8_CACHE` on **local NVMe** — do not serve Engram over NFS or spinning disks. With local NVMe and `seccomp=unconfined` (already enabled in `compose.yaml`), `g6m4_hy4` uses native `O_DIRECT` + `io_uring`, keeping Engram I/O at `0.03–0.43 ms/step` during decode.
- **Engine knobs rule:** `GR8_HY4_*` variables must live on the single `EXTRA_ENV` line in `.env` (stock `gr8` drops stray top-level `GR8_*` engine lines). `./hy4 check-env` enforces this automatically.
- **RoCE (`2x-spark`):** `./hy4` automatically layers `compose.roce.yaml` (`/dev/infiniband:/dev/infiniband`) whenever `TP=2` or `/dev/infiniband` is present on the host, while keeping `compose.yaml` clean for single-GPU workstations without InfiniBand.

## Commands

| Command | Action |
|---|---|
| `./hy4 init <target> [profile] [--no-vision]` | Generate `.env` for `1x-pro6000`, `1x-spark`, or `2x-spark` (vision `GR8_HY4_VISION=1` on by default; `--no-vision` = text only; `HY4_DFLY=0|1` forces the drafter) |
| `./fetch` | Verify pins, fetch rank weights (`gr8 prepare`), and download/verify the 4 Engram tables |
| `./fetch --print` / `--check` | Print or validate pinned `MODEL` and `GR8_IMAGE` |
| `./hy4 check-env` | Validate `.env` syntax, duplicate keys, and `EXTRA_ENV` placement |
| `./hy4 up [--no-watch]` | Pull/start container and watch boot health (stops immediately on restart loop) |
| `./hy4 smoke [--vision] [URL]` | Run `gr8`'s `smoketest/hy4.sh` (`--vision` runs a live multimodal image check) |
| `./hy4 status` / `health` / `show-config` / `logs` / `error` | Inspect running `gr8 hy4` service |
| `./hy4 down` | Stop cluster cleanly and remove container |
