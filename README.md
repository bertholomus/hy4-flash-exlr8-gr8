# Hy4-flash EXLR8 — `gr8` Recipe (1× RTX PRO 6000, 1× DGX Spark, 2× DGX Sparks)

**A [KindlingAI](https://github.com/kindlingai) recipe**, served by our [gr8](https://github.com/kindlingai/gr8) engine (our Hy4 build: [bertholomus/gr8](https://github.com/bertholomus/gr8)) with our exlr8 weights. KindlingAI is Matt Mastracci ([@mmastrac](https://x.com/mmastrac)), Chuck ([@ck2084](https://x.com/ck2084)), Steve ([@coffeedev](https://x.com/coffeedev)) and Bertholomus AI ([@bertholomusai](https://x.com/bertholomusai)).

> Install https://github.com/bertholomus/hy4-flash-exlr8-gr8 on my RTX PRO 6000 (or DGX Spark / 2× DGX Sparks). Follow its AGENTS.md exactly.

Turnkey [gr8](https://github.com/kindlingai/gr8) recipe for serving [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) at its full advertised **1M (`1,048,576`) context** with empirical KL-guided **`v3` EXLR8** manifests (`bit350-v3`, `bit325-v3`, `bit300-mix-v3`, `bit275-v3`, `bit250-v3`, `bit225-v3`) and **ALL-K4**, **BF16 dense linears (`--no-mx8`, default for best BF16 fidelity)** or optional **Blackwell MXFP8 (`--mx8`)**, **FP8/INT4 KV cache**, **5-segment CUDA Graphs**, the **built-in 0.85B DFly2 speculative drafter (`K=5`)**, **native HYV4Flash BF16 vision tower (`dense/vision-bf16.safetensors`, `890 MiB`)**, and **78.68 GiB lossless FP8 NVMe Engram (`io_uring`)**.

- **Weights (incl. `v3` manifests + native vision tower):** [bertholomus/Hy4-flash-exlr8-k2-k3-k4](https://huggingface.co/bertholomus/Hy4-flash-exlr8-k2-k3-k4) @ `5ebe6f555f0db53dbf654a537fb7645cd33dfc65`
- **Base model:** [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) @ `9176bbc78c63892caa2ffc4d580c860f7f93c615`
- **Engine (our build, no upstream release needed):** our gr8 build from [bertholomus/gr8](https://github.com/bertholomus/gr8) branch [`feat/hy4-vision`](https://github.com/bertholomus/gr8/tree/feat/hy4-vision) at `d94b307a` (gr8 `v1.5.0` base + our Hy4 work: native HYV4Flash vision tower, Blackwell prefill overhaul, single-graph & **batched multi-stream DFly2 (`C=1..S`)**, TP=2 CUDA Graphs, Hy4 chat dialect, runtime INT4 KV, DFly2 + vision fix), built by gr8's own CI: `ghcr.io/bertholomus/gr8:beta-hy4-vision-d94b307a@sha256:332e046360be3482d8058632caaae12b27c6ba7a07214033a051bbdf1fc5bc99` (public, multi-arch `linux/amd64` `sm_120a` + `linux/arm64` `sm_121a`). The recipe pulls this image; nothing waits on a gr8 release or PR merge. Stock gr8 images do not have this Hy4 work.
- **Batched multi-stream DFly2 (`d94b307a`, verified 2026-11-30 across all 3 hardware targets, `SESS=8`, FP8 KV, thinking off):** DFly2 now drafts for all concurrent streams in a single batched pass instead of demoting at `C > 1` (plus `max_seg_len >= 16` verify attention gating and batched `TP=2` RoCE GPU argmax). Verified bit-exact greedy parity vs `DFLY=0` at `C=1` and `C=2` (`M=12`) + mixed-length early-stop rollback, `temp=0.7` sampled `C=8` (`8/8`), concurrent vision+DFly2 (`3/3`), and `5.4K`-token sparse DSA `C=4` needles (`4/4`) on all targets — see the **Batched Multi-Stream DFly2 (`C=1..8`)** table below.
- **What this build serves (verified 2026-11-28 on 1× RTX PRO 6000, `fp8-2x1m`: `bit350-v2`, FP8 KV, 2× 1M, vision + DFly2 on, live serving lane):** real-image questions 18/18 and 6/6 longer image answers; structured `tool_calls` (streaming and parallel) with thinking in `reasoning_content`, no raw `<tool_call:opensource>` / `</think:opensource>` tags in `content` (thinking off: `reasoning_effort: "none"` or `enable_thinking: false`); one-request decode ~139 tok/s code / ~105 list / ~64 story; prefill ~3,400 tok/s at 16K with a second request running; `HY4_SMOKETEST: ALL PASS`; `87.36 / 94.97 GiB`.
- **RigMark receipt (2026-11-29, 1× RTX PRO 6000, `fp8-2x1m`, image `8c78640c`, thinking off, lane drained of other traffic):** 15/15 output gates; one chat: code 149.1 tok/s, prose 64.4, structured 196.2; prefill 3,873 tok/s at 8K, 3,772 at 32K, 3,690 at 64K; capped concurrent (256-token code): 111.6 / 115.7 / 115.8 tok/s total at 1 / 2 / 4 requests. Card and JSON: [`receipts/`](receipts/).
- **INT4 KV profiles on this build (verified 2026-11-28, 1× RTX PRO 6000, vision + DFly2 on):** `k4-2x1m` (`k4`, INT4 KV, 2× 1M): 6/6 image checks, up to 145.9 tok/s, `90.01 GiB`. `max-conc` (`k3`, INT4 KV, 4× 1M): 6/6, 4-way concurrent decode 184.9 agg tok/s, `83.37 GiB`. `HY4_SMOKETEST: ALL PASS` on both.
- **Context with DFly2 on:** the engine reserves 14 guard tokens per session for the drafter, so `/v1/models` reports `max_model_len` `1,048,562` with DFly2 on and `1,048,576` with `HY4_DFLY=0`.
- **`./fetch`** also fills the shared-expert tensors that gr8 `prepare` leaves as zeros (without that fill the model answers with garbage).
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

# 3. Boot our pinned gr8 build and verify end-to-end, text + vision:
./hy4 up
./hy4 smoke
```

The OpenAI-compatible API listens on `http://127.0.0.1:8100/v1` (`model`: `hy4-flash` or `hy4`).
AI agents: read [AGENTS.md](AGENTS.md) for the full step-by-step install and verification runbook.

## Supported Targets & Profiles

| Target | Profile (`./hy4 init <target> <profile>`) | Variant, Dense & KV | 1M Concurrency | Memory @ Live S2 | Highlights |
|---|---|---|---:|---|---|
| **1× RTX PRO 6000** (`sm_120a`, 96 GB) | `quality` *(default)* | `bit350-v3`, **BF16 dense**, FP8 KV, DFly2 | **1× 1M** | `~87.5 / 95.0 GiB` | **Best fidelity on 96 GB:** cuts full-vocab KLD nearly in half vs `k4` MXFP8 (`0.297` vs `0.546`, `90.13%` HF2200 top-1) in `3.6 GiB` less VRAM |
| **1× RTX PRO 6000** (`sm_120a`, 96 GB) | `int4-2x1m` | `bit350-v3`, **BF16 dense**, INT4 KV, DFly2 | **2× 1M** | `~87.8 / 95.0 GiB` | BF16-dense fidelity with `2× 1M` concurrency (INT4 KV matches FP8 on GSM8K `98.0%`, HumanEval `93.9%`, `agent_tools 10/10`) |
| **1× RTX PRO 6000** (`sm_120a`, 96 GB) | `fp8-2x1m` | `bit350-v3`, MXFP8, FP8 KV, DFly2 | **2× 1M** | `~86.1 / 95.0 GiB` | Best 2×1M FP8 speed+quality: 64-doc NLL **`3.3070` / PPL `27.30`** (`-0.62` PPL & `-34.5%` HF2200 KLD vs `bit350-v2`) |
| **1× RTX PRO 6000** (`sm_120a`, 96 GB) | `k4-2x1m` | `k4`, MXFP8, INT4 KV, DFly2 | **2× 1M** | `88.71 / 95.04 GiB` | **ALL-K4** MXFP8 + INT4 KV, `85.49 agg tok/s` at 2× 1M |
| **1× RTX PRO 6000** (`sm_120a`, 96 GB) | `max-conc` | `bit275-v3`, MXFP8, INT4 KV, DFly2 | **4× 1M** | `~78 / 95.0 GiB` | Empirical `v3` 2.75 bpw matches uniform `k3` top-1 (`79.1%`) in `4.3 GiB` less VRAM |
| **1× DGX Spark / GB10** (`sm_121a`, 128 GB) | `quality` *(default)* | `bit350-v3`, **BF16 dense**, FP8 KV, DFly2 | **3× 1M** | `~111.4 / 123.79 GiB` (`12+ GiB` free) | Half the KLD of `k4` MXFP8 (`0.297` vs `0.546`) with full `3× 1M` FP8 + `12+ GiB` headroom, 0 swap |
| **1× DGX Spark / GB10** (`sm_121a`, 128 GB) | `k4-bf16` | `k4`, **BF16 dense**, FP8 KV, DFly2 | **2× 1M** | `~109.5 / 123.79 GiB` (`14+ GiB` free) | **Highest BF16 fidelity on 1× Spark:** `0.0927` HF2200 KLD / **`91.45%` top-1**, 0 swap |
| **1× DGX Spark / GB10** (`sm_121a`, 128 GB) | `int4-5x1m` | `bit350-v3`, **BF16 dense**, INT4 KV, DFly2 | **5× 1M** | `~113.2 / 123.79 GiB` (`10+ GiB` free) | BF16-dense fidelity at `5× 1M` concurrency, 0 swap |
| **1× DGX Spark / GB10** (`sm_121a`, 128 GB) | `max-fp8` / `int4-6x1m` | `k4`, MXFP8, FP8 / INT4 KV | **4× / 6× 1M** | `123.10` / `121.35 GiB` (0 swap) | `43.32` / `55.35 agg tok/s` (DFly2 off) |
| **2× DGX Sparks / GB10** (`TP=2`, RoCE) | `quality` *(default)* | `k4`, **BF16 dense**, FP8 KV, DFly2, Vision | **6× 1M** *(7× `--no-vision`)* | `~111.8 / 123.79 GiB`/node (`12 GiB` free) | **Absolute best fidelity:** ALL-K4 + BF16 dense (`91.45%` HF2200 top-1) with `12 GiB` free per node, 0 swap |
| **2× DGX Sparks / GB10** (`TP=2`, RoCE) | `int4-11x1m` / `int4-12x1m` | `k4`, BF16 / MXFP8, INT4 KV, DFly2 | **11× / 12× 1M** | `~118` / `121.31 GiB`/node (0 swap) | `87.16 agg tok/s` at 12× 1M, `121.54 agg` at 4K S=8, 0 swap |

Pass `--mx8` or `--no-mx8` to `./hy4 init` to toggle Blackwell MXFP8 vs BF16 dense linears on any profile (`--no-mx8` minimizes BF16 KLD; `--mx8` trades `+5 GiB` headroom for faster dense GEMMs).

## Measured Real-Silicon Performance (Full 78.68 GiB NVMe Engram + `io_uring`)

### Batched Multi-Stream DFly2 (`8c78640c` solo-only → `d94b307a` batched `C=1..8`, `SESS=8`, FP8 KV, thinking off)

| Target | Code `C=1` | Code `C=2` (agg / per-chat) | Code `C=4` (agg / per-chat) | Code `C=8` (agg / per-chat) | Mixed `C=8` (agg / per-chat) | Parity & Gates |
|---|---:|---:|---:|---:|---:|---|
| **1× RTX PRO 6000** (`sm_120a`, `bit350-v2`, `600` tok) | `140.4 → 143.9` (`+2.5%`) | `119.0 → 153.9` (**`+29.4%`** · `60.3→82.5`) | `175.8 → 250.4` (**`+42.4%`** · `44.7→74.0`) | **`234.6 → 368.4`** (**`+57.1%`** · `30.1→52.6`, **`+75%`**) | `225.1 → 241.2` (`+7.1%` · `28.7→39.2`, **`+36.5%`**) | `C=1`/`C=2` `8/8` bit-exact, `3/3` vision, `4/4` sparse DSA, `8/8` `temp=0.7` (`201.9`) |
| **1× DGX Spark** (`sm_121a`, `k4`, `400` tok) | `38.1 → 36.5` | `32.7 → 40.0` (**`+22.3%`** · `16.7→20.4`) | `49.2 → 58.1` (**`+18.1%`** · `12.7→16.0`) | **`67.2 → 81.5`** (**`+21.3%`** · `8.7→11.8`, **`+35.1%`**) | `62.7 → 57.7` (`8.1→9.3`, **`+15.6%`** per-chat*) | `C=1`/`C=2` `4/4` bit-exact, `4/4` sparse DSA, `8/8` `temp=0.7` (`44.8`) |
| **2× DGX Sparks TP=2 RoCE** (`sm_121a`, `k4`, `400` tok) | `65.9 → 61.0` | `52.1 → 74.4` (**`+42.9%`** · `26.6→40.0`) | `79.3 → 97.3` (**`+22.7%`** · `20.3→26.0`) | **`114.8 → 130.7`** (**`+13.9%`** · `14.9→19.4`, **`+30.2%`**) | `102.8 → 92.7` (`14.1→15.3`, **`+9.2%`** per-chat*) | `TP=2` RoCE `C=1`/`C=2` `4/4` bit-exact, `4/4` sparse DSA, `8/8` `temp=0.7` (`75.0`) |

*On `Mixed C=8` (combining code, lists, recipes, and low-acceptance creative prose), batched DFly2 speeds up mean per-chat completion by `+9%` to `+36.5%`, while on bandwidth-bound GB10 the slowest low-acceptance prose stream sets the aggregate wall clock with fixed `K=5` (`HY4_DFLY=0` disables DFly2 if desired).*

### Our gr8 build, v3 kernel work (measured at `e9361ddb`, included in the pinned `d94b307a`: Native Vision + Blackwell Prefill Overhaul + Batched Multi-Stream DFly2 + TP=2 CUDA Graphs) — Interleaved ABBA

| Target | Decode S=1 (4K Graph) | Decode S=1 (DFly2 `K=5`, real prompt) | Decode S=1 @ 1M (w/ Vision) | Decode @ 8× 1M (w/ Vision) | Prefill (`4K` / `16K`, w/ 78.68 GiB Engram) | Native Vision Tower |
|---|---:|---:|---:|---:|---|---|
| **1× RTX PRO 6000** (`k4`, `sm_120a`) | **`71.1 tok/s`** (`+4.5–7.2%` vs v2) | **`108.1–158.9 tok/s`** (`doc977`–`doc979`, `math391` `114.9`) | **`48.02 tok/s`** | — | **`4,860.5`** (`pf=2048`) / **`5,249.5 tok/s`** (`pf=4096`) (**`2.06×`** vs v2) | **`4.9–5.0 ms`** (`110` tok) · **`42.1 ms`** (`792` tok) |
| **1× DGX Spark** (`k4`, `sm_121a`) | **`20.8 tok/s`** (`+3.5%` vs v3) | **`34.7–41.2 tok/s`** (`doc979` `40.1`, `doc977` `39.5`) | **`17.61 tok/s`** | — | **`1,352.8`** (`pf=2048`) / **`1,369.5 tok/s`** (`pf=2048`) (**`1.87×`** vs v2) | **`7.0–24.6 ms`** (BF16 TC) |
| **2× DGX Sparks** (`k4`, `TP=2`, RoCE) | **`33.26 tok/s`** (`32.96–33.55`, `+21.2%` vs v2) | **`48.70–67.90 tok/s`** (`57.44` mean, `doc979` `67.90`, `+26.2%` vs v2) | **`25.30 tok/s`** (`+13.4%`) | **`121.7–124.9 agg`** (`S=4` 4K) · **`90.24`** (`8×1M`) | **`2,118.1`** (`4K pf=2048`, **`1.88×`** vs v2) / **`2,082.1`** (`16K pf=2048`) / **`2,148.5 tok/s`** (`pf=4096`) | **`7.0–24.6 ms`** (BF16 TC) |

### Earlier v2 engine (text-only baseline, incl. RTX PRO 6000 `sm_120a`)

| Target | Decode S=1 (4K Graph) | Decode S=1 (Real-Prompt DFly2 `K=5`) | Decode S=1 @ 1M | Prefill (4K / 16K / 64K) | Greedy Parity (`96` tok) |
|---|---:|---|---:|---|---|
| **1× RTX PRO 6000** (`k4`) | `66.34–67.98 tok/s` | **`148.11 tok/s` mean** (`math` **178.62**, `code` **150.98**, `prose` **114.72**; `sparse_2200` **72.83**) | **48.02 tok/s** | **2,356 / 2,576 / 2,552 tok/s** | 3/3 dense `eager == graph == dfly5` (96/96 bit-exact) |
| **1× DGX Spark** (`k4`) | `20.26 tok/s` | **`28.63 tok/s` mean** (peak **32.74**, `math391` **30.83**) | **17.42 tok/s** | **724.1 / 735.6 / — tok/s** | 5/5 `eager == graph`, 4/4 dense 96/96 bit-exact |
| **2× DGX Sparks** (`k4`, `TP=2`) | `27.44 tok/s` | **`45.53 tok/s` mean** (peak **58.98**, `doc977` **49.62**) | **22.32 tok/s** | **1,125.6 / 1,180.6 / — tok/s** | 4/4 dense `eager == dfly5` (96/96 bit-exact) |

## Quality (64 Held-Out Docs / 131K Tok + HF BF16 Parity + Downstream Evals)

Evaluated with zero document overlap against the 2,000,896-token calibration set (`sm_120a` RTX PRO 6000, full 120,832-vocab KLD vs `k4` BF16-dense + native HF BF16 `2200tok` sparse-indexer parity), plus downstream benchmarks on 1× DGX Spark (`reasoning_effort=high`, `temp=0`, `max_tokens=8192`, `python:3.12-slim --network none` sandbox):

| Profile | Dense / KV | VRAM (4K) | 64-Row NLL / PPL | 8-Row Full-Vocab KLD (top-1) | HF2200 KLD (top-1) |
|---|---|---:|---:|---:|---:|
| **`k4` (BF16 dense + FP8-KV)** | BF16 / FP8 | 83.13 GiB | `3.3461 / 28.39` | **`0.2564` (`87.49%`)** | **`0.0927` (`91.45%`)** |
| **`bit350-v3` (BF16 dense + FP8-KV)** | BF16 / FP8 | 74.48 GiB | `3.3603 / 28.80` | **`0.2974` (`85.99%`)** | **`0.1416` (`90.13%`)** |
| **`bit325-v3` (BF16 dense + FP8-KV)** | BF16 / FP8 | 70.15 GiB | `3.3820 / 29.43` | **`0.3663` (`84.27%`)** | **`0.1504` (`88.82%`)** |
| **`k4` (MXFP8 + FP8-KV)** | MXFP8 / FP8 | 78.07 GiB | **`3.3000 / 27.11`** | `0.5459` (`81.62%`) | `0.2111` (`88.16%`) |
| **`bit350-v3` (MXFP8 + FP8-KV)** | MXFP8 / FP8 | 69.43 GiB | **`3.3070 / 27.30`** | `0.5761` (`80.43%`) | **`0.1564` (`88.16%`)** |
| **`bit325-v3` (MXFP8 + FP8-KV)** | MXFP8 / FP8 | 65.10 GiB | `3.3278 / 27.88` | **`0.5645` (`80.49%`)** | `0.2781` (`86.18%`) |
| **`bit300-mix-v3` (MXFP8 + FP8-KV)** | MXFP8 / FP8 | 60.78 GiB | `3.3519 / 28.56` | `0.6022` (`79.47%`) | `0.3182` (`84.21%`) |
| **`bit275-v3` (MXFP8 + FP8-KV)** | MXFP8 / FP8 | 56.45 GiB | `3.3543 / 28.63` | `0.6223` (`79.08%`) | `0.2652` (`85.53%`) |
| **`bit250-v3` (MXFP8 + FP8-KV)** | MXFP8 / FP8 | 52.13 GiB | `3.3882 / 29.61` | `0.6835` (`77.64%`) | `0.4037` (`83.55%`) |
| *HF BF16 reference (`tencent/Hy4-flash`)* | *BF16 / BF16* | *~220 GiB* | *`3.3209 / 27.69`* | *—* | *`0.0000` (`100.0%`)* |

**Downstream quality (1× DGX Spark):**
- `gr8` `k4` FP8 KV: **GSM8K 245/250 (`98.0%`)**, **HumanEval 152/164 (`92.7%`)**, **`agent_tools` 10/10**, `toolcall 42K` 0/40 diverged.
- `gr8` `k4` INT4 KV: **GSM8K 245/250 (`98.0%`)**, **HumanEval 154/164 (`93.9%`)**, **`agent_tools` 10/10**, top-20 KL vs FP8 KV = `0.00464` (`97.58%` top-1).
- `gr8` `bit350` FP8 KV: **GSM8K 245/250 (`98.0%`)**, **HumanEval 154/164 (`93.9%`)**, **`agent_tools` 10/10**, `toolcall 42K` 0/40 diverged.

## Storage & Engram Notes

- Place `GR8_ENGRAM` (78.68 GiB) and `GR8_CACHE` on **local NVMe** — do not serve Engram over NFS or spinning disks. With local NVMe and `seccomp=unconfined` (already enabled in `compose.yaml`), `g6m4_hy4` uses native `O_DIRECT` + `io_uring`, keeping Engram I/O at `0.03–0.43 ms/step` during decode.
- **Engine knobs rule:** `GR8_HY4_*` variables must live on the single `EXTRA_ENV` line in `.env` (the gr8 launcher drops stray top-level `GR8_*` engine lines). `./hy4 check-env` enforces this automatically.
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
