# Changelog — `sparking` (`tu95/sparking`)

> **sparking — Fastest Switchless 4× NVIDIA DGX Spark Inference Engine**

Pure C++20 / CUDA 13.5 (`sm_121a`) native inference engine, Rust HTTP/SSE tokenizer & session router (`frontend/`), and embedded single-port `:8000` Web Console & Multi-Protocol Coding Agent Gateway (`engine/webui/`, `web/`). Open-source attributions and third-party notices are documented in [`README.md`](README.md#6-license--acknowledgements) and [`NOTICE`](NOTICE).

---

## v0.4.0 (2026-12-26) — Zero-Loss `sm_121a` PTX Roofline Engine (W73/WS128/FP8H/BF16X) · Highest-Security C++20 Hardening · Persistent Backend Token Totals · Mobile & 4-Node Visualized `:8000` Console

Major performance, security, and usability release on 4× NVIDIA DGX Spark (`GB10`, `sm_121a`, switchless 200G ConnectX-7 ring), keeping **100% strict zero-loss target execution** (`ENABLE_OEA=0`, `CED_MIN_SKIP=0`, `DEC_FP4=0`, `PF_DENSE_FP4=0`, `PF_MOE_FP4=0`, `WIDE_WOA_FP8=0`).

### Highlights
- **Zero-Loss `sm_121a` PTX Kernels & Networking**:
  - Native W73 in-place `16U4_ALIGN16B` MoE packing (`0` extra VRAM) + pipelined W73 decode kernels (`k_moe_up/down/r16/rg`).
  - Branchless PTX `FP8H-P2144` split-plane entropy codec (`k_fp8h_1xwk<4/8>` always-`DBUF`, `STACK:0 LOCAL:0`, 90 matrices `915.0→779.8 MiB`, `cert.h8` `157.8→133.1 MiB`, `0` bit errors, up to `314 eff GB/s`) + lossless `BF16X` router gate (`40` matrices `150.0→115.9 MiB`, `0` bit errors, `280.5 eff GB/s`).
  - `WS128` TMA prefill (`DSGB10_PF_FP8_WS128=1`, `DSGB10_PF_FP8_AG_OVERLAP=2`), `1214` confidence MLP (`tools/stack4/cfmlp_1214_w58_b15.bin`), S3-FIFO Engram prefetch, dynamic RoCEv2 GID auto-probe, and PCIe Relaxed-Ordering RDMA MR (`DSGB10_RING_RO=2`).
- **Highest-Tier C++20 Security & Memory Hardening (`dsgb10_webui`, `engine/`, `dsfront`, `vision_encoder.py`)**:
  - OpenSSF highest-tier C++20 compile/link hardening (`-Wall -Wextra -Wpedantic -Wformat=2 -Wformat-security -Wshadow -Wconversion -Wsign-conversion -Wnull-dereference -Wundef -Wimplicit-fallthrough -Wcast-qual -Wwrite-strings -Werror`, `-fstack-protector-strong`, `-fstack-clash-protection`, `-ftrivial-auto-var-init=zero`, `-fno-delete-null-pointer-checks`, `-fno-strict-overflow`, `-mbranch-protection=standard` PAC+BTI, `-D_GLIBCXX_ASSERTIONS`, `-D_FORTIFY_SOURCE=3`, PIE, Full RELRO, NX). GCC `-fanalyzer` 0 defects; macOS & Linux ARM64 Release + ASan/UBSan/LSan `480/480` (`0` leaks).
  - Eliminated detached proxy worker UAF, concurrent `stop()` double-`join` hang (`SIGTERM` shutdown `90 s → 43 ms`), SSE client-disconnect deadlock, and non-SSE `>8 MiB` response deadlock; added `256 MiB` aggregate proxy body cap, OS CSPRNG, `O_NOFOLLOW` bounded file reads, and async-signal-safe self-pipe shutdown.
  - Hardened Rust `dsfront` (`57/57` tests, includes PR #1 isolated-number tokenizer fast path, `256 MiB` session table cap, `spawn_blocking` heavy tokenization, checked arithmetic) and Python `vision_encoder.py` (Slowloris wall-clock deadline, CRLF/NUL validation, zero-copy chunked sends).
- **Atomic Backend Cumulative Token Persistence (`telemetry-totals.json`)**:
  - Automatically persists cumulative requests, prompt/written/decoded/reused tokens, latency, and pricing in `0600` atomic JSON (`--totals-file` / `DSGB10_TOTALS_FILE`, defaulting to `<upstream-key-dir>/telemetry-totals.json`) with `rank_log_inode`/`rank_log_offset` anti-double-counting across restarts.
- **Mobile-Fixed & 4-Node Visualized `:8000` Console**:
  - Single-root mobile scrolling, zero horizontal overflow across `375px` / `390px` viewports, `16px` non-zooming inputs, and scroll-stable inline Request Inspector while keeping the one-screen `1440×860` desktop layout untouched.
  - Upgraded 4-node GPU cluster cards (both Overview hero and Hardware tab) with Rank 0–3 color-coded accent bars/badges, thermal-coded temperature pills, high-contrast load/power/VRAM telemetry, and bottom fill bars.
  - Follows browser language preferences (`navigator.languages`) until manually switched; thinking toggle removed from benchmark controls.

### v0.4.0 benchmark summary (`16×1M`, `ENABLE_OEA=0`, `CED_MIN_SKIP=0`)
- **Peak 16× Decode (`256 tok, T=0`)**: Counting **`1,441.7 tok/s`** (`+14.1%` vs v0.2.1), JSON **`922.1 tok/s`**, Python **`527.6 tok/s`** (`+14.3%`), Prose **`384.1 tok/s`**.
- **Cold Prefill (`cached=0`)**: `4K 12,846.7` · `8K 15,952.3` · `16K 17,779.8` · `32K 19,043.6` · `64K 19,522.5` · **`128K 19,546.0 tok/s (6.706 s)`** · `256K 19,259.4 (13.61 s)` · `512K 18,724.9 (28.00 s)` · **`960K (983,051 tok) 17,842.3 tok/s (55.10 s)`**.
- **Four-Turn Coding Agents (`/v1/messages`, `auto`)**: `1× 95.9 tok/s (178.1 ms warm P50)` · `8× 148.2 tok/s (535.5 ms warm P50)` · `16× 156.8 tok/s (761.5 ms warm P50, 6,233.5 tok/s combined P+D, 100% tool-wait hidden)`.

## v0.2.1 (2026-12-20) — Claude Code & Multi-Agent Dynamic Mixed `P+D` Saturation · Honest `:8000` Benchmark Statistics · Zero-Penalty Hot Draft Continuation (`given_verify_mask`) · `[0..16K]` Permanent Subagent Prefix Snapshots · 1-Pass `wide16_512` `ced_replay` (`72 ms`) · Zero-Restart Live-Tunable P/D Policy

Full-precision non-PD-disaggregated Claude Code (`/v1/messages`) & multi-turn agent scheduling/kernel saturation release on the switchless 4× NVIDIA DGX Spark (`GB10`, `sm_121a`) cluster, preserving **100% full-precision target execution (`ENABLE_OEA=0`, `RELAX=0`, `DEC_FP4=0`, `PF_DENSE_FP4=0`, `PF_MOE_FP4=0`, `WIDE_WOA_FP8=0`, `DSGB10_PF_IDX_PRUNE=0`, 0 target quantization, 0 expert pruning)**.

### v0.2.1 benchmark records

See the [latest Decode sweep](README.md#1-decode-throughput) and [run data](assets/benchmarks.json).
The older OpenAI measurements used a different API than the Messages tests below.

- **Messages** (`/v1/messages`, Auto scheduling, 4 turns per agent)

  | Agents | Wall time | Output tok/s | Follow-up TTFT P50 / P95 | Tokens/step |
  |---:|---:|---:|---:|---:|
  | 1 | 6.126 s | 117.4 | 210.1 / 307.1 ms | — |
  | 8 | 22.814 s | 207.4 | 578.1 / 1,089.3 ms | 31.86 |
  | 16 | 38.939 s | 261.8 | 675.0 / 1,584.0 ms | 57.20 |

- **Chat Completions** (`/v1/chat/completions`, 16 agents, 4 turns each)

  | Policy | Wall time | Output tokens | Output tok/s | Follow-up TTFT P50 / P95 |
  |---|---:|---:|---:|---:|
  | Decode | 40.035 s | 10,192 | 254.6 | 2,542.3 / 5,124.7 ms |
  | Prefill | 39.189 s | 9,387 | 239.5 | 695.5 / 2,107.3 ms |

- **Pure Decode, End-to-End Cold Prefill & Regression Gates**:
  - **`3× bench.py distinct 16` (`512 tok, T=0, OEA=0`)**: **`429.3 tok/s` mean / `427.2 tok/s` median** (`433.8 / 427.2 / 426.8`, up from `423.9 tok/s` in `v0.2.0`).
  - **Honest `:8000` End-to-End Cold Prefill (`cached_tokens = 0`, `promptTokens / TTFT_s`)**: `4K` **`12,796.5 tok/s`** (`321 ms`), `8K` **`15,484.4 tok/s`** (`530 ms`), `16K` **`16,194.9 tok/s`** (`1.01 s`), `32K` **`16,914.2 tok/s`** (`1.94 s`), `64K` **`17,198.5 tok/s`** (`3.81 s`), `128K` **`17,241.7 tok/s`** (`7.60 s`), `256K` **`17,078.9 tok/s`** (`15.35 s`), `512K` **`16,634.0 tok/s`** (`31.52 s`), `960K (983,059 tokens)` **`16,195.4 tok/s`** (`60.70 s`).
  - **Invariants & Test Suites**: **`0` `LOCAL>0` spill kernels** (`FULL-LTO`), `spec_batch_test` **`15,648,990 / 0`** (`20,000` randomized mixed `P+D` + `given_verify_mask` iterations), **`0 MiB` Swap** across all 4 nodes.

### Key Engineering Additions in `v0.2.1`
1. **Zero-Penalty Hot Speculative Draft Continuation Across Batch Pauses (`ops.h`, `spec_batch.h`, `spec.cu`, `cmd.cpp`, `serve.cpp`)**:
   - Added `StepIn::given_verify_mask` + `SpecBatch::init_rows / init_tok` + per-slot monotonic `slot_epoch_` protection so active decoding sessions interrupted by `kEndPause` preserve their pre-computed `4..15` DSpark + PLD speculative drafts and verify them immediately on Step 0 (`kSpecGiven`) alongside newly admitted sessions instead of collapsing to `1` row/session.
2. **In-Graph Dynamic Mixed `P+D` Teacher-Forced Chunk Packing (`spec.cu`, `model.cu`, `cmd.cpp`, `serve.cpp`)**:
   - Short warm incremental deltas (`<= 48..80` tokens) piggyback directly inside active `WIDE=128` `spec_batch_graph` steps (`kPfChunkTok = 16` rows/session/step, `cap = 0` zero-cost DSpark draft skip on non-final chunks, immediate draft emission on `pf_last`, non-truncating `put_hist_tok` history preservation, and full-prefix `seed_pld_slot`).
3. **1-Pass `wide16_512` `ced_replay` & Full-24MiB-L2 `DSGB10_PF_L2SYNC=1` Prefill (`model/prefill.cu`, `kernels/prefill.cu`, `attn/indexer.cu`)**:
   - Fixed `fast_rows128 = (M <= 64)` + `mc.decode_wide = (M <= 128)` so `M = 65..128` (`ced_replay` `M = 128` and warm prefill `M = 65..127`) executes 1-pass `wide16_512` Tensor Core MoE (`255 GB/s`) instead of 2 serial `moe_rows` sweeps, cutting `ced_replay` from `96–101 ms` to **`66.4–78.7 ms`**; preserved `DSGB10_PF_L2SYNC=1` default so `cudaLimitPersistingL2CacheSize` resets to `0` after `ffn_p` (keeping all `24 MiB` of GB10 L2 cache available for `attention_p` + `moe_up` across `4K–1M` Cold Prefill); fixed multi-row `index_dense_*` CTA reservation (`min_g`) and small-`M` `launch_woa_var` occupancy.
4. **Live Zero-Restart P/D Policy (`DSGB10_PD_POLICY` + `~/dsgb10/pd-policy.conf` + `:8000` `/api/admin/pd-policy`), English-Default Lowercase `sparking` Console, & 100% Honest `:8000` Benchmark Statistics**:
   - Defaults out of the box to **`normal` (`decode` max-speed mode: uninterrupted peak pure Decode & `4K–1M` Cold Prefill)**, with `<200 ms` zero-restart 1-click live switching on `:8000` to **`auto`** (Claude Code interleaved mode: 1-step instant preemption + 650 ms drain on all warm `tool_result`/subagent/`<=16K` turns + `[0..16K]` permanent system-prompt snapshots `kSysPromptSnapMult=16`), **`prefill`**, or **`custom`**.
   - Standardized the flattened top-level repository layout, English default locale, and lowercase `sparking` branding across all surfaces; enforced **100% honest un-doctored physical statistics** across Decode and Prefill (`ignore_eos` streaming continuously through `<｜end▁of▁sentence｜>` in `StreamParser`, zero `overhead_ms` subtraction on Cold Prefill `promptTokens / TTFT_s`, time-weighted `meanDecodeTps = total_dec_toks / sum_dec_s` guaranteeing `aggregateDecodeTps <= concurrency * meanDecodeTps`, `avgActiveStreams` & `externalTraffic` concurrency transparency, TTFT-excluded live decode `tok/s`, and `null` decode rate on 1-token prefill probes); and upgraded the `:8000` benchmark thinking control to a 4-level effort selector (**`off` [default], `low`, `high`, `xhigh`**).

---

## v0.2.0 (2026-12-20) — PCIe 5.0 NVMe 102.3% Zero-Copy Pool · `WIDE=128` Lossless Decode · `3003 MHz` X925 Topology Isolation · Interleaved P/D Agent Scheduler

This version retains **100% full-precision target execution (`ENABLE_OEA=0`, `RELAX=0`, `DEC_FP4=0`, `PF_DENSE_FP4=0`, `PF_MOE_FP4=0`, `WIDE_WOA_FP8=0`, 0 target weight quantization, 0 expert pruning)**.

- **Hardware microbenchmarks**:
  1. **PCIe 5.0 ×4 NVMe `io_uring` KV Pool (`READ_FIXED / WRITE_FIXED` + 2MiB THP + X925 `mq` 1:1 pinning + 512 KiB first-slice D2H split + PS0 lock)**: **`14.84 GB/s/disk`** Read (**`102.3%`** spec; **`59.36 GB/s`** 4-node) & **`13.08 GB/s/disk`** Write (**`100.6%`** spec; **`52.32 GB/s`** 4-node), `0` mismatches.
  2. **200G ConnectX-7 Switchless Ring RDMA (`SCHED_FIFO` zero-sleep proxy on isolated X925 `Core 19` + A725 IRQ isolation)**: **`196.0 Gb/s`** (**`98.0%`** physical line rate, `~99.5%` RoCEv2 payload ceiling) + **`2.30 µs`** 2-hop ASIC Hairpin.
  3. **GPU Tensor-Core Prefill Roofline (`4K–1M`, `cached_tokens = 0`)**: **`95.0% – 98.3%`** of 4× GB10 full-precision Tensor-Core ceiling (`0` `LOCAL>0` spill kernels).
  4. **Decode and DRAM**. Streaming kernels delivered 255–270 GB/s per node,
     or 93.9–99.4% of the 271.5 GB/s reference. With speculation disabled,
     a single decode step took 16.05 ms (62.3 tok/s) against a 15.45 ms estimated floor.
- **Pure Decode Matrix (`T=0, thinking=off, 256 tok`, `c=1 / c=2 / c=4 / c=8 / c=16`)**:
  - **Code**: **`210.8 / 260.3 / 327.7 / 427.9` (peak `435.5`) `/ 561.5` (peak `597.0`) `tok/s`**.
  - **Structured**: **`201.2 / 339.1 / 539.7 / 827.9` (peak `867.6`) `/ 1,206.0` (peak `1,304.2`) `tok/s`**.
  - **JSON**: **`169.6 / 283.1 / 365.8 / 643.0 / 943.6 tok/s`**.
  - **Prose**: **`118.8 / 161.1 / 230.3 / 332.4 / 477.4 tok/s`** (`T=1.0, thinking=on, 400 tok`: **`90.2 / 123.3 / 165.9 / 241.9 / 323.3 tok/s`**).
  - **16-Concurrency Accuracy & Throughput**: `16c HumanEval (164)` **`95.12%–95.73%` @ `230.1 tok/s` (`63.0 s`)**; `16c MATH-500 Level 5` **`83.58% (112/134)` @ `318.9 tok/s`**.

---

## v0.1.0 (2026-12-19) — Unified `:8000` Pure C++20 Console & Agent Gateway · Hardware Hairpin Switchless Ring · Roofline Lossless Prefill & Wide Speculative Decode

Consolidated unified single-port (`:8000`) pure C++20 single-page console & multi-protocol Agent gateway, full-stack security hardening, ConnectX-7 hardware ASIC hairpin RDMA, Blackwell `sm_121a` encoder attention & multi-rank `wo_a` GEMMs, 64/128-row Tensor-Core batch DSpark acceptance, Wide 2D Certified LM Head (`R=17..128`), 20K Dual-Window Agentic PLD v13 (`PLD_BATCH=1`), and compact adaptive 2-branch DDTree (`DDTREE=3`) — preserving **100% full-precision target execution** (`DSGB10_CERT_CHECK=1`: `2,826 rows × 4 ranks = 11,304 checks, 0 mismatches`; `qeval 71/75`).

---

## v0.0.1 (2026-12-17) — Initial Unified Full-Precision Release

Initial unified release consolidating 100% target-lossless Blackwell `sm_121a` Prefill & Decode, `io_uring` NVMe KV Cache tiering, native `--encoding 1214` support, and multi-node 4-Spark Web UI (`:8000`).
