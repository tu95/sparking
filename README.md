<p align="center">
  <img src="assets/banner.png?v=12" alt="sparking: Fastest Switchless 4x NVIDIA DGX Spark Inference Engine" width="100%">
</p>

<p align="center">
  <img src="assets/icon.svg" alt="sparking icon" width="36" height="36" valign="middle">&nbsp;&nbsp;
  <img src="https://img.shields.io/badge/engine-sparking%20v0.2.1-f59e0b?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/model-DeepSeek%20V4.1%20Flash%201214%20(100%25%20Lossless)-ffffff?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/precision-0%20quant%20%C2%B7%200%20prune%20%C2%B7%20OEA%3D0%20%C2%B7%20RELAX%3D0-00c853?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/Code%201x%20%2F%208x%20%2F%2016x-210.8%20%2F%20435.5%20%2F%20597.0%20tok%2Fs-00c853?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/16x%20Structured%20%2F%20JSON-1304.2%20%2F%20943.6%20tok%2Fs-00c853?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/16x%20Claude%20Code%20P%2FD-261.8%20gen%2Fs%20%C2%B7%20675ms%20Warm%20TTFT-00c853?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/e2e%20cold%20prefill-16.2k--17.2k%20tok%2Fs%20(1M%20in%2060.7s)-00c853?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/console%20%26%20gateway-Pure%20C%2B%2B20%20Single%20Port%20%3A8000-2962ff?style=flat-square&labelColor=09090b">
  <img src="https://img.shields.io/badge/license-MIT-bbbbbb?style=flat-square&labelColor=09090b">
</p>

<p align="center">
  <a href="docs/GUIDE.md"><b>User &amp; Developer Guide (docs/GUIDE.md)</b></a> ·
  <a href="DEPLOY_AGENT.md"><b>Autonomous Agent Playbook (DEPLOY_AGENT.md)</b></a> ·
  <a href="CHANGES.md">Changelog (CHANGES.md)</a> ·
  <a href="https://github.com/tu95/sparking/releases">Releases (v0.2.1)</a>
</p>

# ⚡ sparking — Fastest Switchless 4× NVIDIA DGX Spark Inference Engine

**`sparking`** is a native C++20 / CUDA 13.5 `FULL-LTO` inference engine and single-port multi-protocol Coding Agent gateway purpose-built for **4× NVIDIA DGX Spark (`GB10` Blackwell `sm_121a`, 200G ConnectX-7 switchless direct ring)**:

- **100% Full-Precision Target Execution**: Runs native `DeepSeek-V4.1-Flash-1214` weights (`289.5 GiB` FP8/MXFP4/BF16 + `202.8 GiB` Engram across 4 nodes) with **0 added target quantization, 0 expert pruning, `ENABLE_OEA=0`, and `RELAX=0`** by default. Every speculative token is verified identically against the full-precision target model (`11,304` 4-rank certification checks with `0` mismatches).
- **Zero-Switch 200G Ring & `16 × 1M` Full-Context Slots**: Directly connects 4 DGX Spark nodes with **0 network switches** via ConnectX-7 hardware ASIC Hairpin forwarding (`2.30 µs` 2-hop latency, `196.0 Gb/s` RDMA), keeping all **`16 × 1M` full-context slots** resident alongside a **`512 GiB` (`4 × 128 GiB`) PCIe 5.0 NVMe `io_uring` zero-copy KV pool** (`0 MiB` Swap).
- **Single-Port `:8000` Pure C++20 Console, Honest Benchmark Suite & Agent Gateway**: Serves real-time 4-node GPU telemetry, 100% raw wall-clock Decode & Cold Prefill benchmarks (zero overhead subtraction, strict physical conservation), `<200 ms` zero-restart P/D scheduler hot-switching, and native **Claude Code (`/v1/messages`)**, **Codex CLI (`/v1/responses`)**, **OpenAI (`/v1/chat/completions`)**, **Vision**, and **SGLang** APIs on one port.

<p align="center">
  <img src="assets/chart-decode-peak.png?v=12" alt="Peak 16-Stream and Single-Stream Decode Throughput" width="100%">
</p>

---

## 1. Pure Decode Multi-Concurrency Benchmarks (`1x → 16x`)

> Measured on a switchless 4× DGX Spark ring (`GB10 @ 3003 MHz`, `ENABLE_OEA=0`, `RELAX=0`, `16 × 1M` resident slots, `0 MiB` Swap) using strict wall-clock accounting: `Aggregate tok/s = Total Decoded Tokens / Wave Decode Window`, `Per-Stream tok/s = Total Decoded Tokens / Sum of Stream Decode Durations` (`Aggregate ≤ Concurrency × Per-Stream`). Peak `:8000` console runs reach **`597.0 tok/s` (`Code 16x`)** and **`1,304.2 tok/s` (`Structured 16x`)**.

<p align="center">
  <img src="assets/chart-decode-scaling.png?v=12" alt="Multi-Concurrency Decode Scaling Curves (1x to 16x)" width="100%">
</p>

<table width="100%">
<tr>
<td width="50%" valign="top">

#### 💻 Code Generation (`T=0, think=off, 256 tok`)

| Streams | **Aggregate** | Per-Stream | Mean TTFT |
|:---:|---:|---:|---:|
| **`1x`** | **`210.8 tok/s`** | `210.8 tok/s` | `114 ms` |
| **`2x`** | **`260.3 tok/s`** | `134.8 tok/s` | `259 ms` |
| **`4x`** | **`327.7 tok/s`** | `85.4 tok/s` | `381 ms` |
| **`8x`** | **`427.9 tok/s`** | `58.1 tok/s` | `500 ms` |
| **`16x`** | **`561.5 tok/s`** | `39.6 tok/s` | `678 ms` |

</td>
<td width="50%" valign="top">

#### 🔢 Structured Output (`T=0, think=off, 256 tok`)

| Streams | **Aggregate** | Per-Stream | Mean TTFT |
|:---:|---:|---:|---:|
| **`1x`** | **`201.2 tok/s`** | `201.2 tok/s` | `23 ms` |
| **`2x`** | **`339.1 tok/s`** | `171.1 tok/s` | `132 ms` |
| **`4x`** | **`539.7 tok/s`** | `135.6 tok/s` | `155 ms` |
| **`8x`** | **`827.9 tok/s`** | `105.4 tok/s` | `187 ms` |
| **`16x`** | **`1,206.0 tok/s`** | `76.9 tok/s` | `246 ms` |

</td>
</tr>
<tr>
<td width="50%" valign="top">

#### 📦 JSON Metrics Stream (`T=0, think=off, 256 tok`)

| Streams | **Aggregate** | Per-Stream | Mean TTFT |
|:---:|---:|---:|---:|
| **`1x`** | **`169.6 tok/s`** | `169.6 tok/s` | `26 ms` |
| **`2x`** | **`283.1 tok/s`** | `141.6 tok/s` | `251 ms` |
| **`4x`** | **`365.8 tok/s`** | `95.3 tok/s` | `292 ms` |
| **`8x`** | **`643.0 tok/s`** | `82.6 tok/s` | `354 ms` |
| **`16x`** | **`943.6 tok/s`** | `60.7 tok/s` | `457 ms` |

</td>
<td width="50%" valign="top">

#### 📝 Prose Generation (`T=0, think=off, 256 tok`)

| Streams | **Aggregate** | Per-Stream | Mean TTFT |
|:---:|---:|---:|---:|
| **`1x`** | **`118.8 tok/s`** | `118.8 tok/s` | `26 ms` |
| **`2x`** | **`161.1 tok/s`** | `80.5 tok/s` | `174 ms` |
| **`4x`** | **`230.3 tok/s`** | `59.3 tok/s` | `203 ms` |
| **`8x`** | **`332.4 tok/s`** | `43.0 tok/s` | `243 ms` |
| **`16x`** | **`477.4 tok/s`** | `31.6 tok/s` | `311 ms` |

</td>
</tr>
<tr>
<td width="50%" valign="top">

#### 🤔 Reasoning Prose (`T=1.0, think=on, 400 tok`)

| Streams | **Aggregate** | Per-Stream | Mean TTFT |
|:---:|---:|---:|---:|
| **`1x`** | **`90.2 tok/s`** | `90.2 tok/s` | `28 ms` |
| **`2x`** | **`123.3 tok/s`** | `63.2 tok/s` | `142 ms` |
| **`4x`** | **`165.9 tok/s`** | `43.5 tok/s` | `339 ms` |
| **`8x`** | **`241.9 tok/s`** | `31.8 tok/s` | `386 ms` |
| **`16x`** | **`323.3 tok/s`** | `21.3 tok/s` | `538 ms` |

</td>
<td width="50%" valign="top">

#### 🏆 16-Stream Accuracy & Specialized Workloads

| Benchmark Suite | **Throughput** | Quality / Guarantee |
|:---|---:|---:|
| **`distinct 16` (512t, 3-run)** | **`429.3 tok/s`** | `433.8 / 427.2 / 426.8` |
| **`HumanEval` (164 probs, 16c)** | **`230.1 tok/s`** | **`95.73%` pass@1** (`63.0 s`) |
| **`MATH-500 L5` (134 probs)** | **`318.9 tok/s`** | **`83.58%` exact** (think on) |
| **Agent Tool-Call JSON (16c)** | **`335.1 tok/s`** | `8.70 tok/step` · `100%` valid |
| **Copy Drafts (`1K` code edit)** | **`487.5 tok/s`** | `SHA-256` exact `0`-byte diff |

</td>
</tr>
</table>

---

## 2. Full-Range Cold Prefill (`4K → 1M`) & Lossless Verification Gates

> **100% Un-Doctored Wall-Clock Accounting (Identical to `:8000` Benchmark Console)**: `/flush_cache` runs before every point (`cached = 0`), and **`Cold Prefill tok/s = Prompt Tokens / Cold TTFT`** with **zero fixed-overhead subtraction**. Short contexts include the 1-pass `ced_replay` draft-window build (`~75 ms`), naturally amortizing to **`17,241.7 tok/s`** end-to-end at `128K` (pure GPU Tensor-Core `layers+head` rate reaches `17.5k–18.5k tok/s`) and sustaining **`16,195.4 tok/s` (`60.70 s`)** at **`1M` (`983,059` tokens)**.

<p align="center">
  <img src="assets/chart-prefill-1m.png?v=12" alt="Full-Range Cold Prefill Throughput and TTFT (4K to 1M)" width="100%">
</p>

<table width="100%">
<tr>
<td width="50%" valign="top">

#### 🚀 Cold Prefill End-to-End Vertical Table (`cached = 0`)

| Context | Prompt Tokens | Cold TTFT | **E2E Cold Prefill** |
|:---:|---:|---:|---:|
| **`4K`** | `4,108` | `0.321 s` | **`12,796.5 tok/s`** |
| **`8K`** | `8,204` | `0.530 s` | **`15,484.4 tok/s`** |
| **`16K`** | `16,396` | `1.012 s` | **`16,194.9 tok/s`** |
| **`32K`** | `32,780` | `1.938 s` | **`16,914.2 tok/s`** |
| **`64K`** | `65,548` | `3.811 s` | **`17,198.5 tok/s`** |
| **`128K`** | `131,083` | `7.603 s` | **`17,241.7 tok/s`** |
| **`256K`** | `262,162` | `15.35 s` | **`17,078.9 tok/s`** |
| **`512K`** | `524,304` | `31.52 s` | **`16,634.0 tok/s`** |
| **`1M`** | `983,059` | **`60.70 s`** | **`16,195.4 tok/s`** |

</td>
<td width="50%" valign="top">

#### 🛡️ 100% Lossless & Security Verification Gates

| Verification Gate | **Result** | Guarantee |
|:---|---:|:---|
| **Target Weight Precision** | **`100%` Native FP8/BF16** | `0` quant · `0` expert pruning |
| **Runtime Lossless Flags** | **`OEA=0 · RELAX=0`** | Exact target draft verification |
| **4-Rank Certified Head** | **`11,304` checks, `0` err** | Max margin ratio `0.0867` (`>11×`) |
| **Deterministic `qeval`** | **`71 / 75` (`113.9/s`)** | **`0` pass/fail flips** (`flips=0`) |
| **Mixed `P+D` Invariants** | **`15,648,990 / 0` fail** | `20,000` randomized batch runs |
| **`FULL-LTO` Spill Audit** | **`0` `LOCAL>0` kernels** | Zero register spills across binary |
| **`:8000` Live API & Sec Gate** | **All Suites `PASS`** | Auth / CSRF / XSS / SSRF / Agents |
| **C++20 & Rust Unit Suites** | **`dswebui_test` + `dsfront`** | Honest stats + `1214` span guards |
| **Cluster Memory Health** | **`0 MiB` Swap Used** | Across all 4 nodes under `16×1M` |

</td>
</tr>
</table>

---

## 3. Claude Code & Coding Agent Multi-Turn Interleaved `P+D` (`DSGB10_SCHED_PD=1`)

> On a 4-node unified-memory ring, physical P/D disaggregation (`2P + 2D`) halves aggregate memory capacity and DRAM bandwidth. Instead, `sparking` keeps all 4 nodes unified and saturates Tensor Cores across concurrent multi-turn Coding Agents via **in-graph `16 rows/step` mixed `P+D` piggybacking**, **zero-penalty hot speculative draft continuation across pauses (`given_verify_mask`)**, **1-pass `wide16_512` `ced_replay` (`66–78 ms`)**, and **permanent `[0..16K]` system-prompt prefix snapshots**.

<p align="center">
  <img src="assets/chart-claude-pd.png?v=12" alt="Claude Code Multi-Turn Interleaved P+D Benchmark" width="100%">
</p>

<table width="100%">
<tr>
<td width="50%" valign="top">

#### ⚙️ Multi-Turn Staggered Agent Throughput (`:8000`)

| Agent Workload (4 Turns/Agent) | Wall Time | **Pure Gen** | **Total Ctx+Gen** | Tool Wait Hidden |
|:---|---:|---:|---:|---:|
| **`1x` Claude Code (`/v1/messages`)** | `6.13 s` | **`117.4 tok/s`** | **`3,258 tok/s`** | Single stream |
| **`8x` Claude Code (`/v1/messages`)** | `22.81 s` | **`207.4 tok/s`** | **`6,021 tok/s`** | **`100.0%`** |
| **`16x` Claude Code (`/v1/messages`)** | **`38.94 s`** | **`261.8 tok/s`** | **`7,543 tok/s`** | **`100.0%`** |
| **`16x` OpenAI Agent (`/v1/chat`)** | `39.19 s` | **`254.6 tok/s`** | **`7,448 tok/s`** | **`100.0%`** |

</td>
<td width="50%" valign="top">

#### ⚡ Warm Turn TTFT & Wide-Step Saturation (`v0.2.1` vs `v0.2.0`)

| Configuration | Cold TTFT | **Warm Turn TTFT** | **Output / Step** | Rows / Step (Accept) |
|:---|---:|---:|---:|---:|
| **`1x` (`v0.2.1` Auto)** | `396.7 ms` | **`210.1 ms`** | Single `kCmdRows` | 1-pass `ced_replay` |
| **`8x` (`v0.2.1` Auto)** | `1,465 ms` | **`578.1 ms`** | **`31.86 tok/step`** | `52.50` (`60.6%`) |
| **`16x` (`v0.2.1` Auto)** | `2,452 ms` | **`675.0 ms`** | **`57.20 tok/step`** | **`85.57` (`62.6%`)** |
| *`16x` (`v0.2.0` Baseline)* | `2,599 ms` | `3,147.1 ms` | `45.93 tok/step` | `70.37` (`60.7%`) |

</td>
</tr>
</table>

---

## 4. Quickstart, Deployment & Unified `:8000` Console / Agent Gateway

### 1. One-Prompt Autonomous Agent Deployment (or 1-Command Shell Start)

> **Default Production Profile**: Opens all **`16 × 1M` full-context slots** (`3003 MHz` clock lock + Cortex-X925 core/IRQ isolation + `0 MiB` Swap), allocates **`128 GiB` per node on local PCIe 5.0 NVMe SSD** as a zero-copy `io_uring` KV Cache pool (`512 GiB` cluster total), boots in **Normal Max-Speed Mode (`DSGB10_PD_POLICY=normal`)**, and serves the web console, benchmark runner, and all Agent APIs on port **`:8000`**. Full documentation: **[`docs/GUIDE.md`](docs/GUIDE.md)**.

```text
Read and execute every step in https://raw.githubusercontent.com/tu95/sparking/main/DEPLOY_AGENT.md to deploy and verify sparking v0.2.1 on this 4x NVIDIA DGX Spark cluster (switchless 200G ConnectX-7 ring, 100% full-precision DeepSeek-V4.1-Flash-1214 with 0 target quantization, 0 pruning, ENABLE_OEA=0, RELAX=0): fetch the prebuilt CUDA 13.5 Full-LTO aarch64 release tarball and verify SHA256SUMS.txt (auto-configure user-space cuda-compat-13-5 on 580-series drivers with zero kernel driver upgrade and zero local compilation), configure fleet.conf, verify 200G RDMA ring links and optional cx7-hairpin.service hardware ASIC forwarding, download or reuse native DeepSeek-V4.1-Flash-1214 weights, lock clocks to 3003 MHz with X925 core isolation and drop clean page caches across all 4 nodes, start all 16 x 1M full-context slots with 128 GiB/node PCIe 5.0 NVMe io_uring KV cache pool (512 GiB total — explicitly report local disk allocation), launch the unified single-port :8000 pure C++20 console & multi-protocol Agent gateway plus :18950 vision sidecar, run tools/test_sparking_api.py end-to-end verification, and report the live URL, API key, and 4-node GPU status.
```

```bash
# Quickstart when fleet.conf and .dsw weights are already in place:
mkdir -p ~/sparking-release && cd ~/sparking-release && \
curl -fL --retry 3 -O https://github.com/tu95/sparking/releases/download/v0.2.1/sparking-v0.2.1-aarch64-sm121a-cu135.tar.gz && \
curl -fL --retry 3 -O https://github.com/tu95/sparking/releases/download/v0.2.1/SHA256SUMS.txt && \
sha256sum -c SHA256SUMS.txt && tar -xzf sparking-v0.2.1-aarch64-sm121a-cu135.tar.gz && \
./sparking-v0.2.1/scripts/serve-tp4-ring-cu135.sh restart
```

### 2. Live P/D Scheduler Policies & Single-Port `:8000` Protocol Matrix

<table width="100%">
<tr>
<td width="50%" valign="top">

#### 🎛️ Live P/D Policies (`<200 ms` Zero-Restart Switch)

| Policy Mode | Behavior & Target Workload |
|:---|:---|
| **🚀 Normal (`normal`)** | **Default**: Uninterrupted peak Decode & Cold Prefill |
| **⚖️ Auto (`auto`)** | **Claude Code**: 1-step warm preemption + hot draft resume |
| **⚡ Prefill (`prefill`)** | Instant 1-step preemption + `800 ms` drain for lowest TTFT |
| **🔧 Custom (`custom`)** | Live-tunable piggyback rows, min steps & drain window |

</td>
<td width="50%" valign="top">

#### 🔌 Unified Port `:8000` Native Protocol Matrix

| Client / Ecosystem | Native Single-Port Endpoints (Zero Python Proxy) |
|:---|:---|
| **Claude Code** | `POST /v1/messages` · `count_tokens` · `x-api-key` |
| **OpenAI Codex CLI** | `POST /v1/responses` · `responses/input_tokens` |
| **Cursor / OpenAI SDK** | `POST /v1/chat/completions` · `/v1/completions` |
| **Console & Ops** | `/api/bench` (`off/low/high/xhigh`) · `/api/monitor` · `/metrics` |

</td>
</tr>
</table>

```bash
# Connect Claude Code directly to sparking (:8000)
export ANTHROPIC_BASE_URL="http://<rank0-ip>:8000"
export ANTHROPIC_API_KEY="<your-sparking-api-key>"
claude --model deepseek-v4.1-flash-uncensored

# Connect OpenAI Codex CLI / OpenAI SDKs directly to sparking (:8000)
export OPENAI_BASE_URL="http://<rank0-ip>:8000/v1"
export OPENAI_API_KEY="<your-sparking-api-key>"
```

---

## 5. Repository Layout, Core Engineering & Hardware Roofline Summary

```text
sparking/
├── engine/        # Pure C++20 / CUDA 13.5 (sm_121a) TP=4 engine (kernels, attn, model, comm, server, webui)
├── frontend/      # High-throughput Rust HTTP/SSE tokenizer, 1214 chat encoding & session prefix router (dsfront)
├── web/           # Single-page console & honest benchmark UI (English default, embedded into dsgb10_webui)
├── scripts/       # Production cluster launcher entrypoints (serve-tp4-ring-cu135.sh, run_tests.sh)
├── networking/    # ConnectX-7 hardware ASIC Hairpin daemon (cx7_tx_tag.c, setup-nic-hairpin.sh)
├── fleet/         # 4-node ConnectX-7 ring topology configuration template
├── tools/         # E2E API & security suite (test_sparking_api.py), Agent P+D bench, Vision encoder, chart generator
├── bench/         # Accuracy & throughput evaluation harnesses (HumanEval, MATH-500, qeval, distinct-16)
├── micro/         # Bare-metal NVMe io_uring, RDMA ring, and DRAM roofline microbenchmarks
└── docs/          # Complete User & Developer Guide (docs/GUIDE.md) and subsystem design notes
```

- **4× DGX Spark Hardware Physical Roofline Summary (All Subsystems `≥ 95% – 102.3%`)**:
  - **PCIe 5.0 ×4 NVMe `io_uring` Zero-Copy KV Pool (`READ/WRITE_FIXED` + 2 MiB THP)**: **`14.84 GB/s/disk` (`102.3%` spec)** sequential read (`59.4 GB/s` 4-node) and **`13.08 GB/s/disk` (`100.6%` spec)** write (`52.3 GB/s` 4-node).
  - **Switchless 200G ConnectX-7 Dual-Domain RDMA + Hardware ASIC Hairpin**: **`196.0 Gb/s` (`98.0%` line rate)** and **`2.30 µs`** opposite-rank 2-hop forwarding (`0` CPU relay), pinned to an isolated `SCHED_FIFO` Cortex-X925 core.
  - **Blackwell `GB10` Compute & LPDDR5X Roofline**: **`255–270 GB/s`** streaming kernel DRAM bandwidth (`96.0%–99.5%` of `271.5 GB/s`), **`16.05 ms/step`** unspeculated `k=1` decode (`96.3%` of TP=4 DRAM + 81-collective floor `15.45 ms`), **`15,860 GB/s`** effective 16-stream lossless speculative bandwidth (**`16.74×`** single-step memory wall), and **`95.3%–98.3%`** Tensor-Core prefill roofline (`PF_L2SYNC=1` preserving full `24 MiB` L2 cache).
- **Defense-in-Depth Security**: `--encoding 1214` special-token span isolation against prompt control-token injection, constant-time SHA-256 API key comparison, strict `Origin` / `Sec-Fetch-Site` / `Content-Type` / `x-sparking-admin` CSRF guards, `O_NOFOLLOW` `0600` atomic key & policy persistence, DNS-pinned SSRF-hardened multimodal fetching, and bounded SSE/JSON memory ceilings.

---

## 6. License & Acknowledgements

Released under the **MIT License** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). We gratefully acknowledge the following open-source projects, authors, model releases, and research works that `sparking` builds upon, adapts ideas from, or references:

- **[`blaesus/dsgx10`](https://github.com/blaesus/dsgx10)** (Andy Shu, MIT) and **[`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)** (Patrick Moorhead, MIT) — foundational switchless 4× DGX Spark (`GB10`) CUDA/RDMA engine and Rust frontend architecture.
- **[`bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark)** (MIT) — ConnectX-7 hardware ASIC Hairpin switchless ring forwarding (`cx7-hairpin`), wide-step 2D certification head (`WIDE_CERT`), and lossless ring/decode optimizations.
- **[`manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4`](https://github.com/manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4)** (MIT), **[`sudoingX/dgx-spark-deepseek-v41`](https://github.com/sudoingX/dgx-spark-deepseek-v41)** (Apache-2.0), and **`christopherowen/ring4`** — speculative drafter acceleration, fused collective communication, multi-source Consensus PLD, paced side-stream L2 prefetch, and switchless 4-node ring microbenchmark inspirations.
- **[`MiniMax-AI/MFlashKV`](https://github.com/MiniMax-AI/MFlashKV)** (MIT) — asynchronous `io_uring` SSD KV Cache tiering and range-restore inspiration.
- **[`jesdga95/basalt`](https://github.com/jesdga95/basalt)** (Basalt Web UI by Jesús Gulfo, MIT), **[`yhirose/cpp-httplib`](https://github.com/yhirose/cpp-httplib)** (MIT), **[`nlohmann/json`](https://github.com/nlohmann/json)** (MIT), **[`vercel/geist-font`](https://github.com/vercel/geist-font)** (SIL OFL 1.1), and the **`tokio` / `axum` / `serde`** Rust ecosystem — web telemetry UI foundation and embedded HTTP/JSON stack.
- **[`deepseek-ai`](https://github.com/deepseek-ai)** (MIT) and **[`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)** — `DeepSeek-V4.1-Flash` model architecture (MLA, MoE, Engram), reference inference/encoding specification, and full-precision checkpoint ecosystem.
- **[`MiaAI-Lab`](https://github.com/MiaAI-Lab) (`sparkDash`)** (Apache-2.0) and **[`badlogic/pi-mono`](https://github.com/badlogic/pi-mono)** (`pi-coding-agent`, MIT) — multi-concurrency Decode / Cold Prefill evaluation task sets and realistic multi-turn Coding Agent workloads, alongside **DFlash / DSpark & DDTree** (block diffusion speculative drafting) and **Sarathi-Serve** (Agrawal et al., *OSDI '24*, chunked prefill & stall-free piggybacking).
