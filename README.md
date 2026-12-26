**English** · [简体中文](README.zh-CN.md)

<a id="agent-deploy"></a>

**Deploy with an agent** · Paste this into an agent with shell access to rank 0 and SSH access to the other three nodes.

```bash
# Deploy sparking v0.4.0 on all four nodes using the guide below. Verify the API and keep keys private.
curl -fsSL --retry 3 https://raw.githubusercontent.com/tu95/sparking/v0.4.0/DEPLOY_AGENT.md
```

[![Four directly connected DGX Spark nodes with v0.4.0 decode throughput and cold-prefill latency by workload](assets/sparking-v0.4.0.jpg)](assets/sparking-v0.4.0.jpg)

# sparking · Switchless inference on 4× DGX Spark

Run **DeepSeek V4.1 Flash 1214** on four nodes connected in a 200G ConnectX-7 ring. The engine preserves the native FP8, MXFP4 and BF16 weights with zero extra weight quantization, zero expert pruning, and strict zero-loss target execution (`CED_MIN_SKIP=0`, `ENABLE_OEA=0`). ConnectX-7 NICs handle switchless forwarding between nodes, reaching **196.0 Gb/s** in ring testing.

[Download v0.4.0](https://github.com/tu95/sparking/releases/tag/v0.4.0) · [Deploy](DEPLOY_AGENT.md) · [User guide](docs/GUIDE.md) · [Release notes](CHANGES.md)

[What's new in v0.4.0](#whats-new) · [Decode throughput](#1-decode-throughput) · [Cold prefill](#2-cold-prefill) · [Agent benchmark](#agent-runs) · [P/D coexistence retention](#pd-retention) · [Hardware efficiency](#hardware-efficiency)

<a id="whats-new"></a>

## Four-node performance (`v0.4.0`)

**Peak decode** · Counting from 1 to 200 reached **1,441.7 tok/s** combined across 16 streams (**+14.1%** over v0.2.1). Python code generation reached **184.4 tok/s** on one stream and **527.6 tok/s** across 16 streams (**+14.3%**, mean TTFT cut by 55% to 354 ms). JSON reached **922.1 tok/s** across 16 streams.

**Cold prefill up to 1M** · With an empty cache (`cached=0`, strict zero-loss prefill), throughput peaked at **19,546.0 tok/s** at 128K (**6.706 s** TTFT, **+13.4%** over v0.2.1) and processed **983,051 tokens in 55.10 s** (**17,842.3 tok/s**, 5.6 seconds faster than v0.2.1).

**What's new in v0.4.0**:
- **Zero-loss `sm_121a` PTX kernels**: Native W73 in-place `16U4_ALIGN16B` MoE (`0` extra VRAM), pipelined W73 decode (`k_moe_up/down/r16/rg`), branchless PTX `FP8H-P2144` split-plane entropy codec (`0` bit errors, `14.8%–15.7%` bandwidth saved on 90 matrices + `cert.h8`), lossless `BF16X` router gate (`22.7%` saved, `0` bit errors), `WS128` TMA prefill, `1214` confidence MLP, dynamic RoCEv2 GID auto-probe, and PCIe Relaxed-Ordering RDMA MR.
- **Highest-tier C++20 security & memory hardening**: Full `-Werror` strict compiler warnings, GCC `-fanalyzer` 0 defects, PIE, Full RELRO, NX stack, Stack Canary, Stack Clash protection, `_FORTIFY_SOURCE=3`, `_GLIBCXX_ASSERTIONS`, automatic variable zero-init, and ARM64 hardware PAC+BTI; verified `480/480` under ASan + UBSan + LSan (`0` leaks) across macOS and Linux ARM64, plus hardened Rust `dsfront` (`57/57`) and Python vision sidecar.
- **Persistent cumulative token totals & upgraded `:8000` console**: Atomic `0600` backend persistence (`telemetry-totals.json`, with log inode/offset anti-double-counting) so total processed tokens survive Web UI restarts, engine restarts, and console upgrades; fixed mobile scrolling & responsive layout; upgraded 4-node cluster visualization with Rank 0–3 color coding, thermal badges, and memory bars while preserving the one-screen `1440×860` desktop layout.

[Test method](docs/GUIDE.md#benchmark-records) · [Decode, prefill and agent data](assets/benchmarks.json) · [Chart data](assets/numbers.json)

<a id="1-decode-throughput"></a>

## 1. Decode throughput

<img src="assets/chart-decode-scaling.png" alt="Aggregate tok/s at 1, 2, 4, 8 and 16 streams for code, JSON, structured output and prose" width="100%">

### Test settings

- In **API & Key**, select **Decode-first** (`mode=decode`). In **Decode Sweep**, choose **Empty** start context and disable **Flush cache before wave**.
- Set the output limit to 256 tokens per stream and temperature to 0 (strict zero-loss target execution, `ENABLE_OEA=0`, `CED_MIN_SKIP=0`).
- Test each concurrency level separately. Take the first complete wave with no external traffic flagged. Decode speed excludes each stream’s first token.

### Aggregate decode throughput (tok/s)

| Workload | 1× | 2× | 4× | 8× | 16× |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Python functions | 184.4 | 216.8 | 227.0 | 382.5 | 527.6 |
| JSON | 174.2 | 210.4 | 275.1 | 578.3 | 922.1 |
| Count from 1 to 200 | 199.4 | 317.4 | 340.3 | 897.6 | 1,441.7 |
| Prose | 99.0 | 142.5 | 184.4 | 271.6 | 384.1 |

### Per-stream throughput (tok/s)

| Workload | 1× | 2× | 4× | 8× | 16× |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Code | 184.4 | 111.6 | 63.3 | 50.2 | 35.9 |
| JSON | 174.2 | 108.0 | 70.7 | 76.2 | 59.7 |
| Counting | 199.4 | 158.7 | 86.0 | 112.2 | 90.1 |
| Prose | 99.0 | 74.2 | 47.2 | 36.2 | 25.5 |

### Mean time to first token (ms)

| Workload | 1× | 2× | 4× | 8× | 16× |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Code | 161.2 | 182.2 | 231.8 | 281.2 | 354.0 |
| JSON | 177.8 | 185.1 | 208.4 | 246.4 | 308.4 |
| Counting | 153.5 | 344.4 | 171.2 | 194.5 | 246.1 |
| Prose | 160.4 | 172.2 | 187.0 | 213.1 | 275.5 |

### Average active streams

| Workload | 1× | 2× | 4× | 8× | 16× |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Code | 1.0 | 1.9 | 3.6 | 7.6 | 14.7 |
| JSON | 1.0 | 1.9 | 3.9 | 7.6 | 15.4 |
| Counting | 1.0 | 2.0 | 4.0 | 8.0 | 16.0 |
| Prose | 1.0 | 1.9 | 3.9 | 7.5 | 15.1 |

Streams can start and finish at different times, which reduces average concurrency below the wave size. Full per-wave measurements live in [assets/benchmarks.json](assets/benchmarks.json) and version history in [CHANGES.md](CHANGES.md).

<a id="2-cold-prefill"></a>

## 2. Cold prefill

The v0.4.0 run peaked at **19,546.0 tok/s at 128K** (`6.706 s`) and processed **983,051 tokens in 55.10 s** (`17,842.3 tok/s`) at the 960K preset with zero cached tokens and strict zero-loss prefill (`CED_MIN_SKIP=0`).

<img src="assets/chart-prefill-1m.png" alt="Cold prefill rate and TTFT at nine prompt sizes" width="100%">

| Preset | Input tokens | TTFT (s) | tok/s |
| :--- | ---: | ---: | ---: |
| 4K | 4,108 | 0.320 | 12,846.7 |
| 8K | 8,204 | 0.514 | 15,952.3 |
| 16K | 16,396 | 0.922 | 17,779.8 |
| 32K | 32,780 | 1.721 | 19,043.6 |
| 64K | 65,548 | 3.358 | 19,522.5 |
| 128K | 131,083 | 6.706 | 19,546.0 |
| 256K | 262,155 | 13.61 | 19,259.4 |
| 512K | 524,299 | 28.00 | 18,724.9 |
| 960K | 983,051 | 55.10 | 17,842.3 |

Each point starts with an empty prefix cache (`cached=0`). Throughput uses unrounded TTFT. Run this test on an idle cluster because it flushes the shared cache.

<a id="agent-runs"></a>

## 3. Four-turn coding agent benchmark

**With 16 concurrent `/v1/messages` agents (`auto` policy), the cluster completed 64 requests in 48.706 s with 100% tool-wait overlap, 6,233.5 tok/s combined prompt+generation throughput, and 761.5 ms median follow-up TTFT** (178.1 ms at 1 agent, 535.5 ms at 8 agents).

[The benchmark](tools/bench_pi_agent.py) sends real HTTP requests to `:8000` and simulates local tool calls (60–350 ms waits) starting from ~2,400 tokens of coding context with thinking disabled. Output throughput divides generated tokens by total wall time including tool waits. Measurements below ran with all 16×1M static slots plus the vision sidecar resident on rank 0 (spilling parked sessions to NVMe); systems with `>= 4 GiB` RAM hot session store achieve higher warm prefix reuse.

<img src="assets/chart-claude-pd.png" alt="First-turn and follow-up latency alongside agent output throughput" width="100%">

Messages uses `/v1/messages` and Chat uses `/v1/chat/completions`. Latency columns show time to first token in milliseconds.

| API | Policy | Agents | Time (s) | Output tok/s | Combined P+D tok/s | First P50 | Follow-up P50 / P95 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Messages | auto | 1 | 8.908 | 95.86 | 2,327.1 | 419.9 | 178.1 / 262.7 |
| Messages | auto | 8 | 29.415 | 148.22 | 4,880.8 | 2,009.7 | 535.5 / 1,445.0 |
| Messages | auto | 16 | 48.706 | 156.82 | 6,233.5 | 4,473.4 | 761.5 / 2,527.6 |
| Chat | decode | 1 | 9.120 | 93.64 | 1,065.6 | 415.8 | 180.7 / 437.0 |
| Chat | decode | 8 | 34.073 | 126.02 | 3,057.2 | 2,007.2 | 1,157.6 / 1,865.3 |
| Chat | decode | 16 | 59.468 | 127.68 | 3,758.3 | 4,463.0 | 4,805.7 / 7,207.8 |
| Chat | prefill | 16 | 57.955 | 134.02 | 4,517.2 | 4,466.7 | 1,727.2 / 2,925.1 |

Reproduce the 1-, 8- and 16-agent Messages runs (select **Auto** in the console first):

```bash
python3 tools/bench_pi_agent.py --url http://127.0.0.1:8000 --key-file "$HOME/dsgb10/api-key" \
  --protocol anthropic --concurrency 1,8,16 --turns 4 --ctx-tokens 2400 \
  --thinking off --out-json messages-auto.json
```

<a id="pd-retention"></a>

## 4. P/D coexistence retention

Measures colocated Prefill/Decode mutual interference with zero prefix-cache reuse (`cached=0`) while all background decode streams stay active across the entire Prefill shock window (`mode=auto`, `pf_yield_chunk=8192`, `pf_yield_steps=1`). `D-Retention` and `P-Retention` divide mixed-window throughput by isolated pure baselines (`c=4: 170.1 tok/s`, `c=8: 224.7 tok/s`; pure cold prefill `5.3K: 11,805`, `21.7K: 17,191`, `87.5K: 18,432 tok/s`), and `D + P` measures effective cluster efficiency during overlap (100% = zero switching overhead):

| Background Decode | Cold Prefill Shock (`cached=0`) | D-Retention | P-Retention | `D + P` Efficiency | Shock TTFT (ms) | ITL P95 / Max Stall (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 4 streams (`170.1` pure) | 5.3K × 3 (`5,297` tok) | 15.4% (`26.2`) | 78.5% (`9,264`) | **93.9%** | 571.8 | 551.6 / 551.8 |
| 4 streams (`170.1` pure) | 21.7K × 2 (`21,682` tok) | 16.6% (`28.2`) | 72.6% (`12,483`) | **89.2%** | 1,735.9 | 574.9 / 576.9 |
| 4 streams (`170.1` pure) | 87.5K × 1 (`87,501` tok) | 12.5% (`21.3`) | 74.7% (`13,774`) | **87.2%** | 6,353.7 | 531.1 / 575.9 |
| 8 streams (`224.7` pure) | 5.3K × 3 (`5,297` tok) | 22.4% (`50.3`) | 74.4% (`8,786`) | **96.8%** | 603.5 | 598.8 / 599.6 |
| 8 streams (`224.7` pure) | 21.7K × 2 (`21,682` tok) | 21.2% (`47.6`) | 69.1% (`11,872`) | **90.3%** | 1,826.2 | 615.6 / 616.3 |
| 8 streams (`224.7` pure) | 87.5K × 1 (`87,501` tok) | 17.6% (`39.6`) | 71.0% (`13,092`) | **88.7%** | 6,660.3 | 540.0 / 605.8 |

Reproduce with [`tools/bench_pd_retention.py`](tools/bench_pd_retention.py):

```bash
python3 tools/bench_pd_retention.py --tag sparking --url http://127.0.0.1:8000 \
  --key-file "$HOME/dsgb10/api-key" --out pd-retention.json
```

<a id="hardware-efficiency"></a>

## 5. Hardware efficiency & accuracy reference

Each hardware metric below compares against its own physical limit:

1. **Cold prefill · up to 19,546.0 tok/s** (`128K` cold, `17,842.3 tok/s` at `960K`), with zero lossy CED skipping (`CED_MIN_SKIP=0`).
2. **Per-node effective memory bandwidth · up to 314 GB/s** on branchless PTX `FP8H-P2144` GEMV (`wqb+ix 314 / cert.h8 307 / wob 289 / gate BF16X 280.5 eff GB/s`, `0` bit errors).
3. **Switchless 200G ConnectX-7 ring · 98.0% line rate** (`196.0 Gb/s` on a `200 Gb/s` link, `2.30 µs` hardware ASIC hairpin forwarding, `0` RoCE errors/drops/CNPs across 16 ports).
4. **Sequential NVMe KV cache pool · 14.84 GB/s read, 13.08 GB/s write per drive** (`io_uring` zero-copy `READ_FIXED`/`WRITE_FIXED` on PCIe 5.0 ×4 NVMe, `512 GiB` cluster pool).

### Accuracy vs. the official DeepSeek API

On 2026-12-21, we ran the same 694 prompts once each on sparking (strict full-precision target execution, temperature 0, thinking disabled) and the [official DeepSeek API](https://api-docs.deepseek.com/quick_start/pricing/) (`deepseek-flash`):

| Test | sparking | DeepSeek API |
| :--- | ---: | ---: |
| HumanEval | 157/164 (95.73%) | 156/164 (95.12%) |
| MATH-500 | 476/500 (95.20%) | 478/500 (95.60%) |
| Sentence retrieval at 32K and 128K | 30/30 | 30/30 |

In v0.4.0, all entropy-coded weights (`FP8H` & `BF16X`) verified `0` bit errors at startup, `DSGB10_CERT_CHECK=1` verified `0/1,790` row mismatches, and `976K` (~1M) needle-in-a-haystack retrieval passed verbatim.

<a id="how-to-use"></a>

## Get started

The default configuration pre-allocates **16 × 1M** full-context slots (`14.00 GiB/node`, `16.78M` aggregate active tokens) and reserves **128 GiB** of local NVMe per node (`512 GiB` cluster-wide) for persistent KV cache. The engine also supports mixed large+small slot pools (`--big-slots B --slots N`, up to `224` slots / `256` units) for higher concurrency with lower RAM usage.

After [deploying with an agent](#agent-deploy), open `http://<rank0-ip>:8000/` for 4-node GPU monitoring, live API key & P/D policy controls, Request Inspector, and built-in benchmarks. Cumulative token counters persist automatically to `telemetry-totals.json`. Get the model ID from `/v1/models` and [configure your client](docs/GUIDE.md#4-coding-agent--sdk-integration-guide):

- **Claude Code**: `/v1/messages`
- **Codex CLI**: `/v1/responses`
- **OpenAI Chat / Completions clients**: `/v1/chat/completions`, `/v1/completions`

<a id="6-license--acknowledgements"></a>

## License & Acknowledgements

[MIT](LICENSE) · [Third-party notices](NOTICE) · Thanks to everyone whose work made sparking possible:

- **Engine** · [dsgx10 (Andy Shu)](https://github.com/blaesus/dsgx10) · [pico-dgx-ds4 (Patrick Moorhead)](https://github.com/Picom-code/pico-dgx-ds4)
- **Networking & verification** · [Bonelli Systems](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark) · christopherowen/ring4
- **Kernels & caching** · [manateelazycat](https://github.com/manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4) · [sudoingX](https://github.com/sudoingX/dgx-spark-deepseek-v41) · [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)
- **Models** · [deepseek-ai](https://github.com/deepseek-ai) · [Blackfrost Research](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)
- **Console** · [Basalt (Jesús Gulfo)](https://github.com/jesdga95/basalt) · [Geist](https://github.com/vercel/geist-font)
- **Server** · [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) · [nlohmann/json](https://github.com/nlohmann/json) · Tokio · Axum · Serde
- **Workloads** · [MiaAI-Lab / sparkDash](https://github.com/MiaAI-Lab) · [badlogic/pi-mono](https://github.com/badlogic/pi-mono)
- **Research** · DFlash · DSpark · DDTree · Sarathi-Serve (Agrawal et al., OSDI 2024)
