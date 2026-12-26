**English** · [简体中文](README.zh-CN.md)

<a id="agent-deploy"></a>

```bash
# Deploy sparking v0.4.1 on four DGX Spark nodes (verify API, keep keys private):
curl -fsSL --retry 3 https://raw.githubusercontent.com/tu95/sparking/v0.4.1/DEPLOY_AGENT.md
```

[![Four directly connected DGX Spark nodes running sparking](assets/sparking-v0.4.0.jpg)](assets/sparking-v0.4.0.jpg)

# sparking

Zero-loss switchless inference engine for **DeepSeek-V4.1-Flash-1214** on **4× NVIDIA DGX Spark (`GB10`, `sm_121a`)** connected via a 200G ConnectX-7 ring.

[Download v0.4.1](https://github.com/tu95/sparking/releases/tag/v0.4.1) · [Deploy](DEPLOY_AGENT.md) · [User Guide](docs/GUIDE.md) · [Changelog](CHANGES.md)

## Core Technology & Principles

- **Strict Zero-Loss Precision**: Preserves native `MXFP4` routed experts, `MXFP8` dense weights/activations, `BF16/FP32` core layers, and native `FP8/FP4` KV cache — zero extra quantization, zero expert pruning, zero lossy skipping (`ENABLE_OEA=0`, `CED_MIN_SKIP=0`, `8/8 T=0 BIT-EXACT`).
- **Native `sm_121a` PTX Kernels (`FULL-LTO`, CUDA 13.5)**: In-place W73 `16U4_ALIGN16B` MoE (`16 MiB` hardware persisting L2 `PersistFast` from `M >= 2048`), branchless PTX `FP8H-P2144` lossless split-plane entropy codec (`0` bit errors, up to `314 eff GB/s`), lossless `BF16X` router gate (`280.5 eff GB/s`), `WS128` TMA prefill, `short_router 16×16`, and `pre2` dual-weight register preload.
- **Speculative & Mixed P/D Engine**: DSpark 3-layer MTP + `1214` confidence MLP + Wide Certified Head + batch-isolated `CopySam`, switchless 200G ConnectX-7 hardware ASIC hairpin ring (`196.0 Gb/s`, `2.30 µs`), `io_uring` zero-copy NVMe KV pool (`512 GiB` cluster), and OpenSSF-hardened C++20 `:8000` console & multi-protocol gateway (`481/481` ASan/UBSan).

---

<a id="1-decode-throughput"></a>

## 1. Decode Throughput (`16×1M`, `256 tok`, `T=0`)

<img src="assets/chart-decode-scaling.png" alt="Aggregate tok/s at 1, 2, 4, 8 and 16 streams" width="100%">

| Workload | 1× | 2× | 4× | 8× | 16× |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Python functions** *(agg / per-str)* | 184.4 / 184.4 | 216.8 / 111.6 | 227.0 / 63.3 | 382.5 / 50.2 | **527.6** / 35.9 |
| **JSON** *(agg / per-str)* | 174.2 / 174.2 | 210.4 / 108.0 | 275.1 / 70.7 | 578.3 / 76.2 | **922.1** / 59.7 |
| **Count 1–200** *(agg / per-str)* | 199.4 / 199.4 | 317.4 / 158.7 | 340.3 / 86.0 | 897.6 / 112.2 | **1,441.7** / 90.1 |
| **Prose** *(agg / per-str)* | 99.0 / 99.0 | 142.5 / 74.2 | 184.4 / 47.2 | 271.6 / 36.2 | **384.1** / 25.5 |

*Distinct mixed prompts (`T=0`, `mode=auto`, `v0.4.1`): `1×` `140.7 tok/s` (`146.6 ms` TTFT) · `4×` `168.6 tok/s` (`215.9 ms` TTFT) · `8×` **`235.7 tok/s`** (`237 ms` TTFT). Full per-wave data in [assets/benchmarks.json](assets/benchmarks.json).*

<a id="2-cold-prefill"></a>

## 2. Cold Prefill (`cached=0`, `CED_MIN_SKIP=0`)

<img src="assets/chart-prefill-1m.png" alt="Cold prefill rate and TTFT from 4K to 960K" width="100%">

| Preset | Input Tokens | TTFT (s) | Throughput (tok/s) |
| :--- | ---: | ---: | ---: |
| 4K | 4,108 | 0.320 | 12,846.7 |
| 8K | 8,204 | 0.514 | 15,952.3 |
| 16K | 16,396 | 0.922 | 17,779.8 |
| 32K | 32,780 | 1.721 | 19,043.6 |
| 64K | 65,548 | 3.358 | 19,522.5 |
| **128K** | 131,083 | **6.706** | **19,546.0** |
| 256K | 262,155 | 13.61 | 19,259.4 |
| 512K | 524,299 | 28.00 | 18,724.9 |
| **960K** | **983,051** | **55.10** | **17,842.3** |

<a id="agent-runs"></a>

## 3. Four-Turn Coding Agent (`/v1/messages`, `mode=auto`)

Real HTTP multi-turn coding agent sessions with simulated local tool waits (`60–350 ms`, `~2,400` tok initial context, thinking off, [`tools/bench_pi_agent.py`](tools/bench_pi_agent.py)):

| Agents | Wall Time (s) | Output tok/s *(Steady)* | Combined P+D tok/s | Cold TTFT P95 (ms) | Warm TTFT P50 / P95 (ms) | ITL P95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | 8.97 | 95.2 *(95.2)* | 2,311.1 | 406.8 | 169.5 / 265.5 | 37.2 |
| **4** | 16.73 | **152.8** *(161.1)* | 4,373.2 | **908.8** | **387.2 / 488.2** | **110.5** |
| **8** | **23.45** | **171.3** *(182.3)* | **6,095.0** | **1,594.2** | **494.5 / 956.6** | **410.5** |
| **16** | 48.71 | **156.8** | **6,233.5** | 4,473.4 *(P50)* | 761.5 / 2,527.6 | — |

<a id="pd-retention"></a>

## 4. P/D Coexistence Retention (`mode=auto`, `cached=0`)

Quantifies colocated Prefill/Decode mutual interference with zero prefix reuse (`cached=0`) while all background decode streams stay active across the full shock window (`D + P = 100%` is the zero-overhead theoretical limit; [`tools/bench_pd_retention.py`](tools/bench_pd_retention.py)):

| Background Decode | Cold Prefill Shock (`cached=0`) | D-Retention | P-Retention | `D + P` Efficiency | Shock TTFT (ms) | ITL P95 / Max Stall (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 4 streams (`170.1` pure) | 5.3K × 3 (`5,297` tok) | 15.4% (`26.2`) | 78.5% (`9,264`) | **93.9%** | 571.8 | 551.6 / 551.8 |
| 4 streams (`170.1` pure) | 21.7K × 2 (`21,682` tok) | 16.6% (`28.2`) | 72.6% (`12,483`) | **89.2%** | 1,735.9 | 574.9 / 576.9 |
| 4 streams (`170.1` pure) | 87.5K × 1 (`87,501` tok) | 12.5% (`21.3`) | 74.7% (`13,774`) | **87.2%** | 6,353.7 | 531.1 / 575.9 |
| 8 streams (`224.7` pure) | 5.3K × 3 (`5,297` tok) | 22.4% (`50.3`) | 74.4% (`8,786`) | **96.8%** | 603.5 | 598.8 / 599.6 |
| 8 streams (`224.7` pure) | 21.7K × 2 (`21,682` tok) | 21.2% (`47.6`) | 69.1% (`11,872`) | **90.3%** | 1,826.2 | 615.6 / 616.3 |
| 8 streams (`224.7` pure) | 87.5K × 1 (`87,501` tok) | 17.6% (`39.6`) | 71.0% (`13,092`) | **88.7%** | 6,660.3 | 540.0 / 605.8 |

<a id="hardware-efficiency"></a>

## 5. Hardware Efficiency & Accuracy

| Metric | Measured Result |
| :--- | :--- |
| Effective DRAM bandwidth (`FP8H-P2144` / `BF16X`) | **314 GB/s** (`wqb+ix 314`, `cert.h8 307`, `wob 289`, `gate 280.5`, `0` bit errors) |
| 200G ConnectX-7 switchless ring | **196.0 Gb/s** (`98.0%` line rate, `2.30 µs` ASIC hairpin, `0` drops/CNPs) |
| Local PCIe 5.0 ×4 NVMe KV pool (`io_uring`) | **14.84 GB/s** read, **13.08 GB/s** write per drive (`512 GiB` cluster) |
| Accuracy vs. [official DeepSeek API](https://api-docs.deepseek.com/quick_start/pricing/) (`T=0`) | HumanEval **157/164 (95.73%)** vs 156/164 · MATH-500 **476/500 (95.20%)** vs 478/500 · 32K/128K retrieval **30/30** · 976K needle PASS · `8/8 T=0 BIT-EXACT` |

<a id="how-to-use"></a>

## Quick Start & Reproducing Benchmarks

Default profile pre-allocates **`16 × 1M`** full-context slots (`14.00 GiB/node`) and **`128 GiB/node`** local NVMe KV cache (`512 GiB` cluster). Follow [DEPLOY_AGENT.md](DEPLOY_AGENT.md) to start, then open `http://<rank0-ip>:8000/` (endpoints: `/v1/messages`, `/v1/responses`, `/v1/chat/completions`, `/v1/completions`).

```bash
# Four-turn coding agent benchmark
python3 tools/bench_pi_agent.py --url http://127.0.0.1:8000 --key-file "$HOME/dsgb10/api-key" \
  --protocol anthropic --concurrency 1,4,8,16 --turns 4 --ctx-tokens 2400 --thinking off --out-json agent.json

# P/D coexistence retention benchmark
python3 tools/bench_pd_retention.py --tag sparking --url http://127.0.0.1:8000 \
  --key-file "$HOME/dsgb10/api-key" --out pd-retention.json
```

<a id="6-license--acknowledgements"></a>

## License & Acknowledgements

[MIT License](LICENSE) · [Third-Party Notices](NOTICE) · Full attribution URLs:

- **Engine**: [dsgx10 (Andy Shu)](https://github.com/blaesus/dsgx10) (`https://github.com/blaesus/dsgx10`) · [pico-dgx-ds4 (Patrick Moorhead)](https://github.com/Picom-code/pico-dgx-ds4) (`https://github.com/Picom-code/pico-dgx-ds4`)
- **Networking & Verification**: [Bonelli Systems](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark) (`https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark`) · [christopherowen/ring4](https://github.com/christopherowen/ring4) (`https://github.com/christopherowen/ring4`)
- **Kernels & Caching**: [manateelazycat](https://github.com/manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4) (`https://github.com/manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4`) · [sudoingX](https://github.com/sudoingX/dgx-spark-deepseek-v41) (`https://github.com/sudoingX/dgx-spark-deepseek-v41`) · [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) (`https://github.com/MiniMax-AI/MFlashKV`)
- **Models**: [deepseek-ai](https://github.com/deepseek-ai) (`https://github.com/deepseek-ai`) · [Blackfrost Research](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) (`https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`)
- **Console & Fonts**: [Basalt (Jesús Gulfo)](https://github.com/jesdga95/basalt) (`https://github.com/jesdga95/basalt`) · [Geist](https://github.com/vercel/geist-font) (`https://github.com/vercel/geist-font`)
- **Server & Libraries**: [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) (`https://github.com/yhirose/cpp-httplib`) · [nlohmann/json](https://github.com/nlohmann/json) (`https://github.com/nlohmann/json`) · [Tokio](https://github.com/tokio-rs/tokio) (`https://github.com/tokio-rs/tokio`) · [Axum](https://github.com/tokio-rs/axum) (`https://github.com/tokio-rs/axum`) · [Serde](https://github.com/serde-rs/serde) (`https://github.com/serde-rs/serde`)
- **Workloads & Research**: [MiaAI-Lab](https://github.com/MiaAI-Lab) (`https://github.com/MiaAI-Lab`) · [badlogic/pi-mono](https://github.com/badlogic/pi-mono) (`https://github.com/badlogic/pi-mono`) · [Sarathi-Serve](https://github.com/microsoft/sarathi-serve) (`https://github.com/microsoft/sarathi-serve`)
