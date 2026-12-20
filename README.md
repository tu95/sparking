**English** · [简体中文](README.zh-CN.md)

<img src="assets/banner.png" alt="sparking · DeepSeek V4.1 Flash on four DGX Spark nodes" width="100%">

# sparking

Run **DeepSeek V4.1 Flash 1214** on four DGX Spark nodes linked in a switchless 200G ring.

- Native FP8, MXFP4 and BF16 weights. No extra quantization or expert pruning.
- 16 slots of up to 1M tokens each, with 512 GiB of NVMe KV cache.
- One port for Claude Code, Codex CLI, OpenAI clients and the benchmark console.

[Deploy](DEPLOY_AGENT.md) · [User guide](docs/GUIDE.md) · [v0.2.1](https://github.com/tu95/sparking/releases/tag/v0.2.1) · [Benchmark data](assets/benchmarks.json)

## 1. Decode throughput

On **20 Dec 2026**, the v0.2.1 console measured **461.5 tok/s** across 16 Python streams. Counting is a separate, highly repetitive task.

<img src="assets/chart-decode-peak.png" alt="Throughput and average active streams for five workloads" width="100%">

<img src="assets/chart-decode-scaling.png" alt="Aggregate decode rate from 1 to 16 streams" width="100%">

<details>
<summary>Show 25 measurements and test settings</summary>

Choose **Normal Max-Speed** under **API & Key**. In **Decode Sweep**, set start context to **Empty** and uncheck **Flush cache before wave**. Test one level at a time.

- Code, Structured (counting), JSON and Prose use 256 tokens, temperature 0 and thinking off.
- Reasoning uses Prose with 400 tokens, temperature 1 and thinking high.

Each row shows the first complete run with no external traffic flagged. The rates exclude the first token per stream. TTFT is the mean time to first token.

**Python**

| Streams | Total tok/s | Per stream | Avg. active | TTFT (ms) |
| :--- | ---: | ---: | ---: | ---: |
| 1 | 200.6 | 200.6 | 1.0 | 139.6 |
| 2 | 229.2 | 123.4 | 1.9 | 201.8 |
| 4 | 324.9 | 85.6 | 3.8 | 428.4 |
| 8 | 437.2 | 58.0 | 7.5 | 584.6 |
| 16 | 461.5 | 32.5 | 14.2 | 782.7 |

**Counting**

| Streams | Total tok/s | Per stream | Avg. active | TTFT (ms) |
| :--- | ---: | ---: | ---: | ---: |
| 1 | 206.2 | 206.2 | 1.0 | 125.7 |
| 2 | 307.7 | 160.5 | 1.9 | 174.5 |
| 4 | 532.8 | 134.4 | 4.0 | 280.1 |
| 8 | 882.6 | 111.3 | 7.9 | 346.9 |
| 16 | 1,263.8 | 80.6 | 15.7 | 444.8 |

**JSON**

| Streams | Total tok/s | Per stream | Avg. active | TTFT (ms) |
| :--- | ---: | ---: | ---: | ---: |
| 1 | 167.2 | 167.2 | 1.0 | 151.7 |
| 2 | 212.9 | 111.8 | 1.9 | 224.3 |
| 4 | 384.5 | 99.0 | 3.9 | 424.1 |
| 8 | 583.9 | 75.9 | 7.7 | 507.8 |
| 16 | 901.6 | 58.3 | 15.5 | 655.6 |

**Prose**

| Streams | Total tok/s | Per stream | Avg. active | TTFT (ms) |
| :--- | ---: | ---: | ---: | ---: |
| 1 | 103.4 | 103.4 | 1.0 | 140.2 |
| 2 | 146.4 | 75.5 | 1.9 | 205.3 |
| 4 | 231.6 | 59.7 | 3.9 | 320.9 |
| 8 | 309.5 | 40.1 | 7.7 | 400.8 |
| 16 | 472.6 | 31.2 | 15.1 | 519.3 |

**Reasoning**

| Streams | Total tok/s | Per stream | Avg. active | TTFT (ms) |
| :--- | ---: | ---: | ---: | ---: |
| 1 | 90.4 | 90.4 | 1.0 | 121.9 |
| 2 | 121.1 | 62.6 | 1.9 | 179.1 |
| 4 | 166.9 | 42.9 | 3.9 | 286.6 |
| 8 | 226.9 | 30.4 | 7.5 | 515.9 |
| 16 | 255.5 | 17.6 | 14.6 | 950.5 |

The v0.2.0 peaks of 597.0 tok/s for Python and 1,304.2 tok/s for counting are [historical results](CHANGES.md).

</details>

## 2. Cold prefill

The archived v0.2.1 run processed **983,059 tokens in 60.70 s** at the 960K preset.

<img src="assets/chart-prefill-1m.png" alt="Cold prefill rate and TTFT at nine prompt sizes" width="100%">

<details>
<summary>Show prompt counts, TTFT and rates</summary>

| Preset | Input tokens | TTFT (s) | tok/s |
| :--- | ---: | ---: | ---: |
| 4K | 4,108 | 0.321 | 12,796.5 |
| 8K | 8,204 | 0.530 | 15,484.4 |
| 16K | 16,396 | 1.012 | 16,194.9 |
| 32K | 32,780 | 1.938 | 16,914.2 |
| 64K | 65,548 | 3.811 | 17,198.5 |
| 128K | 131,083 | 7.603 | 17,241.7 |
| 256K | 262,162 | 15.35 | 17,078.9 |
| 512K | 524,304 | 31.52 | 16,634.0 |
| 960K | 983,059 | 60.70 | 16,195.4 |

Each point starts with an empty cache. Throughput uses unrounded TTFT. Run this test on an idle cluster because it clears the shared cache.

</details>

## 3. Multi-turn agents

The v0.2.1 archive covers four simulated turns per agent. With 16 agents on `/v1/messages`, output reached **261.8 tok/s** and median follow-up TTFT was **675 ms**.

<img src="assets/chart-claude-pd.png" alt="First and follow-up turn latency, plus output throughput" width="100%">

<details>
<summary>Show both APIs and scheduling policies</summary>

Messages uses `/v1/messages`. Chat uses `/v1/chat/completions`. We divide generated tokens by elapsed time across four turns, including simulated tool waits. Follow-up TTFT covers turns 2–4.

| API | Policy | Agents | Time (s) | Output tok/s | Follow-up P50 / P95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Messages | auto | 1 | 6.126 | 117.4 | 210.1 / 307.1 |
| Messages | auto | 8 | 22.814 | 207.4 | 578.1 / 1,089.3 |
| Messages | auto | 16 | 38.939 | 261.8 | 675.0 / 1,584.0 |
| Chat | decode | 1 | 6.127 | 117.3 | 212.6 / 308.5 |
| Chat | decode | 8 | 23.352 | 201.3 | 583.9 / 1,323.4 |
| Chat | decode | 16 | 40.035 | 254.6 | 2,542.3 / 5,124.7 |
| Chat | prefill | 16 | 39.189 | 239.5 | 695.5 / 2,107.3 |

The two 16-agent Chat runs generated different totals (10,192 and 9,387 tokens). Compare latency and throughput separately.

</details>

## 4. Get started

1. [Configure the four hosts](DEPLOY_AGENT.md). Reserve 128 GiB per host for the KV cache.
2. Open `http://<rank0-ip>:8000/` for monitoring and benchmarks.
3. [Connect your client](docs/GUIDE.md#4-coding-agent--sdk-integration-guide) using the model ID from `/v1/models`.

Use `/v1/messages` for Claude Code, `/v1/responses` for Codex CLI and `/v1/chat/completions` for Chat clients.

<details>
<summary>Copy a deployment prompt for your agent</summary>

```text
Follow https://raw.githubusercontent.com/tu95/sparking/main/DEPLOY_AGENT.md
to deploy sparking v0.2.1 on four DGX Spark nodes.
Verify the release checksum and 200G ring before startup.
Configure 16 × 1M slots and a 128 GiB NVMe cache per node.
Test the API and report health and endpoints. Keep keys private.
```

</details>

## 5. Hardware and verification

The 200G ring carried **196.0 Gb/s**. Per-node DRAM tests reached **255–270 GB/s** (93.9–99.4% of 271.5 GB/s).

[Reproduce the tests](docs/GUIDE.md#benchmark-records) · [Chart data](assets/numbers.json) · [Release notes](CHANGES.md)

<details>
<summary>Quality checks and other benchmarks</summary>

| Test | Result |
| :--- | ---: |
| Target model | OEA = 0 · RELAX = 0 |
| Four-rank verification | 11,304 checks · 0 mismatches |
| qeval | 71/75 · 0 pass/fail changes |
| 16 distinct prompts, 512-token cap | 429.3 tok/s mean over 3 runs |
| HumanEval (v0.2.0) | 156/164 · 95.12% · 230.1 tok/s |
| MATH-500 L5 (v0.2.0) | 112/134 · 83.58% · 318.9 tok/s |
| NVMe read / write per node | 14.84 / 13.08 GB/s |

These are archived checks. The console measures throughput and latency. Accuracy requires separate grading.

</details>

## 6. License & Acknowledgements

[MIT](LICENSE) · [Third-party notices](NOTICE) · Thanks to everyone whose work made sparking possible.

<details>
<summary>Projects, authors and research</summary>

- **Engine** · [dsgx10 (Andy Shu)](https://github.com/blaesus/dsgx10) · [pico-dgx-ds4 (Patrick Moorhead)](https://github.com/Picom-code/pico-dgx-ds4)
- **Networking & verification** · [Bonelli Systems](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark) · christopherowen/ring4
- **Kernels & caching** · [manateelazycat](https://github.com/manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4) · [sudoingX](https://github.com/sudoingX/dgx-spark-deepseek-v41) · [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)
- **Models** · [deepseek-ai](https://github.com/deepseek-ai) · [Blackfrost Research](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)
- **Console** · [Basalt (Jesús Gulfo)](https://github.com/jesdga95/basalt) · [Geist](https://github.com/vercel/geist-font)
- **Server** · [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) · [nlohmann/json](https://github.com/nlohmann/json) · Tokio · Axum · Serde
- **Workloads** · [MiaAI-Lab / sparkDash](https://github.com/MiaAI-Lab) · [badlogic/pi-mono](https://github.com/badlogic/pi-mono)
- **Research** · DFlash · DSpark · DDTree · Sarathi-Serve (Agrawal et al., OSDI 2024)

</details>
