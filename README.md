**English** · [简体中文](README.zh-CN.md)

<a id="agent-deploy"></a>

**Deploy with an agent** · Paste this into an agent with shell access to rank 0 and SSH access to the other three nodes.

```bash
# Deploy sparking v0.2.1 on all four nodes using the guide below. Verify the API and keep keys private.
curl -fsSL --retry 3 https://raw.githubusercontent.com/tu95/sparking/c353d5f112c0f9343c445007932a35f9a8cb15ab/DEPLOY_AGENT.md
```

<img src="assets/banner.png" alt="sparking · DeepSeek V4.1 Flash on four DGX Spark nodes" width="100%">

# sparking · Switchless inference on 4× DGX Spark

**DeepSeek V4.1 Flash 1214** runs on a direct 200G ring with no network switch.

- **ConnectX-7 Hairpin** forwards two-hop traffic on the NIC, freeing the relay CPU.
- **DSpark** drafts several tokens for the target model to verify in one pass.
- **Mixed batching** fits short inputs into ongoing decode steps to reduce pauses.

Native FP8, MXFP4 and BF16 weights. No extra target quantization or expert pruning.

[Deploy](DEPLOY_AGENT.md) · [User guide](docs/GUIDE.md) · [v0.2.1](https://github.com/tu95/sparking/releases/tag/v0.2.1) · [Benchmark data](assets/benchmarks.json)

## Accuracy vs. the official DeepSeek API

On 2026-12-21, we ran the same 694 prompts once each on sparking v0.2.1 (CED, wide batching and DSpark enabled) and the [official DeepSeek API](https://api-docs.deepseek.com/quick_start/pricing/) (`deepseek-flash`). Both used temperature 0 with thinking disabled.

| Test | sparking v0.2.1 | DeepSeek API |
| :--- | ---: | ---: |
| HumanEval | 157/164 (95.73%) | 156/164 (95.12%) |
| MATH-500 | 476/500 (95.20%) | 478/500 (95.60%) |
| Sentence retrieval at 32K and 128K | 30/30 | 30/30 |

The same equivalence check added three correct math answers on each side. All 30 retrieved sentences matched verbatim. The retrieval test did not assess multi-step reasoning over long documents.

## 1. Decode throughput

<img src="assets/chart-decode-scaling.png" alt="Aggregate tok/s at 1, 2, 4, 8 and 16 streams for code, JSON, structured output and prose" width="100%">

### Test settings

- In **API & Key**, select **Normal Max-Speed**. In **Decode Sweep**, choose **Empty** and disable **Flush cache before wave**.
- Set the output limit to 256 tokens per stream and temperature to 0.
- Test each level separately. Take the first complete run with no external traffic flagged. Decode excludes each stream’s first token.

### Per-stream throughput (tok/s)

| Workload | 1× | 2× | 4× | 8× | 16× |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Code | 200.6 | 123.4 | 85.6 | 58.0 | 32.5 |
| JSON | 167.2 | 111.8 | 99.0 | 75.9 | 58.3 |
| Structured | 206.2 | 160.5 | 134.4 | 111.3 | 80.6 |
| Prose | 103.4 | 75.5 | 59.7 | 40.1 | 31.2 |

### Mean time to first token (ms)

| Workload | 1× | 2× | 4× | 8× | 16× |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Code | 139.6 | 201.8 | 428.4 | 584.6 | 782.7 |
| JSON | 151.7 | 224.3 | 424.1 | 507.8 | 655.6 |
| Structured | 125.7 | 174.5 | 280.1 | 346.9 | 444.8 |
| Prose | 140.2 | 205.3 | 320.9 | 400.8 | 519.3 |

### Average active streams

| Workload | 1× | 2× | 4× | 8× | 16× |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Code | 1.0 | 1.9 | 3.8 | 7.5 | 14.2 |
| JSON | 1.0 | 1.9 | 3.9 | 7.7 | 15.5 |
| Structured | 1.0 | 1.9 | 4.0 | 7.9 | 15.7 |
| Prose | 1.0 | 1.9 | 3.9 | 7.7 | 15.1 |

Streams can start and finish at different times. This reduces average concurrency. See [the measurements](assets/benchmarks.json) and [historical peaks](CHANGES.md).

## 2. Cold prefill

The archived v0.2.1 run processed **983,059 tokens in 60.70 s** at the 960K preset.

<img src="assets/chart-prefill-1m.png" alt="Cold prefill rate and TTFT at nine prompt sizes" width="100%">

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

## 3. Multi-turn agents

In the v0.2.1 simulation, 16 agents generated **261.8 tok/s** with a median follow-up TTFT of **675 ms** on `/v1/messages`.

<img src="assets/chart-claude-pd.png" alt="First and follow-up turn latency, plus output throughput" width="100%">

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

## 4. Get started

1. [Configure 16 × 1M slots](DEPLOY_AGENT.md) and reserve 128 GiB per node for the 512 GiB KV cache.
2. Open `http://<rank0-ip>:8000/` for monitoring and benchmarks.
3. [Connect your client](docs/GUIDE.md#4-coding-agent--sdk-integration-guide) using the model ID from `/v1/models`.

Use `/v1/messages` for Claude Code, `/v1/responses` for Codex CLI and `/v1/chat/completions` for Chat clients.

[Agent deployment command](#agent-deploy) · [Full deployment guide](DEPLOY_AGENT.md)

## 5. Hardware and verification

The 200G ring carried **196.0 Gb/s**. Per-node DRAM tests reached **255–270 GB/s** (93.9–99.4% of 271.5 GB/s).

[Reproduce the tests](docs/GUIDE.md#benchmark-records) · [Chart data](assets/numbers.json) · [Release notes](CHANGES.md)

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

## 6. License & Acknowledgements

[MIT](LICENSE) · [Third-party notices](NOTICE) · Thanks to everyone whose work made sparking possible.

- **Engine** · [dsgx10 (Andy Shu)](https://github.com/blaesus/dsgx10) · [pico-dgx-ds4 (Patrick Moorhead)](https://github.com/Picom-code/pico-dgx-ds4)
- **Networking & verification** · [Bonelli Systems](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark) · christopherowen/ring4
- **Kernels & caching** · [manateelazycat](https://github.com/manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4) · [sudoingX](https://github.com/sudoingX/dgx-spark-deepseek-v41) · [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)
- **Models** · [deepseek-ai](https://github.com/deepseek-ai) · [Blackfrost Research](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)
- **Console** · [Basalt (Jesús Gulfo)](https://github.com/jesdga95/basalt) · [Geist](https://github.com/vercel/geist-font)
- **Server** · [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) · [nlohmann/json](https://github.com/nlohmann/json) · Tokio · Axum · Serde
- **Workloads** · [MiaAI-Lab / sparkDash](https://github.com/MiaAI-Lab) · [badlogic/pi-mono](https://github.com/badlogic/pi-mono)
- **Research** · DFlash · DSpark · DDTree · Sarathi-Serve (Agrawal et al., OSDI 2024)
