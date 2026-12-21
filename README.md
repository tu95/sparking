**English** · [简体中文](README.zh-CN.md)

**GLP-40 source build** · [Request the file and start both models](#glp40). The deployment command below installs Base only.

<a id="agent-deploy"></a>

**Deploy with an agent** · Paste this into an agent with shell access to rank 0 and SSH access to the other three nodes.

```bash
# Deploy sparking v0.2.1 on all four nodes using the guide below. Verify the API and keep keys private.
curl -fsSL --retry 3 https://raw.githubusercontent.com/tu95/sparking/c353d5f112c0f9343c445007932a35f9a8cb15ab/DEPLOY_AGENT.md
```

[![Four directly connected DGX Spark nodes with v0.2.1 decode throughput and cold-prefill latency by workload](assets/sparking-v0.2.1.jpg)](assets/sparking-v0.2.1.jpg)

# sparking · Switchless inference on 4× DGX Spark

Run **DeepSeek V4.1 Flash 1214** on four nodes connected in a 200G ring. The engine keeps the original FP8, MXFP4 and BF16 weights without further weight quantization or expert pruning. ConnectX-7 NICs handle forwarding between nodes. The ring reached **196.0 Gb/s** in testing.

[Download v0.2.1](https://github.com/tu95/sparking/releases/tag/v0.2.1) · [Deploy](DEPLOY_AGENT.md) · [User guide](docs/GUIDE.md) · [Release notes](CHANGES.md)

[Hardware efficiency](#hardware-efficiency) · [Agent benchmark](#agent-runs) · [GLP source and usage](#glp40)

## Four-node performance

**Code generation** · Python reached **200.6 tok/s** on one stream and **461.5 tok/s** across 16 streams. The **1,263.8 tok/s** peak in the chart is the combined throughput of 16 streams counting from 1 to 200.

**Long prompts** · With an empty cache, time to first token was **7.60 s** at 128K and **60.70 s** at 960K (983,059 input tokens).

**Multi-turn agents** · In a four-turn simulation, 16 concurrent agents using `/v1/messages` generated **261.8 tok/s** combined, including simulated tool waits. Median time to first token was **675 ms** across turns 2–4.

[Test method](docs/GUIDE.md#benchmark-records) · [Decode and agent data](assets/benchmarks.json) · [Prefill data](assets/numbers.json)

<a id="hardware-efficiency"></a>

### Hardware performance relative to reference limits

These [v0.2.0 results](CHANGES.md) come from [separate hardware benchmarks](https://github.com/tu95/sparking/blob/edcb9f9f9abed18141515e5d8a95896d32138529/README.md). Each percentage uses its own reference, so they cannot be combined into a cluster utilization figure.

1. **Cold prefill · 95.0%–98.3%** of the estimated Tensor Core throughput ceiling for four GB10s at each input length. With zero cached tokens, throughput reached 18,453.8 tok/s at 4K (98.3%) and 16,203.5 tok/s at 1M (96.4%).
2. **Single-step decode · 96.3%**. With speculation disabled, the four nodes took 16.05 ms per step (62.3 tok/s). The estimated minimum for memory access and communication was 15.45 ms, giving 15.45 ÷ 16.05.
3. **Per-node memory bandwidth · 93.9%–99.4%**. Streaming kernels delivered 255–270 GB/s against a 271.5 GB/s reference.
4. **Ring bandwidth · 98.0%**. ConnectX-7 RDMA reached 196.0 Gb/s on a 200 Gb/s link.
5. **Sequential NVMe throughput per drive · 102.3% read, 100.6% write**. Reads reached 14.84 GB/s and writes reached 13.08 GB/s. The percentages compare these results with the drive’s rated speeds of 14.5 and 13.0 GB/s. A result above 100% exceeds the rated speed.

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

### Aggregate decode throughput (tok/s)

| Workload | 1× | 2× | 4× | 8× | 16× |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Python functions | 200.6 | 229.2 | 324.9 | 437.2 | 461.5 |
| JSON | 167.2 | 212.9 | 384.5 | 583.9 | 901.6 |
| Count from 1 to 200 | 206.2 | 307.7 | 532.8 | 882.6 | 1,263.8 |
| Prose | 103.4 | 146.4 | 231.6 | 309.5 | 472.6 |

A separate run with **16 distinct prompts** capped each response at 512 tokens and included time to first token. Three runs reached 433.8, 426.8 and 427.2 tok/s, averaging **429.3 tok/s**.

### Per-stream throughput (tok/s)

| Workload | 1× | 2× | 4× | 8× | 16× |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Code | 200.6 | 123.4 | 85.6 | 58.0 | 32.5 |
| JSON | 167.2 | 111.8 | 99.0 | 75.9 | 58.3 |
| Counting | 206.2 | 160.5 | 134.4 | 111.3 | 80.6 |
| Prose | 103.4 | 75.5 | 59.7 | 40.1 | 31.2 |

### Mean time to first token (ms)

| Workload | 1× | 2× | 4× | 8× | 16× |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Code | 139.6 | 201.8 | 428.4 | 584.6 | 782.7 |
| JSON | 151.7 | 224.3 | 424.1 | 507.8 | 655.6 |
| Counting | 125.7 | 174.5 | 280.1 | 346.9 | 444.8 |
| Prose | 140.2 | 205.3 | 320.9 | 400.8 | 519.3 |

### Average active streams

| Workload | 1× | 2× | 4× | 8× | 16× |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Code | 1.0 | 1.9 | 3.8 | 7.5 | 14.2 |
| JSON | 1.0 | 1.9 | 3.9 | 7.7 | 15.5 |
| Counting | 1.0 | 1.9 | 4.0 | 7.9 | 15.7 |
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

<a id="agent-runs"></a>

## 3. Four-turn coding agent benchmark

**With 16 concurrent Messages agents, the cluster completed 64 requests in 38.939 seconds and generated 10,194 tokens at 261.8 tok/s.** Median time to first token fell from 2.45 seconds on the first turn to 675 ms on turns 2–4.

[The benchmark](tools/bench_pi_agent.py) sends real HTTP requests to the cluster and simulates local tools. Each agent starts with roughly 2,400 tokens of coding context and thinking disabled. Later turns add edit results, compiler diagnostics or test feedback after simulated waits of 60–350 ms. Output throughput divides generated tokens by elapsed time including those waits. The test measures interaction speed and does not grade repository fixes.

<img src="assets/chart-claude-pd.png" alt="First-turn and follow-up latency alongside agent output throughput" width="100%">

Messages uses `/v1/messages` and Chat uses `/v1/chat/completions`. Both latency columns show time to first token in milliseconds.

| API | Policy | Agents | Time (s) | Output tok/s | First P50 | Follow-up P50 / P95 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Messages | auto | 1 | 6.126 | 117.37 | 396.7 | 210.1 / 307.1 |
| Messages | auto | 8 | 22.814 | 207.41 | 1,464.5 | 578.1 / 1,089.3 |
| Messages | auto | 16 | 38.939 | 261.79 | 2,451.5 | 675.0 / 1,584.0 |
| Chat | decode | 1 | 6.127 | 117.35 | 400.3 | 212.6 / 308.5 |
| Chat | decode | 8 | 23.352 | 201.27 | 1,475.6 | 583.9 / 1,323.4 |
| Chat | decode | 16 | 40.035 | 254.58 | 2,459.9 | 2,542.3 / 5,124.7 |
| Chat | prefill | 16 | 39.189 | 239.53 | 3,324.9 | 695.5 / 2,107.3 |

With 16 Chat agents, prioritizing prefill reduced follow-up P95 from **5.12 s to 2.11 s** while aggregate throughput fell from 254.58 to 239.53 tok/s. Output totals differed (10,192 vs. 9,387 tokens), so consider both latency and throughput when choosing a policy.

<details>
<summary>Reproduce the 1-, 8- and 16-agent Messages runs</summary>

Select Auto in the console. Run this from the repository root on rank 0, adjusting the URL to the bound address. This generates real inference traffic.

```bash
python3 tools/bench_pi_agent.py --url http://127.0.0.1:8000 --key-file "$HOME/dsgb10/api-key" \
  --protocol anthropic --concurrency 1,8,16 --turns 4 --ctx-tokens 2400 \
  --thinking off --out-json messages-auto.json
```

[All reproduction commands](docs/GUIDE.md#agent-simulation-and-distinct-prompts) · [All seven runs](assets/benchmarks.json)

</details>

<a id="glp40"></a>

## Using the GLP-40 dual-model build

[GLP source branch](https://github.com/tu95/sparking/tree/glp40) · [GGUF loader](./engine/model/glp.h) · [CUDA kernels](./engine/model/glp.cu) · [Launcher](./scripts/serve-glp40.sh)

Request access from the [model publisher](https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40). Once approved, download `glp.dsv41-flash-1214-GLP-40-L1-30.gguf` and place it at the same absolute path on each authorized node. The default directory is `$HOME/dsgb10/glp/`. Set `GLP_FILE` to override the full path. The repository contains no GLP weights.

This feature requires a GLP-enabled frontend and engine. The v0.2.1 command at the top installs the original release. See the [setup and verification notes](./GLP-local.md) for loading the separately authorized GGUF file.

After [building the GLP branch](GLP-local.md) and configuring the four nodes, run these commands from the `glp40` checkout on rank 0. Use `start` on a stopped cluster or `restart` during a maintenance window if Base is running.

```bash
./scripts/serve-glp40.sh check
./scripts/serve-glp40.sh start
```

1. **Check availability**. Use your existing API address and key to call `GET /v1/models`. Check that both model IDs below are listed.
2. **Select a model**. Set `model` to `deepseek-v4.1-flash` for Base or `deepseek-v4.1-flash-weightless` for GLP. Omitting the field selects Base.
3. **Switch per request**. The same field works on `/v1/chat/completions`, `/v1/completions`, `/v1/responses` and `/v1/messages` without a restart. The two modes manage sessions separately, so the first request after switching may need a fresh prefill.

The hardware results and accuracy comparison above cover the original engine. Equivalent GLP benchmarks are pending.

<a id="how-to-use"></a>

## Get started

The default configuration supports 16 concurrent sessions with up to 1M tokens each. Reserve 128 GiB of NVMe space per node for the KV cache, or 512 GiB across the cluster.

After [deploying with an agent](#agent-deploy), open `http://<rank0-ip>:8000/` for monitoring and benchmarks. Get the model ID from `/v1/models` and [configure your client](docs/GUIDE.md#4-coding-agent--sdk-integration-guide).

Use `/v1/messages` for Claude Code, `/v1/responses` for Codex CLI and `/v1/chat/completions` for chat clients.

<a id="6-license--acknowledgements"></a>

## License & Acknowledgements

[MIT](LICENSE) · [Third-party notices](NOTICE) · Thanks to everyone whose work made sparking possible.

<details>
<summary>Projects and contributors</summary>

- **Engine** · [dsgx10 (Andy Shu)](https://github.com/blaesus/dsgx10) · [pico-dgx-ds4 (Patrick Moorhead)](https://github.com/Picom-code/pico-dgx-ds4)
- **Networking & verification** · [Bonelli Systems](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark) · christopherowen/ring4
- **Kernels & caching** · [manateelazycat](https://github.com/manateelazycat/DeepSeek-V4.1-Flash-1214-Thor-TP4) · [sudoingX](https://github.com/sudoingX/dgx-spark-deepseek-v41) · [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)
- **Models** · [deepseek-ai](https://github.com/deepseek-ai) · [Blackfrost Research](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8)
- **Console** · [Basalt (Jesús Gulfo)](https://github.com/jesdga95/basalt) · [Geist](https://github.com/vercel/geist-font)
- **Server** · [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) · [nlohmann/json](https://github.com/nlohmann/json) · Tokio · Axum · Serde
- **Workloads** · [MiaAI-Lab / sparkDash](https://github.com/MiaAI-Lab) · [badlogic/pi-mono](https://github.com/badlogic/pi-mono)
- **Research** · DFlash · DSpark · DDTree · Sarathi-Serve (Agrawal et al., OSDI 2024)

</details>
