**English** · [简体中文](README.zh-CN.md)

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

<a id="1-decode-throughput"></a>

## Four-node performance

**Code generation** · Python reached **200.6 tok/s** on one stream and **461.5 tok/s** across 16 streams. The **1,263.8 tok/s** peak in the chart is the combined throughput of 16 streams counting from 1 to 200.

**Long prompts** · With an empty cache, time to first token was **7.60 s** at 128K and **60.70 s** at 960K (983,059 input tokens).

**Multi-turn agents** · In a four-turn simulation, 16 concurrent agents using `/v1/messages` generated **261.8 tok/s** combined, including simulated tool waits. Median time to first token was **675 ms** across turns 2–4.

[Test method](docs/GUIDE.md#benchmark-records) · [Decode and agent data](assets/benchmarks.json) · [Prefill data](assets/numbers.json)

## Accuracy vs. the official DeepSeek API

On 2026-12-21, we ran the same 694 prompts once each on sparking v0.2.1 (CED, wide batching and DSpark enabled) and the [official DeepSeek API](https://api-docs.deepseek.com/quick_start/pricing/) (`deepseek-flash`). Both used temperature 0 with thinking disabled.

| Test | sparking v0.2.1 | DeepSeek API |
| :--- | ---: | ---: |
| HumanEval | 157/164 (95.73%) | 156/164 (95.12%) |
| MATH-500 | 476/500 (95.20%) | 478/500 (95.60%) |
| Sentence retrieval at 32K and 128K | 30/30 | 30/30 |

The same equivalence check added three correct math answers on each side. All 30 retrieved sentences matched verbatim. The retrieval test did not assess multi-step reasoning over long documents.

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
