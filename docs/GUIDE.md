# sparking — User, Agent Integration, Benchmark & Developer Guide

This guide covers end-to-end installation, cluster tuning, Coding Agent configuration (**Claude Code**, **OpenAI Codex CLI**, **Cursor / OpenAI SDKs**), the `:8000` single-port Web Console & honest benchmark suite, live P/D scheduling policies, security architecture, and automated testing for **`sparking`** on **4× NVIDIA DGX Spark (`GB10`, `sm_121a`)**.

---

## 1. Architecture Overview

`sparking` runs `DeepSeek-V4.1-Flash-1214` at **100% full target precision (`ENABLE_OEA=0, RELAX=0`)** across 4 DGX Spark nodes using Tensor Parallelism (`TP=4`) over a direct **switchless 200G ConnectX-7 RDMA ring**:

```text
Clients & Coding Agents (Claude Code / Codex CLI / Cursor / OpenAI SDK / Browser)
                                   │
                         HTTP / SSE│Port :8000 (Single Unified Entrypoint)
                                   ▼
 ┌─────────────────────────────────────────────────────────────────────────┐
 │ dsgb10_webui / sparking_webui (Pure C++20, ~14 MiB RAM, Embedded WebUI) │
 │  • Browser-localized console (4-node GPU temps/power/VRAM)              │
 │  • Honest server-side concurrent /api/bench & /api/monitor inspector    │
 │  • Zero-restart API key (/api/admin/api-key) & P/D policy hot-switch    │
 └─────────────────────────────────┬───────────────────────────────────────┘
                   Internal Loopback│127.0.0.1:8888
                                   ▼
 ┌─────────────────────────────────────────────────────────────────────────┐
 │ dsfront (Rust axum/tokio, --encoding 1214, <250ms mtime key reload)     │
 │  • OpenAI /v1/chat/completions, /v1/completions, /v1/responses          │
 │  • Anthropic /v1/messages, /v1/messages/count_tokens & Claude probes    │
 │  • SGLang ops (/tokenize, /detokenize, /flush_cache, /get_model_info)   │
 │  • Prefix-tree session planner + optional Vision sidecar (:18950)       │
 └─────────────────────────────────┬───────────────────────────────────────┘
                          UNIX IPC │engine.sock
                                   ▼
 ┌─────────────────────────────────────────────────────────────────────────┐
 │ dsgb10_rank (Rank 0..3, CUDA 13.5 FULL-LTO, sm_121a, 16 × 1M Slots)     │
 │  • 200G ConnectX-7 Dual-Domain RDMA Ring + ASIC Hairpin (2.30 µs 2-hop) │
 │  • WIDE=128 Tensor-Core speculative batching (DSpark + Consensus PLD)   │
 │  • Dynamic Mixed P+D piggybacking + hot draft continuation              │
 │  • 4 × 128 GiB PCIe 5.0 NVMe io_uring zero-copy KV spill pool           │
 └─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Deployment & Building from Source

### 2.1 Prebuilt Release Bundle (Zero Compilation)

For automated agent-driven installation on a fresh 4-node DGX Spark cluster (including stock 580-series drivers using user-space `cuda-compat-13-5`), follow **[`DEPLOY_AGENT.md`](../DEPLOY_AGENT.md)**.

To start or restart an already-configured cluster:

```bash
./scripts/serve-tp4-ring-cu135.sh restart
./scripts/serve-tp4-ring-cu135.sh status
```

### 2.2 Building from Source

Prerequisites on Rank 0 (`aarch64` Ubuntu 24.04 / DGX OS):
- CUDA Toolkit `13.5+` (`nvcc` targeting `compute_121a,code=sm_121a`)
- CMake `>= 3.28`, GCC/G++ `13+` (`-std=c++20`), `libibverbs-dev`, `liburing-dev`
- Rust stable toolchain (`cargo 1.82+`)

```bash
# 1. Regenerate compiled-in C++20 embedded web assets after any edit to web/*
python3 tools/embed_web_assets.py

# 2. Build the TP=4 CUDA engine (FULL-LTO, 0 register-spill kernels) and C++20 WebUI/Gateway
cmake -S engine -B engine/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$HOME/cuda135/bin/nvcc" \
  -DDSGB10_LTO=FULL
cmake --build engine/build -j20

# (Fast standalone WebUI + unit-test build in ~5 seconds, no nvcc required:)
cmake -S engine/webui -B build-webui -DCMAKE_BUILD_TYPE=Release
cmake --build build-webui --target dsgb10_webui dswebui_test -j20

# 3. Build the Rust HTTP/SSE frontend & protocol router
cd frontend
cargo build --release
```

### 2.3 Mandatory GB10 Unified-Memory Hygiene

On NVIDIA Grace-Blackwell `GB10`, CPU and GPU share the `128 GiB` LPDDR5X pool. Always drop clean Linux filesystem page cache across all 4 nodes prior to starting `dsgb10_rank` so full unified RAM remains available for the KV `session store` (`serve-tp4-ring-cu135.sh` automates this when `sudo` is passwordless):

```bash
for h in rank0 rank1 rank2 rank3; do
  ssh "$h" 'sync && echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null'
done
```

> **L2 Cache Note**: Keep `DSGB10_PF_L2SYNC=1` (the default). Do not set `DSGB10_PF_L2SYNC=3` on `GB10` (`24 MiB` L2), as leaving an `18 MiB` persisting L2 carve-out active starves `attention_p` and `moe_up` down to `6 MiB` L2 (`-25%` cold prefill throughput).

---

## 3. Unified `:8000` Console, Honest Benchmark Runner & Live P/D Tuning

Open `http://<rank0-ip>:8000/` in a browser. The console and monitor use the first supported language in your browser preferences (English, 简体中文, Español or Русский). If none matches, they use English. A language you select in the top right takes priority on future visits.

### 3.1 Real-Time Telemetry Views
- **Requests & Slots**: Live active/idle state across all `16 × 1M` slots, prefix-cache hit ratios, speculative draft acceptance rates, and cumulative token/time totals (`Totals -> Average Decode` divides exact post-TTFT decoded tokens by active decode duration; 1-token prefill probes report `-` rather than synthetic decode rates).
- **Hardware**: Per-node (`Rank 0..3`) GPU temperatures, power draw, SM clocks (`3003 MHz`), utilization sparklines, and unified memory breakdown (Weights / KV Cache / Workspace / Free).
- **API & Key (`:8000`)**: View, copy, custom-set, or atomically rotate the cluster API key (`0600` permissions, hot-reloaded by both `:8000` and `dsfront` in `<250 ms` with zero downtime), plus ready-to-copy client snippets.
- **Request Inspector**: Inspect live and recent OpenAI / Anthropic / Responses payloads, reasoning traces, tool calls, and token timings.

### 3.2 Honest Server-Side Benchmark Suite (`Benchmark` Tab / `POST /api/bench`)

Every metric in the built-in benchmark runner uses **100% raw wall-clock measurements** with zero synthetic adjustments:

1. **Decode Concurrency Benchmark (`1x .. 16x`)**:
   - Submits all `N` concurrent streams directly from the C++20 server (bypassing browser 6-connection HTTP/1.1 limits).
   - When `Start Context > 0` (`4K .. 256K`), pre-warms all `N` KV slots with the matching `thinking_level` (`off / low / high / xhigh`) before running the timed wave.
   - Honors `ignore_eos: true` end-to-end through `dsfront`'s `StreamParser` so SSE tokens stream continuously past `<｜end▁of▁sentence｜>` up to `max_tokens`.
   - **Exact formulas**:
     - `Aggregate tok/s = sum(max(0, completion_tokens_i - 1)) / (max_i(t_last_i) - min_i(t_first_i))`
     - `Per-Stream tok/s = sum(max(0, completion_tokens_i - 1)) / sum_i(t_last_i - t_first_i)` (time-weighted active per-stream throughput, mathematically guaranteeing `Aggregate tok/s = avg_active_streams × Per-Stream tok/s ≤ N × Per-Stream tok/s` and exact equality at `1x`).
     - Live progress bar `tok/s` excludes prefill TTFT (`post_first_tokens / (now - first_token_time)`).
   - **Practical Benchmarking Tip**:
     - Run benchmarks when no external background jobs are active on `:8888` / `:8000` (if external requests run concurrently or if long `max_tokens` such as `4096` cause short-answer streams to hit repetition guard early, the result card transparently annotates `avg X.X active` and `external traffic`).
     - Use **`max_tokens = 256`** (`400` for `Thinking`) to keep all `16/16` streams fully occupied from start to finish when measuring peak `16x` cluster throughput.

2. **Cold Prefill Benchmark (`4K .. 960K`)**:
   - Calls `POST /flush_cache` prior to every context size (`cachedTokens = 0`) and requests `max_tokens = 1`.
   - **Exact formula**: `Prefill tok/s = (promptTokens - cachedTokens) / (ttftMs / 1000.0)` — **zero fixed-overhead subtraction**, matching a pocket calculator to `0.1 tok/s`.

### 3.3 Live Zero-Restart P/D Scheduling Policies (`/api/admin/pd-policy`)

Switch policies in `<200 ms` from **`API & Key -> P/D Allocation Policy`** or via REST:

| Mode | Recommended Use Case |
|:---|:---|
| **`normal`** *(Default)* | Maximum uninterrupted pure Decode wide-batching and full-speed `4K–1M` Cold Prefill. |
| **`auto`** | **Claude Code & Multi-Agent Coding**: Instant 1-step preemption + `650 ms` drain for warm `tool_result` and subagent turns, preserving hot speculative drafts via `given_verify_mask` and permanent `[0..16K]` system-prompt snapshots. |
| **`prefill`** | Lowest possible TTFT for all incoming prompts (`min_steps=1`, `max_pause_ms=800`). |
| **`custom`** | Fine-grained tuning of `piggy_max` (`0..256`), `min_steps` (`1..32`), `max_pause_ms` (`20..2000`), and `burst_steps` (`1..16`). |

---

## 4. Coding Agent & SDK Integration Guide

All protocols are served natively on **`http://<rank0-ip>:8000`** with standard `Authorization: Bearer <KEY>` or `x-api-key: <KEY>` authentication.

Use the model ID returned by your deployment’s `GET /v1/models` in place of the example ID below.

### 4.1 Claude Code (Anthropic Messages API `/v1/messages`)

```bash
export ANTHROPIC_BASE_URL="http://<rank0-ip>:8000"
export ANTHROPIC_API_KEY="$(cat ~/dsgb10/api-key)"
claude --model deepseek-v4.1-flash-uncensored
```

Supported Anthropic features: streaming SSE (`message_start`, `content_block_start/delta/stop` for `thinking`, `text`, and `tool_use`, `message_delta`, `message_stop`), `system` prompt strings & block arrays, multi-turn `tool_use` / `tool_result`, `thinking` budgets & `output_config.effort` (`low / medium / high / max`), `output_config.format` JSON schema, `stop_sequences`, `POST /v1/messages/count_tokens`, `GET/HEAD /api/hello`, and graceful `400 capability_rejected` fallback for unsupported beta headers.

### 4.2 OpenAI Codex CLI (`/v1/responses`)

```toml
# ~/.codex/config.toml
model = "deepseek-v4.1-flash-uncensored"
model_provider = "sparking"

[model_providers.sparking]
name = "sparking"
base_url = "http://<rank0-ip>:8000/v1"
env_key = "SPARKING_API_KEY"
wire_api = "responses"
```

```bash
export SPARKING_API_KEY="$(cat ~/dsgb10/api-key)"
codex
```

Supported Responses features: `instructions`, string & structured item `input` (`message`, `function_call`, `function_call_output`), `reasoning.effort`, `text.format` (`json_object` / `json_schema`), `POST /v1/responses/input_tokens`, and strictly monotonic `sequence_number` SSE streaming.

### 4.3 OpenAI Chat / Completions & SGLang Operational Endpoints

- **OpenAI Chat & Legacy Completions**: `POST /v1/chat/completions` (`reasoning_effort`: `none/minimal/low/medium/high/xhigh/max` or `1..100`, `chat_template_kwargs.thinking`, `tools` / `tool_choice`, `response_format`, `prediction` copy-drafts, `ignore_eos`, `stream_options.include_usage`), `POST /v1/completions`, `GET /v1/models`, `GET /v1/models/{id}`.
- **Multimodal Vision**: Pass base64 `data:image/...` or HTTP image URLs in OpenAI `image_url` or Anthropic `image` blocks (encoded via `tools/vision/vision_encoder.py` on `127.0.0.1:18950`).
- **SGLang & Ops**: `GET /health`, `GET /api/health`, `GET /health_generate`, `GET /get_model_info`, `GET /get_server_info`, `POST /tokenize`, `POST /detokenize`, `POST /flush_cache`, `GET /metrics`.

---

## 5. Security Architecture & Running the Full Test Suite

### 5.1 Security Controls
1. **Authentication & Key Safety**: Constant-time SHA-256 comparison for `Bearer` and `x-api-key`; `/v1/*` gateway never auto-injects admin credentials for unauthenticated callers; atomic `0600` (`O_NOFOLLOW`) key and policy persistence.
2. **CSRF & Origin Protection**: State-changing POSTs enforce `Content-Type: application/json` (`415` on simple-POST `text/plain` or form bodies), validate `Sec-Fetch-Site` and `Origin` against `Host` (`403` on cross-site requests), and require `x-sparking-admin: 1` on `/api/admin/*`.
3. **Prompt Control-Token Isolation (`--encoding 1214`)**: Only template-emitted markers carry special-token byte spans; literal `<｜end▁of▁sentence｜>`, `<｜User｜>`, `<｜System｜>`, or `<｜DSML｜...>` strings inside user/tool payloads are tokenized as inert plain text.
4. **Filesystem, SSRF & Memory Bounds**: Static serving confines paths via `weakly_canonical`, rejects symlinks and non-whitelisted extensions, sets `CSP` / `X-Frame-Options: DENY` / `X-Content-Type-Options: nosniff`; Vision fetcher pins DNS IPs and blocks RFC1918/link-local/loopback ranges; SSE clients, log rings, and monitor JSON payloads are strictly bounded.

### 5.2 Automated Verification Suite

Use `./scripts/run_tests.sh` with no URL and `SPARKING_URL` unset for local tests.

> **Use an isolated deployment for the live suite.** The tests flush the prefix
> cache, temporarily rotate the API key and switch scheduling policies. Other
> clients can receive HTTP 401 during key rotation. Do not run this suite on
> an instance serving users.

Run individual checks from the repository root. Replace `<rank0-ip>` with the address bound by the isolated test server.

```bash
# 1. C++20 WebUI, Honest Statistics, CSRF, Path-Traversal & Memory-Bounds Unit Suite
cmake -S engine/webui -B build-webui -DCMAKE_BUILD_TYPE=Release
cmake --build build-webui --target dswebui_test -j8
./build-webui/dswebui_test

# 2. Rust Frontend, 1214 Control-Token Isolation, ignore_eos Streaming & Agent Protocol Unit Suite
(cd frontend && cargo test --release)

# 3. Live :8000 End-to-End Multi-Protocol, Agent Tool-Call, Security & Honest Benchmark Gate
SPARKING_API_KEY="$(cat ~/dsgb10/api-key)" python3 tools/test_sparking_api.py "http://<rank0-ip>:8000" assets/banner.png
```

## Benchmark records

Use [the run data](../assets/benchmarks.json) for individual Decode and Agent
measurements. [The chart data](../assets/numbers.json) also lists the archived
cold-prefill sizes, prompt counts, TTFTs and rates. Displayed times are rounded.

### Decode and prefill

Under **API & Key**, choose **Normal Max-Speed**. For Decode, turn off cache
flushing and set the start context to 0. Test 1, 2, 4, 8 and 16 streams
separately. The console requests a 32-token warm-up before each sweep.

| Workload | Prompt type | Tokens per stream | Temperature | Thinking |
|---|---|---:|---:|---|
| Python functions | code | 256 | 0 | off |
| Count from 1 to 200 | structured | 256 | 0 | off |
| Synthetic GPU records | json | 256 | 0 | off |
| Explain a hash map | prose | 256 | 0 | off |
| Explain with reasoning | prose | 400 | 1 | high |

Record the first complete wave at each setting. Exclude waves with a failed
stream, an early stop or an external traffic flag. This flag relies on counters
and may miss short overlaps. A quiet run can still average fewer active streams
than requested when the first tokens arrive at different times.

**Cold prefill clears the shared KV cache.** On an idle test cluster, select
Prefill, use the nine presets from 4K to 960K and confirm zero cached tokens.
The largest preset is 983,040 tokens before prompt formatting. The archived
run measured 983,059 tokens, below the 1,048,576-token slot capacity.

### Agent simulation and distinct prompts

Run these from the source checkout on rank 0. Select the policy in the
console first. These commands generate real traffic but simulate tool delays.
Replace `<rank0-ip>` with the address bound by your own server.

```bash
BASE="http://<rank0-ip>:8000"
KEY_FILE="$HOME/dsgb10/api-key"
test -s "$KEY_FILE" || exit 1

# Auto policy, Messages
python3 tools/bench_pi_agent.py --url "$BASE" --key-file "$KEY_FILE" --protocol anthropic --concurrency 1,8,16 \
  --turns 4 --ctx-tokens 2400 --thinking off --out-json messages-auto.json

# Normal (decode) policy, Chat Completions
python3 tools/bench_pi_agent.py --url "$BASE" --key-file "$KEY_FILE" --protocol openai --concurrency 1,8,16 \
  --turns 4 --ctx-tokens 2400 --thinking off --out-json chat-decode.json

# Prefill policy, Chat Completions
python3 tools/bench_pi_agent.py --url "$BASE" --key-file "$KEY_FILE" --protocol openai --concurrency 16 \
  --turns 4 --ctx-tokens 2400 --thinking off --out-json chat-prefill.json
```

Restore the original policy when finished. The agent benchmark counts generated
tokens over the full session, including the first turn and tool waits. Compare
turns 2–4 separately for follow-up latency. Total context includes cached input.

The separate **distinct 16** test caps each request at 512 tokens, including
time to first token in elapsed time. Reuse `BASE` and `KEY_FILE` above.
Replace `<model-id>` with the ID returned by `/v1/models`.

```bash
(
unset DSGB10_KEY
export DSGB10_KEY_FILE="$KEY_FILE"
export DSGB10_MODEL="<model-id>"
for run in 1 2 3; do
  python3 tools/bench/bench.py "$BASE/v1/chat/completions" distinct 16
done
)
```

The archived runs measured 433.8, 426.8 and 427.2 tok/s. Their mean is
429.3 tok/s. These runs use different prompts and timing from console Decode.

### Hardware measurements

The 200G ring test reached 196.0 Gb/s and measured 2.30 µs over two hops.
Per-node streaming kernels reached 255–270 GB/s against a 271.5 GB/s
reference. The single-step test with speculation disabled took 16.05 ms.
Per-drive sequential reads and writes reached 14.84 and 13.08 GB/s.
These microbenchmarks measure individual components independently of HTTP.
