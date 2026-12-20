# SparKing — Agent Engineering & Cross-Repo Parity Rules

## 1. Mandatory Cross-Repo Protocol & Web Console Parity (`tu95/sparking` <-> `tu95/pico-thor-qwen4`)

Whenever you add, modify, or fix any HTTP/SSE Agent protocol, header handling, error envelope, SGLang operational endpoint, API password management endpoint, or built-in Web Console / Benchmark feature in **`tu95/sparking`**, you **MUST keep it 1:1 synchronized** with **`https://github.com/tu95/pico-thor-qwen4`**:

- **`tu95/sparking` protocol & console surfaces**:
  - `ds41f-4xgx10-switchless/frontend/src/agents.rs` & `server.rs`
  - `ds41f-4xgx10-switchless/engine/webui/webui_server.cpp` & `embedded_assets.hpp` (regenerate via `python3 ds41f-4xgx10-switchless/tools/embed_web_assets.py`)
  - `ds41f-4xgx10-switchless/web/*`
- **`tu95/pico-thor-qwen4` corresponding surfaces**:
  - `src/http/http_server.cpp` & `src/http/qwen4_chat.cpp`
  - `web/*` & `tests/test_sglang_api.py`

### Shared Unified `:8000` Protocol Contract
Both repositories must expose on unified port `:8000`:
1. **OpenAI Chat & Legacy Completions**: `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, `GET /v1/models/{id}` (`display_name`, `description`, `max_model_len`, `capabilities`), `x-reasoning-included: 1`, `x-should-retry`, CORS `OPTIONS`.
2. **Anthropic / Claude Code**: `POST /v1/messages`, `POST /v1/messages/count_tokens`, `x-api-key` + `Authorization: Bearer`, `GET/HEAD /api/hello`, `POST /api/event_logging/batch`, `dangerous-tool-use-*` + `safeguards` `400 capability_rejected` fallback (`x-should-retry: false`), `output_config.effort` & `output_config.format`, `stop_sequences`, streaming `thinking`/`text`/`tool_use`.
3. **OpenAI Responses / Codex CLI**: `POST /v1/responses`, `POST /v1/responses/input_tokens`, monotonic `sequence_number` SSE events (`response.created` -> `response.in_progress` -> `response.output_item.*` -> `response.completed` / `response.incomplete`).
4. **SGLang & Prometheus Ops**: `GET /health`, `GET /api/health`, `GET /health_generate`, `GET /get_model_info`, `GET /get_server_info`, `POST /tokenize`, `POST /detokenize`, `POST /flush_cache`, `GET /metrics`.
5. **Pure C++20 Single-Page Web Console (`/`)**: Real-time Decode/Prefill/GPU telemetry, Slots, Logs, `/api/bench` concurrent benchmark runner, `/api/monitor` Request Inspector, and `/api/admin/api-info` + `/api/admin/api-key` zero-restart API password management.

## 2. Zero-Precision-Loss Invariant

- Production default MUST keep `ENABLE_OEA=0` and `RELAX=0` (100% lossless full-precision target verification; zero added target quantization or MoE pruning).
