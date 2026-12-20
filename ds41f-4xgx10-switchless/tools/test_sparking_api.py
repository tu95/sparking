#!/usr/bin/env python3
"""
Comprehensive 14-suite end-to-end verification suite for SparKing unified single-port (:8000)
Pure C++20 Web Console & Multi-Protocol Agent Gateway (1:1 parity with tu95/pico-thor-qwen4).

Usage:
  SPARKING_API_KEY="$(cat ~/dsgb10/api-key)" python3 ds41f-4xgx10-switchless/tools/test_sparking_api.py http://127.0.0.1:8000 [assets/banner.png]
"""
from __future__ import annotations

import base64
import json
import os
import secrets
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8000"
IMG_PATH = (
    sys.argv[2]
    if len(sys.argv) > 2
    else str(Path(__file__).resolve().parent.parent.parent / "assets" / "banner.png")
)
API_KEY = os.environ.get("SPARKING_API_KEY", "").strip()
MODEL = os.environ.get("SPARKING_MODEL", "deepseek-v4.1-flash-uncensored")


def auth_headers(extra=None, use_x_api_key=False, key_override=None):
    hdrs = dict(extra or {})
    k = API_KEY if key_override is None else key_override
    if k:
        if use_x_api_key:
            hdrs.setdefault("x-api-key", k)
        else:
            hdrs.setdefault("Authorization", f"Bearer {k}")
    return hdrs


def http_req(method: str, path: str, body=None, headers=None, timeout=90, auth=True, use_x_api_key=False, key_override=None):
    url = BASE + path
    hdrs = auth_headers(headers, use_x_api_key=use_x_api_key, key_override=key_override) if auth else dict(headers or {})
    data = None
    if body is not None:
        if isinstance(body, (bytes, bytearray)):
            data = bytes(body)
        else:
            data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def read_sse_events(method: str, path: str, body=None, max_events=300, timeout=120, use_x_api_key=False):
    url = BASE + path
    hdrs = auth_headers({"Accept": "text/event-stream"}, use_x_api_key=use_x_api_key)
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    events = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        assert r.status == 200, f"SSE status {r.status}"
        ev_name = None
        data_lines = []
        for raw_line in r:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith(":"):
                continue
            if line == "":
                if data_lines:
                    events.append((ev_name, "\n".join(data_lines)))
                    ev_name = None
                    data_lines = []
                    if len(events) >= max_events:
                        break
            elif line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
    return events


results = []


def check(name: str, fn):
    t0 = time.perf_counter()
    try:
        info = fn()
        dt = (time.perf_counter() - t0) * 1000
        print(f"  [PASS] {name} ({dt:.0f}ms){f' — {info}' if info else ''}", flush=True)
        results.append((name, True, ""))
    except Exception as e:
        dt = (time.perf_counter() - t0) * 1000
        print(f"  [FAIL] {name} ({dt:.0f}ms): {e}", flush=True)
        results.append((name, False, str(e)))


def main():
    global MODEL
    print(f"=== Testing SparKing Unified Single-Port (:8000) Console & Agent Gateway at {BASE} ===", flush=True)

    # 1. Static Single-Page Pure C++20 SparKing Web UI
    def t_web_static():
        for p, needle in [
            ("/", b"SparKing"),
            ("/", b"api-hub.js"),
            ("/", b"p-mon"),
            ("/monitor", b"monitor.js"),
            ("/web/mark.svg", b"<svg"),
            ("/web/api-hub.js", b"api/admin/api-key"),
            ("/web/app.js", b"connectState"),
            ("/web/monitor.js", b"/api/monitor"),
            ("/web/i18n-zh.js", "预填充速度".encode("utf-8")),
            ("/fonts/geist-latin-wght.woff2", b"wOF2"),
        ]:
            st, _, raw = http_req("GET", p, auth=False)
            assert st == 200, f"{p} -> HTTP {st}"
            assert needle in raw, f"{p} missing {needle!r}"
        return "single-page console + lightning SVG + api-hub.js + monitor.js + woff2"

    check("1. SparKing single-page Pure C++20 Web UI static assets", t_web_static)

    # 2. CORS + Health + SGLang Ops
    def t_sglang_ops():
        st, hdrs, _ = http_req("OPTIONS", "/v1/chat/completions", auth=False)
        assert st in (200, 204), f"OPTIONS -> {st}"
        lh = {k.lower(): v for k, v in hdrs.items()}
        assert lh.get("access-control-allow-origin") == "*", lh

        st, _, raw = http_req("GET", "/health")
        assert st == 200, f"/health -> {st}: {raw!r}"
        h = json.loads(raw)
        assert h.get("status") == "ok", h

        st, _, raw = http_req("GET", "/health_generate")
        assert st == 200, f"/health_generate -> {st}: {raw!r}"
        hg = json.loads(raw)
        assert hg["status"] == "ok" and hg["tokens_generated"] >= 1, hg

        st, _, raw = http_req("GET", "/get_model_info")
        assert st == 200, f"/get_model_info -> {st}: {raw!r}"
        mi = json.loads(raw)
        assert mi["is_generation"] is True and mi["max_context_length"] >= 65536, mi

        st, _, raw = http_req("GET", "/get_server_info")
        assert st == 200, f"/get_server_info -> {st}: {raw!r}"
        si = json.loads(raw)
        assert "version" in si, si

        st, _, raw = http_req("POST", "/tokenize", {"prompt": "Hello SparKing, 你好世界!"})
        assert st == 200, f"/tokenize -> {st}: {raw!r}"
        tk = json.loads(raw)
        assert tk["count"] == len(tk["tokens"]) and tk["count"] >= 4, tk

        st, _, raw = http_req("POST", "/detokenize", {"tokens": tk["tokens"]})
        assert st == 200, f"/detokenize -> {st}: {raw!r}"
        assert json.loads(raw)["text"] == "Hello SparKing, 你好世界!"

        st, _, raw = http_req("POST", "/flush_cache", {})
        assert st == 200 and json.loads(raw).get("flushed") is True, raw
        return f"version={si['version']} vocab={mi['vocab_size']} ctx={mi['max_context_length']}"

    check("2. SGLang ops (/health_generate, /get_*_info, /tokenize, /detokenize, /flush_cache, CORS)", t_sglang_ops)

    # 3. Auth Enforcement & OpenAI /v1/models & /v1/models/{id}
    def t_models():
        global MODEL
        if API_KEY:
            st_noauth, _, _ = http_req("GET", "/v1/models", auth=False)
            assert st_noauth == 401, f"expected 401 without key, got {st_noauth}"
            st_xkey, _, _ = http_req("GET", "/v1/models", use_x_api_key=True)
            assert st_xkey == 200, f"expected 200 with x-api-key, got {st_xkey}"
        st, _, raw = http_req("GET", "/v1/models")
        assert st == 200, raw
        m = json.loads(raw)
        assert m["object"] == "list" and len(m["data"]) >= 1, m
        MODEL = m["data"][0]["id"]
        st, _, raw = http_req("GET", f"/v1/models/{MODEL}")
        assert st == 200 and json.loads(raw)["id"] == MODEL
        return f"id={MODEL} max_model_len={m['data'][0].get('max_model_len')} auth={'Bearer+x-api-key' if API_KEY else 'open'}"

    check("3. Auth enforcement + OpenAI /v1/models & /v1/models/{id}", t_models)

    # 4. OpenAI Chat non-stream (thinking off + json_object + stop)
    def t_oai_chat_nonstream():
        st, _, raw = http_req("POST", "/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": 'Return a JSON object: {"status": "ok"}'}],
            "response_format": {"type": "json_object"},
            "enable_thinking": False,
            "temperature": 0,
            "max_tokens": 64,
        })
        assert st == 200, raw.decode("utf-8", errors="replace")
        d = json.loads(raw)
        txt = d["choices"][0]["message"]["content"].strip()
        parsed = json.loads(txt)
        assert "status" in parsed, parsed
        assert "cached_tokens" in d["usage"]["prompt_tokens_details"], d["usage"]

        st, _, raw = http_req("POST", "/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas: 1, 2, 3, 4, 5, 6"}],
            "enable_thinking": False,
            "temperature": 0,
            "stop": ["5"],
            "max_tokens": 64,
        })
        assert st == 200, raw
        c2 = json.loads(raw)["choices"][0]["message"]["content"]
        assert "5" not in c2 and "4" in c2, f"stop failed: {c2!r}"
        return f"json={parsed} stop_cut={c2.strip()!r}"

    check("4. OpenAI Chat non-stream (json_object + stop string)", t_oai_chat_nonstream)

    # 5. OpenAI Chat stream (thinking ON + include_usage)
    def t_oai_chat_stream():
        evs = read_sse_events("POST", "/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "What is 17 * 23? Reply briefly."}],
            "reasoning_effort": "low",
            "temperature": 0,
            "max_tokens": 384,
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        assert evs[-1][1] == "[DONE]"
        chunks = [json.loads(d) for _, d in evs[:-1]]
        reasoning = "".join((c["choices"][0]["delta"].get("reasoning_content") or "") for c in chunks if c.get("choices"))
        content = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c.get("choices"))
        usage_chunks = [c for c in chunks if not c.get("choices") and c.get("usage")]
        assert usage_chunks, "missing final include_usage chunk"
        assert "391" in content, f"expected 391 in {content!r}"
        return f"think={len(reasoning)}ch ans={content.strip()!r} usage={usage_chunks[-1]['usage']['total_tokens']}tok"

    check("5. OpenAI Chat stream (reasoning_content + include_usage)", t_oai_chat_stream)

    # 6. OpenAI Chat Tool Calling (stream + multi-turn)
    def t_oai_tools():
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]
        evs = read_sse_events("POST", "/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Call get_weather for city Hangzhou right now."}],
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "enable_thinking": False,
            "temperature": 0,
            "max_tokens": 128,
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        chunks = [json.loads(d) for _, d in evs[:-1]]
        tc_by_idx = {}
        fin = None
        for c in chunks:
            if c.get("choices"):
                d = c["choices"][0].get("delta") or {}
                for part in (d.get("tool_calls") or []):
                    idx = part.get("index", 0)
                    ent = tc_by_idx.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    if part.get("id"):
                        ent["id"] = part["id"]
                    fn = part.get("function") or {}
                    if fn.get("name"):
                        ent["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        ent["function"]["arguments"] += fn["arguments"]
                if c["choices"][0].get("finish_reason"):
                    fin = c["choices"][0]["finish_reason"]
        assert 0 in tc_by_idx and tc_by_idx[0]["function"]["name"] == "get_weather", tc_by_idx
        assert fin == "tool_calls", f"got fin={fin}"

        tc = tc_by_idx[0]
        st, _, raw = http_req("POST", "/v1/chat/completions", {
            "model": MODEL,
            "messages": [
                {"role": "user", "content": "Call get_weather for city Hangzhou right now."},
                {"role": "assistant", "content": "", "tool_calls": [tc]},
                {"role": "tool", "tool_call_id": tc["id"], "content": '{"temp_c": 22, "condition": "sunny"}'},
            ],
            "tools": tools,
            "enable_thinking": False,
            "temperature": 0,
            "max_tokens": 96,
        })
        assert st == 200, raw
        d2 = json.loads(raw)
        ans = d2["choices"][0]["message"]["content"]
        assert "22" in ans, f"expected 22 in {ans!r}"
        return f"call={tc['function']['arguments']} -> cached={d2['usage']['prompt_tokens_details']['cached_tokens']}"

    check("6. OpenAI Chat tool calls (stream + multi-turn + prefix cache)", t_oai_tools)

    # 7. OpenAI Legacy /v1/completions
    def t_oai_completions():
        st, _, raw = http_req("POST", "/v1/completions", {
            "model": MODEL,
            "prompt": "1, 2, 3, 4,",
            "max_tokens": 16,
            "temperature": 0,
            "stop": ["7"],
        })
        assert st == 200, raw
        d = json.loads(raw)
        assert d["object"] == "text_completion"
        assert "7" not in d["choices"][0]["text"]
        evs = read_sse_events("POST", "/v1/completions", {
            "model": MODEL,
            "prompt": "Hello ",
            "max_tokens": 8,
            "temperature": 0,
            "stream": True,
        })
        assert evs[-1][1] == "[DONE]"
        return f"text={d['choices'][0]['text']!r}"

    check("7. OpenAI legacy /v1/completions (non-stream + stream)", t_oai_completions)

    # 8. OpenAI Responses API (/v1/responses & /v1/responses/input_tokens)
    def t_oai_responses():
        st, _, raw = http_req("POST", "/v1/responses/input_tokens", {
            "model": MODEL,
            "instructions": "Be brief.",
            "input": "Say hello.",
        })
        assert st == 200 and json.loads(raw)["input_tokens"] > 5, raw

        evs = read_sse_events("POST", "/v1/responses", {
            "model": MODEL,
            "instructions": "Be concise.",
            "input": "What is the capital of France?",
            "reasoning": {"effort": "off"},
            "temperature": 0,
            "max_output_tokens": 64,
            "stream": True,
        })
        ev_types = [ev for ev, _ in evs]
        assert ev_types[0] == "response.created", ev_types
        assert ev_types[1] == "response.in_progress", ev_types
        assert "response.output_text.delta" in ev_types, ev_types
        assert ev_types[-1] in ("response.completed", "response.incomplete"), ev_types
        final = json.loads(evs[-1][1])["response"]
        assert "Paris" in final["output_text"], final["output_text"]
        seqs = [json.loads(d)["sequence_number"] for _, d in evs]
        assert seqs == list(range(len(seqs))), f"non-monotonic seqs: {seqs}"
        return f"events={len(evs)} output={final['output_text'].strip()!r}"

    check("8. OpenAI /v1/responses (SSE monotonic sequence + input_tokens)", t_oai_responses)

    # 9. Anthropic Messages API (/v1/messages & /v1/messages/count_tokens via x-api-key)
    def t_anthropic():
        sys_blocks = [{"type": "text", "text": "You are a helpful coding assistant.", "cache_control": {"type": "ephemeral"}}]
        tools = [{
            "name": "read_note",
            "description": "Read a named note",
            "input_schema": {
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
            },
            "cache_control": {"type": "ephemeral"},
        }]
        st, _, raw = http_req("POST", "/v1/messages/count_tokens", {
            "model": MODEL,
            "system": sys_blocks,
            "tools": tools,
            "messages": [{"role": "user", "content": "Read note alpha"}],
        }, use_x_api_key=True)
        assert st == 200 and json.loads(raw)["input_tokens"] > 10, raw

        evs = read_sse_events("POST", "/v1/messages", {
            "model": MODEL,
            "system": sys_blocks,
            "tools": tools,
            "tool_choice": {"type": "tool", "name": "read_note"},
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "Please call read_note for title 'alpha'."}],
            "max_tokens": 128,
            "temperature": 0,
            "stream": True,
        }, use_x_api_key=True)
        names = [e for e, _ in evs]
        assert names[0] == "message_start", names
        assert "content_block_start" in names and "content_block_delta" in names and "content_block_stop" in names, names
        assert names[-2] == "message_delta" and names[-1] == "message_stop", names
        md = json.loads(evs[-2][1])
        assert md["delta"]["stop_reason"] == "tool_use", md

        st, _, raw = http_req("POST", "/v1/messages", {
            "model": MODEL,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "List A, B, C, D, E separated by commas: A, B, C, D, E"}],
            "stop_sequences": ["D"],
            "max_tokens": 64,
            "temperature": 0,
        }, use_x_api_key=True)
        assert st == 200, raw
        resp = json.loads(raw)
        assert resp["stop_reason"] == "stop_sequence" and resp["stop_sequence"] == "D", resp

        st, _, raw = http_req("POST", "/v1/messages", b"{bad json", use_x_api_key=True)
        assert st == 400, (st, raw)
        eb = json.loads(raw)
        assert eb.get("type") == "error" and "error" in eb, eb
        return f"sse_events={len(evs)} stop_seq=OK error_envelope=OK"

    check("9. Anthropic /v1/messages (x-api-key + SSE + tool_use + stop_sequences + count_tokens)", t_anthropic)

    # 10. Multimodal Vision (if image exists)
    if os.path.isfile(IMG_PATH):
        def t_vision():
            b64 = base64.b64encode(Path(IMG_PATH).read_bytes()).decode("ascii")
            prompt_txt = "Read the main project name shown in this image in 3 words or less."
            st, _, raw = http_req("POST", "/v1/chat/completions", {
                "model": MODEL,
                "enable_thinking": False,
                "temperature": 0,
                "max_tokens": 48,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": prompt_txt},
                    ],
                }],
            })
            assert st == 200, raw.decode("utf-8", errors="replace")
            d = json.loads(raw)
            ans = d["choices"][0]["message"]["content"].strip()
            assert ans, d
            return f"prompt_toks={d['usage']['prompt_tokens']} ans={ans!r}"

        check("10. Multimodal Vision (banner.png base64 inference)", t_vision)

    # 11. Prometheus /metrics & SparKing Web UI Telemetry + Request Inspector
    def t_metrics_and_webui():
        st, _, raw = http_req("GET", "/metrics", auth=False)
        assert st == 200
        txt = raw.decode("utf-8", errors="replace")
        assert "ds41f_" in txt or "sparking" in txt.lower() or "dsgb10" in txt.lower() or "vllm:" in txt, txt[:200]

        evs = read_sse_events("GET", "/api/state/stream", max_events=1, timeout=10)
        assert len(evs) == 1
        state = json.loads(evs[0][1])
        gpus = state["hardware"]["gpus"]
        assert len(gpus) >= 1 and gpus[0]["mem_total"] > 0, gpus

        st, _, raw = http_req("GET", "/api/logs", auth=False)
        assert st == 200 and "lines" in json.loads(raw)

        st, _, raw = http_req("GET", "/api/monitor", auth=False)
        assert st == 200
        mon = json.loads(raw)
        assert len(mon["records"]) >= 3, f"expected >=3 captured requests in /api/monitor, got {len(mon['records'])}"
        rid = mon["records"][0]["id"]
        st, _, raw = http_req("GET", f"/api/monitor?id={rid}", auth=False)
        assert st == 200 and "input" in json.loads(raw)

        st, _, raw = http_req("GET", "/slots", auth=False)
        assert st == 200 and len(json.loads(raw)) >= 1
        temps = "/".join(f"{g.get('temp', 0):.0f}C" for g in gpus)
        return f"nodes={len(gpus)} temps={temps} mon_recs={len(mon['records'])}"

    check("11. Prometheus /metrics + 4-node GPU state SSE + Request Inspector (/api/monitor)", t_metrics_and_webui)

    # 12. Server-side /api/bench SSE benchmark
    def t_bench():
        evs = read_sse_events("POST", "/api/bench", {
            "mode": "decode",
            "concurrency": [1, 2],
            "prompt_type": "code",
            "max_tokens": 64,
            "temperature": 0,
            "thinking": False,
        }, max_events=400, timeout=120)
        res_evs = [json.loads(data) for ev, data in evs if ev == "result"]
        done_evs = [json.loads(data) for ev, data in evs if ev == "done"]
        assert len(res_evs) == 2, f"expected 2 wave results, got {len(res_evs)}"
        assert done_evs and done_evs[-1]["status"] == "completed", done_evs
        for r in res_evs:
            assert r["streamsOk"] == r["concurrency"] and r["aggregateDecodeTps"] > 50, r
        return f"x1={res_evs[0]['aggregateDecodeTps']} tok/s, x2={res_evs[1]['aggregateDecodeTps']} tok/s"

    check("12. Built-in /api/bench multi-concurrency SSE benchmark", t_bench)

    # 13. Mainstream Agent Gateway Protocol Coverage (Claude Code + Codex CLI)
    def t_agent_protocol_coverage():
        st, _, _ = http_req("HEAD", "/api/hello", auth=False)
        assert st == 200, f"HEAD /api/hello -> {st}"
        st, _, _ = http_req("POST", "/api/event_logging/batch", {"events": []}, auth=False)
        assert st == 200, f"POST /api/event_logging/batch -> {st}"

        st, _, raw = http_req("GET", "/v1/models")
        assert st == 200
        m0 = json.loads(raw)["data"][0]
        assert m0.get("display_name") and m0.get("description"), m0

        st, hdrs, _ = http_req("POST", "/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Reply OK."}],
            "enable_thinking": False,
            "max_tokens": 8,
        })
        lh = {k.lower(): v for k, v in hdrs.items()}
        assert st == 200 and lh.get("x-reasoning-included") == "1", lh

        st, hdrs, raw = http_req("POST", "/v1/messages", {
            "model": MODEL,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "safeguards": [{"type": "dangerous_tool_use", "mode": "auto"}],
        }, headers={"anthropic-beta": "dangerous-tool-use-2026-09-03"}, use_x_api_key=True)
        lh = {k.lower(): v for k, v in hdrs.items()}
        assert st == 400 and lh.get("x-should-retry") == "false", (st, lh, raw)
        err_msg = json.loads(raw)["error"]["message"]
        assert "dangerous-tool-use-2026-09-03" in err_msg and "capability_rejected: beta_header:" in err_msg, err_msg

        st, _, raw = http_req("POST", "/v1/messages", {
            "model": MODEL,
            "max_tokens": 64,
            "temperature": 0.0,
            "output_config": {
                "effort": "high",
                "format": {
                    "type": "json_schema",
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
                },
            },
            "messages": [
                {"role": "user", "content": "Call ping"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "ping", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "is_error": True, "content": "timeout"}]},
                {"role": "system", "content": [{"type": "text", "text": "Be concise."}], "output_config": {"effort": "off"}},
                {"role": "user", "content": "Return JSON with ok=false."},
            ],
        }, use_x_api_key=True)
        assert st == 200, raw.decode("utf-8", errors="replace")
        d = json.loads(raw)
        txt = "".join(b.get("text", "") for b in d["content"] if b.get("type") == "text").strip()
        assert json.loads(txt).get("ok") is False, txt
        return f"hello=200 models=OK x-reasoning-included=1 safeguards_400=OK structured_out={txt}"

    check("13. Agent protocol coverage (Claude Code + Codex CLI)", t_agent_protocol_coverage)

    # 14. Live API Key Management (CSRF check + zero-restart rotation + instant restore)
    if API_KEY:
        def t_live_key_rotation():
            # Cross-site CSRF attempt MUST be blocked with 403
            st_csrf, _, _ = http_req(
                "POST",
                "/api/admin/api-key",
                {"action": "rotate"},
                headers={"Sec-Fetch-Site": "cross-site", "X-SparKing-Admin": "1"},
                auth=False,
            )
            assert st_csrf == 403, f"expected 403 for cross-site CSRF, got {st_csrf}"

            st_info, _, raw_info = http_req("GET", "/api/admin/api-info?reveal=1", headers={"X-SparKing-Admin": "1"})
            assert st_info == 200, (st_info, raw_info)
            orig_key = json.loads(raw_info).get("api_key", "").strip()
            assert orig_key == API_KEY, "api-info revealed key mismatch"

            temp_key = "sk-spark-test-" + secrets.token_hex(16)
            try:
                st_set, _, raw_set = http_req(
                    "POST",
                    "/api/admin/api-key",
                    {"api_key": temp_key},
                    headers={"X-SparKing-Admin": "1"},
                )
                assert st_set == 200 and json.loads(raw_set).get("ok") is True, (st_set, raw_set)
                # Wait >250ms for dsfront mtime hot-reload
                time.sleep(0.35)
                st_old, _, _ = http_req("GET", "/v1/models", key_override=orig_key)
                assert st_old == 401, f"old key should be 401 after hot-reload, got {st_old}"
                st_new, _, _ = http_req("GET", "/v1/models", key_override=temp_key)
                assert st_new == 200, f"new key should be 200 after hot-reload, got {st_new}"
            finally:
                # ALWAYS restore the exact original key immediately
                st_rest, _, raw_rest = http_req(
                    "POST",
                    "/api/admin/api-key",
                    {"api_key": orig_key},
                    headers={"X-SparKing-Admin": "1"},
                    key_override=temp_key,
                )
                assert st_rest == 200, f"CRITICAL: restore failed: {st_rest} {raw_rest!r}"
                time.sleep(0.35)
                st_chk, _, _ = http_req("GET", "/v1/models", key_override=orig_key)
                assert st_chk == 200, f"CRITICAL: restored original key returned {st_chk}"
            return "CSRF=403, hot-rotate=200/401, original key restored & verified=200"

        check("14. Live API Key hot-reload & CSRF guard (original key restored)", t_live_key_rotation)

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\n=== RESULT: {passed}/{len(results)} PASSED ===", flush=True)
    if passed != len(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
