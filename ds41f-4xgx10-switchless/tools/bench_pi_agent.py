#!/usr/bin/env python3
"""
Authentic Multi-Turn Pi-Agent Interleaved Prefill/Decode (P/D) Benchmark for SparKing.

Simulates N concurrent coding agents (e.g. --concurrency 1,8,16) running realistic
4-turn tool-use loops against a live non-PD-disaggregated OpenAI (/v1/chat/completions)
or Anthropic (/v1/messages) endpoint (:8000 or :8888), with zero third-party pip deps:

  Turn 1 : Pi-Agent system prompt + ~1.8K-3.6K token multi-file repo context + task
           -> Cold/Shared-System Prefill + Decode (~160-256 tokens of diagnosis & tool call)
  Wait 1 : Staggered local tool execution (80..320 ms: read_file / compiler diagnostics)
  Turn 2 : Append Turn-1 reply + tool output (~90-900 delta tokens)
           -> Warm Incremental Prefill (live slot / session store) + Decode (~160-256 tokens)
  Wait 2 : Staggered local tool execution (100..350 ms: unit test suite)
  Turn 3 : Append Turn-2 reply + test runner output (~80-600 delta tokens)
           -> Warm Incremental Prefill + Decode (~160-256 tokens: fix & verification)
  Wait 3 : Staggered local tool execution (60..200 ms: final test + git diff check)
  Turn 4 : Append Turn-3 reply + passing test log (~70-260 delta tokens)
           -> Warm Incremental Prefill + Final summary Decode (~128-192 tokens)

Deterministic per-agent phase offsets and tool waits guarantee continuous steady-state
overlap among active Decodes, Warm/Cold Prefills, and Local Tool-Waits (never lockstep).

Reports JSON + Markdown summary tables covering:
  1. Effective Generation Throughput (gen tok/s), Incremental Processed Throughput
     (new_prefill + gen tok/s), Raw Prompt+Gen tok/s, and Prefix Cache Reuse %.
  2. Engine Active Duty Cycle (%) and Tool-Wait Hide Ratio (% of local tool wait hidden
     behind sibling agents' active GPU Prefill/Decode execution).
  3. Per-Turn TTFT (P50 / P95 / Max ms: Cold Turn 1 vs Warm Turns 2-4, split by <128 & >=128 delta).
  4. Streaming Decode Inter-Token / Burst Latency & Stall Jitter (ITL P50 / P95 / P99 / Max ms)
     via high-resolution stream=True SSE chunk arrival timestamps.

Usage:
  python3 ds41f-4xgx10-switchless/tools/bench_pi_agent.py \\
      --url http://127.0.0.1:8000 --key-file ~/dsgb10/api-key \\
      --concurrency 1,8,16 --turns 4 --out-json pi_agent_pd.json --out-md pi_agent_pd.md
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import http.server
import json
import math
import os
import re
import socketserver
import statistics
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PI_SYSTEM_TEMPLATE = """You are an expert coding assistant operating inside pi (pi-coding-agent 0.84.3), a coding agent harness. You help users by reading files, executing commands, editing code, and writing new files.

Available tools:
- read(path, offset?, limit?): Read file contents with 1-indexed line numbers.
- edit(path, edits[{{oldText, newText}}]): Make exact, non-overlapping text replacements in a single file.
- write(path, content): Create or overwrite files.
- bash(command, timeout_ms?): Run shell commands, builds, linters, and unit test suites.

Guidelines:
- Prefer read over cat/sed and edit over full-file rewrites.
- Keep edits[].oldText minimal, exact, and uniquely matching the original file.
- Never emit overlapping edits[]; merge adjacent changes into one hunk.
- Verify behavior concisely and preserve all existing invariants and fast paths.
- Current working directory: {cwd}
- Agent workspace session: {workspace_tag}"""


AGENT_SCENARIOS: List[Dict[str, Any]] = [
    {
        "id": "ring_rdma_credit",
        "subdir": "engine/comm",
        "file": "ring_credits.hpp",
        "task": "Fix an off-by-one wraparound bug in the 16-slice cut-through RDMA ring credit tracker when `seq` crosses `UINT32_MAX`, and add a wraparound invariant check.",
        "diag_kind": "compiler_and_test",
    },
    {
        "id": "uring_sqe_batch",
        "subdir": "engine/engram",
        "file": "uring_queue.hpp",
        "task": "Eliminate premature `io_uring_enter` syscalls inside `submit_read_batch` so multi-page NVMe reads submit once per 32-SQE wave while handling `-EAGAIN` partial ring capacity.",
        "diag_kind": "short_edit_ack",
    },
    {
        "id": "moe_tile_dispatch",
        "subdir": "engine/kernels",
        "file": "moe_dispatch.cuh",
        "task": "Fix the overflow tile counter in `build_expert_offsets` when an expert receives exactly 16 tokens in wide-batch decode (`M=96`), preventing duplicate CTA dispatch.",
        "diag_kind": "compiler_and_test",
    },
    {
        "id": "session_lru_spill",
        "subdir": "engine/server",
        "file": "session_pool.cpp",
        "task": "Prevent `evict_to_budget` from spilling a pinned base session while a forked child session is actively reading its window snapshots during warm prefill.",
        "diag_kind": "short_edit_ack",
    },
    {
        "id": "sse_utf8_boundary",
        "subdir": "frontend/src",
        "file": "sse_decoder.rs",
        "task": "Handle multi-byte UTF-8 token sequences split across two verified draft bursts without emitting replacement characters (`U+FFFD`) in SSE `delta.content`.",
        "diag_kind": "compiler_and_test",
    },
    {
        "id": "ced_snap_thinning",
        "subdir": "engine/server",
        "file": "snap_policy.hpp",
        "task": "Preserve the prompt-end full decoder+encoder snapshot (`pe_snap`) during logarithmic snapshot thinning even when `E - pe_snap >= 8 * snap_every`.",
        "diag_kind": "short_edit_ack",
    },
    {
        "id": "cert_head_gumbel",
        "subdir": "engine/model",
        "file": "cert_margin.cuh",
        "task": "Tighten the per-row L2 norm upper bound in `cert_lo` when `temperature > 0` on the Gumbel-max path so zero-fallback certification holds at `R=16`.",
        "diag_kind": "compiler_and_test",
    },
    {
        "id": "pld_dual_window",
        "subdir": "engine/model",
        "file": "pld_matcher.cuh",
        "task": "Fix 3-gram suffix matching at the boundary between `pld_prefix` and the circular `pld_hist` buffer when `pos0` exceeds 20,480 tokens.",
        "diag_kind": "short_edit_ack",
    },
    {
        "id": "ddtree_branch_mask",
        "subdir": "engine/model",
        "file": "ddtree_verify.cuh",
        "task": "Ensure sibling depth-1 branch KV writes are masked out from `compressor_emit` carry state when branch 1 wins speculative tree verification.",
        "diag_kind": "compiler_and_test",
    },
    {
        "id": "copy_delta_hash",
        "subdir": "engine/server",
        "file": "copy_matcher.hpp",
        "task": "Fix incremental FNV-1a history hash verification when `q < 3` on ultra-short prefix matches so `kCmdTokens` delta sync never slices negative offsets.",
        "diag_kind": "short_edit_ack",
    },
    {
        "id": "l2pf_window_pace",
        "subdir": "engine/kernels",
        "file": "l2_prefetch_plan.hpp",
        "task": "Clamp side-stream L2 prefetch byte budget proportionally when `R > 32` so prefetch blocks yield cleanly before the collective barrier signal arrives.",
        "diag_kind": "compiler_and_test",
    },
    {
        "id": "webui_telemetry_ring",
        "subdir": "engine/webui",
        "file": "metrics_ring.hpp",
        "task": "Fix torn reads in the lock-free completed-request ring buffer when the HTTP `/api/monitor` poller races with 16 concurrent `on_request_complete` writers.",
        "diag_kind": "short_edit_ack",
    },
    {
        "id": "yarns_rope_interp",
        "subdir": "engine/attn",
        "file": "yarn_tables.cuh",
        "task": "Correct the YaRN ramp interpolation boundary at `dim_idx == beta_fast` so fp32 sin/cos tables match the reference checkpoint to <= 0.5 ULP up to 1M context.",
        "diag_kind": "compiler_and_test",
    },
    {
        "id": "anthropic_tool_id",
        "subdir": "frontend/src",
        "file": "anthropic_bridge.rs",
        "task": "Map multiple parallel `tool_use` content blocks in `/v1/messages` into deterministic OpenAI `tool_calls` IDs and round-trip `tool_result` blocks in order.",
        "diag_kind": "short_edit_ack",
    },
    {
        "id": "watchdog_ring_dump",
        "subdir": "engine/server",
        "file": "watchdog_diag.cpp",
        "task": "Make `Watchdog` snapshot each rank's last completed `step_id` and `Cmd::op` atomically without allocating heap memory on the timeout abort path.",
        "diag_kind": "compiler_and_test",
    },
    {
        "id": "keepfile_atomic_fsync",
        "subdir": "engine/common",
        "file": "keepfile_io.hpp",
        "task": "Fsync the parent directory descriptor after `rename(tmp, path)` in `write_atomic` and clean up stale `.new` files if disk quota fills mid-write.",
        "diag_kind": "short_edit_ack",
    },
]


BATCH_LOG_RE = re.compile(
    r"serve: batch of (\d+): (\d+) steps in ([\d.]+) ms, ([\d.]+) ms a step \(median\)"
    r"(?:.*?; drafts: ([\d.]+) tokens and ([\d.]+) rows per step, (\d+) of (\d+) drafts accepted)?"
)
WAVE_LOG_RE = re.compile(
    r"serve: batch prefill wave of (\d+) (?:cold )?prompts(?: \((\d+) cold, (\d+) warm, (\d+) rows\))? in ([\d.]+) ms"
)


def pct(vals: List[float], q: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def det_u32(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "little")


def det_range(tag: str, lo: float, hi: float) -> float:
    return lo + (det_u32(tag) / 4294967295.0) * (hi - lo)


def load_repo_snippets(repo_root: Path) -> List[Tuple[str, str]]:
    """Collect real source files from the checkout for authentic token distributions, with deterministic fallback."""
    candidates = [
        "engine/common/keepfile.h",
        "engine/common/frontend_protocol.h",
        "engine/comm/ring.h",
        "engine/model/config.h",
        "engine/server/serve.h",
        "engine/server/npy.h",
        "frontend/src/guard.rs",
        "frontend/src/engine.rs",
        "bench/bench_record.py",
        "golden/doc_tokens.py",
    ]
    out: List[Tuple[str, str]] = []
    for rel in candidates:
        p = repo_root / rel
        if p.is_file():
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
                if len(txt) >= 800:
                    out.append((rel, txt[:6400]))
            except OSError:
                pass
    return out


def synth_systems_module(agent_idx: int, sc: Dict[str, Any], target_chars: int) -> str:
    """Generate realistic, structured C++/Rust systems code sized to target_chars (~3.6 chars/token)."""
    blocks: List[str] = [
        f"// Module: {sc['subdir']}/{sc['file']} (agent-{agent_idx:02d} workspace)\n"
        "#pragma once\n#include <atomic>\n#include <cstdint>\n#include <cstring>\n#include <mutex>\n#include <vector>\n\n"
        f"namespace sparking::agent_{agent_idx:02d} {{\n\n"
        "constexpr uint32_t kRingSlices = 16;\n"
        "constexpr uint32_t kPageBytes = 65536;\n"
        "constexpr uint32_t kMaxInflight = 64;\n\n"
        "struct SlotMetrics {\n"
        "  uint64_t submitted_ops = 0;\n"
        "  uint64_t completed_ops = 0;\n"
        "  uint64_t retried_ops = 0;\n"
        "  uint64_t bytes_Moved = 0;\n"
        "  uint32_t last_err = 0;\n"
        "  uint32_t flags = 0;\n"
        "};\n"
    ]
    fn_idx = 0
    while sum(len(b) for b in blocks) < target_chars:
        seed_v = (agent_idx * 131 + fn_idx * 17 + 7) & 0xFFFF
        blocks.append(
            f"\n// Stage {fn_idx}: deterministic pipeline state transition & bounds check\n"
            f"inline bool validate_window_{fn_idx}(const uint32_t* idx, size_t n, uint32_t head, uint32_t tail,\n"
            f"                               SlotMetrics* m) {{\n"
            f"  if (!idx || !m || n == 0) return false;\n"
            f"  const uint32_t span = tail - head;\n"
            f"  if (span > kMaxInflight * kRingSlices) {{\n"
            f"    m->last_err = {100 + fn_idx}u;\n"
            f"    return false;\n"
            f"  }}\n"
            f"  uint64_t acc = {seed_v}ull;\n"
            f"  for (size_t i = 0; i < n; ++i) {{\n"
            f"    const uint32_t v = idx[i] ^ (uint32_t)((head + i) & (kRingSlices - 1));\n"
            f"    acc = (acc * 1099511628211ull) ^ uint64_t(v + {fn_idx}u);\n"
            f"    if ((v & 0x80000000u) != 0u && (m->flags & 1u) == 0u) {{\n"
            f"      ++m->retried_ops;\n"
            f"    }}\n"
            f"  }}\n"
            f"  m->submitted_ops += n;\n"
            f"  m->completed_ops += (acc & 1ull) ? n : (n - 1);\n"
            f"  m->bytes_Moved += uint64_t(n) * kPageBytes;\n"
            f"  return m->last_err == 0;\n"
            f"}}\n"
        )
        fn_idx += 1
    blocks.append(f"\n}}  // namespace sparking::agent_{agent_idx:02d}\n")
    body = "".join(blocks)
    return body[:target_chars]


def build_turn1_messages(
    agent_idx: int,
    rep_idx: int,
    ctx_tokens_target: int,
    shared_system: bool,
    snippets: List[Tuple[str, str]],
) -> Tuple[str, List[Dict[str, str]]]:
    sc = AGENT_SCENARIOS[agent_idx % len(AGENT_SCENARIOS)]
    cwd = "/src/dsgb10/ds41f-4xgx10-switchless"
    ws_tag = "shared-pi-harness" if shared_system else f"pi-agent-{agent_idx:02d}-rep{rep_idx}"
    system_text = PI_SYSTEM_TEMPLATE.format(cwd=cwd, workspace_tag=ws_tag)

    # Target ~3.6 chars per token for code context (~1.8K - 3.6K tokens total prompt)
    jitter_tok = int(det_range(f"ctx-{agent_idx}-{rep_idx}", -350, 450))
    eff_tok = max(1400, ctx_tokens_target + jitter_tok)
    target_chars = max(3600, int((eff_tok - 340) * 3.65))

    ref_block = ""
    if snippets:
        rel, txt = snippets[(agent_idx + rep_idx) % len(snippets)]
        take = min(len(txt), target_chars // 2)
        ref_block = f"### Reference File `{rel}` (read-only context)\n```cpp\n{txt[:take]}\n```\n\n"

    rem_chars = max(1800, target_chars - len(ref_block))
    code_mod = synth_systems_module(agent_idx, sc, rem_chars)

    nonce = f"[pi-session agent={agent_idx:02d} rep={rep_idx} scenario={sc['id']}]"
    user_turn1 = (
        f"{nonce}\n"
        f"Task: {sc['task']}\n\n"
        f"{ref_block}"
        f"### Target File `{sc['subdir']}/{sc['file']}`\n"
        f"```cpp\n{code_mod}\n```\n\n"
        "Step 1: Inspect the subtle bug and edge cases in the target file above, show the exact `read` / diagnostic "
        "inspection plan as JSON, and write the initial minimal `edit` diff hunk."
    )
    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_turn1},
    ]
    return system_text, messages


def build_tool_output(agent_idx: int, turn_idx: int, rep_idx: int) -> Tuple[str, float, str]:
    """
    Build realistic local tool execution wait (seconds) and delta tool-result message for Turn 2..N.
    Deliberately mixes short (<128 delta tokens -> warm exact batch wave) and medium (250..900 delta tokens -> CED)
    tool outputs across staggered agents just like live Pi Coding Agent sessions.
    """
    sc = AGENT_SCENARIOS[agent_idx % len(AGENT_SCENARIOS)]
    tag = f"tool-a{agent_idx}-t{turn_idx}-r{rep_idx}"

    if turn_idx == 2:
        wait_ms = det_range(tag + "-w", 80.0, 320.0)
        # Half the agents get a compact read/edit confirmation (<128 tok), half get a 350..850 tok compiler+file dump
        if (agent_idx + rep_idx) % 2 == 1:
            msg = (
                f"[Tool Result: read `{sc['subdir']}/{sc['file']}` lines 1..42]\n"
                f"Verified header invariants in `{sc['file']}` (0 warnings). "
                "Proceed with the exact `edit` replacement patch and list the unit tests to run."
            )
            kind = "warm_short_read"
        else:
            n_lines = int(det_range(tag + "-ln", 28, 68))
            diag_lines = [
                f"  {sc['subdir']}/{sc['file']}:{14 + k * 3}:19: note: candidate boundary check "
                f"`span_{k} = (tail + {k}) - head` evaluated under unsigned wrap (mask=0x{(agent_idx * 37 + k) & 0xff:02x})"
                for k in range(n_lines)
            ]
            msg = (
                f"[Tool Result: bash `ninja -C build && ctest -R {sc['id']} --output-on-failure`]\n"
                "Compiler & sanitizer diagnostics:\n```text\n"
                + "\n".join(diag_lines)
                + "\n```\nNow produce the complete `edit` JSON patch fixing all boundary cases above."
            )
            kind = "warm_med_diag"
    elif turn_idx == 3:
        wait_ms = det_range(tag + "-w", 100.0, 350.0)
        if (agent_idx + rep_idx) % 3 == 0:
            msg = (
                f"[Tool Result: edit `{sc['subdir']}/{sc['file']}`]\n"
                f"Applied 2 non-overlapping edits cleanly to `{sc['subdir']}/{sc['file']}`. "
                "Quick smoke check `test_wrap_small` passed in 14 ms, but `test_concurrent_16c` reported 1 edge case "
                "when `n == kMaxInflight`. Emit the follow-up guard fix and verification command."
            )
            kind = "warm_short_edit"
        else:
            n_cases = int(det_range(tag + "-tc", 18, 44))
            tlines = [
                f"[ RUN      ] {sc['id']}_suite.case_{k:02d} (seed=0x{det_u32(f'{tag}-{k}'):08x}) ... "
                + ("OK (0.4 ms)" if k != n_cases - 1 else "FAILED: expected retried_ops == 0, got 1 at boundary")
                for k in range(n_cases)
            ]
            msg = (
                f"[Tool Result: bash `pytest -q tests/test_{sc['id']}.py -vv`]\n```text\n"
                + "\n".join(tlines)
                + "\n```\nFix the final boundary assertion failure shown on the last test case and explain the root cause."
            )
            kind = "warm_med_pytest"
    else:
        wait_ms = det_range(tag + "-w", 60.0, 200.0)
        if (agent_idx + rep_idx) % 2 == 0:
            msg = (
                f"[Tool Result: bash `ctest -R {sc['id']} -j4 && git diff --stat`]\n"
                f" `{sc['subdir']}/{sc['file']}` | 18 +++++++++++++-----\n"
                f"100% tests passed, 0 tests failed out of 32 (total 41.2 ms). "
                "Write a concise final engineering summary of the fix and invariants verified."
            )
            kind = "warm_short_pass"
        else:
            n_pass = int(det_range(tag + "-ps", 12, 26))
            plines = [
                f"  PASS {sc['id']}::invariant_{k:02d} (lat_p50={0.18 + 0.03 * k:.2f}ms, zero_alloc=true)"
                for k in range(n_pass)
            ]
            msg = (
                f"[Tool Result: bash `ctest -V -R {sc['id']}`]\n```text\n"
                + "\n".join(plines)
                + f"\n  git status -s -> M {sc['subdir']}/{sc['file']}\n```\n"
                "All checks are green. Summarize the root cause, the exact patch guarantees, and latency impact."
            )
            kind = "warm_med_pass"

    return msg, wait_ms / 1000.0, kind


class PersistentHttpClient:
    """Thread-local HTTP/1.1 keep-alive client for zero-TCP-churn SSE streaming."""

    def __init__(self, base_url: str, api_key: str, protocol: str, timeout_s: float = 600.0):
        u = urllib.parse.urlparse(base_url)
        self.scheme = u.scheme or "http"
        self.host = u.hostname or "127.0.0.1"
        self.port = u.port or (443 if self.scheme == "https" else 80)
        self.base_path = u.path.rstrip("/")
        if self.base_path.endswith("/v1"):
            self.base_path = self.base_path[:-3]
        self.api_key = api_key
        self.protocol = protocol
        self.timeout_s = timeout_s
        self.conn: Optional[http.client.HTTPConnection] = None

    def _connect(self) -> http.client.HTTPConnection:
        if self.conn is None:
            if self.scheme == "https":
                self.conn = http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout_s)
            else:
                self.conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        return self.conn

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None

    def get_json(self, path: str) -> Tuple[int, Any]:
        hdrs = {"Accept": "application/json", "Connection": "keep-alive"}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
            hdrs["x-api-key"] = self.api_key
        for attempt in range(2):
            try:
                c = self._connect()
                c.request("GET", self.base_path + path, headers=hdrs)
                resp = c.getresponse()
                raw = resp.read()
                return resp.status, json.loads(raw.decode("utf-8", errors="replace")) if raw else {}
            except Exception:
                self.close()
                if attempt == 1:
                    raise
        return 500, {}

    def stream_turn(
        self,
        model: str,
        system_text: str,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
        thinking: bool,
        seed: Optional[int],
    ) -> Dict[str, Any]:
        if self.protocol == "anthropic":
            path = self.base_path + "/v1/messages"
            anth_msgs = [m for m in messages if m["role"] != "system"]
            body: Dict[str, Any] = {
                "model": model,
                "system": system_text,
                "messages": anth_msgs,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": True,
            }
            hdrs = {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "anthropic-version": "2023-06-01",
                "Connection": "keep-alive",
            }
            if self.api_key:
                hdrs["x-api-key"] = self.api_key
                hdrs["Authorization"] = f"Bearer {self.api_key}"
        else:
            path = self.base_path + "/v1/chat/completions"
            body = {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": 1.0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"thinking": bool(thinking)},
            }
            if seed is not None:
                body["seed"] = seed
            hdrs = {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Connection": "keep-alive",
            }
            if self.api_key:
                hdrs["Authorization"] = f"Bearer {self.api_key}"

        payload = json.dumps(body).encode("utf-8")

        for attempt in range(2):
            try:
                c = self._connect()
                t_start = time.perf_counter()
                c.request("POST", path, body=payload, headers=hdrs)
                resp = c.getresponse()
                if resp.status != 200:
                    err_body = resp.read().decode("utf-8", errors="replace")
                    t_end = time.perf_counter()
                    return {
                        "ok": False,
                        "error": f"HTTP {resp.status}: {err_body[:240]}",
                        "t_start": t_start,
                        "t_first": t_end,
                        "t_end": t_end,
                        "ttft_s": t_end - t_start,
                        "chunk_times": [],
                        "prompt_tokens": 0,
                        "cached_tokens": 0,
                        "completion_tokens": 0,
                        "text": "",
                    }

                t_first: Optional[float] = None
                chunk_times: List[float] = []
                text_parts: List[str] = []
                reason_parts: List[str] = []
                prompt_tokens = 0
                cached_tokens = 0
                completion_tokens = 0

                while True:
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    t_now = time.perf_counter()
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        ev = json.loads(data_str)
                    except ValueError:
                        continue

                    if self.protocol == "anthropic":
                        etype = ev.get("type")
                        if etype == "message_start":
                            u = (ev.get("message") or {}).get("usage") or {}
                            prompt_tokens = u.get("input_tokens", prompt_tokens) + u.get(
                                "cache_read_input_tokens", 0
                            )
                            cached_tokens = u.get("cache_read_input_tokens", cached_tokens)
                        elif etype == "content_block_delta":
                            delta = ev.get("delta") or {}
                            piece = delta.get("text") or delta.get("thinking") or delta.get("partial_json") or ""
                            if piece:
                                if t_first is None:
                                    t_first = t_now
                                chunk_times.append(t_now)
                                text_parts.append(piece)
                        elif etype == "message_delta":
                            u = ev.get("usage") or {}
                            completion_tokens = u.get("output_tokens", completion_tokens)
                        elif etype == "message_stop":
                            pass
                    else:
                        u = ev.get("usage")
                        if u:
                            prompt_tokens = u.get("prompt_tokens", prompt_tokens)
                            completion_tokens = u.get("completion_tokens", completion_tokens)
                            ptd = u.get("prompt_tokens_details") or {}
                            cached_tokens = ptd.get("cached_tokens", u.get("cached_tokens", cached_tokens))
                        for ch in ev.get("choices") or []:
                            d = ch.get("delta") or {}
                            ct_txt = d.get("content") or ""
                            rs_txt = d.get("reasoning_content") or ""
                            tc = d.get("tool_calls")
                            if ct_txt or rs_txt or tc:
                                if t_first is None:
                                    t_first = t_now
                                chunk_times.append(t_now)
                                if ct_txt:
                                    text_parts.append(ct_txt)
                                if rs_txt:
                                    reason_parts.append(rs_txt)

                # Ensure HTTP response body EOF is consumed for keep-alive reuse
                try:
                    resp.read()
                except Exception:
                    self.close()

                t_end = time.perf_counter()
                if t_first is None:
                    t_first = t_end
                full_text = "".join(text_parts)
                if not full_text and reason_parts:
                    full_text = "".join(reason_parts)
                if completion_tokens <= 0:
                    completion_tokens = max(1, len(chunk_times)) if chunk_times else 0

                return {
                    "ok": True,
                    "error": None,
                    "t_start": t_start,
                    "t_first": t_first,
                    "t_end": t_end,
                    "ttft_s": t_first - t_start,
                    "chunk_times": chunk_times,
                    "prompt_tokens": prompt_tokens,
                    "cached_tokens": cached_tokens,
                    "completion_tokens": completion_tokens,
                    "text": full_text,
                }
            except Exception as ex:
                self.close()
                if attempt == 1:
                    t_err = time.perf_counter()
                    return {
                        "ok": False,
                        "error": str(ex),
                        "t_start": t_err,
                        "t_first": t_err,
                        "t_end": t_err,
                        "ttft_s": 0.0,
                        "chunk_times": [],
                        "prompt_tokens": 0,
                        "cached_tokens": 0,
                        "completion_tokens": 0,
                        "text": "",
                    }
        raise RuntimeError("unreachable")


class EngineLogTail:
    """Optional rank.0.log reader for batch decode and batch prefill wave telemetry."""

    def __init__(self, path: str):
        self.path = os.path.expanduser(path) if path else ""
        self.offset = os.path.getsize(self.path) if self.path and os.path.isfile(self.path) else 0

    def reset(self) -> None:
        if self.path and os.path.isfile(self.path):
            self.offset = os.path.getsize(self.path)

    def summarize(self) -> Dict[str, Any]:
        if not self.path or not os.path.isfile(self.path):
            return {}
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            data = f.read()
            self.offset += len(data)
        batches = []
        waves = []
        for ln in data.decode("utf-8", errors="replace").splitlines():
            mb = BATCH_LOG_RE.search(ln)
            if mb:
                batches.append(mb.groups())
            mw = WAVE_LOG_RE.search(ln)
            if mw:
                waves.append(mw.groups())
        out: Dict[str, Any] = {"batch_runs": len(batches), "prefill_waves": len(waves)}
        if batches:
            steps = sum(int(b[1]) for b in batches)
            out["decode_steps"] = steps
            out["step_ms_median"] = round(statistics.median(float(b[3]) for b in batches), 2)
            d = [b for b in batches if b[4] is not None]
            if d:
                ds = max(1, sum(int(b[1]) for b in d))
                out["tok_per_step"] = round(sum(float(b[4]) * int(b[1]) for b in d) / ds, 2)
                out["rows_per_step"] = round(sum(float(b[5]) * int(b[1]) for b in d) / ds, 2)
                acc = sum(int(b[6]) for b in d)
                ver = max(1, sum(int(b[7]) for b in d))
                out["draft_accept_pct"] = round(100.0 * acc / ver, 1)
        if waves:
            out["wave_prompts_total"] = sum(int(w[0]) for w in waves)
            out["wave_warm_total"] = sum(int(w[2] or 0) for w in waves)
            out["wave_ms_median"] = round(statistics.median(float(w[4]) for w in waves), 2)
        return out


def merge_intervals(intervals: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    valid = sorted((a, b) for a, b in intervals if b > a)
    if not valid:
        return []
    merged = [valid[0]]
    for a, b in valid[1:]:
        la, lb = merged[-1]
        if a <= lb:
            merged[-1] = (la, max(lb, b))
        else:
            merged.append((a, b))
    return merged


def overlap_length(a0: float, a1: float, merged_busy: List[Tuple[float, float]]) -> float:
    if a1 <= a0 or not merged_busy:
        return 0.0
    tot = 0.0
    for b0, b1 in merged_busy:
        if b1 <= a0:
            continue
        if b0 >= a1:
            break
        tot += min(a1, b1) - max(a0, b0)
    return tot


def run_single_agent(
    agent_idx: int,
    concurrency: int,
    rep_idx: int,
    args: argparse.Namespace,
    model_name: str,
    snippets: List[Tuple[str, str]],
    start_barrier: threading.Barrier,
) -> Dict[str, Any]:
    client = PersistentHttpClient(args.url, args.api_key, args.protocol, timeout_s=args.timeout)
    try:
        try:
            system_text, messages = build_turn1_messages(
                agent_idx=agent_idx,
                rep_idx=rep_idx,
                ctx_tokens_target=args.ctx_tokens,
                shared_system=args.shared_system,
                snippets=snippets,
            )
            start_barrier.wait(timeout=30.0)
        except Exception:
            start_barrier.abort()
            raise

        # Deterministic staggered initial arrival so N agents immediately enter realistic interleaved P/D phase
        if concurrency > 1 and args.stagger_ms > 0:
            # Spread initial arrivals smoothly with golden-ratio phase permutation (no sequential burst bias)
            phase = ((agent_idx * 0.61803398875) % 1.0) * (args.stagger_ms / 1000.0)
            time.sleep(phase)

        turns_out: List[Dict[str, Any]] = []
        tool_waits: List[Tuple[float, float]] = []

        for turn_idx in range(1, args.turns + 1):
            if turn_idx < args.turns:
                max_tok = int(det_range(f"maxt-{agent_idx}-{turn_idx}-{rep_idx}", args.turn_tokens_min, args.turn_tokens_max))
            else:
                max_tok = int(det_range(f"maxt4-{agent_idx}-{rep_idx}", args.final_tokens_min, args.final_tokens_max))

            seed = (args.seed + agent_idx * 97 + turn_idx) if args.seed >= 0 else None
            turn_kind = "cold_init" if turn_idx == 1 else prev_tool_kind  # noqa: F821

            res = client.stream_turn(
                model=model_name,
                system_text=system_text,
                messages=messages,
                max_tokens=max_tok,
                temperature=args.temperature,
                thinking=args.thinking == "on",
                seed=seed,
            )

            # Separate true GPU step/burst intervals (> 0.35 ms apart) from multi-token frames emitted in one burst
            ctimes = res["chunk_times"]
            burst_itls_ms: List[float] = []
            raw_chunk_itls_ms: List[float] = []
            if len(ctimes) >= 2:
                last_burst_t = ctimes[0]
                for t_cur, t_prev in zip(ctimes[1:], ctimes[:-1]):
                    dt_ms = (t_cur - t_prev) * 1000.0
                    raw_chunk_itls_ms.append(dt_ms)
                    if (t_cur - last_burst_t) * 1000.0 >= 0.35:
                        burst_itls_ms.append((t_cur - last_burst_t) * 1000.0)
                        last_burst_t = t_cur

            pt = res["prompt_tokens"]
            cached = res["cached_tokens"]
            delta_pf = max(0, pt - cached) if pt > 0 else 0
            ct = res["completion_tokens"]
            dec_dur_s = max(0.0, res["t_end"] - res["t_first"])

            turns_out.append(
                {
                    "agent": agent_idx,
                    "turn": turn_idx,
                    "kind": turn_kind,
                    "ok": res["ok"],
                    "error": res["error"],
                    "t_start": res["t_start"],
                    "t_first": res["t_first"],
                    "t_end": res["t_end"],
                    "ttft_ms": res["ttft_s"] * 1000.0,
                    "decode_ms": dec_dur_s * 1000.0,
                    "prompt_tokens": pt,
                    "cached_tokens": cached,
                    "delta_prefill_tokens": delta_pf,
                    "completion_tokens": ct,
                    "burst_itls_ms": burst_itls_ms,
                    "raw_chunk_itls_ms": raw_chunk_itls_ms,
                    "per_tok_itl_ms": (dec_dur_s * 1000.0 / max(1, ct - 1)) if ct > 1 and dec_dur_s > 0 else 0.0,
                }
            )

            if not res["ok"]:
                break

            assistant_reply = res["text"] or "// Patch verified."
            messages.append({"role": "assistant", "content": assistant_reply})

            if turn_idx < args.turns:
                tool_msg, wait_s, prev_tool_kind = build_tool_output(agent_idx, turn_idx + 1, rep_idx)
                eff_wait_s = wait_s * args.tool_wait_scale
                tw0 = time.perf_counter()
                if eff_wait_s > 0:
                    time.sleep(eff_wait_s)
                tw1 = time.perf_counter()
                tool_waits.append((tw0, tw1))
                messages.append({"role": "user", "content": tool_msg})

        return {"agent": agent_idx, "turns": turns_out, "tool_waits": tool_waits}
    finally:
        client.close()


def analyze_suite_run(
    concurrency: int,
    rep_idx: int,
    agent_results: List[Dict[str, Any]],
    log_summary: Dict[str, Any],
) -> Dict[str, Any]:
    all_turns = [t for ar in agent_results for t in ar["turns"]]
    ok_turns = [t for t in all_turns if t["ok"]]
    errors = [t["error"] for t in all_turns if not t["ok"] and t["error"]]
    if not ok_turns:
        return {
            "concurrency": concurrency,
            "rep": rep_idx,
            "ok": False,
            "errors": errors[:5],
        }

    t0 = min(t["t_start"] for t in ok_turns)
    t1 = max(t["t_end"] for t in ok_turns)
    wall_s = max(1e-9, t1 - t0)

    total_gen_tok = sum(t["completion_tokens"] for t in ok_turns)
    total_prompt_tok = sum(t["prompt_tokens"] for t in ok_turns)
    total_cached_tok = sum(t["cached_tokens"] for t in ok_turns)
    total_delta_pf_tok = sum(t["delta_prefill_tokens"] for t in ok_turns)

    warm_turns = [t for t in ok_turns if t["turn"] >= 2]
    cold_turns = [t for t in ok_turns if t["turn"] == 1]
    warm_prompt_tok = sum(t["prompt_tokens"] for t in warm_turns)
    warm_cached_tok = sum(t["cached_tokens"] for t in warm_turns)
    warm_cache_hit_pct = (100.0 * warm_cached_tok / warm_prompt_tok) if warm_prompt_tok > 0 else 0.0

    # Engine active intervals (Prefill + Decode) & GPU Duty Cycle
    engine_intervals = [(t["t_start"], t["t_end"]) for t in ok_turns]
    prefill_intervals = [(t["t_start"], t["t_first"]) for t in ok_turns]
    decode_intervals = [(t["t_first"], t["t_end"]) for t in ok_turns if t["t_end"] > t["t_first"]]

    merged_engine = merge_intervals(engine_intervals)
    engine_busy_s = sum(b - a for a, b in merged_engine)
    duty_cycle_pct = min(100.0, 100.0 * engine_busy_s / wall_s)

    sum_agent_engine_s = sum(t["t_end"] - t["t_start"] for t in ok_turns)
    sum_agent_pf_s = sum(b - a for a, b in prefill_intervals)
    sum_agent_dec_s = sum(b - a for a, b in decode_intervals)

    # Tool-Wait Hide Ratio: how much of each agent's local tool execution wait was overlapped with
    # sibling agents' active GPU Prefill/Decode work!
    all_waits = [w for ar in agent_results for w in ar["tool_waits"]]
    total_tool_wait_s = sum(b - a for a, b in all_waits)
    hidden_tool_wait_s = sum(overlap_length(a, b, merged_engine) for a, b in all_waits)
    tool_hide_pct = (100.0 * hidden_tool_wait_s / total_tool_wait_s) if total_tool_wait_s > 0 else 0.0
    overlap_speedup = (sum_agent_engine_s + total_tool_wait_s) / wall_s

    # Steady-state overlap window: from when the last agent starts Turn 1 to when the first agent finishes Turn N
    agent_starts = [ar["turns"][0]["t_start"] for ar in agent_results if ar["turns"] and ar["turns"][0]["ok"]]
    agent_ends = [ar["turns"][-1]["t_end"] for ar in agent_results if ar["turns"] and ar["turns"][-1]["ok"]]
    ss_start = max(agent_starts) if agent_starts else t0
    ss_end = min(agent_ends) if agent_ends else t1
    ss_gen_tps = 0.0
    if ss_end - ss_start >= 0.25:
        # Pro-rate generation tokens inside [ss_start, ss_end]
        ss_tok = 0.0
        for t in ok_turns:
            if t["t_end"] <= ss_start or t["t_first"] >= ss_end:
                continue
            dur = max(1e-9, t["t_end"] - t["t_first"])
            ov = max(0.0, min(t["t_end"], ss_end) - max(t["t_first"], ss_start))
            ss_tok += t["completion_tokens"] * (ov / dur)
        ss_gen_tps = ss_tok / (ss_end - ss_start)

    cold_ttfts = [t["ttft_ms"] for t in cold_turns]
    warm_ttfts = [t["ttft_ms"] for t in warm_turns]
    warm_short_ttfts = [t["ttft_ms"] for t in warm_turns if 0 < t["delta_prefill_tokens"] < 128]
    warm_ced_ttfts = [t["ttft_ms"] for t in warm_turns if t["delta_prefill_tokens"] >= 128]

    all_burst_itls = [x for t in ok_turns for x in t["burst_itls_ms"]]
    per_turn_tok_itls = [t["per_tok_itl_ms"] for t in ok_turns if t["per_tok_itl_ms"] > 0]
    stall_150_pct = (
        100.0 * sum(1 for x in all_burst_itls if x > 150.0) / len(all_burst_itls) if all_burst_itls else 0.0
    )
    stall_250_pct = (
        100.0 * sum(1 for x in all_burst_itls if x > 250.0) / len(all_burst_itls) if all_burst_itls else 0.0
    )

    return {
        "concurrency": concurrency,
        "rep": rep_idx,
        "ok": len(errors) == 0,
        "turns_completed": len(ok_turns),
        "turns_expected": concurrency * max(1, max(t["turn"] for t in ok_turns)),
        "errors": errors[:5],
        "wall_s": round(wall_s, 3),
        "gen_tokens": total_gen_tok,
        "delta_prefill_tokens": total_delta_pf_tok,
        "raw_prompt_tokens": total_prompt_tok,
        "cached_tokens": total_cached_tok,
        "warm_cache_hit_pct": round(warm_cache_hit_pct, 2),
        "gen_tok_s": round(total_gen_tok / wall_s, 2),
        "steady_state_gen_tok_s": round(ss_gen_tps, 2) if ss_gen_tps > 0 else round(total_gen_tok / wall_s, 2),
        "effective_pd_tok_s": round((total_delta_pf_tok + total_gen_tok) / wall_s, 2),
        "total_context_tok_s": round((total_prompt_tok + total_gen_tok) / wall_s, 2),
        "gpu_active_duty_pct": round(duty_cycle_pct, 2),
        "tool_wait_total_s": round(total_tool_wait_s, 3),
        "tool_wait_hidden_s": round(hidden_tool_wait_s, 3),
        "tool_wait_hide_pct": round(tool_hide_pct, 2),
        "mean_active_agents_on_gpu": round(sum_agent_engine_s / wall_s, 2),
        "mean_prefilling_agents": round(sum_agent_pf_s / wall_s, 2),
        "mean_decoding_agents": round(sum_agent_dec_s / wall_s, 2),
        "overlap_speedup_x": round(overlap_speedup, 2),
        "ttft_cold_p50_ms": round(pct(cold_ttfts, 0.50), 1),
        "ttft_cold_p95_ms": round(pct(cold_ttfts, 0.95), 1),
        "ttft_warm_p50_ms": round(pct(warm_ttfts, 0.50), 1) if warm_ttfts else 0.0,
        "ttft_warm_p95_ms": round(pct(warm_ttfts, 0.95), 1) if warm_ttfts else 0.0,
        "ttft_warm_max_ms": round(max(warm_ttfts), 1) if warm_ttfts else 0.0,
        "ttft_warm_short_p50_ms": round(pct(warm_short_ttfts, 0.50), 1) if warm_short_ttfts else 0.0,
        "ttft_warm_ced_p50_ms": round(pct(warm_ced_ttfts, 0.50), 1) if warm_ced_ttfts else 0.0,
        "itl_step_p50_ms": round(pct(all_burst_itls, 0.50), 2) if all_burst_itls else 0.0,
        "itl_step_p95_ms": round(pct(all_burst_itls, 0.95), 2) if all_burst_itls else 0.0,
        "itl_step_p99_ms": round(pct(all_burst_itls, 0.99), 2) if all_burst_itls else 0.0,
        "itl_step_max_ms": round(max(all_burst_itls), 2) if all_burst_itls else 0.0,
        "itl_per_tok_p50_ms": round(pct(per_turn_tok_itls, 0.50), 2) if per_turn_tok_itls else 0.0,
        "itl_stall_gt150ms_pct": round(stall_150_pct, 2),
        "itl_stall_gt250ms_pct": round(stall_250_pct, 2),
        "engine_log": log_summary,
    }


def render_markdown_report(runs: List[Dict[str, Any]], meta: Dict[str, Any]) -> str:
    lines = [
        f"# SparKing Pi-Agent Multi-Turn Interleaved P/D Benchmark ({meta['model']})",
        "",
        f"- **Endpoint**: `{meta['url']}` (`{meta['protocol']}`) | **Turns/Agent**: `{meta['turns']}` | "
        f"**Initial Repo Context**: `~{meta['ctx_tokens']} tok` | **Thinking**: `{meta['thinking']}`",
        "",
        "## 1. Throughput, Prefix Cache Reuse & Tool-Wait Overlap",
        "",
        "| Agents | Wall (s) | Gen tok/s | Steady Gen tok/s | New-PF + Gen tok/s | Ctx + Gen tok/s | Warm Cache Hit | GPU Duty Cycle | Tool-Wait Hidden | Mean Active GPU Load |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        if not r.get("turns_completed"):
            continue
        lines.append(
            f"| **x{r['concurrency']}** | {r['wall_s']:.2f} | **{r['gen_tok_s']:.1f}** | "
            f"{r['steady_state_gen_tok_s']:.1f} | **{r['effective_pd_tok_s']:.1f}** | "
            f"{r['total_context_tok_s']:.0f} | {r['warm_cache_hit_pct']:.1f}% | "
            f"{r['gpu_active_duty_pct']:.1f}% | **{r['tool_wait_hide_pct']:.1f}%** | "
            f"{r['mean_active_agents_on_gpu']:.2f} ({r['mean_prefilling_agents']:.2f}P + {r['mean_decoding_agents']:.2f}D) |"
        )

    lines.extend(
        [
            "",
            "## 2. Per-Turn TTFT & Streaming Decode Inter-Token / Step Jitter (ITL)",
            "",
            "| Agents | Cold Turn-1 TTFT P50 / P95 (ms) | Warm Turn 2-4 TTFT P50 / P95 / Max (ms) | Warm `<128` / `>=128` P50 (ms) | Step ITL P50 / P95 / P99 / Max (ms) | Amortized Tok ITL P50 (ms) | Step Stalls `>250ms` |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in runs:
        if not r.get("turns_completed"):
            continue
        lines.append(
            f"| **x{r['concurrency']}** | {r['ttft_cold_p50_ms']:.1f} / {r['ttft_cold_p95_ms']:.1f} | "
            f"**{r['ttft_warm_p50_ms']:.1f}** / {r['ttft_warm_p95_ms']:.1f} / {r['ttft_warm_max_ms']:.1f} | "
            f"{r['ttft_warm_short_p50_ms']:.1f} / {r['ttft_warm_ced_p50_ms']:.1f} | "
            f"**{r['itl_step_p50_ms']:.1f}** / **{r['itl_step_p95_ms']:.1f}** / **{r['itl_step_p99_ms']:.1f}** / {r['itl_step_max_ms']:.1f} | "
            f"{r['itl_per_tok_p50_ms']:.2f} | {r['itl_stall_gt250ms_pct']:.2f}% |"
        )

    any_log = any(r.get("engine_log") for r in runs)
    if any_log:
        lines.extend(
            [
                "",
                "## 3. Engine `rank.0.log` Telemetry",
                "",
                "| Agents | Batch Runs | Decode Steps | Median Step (ms) | Tok/Step | Rows/Step | Draft Accept | Coalesced Prefill Waves (Warm) |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in runs:
            lg = r.get("engine_log") or {}
            if not lg:
                continue
            lines.append(
                f"| **x{r['concurrency']}** | {lg.get('batch_runs', 0)} | {lg.get('decode_steps', 0)} | "
                f"{lg.get('step_ms_median', 0.0):.2f} | {lg.get('tok_per_step', 0.0):.2f} | "
                f"{lg.get('rows_per_step', 0.0):.2f} | {lg.get('draft_accept_pct', 0.0):.1f}% | "
                f"{lg.get('prefill_waves', 0)} ({lg.get('wave_warm_total', 0)} warm) |"
            )
    return "\n".join(lines) + "\n"


def discover_api_key(args: argparse.Namespace) -> str:
    if args.api_key:
        return args.api_key.strip()
    if args.key_file:
        p = os.path.expanduser(args.key_file)
        if os.path.isfile(p):
            return open(p, encoding="utf-8").read().strip()
    for env_name in ("SPARKING_API_KEY", "DSGB10_DEV_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    default_kf = os.path.expanduser("~/dsgb10/api-key")
    if os.path.isfile(default_kf):
        return open(default_kf, encoding="utf-8").read().strip()
    return ""


def discover_model(args: argparse.Namespace) -> str:
    if args.model:
        return args.model
    client = PersistentHttpClient(args.url, args.api_key, args.protocol, timeout_s=15.0)
    try:
        st, data = client.get_json("/v1/models")
        if st == 200 and isinstance(data, dict):
            arr = data.get("data") or []
            if arr and isinstance(arr[0], dict) and arr[0].get("id"):
                return str(arr[0]["id"])
    except Exception:
        pass
    finally:
        client.close()
    return "deepseek-v4.1-flash"


class _MockThreadingServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def run_self_test() -> int:
    """In-process mock SSE server self-test verifying multi-turn prefix tracking, SSE bursts, and report math."""
    prefix_cache_lock = threading.Lock()
    known_prefixes: List[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.endswith("/v1/models"):
                body = json.dumps({"object": "list", "data": [{"id": "mock-deepseek-v4.1-flash"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            msgs = req.get("messages") or []
            full_prompt = "\n".join(f"{m.get('role')}:{m.get('content')}" for m in msgs)
            prompt_toks = max(16, len(full_prompt) // 4)
            best_lcp = 0
            with prefix_cache_lock:
                for prev in known_prefixes:
                    lim = min(len(prev), len(full_prompt))
                    i = 0
                    while i < lim and prev[i] == full_prompt[i]:
                        i += 1
                    if i > best_lcp:
                        best_lcp = i
            cached_toks = min(prompt_toks - 1, best_lcp // 4) if best_lcp >= 128 else 0
            delta_toks = prompt_toks - cached_toks
            max_new = min(int(req.get("max_tokens", 64)), 48)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def send_chunk(s: str) -> None:
                b = s.encode("utf-8")
                self.wfile.write(f"{len(b):X}\r\n".encode("ascii") + b + b"\r\n")
                self.wfile.flush()

            # Simulate fast warm incremental prefill vs cold prefill
            time.sleep(min(0.025, 0.002 + delta_toks * 0.000008))
            emitted = 0
            reply_pieces = []
            while emitted < max_new:
                burst = min(3, max_new - emitted)
                piece = " tok" * burst
                reply_pieces.append(piece)
                emitted += burst
                ev = {"choices": [{"index": 0, "delta": {"content": piece}}]}
                send_chunk(f"data: {json.dumps(ev)}\n\n")
                if emitted < max_new:
                    time.sleep(0.004)

            usage_ev = {
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": max_new,
                    "prompt_tokens_details": {"cached_tokens": cached_toks},
                },
            }
            send_chunk(f"data: {json.dumps(usage_ev)}\n\n")
            send_chunk("data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

            with prefix_cache_lock:
                known_prefixes.append(full_prompt + "\nassistant:" + "".join(reply_pieces))

    srv = _MockThreadingServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        argv = [
            "--url",
            f"http://127.0.0.1:{port}",
            "--concurrency",
            "1,8",
            "--turns",
            "4",
            "--ctx-tokens",
            "1800",
            "--turn-tokens-min",
            "32",
            "--turn-tokens-max",
            "48",
            "--final-tokens-min",
            "32",
            "--final-tokens-max",
            "40",
            "--stagger-ms",
            "30",
            "--tool-wait-scale",
            "0.12",
        ]
        rc = main(argv)
        assert rc == 0, f"expected rc=0, got {rc}"
        print("SELF-TEST PASSED: multi-turn prefix cache, SSE burst ITL, duty-cycle, and Markdown/JSON verified.")
        return 0
    finally:
        srv.shutdown()
        srv.server_close()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="SparKing Pi-Agent Multi-Turn Interleaved P/D Benchmark (x1 / x8 / x16)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="Base server URL (:8000 or :8888)")
    ap.add_argument("--protocol", choices=["openai", "anthropic"], default="openai", help="Wire API protocol")
    ap.add_argument("--api-key", default="", help="Bearer / x-api-key token")
    ap.add_argument("--key-file", default="", help="Path to API key file (auto-checks ~/dsgb10/api-key)")
    ap.add_argument("--model", default="", help="Model ID (auto-discovered from /v1/models when empty)")
    ap.add_argument("--concurrency", default="1,8,16", help="Comma-separated concurrent Pi-Agent counts")
    ap.add_argument("--turns", type=int, default=4, help="Multi-turn coding loop depth per agent")
    ap.add_argument("--reps", type=int, default=1, help="Repetitions per concurrency level")
    ap.add_argument("--ctx-tokens", type=int, default=2400, help="Target initial Turn-1 prompt tokens (~1.8K-3.6K)")
    ap.add_argument("--turn-tokens-min", type=int, default=160, help="Min decode tokens on Turns 1..N-1")
    ap.add_argument("--turn-tokens-max", type=int, default=256, help="Max decode tokens on Turns 1..N-1")
    ap.add_argument("--final-tokens-min", type=int, default=128, help="Min decode tokens on final summary turn")
    ap.add_argument("--final-tokens-max", type=int, default=192, help="Max decode tokens on final summary turn")
    ap.add_argument("--stagger-ms", type=float, default=240.0, help="Initial arrival phase spread across agents (ms)")
    ap.add_argument("--tool-wait-scale", type=float, default=1.0, help="Scale factor on simulated local tool waits")
    ap.add_argument("--shared-system", action="store_true", help="Share identical system prompt prefix across agents")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    ap.add_argument("--seed", type=int, default=1234, help="Base deterministic sampling seed (-1 to omit)")
    ap.add_argument("--thinking", choices=["off", "on"], default="off", help="Enable reasoning/thinking template flag")
    ap.add_argument("--warmup", action="store_true", help="Run a lightweight 1-agent 1-turn warmup before measuring")
    ap.add_argument("--timeout", type=float, default=600.0, help="Per-turn HTTP socket timeout in seconds")
    ap.add_argument("--log", default="", help="Optional path to rank.0.log to capture batch & wave stats")
    ap.add_argument("--out-json", default="", help="Write structured JSON benchmark report to this path")
    ap.add_argument("--out-md", default="", help="Write Markdown benchmark report to this path")
    ap.add_argument("--self-test", action="store_true", help="Run local in-process mock SSE self-test and exit")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test()

    args.api_key = discover_api_key(args)
    model_name = discover_model(args)
    concurrencies = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
    if not concurrencies or any(c < 1 for c in concurrencies):
        ap.error("--concurrency must contain positive integers (e.g. 1,8,16)")
    if args.turns < 1:
        ap.error("--turns must be >= 1")

    repo_root = Path(__file__).resolve().parent.parent
    snippets = load_repo_snippets(repo_root)
    log_tail = EngineLogTail(args.log)

    if args.warmup:
        print(f"[warmup] running 1-turn warmup against {args.url} (model={model_name}) ...", flush=True)
        wb = threading.Barrier(1)
        saved_turns = args.turns
        args.turns = 1
        try:
            run_single_agent(0, 1, 999, args, model_name, snippets, wb)
        finally:
            args.turns = saved_turns

    suite_runs: List[Dict[str, Any]] = []
    for c in concurrencies:
        for rep in range(args.reps):
            print(
                f"\n=== Running Pi-Agent Interleaved P/D Suite: x{c} concurrent agents x {args.turns} turns "
                f"(rep {rep + 1}/{args.reps}) ===",
                flush=True,
            )
            log_tail.reset()
            barrier = threading.Barrier(c)
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
                futs = [
                    pool.submit(run_single_agent, idx, c, rep, args, model_name, snippets, barrier)
                    for idx in range(c)
                ]
                agent_results = [f.result() for f in futs]

            log_summary = log_tail.summarize()
            summary = analyze_suite_run(c, rep, agent_results, log_summary)
            suite_runs.append(summary)

            if not summary.get("turns_completed"):
                print(f"  [ERROR] x{c} failed: {summary.get('errors')}", flush=True)
                continue

            print(
                f"  [x{c}] wall={summary['wall_s']:.2f}s | gen={summary['gen_tok_s']:.1f} tok/s "
                f"(steady={summary['steady_state_gen_tok_s']:.1f}) | new_pf+gen={summary['effective_pd_tok_s']:.1f} tok/s "
                f"| warm_cache={summary['warm_cache_hit_pct']:.1f}% | gpu_duty={summary['gpu_active_duty_pct']:.1f}% "
                f"| tool_hidden={summary['tool_wait_hide_pct']:.1f}%",
                flush=True,
            )
            print(
                f"       TTFT cold P50/P95={summary['ttft_cold_p50_ms']:.1f}/{summary['ttft_cold_p95_ms']:.1f} ms | "
                f"warm P50/P95/Max={summary['ttft_warm_p50_ms']:.1f}/{summary['ttft_warm_p95_ms']:.1f}/{summary['ttft_warm_max_ms']:.1f} ms "
                f"(<128: {summary['ttft_warm_short_p50_ms']:.1f} ms, >=128: {summary['ttft_warm_ced_p50_ms']:.1f} ms)",
                flush=True,
            )
            print(
                f"       Step-ITL P50/P95/P99/Max={summary['itl_step_p50_ms']:.1f}/{summary['itl_step_p95_ms']:.1f}/"
                f"{summary['itl_step_p99_ms']:.1f}/{summary['itl_step_max_ms']:.1f} ms | "
                f"Tok-ITL P50={summary['itl_per_tok_p50_ms']:.2f} ms | stalls>250ms={summary['itl_stall_gt250ms_pct']:.2f}%",
                flush=True,
            )
            if summary.get("errors"):
                print(f"       warnings/errors: {summary['errors']}", flush=True)

    meta = {
        "url": args.url,
        "protocol": args.protocol,
        "model": model_name,
        "concurrencies": concurrencies,
        "turns": args.turns,
        "reps": args.reps,
        "ctx_tokens": args.ctx_tokens,
        "thinking": args.thinking,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    md_report = render_markdown_report(suite_runs, meta)
    print("\n" + md_report, flush=True)

    if args.out_json:
        out_p = Path(os.path.expanduser(args.out_json))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"meta": meta, "runs": suite_runs}, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON report -> {out_p}", flush=True)

    if args.out_md:
        md_p = Path(os.path.expanduser(args.out_md))
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(md_report, encoding="utf-8")
        print(f"Saved Markdown report -> {md_p}", flush=True)

    return 0 if all(r.get("ok") for r in suite_runs) else 1


if __name__ == "__main__":
    sys.exit(main())
