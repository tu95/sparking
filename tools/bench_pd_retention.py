#!/usr/bin/env python3
"""
P/D Coexistence Retention Benchmark for Colocated LLM Serving (sparking / 4x DGX Spark).

Quantifies Prefill/Decode mutual interference under mixed scheduling:
  1. Pure Background Decode baseline (B = 4, 8 concurrent streams, steady-state window)
  2. Pure Cold Prefill baseline (L = 4K, 16K, 64K tokens, strict cached_tokens == 0)
  3. Mixed P/D Shock Injection (B steady Decode streams + K consecutive cold Prefill shocks)

Reported per (B, L) cell over the exact Prefill-active overlap intervals:
  - D-Retention (%)   = 100 * D_mixed / D_pure
  - P-Retention (%)   = 100 * P_mixed / P_pure
  - Coexistence Sum   = D-Retention + P-Retention (% of ideal zero-overhead time-share)
  - Step-ITL P50 / P95 / P99 / Max Stall (ms), Stall >250ms (%)
  - Mixed Goodput SLO pass check (TTFT & ITL)
"""
import argparse
import concurrent.futures
import json
import math
import os
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid

BG_TOPICS = [
    ("cpp_ring", "C++20 lock-free SPSC/MPMC ring buffers, memory ordering, cache-line false sharing, and NUMA pinning"),
    ("rdma_roce", "InfiniBand and ConnectX-7 RoCEv2 verbs, QP state machines, ECN/DCQCN congestion control, and inline RDMA writes"),
    ("cuda_mma", "NVIDIA Blackwell sm_121a PTX mma.sync block-scaled MXFP4/MXFP8 instructions, TMA descriptors, and warp specialization"),
    ("linux_io", "Linux io_uring submission/completion rings, registered fixed buffers, O_DIRECT NVMe queuing, and page-cache bypass"),
    ("kv_paging", "Paged KV-cache allocators, radix prefix trees, sliding-window ring buffers, and multi-tier RAM/NVMe spilling"),
    ("spec_dec", "Speculative decoding draft verification, tree attention masks, suffix-automaton copy drafting, and rejection sampling"),
    ("dist_tp", "Tensor-parallel all-reduce and reduce-scatter ring collectives, overlap pipelining, and credit-based flow control"),
    ("sys_sec", "Linux C++20 service hardening, seccomp-bpf filters, PIE/RELRO/PAC/BTI, constant-time auth, and SSRF defense"),
]


def make_bg_prompt(idx: int, nonce: str) -> str:
    tag, topic = BG_TOPICS[idx % len(BG_TOPICS)]
    return (
        f"[BG_RUN={nonce} STREAM={idx} TOPIC={tag}]\n"
        f"Write an exhaustive, uninterrupted 30-section engineering reference manual on {topic}. "
        f"Number every section clearly from Section 1 through Section 30. "
        f"For each section, include 5 detailed technical paragraphs covering hardware mechanics, "
        f"exact data structures, failure modes, and a concise C++ or shell snippet. "
        f"Do not summarize, abbreviate, or stop early."
    )


def make_shock_prompt(target_tokens: int, nonce: str, tok_fn=None) -> str:
    header = (
        f"// COLD_PREFILL_SHOCK_NONCE={nonce} TARGET_TOKENS={target_tokens}\n"
        f"// Below is a unique synthetic multi-module systems trace and source archive.\n"
        f"// Read the entire archive carefully, then answer ONLY with the single line: ACK {nonce[:8]}.\n\n"
    )
    footer = f"\n// END_OF_ARCHIVE_{nonce}\nRespond ONLY with: ACK {nonce[:8]}\n"

    def make_block(i: int) -> str:
        h = (i * 2654435761 + int(nonce[:8], 16)) & 0xFFFFFFFF
        return (
            f"namespace mod_{i:05d}_{h & 0xFFFF:04x} {{\n"
            f"struct TelemetryPacket_{i:05d} {{\n"
            f"  uint64_t seq = {i * 17 + (h & 255)};\n"
            f"  uint32_t rank_mask = 0x{(h >> 8) & 0xFFFF:04x}u;\n"
            f"  float latency_ms = {((h % 997) / 10.0):.1f}f;\n"
            f"  const char* tag = \"rk{(i % 4)}_op{(h % 31)}_slot{(i * 7) % 64}\";\n"
            f"}};\n"
            f"inline uint64_t eval_step_{i:05d}(uint64_t acc, uint32_t credits) {{\n"
            f"  const uint64_t mixed = (acc ^ 0x{h:08x}ull) + uint64_t(credits * {3 + (i % 13)}u);\n"
            f"  return (mixed >> {(i % 7) + 1}) | (mixed << {63 - (i % 7)});\n"
            f"}}\n"
            f"}}  // namespace mod_{i:05d}\n"
        )

    sample = make_block(1)
    if tok_fn is not None:
        base_t = tok_fn(header + footer)
        blk_t = max(1, tok_fn(sample))
        n_blocks = max(1, int((target_tokens - base_t) / blk_t))
        blocks = [make_block(i) for i in range(n_blocks)]
        text = header + "".join(blocks) + footer
        cur_t = tok_fn(text)
        i = n_blocks
        while cur_t < target_tokens - blk_t:
            add = max(1, int((target_tokens - cur_t) / blk_t))
            for _ in range(add):
                blocks.append(make_block(i))
                i += 1
            text = header + "".join(blocks) + footer
            cur_t = tok_fn(text)
        while cur_t > target_tokens + blk_t and len(blocks) > 1:
            drop = max(1, int((cur_t - target_tokens) / blk_t))
            blocks = blocks[:-min(drop, len(blocks) - 1)]
            text = header + "".join(blocks) + footer
            cur_t = tok_fn(text)
        return text

    # Fallback heuristic (~3.55 chars/token for C++ code with hex/numbers)
    chars_per_tok = 3.55
    need_chars = max(512, int(target_tokens * chars_per_tok) - len(header) - len(footer))
    n_blocks = max(1, need_chars // len(sample))
    return header + "".join(make_block(i) for i in range(n_blocks)) + footer


def load_tokenizer_fn(tok_path: str):
    if not tok_path or not os.path.exists(tok_path):
        return None
    try:
        from tokenizers import Tokenizer  # type: ignore
        tk = Tokenizer.from_file(tok_path)
        return lambda s: len(tk.encode(s).ids)
    except Exception:
        return None


def validate_http_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid HTTP(S) URL: {url!r}")
    return url.rstrip("/")


def stream_chat(
    url: str,
    key: str,
    model: str,
    prompt: str,
    max_tokens: int,
    on_first_tok=None,
    timeout: float = 300.0,
):
    base_url = validate_http_url(url)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    t0 = time.perf_counter()
    t_first = None
    events = []  # list of (timestamp, n_chars) AFTER first token
    usage = None
    first_chars = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if isinstance(obj, dict) and obj.get("error"):
                raise RuntimeError(f"Server returned SSE error: {obj['error']}")
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices", [])
            if ch:
                delta = ch[0].get("delta", {})
                txt = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if txt:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                        first_chars = len(txt)
                        if on_first_tok is not None:
                            on_first_tok(now)
                    else:
                        events.append((now, len(txt)))
    t_end = time.perf_counter()
    if t_first is None:
        raise RuntimeError("Stream ended without emitting any token (t_first is None)")
    u = usage or {}
    ptok = int(u.get("prompt_tokens", 0) or 0)
    ctok = int(u.get("completion_tokens", 0) or 0)
    pdet = u.get("prompt_tokens_details") or {}
    cached = int(pdet.get("cached_tokens", u.get("cached_tokens", 0)) or 0)

    # Assign exact per-event token weights summing to max(0, ctok - 1)
    dec_tok = max(0, ctok - 1)
    if events and dec_tok > 0:
        if abs(len(events) - dec_tok) <= 2:
            scale = dec_tok / len(events)
            weighted = [(ts, scale) for ts, _ in events]
        else:
            tot_c = sum(c for _, c in events)
            weighted = [(ts, dec_tok * (c / tot_c)) for ts, c in events] if tot_c > 0 else []
    else:
        weighted = []

    return {
        "t0": t0,
        "t_first": t_first or t_end,
        "t_end": t_end,
        "ttft_ms": ((t_first or t_end) - t0) * 1000.0,
        "prompt_tokens": ptok,
        "cached_tokens": cached,
        "comp_tokens": ctok,
        "first_chars": first_chars,
        "events": weighted,  # [(ts, tok_weight)]
    }


def extract_step_gaps(t_first: float, events, burst_ms: float = 2.0):
    """Merge speculative burst tokens (< burst_ms apart) into step timestamps; return [(t_prev, t_curr, dt_ms)]."""
    if not events:
        return []
    steps = [t_first]
    last = t_first
    for ts, _ in events:
        if (ts - last) * 1000.0 >= burst_ms:
            steps.append(ts)
            last = ts
        else:
            # Update end of current burst? Keep burst arrival start for true step-to-step cadence
            pass
    gaps = []
    for i in range(1, len(steps)):
        gaps.append((steps[i - 1], steps[i], (steps[i] - steps[i - 1]) * 1000.0))
    return gaps


def pct(vals, p: float) -> float:
    if not vals:
        return 0.0
    sv = sorted(vals)
    idx = (len(sv) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(sv) - 1, lo + 1)
    frac = idx - lo
    return sv[lo] * (1.0 - frac) + sv[hi] * frac


def measure_pure_decode(url: str, key: str, model: str, conc: int, max_tokens: int, run_nonce: str):
    prompts = [make_bg_prompt(i, f"{run_nonce}_d{conc}_{i}") for i in range(conc)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [ex.submit(stream_chat, url, key, model, p, max_tokens) for p in prompts]
        outs = [f.result() for f in futs]

    # Steady window where ALL `conc` streams are simultaneously decoding
    t_win0 = max(o["t_first"] for o in outs) + 0.25
    t_win1 = min(o["t_end"] for o in outs) - 0.10
    if t_win1 <= t_win0 + 0.5:
        t_win0 = max(o["t_first"] for o in outs)
        t_win1 = min(o["t_end"] for o in outs)
    win_s = max(t_win1 - t_win0, 1e-6)

    tok_in_win = 0.0
    itls = []
    for o in outs:
        for ts, w in o["events"]:
            if t_win0 <= ts <= t_win1:
                tok_in_win += w
        for tp, tc, dt in extract_step_gaps(o["t_first"], o["events"]):
            if tc >= t_win0 and tp <= t_win1:
                itls.append(dt)

    d_pure = tok_in_win / win_s
    return {
        "conc": conc,
        "steady_win_s": round(win_s, 3),
        "d_pure_tok_s": round(d_pure, 2),
        "min_comp_tokens": min(o["comp_tokens"] for o in outs),
        "itl_p50_ms": round(pct(itls, 50), 1),
        "itl_p95_ms": round(pct(itls, 95), 1),
        "itl_p99_ms": round(pct(itls, 99), 1),
        "itl_max_ms": round(max(itls) if itls else 0.0, 1),
        "stall_gt250_pct": round(100.0 * sum(1 for x in itls if x > 250.0) / max(len(itls), 1), 2),
    }


def measure_pure_prefill(url: str, key: str, model: str, target_tok: int, shots: int, run_nonce: str, tok_fn):
    recs = []
    for s in range(shots):
        nonce = uuid.uuid4().hex
        prompt = make_shock_prompt(target_tok, nonce, tok_fn)
        o = stream_chat(url, key, model, prompt, max_tokens=8)
        ptps = o["prompt_tokens"] / max(o["ttft_ms"] / 1000.0, 1e-6)
        recs.append({
            "prompt_tokens": o["prompt_tokens"],
            "cached_tokens": o["cached_tokens"],
            "ttft_ms": round(o["ttft_ms"], 1),
            "p_tok_s": round(ptps, 1),
        })
    tot_ptok = sum(r["prompt_tokens"] for r in recs)
    tot_s = sum(r["ttft_ms"] / 1000.0 for r in recs)
    max_cached = max(r["cached_tokens"] for r in recs)
    return {
        "target_tok": target_tok,
        "shots": shots,
        "avg_prompt_tokens": round(tot_ptok / shots),
        "max_cached_tokens": max_cached,
        "avg_ttft_ms": round((tot_s / shots) * 1000.0, 1),
        "p_pure_tok_s": round(tot_ptok / max(tot_s, 1e-6), 1),
        "runs": recs,
    }


def measure_mixed_cell(
    url: str,
    key: str,
    model: str,
    bg_conc: int,
    bg_max_tokens: int,
    shock_tok: int,
    shock_shots: int,
    d_pure_tok_s: float,
    p_pure_tok_s: float,
    run_nonce: str,
    tok_fn,
):
    # Pre-generate all shock prompts BEFORE starting background streams so zero CPU time is spent during overlap
    shock_prompts = [make_shock_prompt(shock_tok, uuid.uuid4().hex, tok_fn) for _ in range(shock_shots)]
    bg_prompts = [make_bg_prompt(i, f"{run_nonce}_m{bg_conc}_{shock_tok}_{i}") for i in range(bg_conc)]

    ready_cnt = 0
    ready_lock = threading.Lock()
    all_ready = threading.Event()
    bg_err = []

    def on_first(_ts):
        nonlocal ready_cnt
        with ready_lock:
            ready_cnt += 1
            if ready_cnt >= bg_conc:
                all_ready.set()

    def run_bg(prompt_text):
        try:
            return stream_chat(url, key, model, prompt_text, bg_max_tokens, on_first)
        except Exception as exc:
            with ready_lock:
                bg_err.append(exc)
                all_ready.set()
            raise

    with concurrent.futures.ThreadPoolExecutor(max_workers=bg_conc + 1) as ex:
        bg_futs = [ex.submit(run_bg, p) for p in bg_prompts]
        if not all_ready.wait(timeout=120.0):
            raise RuntimeError(f"Background streams did not reach first token (ready={ready_cnt}/{bg_conc})")
        if bg_err:
            raise RuntimeError(f"Background stream failed before shock injection: {bg_err[0]}") from bg_err[0]

        # Let background decode settle into steady state before injecting Prefill shocks
        time.sleep(0.75)

        shock_outs = []
        intervals = []  # exact Prefill-active intervals [(t_req_start, t_first_tok)]
        for s_idx, sp in enumerate(shock_prompts):
            o = stream_chat(url, key, model, sp, max_tokens=8)
            shock_outs.append(o)
            intervals.append((o["t0"], o["t_first"]))
            # Tiny breath (150ms) between consecutive shocks so decode stays cleanly observable
            if s_idx + 1 < shock_shots:
                time.sleep(0.15)

        bg_outs = [f.result() for f in bg_futs]

    # Verify all background streams stayed alive across the entire shock window
    t_first_shock = intervals[0][0]
    t_last_shock = intervals[-1][1]
    alive_all = sum(1 for o in bg_outs if o["t_first"] < t_first_shock and o["t_end"] > t_last_shock)

    # Exact Prefill-active overlap metrics
    tot_p_tok = sum(o["prompt_tokens"] for o in shock_outs)
    tot_p_s = sum(max(t1 - t0, 1e-6) for t0, t1 in intervals)
    max_cached = max(o["cached_tokens"] for o in shock_outs)
    p_mixed = tot_p_tok / max(tot_p_s, 1e-6)
    p_ret = 100.0 * p_mixed / max(p_pure_tok_s, 1e-6)

    # Exact background Decode tokens emitted strictly inside the Prefill-active intervals
    d_tok_overlap = 0.0
    itls_overlap = []
    for o in bg_outs:
        for ts, w in o["events"]:
            if any(t0 <= ts <= t1 for t0, t1 in intervals):
                d_tok_overlap += w
        for tp, tc, dt in extract_step_gaps(o["t_first"], o["events"]):
            if any(tc >= t0 and tp <= t1 for t0, t1 in intervals):
                itls_overlap.append(dt)

    d_mixed = d_tok_overlap / max(tot_p_s, 1e-6)
    d_ret = 100.0 * d_mixed / max(d_pure_tok_s, 1e-6)
    coex_sum = d_ret + p_ret

    # Also compute full shock-span [t_first_shock, t_last_shock] average metrics
    span_s = max(t_last_shock - t_first_shock, 1e-6)
    d_tok_span = sum(
        w for o in bg_outs for ts, w in o["events"] if t_first_shock <= ts <= t_last_shock
    )
    d_span_tps = d_tok_span / span_s

    return {
        "bg_conc": bg_conc,
        "shock_target_tok": shock_tok,
        "shock_shots": shock_shots,
        "shock_avg_prompt_tok": round(tot_p_tok / shock_shots),
        "shock_max_cached": max_cached,
        "bg_alive_throughout": f"{alive_all}/{bg_conc}",
        "overlap_s": round(tot_p_s, 3),
        "d_pure_tok_s": d_pure_tok_s,
        "d_mixed_tok_s": round(d_mixed, 2),
        "d_span_tok_s": round(d_span_tps, 2),
        "d_retention_pct": round(d_ret, 1),
        "p_pure_tok_s": p_pure_tok_s,
        "p_mixed_tok_s": round(p_mixed, 1),
        "p_retention_pct": round(p_ret, 1),
        "coexistence_sum_pct": round(coex_sum, 1),
        "shock_avg_ttft_ms": round((tot_p_s / shock_shots) * 1000.0, 1),
        "itl_p50_ms": round(pct(itls_overlap, 50), 1),
        "itl_p95_ms": round(pct(itls_overlap, 95), 1),
        "itl_p99_ms": round(pct(itls_overlap, 99), 1),
        "max_stall_ms": round(max(itls_overlap) if itls_overlap else 0.0, 1),
        "stall_gt250_pct": round(
            100.0 * sum(1 for x in itls_overlap if x > 250.0) / max(len(itls_overlap), 1), 2
        ),
        "n_step_samples": len(itls_overlap),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:18761")
    ap.add_argument("--key-file", default=os.path.expanduser("~/dsgb10/api-key"))
    ap.add_argument("--model", default="deepseek-v4.1-flash-uncensored")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--bg-concs", default="4,8")
    ap.add_argument("--shocks", default="4096:3,16384:2,65536:1")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    validate_http_url(args.url)
    key = ""
    if args.key_file and os.path.exists(args.key_file):
        with open(args.key_file, "r", encoding="utf-8") as kf:
            key = kf.read().strip()
    elif os.environ.get("DSGB10_API_KEY"):
        key = os.environ["DSGB10_API_KEY"].strip()
    elif args.key_file:
        raise FileNotFoundError(f"API key file not found: {args.key_file}")

    tok_path = args.tokenizer
    if not tok_path:
        for cand in (
            os.path.join(os.environ.get("CKPT", ""), "tokenizer.json") if os.environ.get("CKPT") else "",
            os.path.expanduser("~/dsgb10/weights/tokenizer.json"),
        ):
            if cand and os.path.exists(cand):
                tok_path = cand
                break
    tok_fn = load_tokenizer_fn(tok_path)
    run_nonce = uuid.uuid4().hex[:8]

    bg_concs = [int(x) for x in args.bg_concs.split(",") if x.strip()]
    if not bg_concs or any(b <= 0 for b in bg_concs):
        raise ValueError(f"--bg-concs must contain positive integers, got: {args.bg_concs!r}")
    shocks = []
    for item in args.shocks.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid --shocks entry (expected TOKENS:SHOTS): {item!r}")
        t_s, n_s = item.split(":", 1)
        tok_n, shot_n = int(t_s), int(n_s)
        if tok_n <= 0 or shot_n <= 0:
            raise ValueError(f"--shocks tokens and shots must be > 0, got: {item!r}")
        shocks.append((tok_n, shot_n))
    if not shocks:
        raise ValueError("--shocks must contain at least one TOKENS:SHOTS entry")

    print(f"=== [{args.tag}] P/D COEXISTENCE RETENTION BENCHMARK ({args.url}, tok_fn={'exact' if tok_fn else 'heuristic'}) ===", flush=True)

    # 1. Pure Decode baselines
    pure_d = {}
    for b in bg_concs:
        r = measure_pure_decode(args.url, key, args.model, b, max_tokens=384, run_nonce=run_nonce)
        pure_d[str(b)] = r
        print(
            f"  [PURE DECODE c={b}] D_pure={r['d_pure_tok_s']:.2f} tok/s (win={r['steady_win_s']}s, min_tok={r['min_comp_tokens']}) "
            f"| ITL P50/P95/P99/Max={r['itl_p50_ms']}/{r['itl_p95_ms']}/{r['itl_p99_ms']}/{r['itl_max_ms']} ms | stall>250={r['stall_gt250_pct']}%",
            flush=True,
        )

    # 2. Pure Cold Prefill baselines
    pure_p = {}
    for target_tok, shots in shocks:
        p_shots = 2 if target_tok <= 16384 else 1
        r = measure_pure_prefill(args.url, key, args.model, target_tok, p_shots, run_nonce, tok_fn)
        pure_p[str(target_tok)] = r
        print(
            f"  [PURE PREFILL {target_tok//1024}K] P_pure={r['p_pure_tok_s']:.1f} tok/s "
            f"(avg_tok={r['avg_prompt_tokens']}, cached={r['max_cached_tokens']}, avg_TTFT={r['avg_ttft_ms']} ms)",
            flush=True,
        )

    # 3. Mixed P/D Shock Injection matrix
    cells = []
    for b in bg_concs:
        d_base = pure_d[str(b)]["d_pure_tok_s"]
        for target_tok, shots in shocks:
            p_base = pure_p[str(target_tok)]["p_pure_tok_s"]
            # Ensure background streams easily outlive even a 64K shock
            bg_max = 640 if target_tok <= 16384 else 1024
            c = measure_mixed_cell(
                args.url, key, args.model, b, bg_max, target_tok, shots, d_base, p_base, run_nonce, tok_fn
            )
            cells.append(c)
            print(
                f"  [MIXED c={b} + {target_tok//1024}K×{shots}] alive={c['bg_alive_throughout']} cached={c['shock_max_cached']} | "
                f"D={c['d_mixed_tok_s']:.1f}/{d_base:.1f} ({c['d_retention_pct']:.1f}%) | "
                f"P={c['p_mixed_tok_s']:.0f}/{p_base:.0f} ({c['p_retention_pct']:.1f}%) | "
                f"D+P={c['coexistence_sum_pct']:.1f}% | "
                f"TTFT={c['shock_avg_ttft_ms']}ms | ITL P95/P99/Max={c['itl_p95_ms']}/{c['itl_p99_ms']}/{c['max_stall_ms']} ms | stall>250={c['stall_gt250_pct']}%",
                flush=True,
            )

    res = {
        "tag": args.tag,
        "url": args.url,
        "pure_decode": pure_d,
        "pure_prefill": pure_p,
        "mixed_cells": cells,
    }
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved P/D retention report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
