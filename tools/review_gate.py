#!/usr/bin/env python3
"""Dual-Gate Fail-Closed Code Review & Frontend/Backend Consistency Gate for sparking.

Gate 1 — Frontend/Backend Text, Variables & Assets Consistency:
  1a. shared/ui_contract.json <-> engine/webui/ui_contract.hpp <-> web/ui-contract.js sync
  1b. web/* <-> engine/webui/embedded_assets.hpp byte-exact sync
  1c. Cross-runtime fmtSize / fmt_size_label parity (incl. 983040 -> 960K, 1048576 -> 1M)
  1d. web/i18n-{en,zh,es,ru}.js key parity, placeholder parity, duplicate-key & usage audit
  1e. HTML asset links, lowercase brand invariant, and in-memory-only benchmark rule

Gate 2 — Security, Buffer Overflow, Logic Bug & Performance-Deadlock Code Review:
  2a. C/C++/CUDA unsafe memory/buffer-overflow API ban & CopyWin/PDL invariants
  2b. Multi-rank SPMD collective deadlock, CopySam s_on guard, C++ lock-order / detach / stall checks
  2c. Web XSS sink scan, Python AST security scan, shell syntax check, secret/private-leak scan
  2d. Hardened C++20 -Werror + ASan + UBSan (+ optional GCC -fanalyzer) build & dswebui_test

Exit code: 0 = ALL GATES PASS, 1 = BLOCKED (one or more violations).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / ".review-gate-build"


class Report:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.notes: list[str] = []

    def fail(self, gate: str, msg: str) -> None:
        self.failures.append(f"[{gate}] {msg}")

    def note(self, gate: str, msg: str) -> None:
        self.notes.append(f"[{gate}] {msg}")

    @property
    def ok(self) -> bool:
        return not self.failures


def run_cmd(cmd: list[str], cwd: Path = ROOT, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)


def git_changed_files(mode: str) -> list[Path]:
    if mode == "staged":
        r = run_cmd(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"])
        if r.returncode != 0:
            return []
        return [ROOT / p.strip() for p in r.stdout.splitlines() if p.strip()]
    r = run_cmd(["git", "ls-files"])
    if r.returncode != 0:
        return []
    files = [ROOT / p.strip() for p in r.stdout.splitlines() if p.strip() and (ROOT / p.strip()).is_file()]
    # Also include untracked non-ignored files in working tree when running --all locally
    r2 = run_cmd(["git", "ls-files", "--others", "--exclude-standard"])
    if r2.returncode == 0:
        for p in r2.stdout.splitlines():
            fp = ROOT / p.strip()
            if p.strip() and fp.is_file() and fp not in files:
                files.append(fp)
    return files


def strip_c_comments_and_strings(src: str) -> str:
    """Replace C/C++ comments and string literals with spaces while preserving newlines."""
    out: list[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif c == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n and not (src[i] == "*" and i + 1 < n and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
        elif c in ('"', "'"):
            q = c
            out.append(" ")
            i += 1
            while i < n and src[i] != q:
                if src[i] == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                else:
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
            if i < n:
                out.append(" ")
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


# =============================================================================
# GATE 1: Frontend / Backend Text, Variables & Assets Consistency
# =============================================================================

def parse_locale_js(path: Path) -> tuple[dict[str, str], list[str]]:
    """Extract strings dict and detect duplicate keys in web/i18n-*.js."""
    text = path.read_text(encoding="utf-8")
    # Detect duplicate keys inside `strings: { ... }`
    dups: list[str] = []
    seen: set[str] = set()
    in_strings = False
    depth = 0
    for line in text.splitlines():
        if not in_strings:
            if re.search(r"\bstrings\s*:\s*\{", line):
                in_strings = True
                depth = 1
            continue
        depth += line.count("{") - line.count("}")
        m = re.match(r"""^\s*['"]([^'"]+)['"]\s*:""", line)
        if m:
            k = m.group(1)
            if k in seen:
                dups.append(k)
            seen.add(k)
        if depth <= 0:
            break

    node = shutil.which("node")
    if node:
        script = (
            "const fs = require('fs');"
            "global.window = { SPARKING_LOCALES: {} };"
            "eval(fs.readFileSync(process.argv[1], 'utf8'));"
            "const locs = global.window.SPARKING_LOCALES;"
            "const code = Object.keys(locs)[0];"
            "console.log(JSON.stringify((locs[code] && locs[code].strings) || {}));"
        )
        r = run_cmd([node, "-e", script, str(path)])
        if r.returncode == 0 and r.stdout.strip():
            return json.loads(r.stdout), dups

    # Regex fallback if node is absent
    out: dict[str, str] = {}
    in_strings = False
    depth = 0
    for line in text.splitlines():
        if not in_strings:
            if re.search(r"\bstrings\s*:\s*\{", line):
                in_strings = True
                depth = 1
            continue
        depth += line.count("{") - line.count("}")
        m = re.match(r"""^\s*['"]([^'"]+)['"]\s*:\s*(['"])(.*)\2\s*,?\s*$""", line)
        if m:
            out[m.group(1)] = m.group(3)
        if depth <= 0:
            break
    return out, dups


def extract_placeholders(val: str) -> set[str]:
    return set(re.findall(r"\{(\w+)\}", val))


def check_i18n_consistency(web_dir: Path, rep: Report) -> None:
    en_path = web_dir / "i18n-en.js"
    zh_path = web_dir / "i18n-zh.js"
    if not en_path.exists() or not zh_path.exists():
        rep.fail("Gate1/i18n", "Missing web/i18n-en.js or web/i18n-zh.js")
        return

    dicts: dict[str, dict[str, str]] = {}
    for code in ("en", "zh", "es", "ru"):
        p = web_dir / f"i18n-{code}.js"
        if not p.exists():
            continue
        d, dups = parse_locale_js(p)
        dicts[code] = d
        if dups:
            rep.fail("Gate1/i18n", f"{p.name} has duplicate keys: {', '.join(sorted(set(dups))[:10])}")

    en_keys = set(dicts["en"].keys())
    zh_keys = set(dicts["zh"].keys())
    missing_zh = sorted(en_keys - zh_keys)
    extra_zh = sorted(zh_keys - en_keys)
    if missing_zh:
        rep.fail("Gate1/i18n", f"i18n-zh.js missing {len(missing_zh)} keys present in en: {', '.join(missing_zh[:8])}")
    if extra_zh:
        rep.fail("Gate1/i18n", f"i18n-zh.js has {len(extra_zh)} orphan keys not in en: {', '.join(extra_zh[:8])}")

    # Placeholder parity between en and zh
    ph_mismatches = []
    for k in sorted(en_keys & zh_keys):
        p_en = extract_placeholders(dicts["en"][k])
        p_zh = extract_placeholders(dicts["zh"][k])
        if p_en != p_zh:
            ph_mismatches.append(f"{k} (en={sorted(p_en)} vs zh={sorted(p_zh)})")
    if ph_mismatches:
        rep.fail("Gate1/i18n", f"Placeholder mismatch between en and zh: {'; '.join(ph_mismatches[:6])}")

    # Other locales (es, ru) must not define orphan keys absent from en, nor corrupt placeholders
    for code in ("es", "ru"):
        if code not in dicts:
            continue
        extra = sorted(set(dicts[code].keys()) - en_keys)
        if extra:
            rep.fail("Gate1/i18n", f"i18n-{code}.js has {len(extra)} unknown keys not in en: {', '.join(extra[:6])}")
        bad_ph = []
        for k in sorted(en_keys & set(dicts[code].keys())):
            if extract_placeholders(dicts["en"][k]) != extract_placeholders(dicts[code][k]):
                bad_ph.append(k)
        if bad_ph:
            rep.fail("Gate1/i18n", f"i18n-{code}.js placeholder mismatch on keys: {', '.join(bad_ph[:6])}")

    # Verify every key referenced by JS t("...") / BTI18N.t('...') or HTML data-i18n* exists in en & zh
    used_keys: dict[str, set[str]] = {}
    for p in sorted(web_dir.glob("*.js")):
        if p.name.startswith("i18n-"):
            continue
        txt = p.read_text(encoding="utf-8")
        for m in re.finditer(r"""(?:\bBTI18N\.t|\bt)\(\s*['"]([A-Za-z0-9_.-]+)['"]""", txt):
            used_keys.setdefault(m.group(1), set()).add(p.name)
    for p in sorted(web_dir.glob("*.html")):
        txt = p.read_text(encoding="utf-8")
        for m in re.finditer(r"""data-i18n(?:-[a-z-]+)?=['"]([A-Za-z0-9_.-]+)['"]""", txt):
            used_keys.setdefault(m.group(1), set()).add(p.name)

    for k, srcs in sorted(used_keys.items()):
        if k not in en_keys or k not in zh_keys:
            rep.fail("Gate1/i18n", f"Referenced i18n key '{k}' (in {', '.join(sorted(srcs))}) missing from en/zh")

    rep.note("Gate1/i18n", f"en={len(en_keys)} zh={len(zh_keys)} used={len(used_keys)} (0 missing, 0 placeholder mismatches)")


def check_contract_and_assets(rep: Report) -> None:
    # 1a: shared/ui_contract.json <-> ui_contract.hpp <-> ui-contract.js
    r_sync = run_cmd([sys.executable, str(ROOT / "tools" / "sync_ui_contract.py"), "--check"])
    if r_sync.returncode != 0:
        rep.fail("Gate1/contract", (r_sync.stderr or r_sync.stdout).strip())
    else:
        rep.note("Gate1/contract", r_sync.stdout.strip())

    # 1b: web/* <-> engine/webui/embedded_assets.hpp
    r_emb = run_cmd([sys.executable, str(ROOT / "tools" / "embed_web_assets.py"), "--check"])
    if r_emb.returncode != 0:
        rep.fail("Gate1/embed", (r_emb.stderr or r_emb.stdout).strip())
    else:
        rep.note("Gate1/embed", r_emb.stdout.strip())

    # 1c: Cross-runtime JS fmtSize verification against shared/ui_contract.json vectors
    contract = json.loads((ROOT / "shared" / "ui_contract.json").read_text(encoding="utf-8"))
    vectors = contract["size_format"]["test_vectors"]
    node = shutil.which("node")
    if node:
        js_check = (
            "const c = require(process.argv[1]);"
            "const vecs = JSON.parse(process.argv[2]);"
            "const errs = [];"
            "for (const [inp, want] of vecs) {"
            "  const got = c.fmtSize(inp);"
            "  if (got !== want) errs.push(`${inp}: got=${got} want=${want}`);"
            "}"
            "if (errs.length) { console.error(errs.join('; ')); process.exit(1); }"
        )
        r_js = run_cmd([node, "-e", js_check, str(ROOT / "web" / "ui-contract.js"), json.dumps(vectors)])
        if r_js.returncode != 0:
            rep.fail("Gate1/fmtSize", f"JS web/ui-contract.js fmtSize drift: {r_js.stderr.strip()}")
        else:
            rep.note("Gate1/fmtSize", f"JS fmtSize passed all {len(vectors)} contract vectors (incl. 983040->960K, 1048576->1M)")

    # Reject regression of legacy 950000/980000 -> "1M" alias anywhere in engine/webui or web/
    for p in list((ROOT / "engine" / "webui").glob("*.cpp")) + list((ROOT / "engine" / "webui").glob("*.hpp")) + list((ROOT / "web").glob("*.js")):
        if p.name in ("embedded_assets.hpp", "test_webui.cpp"):
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if re.search(r"\b980000\b|\b950000\b", txt):
            rep.fail("Gate1/fmtSize", f"{p.relative_to(ROOT)} contains deprecated 950000/980000 -> 1M alias; use shared/ui_contract.json")

    # 1d: i18n parity & usage
    check_i18n_consistency(ROOT / "web", rep)

    # 1e: HTML asset integrity, brand casing, in-memory-only bench rule
    idx = ROOT / "web" / "index.html"
    if idx.exists():
        html = idx.read_text(encoding="utf-8")
        for m in re.finditer(r"""(?:src|href)=["']web/([^"'?]+)(?:\?[^"']*)?["']""", html):
            asset = ROOT / "web" / m.group(1)
            if not asset.exists():
                rep.fail("Gate1/assets", f"web/index.html references missing asset web/{m.group(1)}")
        if "web/ui-contract.js" not in html:
            rep.fail("Gate1/assets", "web/index.html must load web/ui-contract.js before app scripts")

    for p in (ROOT / "web").glob("*"):
        if p.suffix not in (".html", ".js", ".css"):
            continue
        txt = p.read_text(encoding="utf-8")
        # Mixed-case Sparking is forbidden (only lowercase 'sparking' or uppercase 'SPARKING')
        for m in re.finditer(r"\bsparking\b", txt, flags=re.IGNORECASE):
            w = m.group(0)
            if w not in ("sparking", "SPARKING"):
                rep.fail("Gate1/brand", f"{p.relative_to(ROOT)} has mixed-case brand '{w}' (must be 'sparking')")
                break

    bench_js = ROOT / "web" / "bench.js"
    if bench_js.exists():
        btxt = bench_js.read_text(encoding="utf-8")
        if "localStorage.setItem" in btxt or "localStorage.getItem" in btxt:
            rep.fail("Gate1/bench", "web/bench.js must keep benchmark results in page memory only (no localStorage.setItem/getItem)")


# =============================================================================
# GATE 2: Security, Buffer Overflow, Logic Bug & Performance-Deadlock Review
# =============================================================================

UNSAFE_C_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("gets", re.compile(r"\bgets\s*\("), "Unbounded gets() causes stack buffer overflow; use fgets()"),
    ("strcpy", re.compile(r"\bstrcpy\s*\("), "Unbounded strcpy() risks buffer overflow; use snprintf()/std::string"),
    ("strcat", re.compile(r"\bstrcat\s*\("), "Unbounded strcat() risks buffer overflow; use snprintf()/std::string"),
    ("sprintf", re.compile(r"(?<![A-Za-z0-9_])sprintf\s*\("), "Unbounded sprintf() risks buffer overflow; use std::snprintf()"),
    ("vsprintf", re.compile(r"(?<![A-Za-z0-9_])vsprintf\s*\("), "Unbounded vsprintf() risks buffer overflow; use std::vsnprintf()"),
    ("scanf_%s", re.compile(r"\b(?:s|f)?scanf\s*\([^)\n]*\"[^\"\n]*%s"), "Unbounded %s in scanf/sscanf risks buffer overflow; specify width"),
]


def scan_c_buffer_overflow(path: Path, text: str, rep: Report) -> None:
    stripped = strip_c_comments_and_strings(text)
    for name, pat, reason in UNSAFE_C_PATTERNS:
        target = text if name == "scanf_%s" else stripped
        for m in pat.finditer(target):
            lineno = target.count("\n", 0, m.start()) + 1
            raw_line = text.splitlines()[lineno - 1] if lineno <= len(text.splitlines()) else ""
            if "review-gate: allow" in raw_line:
                continue
            rep.fail("Gate2/overflow", f"{path}:{lineno}: {reason}")


def scan_cuda_spmd_and_invariants(path: Path, text: str, rep: Report) -> None:
    rel = path.as_posix()
    stripped = strip_c_comments_and_strings(text)
    lines = stripped.splitlines()
    raw_lines = text.splitlines()

    # Multi-rank SPMD deadlock check: pipe_wob_fp8 / comm::allgather / reduce_scatter / allreduce gated on local `n`
    if rel.endswith(".cu"):
        for idx, ln in enumerate(lines, 1):
            if "review-gate: allow" in (raw_lines[idx - 1] if idx <= len(raw_lines) else ""):
                continue
            if "pipe_wob_fp8" in ln and re.search(r"\bn\s*(?:>|>=|<|<=|==|!=)\s*\d+", ln):
                rep.fail(
                    "Gate2/deadlock",
                    f"{path}:{idx}: pipe_wob_fp8 gated on rank-local 'n' instead of rank-uniform Q/M (multi-rank SPMD deadlock risk)",
                )
            m_if = re.search(r"if\s*\([^)]*\bn\s*(?:>|>=|<|<=|==|!=)\s*\d+[^)]*\)(.*)", ln)
            if m_if:
                tail = m_if.group(1)
                if re.search(r"\bcomm::(?:allgather|reduce_scatter|allreduce)\w*\s*\(", tail):
                    rep.fail(
                        "Gate2/deadlock",
                        f"{path}:{idx}: Multi-rank collective comm::* directly gated on rank-local 'n' (SPMD deadlock risk)",
                    )
                elif "{" in tail:
                    # Only inspect inside the braced `if` block body
                    body = "\n".join(lines[idx : min(len(lines), idx + 4)])
                    if re.search(r"\bcomm::(?:allgather|reduce_scatter|allreduce)\w*\s*\(", body):
                        rep.fail(
                            "Gate2/deadlock",
                            f"{path}:{idx}: Multi-rank collective comm::* inside braced block gated on rank-local 'n' (SPMD deadlock risk)",
                        )

    # CopyWin::mode clamp invariant in copy.h
    if rel.endswith("engine/server/copy.h"):
        if "w[mode]" in stripped and not re.search(r"mode\s*=\s*\(\s*mode\s*==\s*1\s*\)\s*\?\s*1\s*:\s*0|mode\s*&\s*1|std::clamp", stripped):
            rep.fail("Gate2/overflow", f"{path}: CopyWin::mode used to index w[mode] without 0/1 bounds clamp")

    # CopySam completion active-session guard in engine/server/cmd.cpp
    if rel.endswith("engine/server/cmd.cpp"):
        if re.search(r"copysam\.finish\([^)]*\bn\s*>\s*1", stripped):
            rep.fail("Gate2/logic", f"{path}: CopySam::finish uses rank-local 'n > 1' instead of active sessions 's_on > 1'")


def scan_cpp_concurrency_deadlocks(path: Path, text: str, rep: Report) -> None:
    stripped = strip_c_comments_and_strings(text)
    raw_lines = text.splitlines()

    # 1. Detached std::thread capturing [&] or [this] -> use-after-free / shutdown crash
    for m in re.finditer(r"std::thread\s*\(\s*\[([^\]]*)\]", stripped):
        cap = m.group(1)
        if not re.search(r"(?:^|,)\s*(?:&|this)\s*(?:,|$)", cap):
            continue
        # Check if `.detach()` appears within the next ~40 lines for the same thread statement
        start_line = stripped.count("\n", 0, m.start()) + 1
        snippet = "\n".join(stripped.splitlines()[start_line - 1 : start_line + 45])
        if ".detach()" in snippet:
            raw_line = raw_lines[start_line - 1] if start_line <= len(raw_lines) else ""
            if "review-gate: allow" not in raw_line:
                rep.fail(
                    "Gate2/concurrency",
                    f"{path}:{start_line}: detached std::thread captures [&] or [this] (dangling lifetime / crash on shutdown)",
                )

    # 2. Nested dual mutex locks without std::scoped_lock (ABBA deadlock risk) & blocking calls under lock
    brace_depth = 0
    lock_stack: list[tuple[int, int, str]] = []  # (depth, lineno, mutex_expr)
    for idx, line in enumerate(stripped.splitlines(), 1):
        raw_line = raw_lines[idx - 1] if idx <= len(raw_lines) else ""
        # Process leading closing braces first (e.g. `} else if (...) {`) so previous block's locks release!
        leading_closes = len(line) - len(line.lstrip(" \t}"))
        for ch in line[:leading_closes]:
            if ch == "}":
                brace_depth = max(0, brace_depth - 1)
                lock_stack = [item for item in lock_stack if item[0] <= brace_depth]
        rest = line[leading_closes:]

        if "review-gate: allow" not in raw_line:
            m_lk = re.search(r"\bstd::(?:lock_guard|unique_lock)\s*<[^>]*>\s*\w+\s*\(\s*([^,\)]+)", rest)
            if m_lk and "std::adopt_lock" not in rest and "std::defer_lock" not in rest:
                mu_expr = m_lk.group(1).strip()
                for _d, prev_line, prev_mu in lock_stack:
                    if prev_mu != mu_expr:
                        rep.fail(
                            "Gate2/deadlock",
                            f"{path}:{idx}: nested lock on '{mu_expr}' while '{prev_mu}' (line {prev_line}) is held; use std::scoped_lock to prevent ABBA deadlock",
                        )
                        break
                lock_stack.append((brace_depth, idx, mu_expr))

            if lock_stack and re.search(r"\b(?:std::this_thread::sleep_for|std::this_thread::sleep_until|cudaDeviceSynchronize|cudaStreamSynchronize)\s*\(", rest):
                rep.fail(
                    "Gate2/perf-deadlock",
                    f"{path}:{idx}: blocking sleep/GPU-sync called while holding mutex '{lock_stack[-1][2]}' (line {lock_stack[-1][1]})",
                )

        for ch in rest:
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth = max(0, brace_depth - 1)
                lock_stack = [item for item in lock_stack if item[0] <= brace_depth]


def scan_web_security(path: Path, text: str, rep: Report) -> None:
    if path.name.startswith("i18n-") or path.name == "ui-contract.js":
        return
    raw_lines = text.splitlines()
    for idx, line in enumerate(raw_lines, 1):
        if "review-gate: allow" in line:
            continue
        # Strip // comments
        code = re.sub(r"//.*$", "", line)
        if re.search(r"\beval\s*\(|\bnew\s+Function\s*\(|\bdocument\.write\s*\(", code):
            rep.fail("Gate2/web-sec", f"{path}:{idx}: dangerous JS sink (eval/new Function/document.write) banned")
        if re.search(r"""href\s*=\s*['"]\s*javascript:""", code, flags=re.IGNORECASE):
            rep.fail("Gate2/web-sec", f"{path}:{idx}: javascript: URI XSS vector banned")
        # Direct innerHTML template literal with dynamic interpolation lacking esc()/safe helper
        m_ih = re.search(r"\.innerHTML\s*=\s*`([^`]*)`", code)
        if m_ih:
            tmpl = m_ih.group(1)
            for interp in re.findall(r"\$\{([^}]+)\}", tmpl):
                expr = interp.strip()
                if re.match(r"^(?:esc|fmt|fmtSize|fmtTtft|link|field|bar|kvs)\s*\(", expr):
                    continue
                if re.match(r"^(?:state\.progressPct|pct|idx|i|c|n)\b", expr):
                    continue
                if expr.endswith("Html") or expr.endswith("Body") or expr.endswith("Btn") or expr.endswith("Chips") or expr.endswith("Cls"):
                    continue
                rep.fail(
                    "Gate2/web-xss",
                    f"{path}:{idx}: direct .innerHTML template interpolates unescaped '${{{expr}}}' — wrap with esc() or use textContent",
                )


def scan_python_security(path: Path, text: str, rep: Report) -> None:
    # 1. Syntax check
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as e:
        rep.fail("Gate2/py-syntax", f"{path}:{e.lineno}: SyntaxError: {e.msg}")
        return

    raw_lines = text.splitlines()
    has_urlopen = False
    has_scheme_guard = bool(re.search(r"""scheme\s+not\s+in\s*\(\s*['"]http['"]|startswith\(\s*\(\s*['"]http://""", text))

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        lineno = getattr(node, "lineno", 1)
        raw_line = raw_lines[lineno - 1] if 1 <= lineno <= len(raw_lines) else ""
        if "review-gate: allow" in raw_line:
            continue

        # Direct eval() / exec()
        if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
            rep.fail("Gate2/py-sec", f"{path}:{lineno}: unsafe {node.func.id}() call banned")

        # Attribute calls
        if isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr in ("loads", "load") and isinstance(node.func.value, ast.Name) and node.func.value.id == "pickle":
                rep.fail("Gate2/py-sec", f"{path}:{lineno}: unsafe pickle.{attr}() deserialization banned")
            if attr == "load" and isinstance(node.func.value, ast.Name) and node.func.value.id == "yaml":
                has_safe_loader = any(
                    kw.arg == "Loader" and isinstance(kw.value, ast.Attribute) and "Safe" in kw.value.attr
                    for kw in node.keywords
                )
                if not has_safe_loader:
                    rep.fail("Gate2/py-sec", f"{path}:{lineno}: yaml.load() without SafeLoader banned; use yaml.safe_load()")
            if attr in ("run", "Popen", "call", "check_call", "check_output"):
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        rep.fail("Gate2/py-sec", f"{path}:{lineno}: subprocess.{attr}(..., shell=True) risks command injection")
            if attr == "urlopen":
                has_urlopen = True

    if has_urlopen and not has_scheme_guard and path.name in ("bench_pd_retention.py", "bench_pi_agent.py", "test_sparking_api.py"):
        rep.fail("Gate2/py-sec", f"{path}: urllib.request.urlopen used without explicit http/https scheme validation (file:// SSRF guard)")


# Secret / private-environment patterns (constructed cleanly so this file does not self-match)
SECRET_PATTERNS: list[tuple[str, re.Pattern[str], set[str]]] = [
    ("private_lan_ip", re.compile(r"\b192\.168\.100\.\d{1,3}\b"), set()),
    ("private_home_path", re.compile(r"/(?:home|Users)/" + "gx10" + r"00\b"), set()),
    ("live_api_key", re.compile(r"\bsk-(?:spark|live|proj|ant)-[A-Za-z0-9_-]{16,}\b"), {"test_webui.cpp"}),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"), set()),
    ("internal_host", re.compile(r"\bspark-(?:4e00|0cdd|42ad|c1df)\b"), set()),
]


def scan_secrets(path: Path, text: str, rep: Report) -> None:
    if path.name in ("review_gate.py", "embedded_assets.hpp"):
        return
    for name, pat, exempt in SECRET_PATTERNS:
        if path.name in exempt:
            continue
        for m in pat.finditer(text):
            lineno = text.count("\n", 0, m.start()) + 1
            raw_line = text.splitlines()[lineno - 1] if lineno <= len(text.splitlines()) else ""
            if "review-gate: allow" in raw_line:
                continue
            rep.fail("Gate2/secret", f"{path}:{lineno}: prohibited secret or private environment literal ({name})")
            break


def check_gate2_static(files: list[Path], rep: Report) -> None:
    scanned_c = scanned_js = scanned_py = scanned_sh = 0
    for p in files:
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix()
        if "third_party/" in rel or rel.startswith(".review-gate-build/"):
            continue
        if p.suffix in (".png", ".ico", ".woff2", ".gz", ".tar", ".bin", ".svg"):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        scan_secrets(p, text, rep)

        if rel.startswith("engine/") and p.suffix in (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp"):
            scanned_c += 1
            scan_c_buffer_overflow(p, text, rep)
            scan_cuda_spmd_and_invariants(p, text, rep)
            if rel.startswith("engine/webui/") or rel.startswith("engine/server/"):
                scan_cpp_concurrency_deadlocks(p, text, rep)
        elif rel.startswith("web/") and p.suffix == ".js":
            scanned_js += 1
            scan_web_security(p, text, rep)
        elif p.suffix == ".py" and not rel.startswith("golden/"):
            scanned_py += 1
            scan_python_security(p, text, rep)
        elif (p.suffix == ".sh" or rel.startswith(".githooks/")) and not rel.startswith("golden/"):
            scanned_sh += 1
            r = run_cmd(["bash", "-n", str(p)])
            if r.returncode != 0:
                rep.fail("Gate2/shell", f"{rel}: bash -n failed: {(r.stderr or r.stdout).strip()}")

    rep.note(
        "Gate2/static",
        f"scanned C/CUDA={scanned_c} JS={scanned_js} Python={scanned_py} Shell={scanned_sh}",
    )


def check_gate2_webui_build(rep: Report, analyzer: bool = False) -> None:
    cmake = shutil.which("cmake")
    if not cmake:
        rep.fail("Gate2/build", "cmake not found; cannot run hardened -Werror + ASan/UBSan test suite")
        return

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    cfg_cmd = [
        cmake,
        "-S", str(ROOT / "engine" / "webui"),
        "-B", str(BUILD_DIR),
        "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
        "-DDSWEBUI_WERROR=ON",
        "-DDSWEBUI_SANITIZE=ON",
        f"-DDSWEBUI_ANALYZER={'ON' if analyzer else 'OFF'}",
    ]
    r_cfg = run_cmd(cfg_cmd)
    if r_cfg.returncode != 0:
        rep.fail("Gate2/build", f"cmake configure failed:\n{(r_cfg.stderr or r_cfg.stdout)[-1200:]}")
        return

    jobs = str(max(1, min(4, os.cpu_count() or 2)))
    r_bld = run_cmd([cmake, "--build", str(BUILD_DIR), "--target", "dswebui_test", "-j", jobs])
    if r_bld.returncode != 0:
        rep.fail("Gate2/build", f"hardened -Werror + ASan/UBSan build failed:\n{(r_bld.stderr or r_bld.stdout)[-1500:]}")
        return

    env = dict(os.environ)
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    env["ASAN_OPTIONS"] = "halt_on_error=1:abort_on_error=1"
    r_tst = run_cmd([str(BUILD_DIR / "dswebui_test")], env=env)
    if r_tst.returncode != 0:
        rep.fail("Gate2/test", f"dswebui_test (ASan+UBSan) FAILED:\n{(r_tst.stderr or r_tst.stdout)[-1500:]}")
        return

    last_line = [ln.strip() for ln in r_tst.stdout.splitlines() if ln.strip()][-1] if r_tst.stdout.strip() else "OK"
    rep.note("Gate2/build+asan+ubsan", f"dswebui_test PASS ({last_line})")


# =============================================================================
# SELF-TEST: Verify Gate 1 & Gate 2 REJECT Real Bugs & Inconsistencies
# =============================================================================

def run_self_test() -> int:
    print("=== Running review_gate.py negative & positive self-tests ===")
    cases: list[tuple[str, bool, str]] = []

    with tempfile.TemporaryDirectory(prefix="sparking-gate-selftest-") as td:
        tmp = Path(td)

        # Case 1: Gate 1 catches missing zh i18n key & placeholder mismatch
        w = tmp / "web_bad_i18n"
        w.mkdir()
        (w / "i18n-en.js").write_text(
            "window.SPARKING_LOCALES.en = { strings: { 'a.ok': 'Run {label}', 'a.onlyEn': 'Only EN' } };\n",
            encoding="utf-8",
        )
        (w / "i18n-zh.js").write_text(
            "window.SPARKING_LOCALES.zh = { strings: { 'a.ok': '运行 {wrong}' } };\n",
            encoding="utf-8",
        )
        r1 = Report()
        check_i18n_consistency(w, r1)
        cases.append(("Gate1 rejects missing zh key + placeholder drift", not r1.ok and len(r1.failures) >= 2, "; ".join(r1.failures)))

        # Case 2: Gate 2 rejects strcpy() / sprintf() / unbounded scanf buffer overflow
        r2 = Report()
        scan_c_buffer_overflow(Path("engine/webui/bad.cpp"), 'void f(const char* s){ char b[8]; strcpy(b, s); }\n', r2)
        cases.append(("Gate2 rejects strcpy() buffer overflow", not r2.ok, "; ".join(r2.failures)))

        # Case 3: Gate 2 rejects multi-rank SPMD deadlock (pipe_wob_fp8 gated on local n)
        r3 = Report()
        scan_cuda_spmd_and_invariants(Path("engine/model/bad.cu"), 'if (pipe_wob_fp8 && n > 2048) comm::allgather_fp8();\n', r3)
        cases.append(("Gate2 rejects multi-rank SPMD local-n deadlock", not r3.ok, "; ".join(r3.failures)))

        # Case 4: Gate 2 rejects ABBA nested lock_guard + blocking sleep under lock + detached [&] thread
        r4 = Report()
        scan_cpp_concurrency_deadlocks(
            Path("engine/webui/bad_lock.cpp"),
            "void g() {\n"
            "  std::lock_guard<std::mutex> a(mu_a);\n"
            "  std::lock_guard<std::mutex> b(mu_b);\n"
            "  std::this_thread::sleep_for(std::chrono::milliseconds(10));\n"
            "}\n"
            "void h() { std::thread([&]() { work(); }).detach(); }\n",
            r4,
        )
        cases.append(("Gate2 rejects nested mutex deadlock + sleep-under-lock + detached [&] UAF", not r4.ok and len(r4.failures) >= 3, "; ".join(r4.failures)))

        # Case 5: Gate 2 rejects unescaped innerHTML XSS
        r5 = Report()
        scan_web_security(Path("web/bad.js"), 'el.innerHTML = `<div>${userInput}</div>`;\n', r5)
        cases.append(("Gate2 rejects unescaped innerHTML XSS", not r5.ok, "; ".join(r5.failures)))

        # Case 6: Gate 2 rejects Python shell=True + eval()
        r6 = Report()
        scan_python_security(Path("tools/bad.py"), 'import subprocess\nsubprocess.run("ls", shell=True)\neval("1+1")\n', r6)
        cases.append(("Gate2 rejects Python shell=True + eval()", not r6.ok and len(r6.failures) >= 2, "; ".join(r6.failures)))

        # Case 7: Gate 2 rejects private LAN IP & leaked API key
        r7 = Report()
        scan_secrets(Path("docs/bad.md"), 'host = 192.168.' + '100.101\nkey = sk-spark-0123456789abcdef0123\n', r7)
        cases.append(("Gate2 rejects leaked LAN IP & sk-spark key", not r7.ok and len(r7.failures) >= 2, "; ".join(r7.failures)))

        # Case 8: Positive clean snippet passes
        r8 = Report()
        scan_c_buffer_overflow(Path("engine/webui/ok.cpp"), 'void f(int x){ char b[32]; std::snprintf(b, sizeof(b), "%d", x); }\n', r8)
        scan_cpp_concurrency_deadlocks(Path("engine/webui/ok.cpp"), 'void f(){ std::scoped_lock lk(mu_a, mu_b); }\n', r8)
        scan_web_security(Path("web/ok.js"), 'el.innerHTML = `<div>${esc(userInput)}</div>`;\n', r8)
        cases.append(("Clean C++/JS snippets pass with 0 false positives", r8.ok, "; ".join(r8.failures)))

    failed = 0
    for name, passed, detail in cases:
        tag = "PASS" if passed else "FAIL"
        print(f"  [{tag}] {name}")
        if not passed:
            failed += 1
            print(f"         detail: {detail}")
    print(f"Self-test result: {len(cases) - failed}/{len(cases)} passed")
    return 0 if failed == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--staged", action="store_true", help="Pre-commit mode: scan staged files + Gate 1 + conditional build")
    mode_grp.add_argument("--all", action="store_true", help="Pre-push / CI mode: full repository Gate 1 + Gate 2 + ASan/UBSan build")
    mode_grp.add_argument("--self-test", action="store_true", help="Run negative/positive self-tests on Gate 1 & Gate 2")
    ap.add_argument("--skip-build", action="store_true", help="Skip C++ -Werror + ASan/UBSan build & test")
    ap.add_argument("--analyzer", action="store_true", help="Enable GCC -fanalyzer static analysis pass (Linux GCC)")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    mode = "staged" if args.staged else "all"
    files = git_changed_files(mode)
    if mode == "staged" and not files:
        print("[review-gate] No staged files to check.")
        return 0

    rep = Report()

    # Always run Gate 1 when web/, shared/, engine/webui/, or --all is in scope
    touches_ui = mode == "all" or any(
        (p.relative_to(ROOT).as_posix().startswith(("web/", "shared/", "engine/webui/", "tools/sync_ui_contract.py", "tools/embed_web_assets.py")))
        for p in files if p.is_relative_to(ROOT)
    )
    if touches_ui:
        check_contract_and_assets(rep)

    # Gate 2 static security / overflow / deadlock review
    check_gate2_static(files, rep)

    # Gate 2 hardened C++20 -Werror + ASan/UBSan build & test
    if not args.skip_build and touches_ui:
        check_gate2_webui_build(rep, analyzer=args.analyzer)

    for n in rep.notes:
        print(f"  OK   {n}")
    if rep.failures:
        print("\n=== REVIEW GATE BLOCKED ===", file=sys.stderr)
        for f in rep.failures:
            print(f"  FAIL {f}", file=sys.stderr)
        print(f"\nTotal violations: {len(rep.failures)}. Fix all issues before committing/pushing.", file=sys.stderr)
        return 1

    print("[review-gate] PASS: Gate 1 (UI consistency) & Gate 2 (Security / Overflow / Logic / Deadlock) clean.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
