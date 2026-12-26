#!/usr/bin/env python3
"""Generate engine/webui/ui_contract.hpp and web/ui-contract.js from shared/ui_contract.json.

Single source of truth for frontend/backend shared variables, formatting rules,
presets, and protocol enums so C++20 and browser JS never drift apart.

Usage:
  python3 tools/sync_ui_contract.py           # regenerate outputs
  python3 tools/sync_ui_contract.py --check   # fail (exit 1) if any generated file is out of sync
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_PATH = ROOT / "shared" / "ui_contract.json"
OUT_HPP = ROOT / "engine" / "webui" / "ui_contract.hpp"
OUT_JS = ROOT / "web" / "ui-contract.js"


def c_str(val: str) -> str:
    return json.dumps(val, ensure_ascii=False)


def c_int_array(vals: list[int]) -> str:
    return ", ".join(str(int(v)) for v in vals)


def c_str_array(vals: list[str]) -> str:
    return ", ".join(c_str(v) for v in vals)


def render_hpp(c: dict) -> str:
    brand = c["brand"]
    sf = c["size_format"]
    bench = c["bench"]
    pd = c["pd_policy"]
    vectors = sf["test_vectors"]

    vec_lines = "\n".join(
        f"    {{{int(n)}, {c_str(lbl)}}}," for n, lbl in vectors
    )

    return f"""#pragma once
// Auto-generated from shared/ui_contract.json by tools/sync_ui_contract.py — DO NOT EDIT BY HAND.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

namespace dswebui::contract {{

inline constexpr int kSchemaVersion = {int(c["$schema_version"])};

// Brand & storage keys
inline constexpr std::string_view kBrandCanonical = {c_str(brand["canonical"])};
inline constexpr std::string_view kStorageKeyApiKey = {c_str(brand["key_storage"])};
inline constexpr std::string_view kStorageKeyLang = {c_str(brand["lang_storage"])};
inline constexpr std::string_view kStorageKeyLegacyBench = {c_str(brand["legacy_bench_storage"])};
inline constexpr std::string_view kAdminHeader = {c_str(brand["admin_header"])};

// Token size formatting thresholds (exact parity with web/ui-contract.js)
inline constexpr int32_t kSizeMibThreshold = {int(sf["mib_threshold"])};
inline constexpr int32_t kSizeKibThreshold = {int(sf["kib_threshold"])};

struct SizeFormatVector {{
    int32_t input;
    const char* expected;
}};

inline constexpr std::array<SizeFormatVector, {len(vectors)}> kSizeFormatVectors = {{{{
{vec_lines}
}}}};

inline std::string fmt_size_label(int32_t n) {{
    if (n <= 0) return "0";
    if (n >= kSizeMibThreshold) {{
        const double raw = static_cast<double>(n) / static_cast<double>(kSizeMibThreshold);
        const double rounded = std::round(raw * 10.0) / 10.0;
        const double nearest = std::round(rounded);
        char b[32];
        if (std::fabs(rounded - nearest) < 1e-9) {{
            std::snprintf(b, sizeof(b), "%lldM", static_cast<long long>(nearest));
        }} else {{
            std::snprintf(b, sizeof(b), "%.1fM", rounded);
        }}
        return b;
    }}
    if (n >= kSizeKibThreshold) {{
        const int64_t k = (static_cast<int64_t>(n) + (kSizeKibThreshold / 2)) / kSizeKibThreshold;
        return std::to_string(k) + "K";
    }}
    return std::to_string(n);
}}

// Benchmark protocol enums & presets
inline constexpr std::array<std::string_view, {len(bench["modes"])}> kBenchModes = {{
    {c_str_array(bench["modes"])}
}};
inline constexpr std::array<std::string_view, {len(bench["prompt_types"])}> kBenchPromptTypes = {{
    {c_str_array(bench["prompt_types"])}
}};
inline constexpr std::array<std::string_view, {len(bench["thinking_levels"])}> kBenchThinkingLevels = {{
    {c_str_array(bench["thinking_levels"])}
}};
inline constexpr std::array<int32_t, {len(bench["concurrency_options"])}> kBenchConcurrencyOptions = {{
    {c_int_array(bench["concurrency_options"])}
}};
inline constexpr std::array<int32_t, {len(bench["default_concurrency"])}> kBenchDefaultConcurrency = {{
    {c_int_array(bench["default_concurrency"])}
}};
inline constexpr std::array<int32_t, {len(bench["prefill_sizes_default"])}> kBenchPrefillSizesOptions = {{
    {c_int_array(bench["prefill_sizes_default"])}
}};
inline constexpr std::array<int32_t, {len(bench["default_prefill_sizes"])}> kBenchDefaultPrefillSizes = {{
    {c_int_array(bench["default_prefill_sizes"])}
}};
inline constexpr std::array<int32_t, {len(bench["start_ctx_presets"])}> kBenchStartCtxPresets = {{
    {c_int_array(bench["start_ctx_presets"])}
}};
inline constexpr int32_t kBenchMaxTokensMin = {int(bench["max_tokens_min"])};
inline constexpr int32_t kBenchMaxTokensMax = {int(bench["max_tokens_max"])};
inline constexpr int32_t kBenchMaxTokensDefault = {int(bench["max_tokens_default"])};
inline constexpr std::string_view kBenchErrorBusy = {c_str(bench["error_codes"]["busy"])};

// P/D scheduler policy enums
inline constexpr std::array<std::string_view, {len(pd["modes"])}> kPdPolicyModes = {{
    {c_str_array(pd["modes"])}
}};
inline constexpr std::string_view kPdPolicyDefaultMode = {c_str(pd["default_mode"])};

template <size_t N>
inline constexpr bool contains_sv(const std::array<std::string_view, N>& arr, std::string_view v) noexcept {{
    for (const auto x : arr) {{
        if (x == v) return true;
    }}
    return false;
}}

inline constexpr bool is_valid_bench_mode(std::string_view v) noexcept {{
    return contains_sv(kBenchModes, v);
}}
inline constexpr bool is_valid_prompt_type(std::string_view v) noexcept {{
    return contains_sv(kBenchPromptTypes, v);
}}
inline constexpr bool is_valid_thinking_level(std::string_view v) noexcept {{
    return contains_sv(kBenchThinkingLevels, v);
}}
inline constexpr bool is_valid_pd_mode(std::string_view v) noexcept {{
    return contains_sv(kPdPolicyModes, v);
}}

}}  // namespace dswebui::contract
"""


def render_js(c: dict) -> str:
    payload = {
        "schema_version": c["$schema_version"],
        "brand": c["brand"],
        "size_format": {
            "mib_threshold": c["size_format"]["mib_threshold"],
            "kib_threshold": c["size_format"]["kib_threshold"],
        },
        "bench": c["bench"],
        "pd_policy": c["pd_policy"],
    }
    raw_json = json.dumps(payload, indent=2, ensure_ascii=False)
    indented = "\n".join("  " + line for line in raw_json.splitlines())
    return f"""/* Auto-generated from shared/ui_contract.json by tools/sync_ui_contract.py — DO NOT EDIT BY HAND. */
"use strict";
(function (root) {{
  const DATA = Object.freeze(
{indented}
  );

  const MIB = DATA.size_format.mib_threshold;
  const KIB = DATA.size_format.kib_threshold;

  function fmtSize(n, emptyLabel) {{
    const v = Number(n);
    if (!Number.isFinite(v) || v <= 0) return emptyLabel !== undefined ? emptyLabel : "0";
    if (v >= MIB) return `${{+(v / MIB).toFixed(1)}}M`;
    if (v >= KIB) return `${{Math.floor((v + KIB / 2) / KIB)}}K`;
    return String(Math.trunc(v));
  }}

  const contract = Object.freeze({{
    ...DATA,
    fmtSize,
  }});

  if (typeof module !== "undefined" && module.exports) {{
    module.exports = contract;
  }}
  if (root) {{
    root.SPARK_CONTRACT = contract;
  }}
}})(typeof window !== "undefined" ? window : globalThis);
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="Verify generated files match shared/ui_contract.json")
    args = ap.parse_args()

    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    want_hpp = render_hpp(contract)
    want_js = render_js(contract)

    if args.check:
        diffs = []
        for path, expected in ((OUT_HPP, want_hpp), (OUT_JS, want_js)):
            if not path.exists():
                diffs.append(f"missing {path.relative_to(ROOT)}")
            elif path.read_text(encoding="utf-8") != expected:
                diffs.append(f"out of sync: {path.relative_to(ROOT)}")
        if diffs:
            for d in diffs:
                print(f"[sync_ui_contract] FAIL: {d}", file=sys.stderr)
            print("Run: python3 tools/sync_ui_contract.py && python3 tools/embed_web_assets.py", file=sys.stderr)
            return 1
        print("[sync_ui_contract] OK: engine/webui/ui_contract.hpp and web/ui-contract.js match shared/ui_contract.json")
        return 0

    OUT_HPP.write_text(want_hpp, encoding="utf-8")
    OUT_JS.write_text(want_js, encoding="utf-8")
    print(f"Synced {OUT_HPP.relative_to(ROOT)} and {OUT_JS.relative_to(ROOT)} from {CONTRACT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
