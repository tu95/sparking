/* Auto-generated from shared/ui_contract.json by tools/sync_ui_contract.py — DO NOT EDIT BY HAND. */
"use strict";
(function (root) {
  const DATA = Object.freeze(
  {
    "schema_version": 1,
    "brand": {
      "canonical": "sparking",
      "key_storage": "sparking.key",
      "lang_storage": "sparking-lang",
      "legacy_bench_storage": "ds41f-bench-history-v1",
      "admin_header": "x-sparking-admin"
    },
    "size_format": {
      "mib_threshold": 1048576,
      "kib_threshold": 1024
    },
    "bench": {
      "modes": [
        "decode",
        "prefill"
      ],
      "prompt_types": [
        "code",
        "structured",
        "prose",
        "json"
      ],
      "thinking_levels": [
        "off",
        "low",
        "high",
        "xhigh"
      ],
      "concurrency_options": [
        1,
        2,
        4,
        6,
        8,
        12,
        16
      ],
      "default_concurrency": [
        1,
        4,
        8,
        16
      ],
      "prefill_sizes_default": [
        4096,
        8192,
        16384,
        32768,
        65536,
        131072,
        262144,
        524288,
        983040
      ],
      "default_prefill_sizes": [
        4096,
        16384,
        65536
      ],
      "start_ctx_presets": [
        0,
        4096,
        16384,
        65536,
        131072,
        262144
      ],
      "max_tokens_min": 1,
      "max_tokens_max": 4096,
      "max_tokens_default": 256,
      "sse_events": [
        "status",
        "result",
        "done"
      ],
      "sse_phases": [
        "flushing",
        "sizing",
        "warming",
        "running"
      ],
      "error_codes": {
        "busy": "bench_busy"
      }
    },
    "pd_policy": {
      "modes": [
        "auto",
        "decode",
        "prefill",
        "custom"
      ],
      "default_mode": "decode"
    }
  }
  );

  const MIB = DATA.size_format.mib_threshold;
  const KIB = DATA.size_format.kib_threshold;

  function fmtSize(n, emptyLabel) {
    const v = Number(n);
    if (!Number.isFinite(v) || v <= 0) return emptyLabel !== undefined ? emptyLabel : "0";
    if (v >= MIB) return `${+(v / MIB).toFixed(1)}M`;
    if (v >= KIB) return `${Math.floor((v + KIB / 2) / KIB)}K`;
    return String(Math.trunc(v));
  }

  const contract = Object.freeze({
    ...DATA,
    fmtSize,
  });

  if (typeof module !== "undefined" && module.exports) {
    module.exports = contract;
  }
  if (root) {
    root.SPARK_CONTRACT = contract;
  }
})(typeof window !== "undefined" ? window : globalThis);
