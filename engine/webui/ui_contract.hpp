#pragma once
// Auto-generated from shared/ui_contract.json by tools/sync_ui_contract.py — DO NOT EDIT BY HAND.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

namespace dswebui::contract {

inline constexpr int kSchemaVersion = 1;

// Brand & storage keys
inline constexpr std::string_view kBrandCanonical = "sparking";
inline constexpr std::string_view kStorageKeyApiKey = "sparking.key";
inline constexpr std::string_view kStorageKeyLang = "sparking-lang";
inline constexpr std::string_view kStorageKeyLegacyBench = "ds41f-bench-history-v1";
inline constexpr std::string_view kAdminHeader = "x-sparking-admin";

// Token size formatting thresholds (exact parity with web/ui-contract.js)
inline constexpr int32_t kSizeMibThreshold = 1048576;
inline constexpr int32_t kSizeKibThreshold = 1024;

struct SizeFormatVector {
    int32_t input;
    const char* expected;
};

inline constexpr std::array<SizeFormatVector, 14> kSizeFormatVectors = {{
    {0, "0"},
    {1, "1"},
    {512, "512"},
    {1023, "1023"},
    {1024, "1K"},
    {4096, "4K"},
    {65536, "64K"},
    {262144, "256K"},
    {524288, "512K"},
    {983040, "960K"},
    {1048575, "1024K"},
    {1048576, "1M"},
    {1572864, "1.5M"},
    {2097152, "2M"},
}};

inline std::string fmt_size_label(int32_t n) {
    if (n <= 0) return "0";
    if (n >= kSizeMibThreshold) {
        const double raw = static_cast<double>(n) / static_cast<double>(kSizeMibThreshold);
        const double rounded = std::round(raw * 10.0) / 10.0;
        const double nearest = std::round(rounded);
        char b[32];
        if (std::fabs(rounded - nearest) < 1e-9) {
            std::snprintf(b, sizeof(b), "%lldM", static_cast<long long>(nearest));
        } else {
            std::snprintf(b, sizeof(b), "%.1fM", rounded);
        }
        return b;
    }
    if (n >= kSizeKibThreshold) {
        const int64_t k = (static_cast<int64_t>(n) + (kSizeKibThreshold / 2)) / kSizeKibThreshold;
        return std::to_string(k) + "K";
    }
    return std::to_string(n);
}

// Benchmark protocol enums & presets
inline constexpr std::array<std::string_view, 2> kBenchModes = {
    "decode", "prefill"
};
inline constexpr std::array<std::string_view, 4> kBenchPromptTypes = {
    "code", "structured", "prose", "json"
};
inline constexpr std::array<std::string_view, 4> kBenchThinkingLevels = {
    "off", "low", "high", "xhigh"
};
inline constexpr std::array<int32_t, 7> kBenchConcurrencyOptions = {
    1, 2, 4, 6, 8, 12, 16
};
inline constexpr std::array<int32_t, 4> kBenchDefaultConcurrency = {
    1, 4, 8, 16
};
inline constexpr std::array<int32_t, 9> kBenchPrefillSizesOptions = {
    4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 983040
};
inline constexpr std::array<int32_t, 3> kBenchDefaultPrefillSizes = {
    4096, 16384, 65536
};
inline constexpr std::array<int32_t, 6> kBenchStartCtxPresets = {
    0, 4096, 16384, 65536, 131072, 262144
};
inline constexpr int32_t kBenchMaxTokensMin = 1;
inline constexpr int32_t kBenchMaxTokensMax = 4096;
inline constexpr int32_t kBenchMaxTokensDefault = 256;
inline constexpr std::string_view kBenchErrorBusy = "bench_busy";

// P/D scheduler policy enums
inline constexpr std::array<std::string_view, 4> kPdPolicyModes = {
    "auto", "decode", "prefill", "custom"
};
inline constexpr std::string_view kPdPolicyDefaultMode = "decode";

template <size_t N>
inline constexpr bool contains_sv(const std::array<std::string_view, N>& arr, std::string_view v) noexcept {
    for (const auto x : arr) {
        if (x == v) return true;
    }
    return false;
}

inline constexpr bool is_valid_bench_mode(std::string_view v) noexcept {
    return contains_sv(kBenchModes, v);
}
inline constexpr bool is_valid_prompt_type(std::string_view v) noexcept {
    return contains_sv(kBenchPromptTypes, v);
}
inline constexpr bool is_valid_thinking_level(std::string_view v) noexcept {
    return contains_sv(kBenchThinkingLevels, v);
}
inline constexpr bool is_valid_pd_mode(std::string_view v) noexcept {
    return contains_sv(kPdPolicyModes, v);
}

}  // namespace dswebui::contract
