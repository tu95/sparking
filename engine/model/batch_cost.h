// Unified calibrated per-(active S, body bucket) step-latency tables for batch speculative decoding (v7 & v8).
// Indexed by b = model::ops::spec_body(R) + 1:
//   b = 0      : invalid
//   b = 1..16  : exact bodies R = 1..16
//   b = 17..31 : wide256 buckets {20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 208, 256}
// Deterministic integer microseconds used identically on all 4 TP ranks.
//
// Runtime tuning environment variables (no recompile needed; must be identical across all 4 TP ranks):
//   DSGB10_BATCH_COST_VER    : "8" (3003 MHz Tensor-Core + Wide-MoE + Wide-DSpark V8 table, default for runtime APIs)
//                              or "7" (legacy pre-Wide-MoE V7 table).
//   DSGB10_BATCH_COST_SCALE  : float multiplier on all bucket costs (default 1.0, e.g. 0.90 or 1.10).
//   DSGB10_BATCH_WIDE_SCALE  : float multiplier on wide buckets b = 17..31 (R > 16, default 1.0).
//   DSGB10_BATCH_CAP_US      : per-S ITL tail cap in us: "0"/"off", single int, "s8,s12,s16", or "s5,s8,s12,s16"
//                              (also honors DSGB10_BATCH_MAX_STEP_US when DSGB10_BATCH_CAP_US is unset).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "model/spec_batch.h"

namespace model {

constexpr int kBatchCostBuckets = 32;

// Legacy V7 table (fit to unclocked WIDE_EXACT=95, CERT=1 telemetry; retained for phase3b_decode_test & A/B).
inline constexpr uint32_t kBatchCostUsV7[ops::kMaxSess + 1][kBatchCostBuckets] = {
    {0},
    // S = 1 (exact 1..16, wide 20..256)
    {0, 18800, 21900, 25000, 27600, 30800, 33100, 35800, 38200, 40500, 42800, 45100, 47400, 49700, 52000, 54300, 56600,
     71000, 78200, 85400, 92600, 107000, 121400, 135800, 150200, 174200, 198200, 222200, 246200, 276000, 316000, 356000},
    // S = 2
    {0, 18400, 22900, 26000, 28800, 31700, 34700, 38800, 39300, 40400, 43700, 45300, 47000, 49300, 51600, 53900, 56200,
     71600, 78800, 86000, 93200, 107600, 122000, 136400, 150800, 174800, 198800, 222800, 246800, 276800, 316800, 356800},
    // S = 3
    {0, 18600, 22900, 26200, 29400, 32800, 35600, 39000, 40800, 43800, 46100, 48300, 50500, 52700, 54900, 57100, 59300,
     72200, 79400, 86600, 93800, 108200, 122600, 137000, 151400, 175400, 199400, 223400, 247400, 277400, 317400, 357400},
    // S = 4
    {0, 18700, 22100, 25700, 31400, 36000, 39200, 42200, 44300, 45300, 48100, 50500, 51600, 54000, 54800, 57500, 59000,
     72800, 80000, 87200, 94400, 108800, 123200, 137600, 152000, 176000, 200000, 224000, 248000, 278000, 318000, 358000},
    // S = 5
    {0, 18700, 22100, 25700, 31400, 37000, 40200, 42800, 45600, 46800, 49800, 52200, 53400, 56000, 57200, 59600, 61200,
     73400, 80600, 87800, 95000, 109400, 123800, 138200, 152600, 176600, 200600, 224600, 248600, 278600, 318600, 358600},
    // S = 6
    {0, 19400, 22800, 26400, 32100, 37700, 40900, 43500, 46300, 47500, 50500, 52900, 54100, 56700, 57900, 60300, 61900,
     74400, 81600, 88800, 96000, 110400, 124800, 139200, 153600, 177600, 201600, 225600, 249600, 279600, 319600, 359600},
    // S = 7
    {0, 20100, 23500, 27100, 32800, 38400, 41600, 44200, 47000, 48200, 51200, 53600, 54800, 57400, 58600, 61000, 62600,
     75200, 82400, 89600, 96800, 111200, 125600, 140000, 154400, 178400, 202400, 226400, 250400, 280400, 320400, 360400},
    // S = 8
    {0, 20800, 24200, 27800, 33500, 39100, 42300, 44900, 47700, 48900, 51900, 54300, 55800, 58300, 60500, 62500, 64300,
     76500, 85700, 91600, 98500, 112400, 126800, 141200, 155600, 179600, 203600, 227600, 251600, 281600, 321600, 361600},
    // S = 9
    {0, 21300, 24700, 28300, 34000, 39600, 42800, 45400, 48200, 49400, 52400, 54800, 56300, 58800, 60500, 63000, 64800,
     76600, 83800, 91400, 98600, 113000, 127400, 141800, 156200, 180200, 204200, 228200, 252200, 282200, 322200, 362200},
    // S = 10
    {0, 21800, 25200, 28800, 34500, 40100, 43300, 45900, 48700, 49900, 52900, 55300, 56800, 59300, 61000, 63500, 65300,
     77200, 84400, 92000, 99200, 113600, 128000, 142400, 156800, 180800, 204800, 228800, 252800, 282800, 322800, 362800},
    // S = 11
    {0, 22300, 25700, 29300, 35000, 40600, 43800, 46400, 49200, 50400, 53400, 55800, 57300, 59800, 61500, 64000, 65800,
     77800, 85000, 92600, 99800, 114200, 128600, 143000, 157400, 181400, 205400, 229400, 253400, 283400, 323400, 363400},
    // S = 12
    {0, 22800, 26200, 29800, 35500, 41100, 44300, 46900, 49700, 50900, 53900, 56300, 57800, 60300, 62000, 64500, 66300,
     78400, 85600, 93200, 100400, 114800, 129200, 143600, 158000, 182000, 206000, 230000, 254000, 284000, 324000, 364000},
    // S = 13
    {0, 23300, 26700, 30300, 36000, 41600, 44800, 47400, 50200, 51400, 54400, 56800, 58300, 60800, 62500, 65000, 66800,
     79000, 86200, 93800, 101000, 115400, 129800, 144200, 158600, 182600, 206600, 230600, 254600, 284600, 324600, 364600},
    // S = 14
    {0, 23800, 27200, 30800, 36500, 42100, 45300, 47900, 50700, 51900, 54900, 57300, 58800, 61300, 63000, 65500, 67300,
     79600, 86800, 94400, 101600, 116000, 130400, 144800, 159200, 183200, 207200, 231200, 255200, 285200, 325200, 365200},
    // S = 15
    {0, 24300, 27700, 31300, 37000, 42600, 45800, 48400, 51200, 52400, 55400, 57800, 59300, 61800, 63500, 66000, 67800,
     80200, 87400, 95000, 102200, 116600, 131000, 145400, 159800, 183800, 207800, 231800, 255800, 285800, 325800, 365800},
    // S = 16
    {0, 24800, 28200, 31800, 37500, 43100, 46300, 48900, 51700, 52900, 55900, 58300, 59800, 62300, 64000, 66500, 68300,
     80800, 87800, 95200, 102500, 119500, 134000, 148500, 163000, 187000, 211000, 235000, 259000, 289000, 329000, 369000},
};

// V8 table: calibrated to 4x GB10 @ 3003 MHz locked clocks + Tensor Core wide execution:
//   - WIDE_DENSE_RG=0 + WIDE_DENSE_RG_HI=0 + WIDE_WOA_FP8=1 + WIDE_CERT=1 + WIDE_HEAD_DENSE64=1 + AR_FUSE_RS=2
//   - Wide MoE k_moe_up_wide16_512 (255 GB/s) & k_moe_down_wide16_sA (2x occupancy) unlocked up to M=128
//   - Wide DSpark single-pass head4 + MXFP4 wq_b/wo_b/main_proj + fused allreduce_bulk_hc + 128-row accept_batch
// Captures the true concave MoE-expert-saturation curve: ~0.78 ms/row across Rb=32->64 (keeps low-confidence
// distinct-16 lean at Rb=24..32 ~48..58ms) and ~0.55 ms/row across Rb=64->128 once 64/rank experts saturate
// (unlocking Rb=96..128 ~99..116ms on high-acceptance Code/Structured x8 & x16).
// Strictly positive and monotonically increasing across buckets b = 1..31 for every active S = 1..16.
inline constexpr uint32_t kBatchCostUsV8[ops::kMaxSess + 1][kBatchCostBuckets] = {
    {0},
    // S = 1 (exact 1..16, wide {20,24,28,32,40,48,56,64,80,96,112,128,160,208,256})
    {0, 16600, 21400, 24100, 26600, 28800, 30900, 32900, 34800, 35400, 36000, 36600, 37100, 37600, 38100, 38600, 39100,
     40600, 43600, 47400, 51400, 57600, 63800, 70000, 76000, 84800, 93600, 102400, 111200, 129600, 158400, 188000},
    // S = 2
    {0, 17000, 21800, 24500, 27000, 29200, 31300, 33300, 35200, 35800, 36400, 37000, 37500, 38000, 38500, 39000, 39500,
     41000, 44000, 47800, 51800, 58000, 64200, 70400, 76400, 85200, 94000, 102800, 111600, 130000, 158800, 188400},
    // S = 3
    {0, 17400, 22200, 24900, 27400, 29600, 31700, 33700, 35600, 36200, 36800, 37400, 37900, 38400, 38900, 39400, 39900,
     41400, 44400, 48200, 52200, 58400, 64600, 70800, 76800, 85600, 94400, 103200, 112000, 130400, 159200, 188800},
    // S = 4
    {0, 17800, 22600, 25300, 27800, 30000, 32100, 34100, 36000, 36600, 37200, 37800, 38300, 38800, 39300, 39800, 40300,
     41800, 44800, 48600, 52600, 58800, 65000, 71200, 77200, 86000, 94800, 103600, 112400, 130800, 159600, 189200},
    // S = 5
    {0, 18100, 22900, 25600, 28100, 30300, 32400, 34400, 36300, 36900, 37500, 38100, 38600, 39100, 39600, 40100, 40600,
     42100, 45100, 48900, 52900, 59100, 65300, 71500, 77500, 86300, 95100, 103900, 112700, 131100, 159900, 189500},
    // S = 6
    {0, 18400, 23200, 25900, 28400, 30600, 32700, 34700, 36600, 37200, 37800, 38400, 38900, 39400, 39900, 40400, 40900,
     42400, 45400, 49200, 53200, 59400, 65600, 71800, 77800, 86600, 95400, 104200, 113000, 131400, 160200, 189800},
    // S = 7
    {0, 18700, 23500, 26200, 28700, 30900, 33000, 35000, 36900, 37500, 38100, 38700, 39200, 39700, 40200, 40700, 41200,
     42700, 45700, 49500, 53500, 59700, 65900, 72100, 78100, 86900, 95700, 104500, 113300, 131700, 160500, 190100},
    // S = 8 (R=8: 37.2ms, R=16: 41.5ms, Rb=24: 46.0ms, Rb=32: 53.8ms, Rb=48: 66.2ms, Rb=64: 78.4ms, Rb=96: 96.0ms, Rb=128: 113.6ms)
    {0, 19000, 23800, 26500, 29000, 31200, 33300, 35300, 37200, 37800, 38400, 39000, 39500, 40000, 40500, 41000, 41500,
     43000, 46000, 49800, 53800, 60000, 66200, 72400, 78400, 87200, 96000, 104800, 113600, 132000, 160800, 190400},
    // S = 9
    {0, 19300, 24100, 26800, 29300, 31500, 33600, 35600, 37500, 38100, 38700, 39300, 39800, 40300, 40800, 41300, 41800,
     43300, 46300, 50100, 54100, 60300, 66500, 72700, 78700, 87500, 96300, 105100, 113900, 132300, 161100, 190700},
    // S = 10
    {0, 19600, 24400, 27100, 29600, 31800, 33900, 35900, 37800, 38400, 39000, 39600, 40100, 40600, 41100, 41600, 42100,
     43600, 46600, 50400, 54400, 60600, 66800, 73000, 79000, 87800, 96600, 105400, 114200, 132600, 161400, 191000},
    // S = 11
    {0, 19900, 24700, 27400, 29900, 32100, 34200, 36200, 38100, 38700, 39300, 39900, 40400, 40900, 41400, 41900, 42400,
     43900, 46900, 50700, 54700, 60900, 67100, 73300, 79300, 88100, 96900, 105700, 114500, 132900, 161700, 191300},
    // S = 12
    {0, 20200, 25000, 27700, 30200, 32400, 34500, 36500, 38400, 39000, 39600, 40200, 40700, 41200, 41700, 42200, 42700,
     44200, 47200, 51000, 55000, 61200, 67400, 73600, 79600, 88400, 97200, 106000, 114800, 133200, 162000, 191600},
    // S = 13
    {0, 20500, 25300, 28000, 30500, 32700, 34800, 36800, 38700, 39300, 39900, 40500, 41000, 41500, 42000, 42500, 43000,
     44500, 47500, 51300, 55300, 61500, 67700, 73900, 79900, 88700, 97500, 106300, 115100, 133500, 162300, 191900},
    // S = 14
    {0, 20800, 25600, 28300, 30800, 33000, 35100, 37100, 39000, 39600, 40200, 40800, 41300, 41800, 42300, 42800, 43300,
     44800, 47800, 51600, 55600, 61800, 68000, 74200, 80200, 89000, 97800, 106600, 115400, 133800, 162600, 192200},
    // S = 15
    {0, 21100, 25900, 28600, 31100, 33300, 35400, 37400, 39300, 39900, 40500, 41100, 41600, 42100, 42600, 43100, 43600,
     45100, 48100, 51900, 55900, 62100, 68300, 74500, 80500, 89300, 98100, 106900, 115700, 134100, 162900, 192500},
    // S = 16 (R=16: 43.9ms, Rb=24: 48.4ms, Rb=32: 56.2ms, Rb=64: 80.8ms, Rb=80: 89.6ms, Rb=96: 98.4ms, Rb=112: 107.2ms, Rb=128: 116.0ms)
    {0, 21400, 26200, 28900, 31400, 33600, 35700, 37700, 39600, 40200, 40800, 41400, 41900, 42400, 42900, 43400, 43900,
     45400, 48400, 52200, 56200, 62400, 68600, 74800, 80800, 89600, 98400, 107200, 116000, 134400, 163200, 192800},
};

namespace detail_cost {

struct RuntimeCostCfg {
  int ver;               // 8 = V8 (3003 MHz Tensor-Core), 7 = legacy V7
  bool explicit_v8_env;  // true if DSGB10_BATCH_COST_VER / SCALE / WIDE_SCALE / CAP_US explicitly set
  double scale;
  double wide_scale;
  bool has_cap_override;
  uint32_t cap_tiers[4];  // [0]: S<=5, [1]: S=6..8, [2]: S=9..12, [3]: S=13..16
};

inline const RuntimeCostCfg& runtime_cost_cfg() {
  static const RuntimeCostCfg cfg = [] {
    RuntimeCostCfg c{};
    c.ver = 8;
    c.explicit_v8_env = false;
    if (const char* ev = std::getenv("DSGB10_BATCH_COST_VER"); ev && *ev) {
      c.ver = (std::atoi(ev) == 7) ? 7 : 8;
      c.explicit_v8_env = (c.ver == 8);
    }
    c.scale = 1.0;
    if (const char* es = std::getenv("DSGB10_BATCH_COST_SCALE"); es && *es) {
      const double v = std::atof(es);
      if (std::isfinite(v) && v >= 0.1 && v <= 10.0) c.scale = v;
      c.explicit_v8_env = true;
    }
    c.wide_scale = 1.0;
    if (const char* ew = std::getenv("DSGB10_BATCH_WIDE_SCALE"); ew && *ew) {
      const double v = std::atof(ew);
      if (std::isfinite(v) && v >= 0.1 && v <= 10.0) c.wide_scale = v;
      c.explicit_v8_env = true;
    }
    c.has_cap_override = false;
    c.cap_tiers[0] = 0u;
    c.cap_tiers[1] = 118000u;
    c.cap_tiers[2] = 132000u;
    c.cap_tiers[3] = 145000u;
    const char* ec = std::getenv("DSGB10_BATCH_CAP_US");
    if (ec && *ec) c.explicit_v8_env = true;
    if (!ec || !*ec) ec = std::getenv("DSGB10_BATCH_MAX_STEP_US");
    if (ec && *ec && std::strcmp(ec, "auto") != 0 && std::strcmp(ec, "auto_v8") != 0) {
      c.has_cap_override = true;
      if (std::strcmp(ec, "off") == 0 || std::strcmp(ec, "0") == 0) {
        c.cap_tiers[0] = c.cap_tiers[1] = c.cap_tiers[2] = c.cap_tiers[3] = 0u;
      } else {
        unsigned a = 0, b = 0, d = 0, e = 0;
        const int n = std::sscanf(ec, "%u,%u,%u,%u", &a, &b, &d, &e);
        if (n >= 4) {
          c.cap_tiers[0] = a, c.cap_tiers[1] = b, c.cap_tiers[2] = d, c.cap_tiers[3] = e;
        } else if (n == 3) {
          c.cap_tiers[0] = 0u, c.cap_tiers[1] = a, c.cap_tiers[2] = b, c.cap_tiers[3] = d;
        } else if (n >= 1) {
          c.cap_tiers[0] = a, c.cap_tiers[1] = a, c.cap_tiers[2] = a, c.cap_tiers[3] = a;
        }
      }
    } else if (ec && std::strcmp(ec, "auto_v8") == 0) {
      c.explicit_v8_env = true;
    }
    return c;
  }();
  return cfg;
}

}  // namespace detail_cost

inline bool batch_runtime_env_active() { return detail_cost::runtime_cost_cfg().explicit_v8_env; }

// Runtime V8-default cost table lookup with DSGB10_BATCH_COST_SCALE / DSGB10_BATCH_WIDE_SCALE applied
// and monotonicity across buckets 1..31 preserved on all 4 TP ranks.
inline void batch_fill_runtime_cost_us(int S, uint32_t out[kBatchCostBuckets]) {
  out[0] = 0u;
  if (S < 1 || S > ops::kMaxSess) {
    for (int b = 1; b < kBatchCostBuckets; ++b) out[b] = 0u;
    return;
  }
  const auto& cfg = detail_cost::runtime_cost_cfg();
  const uint32_t* row = (cfg.ver == 7) ? kBatchCostUsV7[S] : kBatchCostUsV8[S];
  uint32_t prev = 0u;
  for (int b = 1; b < kBatchCostBuckets; ++b) {
    const double mult = cfg.scale * (b > kDecodeRows ? cfg.wide_scale : 1.0);
    uint32_t v = (uint32_t)std::llround((double)row[b] * mult);
    if (v < 1u) v = 1u;
    if (v < prev) v = prev;
    out[b] = v;
    prev = v;
  }
}

inline uint32_t batch_runtime_cost_us(int S, int b) {
  if (S < 1 || S > ops::kMaxSess || b < 1 || b >= kBatchCostBuckets) return 0u;
  uint32_t row[kBatchCostBuckets];
  batch_fill_runtime_cost_us(S, row);
  return row[b];
}

inline uint32_t batch_runtime_tail_us(int S, int b) {
  const uint32_t base = batch_runtime_cost_us(S, b);
  return b <= kDecodeRows ? (uint32_t)(((uint64_t)base * 106ULL) / 100ULL)
                          : (uint32_t)(((uint64_t)base * 108ULL) / 100ULL);
}

// Runtime V8-default per-S ITL tail cap (DSGB10_BATCH_CAP_US / DSGB10_BATCH_MAX_STEP_US):
//   Auto V8 defaults (3003 MHz Wide128):
//     S <= 5   : uncapped (0)
//     S = 6..8 : 115,000 us (allows Rb up to 96..128)
//     S = 9..12: 130,000 us (allows Rb up to 128)
//     S = 13..16: 140,000 us (allows Rb up to 128..160)
inline uint32_t batch_runtime_max_step_us(int S) {
  if (S < 1) return 0u;
  const auto& cfg = detail_cost::runtime_cost_cfg();
  if (!cfg.has_cap_override && cfg.ver == 7) {
    if (S <= 5) return 0u;
    if (S <= 8) return 72000u;
    if (S <= 12) return 95000u;
    return 104000u;
  }
  if (S <= 5) return cfg.cap_tiers[0];
  if (S <= 8) return cfg.cap_tiers[1];
  if (S <= 12) return cfg.cap_tiers[2];
  return cfg.cap_tiers[3];
}

inline uint32_t batch_runtime_allowed_mask(int S, int rows_cap, uint32_t max_step_us) {
  if (S < 1 || S > ops::kMaxSess) return 0u;
  uint32_t row[kBatchCostBuckets];
  batch_fill_runtime_cost_us(S, row);
  uint32_t mask = 0u;
  const int lim = rows_cap < kMaxRows ? rows_cap : kMaxRows;
  for (int R = S; R <= lim; ++R) {
    const int b = ops::spec_body(R) + 1;
    if (b >= 1 && b < kBatchCostBuckets && row[b] > 0u) {
      const uint32_t tail = b <= kDecodeRows ? (uint32_t)(((uint64_t)row[b] * 106ULL) / 100ULL)
                                             : (uint32_t)(((uint64_t)row[b] * 108ULL) / 100ULL);
      if (max_step_us == 0u || tail <= max_step_us) mask |= (1u << b);
    }
  }
  const int b0 = ops::spec_body(S) + 1;
  if (b0 >= 1 && b0 < kBatchCostBuckets) mask |= (1u << b0);
  return mask;
}

inline int batch_runtime_resume_row_cap(int S, int rows_cap, uint32_t max_step_us) {
  if (max_step_us == 0u || S < 1 || S > ops::kMaxSess) return rows_cap;
  const uint32_t mask = batch_runtime_allowed_mask(S, rows_cap, max_step_us);
  int best = S;
  const int lim = rows_cap < kMaxRows ? rows_cap : kMaxRows;
  for (int R = S; R <= lim; ++R) {
    const int b = ops::spec_body(R) + 1;
    if ((mask >> b) & 1u) best = R;
  }
  return best;
}

// Legacy-compatible entrypoints: preserve exact V7 behavior when no V8/runtime env vars are set
// (keeping phase3b_decode_test green), and seamlessly forward to V8 runtime functions when
// DSGB10_BATCH_COST_VER=8 / DSGB10_BATCH_COST_SCALE / DSGB10_BATCH_CAP_US is active.
inline uint32_t batch_tail_us(int S, int b) {
  if (S < 1 || S > ops::kMaxSess || b < 1 || b >= kBatchCostBuckets) return 0u;
  if (detail_cost::runtime_cost_cfg().explicit_v8_env) return batch_runtime_tail_us(S, b);
  const uint32_t base = kBatchCostUsV7[S][b];
  return b <= kDecodeRows ? (base * 106u) / 100u : (base * 108u) / 100u;
}

inline uint32_t batch_max_step_us(int S) {
  const auto& cfg = detail_cost::runtime_cost_cfg();
  if (cfg.explicit_v8_env || cfg.has_cap_override) return batch_runtime_max_step_us(S);
  if (S <= 5) return 0u;
  if (S <= 8) return 72000u;
  if (S <= 12) return 95000u;
  return 104000u;
}

inline uint32_t batch_allowed_mask(int S, int rows_cap, uint32_t max_step_us) {
  if (S < 1 || S > ops::kMaxSess) return 0u;
  if (detail_cost::runtime_cost_cfg().explicit_v8_env) return batch_runtime_allowed_mask(S, rows_cap, max_step_us);
  uint32_t mask = 0u;
  const int lim = rows_cap < kMaxRows ? rows_cap : kMaxRows;
  for (int R = S; R <= lim; ++R) {
    const int b = ops::spec_body(R) + 1;
    if (b >= 1 && b < kBatchCostBuckets && kBatchCostUsV7[S][b] > 0u) {
      if (max_step_us == 0u || batch_tail_us(S, b) <= max_step_us) mask |= (1u << b);
    }
  }
  const int b0 = ops::spec_body(S) + 1;
  if (b0 >= 1 && b0 < kBatchCostBuckets) mask |= (1u << b0);
  return mask;
}

inline int batch_resume_row_cap(int S, int rows_cap, uint32_t max_step_us) {
  if (max_step_us == 0u || S < 1 || S > ops::kMaxSess) return rows_cap;
  const uint32_t mask = batch_allowed_mask(S, rows_cap, max_step_us);
  int best = S;
  const int lim = rows_cap < kMaxRows ? rows_cap : kMaxRows;
  for (int R = S; R <= lim; ++R) {
    const int b = ops::spec_body(R) + 1;
    if ((mask >> b) & 1u) best = R;
  }
  return best;
}

}  // namespace model
