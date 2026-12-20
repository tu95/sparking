// Phase 3B Decode MoE + Batch/Spec 0-ULP Exactness & Invariant Test Suite.
// Covers:
//   1. MoE Decode kernels: MOE_UP_PRED, k_moe_down_compact<16,7>, k_moe_down_r16_compact<8,7>,
//      k_moe_fused_r16 (baseline, +MOE_UP_PRED, +COMPACT_DN), and k_moe_down_rg_compact32 (R=4, R=7)
//      across M = {1, 4, 6, 8, 10, 14, 16, 24, 32} for BOTH CS=false and CS=true (1-bit scale_code),
//      asserting 0-ULP (0 bit diffs) vs tu95 baseline kernels.
//   2. gemv_fp4w_f32 (DSGB10_HEAD4_MAX_R=32) at R = {1, 8, 12, 16, 24, 32} -> 0-ULP vs per-row reference + OOB guard.
//   3. markov_batch_fixed<2/3/4> (TOP2=false and TOP2=true) vs legacy markov_kernel<true, true> -> 0-ULP exact.
//   4. BATCH_ALLOC_V7 (kBatchCostUsV7 + ITL caps + gmode=2 GPU kernel) & SOLO_NET (kGateNet GPU kernel) invariants.
//
// Peak GPU VRAM stays well under 220 MiB (safe to run alongside live :8888 under flock).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "common/check.h"
#include "dspark/dspark.h"
#include "kernels/dsk.h"
#include "model/batch_cost.h"
#include "model/ops.h"
#include "model/spec_batch.h"

namespace {

uint64_t g_rng = 0xD1B54A32D192ED03ull;
uint32_t rnd32() {
  uint64_t z = (g_rng += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return (uint32_t)(z ^ (z >> 31));
}
float rnd_u01() { return (float)(rnd32() & 0xFFFFFFu) * (1.0f / 16777216.0f); }
float rnd_sym(float scale = 1.0f) { return (rnd_u01() * 2.0f - 1.0f) * scale; }

int g_checks = 0;
int g_fails = 0;
size_t g_live_alloc = 0;
size_t g_peak_alloc = 0;
size_t g_base_free = 0;

template <typename T>
void gpu_alloc(T** ptr, size_t bytes) {
  CUDA_CHECK(cudaMalloc(ptr, bytes));
  g_live_alloc += bytes;
  if (g_live_alloc > g_peak_alloc) g_peak_alloc = g_live_alloc;
}

template <typename T>
void gpu_free(T* ptr, size_t bytes) {
  if (!ptr) return;
  CUDA_CHECK(cudaFree(ptr));
  g_live_alloc = g_live_alloc >= bytes ? (g_live_alloc - bytes) : 0;
}

void track_vram(const char* tag) {
  size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  if (g_base_free == 0) g_base_free = free_b;
  const double uma_delta = g_base_free > free_b ? (double)(g_base_free - free_b) / 1048576.0 : 0.0;
  std::printf("[VRAM] %-28s live_alloc=%.1f MiB (peak_alloc=%.1f MiB, uma_delta=%.1f MiB)\n", tag,
              (double)g_live_alloc / 1048576.0, (double)g_peak_alloc / 1048576.0, uma_delta);
}

void require(bool ok, const char* msg) {
  ++g_checks;
  if (ok) return;
  ++g_fails;
  std::fprintf(stderr, "FAIL: %s\n", msg);
}

int count_bit_diffs_f32(const float* a, const float* b, size_t n, float* max_abs_out = nullptr) {
  int diffs = 0;
  float max_abs = 0.f;
  for (size_t i = 0; i < n; ++i) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, a + i, 4);
    std::memcpy(&ub, b + i, 4);
    if (ua != ub) {
      ++diffs;
      const float d = std::fabs(a[i] - b[i]);
      if (d > max_abs) max_abs = d;
    }
  }
  if (max_abs_out) *max_abs_out = max_abs;
  return diffs;
}

int count_bit_diffs_u16(const uint16_t* a, const uint16_t* b, size_t n) {
  int diffs = 0;
  for (size_t i = 0; i < n; ++i)
    if (a[i] != b[i]) ++diffs;
  return diffs;
}

void assert_zero_ulp_f32(const char* label, const float* ref, const float* tst, size_t n) {
  float max_abs = 0.f;
  const int diffs = count_bit_diffs_f32(ref, tst, n, &max_abs);
  ++g_checks;
  if (diffs != 0) {
    ++g_fails;
    std::fprintf(stderr, "FAIL [0-ULP] %s: %d / %zu bit diffs (max_abs=%.6g)\n", label, diffs, n, max_abs);
    for (size_t i = 0, shown = 0; i < n && shown < 5; ++i) {
      uint32_t ua = 0, ub = 0;
      std::memcpy(&ua, ref + i, 4);
      std::memcpy(&ub, tst + i, 4);
      if (ua != ub) {
        std::fprintf(stderr, "  idx=%zu ref=%.8g (0x%08x) tst=%.8g (0x%08x)\n", i, ref[i], ua, tst[i], ub);
        ++shown;
      }
    }
  }
}

uint16_t f32_to_bf16_bits(float v) {
  __nv_bfloat16 b = __float2bfloat16_rn(v);
  uint16_t u = 0;
  std::memcpy(&u, &b, 2);
  return u;
}

// =================================================================================================
// Test 1: MoE Decode 0-ULP Exactness (M = {1,4,6,8,10,14,16,24,32}, CS=false & CS=true)
// =================================================================================================
void test_moe_decode(cudaStream_t st) {
  std::printf("\n=== Test 1: MoE Decode 0-ULP (M={1,4,6,8,10,14,16,24,32}, CS=false & CS=true) ===\n");
  constexpr int kE = 24;  // ~122 MiB total GPU VRAM (well under 220 MiB cap)
  constexpr int kDim = 5120;
  constexpr int kInter = 576;
  constexpr int kMaxM = 32;
  constexpr int kKB1 = kDim / 32;    // 160
  constexpr int kKB2 = kInter / 32;  // 18

  const size_t w13_e = (size_t)kInter * (kDim / 2);
  const size_t s13_e = (size_t)kInter * kKB1;
  const size_t w2_e = (size_t)kDim * (kInter / 2);
  const size_t s2_e = (size_t)kDim * kKB2;

  uint8_t *w1_d = nullptr, *s1_d = nullptr, *w3_d = nullptr, *s3_d = nullptr, *w2_d = nullptr, *s2_d = nullptr;
  uint8_t *sh_w1_d = nullptr, *sh_s1_d = nullptr, *sh_w3_d = nullptr, *sh_s3_d = nullptr, *sh_w2_d = nullptr,
          *sh_s2_d = nullptr;
  uint32_t *c1_d = nullptr, *c3_d = nullptr, *c2_d = nullptr;

  gpu_alloc(&w1_d, (size_t)kE * w13_e);
  gpu_alloc(&s1_d, (size_t)kE * s13_e);
  gpu_alloc(&w3_d, (size_t)kE * w13_e);
  gpu_alloc(&s3_d, (size_t)kE * s13_e);
  gpu_alloc(&w2_d, (size_t)kE * w2_e);
  gpu_alloc(&s2_d, (size_t)kE * s2_e);

  const size_t sh_w_bytes = (size_t)kInter * kDim;
  const size_t sh_s_bytes = (size_t)(kInter / 32) * (kDim / 32);
  gpu_alloc(&sh_w1_d, sh_w_bytes);
  gpu_alloc(&sh_s1_d, sh_s_bytes);
  gpu_alloc(&sh_w3_d, sh_w_bytes);
  gpu_alloc(&sh_s3_d, sh_s_bytes);
  gpu_alloc(&sh_w2_d, sh_w_bytes);
  gpu_alloc(&sh_s2_d, sh_s_bytes);

  // Small temporary staging buffers for expert-by-expert tiling (keeps peak VRAM tiny).
  uint8_t *tmp_w_d = nullptr, *tmp_s_d = nullptr, *tmp_sh_d = nullptr;
  gpu_alloc(&tmp_w_d, w13_e);
  gpu_alloc(&tmp_s_d, s13_e);
  gpu_alloc(&tmp_sh_d, sh_w_bytes);

  std::vector<uint8_t> h_w(w13_e);
  std::vector<uint8_t> h_s(s13_e);
  auto fill_fp4_expert = [&](uint8_t* wt_dst, uint8_t* st_dst, int N, int K, int e) {
    const size_t wb = (size_t)N * (K / 2);
    const size_t sb = (size_t)N * (K / 32);
    for (size_t i = 0; i < wb; ++i) h_w[i] = (uint8_t)(rnd32() & 0xFFu);
    // ~94% scales in {125, 126} and ~6% outliers {124, 127} so ScaleCode exercises BOTH coded & raw-flagged steps.
    for (size_t i = 0; i < sb; ++i) {
      const uint32_t r = rnd32() % 100u;
      h_s[i] = (r < 48u) ? 125u : (r < 94u) ? 126u : (r < 97u) ? 124u : 127u;
    }
    CUDA_CHECK(cudaMemcpyAsync(tmp_w_d, h_w.data(), wb, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(tmp_s_d, h_s.data(), sb, cudaMemcpyHostToDevice, st));
    dsk::tile_fp4(tmp_w_d, tmp_s_d, wt_dst + (size_t)e * wb, st_dst + (size_t)e * sb, N, K, st);
  };

  for (int e = 0; e < kE; ++e) {
    fill_fp4_expert(w1_d, s1_d, kInter, kDim, e);
    fill_fp4_expert(w3_d, s3_d, kInter, kDim, e);
    fill_fp4_expert(w2_d, s2_d, kDim, kInter, e);
  }

  // Shared expert FP8 weights (safe finite e4m3 bytes: avoid 0x7F/0xFF NaN) + scales in {124..127}.
  std::vector<uint8_t> h_sh_w(sh_w_bytes);
  std::vector<uint8_t> h_sh_s(sh_s_bytes);
  auto fill_sh = [&](uint8_t* w_dst, uint8_t* s_dst, int N, int K) {
    for (size_t i = 0; i < sh_w_bytes; ++i) {
      uint8_t b = (uint8_t)(rnd32() & 0xFFu);
      if ((b & 0x7Fu) > 0x70u) b = (uint8_t)((b & 0x80u) | 0x38u);  // keep finite moderate e4m3
      h_sh_w[i] = b;
    }
    for (size_t i = 0; i < sh_s_bytes; ++i) h_sh_s[i] = (uint8_t)(124u + (rnd32() & 3u));
    CUDA_CHECK(cudaMemcpyAsync(tmp_sh_d, h_sh_w.data(), sh_w_bytes, cudaMemcpyHostToDevice, st));
    dsk::tile_fp8(tmp_sh_d, w_dst, N, K, st);
    CUDA_CHECK(cudaMemcpyAsync(s_dst, h_sh_s.data(), sh_s_bytes, cudaMemcpyHostToDevice, st));
  };
  fill_sh(sh_w1_d, sh_s1_d, kInter, kDim);
  fill_sh(sh_w3_d, sh_s3_d, kInter, kDim);
  fill_sh(sh_w2_d, sh_s2_d, kDim, kInter);
  CUDA_CHECK(cudaStreamSynchronize(st));
  gpu_free(tmp_w_d, w13_e);
  gpu_free(tmp_s_d, s13_e);
  gpu_free(tmp_sh_d, sh_w_bytes);

  // Build 1-bit ScaleCodes for w1, w3, w2.
  const size_t c1_words = dsk::scale_code_words(kE, kInter, kKB1);
  const size_t c3_words = dsk::scale_code_words(kE, kInter, kKB1);
  const size_t c2_words = dsk::scale_code_words(kE, kDim, kKB2);
  gpu_alloc(&c1_d, c1_words * sizeof(uint32_t));
  gpu_alloc(&c3_d, c3_words * sizeof(uint32_t));
  gpu_alloc(&c2_d, c2_words * sizeof(uint32_t));
  int b1 = 0, b3 = 0, b2 = 0;
  const double cov1 = dsk::scale_code(s1_d, kE, kInter, kKB1, c1_d, &b1, st);
  const double cov3 = dsk::scale_code(s3_d, kE, kInter, kKB1, c3_d, &b3, st);
  const double cov2 = dsk::scale_code(s2_d, kE, kDim, kKB2, c2_d, &b2, st);
  std::printf("ScaleCode coverage: c1=%.1f%% (b=%d), c3=%.1f%% (b=%d), c2=%.1f%% (b=%d)\n", cov1 * 100.0, b1,
              cov3 * 100.0, b3, cov2 * 100.0, b2);
  require(cov1 > 0.05 && cov1 < 0.99 && cov2 > 0.05 && cov2 < 0.99,
          "ScaleCode must exercise both 1-bit coded and raw-flagged groups");

  dsk::MoeWeights mw_raw{w1_d, s1_d, w3_d, s3_d, w2_d, s2_d, sh_w1_d, sh_s1_d, sh_w3_d, sh_s3_d, sh_w2_d, sh_s2_d};
  dsk::MoeWeights mw_cs = mw_raw;
  mw_cs.c1 = dsk::ScaleCode{c1_d, (uint32_t)b1 * 0x01010101u};
  mw_cs.c3 = dsk::ScaleCode{c3_d, (uint32_t)b3 * 0x01010101u};
  mw_cs.c2 = dsk::ScaleCode{c2_d, (uint32_t)b2 * 0x01010101u};

  // Activations, router logits/bias, idx/wts, workspaces, outputs.
  __nv_bfloat16* x_d = nullptr;
  uint8_t *xq_d = nullptr, *xs_d = nullptr;
  float *logits_d = nullptr, *bias_d = nullptr, *wts_d = nullptr, *y_ref_d = nullptr, *y_tst_d = nullptr;
  int* idx_d = nullptr;
  void *ws_moe_d = nullptr, *ws_rows_d = nullptr;

  const size_t ws_moe_bytes = dsk::moe_workspace_bytes();
  const size_t ws_rows_bytes = dsk::moe_rows_workspace_bytes();
  gpu_alloc(&x_d, (size_t)kMaxM * kDim * sizeof(__nv_bfloat16));
  gpu_alloc(&xq_d, (size_t)kMaxM * kDim);
  gpu_alloc(&xs_d, (size_t)kMaxM * kKB1);
  gpu_alloc(&logits_d, (size_t)kMaxM * kE * sizeof(float));
  gpu_alloc(&bias_d, (size_t)kE * sizeof(float));
  gpu_alloc(&idx_d, (size_t)kMaxM * dsk::kTopK * sizeof(int));
  gpu_alloc(&wts_d, (size_t)kMaxM * dsk::kTopK * sizeof(float));
  gpu_alloc(&ws_moe_d, ws_moe_bytes);
  gpu_alloc(&ws_rows_d, ws_rows_bytes);
  gpu_alloc(&y_ref_d, (size_t)kMaxM * kDim * sizeof(float));
  gpu_alloc(&y_tst_d, (size_t)kMaxM * kDim * sizeof(float));
  CUDA_CHECK(cudaMemsetAsync(ws_moe_d, 0, ws_moe_bytes, st));
  CUDA_CHECK(cudaMemsetAsync(ws_rows_d, 0, ws_rows_bytes, st));

  track_vram("Phase 1 MoE allocated");
  dsk::moe_init();

  std::vector<uint16_t> h_x((size_t)kMaxM * kDim);
  for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = f32_to_bf16_bits(rnd_sym(0.5f));
  std::vector<float> h_logits((size_t)kMaxM * kE);
  std::vector<float> h_bias(kE);
  // Make experts 0..2 slightly hotter so at M=32 some experts have cnt > 16 (testing multi-group s0 += 16).
  for (int e = 0; e < kE; ++e) h_bias[e] = (e < 3 ? 0.8f : 0.0f) + rnd_sym(0.15f);
  for (int m = 0; m < kMaxM; ++m)
    for (int e = 0; e < kE; ++e) h_logits[(size_t)m * kE + e] = rnd_sym(1.5f);

  CUDA_CHECK(cudaMemcpyAsync(x_d, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(logits_d, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(bias_d, h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice, st));
  dsk::act_quant(x_d, kMaxM, kDim, xq_d, xs_d, st);

  std::vector<float> h_ref((size_t)kMaxM * kDim);
  std::vector<float> h_tst((size_t)kMaxM * kDim);
  constexpr float kRouteScale = 2.5f;

  for (int cs_mode = 0; cs_mode < 2; ++cs_mode) {
    const dsk::MoeWeights& mw = cs_mode ? mw_cs : mw_raw;
    const char* cs_str = cs_mode ? "CS=1" : "CS=0";

    // --- M in {1, 4, 6, 8} ---
    const int ms_small[] = {1, 4, 6, 8};
    for (int M : ms_small) {
      dsk::router_topk(logits_d, bias_d, M, kE, idx_d, wts_d, kRouteScale, st);

      dsk::MoeCfg base{};
      base.down = (M == 1) ? 2 : 4;
      base.compact = false;
      base.up_pred = 0;
      base.down_geom = 0;
      CUDA_CHECK(cudaMemsetAsync(y_ref_d, 0x5A, (size_t)M * kDim * 4, st));
      dsk::moe_routed(xq_d, xs_d, M, logits_d, bias_d, kE, kRouteScale, mw, ws_moe_d, y_ref_d, base, st);
      CUDA_CHECK(cudaMemcpyAsync(h_ref.data(), y_ref_d, (size_t)M * kDim * 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));

      auto run_check_small = [&](const char* name, bool routed, dsk::MoeCfg cfg) {
        CUDA_CHECK(cudaMemsetAsync(y_tst_d, 0xA5, (size_t)M * kDim * 4, st));
        if (routed)
          dsk::moe_routed(xq_d, xs_d, M, logits_d, bias_d, kE, kRouteScale, mw, ws_moe_d, y_tst_d, cfg, st);
        else
          dsk::moe(xq_d, xs_d, M, idx_d, wts_d, mw, ws_moe_d, y_tst_d, cfg, st);
        CUDA_CHECK(cudaMemcpyAsync(h_tst.data(), y_tst_d, (size_t)M * kDim * 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        char buf[128];
        std::snprintf(buf, sizeof buf, "MoE %s M=%d %s", cs_str, M, name);
        assert_zero_ulp_f32(buf, h_ref.data(), h_tst.data(), (size_t)M * kDim);
      };

      // A. EXT_ROUTE baseline (p.logits == nullptr)
      run_check_small("ext_route_base", false, base);
      // B. MOE_UP_PRED (FusedRouter=true and FusedRouter=false)
      dsk::MoeCfg c_pred = base;
      c_pred.up_pred = 1;
      run_check_small("up_pred_fused_router", true, c_pred);
      run_check_small("up_pred_ext_route", false, c_pred);
      // C. k_moe_down_compact<16, 4> and <16, 7> (M >= 2)
      if (M >= 2) {
        dsk::MoeCfg c_cmp4 = c_pred;
        c_cmp4.compact = true;
        c_cmp4.down_geom = 0;
        run_check_small("down_compact_R4", false, c_cmp4);

        dsk::MoeCfg c_cmp7 = c_pred;
        c_cmp7.compact = true;
        c_cmp7.down_geom = (M <= 4) ? 2 : 1;  // dg_small=2 forces R=7 at M=4 (vs v2_54); dg_small=1 at M=6,8
        run_check_small("down_compact_R7", false, c_cmp7);
      }
    }

    // --- M in {10, 14, 16} ---
    const int ms_mid[] = {10, 14, 16};
    for (int M : ms_mid) {
      dsk::router_topk(logits_d, bias_d, M, kE, idx_d, wts_d, kRouteScale, st);

      dsk::MoeCfg base{};
      base.down16 = 2;
      base.compact = false;
      base.up_pred = 0;
      base.down_geom = 0;
      base.fused_r16 = 0;
      CUDA_CHECK(cudaMemsetAsync(y_ref_d, 0x5A, (size_t)M * kDim * 4, st));
      dsk::moe_routed(xq_d, xs_d, M, logits_d, bias_d, kE, kRouteScale, mw, ws_moe_d, y_ref_d, base, st);
      CUDA_CHECK(cudaMemcpyAsync(h_ref.data(), y_ref_d, (size_t)M * kDim * 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));

      auto run_check_mid = [&](const char* name, bool routed, dsk::MoeCfg cfg) {
        CUDA_CHECK(cudaMemsetAsync(y_tst_d, 0xA5, (size_t)M * kDim * 4, st));
        if (routed)
          dsk::moe_routed(xq_d, xs_d, M, logits_d, bias_d, kE, kRouteScale, mw, ws_moe_d, y_tst_d, cfg, st);
        else
          dsk::moe(xq_d, xs_d, M, idx_d, wts_d, mw, ws_moe_d, y_tst_d, cfg, st);
        CUDA_CHECK(cudaMemcpyAsync(h_tst.data(), y_tst_d, (size_t)M * kDim * 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        char buf[128];
        std::snprintf(buf, sizeof buf, "MoE %s M=%d %s", cs_str, M, name);
        assert_zero_ulp_f32(buf, h_ref.data(), h_tst.data(), (size_t)M * kDim);
      };

      // Separate r16: EXT_ROUTE + MOE_UP_PRED
      dsk::MoeCfg c_sep = base;
      c_sep.up_pred = 1;
      run_check_mid("sep_r16_up_pred_fused_router", true, c_sep);
      run_check_mid("sep_r16_up_pred_ext_route", false, c_sep);

      // Separate r16: k_moe_down_r16_compact<8, 4> & <8, 7>
      dsk::MoeCfg c_r4 = c_sep;
      c_r4.compact = true;
      c_r4.down_geom = 0;
      run_check_mid("down_r16_compact_R4", false, c_r4);

      dsk::MoeCfg c_r7 = c_sep;
      c_r7.compact = true;
      c_r7.down_geom = 1;
      run_check_mid("down_r16_compact_R7", false, c_r7);

      // Fused r16: baseline, +MOE_UP_PRED, +COMPACT_DN (both FusedRouter and EXT_ROUTE)
      dsk::MoeCfg c_f0 = base;
      c_f0.fused_r16 = 1;
      run_check_mid("fused_r16_base", true, c_f0);
      run_check_mid("fused_r16_base_ext", false, c_f0);

      dsk::MoeCfg c_fp = c_f0;
      c_fp.up_pred = 1;
      run_check_mid("fused_r16_up_pred", true, c_fp);
      run_check_mid("fused_r16_up_pred_ext", false, c_fp);

      dsk::MoeCfg c_fc = c_fp;
      c_fc.down_geom = 1;
      run_check_mid("fused_r16_compact_dn", true, c_fc);
      run_check_mid("fused_r16_compact_dn_ext", false, c_fc);
    }

    // --- M in {24, 32} (wide moe_rows) ---
    const int ms_wide[] = {24, 32};
    for (int M : ms_wide) {
      dsk::router_topk(logits_d, bias_d, M, kE, idx_d, wts_d, kRouteScale, st);

      CUDA_CHECK(cudaMemsetAsync(y_ref_d, 0x5A, (size_t)M * kDim * 4, st));
      dsk::moe_rows(xq_d, xs_d, M, idx_d, wts_d, mw, ws_rows_d, y_ref_d, st, 0, /*down_rg32=*/0, /*wide=*/0);
      CUDA_CHECK(cudaMemcpyAsync(h_ref.data(), y_ref_d, (size_t)M * kDim * 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));

      // Cross-check wide baseline vs two decode moe() chunks (0..15 and 16..M-1)
      dsk::MoeCfg c_dec{};
      c_dec.down16 = 2;
      c_dec.down = 4;
      c_dec.fused_r16 = 0;
      CUDA_CHECK(cudaMemsetAsync(y_tst_d, 0xA5, (size_t)M * kDim * 4, st));
      dsk::moe(xq_d, xs_d, 16, idx_d, wts_d, mw, ws_moe_d, y_tst_d, c_dec, st);
      dsk::moe(xq_d + (size_t)16 * kDim, xs_d + (size_t)16 * kKB1, M - 16, idx_d + 16 * dsk::kTopK,
               wts_d + 16 * dsk::kTopK, mw, ws_moe_d, y_tst_d + (size_t)16 * kDim, c_dec, st);
      CUDA_CHECK(cudaMemcpyAsync(h_tst.data(), y_tst_d, (size_t)M * kDim * 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      {
        char buf[128];
        std::snprintf(buf, sizeof buf, "MoE %s M=%d moe_rows_base_vs_decode", cs_str, M);
        assert_zero_ulp_f32(buf, h_ref.data(), h_tst.data(), (size_t)M * kDim);
      }

      // k_moe_down_rg_compact32 R=4 (down_rg32=1, wide=0)
      CUDA_CHECK(cudaMemsetAsync(y_tst_d, 0xA5, (size_t)M * kDim * 4, st));
      dsk::moe_rows(xq_d, xs_d, M, idx_d, wts_d, mw, ws_rows_d, y_tst_d, st, 0, /*down_rg32=*/1, /*wide=*/0);
      CUDA_CHECK(cudaMemcpyAsync(h_tst.data(), y_tst_d, (size_t)M * kDim * 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      {
        char buf[128];
        std::snprintf(buf, sizeof buf, "MoE %s M=%d down_rg_compact32_R4", cs_str, M);
        assert_zero_ulp_f32(buf, h_ref.data(), h_tst.data(), (size_t)M * kDim);
      }

      // k_moe_down_rg_compact32 R=7 (down_rg32=1, wide=1)
      CUDA_CHECK(cudaMemsetAsync(y_tst_d, 0xA5, (size_t)M * kDim * 4, st));
      dsk::moe_rows(xq_d, xs_d, M, idx_d, wts_d, mw, ws_rows_d, y_tst_d, st, 0, /*down_rg32=*/1, /*wide=*/1);
      CUDA_CHECK(cudaMemcpyAsync(h_tst.data(), y_tst_d, (size_t)M * kDim * 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      {
        char buf[128];
        std::snprintf(buf, sizeof buf, "MoE %s M=%d down_rg_compact32_R7", cs_str, M);
        assert_zero_ulp_f32(buf, h_ref.data(), h_tst.data(), (size_t)M * kDim);
      }
    }
    std::printf("  [%s] all M={1,4,6,8,10,14,16,24,32} variants checked.\n", cs_str);
  }

  gpu_free(w1_d, (size_t)kE * w13_e);
  gpu_free(s1_d, (size_t)kE * s13_e);
  gpu_free(w3_d, (size_t)kE * w13_e);
  gpu_free(s3_d, (size_t)kE * s13_e);
  gpu_free(w2_d, (size_t)kE * w2_e);
  gpu_free(s2_d, (size_t)kE * s2_e);
  gpu_free(sh_w1_d, sh_w_bytes);
  gpu_free(sh_s1_d, sh_s_bytes);
  gpu_free(sh_w3_d, sh_w_bytes);
  gpu_free(sh_s3_d, sh_s_bytes);
  gpu_free(sh_w2_d, sh_w_bytes);
  gpu_free(sh_s2_d, sh_s_bytes);
  gpu_free(c1_d, c1_words * sizeof(uint32_t));
  gpu_free(c3_d, c3_words * sizeof(uint32_t));
  gpu_free(c2_d, c2_words * sizeof(uint32_t));
  gpu_free(x_d, (size_t)kMaxM * kDim * sizeof(__nv_bfloat16));
  gpu_free(xq_d, (size_t)kMaxM * kDim);
  gpu_free(xs_d, (size_t)kMaxM * kKB1);
  gpu_free(logits_d, (size_t)kMaxM * kE * sizeof(float));
  gpu_free(bias_d, (size_t)kE * sizeof(float));
  gpu_free(idx_d, (size_t)kMaxM * dsk::kTopK * sizeof(int));
  gpu_free(wts_d, (size_t)kMaxM * dsk::kTopK * sizeof(float));
  gpu_free(ws_moe_d, ws_moe_bytes);
  gpu_free(ws_rows_d, ws_rows_bytes);
  gpu_free(y_ref_d, (size_t)kMaxM * kDim * sizeof(float));
  gpu_free(y_tst_d, (size_t)kMaxM * kDim * sizeof(float));
  CUDA_CHECK(cudaStreamSynchronize(st));
  track_vram("Phase 1 MoE freed");
}

// =================================================================================================
// Test 2: gemv_fp4w_f32 (DSGB10_HEAD4_MAX_R=32) at R = {1, 8, 12, 16, 24, 32}
// =================================================================================================
float decode_e2m1(uint8_t nib) {
  static constexpr float kTab[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float mag = kTab[nib & 7u];
  return (nib & 8u) ? -mag : mag;
}

void test_gemv_fp4_r32(cudaStream_t st) {
  std::printf("\n=== Test 2: gemv_fp4w_f32 (DSGB10_HEAD4_MAX_R up to 32) at R={1,8,12,16,24,32} ===\n");
  require(dspark::head4_max_r_cfg() == 8, "DSGB10_HEAD4_MAX_R default must be 8 for baseline parity");

  constexpr int N = 4096;
  constexpr int K = 5120;
  constexpr int kMaxR = 32;
  constexpr int kGuardRows = 2;
  constexpr int J = K / 128;

  const size_t w_bytes = (size_t)(N / 8) * J * 512;
  const size_t s_bytes = (size_t)(N / 8) * J * 32;
  std::vector<uint8_t> h_w(w_bytes);
  std::vector<uint8_t> h_s(s_bytes);
  std::vector<uint16_t> h_x((size_t)kMaxR * K);
  for (size_t i = 0; i < w_bytes; ++i) h_w[i] = (uint8_t)(rnd32() & 0xFFu);
  // Scales <= 128 per gemv_fp4w_f32 contract (scales <= 2.0).
  for (size_t i = 0; i < s_bytes; ++i) h_s[i] = (uint8_t)(122u + (rnd32() % 7u));
  for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = f32_to_bf16_bits(rnd_sym(0.25f));

  uint8_t *w_d = nullptr, *s_d = nullptr;
  __nv_bfloat16* x_d = nullptr;
  float *y_ref_d = nullptr, *y_tst_d = nullptr;
  gpu_alloc(&w_d, w_bytes);
  gpu_alloc(&s_d, s_bytes);
  gpu_alloc(&x_d, h_x.size() * sizeof(__nv_bfloat16));
  gpu_alloc(&y_ref_d, (size_t)kMaxR * N * sizeof(float));
  gpu_alloc(&y_tst_d, (size_t)(kMaxR + kGuardRows) * N * sizeof(float));
  CUDA_CHECK(cudaMemcpyAsync(w_d, h_w.data(), w_bytes, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(s_d, h_s.data(), s_bytes, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(x_d, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, st));
  track_vram("Phase 2 FP4 GEMV allocated");

  const dsk::GemvCfg cfgs[] = {
      dsk::GemvCfg{2, 1, 8, false},  // exact DSpark draft_batch_head ch8 config
      dsk::GemvCfg{1, 1, 8, false},
      dsk::GemvCfg{4, 1, 8, false},
  };
  const int rs[] = {1, 8, 12, 16, 24, 32};
  std::vector<float> h_ref((size_t)kMaxR * N);
  std::vector<float> h_tst((size_t)(kMaxR + kGuardRows) * N);
  constexpr uint32_t kSentinel = 0xDEADBEEFu;

  for (const dsk::GemvCfg& cfg : cfgs) {
    // Reference: per-row M=1 calls using the same cfg (exact same K-split reduction).
    for (int r = 0; r < kMaxR; ++r)
      dsk::gemv_fp4w_f32(x_d + (size_t)r * K, 1, w_d, s_d, N, K, y_ref_d + (size_t)r * N, cfg, st);
    CUDA_CHECK(cudaMemcpyAsync(h_ref.data(), y_ref_d, (size_t)kMaxR * N * 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    // Sanity-check one output (row 0, col 0) against independent CPU decode of MXFP4 tile layout.
    if (cfg.mt == 2) {
      double acc_cpu = 0.0;
      for (int j = 0; j < J; ++j) {
        const size_t tile_w = (size_t)j * 512;  // n/8 = 0
        const size_t tile_s = (size_t)j * 32;   // n/8 = 0, g = 0
        for (int t = 0; t < 4; ++t) {
          const int lane = t;  // g = 0
          const uint8_t* p16 = h_w.data() + tile_w + 16 * lane;
          const uint8_t s0 = h_s[tile_s + (t >> 1)];
          const uint8_t s1 = h_s[tile_s + 2 + (t >> 1)];
          const float sf0 = std::ldexp(1.0f, (int)s0 - 127);
          const float sf1 = std::ldexp(1.0f, (int)s1 - 127);
          for (int i = 0; i < 16; ++i) {
            const uint8_t b0 = p16[i >> 1];
            const float w0 = decode_e2m1((i & 1) ? (b0 >> 4) : (b0 & 0xFu)) * sf0;
            __nv_bfloat16 xb0;
            std::memcpy(&xb0, &h_x[128 * j + 16 * t + i], 2);
            acc_cpu += (double)__bfloat162float(xb0) * (double)w0;

            const uint8_t b1 = p16[8 + (i >> 1)];
            const float w1 = decode_e2m1((i & 1) ? (b1 >> 4) : (b1 & 0xFu)) * sf1;
            __nv_bfloat16 xb1;
            std::memcpy(&xb1, &h_x[128 * j + 64 + 16 * t + i], 2);
            acc_cpu += (double)__bfloat162float(xb1) * (double)w1;
          }
        }
      }
      const double err = std::fabs((double)h_ref[0] - acc_cpu);
      require(err < 1e-3, "gemv_fp4w_f32 CPU numerical cross-check (row 0, col 0)");
    }

    for (int R : rs) {
      // Fill output + guard rows with sentinel to catch any OOB writes past row R.
      std::vector<uint32_t> guard_init((size_t)(kMaxR + kGuardRows) * N, kSentinel);
      CUDA_CHECK(cudaMemcpyAsync(y_tst_d, guard_init.data(), guard_init.size() * 4, cudaMemcpyHostToDevice, st));
      dsk::gemv_fp4w_f32(x_d, R, w_d, s_d, N, K, y_tst_d, cfg, st);
      CUDA_CHECK(cudaMemcpyAsync(h_tst.data(), y_tst_d, h_tst.size() * 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));

      char buf[128];
      std::snprintf(buf, sizeof buf, "gemv_fp4w_f32 mt=%d wn=%d wk=%d R=%d", cfg.mt, cfg.wn, cfg.wk, R);
      assert_zero_ulp_f32(buf, h_ref.data(), h_tst.data(), (size_t)R * N);

      int oob = 0;
      for (size_t i = (size_t)R * N; i < (size_t)(R + kGuardRows) * N; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, h_tst.data() + i, 4);
        if (u != kSentinel) ++oob;
      }
      require(oob == 0, "gemv_fp4w_f32 OOB guard check past row R");
    }
  }
  std::printf("  gemv_fp4w_f32 0-ULP + OOB guard passed for mt={1,2,4} x R={1,8,12,16,24,32}.\n");

  gpu_free(w_d, w_bytes);
  gpu_free(s_d, s_bytes);
  gpu_free(x_d, h_x.size() * sizeof(__nv_bfloat16));
  gpu_free(y_ref_d, (size_t)kMaxR * N * sizeof(float));
  gpu_free(y_tst_d, (size_t)(kMaxR + kGuardRows) * N * sizeof(float));
  CUDA_CHECK(cudaStreamSynchronize(st));
  track_vram("Phase 2 FP4 GEMV freed");
}

// =================================================================================================
// Test 3: markov_batch_fixed<2/3/4> (TOP2=false & TOP2=true) vs legacy markov_kernel<true, true>
// =================================================================================================
void test_markov_batch_fixed(cudaStream_t st) {
  std::printf("\n=== Test 3: markov_batch_fixed<2,3,4> vs legacy markov_kernel<true,true> ===\n");
  constexpr int kMaxQ = 4;
  constexpr int kVRows = 4096;  // multiple of 64, keeps VRAM < 10 MiB
  constexpr int kVocabRank = dspark::kVocabRank;
  constexpr int kMarkov = dspark::kMarkov;
  constexpr int kNdb = dspark::kDraftModel;  // 5 (matches default g_ndb)
  constexpr int kTokPool = 512;
  constexpr int kCtas = kVocabRank / 64;     // kMarkovCtas = 505

  std::vector<uint8_t> h_mhead((size_t)kVRows * kMarkov);
  std::vector<uint8_t> h_mscale((size_t)(kVRows / 32) * 8);
  std::vector<uint16_t> h_membed((size_t)kTokPool * kMarkov);
  std::vector<float> h_logits((size_t)kMaxQ * kNdb * kVocabRank, 0.f);

  for (size_t i = 0; i < h_mhead.size(); ++i) {
    uint8_t b = (uint8_t)(rnd32() & 0xFFu);
    if ((b & 0x7Fu) > 0x70u) b = (uint8_t)((b & 0x80u) | 0x38u);
    h_mhead[i] = b;
  }
  for (size_t i = 0; i < h_mscale.size(); ++i) h_mscale[i] = (uint8_t)(124u + (rnd32() & 3u));
  for (size_t i = 0; i < h_membed.size(); ++i) h_membed[i] = f32_to_bf16_bits(rnd_sym(0.5f));
  for (int q = 0; q < kMaxQ; ++q)
    for (int j = 0; j < kNdb; ++j)
      for (int r = 0; r < kVRows; ++r)
        h_logits[((size_t)(q * kNdb + j)) * kVocabRank + r] = rnd_sym(4.0f);

  uint8_t *mhead_d = nullptr, *mscale_d = nullptr;
  uint16_t *membed_d = nullptr, *emb_ref_d = nullptr, *emb_tst_d = nullptr;
  float *logits_d = nullptr, *dl_ref_d = nullptr, *dl_tst_d = nullptr;
  int *ids_d = nullptr, *ent_d = nullptr, *start_d = nullptr;
  dspark::Cand *gcand_d = nullptr, *cta_d = nullptr, *cand_ref_d = nullptr, *cand_tst_d = nullptr;
  dspark::Cand2 *gcand2_d = nullptr, *cta2_d = nullptr, *cand2_d = nullptr;
  unsigned* counter_d = nullptr;
  dspark::NoiseSamp* nz_d = nullptr;

  gpu_alloc(&mhead_d, h_mhead.size());
  gpu_alloc(&mscale_d, h_mscale.size());
  gpu_alloc(&membed_d, h_membed.size() * 2);
  gpu_alloc(&logits_d, h_logits.size() * 4);
  gpu_alloc(&dl_ref_d, h_logits.size() * 4);
  gpu_alloc(&dl_tst_d, h_logits.size() * 4);
  gpu_alloc(&emb_ref_d, (size_t)kMaxQ * kNdb * kMarkov * 2);
  gpu_alloc(&emb_tst_d, (size_t)kMaxQ * kNdb * kMarkov * 2);
  gpu_alloc(&ids_d, 8 * dspark::kMaxEnts * sizeof(int));
  gpu_alloc(&ent_d, kMaxQ * sizeof(int));
  gpu_alloc(&start_d, dspark::kMaxEnts * sizeof(int));
  gpu_alloc(&gcand_d, dspark::kDraft * dspark::kCandStride * sizeof(dspark::Cand));
  gpu_alloc(&cta_d, (size_t)kMaxQ * kCtas * sizeof(dspark::Cand));
  gpu_alloc(&cand_ref_d, dspark::kDraft * dspark::kCandStride * sizeof(dspark::Cand));
  gpu_alloc(&cand_tst_d, dspark::kDraft * dspark::kCandStride * sizeof(dspark::Cand));
  gpu_alloc(&gcand2_d, dspark::kDraft * dspark::kCandStride * sizeof(dspark::Cand2));
  gpu_alloc(&cta2_d, (size_t)kMaxQ * kCtas * sizeof(dspark::Cand2));
  gpu_alloc(&cand2_d, dspark::kDraft * dspark::kCandStride * sizeof(dspark::Cand2));
  gpu_alloc(&counter_d, kMaxQ * sizeof(unsigned));
  gpu_alloc(&nz_d, dspark::kMaxEnts * sizeof(dspark::NoiseSamp));
  track_vram("Phase 3 Markov allocated");

  CUDA_CHECK(cudaMemcpyAsync(mhead_d, h_mhead.data(), h_mhead.size(), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(mscale_d, h_mscale.data(), h_mscale.size(), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(membed_d, h_membed.data(), h_membed.size() * 2, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(logits_d, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice, st));

  // Set up non-trivial entry map, initial token IDs (< kTokPool), start positions, and mixed greedy/Gumbel NoiseSamp.
  int h_ent[kMaxQ] = {2, 5, 1, 7};
  int h_ids[8 * dspark::kMaxEnts] = {};
  int h_start[dspark::kMaxEnts] = {};
  dspark::NoiseSamp h_nz[dspark::kMaxEnts] = {};
  for (int e = 0; e < dspark::kMaxEnts; ++e) {
    h_ids[8 * e] = (int)(rnd32() % kTokPool);
    h_start[e] = 100 + e * 17;
    h_nz[e].seed = 0x123456789ABCDEF0ull ^ (uint64_t)(e * 977 + 13);
    h_nz[e].temperature = (e & 1) ? 0.7f : 0.0f;  // mix greedy and Gumbel-coupled sessions!
    h_nz[e].top_p = 1.0f;
    h_nz[e].top_k = (e & 1) ? dspark::kNoiseGumbel : 0;
    h_nz[e].n_top = 0;
  }
  dspark::Cand h_gcand[dspark::kDraft * dspark::kCandStride] = {};
  dspark::Cand2 h_gcand2[dspark::kDraft * dspark::kCandStride] = {};
  for (int i = 0; i < dspark::kDraft * dspark::kCandStride; ++i) {
    const int t1 = (int)(rnd32() % kTokPool);
    const int t2 = (t1 + 1) % kTokPool;
    h_gcand[i] = dspark::Cand{3.5f, t1};
    h_gcand2[i] = dspark::Cand2{3.5f, 2.5f, t1, t2};
  }
  dspark::CoupleTd ctd{};
  for (int j = 0; j < dspark::kDraft; ++j) ctd.inv[j] = 1.25f;

  CUDA_CHECK(cudaMemcpyAsync(ent_d, h_ent, sizeof h_ent, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(ids_d, h_ids, sizeof h_ids, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(start_d, h_start, sizeof h_start, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(nz_d, h_nz, sizeof h_nz, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(gcand_d, h_gcand, sizeof h_gcand, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(gcand2_d, h_gcand2, sizeof h_gcand2, cudaMemcpyHostToDevice, st));

  std::vector<float> h_dl_ref(kVRows), h_dl_tst(kVRows);
  std::vector<uint16_t> h_emb_ref((size_t)kMaxQ * kNdb * kMarkov), h_emb_tst((size_t)kMaxQ * kNdb * kMarkov);
  dspark::Cand h_cand_ref[dspark::kDraft * dspark::kCandStride];
  dspark::Cand h_cand_tst[dspark::kDraft * dspark::kCandStride];
  dspark::Cand2 h_cand2_tst[dspark::kDraft * dspark::kCandStride];

  for (int Q : {2, 3, 4}) {
    for (int use_nz = 0; use_nz < 2; ++use_nz) {
      const dspark::NoiseSamp* nz_ptr = use_nz ? nz_d : nullptr;
      for (int j = 0; j < 2; ++j) {
        CUDA_CHECK(cudaMemsetAsync(counter_d, 0, kMaxQ * sizeof(unsigned), st));
        CUDA_CHECK(cudaMemsetAsync(dl_ref_d, 0, h_logits.size() * 4, st));
        CUDA_CHECK(cudaMemsetAsync(emb_ref_d, 0, (size_t)kMaxQ * kNdb * kMarkov * 2, st));
        dspark::run_markov_legacy_batch_fp8(j, Q, ids_d, gcand_d, membed_d, mhead_d, mscale_d, logits_d, dl_ref_d,
                                            emb_ref_d, cta_d, cand_ref_d, counter_d, 32320, ent_d, nz_ptr, start_d, ctd,
                                            kVRows, st);

        CUDA_CHECK(cudaMemsetAsync(counter_d, 0, kMaxQ * sizeof(unsigned), st));
        CUDA_CHECK(cudaMemsetAsync(dl_tst_d, 0, h_logits.size() * 4, st));
        CUDA_CHECK(cudaMemsetAsync(emb_tst_d, 0, (size_t)kMaxQ * kNdb * kMarkov * 2, st));
        dspark::run_markov_fixed_batch_fp8(j, Q, ids_d, gcand_d, membed_d, mhead_d, mscale_d, logits_d, dl_tst_d,
                                           emb_tst_d, cta_d, cand_tst_d, counter_d, 32320, ent_d, nz_ptr, start_d, ctd,
                                           kVRows, st);

        CUDA_CHECK(cudaMemcpyAsync(h_cand_ref, cand_ref_d, sizeof h_cand_ref, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(h_cand_tst, cand_tst_d, sizeof h_cand_tst, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(h_emb_ref.data(), emb_ref_d, h_emb_ref.size() * 2, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(h_emb_tst.data(), emb_tst_d, h_emb_tst.size() * 2, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        for (int q = 0; q < Q; ++q) {
          const int idx = j * dspark::kCandStride + q;
          uint32_t vr = 0, vt = 0;
          std::memcpy(&vr, &h_cand_ref[idx].v, 4);
          std::memcpy(&vt, &h_cand_tst[idx].v, 4);
          char buf[128];
          std::snprintf(buf, sizeof buf, "markov_batch_fixed Q=%d nz=%d j=%d q=%d cand", Q, use_nz, j, q);
          require(h_cand_ref[idx].id == h_cand_tst[idx].id && vr == vt, buf);

          const size_t jr = (size_t)(q * kNdb + j);
          CUDA_CHECK(cudaMemcpy(h_dl_ref.data(), dl_ref_d + jr * kVocabRank, kVRows * 4, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(h_dl_tst.data(), dl_tst_d + jr * kVocabRank, kVRows * 4, cudaMemcpyDeviceToHost));
          std::snprintf(buf, sizeof buf, "markov_batch_fixed Q=%d nz=%d j=%d q=%d dl", Q, use_nz, j, q);
          assert_zero_ulp_f32(buf, h_dl_ref.data(), h_dl_tst.data(), kVRows);
        }
        require(count_bit_diffs_u16(h_emb_ref.data(), h_emb_tst.data(), h_emb_ref.size()) == 0,
                "markov_batch_fixed emb 0-ULP");

        // Also test TOP2=true variant (greedy/gumbel cand1 == cand_ref 0-ULP, and cand2 == exact 2nd best over kVRows).
        if (use_nz == 0) {
          CUDA_CHECK(cudaMemsetAsync(counter_d, 0, kMaxQ * sizeof(unsigned), st));
          CUDA_CHECK(cudaMemsetAsync(dl_tst_d, 0, h_logits.size() * 4, st));
          dspark::Top2Cfg t2_off{};
          t2_off.on = 0;  // j>0 picks gcand2.id1 == gcand.id
          dspark::run_markov_fixed_top2_batch_fp8(j, Q, ids_d, gcand2_d, nullptr, membed_d, mhead_d, mscale_d, logits_d,
                                                  dl_tst_d, emb_tst_d, cta2_d, cand2_d, counter_d, 32320, ent_d,
                                                  nullptr, start_d, ctd, nullptr, t2_off, kVRows, st);
          CUDA_CHECK(cudaMemcpyAsync(h_cand2_tst, cand2_d, sizeof h_cand2_tst, cudaMemcpyDeviceToHost, st));
          CUDA_CHECK(cudaStreamSynchronize(st));
          for (int q = 0; q < Q; ++q) {
            const int idx = j * dspark::kCandStride + q;
            const size_t jr = (size_t)(q * kNdb + j);
            CUDA_CHECK(cudaMemcpy(h_dl_tst.data(), dl_tst_d + jr * kVocabRank, kVRows * 4, cudaMemcpyDeviceToHost));
            // Compute CPU exact top-2 over kVRows.
            float b1 = -INFINITY, b2 = -INFINITY;
            int id1 = 1 << 30, id2 = 1 << 30;
            for (int r = 0; r < kVRows; ++r) {
              const float v = h_dl_tst[r];
              const int id = 32320 + r;
              if (v > b1 || (v == b1 && id < id1)) {
                b2 = b1;
                id2 = id1;
                b1 = v;
                id1 = id;
              } else if (v > b2 || (v == b2 && id < id2)) {
                b2 = v;
                id2 = id;
              }
            }
            uint32_t u1a = 0, u1b = 0, u2a = 0, u2b = 0;
            std::memcpy(&u1a, &b1, 4);
            std::memcpy(&u1b, &h_cand2_tst[idx].v1, 4);
            std::memcpy(&u2a, &b2, 4);
            std::memcpy(&u2b, &h_cand2_tst[idx].v2, 4);
            require(h_cand2_tst[idx].id1 == id1 && u1a == u1b && h_cand2_tst[idx].id2 == id2 && u2a == u2b,
                    "markov_batch_fixed<Q,TOP2=true> exact top-2 match");
          }
        }
      }
    }
  }
  std::printf("  markov_batch_fixed<2,3,4> (TOP2=false/true, greedy+Gumbel) 0-ULP passed.\n");

  gpu_free(mhead_d, h_mhead.size());
  gpu_free(mscale_d, h_mscale.size());
  gpu_free(membed_d, h_membed.size() * 2);
  gpu_free(logits_d, h_logits.size() * 4);
  gpu_free(dl_ref_d, h_logits.size() * 4);
  gpu_free(dl_tst_d, h_logits.size() * 4);
  gpu_free(emb_ref_d, (size_t)kMaxQ * kNdb * kMarkov * 2);
  gpu_free(emb_tst_d, (size_t)kMaxQ * kNdb * kMarkov * 2);
  gpu_free(ids_d, 8 * dspark::kMaxEnts * sizeof(int));
  gpu_free(ent_d, kMaxQ * sizeof(int));
  gpu_free(start_d, dspark::kMaxEnts * sizeof(int));
  gpu_free(gcand_d, dspark::kDraft * dspark::kCandStride * sizeof(dspark::Cand));
  gpu_free(cta_d, (size_t)kMaxQ * kCtas * sizeof(dspark::Cand));
  gpu_free(cand_ref_d, dspark::kDraft * dspark::kCandStride * sizeof(dspark::Cand));
  gpu_free(cand_tst_d, dspark::kDraft * dspark::kCandStride * sizeof(dspark::Cand));
  gpu_free(gcand2_d, dspark::kDraft * dspark::kCandStride * sizeof(dspark::Cand2));
  gpu_free(cta2_d, (size_t)kMaxQ * kCtas * sizeof(dspark::Cand2));
  gpu_free(cand2_d, dspark::kDraft * dspark::kCandStride * sizeof(dspark::Cand2));
  gpu_free(counter_d, kMaxQ * sizeof(unsigned));
  gpu_free(nz_d, dspark::kMaxEnts * sizeof(dspark::NoiseSamp));
  CUDA_CHECK(cudaStreamSynchronize(st));
  track_vram("Phase 3 Markov freed");
}

// =================================================================================================
// Test 4: BATCH_ALLOC_V7 & SOLO_NET (kGateNet) Deterministic Host + GPU Kernel Invariants
// =================================================================================================
void test_batch_alloc_v7_and_solo_net(cudaStream_t st) {
  std::printf("\n=== Test 4: BATCH_ALLOC_V7 & SOLO_NET (kGateNet) Deterministic Invariants ===\n");
  using namespace model;
  using namespace model::ops;

  // 4A. Host table monotonicity & ITL tail-cap invariants.
  for (int S = 1; S <= kMaxSess; ++S) {
    for (int b = 1; b + 1 < kBatchCostBuckets; ++b)
      require(kBatchCostUsV7[S][b] > 0 && kBatchCostUsV7[S][b] <= kBatchCostUsV7[S][b + 1],
              "kBatchCostUsV7 monotonically non-decreasing in bucket b");
    const uint32_t cap = batch_max_step_us(S);
    if (S <= 5) require(cap == 0u, "batch_max_step_us(S<=5) == 0");
    else if (S <= 8) require(cap == 72000u, "batch_max_step_us(S=6..8) == 72ms");
    else if (S <= 12) require(cap == 95000u, "batch_max_step_us(S=9..12) == 95ms");
    else require(cap == 104000u, "batch_max_step_us(S=13..16) == 104ms");

    const uint32_t mask = batch_allowed_mask(S, kMaxRows, cap);
    const int b0 = spec_body(S) + 1;
    require(((mask >> b0) & 1u) != 0u, "batch_allowed_mask always allows mandatory R=S");
  }
  // At S=8 with 72ms cap: exact R=16 tail = 64300*106/100 = 68158 <= 72000 (allowed),
  // wide Rb=20 (b=17) tail = 76500*108/100 = 82620 > 72000 (blocked!).
  const uint32_t mask_s8 = batch_allowed_mask(8, 64, 72000u);
  require(((mask_s8 >> 16) & 1u) == 1u && ((mask_s8 >> 17) & 1u) == 0u,
          "S=8 ITL 72ms cap allows R=16 and blocks wide Rb>=20");
  require(batch_resume_row_cap(8, 64, 72000u) == 16, "batch_resume_row_cap(S=8, 72ms) == 16");
  // At S=16 with 104ms cap: Rb=28 (b=19, tail 102816 <= 104000) allowed; Rb=32 (b=20, tail 110700 > 104000) blocked!
  require(batch_resume_row_cap(16, 64, 104000u) == 28, "batch_resume_row_cap(S=16, 104ms) == 28");

  // 4B. GPU kernel tests: allocate small StepIn / SpecState / SampleOut / drafts / surv.
  StepIn* in_d = nullptr;
  SpecState* ss_d = nullptr;
  SampleOut* out_d = nullptr;
  int* tok_d = nullptr;
  float* surv_d = nullptr;
  gpu_alloc(&in_d, sizeof(StepIn));
  gpu_alloc(&ss_d, kMaxSess * sizeof(SpecState));
  gpu_alloc(&out_d, kOutSlots * sizeof(SampleOut));
  gpu_alloc(&tok_d, kMaxSess * 8 * sizeof(int));
  gpu_alloc(&surv_d, kMaxSess * 16 * sizeof(float));

  // ---- SOLO_NET (kGateNet) GPU check ----
  {
    StepIn h_in{};
    SpecState h_ss[kMaxSess]{};
    SampleOut h_out{};
    int h_drafts[kDrafts] = {101, 102, 103, 104, 105, 106, 107};
    // Non-monotone survival: [0.90, 0.95 (clamped -> 0.90), 0.20, NaN (-> 0.0), 0.80 (clamped -> 0.0), ...]
    float h_surv[kDrafts] = {0.90f, 0.95f, 0.20f, std::numeric_limits<float>::quiet_NaN(), 0.80f, 0.50f, 0.10f};
    h_in.step = 0;
    h_in.gate = kGateNet;
    h_in.max_drafts = 5;
    h_in.pos_end = 10000;
    h_in.thresh = 0.095f;  // 0.95 * lambda (tok/ms)
    // step_ms[n]: delta per draft = 3.0 ms -> threshold per draft = 0.095 * 3.0 = 0.285
    // Effective clamped surv: d0=0.90 (>0.285), d1=0.90 (>0.285), d2=0.20 (<0.285), d3=0, d4=0
    // -> Best n MUST be 2 (next_rows = 3)!
    for (int n = 0; n <= kDrafts; ++n) h_in.step_ms[n] = 18.0f + 3.0f * (float)n;
    h_ss[0].pos0 = 50;
    h_ss[0].count = 2;
    h_ss[0].bonus = 999;

    CUDA_CHECK(cudaMemcpyAsync(in_d, &h_in, sizeof h_in, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(ss_d, h_ss, sizeof h_ss, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(tok_d, h_drafts, sizeof h_drafts, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(surv_d, h_surv, sizeof h_surv, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemsetAsync(out_d, 0, kOutSlots * sizeof(SampleOut), st));
    test_spec_next_gate(in_d, ss_d, tok_d, surv_d, out_d, st);
    CUDA_CHECK(cudaMemcpyAsync(&h_out, out_d, sizeof h_out, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    require(h_out.next_rows == 3 && h_out.next_tok[0] == 999 && h_out.next_tok[1] == 101 && h_out.next_tok[2] == 102,
            "SOLO_NET (kGateNet) chooses optimal net prefix with clamped non-increasing survival");
  }

  // ---- BATCH_ALLOC_V7 (gmode=2) GPU check 1: bypass flat sthresh + deterministic tie-breaking ----
  {
    StepIn h_in{};
    SpecState h_ss[kMaxSess]{};
    SampleOut h_out{};
    int h_tok[kMaxSess * 8]{};
    float h_surv[kMaxSess * 16]{};

    h_in.step = 0;
    h_in.sbatch = 1;
    h_in.nsess = 4;
    h_in.rbudget = 16;
    h_in.batch_global_r16 = 2;  // V7 net etok - lambda*us
    // Set lambda so 1 extra row (~3ms) needs survival > ~0.35 (lambda = 120 tok/s => lambda_q = 120000).
    h_in.batch_lambda_q = 120000u;
    h_in.batch_allowed_mask = batch_allowed_mask(4, 16, 0u);
    for (int b = 0; b < kBatchCostBuckets; ++b) h_in.batch_cost_us[b] = kBatchCostUsV7[4][b];

    for (int k = 0; k < 4; ++k) {
      h_in.sess_on[k] = 1;
      h_in.scap[k] = 5;
      h_in.spos_end[k] = 10000;
      h_in.sthresh[k] = 0.99f;  // VERY high flat threshold: gmode=2 MUST bypass it!
      h_ss[k].pos0 = 10;
      h_ss[k].count = 1;
      h_ss[k].bonus = 500 + k;
      for (int j = 0; j < 5; ++j) h_tok[k * 8 + j] = 1000 * (k + 1) + j;
    }
    // Session 0 & 1 have IDENTICAL survival [0.80, 0.80, 0.10, 0.05, 0.05] (tests tie-breaking & clamping);
    // Session 2 has non-monotone [0.60, 0.95 (-> 0.60), 0.10, 0.0, 0.0];
    // Session 3 has low survivals [0.10, 0.05, ...] -> should get 0 drafts (1 row).
    const float s01[5] = {0.80f, 0.80f, 0.10f, 0.05f, 0.05f};
    const float s2[5] = {0.60f, 0.95f, 0.10f, 0.0f, 0.0f};
    const float s3[5] = {0.10f, 0.05f, 0.02f, 0.01f, 0.01f};
    for (int j = 0; j < 5; ++j) {
      h_surv[0 * 16 + j] = s01[j];
      h_surv[1 * 16 + j] = s01[j];
      h_surv[2 * 16 + j] = s2[j];
      h_surv[3 * 16 + j] = s3[j];
    }

    CUDA_CHECK(cudaMemcpyAsync(in_d, &h_in, sizeof h_in, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(ss_d, h_ss, sizeof h_ss, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(tok_d, h_tok, sizeof h_tok, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(surv_d, h_surv, sizeof h_surv, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemsetAsync(out_d, 0, kOutSlots * sizeof(SampleOut), st));
    test_spec_gate_batch_all(in_d, ss_d, tok_d, 8, surv_d, 16, out_d, st);
    CUDA_CHECK(cudaMemcpyAsync(&h_out, out_d, sizeof h_out, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    // Sessions 0, 1, 2 each have 2 drafts >= 0.60 (net positive at lambda=120 tok/s), session 3 has 0 drafts.
    // Total rows = 4 + 2 + 2 + 2 = 10.
    require(h_out.next_srows[0] == 3 && h_out.next_srows[1] == 3 && h_out.next_srows[2] == 3 &&
                h_out.next_srows[3] == 1,
            "BATCH_ALLOC_V7 gmode=2 bypasses flat sthresh=0.99 and picks exact net-positive drafts");

    // Re-test with rbudget = 7 (only 3 draft slots available across 4 sessions: tie between sess 0 and 1 at 0.80,
    // so sess 0 must get 2 drafts and sess 1 gets 1 draft -> deterministic lower-q tie-break!).
    h_in.rbudget = 7;
    h_in.batch_allowed_mask = batch_allowed_mask(4, 7, 0u);
    CUDA_CHECK(cudaMemcpyAsync(in_d, &h_in, sizeof h_in, cudaMemcpyHostToDevice, st));
    test_spec_gate_batch_all(in_d, ss_d, tok_d, 8, surv_d, 16, out_d, st);
    CUDA_CHECK(cudaMemcpyAsync(&h_out, out_d, sizeof h_out, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    require(h_out.next_srows[0] == 3 && h_out.next_srows[1] == 2 && h_out.next_srows[2] == 1 &&
                h_out.next_srows[3] == 1,
            "BATCH_ALLOC_V7 deterministic tie-breaking favors lower session index q");
  }

  // ---- BATCH_ALLOC_V7 (gmode=2) GPU check 2: ITL cap enforcement at S=8, rbudget=64 ----
  {
    StepIn h_in{};
    SpecState h_ss[kMaxSess]{};
    SampleOut h_out{};
    int h_tok[kMaxSess * 8]{};
    float h_surv[kMaxSess * 16]{};

    h_in.step = 0;
    h_in.sbatch = 1;
    h_in.nsess = 8;
    h_in.rbudget = 64;
    h_in.batch_global_r16 = 2;
    h_in.batch_lambda_q = 10000u;  // tiny lambda so every draft is net-positive unless capped by ITL mask!
    h_in.batch_allowed_mask = batch_allowed_mask(8, 64, 72000u);
    for (int b = 0; b < kBatchCostBuckets; ++b) h_in.batch_cost_us[b] = kBatchCostUsV7[8][b];

    for (int k = 0; k < 8; ++k) {
      h_in.sess_on[k] = 1;
      h_in.scap[k] = 5;
      h_in.spos_end[k] = 10000;
      h_in.sthresh[k] = 0.0f;
      h_ss[k].pos0 = 20;
      h_ss[k].count = 1;
      h_ss[k].bonus = 700 + k;
      for (int j = 0; j < 5; ++j) {
        h_tok[k * 8 + j] = 2000 + k * 10 + j;
        h_surv[k * 16 + j] = 0.99f;
      }
    }

    CUDA_CHECK(cudaMemcpyAsync(in_d, &h_in, sizeof h_in, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(ss_d, h_ss, sizeof h_ss, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(tok_d, h_tok, sizeof h_tok, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(surv_d, h_surv, sizeof h_surv, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemsetAsync(out_d, 0, kOutSlots * sizeof(SampleOut), st));
    test_spec_gate_batch_all(in_d, ss_d, tok_d, 8, surv_d, 16, out_d, st);
    CUDA_CHECK(cudaMemcpyAsync(&h_out, out_d, sizeof h_out, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    int sum_rows = 0;
    for (int k = 0; k < 8; ++k) sum_rows += h_out.next_srows[k];
    require(sum_rows == 16, "BATCH_ALLOC_V7 S=8 72ms ITL cap restricts total rows to <= 16 (exact R=16)");
  }

  gpu_free(in_d, sizeof(StepIn));
  gpu_free(ss_d, kMaxSess * sizeof(SpecState));
  gpu_free(out_d, kOutSlots * sizeof(SampleOut));
  gpu_free(tok_d, kMaxSess * 8 * sizeof(int));
  gpu_free(surv_d, kMaxSess * 16 * sizeof(float));
  CUDA_CHECK(cudaStreamSynchronize(st));
  track_vram("Phase 4 Gate tests freed");
  std::printf("  BATCH_ALLOC_V7 + SOLO_NET invariants passed.\n");
}

}  // namespace

int main() {
  CUDA_CHECK(cudaSetDevice(0));
  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreate(&st));
  track_vram("startup");

  test_moe_decode(st);
  test_gemv_fp4_r32(st);
  test_markov_batch_fixed(st);
  test_batch_alloc_v7_and_solo_net(st);

  CUDA_CHECK(cudaStreamDestroy(st));
  const double peak_mib = (double)g_peak_alloc / 1048576.0;
  std::printf("\n============================================================\n");
  std::printf("Phase 3B Decode Test: %d checks, %d failures, peak GPU alloc = %.1f MiB (live end = %.1f MiB)\n",
              g_checks, g_fails, peak_mib, (double)g_live_alloc / 1048576.0);
  std::printf("============================================================\n");
  if (peak_mib >= 220.0) {
    std::fprintf(stderr, "FAIL: Peak GPU allocation %.1f MiB exceeded 220 MiB safety cap!\n", peak_mib);
    return 2;
  }
  return g_fails ? 1 : 0;
}
