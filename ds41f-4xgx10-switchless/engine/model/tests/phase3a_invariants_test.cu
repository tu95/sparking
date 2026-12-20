// Stage 3A Pure-Lossless Decode & Wide Kernel GPU Invariants Test (real GB10 sm_121a, < 20 MiB peak GPU RAM):
//   1. dsk::rmsnorm(D=5120) & dsk::rmsnorm(D=1280) (BF16 + FP8 q/s + null y) across M=1,2,4,8,16,32,64
//   2. dsk::router_topk(E=384) across M=1,2,4,8,16,32,64,257 including exact intra-lane & cross-lane tie-breaking
//   3. dsk::gemv_fp8, gemv_fp8_multi, gemv_fp8_rows, gemv_fp8_norm (including k_gemv_fp8_norm_p, null y & non-null y)
//      across M=1,2,4,8,16 (+ M=20,36,64 for row-groups)
//   4. dsk::gemv16 (gemv_bf16_norm + quant_norm_chunks 128-thr sub-groups, gemv_woa + widen_mma4 + launch_bounds(512,2),
//      gemv_bf16x / gemv_bf16x_norm / gemv_bf16x_norm_masked / gemv_bf16_norm_rows / gemv_woa_rows) across M=1,4,8,16,32,64
//   5. attn::hc_post_pre 0-bit exact parity vs attn::hc_post + attn::hc_pre across R=1,2,4,8,16,32,64
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <vector>

#include "attn/attn.h"
#include "common/check.h"
#include "kernels/dsk.h"

namespace {

uint64_t xorshift64(uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

float randf(uint64_t& s, float scale = 1.0f) {
  const uint32_t u = (uint32_t)(xorshift64(s) >> 40);
  return ((float)u / 16777216.0f * 2.0f - 1.0f) * scale;
}

uint16_t f2bf_host(float f) {
  __nv_bfloat16 b = __float2bfloat16_rn(f);
  uint16_t u;
  std::memcpy(&u, &b, 2);
  return u;
}

float bf2f_host(uint16_t u) {
  __nv_bfloat16 b;
  std::memcpy(&b, &u, 2);
  return __bfloat162float(b);
}

uint32_t f2u(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

template <typename T>
T* dalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
  return p;
}

// =================================================================================================
// Test 1: rmsnorm(D=5120) & rmsnorm(D=1280) across M=1,2,4,8,16,32,64 (BF16 + FP8 + null y)
// =================================================================================================
int test_rmsnorm_fast() {
  uint64_t rng = 0x1A2B3C4D5E6F7788ull;
  const int Ms[] = {1, 2, 4, 8, 16, 32, 64};
  const int Ds[] = {5120, 1280};
  constexpr float kEps = 1e-6f;

  int total_y_diff = 0, total_q_diff = 0, total_s_diff = 0;
  int total_nully_q_diff = 0, total_nully_s_diff = 0, total_yonly_diff = 0;
  int total_aq_q_diff = 0, total_aq_s_diff = 0;
  int max_ulp_vs_640 = 0, cnt_diff_vs_640 = 0;
  double max_abs_vs_fp64 = 0.0;

  for (int D : Ds) {
    const int ref_threads = (D == 5120) ? 320 : 160;
    const int maxM = 64;
    std::vector<uint16_t> hx((size_t)maxM * D), hw(D);
    for (auto& v : hx) v = f2bf_host(randf(rng, 2.5f));
    for (auto& v : hw) v = f2bf_host(1.0f + randf(rng, 0.3f));

    __nv_bfloat16* d_x = dalloc<__nv_bfloat16>((size_t)maxM * D);
    __nv_bfloat16* d_w = dalloc<__nv_bfloat16>(D);
    __nv_bfloat16* d_y_fast = dalloc<__nv_bfloat16>((size_t)maxM * D);
    __nv_bfloat16* d_y_ref = dalloc<__nv_bfloat16>((size_t)maxM * D);
    __nv_bfloat16* d_y_640 = dalloc<__nv_bfloat16>((size_t)maxM * D);
    __nv_bfloat16* d_y_only = dalloc<__nv_bfloat16>((size_t)maxM * D);
    uint8_t* d_q_fast = dalloc<uint8_t>((size_t)maxM * D);
    uint8_t* d_s_fast = dalloc<uint8_t>((size_t)maxM * (D / 32));
    uint8_t* d_q_ref = dalloc<uint8_t>((size_t)maxM * D);
    uint8_t* d_s_ref = dalloc<uint8_t>((size_t)maxM * (D / 32));
    uint8_t* d_q_ny = dalloc<uint8_t>((size_t)maxM * D);
    uint8_t* d_s_ny = dalloc<uint8_t>((size_t)maxM * (D / 32));
    uint8_t* d_q_aq = dalloc<uint8_t>((size_t)maxM * D);
    uint8_t* d_s_aq = dalloc<uint8_t>((size_t)maxM * (D / 32));

    CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));

    for (int M : Ms) {
      CUDA_CHECK(cudaMemset(d_y_fast, 0xA5, (size_t)M * D * 2));
      CUDA_CHECK(cudaMemset(d_q_fast, 0xA5, (size_t)M * D));
      CUDA_CHECK(cudaMemset(d_s_fast, 0xA5, (size_t)M * (D / 32)));
      CUDA_CHECK(cudaMemset(d_q_ny, 0x5A, (size_t)M * D));
      CUDA_CHECK(cudaMemset(d_s_ny, 0x5A, (size_t)M * (D / 32)));
      CUDA_CHECK(cudaMemset(d_y_only, 0x5A, (size_t)M * D * 2));

      // Fast path (threads=0 -> k_rmsnorm_5120 / k_rmsnorm_1280)
      dsk::rmsnorm(d_x, d_w, M, D, kEps, d_y_fast, d_q_fast, d_s_fast, 0, 0);
      // Generic k_rmsnorm with matching thread count (same reduction order -> 0-bit diff)
      dsk::rmsnorm(d_x, d_w, M, D, kEps, d_y_ref, d_q_ref, d_s_ref, 0, ref_threads);
      // Null y (q/s only)
      dsk::rmsnorm(d_x, d_w, M, D, kEps, nullptr, d_q_ny, d_s_ny, 0, 0);
      // y only (null q/s)
      dsk::rmsnorm(d_x, d_w, M, D, kEps, d_y_only, nullptr, nullptr, 0, 0);
      // act_quant on y_fast (verifies e4m3x4_hw vs quant_e4m3)
      dsk::act_quant(d_y_fast, M, D, d_q_aq, d_s_aq, 0);
      // For D=5120, also check against 640-thread k_rmsnorm
      if (D == 5120) dsk::rmsnorm(d_x, d_w, M, D, kEps, d_y_640, nullptr, nullptr, 0, 640);
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<uint16_t> yf((size_t)M * D), yr((size_t)M * D), yo((size_t)M * D), y6((size_t)M * D);
      std::vector<uint8_t> qf((size_t)M * D), qr((size_t)M * D), qn((size_t)M * D), qa((size_t)M * D);
      std::vector<uint8_t> sf((size_t)M * (D / 32)), sr((size_t)M * (D / 32)), sn((size_t)M * (D / 32)), sa((size_t)M * (D / 32));
      CUDA_CHECK(cudaMemcpy(yf.data(), d_y_fast, yf.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(yr.data(), d_y_ref, yr.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(yo.data(), d_y_only, yo.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(qf.data(), d_q_fast, qf.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(qr.data(), d_q_ref, qr.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(qn.data(), d_q_ny, qn.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(qa.data(), d_q_aq, qa.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(sf.data(), d_s_fast, sf.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(sr.data(), d_s_ref, sr.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(sn.data(), d_s_ny, sn.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(sa.data(), d_s_aq, sa.size(), cudaMemcpyDeviceToHost));
      if (D == 5120) CUDA_CHECK(cudaMemcpy(y6.data(), d_y_640, y6.size() * 2, cudaMemcpyDeviceToHost));

      for (size_t i = 0; i < yf.size(); ++i) {
        if (yf[i] != yr[i]) ++total_y_diff;
        if (yf[i] != yo[i]) ++total_yonly_diff;
        if (qf[i] != qr[i]) ++total_q_diff;
        if (qf[i] != qn[i]) ++total_nully_q_diff;
        if (qf[i] != qa[i]) ++total_aq_q_diff;
        if (D == 5120 && yf[i] != y6[i]) {
          ++cnt_diff_vs_640;
          int ulp = std::abs((int)yf[i] - (int)y6[i]);
          if (ulp > max_ulp_vs_640) max_ulp_vs_640 = ulp;
        }
      }
      for (size_t i = 0; i < sf.size(); ++i) {
        if (sf[i] != sr[i]) ++total_s_diff;
        if (sf[i] != sn[i]) ++total_nully_s_diff;
        if (sf[i] != sa[i]) ++total_aq_s_diff;
      }
      if (M == 64) {
        for (int r = 0; r < M; ++r) {
          double ss = 0.0;
          for (int c = 0; c < D; ++c) {
            double v = bf2f_host(hx[(size_t)r * D + c]);
            ss += v * v;
          }
          double inv = 1.0 / std::sqrt(ss / (double)D + (double)kEps);
          for (int c = 0; c < D; ++c) {
            double ref = bf2f_host(hw[c]) * bf2f_host(hx[(size_t)r * D + c]) * inv;
            double got = bf2f_host(yf[(size_t)r * D + c]);
            double err = std::abs(ref - got);
            if (err > max_abs_vs_fp64) max_abs_vs_fp64 = err;
          }
        }
      }
    }

    cudaFree(d_x); cudaFree(d_w); cudaFree(d_y_fast); cudaFree(d_y_ref); cudaFree(d_y_640); cudaFree(d_y_only);
    cudaFree(d_q_fast); cudaFree(d_s_fast); cudaFree(d_q_ref); cudaFree(d_s_ref);
    cudaFree(d_q_ny); cudaFree(d_s_ny); cudaFree(d_q_aq); cudaFree(d_s_aq);
  }

  if (total_y_diff || total_q_diff || total_s_diff || total_nully_q_diff || total_nully_s_diff ||
      total_yonly_diff || total_aq_q_diff || total_aq_s_diff || max_ulp_vs_640 > 1) {
    std::fprintf(stderr,
                 "FAIL rmsnorm_fast: y=%d q=%d s=%d nully_q=%d nully_s=%d yonly=%d aq_q=%d aq_s=%d ulp640=%d\n",
                 total_y_diff, total_q_diff, total_s_diff, total_nully_q_diff, total_nully_s_diff,
                 total_yonly_diff, total_aq_q_diff, total_aq_s_diff, max_ulp_vs_640);
    return 1;
  }
  std::printf("[PASS] rmsnorm(D=5120 & D=1280, M=1..64, +null-y/+y-only/+act_quant): 0-bit diff vs k_rmsnorm(320/160); "
              "D=5120 vs 640-thr max_bf16_ulp=%d (%d/%zu elems), max_abs_vs_fp64=%.6f\n",
              max_ulp_vs_640, cnt_diff_vs_640, (size_t)(1+2+4+8+16+32+64)*5120, max_abs_vs_fp64);
  return 0;
}

// =================================================================================================
// Test 2: router_topk(E=384) across M=1,2,4,8,16,32,64,257 + adversarial tie-breaking
// =================================================================================================
int test_router_topk_384() {
  uint64_t rng = 0x2B3C4D5E6F708192ull;
  const int Ms[] = {1, 2, 4, 8, 16, 32, 64, 257};
  constexpr int E = 384, Eref = 385;  // E=385 forces generic k_router_topk with dummy 384th expert=-1e30
  constexpr float kScale = 2.5f;
  const int maxM = 257;

  std::vector<float> hlog((size_t)maxM * E), hlog_ref((size_t)maxM * Eref);
  std::vector<float> hbias(E), hbias_ref(Eref);
  for (int e = 0; e < E; ++e) hbias[e] = randf(rng, 0.25f);
  for (int e = 0; e < E; ++e) hbias_ref[e] = hbias[e];
  hbias_ref[E] = -1e30f;

  for (int r = 0; r < maxM; ++r) {
    for (int e = 0; e < E; ++e) {
      float l = randf(rng, 4.0f);
      if ((e % 53) == 0) l = 21.5f + randf(rng, 2.0f);  // > 20 branch
      if ((e % 71) == 0) l = -40.0f;
      hlog[(size_t)r * E + e] = l;
    }
    // Adversarial exact tie-breaking rows:
    if (r == 0) {
      // Exact intra-lane ties (lane 5: e = 5, 37, 69, 101, 133, 165, 197) + cross-lane ties
      for (int e = 0; e < E; ++e) {
        hlog[(size_t)r * E + e] = -10.f;
      }
      int tied[] = {5, 37, 69, 101, 133, 165, 197, 6, 38, 70};
      for (int id : tied) {
        // Make sqrt(softplus(l)) + bias[id] == 100.0f by setting l so score = 100 - bias[id] (> 20 -> sqrt(l))
        float target_sc = 100.0f - hbias[id];
        hlog[(size_t)r * E + id] = target_sc * target_sc;
      }
    } else if (r == 1) {
      // All experts identical key -> must pick 0, 1, 2, 3, 4, 5
      for (int e = 0; e < E; ++e) {
        float target_sc = 50.0f - hbias[e];
        hlog[(size_t)r * E + e] = target_sc * target_sc;
      }
    } else if (r == 2) {
      // Exact bit-identical logit + bias ties across lanes 0..31 at j=11 (near upper bound 352..383)
      for (int e = 0; e < E; ++e) hlog[(size_t)r * E + e] = -20.f;
      for (int e = 370; e < 384; ++e) {
        float target_sc = 80.0f - hbias[e];
        hlog[(size_t)r * E + e] = target_sc * target_sc;
      }
    }
    for (int e = 0; e < E; ++e) hlog_ref[(size_t)r * Eref + e] = hlog[(size_t)r * E + e];
    hlog_ref[(size_t)r * Eref + E] = -1e30f;
  }

  float* d_log = dalloc<float>(hlog.size());
  float* d_log_ref = dalloc<float>(hlog_ref.size());
  float* d_bias = dalloc<float>(E);
  float* d_bias_ref = dalloc<float>(Eref);
  int* d_idx = dalloc<int>((size_t)maxM * dsk::kTopK);
  float* d_wts = dalloc<float>((size_t)maxM * dsk::kTopK);
  int* d_idx_ref = dalloc<int>((size_t)maxM * dsk::kTopK);
  float* d_wts_ref = dalloc<float>((size_t)maxM * dsk::kTopK);

  CUDA_CHECK(cudaMemcpy(d_log, hlog.data(), hlog.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_log_ref, hlog_ref.data(), hlog_ref.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bias, hbias.data(), E * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bias_ref, hbias_ref.data(), Eref * 4, cudaMemcpyHostToDevice));

  int idx_diff = 0, wts_bit_diff = 0, cpu_idx_diff = 0, tie_fail = 0;
  float max_cpu_w_diff = 0.f;

  for (int M : Ms) {
    CUDA_CHECK(cudaMemset(d_idx, 0xFF, (size_t)M * dsk::kTopK * 4));
    CUDA_CHECK(cudaMemset(d_wts, 0x00, (size_t)M * dsk::kTopK * 4));
    dsk::router_topk(d_log, d_bias, M, E, d_idx, d_wts, kScale, 0);
    dsk::router_topk(d_log_ref, d_bias_ref, M, Eref, d_idx_ref, d_wts_ref, kScale, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int> hi((size_t)M * dsk::kTopK), hir((size_t)M * dsk::kTopK);
    std::vector<float> hw((size_t)M * dsk::kTopK), hwr((size_t)M * dsk::kTopK);
    CUDA_CHECK(cudaMemcpy(hi.data(), d_idx, hi.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hir.data(), d_idx_ref, hir.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hw.data(), d_wts, hw.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hwr.data(), d_wts_ref, hwr.size() * 4, cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < hi.size(); ++i) {
      if (hi[i] != hir[i]) ++idx_diff;
      if (f2u(hw[i]) != f2u(hwr[i])) ++wts_bit_diff;
    }

    // Independent CPU verification on M=257 (covers all rows including tie rows 0, 1, 2)
    if (M == 257) {
      // Check row 1 tie-breaking: must be 0,1,2,3,4,5
      for (int k = 0; k < 6; ++k)
        if (hi[1 * 6 + k] != k) ++tie_fail;
      // Check row 2 tie-breaking: must be 370,371,372,373,374,375
      for (int k = 0; k < 6; ++k)
        if (hi[2 * 6 + k] != 370 + k) ++tie_fail;

      for (int r = 0; r < M; ++r) {
        std::vector<float> sc(E), key(E);
        for (int e = 0; e < E; ++e) {
          float l = hlog[(size_t)r * E + e];
          sc[e] = std::sqrt(l > 20.f ? l : std::log1pf(std::exp(l)));
          key[e] = sc[e] + hbias[e];
        }
        int cid[6];
        float csc[6];
        for (int k = 0; k < 6; ++k) {
          int best = 0;
          float bv = -INFINITY;
          for (int e = 0; e < E; ++e)
            if (key[e] > bv) bv = key[e], best = e;
          cid[k] = best;
          csc[k] = sc[best];
          key[best] = -INFINITY;
        }
        float sum = (((csc[0] + csc[4]) + csc[2]) + ((csc[1] + csc[5]) + csc[3])) + 1e-20f;
        for (int k = 0; k < 6; ++k) {
          if (hi[r * 6 + k] != cid[k]) ++cpu_idx_diff;
          float cw = csc[k] / sum * kScale;
          float d = std::fabs(hw[r * 6 + k] - cw);
          if (d > max_cpu_w_diff) max_cpu_w_diff = d;
        }
      }
    }
  }

  cudaFree(d_log); cudaFree(d_log_ref); cudaFree(d_bias); cudaFree(d_bias_ref);
  cudaFree(d_idx); cudaFree(d_wts); cudaFree(d_idx_ref); cudaFree(d_wts_ref);

  if (idx_diff || wts_bit_diff || cpu_idx_diff || tie_fail || max_cpu_w_diff > 1e-6f) {
    std::fprintf(stderr, "FAIL router_topk_384: gpu_idx=%d gpu_wts_bit=%d cpu_idx=%d tie=%d max_cpu_w=%.3e\n",
                 idx_diff, wts_bit_diff, cpu_idx_diff, tie_fail, max_cpu_w_diff);
    return 1;
  }
  std::printf("[PASS] router_topk(E=384, WPC=1/2/4, M=1..257 + ties): 0-bit diff (idx & wts) vs k_router_topk, "
              "0 cpu_idx diff, max_cpu_w_diff=%.2e\n", max_cpu_w_diff);
  return 0;
}

// =================================================================================================
// Test 3: gemv_fp8, gemv_fp8_multi, gemv_fp8_rows, gemv_fp8_norm (incl. k_gemv_fp8_norm_p, null y)
// =================================================================================================
int test_gemv_fp8_suite() {
  uint64_t rng = 0x3C4D5E6F708192A3ull;
  constexpr float kEps = 1e-6f;

  // --- 3A: gemv_fp8 & gemv_fp8_multi across M=1,2,4,8,16 and MT=1,2,4 (untiled vs tiled vs persist) + gemv_fp8_rows M=20,36,64 ---
  {
    constexpr int maxM = 64, N0 = 320, N1 = 128, K = 1024;
    const int KB = K / 32;
    std::vector<uint16_t> hx((size_t)maxM * K);
    for (auto& v : hx) v = f2bf_host(randf(rng, 1.5f));
    std::vector<uint8_t> hW0((size_t)N0 * K), hS0((size_t)(N0 / 32) * KB);
    std::vector<uint8_t> hW1((size_t)N1 * K), hS1((size_t)(N1 / 32) * KB);
    for (auto& v : hW0) v = (uint8_t)(xorshift64(rng) & 0x7Eu);
    for (auto& v : hW1) v = (uint8_t)(xorshift64(rng) & 0x7Eu);
    for (auto& v : hS0) v = (uint8_t)(124 + (xorshift64(rng) % 5));
    for (auto& v : hS1) v = (uint8_t)(124 + (xorshift64(rng) % 5));

    __nv_bfloat16* d_x = dalloc<__nv_bfloat16>(hx.size());
    uint8_t* d_xq = dalloc<uint8_t>(hx.size());
    uint8_t* d_xs = dalloc<uint8_t>((size_t)maxM * KB);
    uint8_t* d_W0 = dalloc<uint8_t>(hW0.size());
    uint8_t* d_W0t = dalloc<uint8_t>(hW0.size());
    uint8_t* d_S0 = dalloc<uint8_t>(hS0.size());
    uint8_t* d_W1 = dalloc<uint8_t>(hW1.size());
    uint8_t* d_W1t = dalloc<uint8_t>(hW1.size());
    uint8_t* d_S1 = dalloc<uint8_t>(hS1.size());
    __nv_bfloat16* d_y0a = dalloc<__nv_bfloat16>((size_t)maxM * N0);
    __nv_bfloat16* d_y1a = dalloc<__nv_bfloat16>((size_t)maxM * N1);
    __nv_bfloat16* d_y0b = dalloc<__nv_bfloat16>((size_t)maxM * N0);
    __nv_bfloat16* d_y1b = dalloc<__nv_bfloat16>((size_t)maxM * N1);
    __nv_bfloat16* d_y0c = dalloc<__nv_bfloat16>((size_t)maxM * N0);

    CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W0, hW0.data(), hW0.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S0, hS0.data(), hS0.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W1, hW1.data(), hW1.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S1, hS1.data(), hS1.size(), cudaMemcpyHostToDevice));
    dsk::act_quant(d_x, maxM, K, d_xq, d_xs, 0);
    dsk::tile_fp8(d_W0, d_W0t, N0, K, 0);
    dsk::tile_fp8(d_W1, d_W1t, N1, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    int diff_mt = 0, diff_p = 0, diff_rg = 0;
    double max_cc_rel = 0.0;

    const int Ms[] = {1, 2, 4, 8, 16};
    for (int M : Ms) {
      dsk::Fp8Seg seg_u[2] = {{d_W0, d_S0, d_y0a, N0}, {d_W1, d_S1, d_y1a, N1}};
      dsk::Fp8Seg seg_t[2] = {{d_W0t, d_S0, d_y0b, N0}, {d_W1t, d_S1, d_y1b, N1}};
      dsk::GemvCfg cfg_u{1, 1, 8, true, false, -1, 0};
      dsk::gemv_fp8_multi(d_xq, d_xs, M, seg_u, 2, K, cfg_u, 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<uint16_t> y0ref((size_t)M * N0), y1ref((size_t)M * N1);
      std::vector<uint16_t> y0got((size_t)M * N0), y1got((size_t)M * N1);
      CUDA_CHECK(cudaMemcpy(y0ref.data(), d_y0a, y0ref.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(y1ref.data(), d_y1a, y1ref.size() * 2, cudaMemcpyDeviceToHost));

      // Check tiled MT=1, MT=2, MT=4 (MT=2,4 only for M<=8)
      const int mts[] = {1, 2, 4};
      for (int mt : mts) {
        if (M > 8 && mt > 1) continue;
        dsk::GemvCfg cfg_t{mt, 1, 8, true, true, -1, 0};
        dsk::gemv_fp8_multi(d_xq, d_xs, M, seg_t, 2, K, cfg_t, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(y0got.data(), d_y0b, y0got.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y1got.data(), d_y1b, y1got.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < y0ref.size(); ++i) if (y0ref[i] != y0got[i]) ++diff_mt;
        for (size_t i = 0; i < y1ref.size(); ++i) if (y1ref[i] != y1got[i]) ++diff_mt;
      }

      // Check persistent k_gemv_fp8p (ring=0) for M <= 8
      if (M <= 8) {
        dsk::GemvCfg cfg_p{1, 1, 8, true, true, 0, 0};
        dsk::gemv_fp8_multi(d_xq, d_xs, M, seg_t, 2, K, cfg_p, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(y0got.data(), d_y0b, y0got.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y1got.data(), d_y1b, y1got.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < y0ref.size(); ++i) if (y0ref[i] != y0got[i]) ++diff_p;
        for (size_t i = 0; i < y1ref.size(); ++i) if (y1ref[i] != y1got[i]) ++diff_p;
      }

      // Sanity vs CUDA-core gemv_fp8_cc for M=1,2,4,8
      if (M <= 8) {
        dsk::gemv_fp8_cc(d_xq, d_xs, M, d_W0, d_S0, N0, K, d_y0c, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> y0cc((size_t)M * N0);
        CUDA_CHECK(cudaMemcpy(y0cc.data(), d_y0c, y0cc.size() * 2, cudaMemcpyDeviceToHost));
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < y0ref.size(); ++i) {
          double a = bf2f_host(y0ref[i]), b = bf2f_host(y0cc[i]);
          num += (a - b) * (a - b);
          den += b * b;
        }
        double rel = std::sqrt(num / std::max(den, 1e-30));
        if (rel > max_cc_rel) max_cc_rel = rel;
      }
    }

    // Check gemv_fp8_rows (G=2,3,4, MT=1,2, tiled & untiled) vs chunked M=16 gemv_fp8_multi
    const int rgMs[] = {20, 36, 64};
    for (int M : rgMs) {
      dsk::GemvCfg cfg16{1, 1, 8, true, true, -1, 0};
      for (int r0 = 0; r0 < M; r0 += 16) {
        int m = std::min(16, M - r0);
        dsk::Fp8Seg g[2] = {{d_W0t, d_S0, d_y0a + (size_t)r0 * N0, N0}, {d_W1t, d_S1, d_y1a + (size_t)r0 * N1, N1}};
        dsk::gemv_fp8_multi(d_xq + (size_t)r0 * K, d_xs + (size_t)r0 * KB, m, g, 2, K, cfg16, 0);
      }
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<uint16_t> y0ref((size_t)M * N0), y1ref((size_t)M * N1);
      std::vector<uint16_t> y0got((size_t)M * N0), y1got((size_t)M * N1);
      CUDA_CHECK(cudaMemcpy(y0ref.data(), d_y0a, y0ref.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(y1ref.data(), d_y1a, y1ref.size() * 2, cudaMemcpyDeviceToHost));

      for (int tiled = 0; tiled <= 1; ++tiled) {
        for (int mt = 1; mt <= 2; ++mt) {
          dsk::GemvCfg cfgrg{mt, 1, 8, true, tiled != 0, -1, 0};
          dsk::Fp8Seg srg[2] = {{tiled ? d_W0t : d_W0, d_S0, d_y0b, N0}, {tiled ? d_W1t : d_W1, d_S1, d_y1b, N1}};
          dsk::gemv_fp8_rows(d_xq, d_xs, M, srg, 2, K, cfgrg, 0);
          CUDA_CHECK(cudaDeviceSynchronize());
          CUDA_CHECK(cudaMemcpy(y0got.data(), d_y0b, y0got.size() * 2, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(y1got.data(), d_y1b, y1got.size() * 2, cudaMemcpyDeviceToHost));
          for (size_t i = 0; i < y0ref.size(); ++i) if (y0ref[i] != y0got[i]) ++diff_rg;
          for (size_t i = 0; i < y1ref.size(); ++i) if (y1ref[i] != y1got[i]) ++diff_rg;
        }
      }
    }

    cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xs);
    cudaFree(d_W0); cudaFree(d_W0t); cudaFree(d_S0);
    cudaFree(d_W1); cudaFree(d_W1t); cudaFree(d_S1);
    cudaFree(d_y0a); cudaFree(d_y1a); cudaFree(d_y0b); cudaFree(d_y1b); cudaFree(d_y0c);

    if (diff_mt || diff_p || diff_rg || max_cc_rel > 0.01) {
      std::fprintf(stderr, "FAIL gemv_fp8/multi/rows: mt=%d persist=%d rg=%d cc_rel=%.5f\n",
                   diff_mt, diff_p, diff_rg, max_cc_rel);
      return 1;
    }
    std::printf("[PASS] gemv_fp8 / multi / persist / rows (M=1..16 MT=1/2/4 & M=20/36/64 G=2/3/4): "
                "0-bit diff across all variants, rel_l2_vs_cc=%.6f\n", max_cc_rel);
  }

  // --- 3B: gemv_fp8_norm (including k_gemv_fp8_norm_p<8/16>, wqa+wkv 448x5120 & wqb 640x1280, null y & non-null y) ---
  {
    struct Shape { int N0, N1, K; const char* tag; };
    const Shape shapes[] = {
        {320, 128, 5120, "wqa+wkv(448x5120)"},
        {512, 128, 1280, "wqb+ix(640x1280)"},
    };
    const int Ms[] = {1, 2, 4, 8, 16};
    int diff_out = 0, diff_ny = 0, diff_u = 0, diff_norm_y = 0, diff_norm_q = 0, diff_norm_s = 0;

    for (const Shape& sh : shapes) {
      const int maxM = 16, N0 = sh.N0, N1 = sh.N1, K = sh.K, KB = K / 32;
      std::vector<uint16_t> hx((size_t)maxM * K), hnw(K);
      for (auto& v : hx) v = f2bf_host(randf(rng, 2.0f));
      for (auto& v : hnw) v = f2bf_host(1.0f + randf(rng, 0.25f));
      std::vector<uint8_t> hW0((size_t)N0 * K), hS0((size_t)(N0 / 32) * KB);
      std::vector<uint8_t> hW1((size_t)N1 * K), hS1((size_t)(N1 / 32) * KB);
      for (auto& v : hW0) v = (uint8_t)(xorshift64(rng) & 0x7Eu);
      for (auto& v : hW1) v = (uint8_t)(xorshift64(rng) & 0x7Eu);
      for (auto& v : hS0) v = (uint8_t)(124 + (xorshift64(rng) % 5));
      for (auto& v : hS1) v = (uint8_t)(124 + (xorshift64(rng) % 5));

      __nv_bfloat16* d_x = dalloc<__nv_bfloat16>(hx.size());
      __nv_bfloat16* d_nw = dalloc<__nv_bfloat16>(K);
      __nv_bfloat16* d_yref = dalloc<__nv_bfloat16>(hx.size());
      __nv_bfloat16* d_ygot = dalloc<__nv_bfloat16>(hx.size());
      uint8_t* d_qref = dalloc<uint8_t>(hx.size());
      uint8_t* d_sref = dalloc<uint8_t>((size_t)maxM * KB);
      uint8_t* d_qgot = dalloc<uint8_t>(hx.size());
      uint8_t* d_sgot = dalloc<uint8_t>((size_t)maxM * KB);
      uint8_t* d_W0 = dalloc<uint8_t>(hW0.size());
      uint8_t* d_W0t = dalloc<uint8_t>(hW0.size());
      uint8_t* d_S0 = dalloc<uint8_t>(hS0.size());
      uint8_t* d_W1 = dalloc<uint8_t>(hW1.size());
      uint8_t* d_W1t = dalloc<uint8_t>(hW1.size());
      uint8_t* d_S1 = dalloc<uint8_t>(hS1.size());
      __nv_bfloat16* d_o0_ref = dalloc<__nv_bfloat16>((size_t)maxM * N0);
      __nv_bfloat16* d_o1_ref = dalloc<__nv_bfloat16>((size_t)maxM * N1);
      __nv_bfloat16* d_o0_got = dalloc<__nv_bfloat16>((size_t)maxM * N0);
      __nv_bfloat16* d_o1_got = dalloc<__nv_bfloat16>((size_t)maxM * N1);
      __nv_bfloat16* d_o0_ny = dalloc<__nv_bfloat16>((size_t)maxM * N0);
      __nv_bfloat16* d_o1_ny = dalloc<__nv_bfloat16>((size_t)maxM * N1);
      __nv_bfloat16* d_o0_u = dalloc<__nv_bfloat16>((size_t)maxM * N0);
      __nv_bfloat16* d_o1_u = dalloc<__nv_bfloat16>((size_t)maxM * N1);

      CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_nw, hnw.data(), K * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_W0, hW0.data(), hW0.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_S0, hS0.data(), hS0.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_W1, hW1.data(), hW1.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_S1, hS1.data(), hS1.size(), cudaMemcpyHostToDevice));
      dsk::tile_fp8(d_W0, d_W0t, N0, K, 0);
      dsk::tile_fp8(d_W1, d_W1t, N1, K, 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      for (int M : Ms) {
        dsk::GemvCfg cfg_t{1, 1, 8, true, true, -1, 0};   // triggers k_gemv_fp8p (M=1) and k_gemv_fp8_norm_p (M=2..16)
        dsk::GemvCfg cfg_u{1, 1, 8, true, false, -1, 0};  // triggers k_gemv_fp8 / k_gemv_fp8_r16
        dsk::Fp8Seg sref[2] = {{d_W0, d_S0, d_o0_ref, N0}, {d_W1, d_S1, d_o1_ref, N1}};
        dsk::Fp8Seg sgot[2] = {{d_W0t, d_S0, d_o0_got, N0}, {d_W1t, d_S1, d_o1_got, N1}};
        dsk::Fp8Seg sny[2] = {{d_W0t, d_S0, d_o0_ny, N0}, {d_W1t, d_S1, d_o1_ny, N1}};
        dsk::Fp8Seg su[2] = {{d_W0, d_S0, d_o0_u, N0}, {d_W1, d_S1, d_o1_u, N1}};

        CUDA_CHECK(cudaMemset(d_ygot, 0xA5, (size_t)M * K * 2));
        CUDA_CHECK(cudaMemset(d_qgot, 0xA5, (size_t)M * K));
        CUDA_CHECK(cudaMemset(d_sgot, 0xA5, (size_t)M * KB));
        CUDA_CHECK(cudaMemset(d_o0_got, 0x5A, (size_t)M * N0 * 2));
        CUDA_CHECK(cudaMemset(d_o1_got, 0x5A, (size_t)M * N1 * 2));
        CUDA_CHECK(cudaMemset(d_o0_ny, 0x3C, (size_t)M * N0 * 2));
        CUDA_CHECK(cudaMemset(d_o1_ny, 0x3C, (size_t)M * N1 * 2));

        // Reference: rmsnorm(threads = 32*wk = 256) + gemv_fp8_multi
        dsk::rmsnorm(d_x, d_nw, M, K, kEps, d_yref, d_qref, d_sref, 0, 32 * cfg_t.wk);
        dsk::gemv_fp8_multi(d_qref, d_sref, M, sref, 2, K, cfg_u, 0);
        // Fused tiled (k_gemv_fp8_norm_p for M=2..16, k_gemv_fp8p for M=1) WITH y_out, q_out, qs_out
        dsk::gemv_fp8_norm(d_x, d_nw, kEps, M, sgot, 2, K, cfg_t, 0, d_ygot, d_qgot, d_sgot);
        // Fused tiled WITH y_out == nullptr (32/40 layers attention narrow path!)
        dsk::gemv_fp8_norm(d_x, d_nw, kEps, M, sny, 2, K, cfg_t, 0, nullptr, nullptr, nullptr);
        // Fused untiled (k_gemv_fp8 / k_gemv_fp8_r16) WITH y_out == nullptr
        dsk::gemv_fp8_norm(d_x, d_nw, kEps, M, su, 2, K, cfg_u, 0, nullptr, nullptr, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto cmp16 = [&](const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) {
          std::vector<uint16_t> ha(n), hb(n);
          CUDA_CHECK(cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost));
          int d = 0;
          for (size_t i = 0; i < n; ++i) if (ha[i] != hb[i]) ++d;
          return d;
        };
        auto cmp8 = [&](const uint8_t* a, const uint8_t* b, size_t n) {
          std::vector<uint8_t> ha(n), hb(n);
          CUDA_CHECK(cudaMemcpy(ha.data(), a, n, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(hb.data(), b, n, cudaMemcpyDeviceToHost));
          int d = 0;
          for (size_t i = 0; i < n; ++i) if (ha[i] != hb[i]) ++d;
          return d;
        };
        diff_out += cmp16(d_o0_ref, d_o0_got, (size_t)M * N0) + cmp16(d_o1_ref, d_o1_got, (size_t)M * N1);
        diff_ny += cmp16(d_o0_ref, d_o0_ny, (size_t)M * N0) + cmp16(d_o1_ref, d_o1_ny, (size_t)M * N1);
        diff_u += cmp16(d_o0_ref, d_o0_u, (size_t)M * N0) + cmp16(d_o1_ref, d_o1_u, (size_t)M * N1);
        diff_norm_y += cmp16(d_yref, d_ygot, (size_t)M * K);
        diff_norm_q += cmp8(d_qref, d_qgot, (size_t)M * K);
        diff_norm_s += cmp8(d_sref, d_sgot, (size_t)M * KB);
      }

      cudaFree(d_x); cudaFree(d_nw); cudaFree(d_yref); cudaFree(d_ygot);
      cudaFree(d_qref); cudaFree(d_sref); cudaFree(d_qgot); cudaFree(d_sgot);
      cudaFree(d_W0); cudaFree(d_W0t); cudaFree(d_S0);
      cudaFree(d_W1); cudaFree(d_W1t); cudaFree(d_S1);
      cudaFree(d_o0_ref); cudaFree(d_o1_ref); cudaFree(d_o0_got); cudaFree(d_o1_got);
      cudaFree(d_o0_ny); cudaFree(d_o1_ny); cudaFree(d_o0_u); cudaFree(d_o1_u);
    }

    if (diff_out || diff_ny || diff_u || diff_norm_y || diff_norm_q || diff_norm_s) {
      std::fprintf(stderr, "FAIL gemv_fp8_norm: out=%d nully=%d untiled=%d ny=%d nq=%d ns=%d\n",
                   diff_out, diff_ny, diff_u, diff_norm_y, diff_norm_q, diff_norm_s);
      return 1;
    }
    std::printf("[PASS] gemv_fp8_norm (k_gemv_fp8_norm_p<8/16> & k_gemv_fp8p & k_gemv_fp8, wqa+wkv 448x5120 & "
                "wqb+ix 640x1280, M=1,2,4,8,16, y!=null & y==null): 0-bit diff (out/y/q/qs)\n");
  }
  return 0;
}

// =================================================================================================
// Test 4: gemv16 (quant_norm_chunks 128-thr sub-groups, wo_a widen_mma4 + occ=2, bf16x + masked + rg)
// =================================================================================================
int test_gemv16_suite() {
  uint64_t rng = 0x4D5E6F708192A3B4ull;
  constexpr float kEps = 1e-6f;

  // --- 4A: gemv_bf16_norm + quant_norm_chunks (K=5120 128-thr sub-groups & K=1280 fallback, wk=8 & wk=16) ---
  {
    const int Ks[] = {5120, 1280};
    const int Ms[] = {1, 4, 8, 16};
    const int wks[] = {8, 16};
    constexpr int N = 384;
    int diff_yf = 0, diff_q = 0, diff_qs = 0;

    for (int K : Ks) {
      const int maxM = 16, KB = K / 32;
      std::vector<uint16_t> hx((size_t)maxM * K), hnw(K), hW((size_t)N * K);
      for (auto& v : hx) v = f2bf_host(randf(rng, 2.0f));
      for (auto& v : hnw) v = f2bf_host(1.0f + randf(rng, 0.25f));
      for (auto& v : hW) v = f2bf_host(randf(rng, 0.25f));

      __nv_bfloat16* d_x = dalloc<__nv_bfloat16>(hx.size());
      __nv_bfloat16* d_nw = dalloc<__nv_bfloat16>(K);
      uint8_t* d_Wraw = dalloc<uint8_t>((size_t)N * K * 2);
      uint8_t* d_Wt = dalloc<uint8_t>((size_t)N * K * 2);
      __nv_bfloat16* d_yref = dalloc<__nv_bfloat16>(hx.size());
      uint8_t* d_qref = dalloc<uint8_t>(hx.size());
      uint8_t* d_sref = dalloc<uint8_t>((size_t)maxM * KB);
      uint8_t* d_qgot = dalloc<uint8_t>(hx.size());
      uint8_t* d_sgot = dalloc<uint8_t>((size_t)maxM * KB);
      float* d_yf_ref = dalloc<float>((size_t)maxM * N);
      float* d_yf_got = dalloc<float>((size_t)maxM * N);

      CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_nw, hnw.data(), K * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_Wraw, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice));
      dsk::tile_fp8(d_Wraw, d_Wt, N, 2 * K, 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      for (int wk : wks) {
        for (int M : Ms) {
          dsk::GemvCfg cfg{1, 1, wk, true, true, -1, 0};
          CUDA_CHECK(cudaMemset(d_qgot, 0xA5, (size_t)M * K));
          CUDA_CHECK(cudaMemset(d_sgot, 0xA5, (size_t)M * KB));
          CUDA_CHECK(cudaMemset(d_yf_got, 0x00, (size_t)M * N * 4));

          dsk::rmsnorm(d_x, d_nw, M, K, kEps, d_yref, d_qref, d_sref, 0, 32 * wk);
          dsk::gemv_bf16(d_yref, M, d_Wt, N, K, d_yf_ref, nullptr, cfg, false, 0);
          dsk::gemv_bf16_norm(d_x, d_nw, kEps, M, d_Wt, N, K, d_yf_got, nullptr, cfg, 0, d_qgot, d_sgot);
          CUDA_CHECK(cudaDeviceSynchronize());

          std::vector<float> yfr((size_t)M * N), yfg((size_t)M * N);
          std::vector<uint8_t> qr((size_t)M * K), qg((size_t)M * K), sr((size_t)M * KB), sg((size_t)M * KB);
          CUDA_CHECK(cudaMemcpy(yfr.data(), d_yf_ref, yfr.size() * 4, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(yfg.data(), d_yf_got, yfg.size() * 4, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(qr.data(), d_qref, qr.size(), cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(qg.data(), d_qgot, qg.size(), cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(sr.data(), d_sref, sr.size(), cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(sg.data(), d_sgot, sg.size(), cudaMemcpyDeviceToHost));

          for (size_t i = 0; i < yfr.size(); ++i) if (f2u(yfr[i]) != f2u(yfg[i])) ++diff_yf;
          for (size_t i = 0; i < qr.size(); ++i) if (qr[i] != qg[i]) ++diff_q;
          for (size_t i = 0; i < sr.size(); ++i) if (sr[i] != sg[i]) ++diff_qs;
        }
      }

      cudaFree(d_x); cudaFree(d_nw); cudaFree(d_Wraw); cudaFree(d_Wt);
      cudaFree(d_yref); cudaFree(d_qref); cudaFree(d_sref); cudaFree(d_qgot); cudaFree(d_sgot);
      cudaFree(d_yf_ref); cudaFree(d_yf_got);
    }

    if (diff_yf || diff_q || diff_qs) {
      std::fprintf(stderr, "FAIL gemv_bf16_norm/quant_norm_chunks: yf=%d q=%d qs=%d\n", diff_yf, diff_q, diff_qs);
      return 1;
    }
    std::printf("[PASS] gemv_bf16_norm + quant_norm_chunks (128-thr sub-groups K=5120 & fallback K=1280, wk=8/16, "
                "M=1,4,8,16): 0-bit diff (yf/q/qs)\n");
  }

  // --- 4B: gemv_woa (widen_mma4 + launch_bounds(512,2)) & gemv_woa_rows (M=1,4,8,16 & M=32,48,64) ---
  {
    constexpr int maxM = 64, N = 256, K = 512, GRP = 128, NGRP = N / GRP;
    std::vector<uint16_t> hx((size_t)maxM * NGRP * K);
    for (auto& v : hx) v = f2bf_host(randf(rng, 0.75f));
    std::vector<uint8_t> hW((size_t)N * K), hS((size_t)(N / 32) * (K / 32));
    for (auto& v : hW) v = (uint8_t)(xorshift64(rng) & 0x7Eu);
    for (auto& v : hS) v = (uint8_t)(123 + (xorshift64(rng) % 6));  // <= 128 <= 134

    __nv_bfloat16* d_x = dalloc<__nv_bfloat16>(hx.size());
    uint8_t* d_W = dalloc<uint8_t>(hW.size());
    uint8_t* d_Wt = dalloc<uint8_t>(hW.size());
    uint8_t* d_S = dalloc<uint8_t>(hS.size());
    __nv_bfloat16* d_y = dalloc<__nv_bfloat16>((size_t)maxM * N);
    __nv_bfloat16* d_ycc = dalloc<__nv_bfloat16>((size_t)maxM * N);
    uint8_t* d_q1 = dalloc<uint8_t>((size_t)maxM * N);
    uint8_t* d_s1 = dalloc<uint8_t>((size_t)maxM * (N / 32));
    uint8_t* d_q2 = dalloc<uint8_t>((size_t)maxM * N);
    uint8_t* d_s2 = dalloc<uint8_t>((size_t)maxM * (N / 32));

    CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W, hW.data(), hW.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S, hS.data(), hS.size(), cudaMemcpyHostToDevice));
    dsk::tile_fp8(d_W, d_Wt, N, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    int diff_q = 0, diff_s = 0, diff_rg = 0;
    double max_cc_rel = 0.0;
    const dsk::GemvCfg cwoa{1, 4, 4, true, true, -1, 0};  // MT=1, wn=4, wk=4 -> rows_cta=32, 512 thr, occ=2!

    for (int M : {1, 4, 8, 16}) {
      dsk::gemv_woa(d_x, M, d_Wt, d_S, N, K, GRP, d_y, cwoa, false, 0, nullptr, nullptr);
      dsk::act_quant(d_y, M, N, d_q1, d_s1, 0);
      dsk::gemv_woa(d_x, M, d_Wt, d_S, N, K, GRP, nullptr, cwoa, false, 0, d_q2, d_s2);
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<uint8_t> hq1((size_t)M * N), hq2((size_t)M * N), hs1((size_t)M * (N / 32)), hs2((size_t)M * (N / 32));
      CUDA_CHECK(cudaMemcpy(hq1.data(), d_q1, hq1.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hq2.data(), d_q2, hq2.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hs1.data(), d_s1, hs1.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hs2.data(), d_s2, hs2.size(), cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < hq1.size(); ++i) if (hq1[i] != hq2[i]) ++diff_q;
      for (size_t i = 0; i < hs1.size(); ++i) if (hs1[i] != hs2[i]) ++diff_s;

      if (M <= 8) {
        dsk::gemv_woa(d_x, M, d_Wt, d_S, N, K, GRP, d_ycc, cwoa, true, 0, nullptr, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> hy((size_t)M * N), hyc((size_t)M * N);
        CUDA_CHECK(cudaMemcpy(hy.data(), d_y, hy.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hyc.data(), d_ycc, hyc.size() * 2, cudaMemcpyDeviceToHost));
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < hy.size(); ++i) {
          double a = bf2f_host(hy[i]), b = bf2f_host(hyc[i]);
          num += (a - b) * (a - b);
          den += b * b;
        }
        double rel = std::sqrt(num / std::max(den, 1e-30));
        if (rel > max_cc_rel) max_cc_rel = rel;
      }
    }

    // Check gemv_woa_rows (M=32, 48, 64) vs chunked M=16 gemv_woa
    for (int M : {32, 48, 64}) {
      for (int r0 = 0; r0 < M; r0 += 16) {
        int m = std::min(16, M - r0);
        dsk::gemv_woa(d_x + (size_t)r0 * NGRP * K, m, d_Wt, d_S, N, K, GRP, nullptr, cwoa, false, 0,
                      d_q1 + (size_t)r0 * N, d_s1 + (size_t)r0 * (N / 32));
      }
      dsk::gemv_woa_rows(d_x, M, d_Wt, d_S, N, K, GRP, nullptr, cwoa, 0, d_q2, d_s2);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<uint8_t> hq1((size_t)M * N), hq2((size_t)M * N), hs1((size_t)M * (N / 32)), hs2((size_t)M * (N / 32));
      CUDA_CHECK(cudaMemcpy(hq1.data(), d_q1, hq1.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hq2.data(), d_q2, hq2.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hs1.data(), d_s1, hs1.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hs2.data(), d_s2, hs2.size(), cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < hq1.size(); ++i) if (hq1[i] != hq2[i]) ++diff_rg;
      for (size_t i = 0; i < hs1.size(); ++i) if (hs1[i] != hs2[i]) ++diff_rg;
    }

    cudaFree(d_x); cudaFree(d_W); cudaFree(d_Wt); cudaFree(d_S);
    cudaFree(d_y); cudaFree(d_ycc); cudaFree(d_q1); cudaFree(d_s1); cudaFree(d_q2); cudaFree(d_s2);

    if (diff_q || diff_s || diff_rg || max_cc_rel > 0.005) {
      std::fprintf(stderr, "FAIL gemv_woa: q=%d s=%d rg=%d cc_rel=%.6f\n", diff_q, diff_s, diff_rg, max_cc_rel);
      return 1;
    }
    std::printf("[PASS] gemv_woa (widen_mma4 + occ=2, M=1,4,8,16) & gemv_woa_rows (M=32,48,64): "
                "0-bit diff (q/qs/rg), rel_l2_vs_cc=%.6f\n", max_cc_rel);
  }

  // --- 4C: gemv_bf16x / gemv_bf16x_norm / gemv_bf16x_norm_masked / gemv_bf16_norm_rows ---
  {
    constexpr int maxM = 64, N = 256, K = 1024;
    std::vector<uint16_t> hx((size_t)maxM * K), hnw(K), hW((size_t)N * K);
    for (auto& v : hx) v = f2bf_host(randf(rng, 1.5f));
    for (auto& v : hnw) v = f2bf_host(1.0f + randf(rng, 0.25f));
    for (auto& v : hW) v = f2bf_host(randf(rng, 0.25f));
    // Force a few extreme values to exercise raw tiles in bf16x
    hW[7] = f2bf_host(1e-20f);
    hW[15] = f2bf_host(1e10f);

    __nv_bfloat16* d_x = dalloc<__nv_bfloat16>(hx.size());
    __nv_bfloat16* d_nw = dalloc<__nv_bfloat16>(K);
    __nv_bfloat16* d_pre = dalloc<__nv_bfloat16>(hx.size());
    uint8_t* d_Wraw = dalloc<uint8_t>((size_t)N * K * 2);
    uint8_t* d_Wt = dalloc<uint8_t>((size_t)N * K * 2);
    float* d_yfa = dalloc<float>((size_t)maxM * N);
    float* d_yfb = dalloc<float>((size_t)maxM * N);
    float* d_yfm = dalloc<float>((size_t)maxM * N);
    uint8_t* d_mask = dalloc<uint8_t>(N / 16);

    CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, hnw.data(), K * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wraw, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice));
    dsk::tile_fp8(d_Wraw, d_Wt, N, 2 * K, 0);
    size_t xbytes = 0;
    int xraw = 0;
    uint8_t* d_X = dsk::bf16x_encode(d_Wt, N, K, &xbytes, &xraw, 0);
    uint64_t bad_x = dsk::bf16x_check(d_X, d_Wt, N, K, 0);

    std::vector<uint8_t> hmask(N / 16);
    for (size_t i = 0; i < hmask.size(); ++i) hmask[i] = (uint8_t)((i & 1) == 0);
    CUDA_CHECK(cudaMemcpy(d_mask, hmask.data(), hmask.size(), cudaMemcpyHostToDevice));

    int diff_x = 0, diff_xn = 0, diff_xm = 0, diff_rg = 0;
    for (int M : {1, 4, 8, 16}) {
      for (int mt : {1, 2}) {
        dsk::GemvCfg cfg{mt, 1, 8, true, true, -1, 0};
        dsk::gemv_bf16(d_x, M, d_Wt, N, K, d_yfa, nullptr, cfg, false, 0);
        dsk::gemv_bf16x(d_x, M, d_X, N, K, d_yfb, nullptr, cfg, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> a((size_t)M * N), b((size_t)M * N);
        CUDA_CHECK(cudaMemcpy(a.data(), d_yfa, a.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b.data(), d_yfb, b.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < a.size(); ++i) if (f2u(a[i]) != f2u(b[i])) ++diff_x;

        dsk::gemv_bf16_norm(d_x, d_nw, kEps, M, d_Wt, N, K, d_yfa, nullptr, cfg, 0);
        dsk::gemv_bf16x_norm(d_x, d_nw, kEps, M, d_X, N, K, d_yfb, nullptr, cfg, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(a.data(), d_yfa, a.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b.data(), d_yfb, b.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < a.size(); ++i) if (f2u(a[i]) != f2u(b[i])) ++diff_xn;

        if (mt == 2) {
          std::vector<float> sentinel((size_t)M * N, -12345.f);
          CUDA_CHECK(cudaMemcpy(d_yfm, sentinel.data(), sentinel.size() * 4, cudaMemcpyHostToDevice));
          dsk::gemv_bf16x_norm_masked(d_x, d_nw, kEps, M, d_X, N, K, d_yfm, cfg, d_mask, 0);
          CUDA_CHECK(cudaDeviceSynchronize());
          std::vector<float> m_out((size_t)M * N);
          CUDA_CHECK(cudaMemcpy(m_out.data(), d_yfm, m_out.size() * 4, cudaMemcpyDeviceToHost));
          for (int r = 0; r < M; ++r)
            for (int c = 0; c < N; ++c) {
              const float expv = hmask[c / 16] ? b[(size_t)r * N + c] : -12345.f;
              if (f2u(m_out[(size_t)r * N + c]) != f2u(expv)) ++diff_xm;
            }
        }
      }
    }

    // Check gemv_bf16_norm_rows (coded=true, M=32, 64, pre=null & pre!=null, mt=1 & mt=2)
    for (int M : {32, 64}) {
      for (int mt : {1, 2}) {
        dsk::GemvCfg cfg{mt, 1, 8, true, true, -1, 0};
        for (int r0 = 0; r0 < M; r0 += 16)
          dsk::gemv_bf16x_norm(d_x + (size_t)r0 * K, d_nw, kEps, std::min(16, M - r0), d_X, N, K,
                               d_yfa + (size_t)r0 * N, nullptr, cfg, 0);
        for (int use_pre = 0; use_pre <= 1; ++use_pre) {
          dsk::gemv_bf16_norm_rows(d_x, d_nw, kEps, M, d_X, true, N, K, d_yfb, cfg, 0, use_pre ? d_pre : nullptr);
          CUDA_CHECK(cudaDeviceSynchronize());
          std::vector<float> a((size_t)M * N), b((size_t)M * N);
          CUDA_CHECK(cudaMemcpy(a.data(), d_yfa, a.size() * 4, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(b.data(), d_yfb, b.size() * 4, cudaMemcpyDeviceToHost));
          for (size_t i = 0; i < a.size(); ++i) if (f2u(a[i]) != f2u(b[i])) ++diff_rg;
        }
      }
    }

    cudaFree(d_x); cudaFree(d_nw); cudaFree(d_pre); cudaFree(d_Wraw); cudaFree(d_Wt);
    cudaFree(d_X); cudaFree(d_yfa); cudaFree(d_yfb); cudaFree(d_yfm); cudaFree(d_mask);

    if (bad_x || diff_x || diff_xn || diff_xm || diff_rg) {
      std::fprintf(stderr, "FAIL gemv_bf16x: bad_x=%llu x=%d xn=%d xm=%d rg=%d\n",
                   (unsigned long long)bad_x, diff_x, diff_xn, diff_xm, diff_rg);
      return 1;
    }
    std::printf("[PASS] gemv_bf16x / norm / masked / norm_rows (raw_tiles=%d, M=1,4,8,16,32,64): 0-bit diff\n", xraw);
  }
  return 0;
}

// =================================================================================================
// Test 5: attn::hc_post_pre vs attn::hc_post + attn::hc_pre across R=1,2,4,8,16,32,64
// =================================================================================================
int test_hc_post_pre() {
  uint64_t rng = 0x5E6F708192A3B4C5ull;
  constexpr int maxR = 64;
  std::vector<uint16_t> hsub((size_t)maxR * attn::kDim);
  std::vector<uint16_t> hres((size_t)maxR * attn::kHcDim);
  std::vector<float> hpost((size_t)maxR * 4), hcomb((size_t)maxR * 16), hpre((size_t)maxR * 4);
  for (auto& v : hsub) v = f2bf_host(randf(rng, 2.0f));
  for (auto& v : hres) v = f2bf_host(randf(rng, 2.0f));
  for (auto& v : hpost) v = randf(rng, 1.5f);
  for (auto& v : hcomb) v = randf(rng, 0.5f);
  for (auto& v : hpre) v = randf(rng, 1.5f);

  uint16_t* d_sub = dalloc<uint16_t>(hsub.size());
  uint16_t* d_res = dalloc<uint16_t>(hres.size());
  float* d_post = dalloc<float>(hpost.size());
  float* d_comb = dalloc<float>(hcomb.size());
  float* d_pre = dalloc<float>(hpre.size());
  uint16_t* d_y_ref = dalloc<uint16_t>(hres.size());
  uint16_t* d_yr_ref = dalloc<uint16_t>(hsub.size());
  uint16_t* d_y_fus = dalloc<uint16_t>(hres.size());
  uint16_t* d_yr_fus = dalloc<uint16_t>(hsub.size());

  CUDA_CHECK(cudaMemcpy(d_sub, hsub.data(), hsub.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_res, hres.data(), hres.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_post, hpost.data(), hpost.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_comb, hcomb.data(), hcomb.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pre, hpre.data(), hpre.size() * 4, cudaMemcpyHostToDevice));

  int diff_y = 0, diff_yraw = 0;
  for (int R : {1, 2, 4, 8, 16, 32, 64}) {
    CUDA_CHECK(cudaMemset(d_y_fus, 0xA5, (size_t)R * attn::kHcDim * 2));
    CUDA_CHECK(cudaMemset(d_yr_fus, 0xA5, (size_t)R * attn::kDim * 2));

    attn::hc_post(d_sub, d_res, d_post, d_comb, R, d_y_ref, 0);
    attn::hc_pre(d_y_ref, d_pre, R, nullptr, d_yr_ref, nullptr, 0);
    attn::hc_post_pre(d_sub, d_res, d_post, d_comb, d_pre, R, d_y_fus, d_yr_fus, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> yr((size_t)R * attn::kHcDim), yf((size_t)R * attn::kHcDim);
    std::vector<uint16_t> wr((size_t)R * attn::kDim), wf((size_t)R * attn::kDim);
    CUDA_CHECK(cudaMemcpy(yr.data(), d_y_ref, yr.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(yf.data(), d_y_fus, yf.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(wr.data(), d_yr_ref, wr.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(wf.data(), d_yr_fus, wf.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < yr.size(); ++i) if (yr[i] != yf[i]) ++diff_y;
    for (size_t i = 0; i < wr.size(); ++i) if (wr[i] != wf[i]) ++diff_yraw;
  }

  cudaFree(d_sub); cudaFree(d_res); cudaFree(d_post); cudaFree(d_comb); cudaFree(d_pre);
  cudaFree(d_y_ref); cudaFree(d_yr_ref); cudaFree(d_y_fus); cudaFree(d_yr_fus);

  if (diff_y || diff_yraw) {
    std::fprintf(stderr, "FAIL hc_post_pre: y_diff=%d yraw_diff=%d\n", diff_y, diff_yraw);
    return 1;
  }
  std::printf("[PASS] hc_post_pre vs hc_post + hc_pre (R=1,2,4,8,16,32,64): 0-bit diff (y & y_raw)\n");
  return 0;
}

}  // namespace

int main() {
  int rc = 0;
  rc |= test_rmsnorm_fast();
  rc |= test_router_topk_384();
  rc |= test_gemv_fp8_suite();
  rc |= test_gemv16_suite();
  rc |= test_hc_post_pre();
  if (rc == 0) std::printf("ALL STAGE 3A INVARIANTS PASSED\n");
  return rc;
}
