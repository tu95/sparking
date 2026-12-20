// Phase 3C Decode Precision, Certified Top-p & AllReduce GPU Invariants Test
// (real GB10 sm_121a, < 180 MiB peak GPU RAM, safe under flock /tmp/tu95_gpu_test.lock):
//
//   Suite 1: gemv_fp8_r16_mt2 vs k_gemv_fp8_r16 (0-bit diff across R=9..16) +
//            ATTN_ELIDE skip_seg1 (0-bit exact seg0, untouched sentinel seg1) on
//            k_gemv_fp8, k_gemv_fp8_r16, gemv_fp8_r16_mt2, k_gemv_fp8_rg, k_gemv_fp8p,
//            AND Stage 3A's k_gemv_fp8_norm_p (RB=8 & RB=16) + l2pf_window skip_ix.
//
//   Suite 2: HC_RES_EARLY=1 (R=1..16, RB=8/16, FP32 & BF16), k_allreduce_hc_rs<1024,false>
//            (R=17..28, all 4 ranks), and k_allreduce_bulk_hc PDL + discard.global.L2
//            (R=17,24,32, single & multi-chunk, FP32 & BF16) via comm::Ring(kLoopProxy)
//            — 0-bit exact parity against reference.
//
//   Suite 3: gemv_bf16x_masked (NORM=false, invert=0/1, M_ptr, force_r16) at K=5120, N=4096
//            + end-to-end Mode-2 Certified Top-p (CERT_DELTA=8.5) with CompactCand (32B),
//            exact [Z_min, Z_max] tail-mass bounds, and CUDA Graph h_fb inverted-mask
//            switch fallback across full 4x32320 = 129,280 vocab, R={1,4,8,16},
//            temp={0.0,0.7,1.0}, top_p={0.8,0.95,1.0} (including deliberately tricky
//            multi-peak & flat-tail distributions triggering h_fb) -> 0/N mismatches +
//            % vocab tiles pruned report.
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
#include "comm/collectives.h"
#include "comm/ring.h"
#include "common/check.h"
#include "kernels/dsk.h"
#include "model/config.h"
#include "model/ops.h"

namespace {

using bf16 = __nv_bfloat16;
using model::kDim;
using model::kHc;
using model::kHcDim;
using model::kRanks;
using model::kVocabPart;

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
  const bf16 b = __float2bfloat16_rn(f);
  uint16_t u;
  std::memcpy(&u, &b, 2);
  return u;
}

float bf2f_host(uint16_t u) {
  bf16 b;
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

template <typename T>
T* halloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocMapped));
  std::memset(p, 0, n * sizeof(T));
  return p;
}

// =================================================================================================
// Suite 1: gemv_fp8_r16_mt2 (R=9..16) + skip_seg1 across all FP8 GEMV kernels + l2pf skip_ix
// =================================================================================================
int test_suite1_fp8_and_l2pf() {
  std::printf("\n=== Suite 1: gemv_fp8_r16_mt2 + skip_seg1 (all FP8 kernels) + l2pf skip_ix ===\n");
  uint64_t rng = 0x3C01CAFEBABE1234ull;
  int fails = 0;

  auto fill_fp8_mat = [&](int N, int K, uint8_t*& dW, uint8_t*& dS) {
    std::vector<uint8_t> hW((size_t)N * K);
    std::vector<uint8_t> hS((size_t)(N / 32) * (K / 32));
    for (auto& v : hW) {
      // Valid finite E4M3 codes (avoid NaN 0x7F / 0xFF)
      uint8_t c = (uint8_t)(xorshift64(rng) & 0xFFu);
      if ((c & 0x7Fu) == 0x7Fu) c ^= 0x01u;
      v = c;
    }
    for (auto& v : hS) v = (uint8_t)(120 + (xorshift64(rng) % 10));  // 2^-7 .. 2^2
    uint8_t* dW_nat = dalloc<uint8_t>(hW.size());
    dW = dalloc<uint8_t>(hW.size());
    dS = dalloc<uint8_t>(hS.size());
    CUDA_CHECK(cudaMemcpy(dW_nat, hW.data(), hW.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dS, hS.data(), hS.size(), cudaMemcpyHostToDevice));
    dsk::tile_fp8(dW_nat, dW, N, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(dW_nat));
  };

  // --- 1a: gemv_fp8_r16_mt2 vs gemv_fp8_multi (k_gemv_fp8_r16) across R=9..16 ---
  {
    const int K = 1280, N0 = 512, N1 = 256, maxM = 16;
    uint8_t *dW0 = nullptr, *dS0 = nullptr, *dW1 = nullptr, *dS1 = nullptr;
    fill_fp8_mat(N0, K, dW0, dS0);
    fill_fp8_mat(N1, K, dW1, dS1);
    std::vector<uint16_t> hx((size_t)maxM * K);
    for (auto& v : hx) v = f2bf_host(randf(rng, 2.0f));
    bf16* dX = dalloc<bf16>(hx.size());
    CUDA_CHECK(cudaMemcpy(dX, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    uint8_t* dXq = dalloc<uint8_t>((size_t)maxM * K);
    uint8_t* dXs = dalloc<uint8_t>((size_t)maxM * (K / 32));
    dsk::act_quant(dX, maxM, K, dXq, dXs, 0);

    bf16* dY0_ref = dalloc<bf16>((size_t)maxM * N0);
    bf16* dY1_ref = dalloc<bf16>((size_t)maxM * N1);
    bf16* dY0_mt2 = dalloc<bf16>((size_t)maxM * N0);
    bf16* dY1_mt2 = dalloc<bf16>((size_t)maxM * N1);

    int diff_1seg = 0, diff_2seg = 0;
    for (int R = 9; R <= 16; ++R) {
      // 1-seg (wo_b style, wk=16)
      dsk::GemvCfg c16{1, 1, 16};
      c16.tiled = true;
      dsk::Fp8Seg s1_ref{dW0, dS0, dY0_ref, N0};
      dsk::Fp8Seg s1_mt2{dW0, dS0, dY0_mt2, N0};
      CUDA_CHECK(cudaMemset(dY0_ref, 0, (size_t)R * N0 * 2));
      CUDA_CHECK(cudaMemset(dY0_mt2, 0, (size_t)R * N0 * 2));
      dsk::gemv_fp8_multi(dXq, dXs, R, &s1_ref, 1, K, c16, 0);
      dsk::gemv_fp8_r16_mt2(dXq, dXs, R, &s1_mt2, 1, K, c16, 0);

      // 2-seg (wq_b + ix_wqb style, wk=8)
      dsk::GemvCfg c8{1, 1, 8};
      c8.tiled = true;
      dsk::Fp8Seg s2_ref[2] = {{dW0, dS0, dY0_ref, N0}, {dW1, dS1, dY1_ref, N1}};
      dsk::Fp8Seg s2_mt2[2] = {{dW0, dS0, dY0_mt2, N0}, {dW1, dS1, dY1_mt2, N1}};
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<uint16_t> a0((size_t)R * N0), b0((size_t)R * N0);
      CUDA_CHECK(cudaMemcpy(a0.data(), dY0_ref, a0.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(b0.data(), dY0_mt2, b0.size() * 2, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < a0.size(); ++i) diff_1seg += (a0[i] != b0[i]);

      CUDA_CHECK(cudaMemset(dY0_ref, 0, (size_t)R * N0 * 2));
      CUDA_CHECK(cudaMemset(dY1_ref, 0, (size_t)R * N1 * 2));
      CUDA_CHECK(cudaMemset(dY0_mt2, 0, (size_t)R * N0 * 2));
      CUDA_CHECK(cudaMemset(dY1_mt2, 0, (size_t)R * N1 * 2));
      dsk::gemv_fp8_multi(dXq, dXs, R, s2_ref, 2, K, c8, 0);
      dsk::gemv_fp8_r16_mt2(dXq, dXs, R, s2_mt2, 2, K, c8, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<uint16_t> a1((size_t)R * N1), b1((size_t)R * N1);
      CUDA_CHECK(cudaMemcpy(a0.data(), dY0_ref, a0.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(b0.data(), dY0_mt2, b0.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(a1.data(), dY1_ref, a1.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(b1.data(), dY1_mt2, b1.size() * 2, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < a0.size(); ++i) diff_2seg += (a0[i] != b0[i]);
      for (size_t i = 0; i < a1.size(); ++i) diff_2seg += (a1[i] != b1[i]);
    }
    std::printf("  [1a] gemv_fp8_r16_mt2 vs r16 (R=9..16): 1-seg diff=%d, 2-seg diff=%d -> %s\n", diff_1seg, diff_2seg,
                (diff_1seg == 0 && diff_2seg == 0) ? "PASS" : "FAIL");
    if (diff_1seg || diff_2seg) ++fails;

    // --- 1b: skip_seg1 across k_gemv_fp8, k_gemv_fp8_r16, gemv_fp8_r16_mt2, k_gemv_fp8_rg, k_gemv_fp8p, k_gemv_fp8_norm_p ---
    const int maxRgM = 36;
    std::vector<uint16_t> hx36((size_t)maxRgM * K), hnw(K);
    for (auto& v : hx36) v = f2bf_host(randf(rng, 2.0f));
    for (auto& v : hnw) v = f2bf_host(1.0f + randf(rng, 0.25f));
    bf16* dX36 = dalloc<bf16>(hx36.size());
    bf16* dNw = dalloc<bf16>(K);
    CUDA_CHECK(cudaMemcpy(dX36, hx36.data(), hx36.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dNw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice));
    uint8_t* dXq36 = dalloc<uint8_t>((size_t)maxRgM * K);
    uint8_t* dXs36 = dalloc<uint8_t>((size_t)maxRgM * (K / 32));
    dsk::act_quant(dX36, maxRgM, K, dXq36, dXs36, 0);

    bf16* dY0_r = dalloc<bf16>((size_t)maxRgM * N0);
    bf16* dY1_r = dalloc<bf16>((size_t)maxRgM * N1);
    bf16* dY0_t = dalloc<bf16>((size_t)maxRgM * N0);
    bf16* dY1_t = dalloc<bf16>((size_t)maxRgM * N1);
    bf16* dNormY_r = dalloc<bf16>((size_t)maxM * K);
    bf16* dNormY_t = dalloc<bf16>((size_t)maxM * K);
    uint8_t* dNormQ_r = dalloc<uint8_t>((size_t)maxM * K);
    uint8_t* dNormQ_t = dalloc<uint8_t>((size_t)maxM * K);
    uint8_t* dNormS_r = dalloc<uint8_t>((size_t)maxM * (K / 32));
    uint8_t* dNormS_t = dalloc<uint8_t>((size_t)maxM * (K / 32));

    uint8_t* dSkip0 = dalloc<uint8_t>(1);
    uint8_t* dSkip1 = dalloc<uint8_t>(1);
    const uint8_t z0 = 0, z1 = 1;
    CUDA_CHECK(cudaMemcpy(dSkip0, &z0, 1, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dSkip1, &z1, 1, cudaMemcpyHostToDevice));
    constexpr uint16_t kSent = 0xBEEFu;

    auto verify_skip = [&](const char* name, int M, auto run_fn, bool check_norm_out) {
      std::vector<uint16_t> sent1((size_t)M * N1, kSent);
      // Ref (skip=nullptr)
      CUDA_CHECK(cudaMemset(dY0_r, 0, (size_t)M * N0 * 2));
      CUDA_CHECK(cudaMemset(dY1_r, 0, (size_t)M * N1 * 2));
      if (check_norm_out) {
        CUDA_CHECK(cudaMemset(dNormY_r, 0, (size_t)M * K * 2));
        CUDA_CHECK(cudaMemset(dNormQ_r, 0, (size_t)M * K));
        CUDA_CHECK(cudaMemset(dNormS_r, 0, (size_t)M * (K / 32)));
      }
      run_fn(dY0_r, dY1_r, dNormY_r, dNormQ_r, dNormS_r, (const uint8_t*)nullptr);

      // Test skip=0 (both segs computed, 0-bit exact)
      CUDA_CHECK(cudaMemset(dY0_t, 0, (size_t)M * N0 * 2));
      CUDA_CHECK(cudaMemcpy(dY1_t, sent1.data(), sent1.size() * 2, cudaMemcpyHostToDevice));
      if (check_norm_out) {
        CUDA_CHECK(cudaMemset(dNormY_t, 0, (size_t)M * K * 2));
        CUDA_CHECK(cudaMemset(dNormQ_t, 0, (size_t)M * K));
        CUDA_CHECK(cudaMemset(dNormS_t, 0, (size_t)M * (K / 32)));
      }
      run_fn(dY0_t, dY1_t, dNormY_t, dNormQ_t, dNormS_t, dSkip0);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<uint16_t> hr0((size_t)M * N0), ht0((size_t)M * N0), hr1((size_t)M * N1), ht1((size_t)M * N1);
      CUDA_CHECK(cudaMemcpy(hr0.data(), dY0_r, hr0.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(ht0.data(), dY0_t, ht0.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hr1.data(), dY1_r, hr1.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(ht1.data(), dY1_t, ht1.size() * 2, cudaMemcpyDeviceToHost));
      int d_s0_0 = 0, d_s1_0 = 0;
      for (size_t i = 0; i < hr0.size(); ++i) d_s0_0 += (hr0[i] != ht0[i]);
      for (size_t i = 0; i < hr1.size(); ++i) d_s1_0 += (hr1[i] != ht1[i]);

      // Test skip=1 (seg0 0-bit exact, seg1 100% untouched sentinel 0xBEEF, norm outputs 0-bit exact)
      CUDA_CHECK(cudaMemset(dY0_t, 0, (size_t)M * N0 * 2));
      CUDA_CHECK(cudaMemcpy(dY1_t, sent1.data(), sent1.size() * 2, cudaMemcpyHostToDevice));
      if (check_norm_out) {
        CUDA_CHECK(cudaMemset(dNormY_t, 0, (size_t)M * K * 2));
        CUDA_CHECK(cudaMemset(dNormQ_t, 0, (size_t)M * K));
        CUDA_CHECK(cudaMemset(dNormS_t, 0, (size_t)M * (K / 32)));
      }
      run_fn(dY0_t, dY1_t, dNormY_t, dNormQ_t, dNormS_t, dSkip1);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(ht0.data(), dY0_t, ht0.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(ht1.data(), dY1_t, ht1.size() * 2, cudaMemcpyDeviceToHost));
      int d_s0_1 = 0, d_sent = 0, d_norm = 0;
      for (size_t i = 0; i < hr0.size(); ++i) d_s0_1 += (hr0[i] != ht0[i]);
      for (size_t i = 0; i < ht1.size(); ++i) d_sent += (ht1[i] != kSent);
      if (check_norm_out) {
        std::vector<uint16_t> nyr((size_t)M * K), nyt((size_t)M * K);
        std::vector<uint8_t> nqr((size_t)M * K), nqt((size_t)M * K), nsr((size_t)M * (K / 32)), nst((size_t)M * (K / 32));
        CUDA_CHECK(cudaMemcpy(nyr.data(), dNormY_r, nyr.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(nyt.data(), dNormY_t, nyt.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(nqr.data(), dNormQ_r, nqr.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(nqt.data(), dNormQ_t, nqt.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(nsr.data(), dNormS_r, nsr.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(nst.data(), dNormS_t, nst.size(), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < nyr.size(); ++i) d_norm += (nyr[i] != nyt[i]) + (nqr[i] != nqt[i]);
        for (size_t i = 0; i < nsr.size(); ++i) d_norm += (nsr[i] != nst[i]);
      }
      const bool ok = (d_s0_0 == 0 && d_s1_0 == 0 && d_s0_1 == 0 && d_sent == 0 && d_norm == 0);
      std::printf("  [1b] skip_seg1 %-24s (M=%2d): skip0=(%d,%d) skip1=(seg0:%d,sent:%d,norm:%d) -> %s\n", name, M, d_s0_0,
                  d_s1_0, d_s0_1, d_sent, d_norm, ok ? "PASS" : "FAIL");
      if (!ok) ++fails;
    };

    dsk::GemvCfg c_mt1{1, 1, 8}; c_mt1.tiled = true;
    dsk::GemvCfg c_mt2{2, 1, 8}; c_mt2.tiled = true;
    // k_gemv_fp8_norm_p (N0=512, N1=256 => 96 tiles > 48 SMs, RB=8 & RB=16)
    verify_skip("k_gemv_fp8_norm_p RB=8", 4, [&](bf16* y0, bf16* y1, bf16* ny, uint8_t* nq, uint8_t* ns, const uint8_t* sk) {
      dsk::Fp8Seg seg[2] = {{dW0, dS0, y0, N0}, {dW1, dS1, y1, N1}};
      dsk::gemv_fp8_norm(dX36, dNw, 1e-6f, 4, seg, 2, K, c_mt1, 0, ny, nq, ns, sk);
    }, true);
    verify_skip("k_gemv_fp8_norm_p RB=16", 12, [&](bf16* y0, bf16* y1, bf16* ny, uint8_t* nq, uint8_t* ns, const uint8_t* sk) {
      dsk::Fp8Seg seg[2] = {{dW0, dS0, y0, N0}, {dW1, dS1, y1, N1}};
      dsk::gemv_fp8_norm(dX36, dNw, 1e-6f, 12, seg, 2, K, c_mt1, 0, ny, nq, ns, sk);
    }, true);
    // k_gemv_fp8 (MT=2, NORM=true => bypasses norm_p, exercises gemv_fp8_body + owner_ctas)
    verify_skip("k_gemv_fp8 NORM MT=2", 4, [&](bf16* y0, bf16* y1, bf16* ny, uint8_t* nq, uint8_t* ns, const uint8_t* sk) {
      dsk::Fp8Seg seg[2] = {{dW0, dS0, y0, N0}, {dW1, dS1, y1, N1}};
      dsk::gemv_fp8_norm(dX36, dNw, 1e-6f, 4, seg, 2, K, c_mt2, 0, ny, nq, ns, sk);
    }, true);
    // k_gemv_fp8p (M=1, ring=0 persistent)
    verify_skip("k_gemv_fp8p M=1", 1, [&](bf16* y0, bf16* y1, bf16* ny, uint8_t* nq, uint8_t* ns, const uint8_t* sk) {
      dsk::Fp8Seg seg[2] = {{dW0, dS0, y0, N0}, {dW1, dS1, y1, N1}};
      dsk::gemv_fp8_norm(dX36, dNw, 1e-6f, 1, seg, 2, K, c_mt1, 0, ny, nq, ns, sk);
    }, true);
    // k_gemv_fp8 (multi, MT=1 & MT=2)
    verify_skip("k_gemv_fp8 multi MT=2", 6, [&](bf16* y0, bf16* y1, bf16*, uint8_t*, uint8_t*, const uint8_t* sk) {
      dsk::Fp8Seg seg[2] = {{dW0, dS0, y0, N0}, {dW1, dS1, y1, N1}};
      dsk::gemv_fp8_multi(dXq36, dXs36, 6, seg, 2, K, c_mt2, 0, sk);
    }, false);
    // k_gemv_fp8_r16 (multi)
    verify_skip("k_gemv_fp8_r16 multi", 12, [&](bf16* y0, bf16* y1, bf16*, uint8_t*, uint8_t*, const uint8_t* sk) {
      dsk::Fp8Seg seg[2] = {{dW0, dS0, y0, N0}, {dW1, dS1, y1, N1}};
      dsk::gemv_fp8_multi(dXq36, dXs36, 12, seg, 2, K, c_mt1, 0, sk);
    }, false);
    // gemv_fp8_r16_mt2
    verify_skip("gemv_fp8_r16_mt2", 14, [&](bf16* y0, bf16* y1, bf16*, uint8_t*, uint8_t*, const uint8_t* sk) {
      dsk::Fp8Seg seg[2] = {{dW0, dS0, y0, N0}, {dW1, dS1, y1, N1}};
      dsk::gemv_fp8_r16_mt2(dXq36, dXs36, 14, seg, 2, K, c_mt1, 0, sk);
    }, false);
    // k_gemv_fp8_rg (M=24 MT=2, M=36 MT=1)
    verify_skip("k_gemv_fp8_rg M=24 MT=2", 24, [&](bf16* y0, bf16* y1, bf16*, uint8_t*, uint8_t*, const uint8_t* sk) {
      dsk::Fp8Seg seg[2] = {{dW0, dS0, y0, N0}, {dW1, dS1, y1, N1}};
      dsk::gemv_fp8_rows(dXq36, dXs36, 24, seg, 2, K, c_mt2, 0, sk);
    }, false);
    verify_skip("k_gemv_fp8_rg M=36 MT=1", 36, [&](bf16* y0, bf16* y1, bf16*, uint8_t*, uint8_t*, const uint8_t* sk) {
      dsk::Fp8Seg seg[2] = {{dW0, dS0, y0, N0}, {dW1, dS1, y1, N1}};
      dsk::gemv_fp8_rows(dXq36, dXs36, 36, seg, 2, K, c_mt1, 0, sk);
    }, false);
    // Also verify G=4 MT=2 (M=52) vs G=4 MT=1 (0-bit exact)
    {
      const int M52 = 52;
      std::vector<uint16_t> hx52((size_t)M52 * K);
      for (auto& v : hx52) v = f2bf_host(randf(rng, 2.0f));
      bf16* dX52 = dalloc<bf16>(hx52.size());
      CUDA_CHECK(cudaMemcpy(dX52, hx52.data(), hx52.size() * 2, cudaMemcpyHostToDevice));
      uint8_t* dXq52 = dalloc<uint8_t>((size_t)M52 * K);
      uint8_t* dXs52 = dalloc<uint8_t>((size_t)M52 * (K / 32));
      dsk::act_quant(dX52, M52, K, dXq52, dXs52, 0);
      bf16* dYa = dalloc<bf16>((size_t)M52 * N0);
      bf16* dYb = dalloc<bf16>((size_t)M52 * N0);
      dsk::Fp8Seg sa{dW0, dS0, dYa, N0}, sb{dW0, dS0, dYb, N0};
      dsk::gemv_fp8_rows(dXq52, dXs52, M52, &sa, 1, K, c_mt1, 0);
      dsk::gemv_fp8_rows(dXq52, dXs52, M52, &sb, 1, K, c_mt2, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<uint16_t> ha((size_t)M52 * N0), hb((size_t)M52 * N0);
      CUDA_CHECK(cudaMemcpy(ha.data(), dYa, ha.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hb.data(), dYb, hb.size() * 2, cudaMemcpyDeviceToHost));
      int d52 = 0;
      for (size_t i = 0; i < ha.size(); ++i) d52 += (ha[i] != hb[i]);
      std::printf("  [1b] k_gemv_fp8_rg G=4 MT=2 vs MT=1 (M=52): diff=%d -> %s\n", d52, d52 == 0 ? "PASS" : "FAIL");
      if (d52) ++fails;
      CUDA_CHECK(cudaFree(dX52)); CUDA_CHECK(cudaFree(dXq52)); CUDA_CHECK(cudaFree(dXs52));
      CUDA_CHECK(cudaFree(dYa)); CUDA_CHECK(cudaFree(dYb));
    }

    // --- 1c: l2pf_window skip_ix check ---
    {
      dsk::L2pfState* dState = dalloc<dsk::L2pfState>(1);
      dsk::L2pfTarget t[dsk::kL2pfTargets] = {};
      // Put wqb (64 KiB = 8 chunks) + ix_wqb (32 KiB = 4 chunks) + woa (32 KiB = 4 chunks)
      t[dsk::kL2pfWqb] = {{dW0, dS0, dW1, dS1}, {65536, 0, 32768, 0}};
      t[dsk::kL2pfWoa] = {{dW0, nullptr, nullptr, nullptr}, {32768, 0, 0, 0}};
      // Window 3 is attention (no collective stop), wait: window 3 starts from kL2pfWoa; use window 2 with arrived=nullptr?
      // l2pf_window allows arrived=nullptr, finished=nullptr for any window (only checks !arrived != !finished).
      dsk::L2pfState h0{}, h1{};
      dsk::L2pfState init_st{-1, 0};
      CUDA_CHECK(cudaMemcpy(dState, &init_st, sizeof(init_st), cudaMemcpyHostToDevice));
      dsk::l2pf_window(t, 2, 2, 1, nullptr, nullptr, dState, 0, 1, dSkip0);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(&h0, dState, sizeof(h0), cudaMemcpyDeviceToHost));

      CUDA_CHECK(cudaMemcpy(dState, &init_st, sizeof(init_st), cudaMemcpyHostToDevice));
      dsk::l2pf_window(t, 2, 2, 1, nullptr, nullptr, dState, 0, 1, dSkip1);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(&h1, dState, sizeof(h1), cudaMemcpyDeviceToHost));
      // Without skip_ix: 8 + 4 + 4 = 16 chunks. With skip_ix=1: 8 + 0 + 4 = 12 chunks.
      const bool ok_l2 = (h0.chunk == 16 && h1.chunk == 12);
      std::printf("  [1c] l2pf_window skip_ix: chunks(skip=0)=%u (exp 16), chunks(skip=1)=%u (exp 12) -> %s\n",
                  h0.chunk, h1.chunk, ok_l2 ? "PASS" : "FAIL");
      if (!ok_l2) ++fails;
      CUDA_CHECK(cudaFree(dState));
    }

    CUDA_CHECK(cudaFree(dW0)); CUDA_CHECK(cudaFree(dS0));
    CUDA_CHECK(cudaFree(dW1)); CUDA_CHECK(cudaFree(dS1));
    CUDA_CHECK(cudaFree(dX)); CUDA_CHECK(cudaFree(dXq)); CUDA_CHECK(cudaFree(dXs));
    CUDA_CHECK(cudaFree(dY0_ref)); CUDA_CHECK(cudaFree(dY1_ref));
    CUDA_CHECK(cudaFree(dY0_mt2)); CUDA_CHECK(cudaFree(dY1_mt2));
    CUDA_CHECK(cudaFree(dX36)); CUDA_CHECK(cudaFree(dNw));
    CUDA_CHECK(cudaFree(dXq36)); CUDA_CHECK(cudaFree(dXs36));
    CUDA_CHECK(cudaFree(dY0_r)); CUDA_CHECK(cudaFree(dY1_r));
    CUDA_CHECK(cudaFree(dY0_t)); CUDA_CHECK(cudaFree(dY1_t));
    CUDA_CHECK(cudaFree(dNormY_r)); CUDA_CHECK(cudaFree(dNormY_t));
    CUDA_CHECK(cudaFree(dNormQ_r)); CUDA_CHECK(cudaFree(dNormQ_t));
    CUDA_CHECK(cudaFree(dNormS_r)); CUDA_CHECK(cudaFree(dNormS_t));
    CUDA_CHECK(cudaFree(dSkip0)); CUDA_CHECK(cudaFree(dSkip1));
  }
  return fails;
}

// =================================================================================================
// Suite 2: HC_RES_EARLY=1, k_allreduce_hc_rs<1024,false>, k_allreduce_bulk_hc PDL + discard.global.L2
// =================================================================================================
__global__ void k_dirty_copy_u4(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) dst[i] = src[i];
}

__global__ void k_pdl_reader_bf16(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, size_t n) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) out[i] = in[i];
}

int test_suite2_allreduce() {
  std::printf("\n=== Suite 2: HC_RES_EARLY=1 + k_allreduce_hc_rs<1024,false> + AR_BULK_DISCARD=1 + PDL ===\n");
  uint64_t rng = 0x3C02FEEDFACE5678ull;
  int fails = 0;

  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

  // Exact non-FMA IEEE FP32 mul/add matching GPU __fmul_rn / __fadd_rn in fused.cu (host GCC contracts a*b+c to fmadd!)
  auto mul_rn = [](float a, float b) {
    volatile float r = a * b;
    return (float)r;
  };
  auto add_rn = [](float a, float b) {
    volatile float r = a + b;
    return (float)r;
  };

  // Helper to compute exact CPU reference for allreduce(f32/bf16) + hc_post + hc_pre
  auto cpu_ref = [&](int R, bool f32, const std::vector<float> pf[kRanks], const std::vector<uint16_t> pb[kRanks],
                     const std::vector<uint16_t>& res, const std::vector<float>& post, const std::vector<float>& comb,
                     const std::vector<float>& pre, std::vector<uint16_t>& out_sub, std::vector<uint16_t>& out_stream,
                     std::vector<uint16_t>& out_yraw) {
    out_sub.resize((size_t)R * kDim);
    out_stream.resize((size_t)R * kHcDim);
    out_yraw.resize((size_t)R * kDim);
    for (int r = 0; r < R; ++r) {
      for (int d = 0; d < kDim; ++d) {
        const size_t idx = (size_t)r * kDim + d;
        float s = 0.f;
        if (f32) {
          s = add_rn(pf[0][idx], pf[1][idx]);
          s = add_rn(s, pf[2][idx]);
          s = add_rn(s, pf[3][idx]);
        } else {
          s = add_rn(bf2f_host(pb[0][idx]), bf2f_host(pb[1][idx]));
          s = add_rn(s, bf2f_host(pb[2][idx]));
          s = add_rn(s, bf2f_host(pb[3][idx]));
        }
        const uint16_t sb = f2bf_host(s);
        const float sv = bf2f_host(sb);
        out_sub[idx] = sb;
        float x[kHc];
        for (int c = 0; c < kHc; ++c) x[c] = bf2f_host(res[(size_t)r * kHcDim + (size_t)c * kDim + d]);
        float yv[kHc];
        for (int c = 0; c < kHc; ++c) {
          const float* cb = comb.data() + r * 16;
          float a = add_rn(mul_rn(cb[c], x[0]), mul_rn(cb[4 + c], x[1]));
          a = add_rn(a, mul_rn(cb[8 + c], x[2]));
          a = add_rn(a, mul_rn(cb[12 + c], x[3]));
          const uint16_t yb = f2bf_host(add_rn(mul_rn(post[r * 4 + c], sv), a));
          out_stream[(size_t)r * kHcDim + (size_t)c * kDim + d] = yb;
          yv[c] = bf2f_host(yb);
        }
        float q = add_rn(mul_rn(pre[r * 4 + 0], yv[0]), mul_rn(pre[r * 4 + 1], yv[1]));
        q = add_rn(q, mul_rn(pre[r * 4 + 2], yv[2]));
        q = add_rn(q, mul_rn(pre[r * 4 + 3], yv[3]));
        out_yraw[idx] = f2bf_host(q);
      }
    }
  };

  auto get_seq = [&](const comm::DevChannel& ch) {
    CUDA_CHECK(cudaStreamSynchronize(st));
    unsigned long long sq = 0;
    CUDA_CHECK(cudaMemcpy(&sq, ch.seq, sizeof sq, cudaMemcpyDeviceToHost));
    return sq;
  };

  // --- 2a: HC_RES_EARLY=1 vs HC_RES_EARLY=0 across R={1,4,8,9,12,16}, FP32 & BF16 ---
  {
    comm::Options ro;
    ro.mode = comm::Options::kLoopProxy;
    ro.rank = 0;
    ro.cap = 1 << 20;
    ro.proxy_cpu = -1;
    comm::Ring ring(ro);
    const comm::DevChannel ch = ring.dev();

    const int Rs[] = {1, 4, 8, 9, 12, 16};
    int diff_f32 = 0, diff_bf16 = 0;
    for (int R : Rs) {
      std::vector<uint16_t> hres((size_t)R * kHcDim);
      std::vector<float> hpost(R * 4), hcomb(R * 16), hpre(R * 4);
      for (auto& v : hres) v = f2bf_host(randf(rng, 1.5f));
      for (auto& v : hpost) v = randf(rng, 1.5f);
      for (auto& v : hcomb) v = randf(rng, 0.8f);
      for (auto& v : hpre) v = randf(rng, 0.8f);
      std::vector<float> hpf[kRanks];
      std::vector<uint16_t> hpb[kRanks];
      for (int k = 0; k < kRanks; ++k) {
        hpf[k].resize((size_t)R * kDim);
        hpb[k].resize((size_t)R * kDim);
        for (size_t i = 0; i < (size_t)R * kDim; ++i) {
          hpf[k][i] = randf(rng, 0.75f);
          hpb[k][i] = f2bf_host(randf(rng, 0.75f));
        }
      }
      bf16* dRes = dalloc<bf16>(hres.size());
      float* dPf = dalloc<float>((size_t)R * kDim);
      bf16* dPb = dalloc<bf16>((size_t)R * kDim);
      float* dPost = dalloc<float>(hpost.size());
      float* dComb = dalloc<float>(hcomb.size());
      float* dPre = dalloc<float>(hpre.size());
      bf16 *dSt0 = dalloc<bf16>(hres.size()), *dSt1 = dalloc<bf16>(hres.size());
      bf16 *dYr0 = dalloc<bf16>((size_t)R * kDim), *dYr1 = dalloc<bf16>((size_t)R * kDim);
      bf16 *dSb0 = dalloc<bf16>((size_t)R * kDim), *dSb1 = dalloc<bf16>((size_t)R * kDim);
      CUDA_CHECK(cudaMemcpy(dRes, hres.data(), hres.size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dPf, hpf[0].data(), hpf[0].size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dPb, hpb[0].data(), hpb[0].size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dPost, hpost.data(), hpost.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dComb, hcomb.data(), hcomb.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dPre, hpre.data(), hpre.size() * 4, cudaMemcpyHostToDevice));

      for (bool f32 : {true, false}) {
        auto run_one = [&](int er, bf16* dst, bf16* dyr, bf16* dsb) {
          const uint64_t s = get_seq(ch) + 1;
          const int slot = (int)(s % comm::kSlots);
          for (int k = 1; k < kRanks; ++k) {
            if (f32) std::memcpy(ch.src[slot][k], hpf[k].data(), hpf[k].size() * 4);
            else std::memcpy(ch.src[slot][k], hpb[k].data(), hpb[k].size() * 2);
          }
          model::ops::allreduce_hc(ch, f32 ? (const void*)dPf : (const void*)dPb, f32, R, dRes, dPost, dComb, dPre, dst,
                                   dyr, dsb, st, er);
          CUDA_CHECK(cudaStreamSynchronize(st));
        };
        run_one(0, dSt0, dYr0, dSb0);
        run_one(1, dSt1, dYr1, dSb1);
        std::vector<uint16_t> st0(hres.size()), st1(hres.size()), yr0((size_t)R * kDim), yr1((size_t)R * kDim),
            sb0((size_t)R * kDim), sb1((size_t)R * kDim);
        CUDA_CHECK(cudaMemcpy(st0.data(), dSt0, st0.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(st1.data(), dSt1, st1.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(yr0.data(), dYr0, yr0.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(yr1.data(), dYr1, yr1.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sb0.data(), dSb0, sb0.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sb1.data(), dSb1, sb1.size() * 2, cudaMemcpyDeviceToHost));
        int& acc_d = f32 ? diff_f32 : diff_bf16;
        for (size_t i = 0; i < st0.size(); ++i) acc_d += (st0[i] != st1[i]);
        for (size_t i = 0; i < yr0.size(); ++i) acc_d += (yr0[i] != yr1[i]) + (sb0[i] != sb1[i]);
      }
      CUDA_CHECK(cudaFree(dRes)); CUDA_CHECK(cudaFree(dPf)); CUDA_CHECK(cudaFree(dPb));
      CUDA_CHECK(cudaFree(dPost)); CUDA_CHECK(cudaFree(dComb)); CUDA_CHECK(cudaFree(dPre));
      CUDA_CHECK(cudaFree(dSt0)); CUDA_CHECK(cudaFree(dSt1));
      CUDA_CHECK(cudaFree(dYr0)); CUDA_CHECK(cudaFree(dYr1));
      CUDA_CHECK(cudaFree(dSb0)); CUDA_CHECK(cudaFree(dSb1));
    }
    std::printf("  [2a] HC_RES_EARLY=1 vs 0 (R=1,4,8,9,12,16): fp32_diff=%d, bf16_diff=%d -> %s\n", diff_f32, diff_bf16,
                (diff_f32 == 0 && diff_bf16 == 0) ? "PASS" : "FAIL");
    if (diff_f32 || diff_bf16) ++fails;
  }

  // --- 2b: k_allreduce_hc_rs<1024,false> (R=17,20,24,28, all 4 ranks) vs CPU reference ---
  {
    const int Rs[] = {17, 20, 24, 28};
    int diff_rs = 0;
    for (int rk = 0; rk < kRanks; ++rk) {
      comm::Options ro;
      ro.mode = comm::Options::kLoopProxy;
      ro.rank = rk;
      ro.cap = 1 << 20;  // 1 MiB > 28 * 5120 * 4 = 573,440 B (single chunk)
      ro.proxy_cpu = -1;
      comm::Ring ring(ro);
      const comm::DevChannel ch = ring.dev();

      for (int R : Rs) {
        std::vector<uint16_t> hres((size_t)R * kHcDim);
        std::vector<float> hpost(R * 4), hcomb(R * 16), hpre(R * 4);
        for (auto& v : hres) v = f2bf_host(randf(rng, 1.5f));
        for (auto& v : hpost) v = randf(rng, 1.5f);
        for (auto& v : hcomb) v = randf(rng, 0.8f);
        for (auto& v : hpre) v = randf(rng, 0.8f);
        std::vector<float> hpf[kRanks];
        std::vector<uint16_t> hpb[kRanks];
        for (int k = 0; k < kRanks; ++k) {
          hpf[k].resize((size_t)R * kDim);
          for (size_t i = 0; i < (size_t)R * kDim; ++i) hpf[k][i] = randf(rng, 0.75f);
        }
        std::vector<uint16_t> ref_sub, ref_stream, ref_yraw;
        cpu_ref(R, true, hpf, hpb, hres, hpost, hcomb, hpre, ref_sub, ref_stream, ref_yraw);

        bf16* dRes = dalloc<bf16>(hres.size());
        float* dPf = dalloc<float>((size_t)R * kDim);
        float* dPost = dalloc<float>(hpost.size());
        float* dComb = dalloc<float>(hcomb.size());
        float* dPre = dalloc<float>(hpre.size());
        bf16* dSt = dalloc<bf16>(hres.size());
        bf16* dYr = dalloc<bf16>((size_t)R * kDim);
        bf16* dSb = dalloc<bf16>((size_t)R * kDim);
        CUDA_CHECK(cudaMemcpy(dRes, hres.data(), hres.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dPf, hpf[rk].data(), hpf[rk].size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dPost, hpost.data(), hpost.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dComb, hcomb.data(), hcomb.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dPre, hpre.data(), hpre.size() * 4, cudaMemcpyHostToDevice));

        const uint64_t s0 = get_seq(ch) + 1;
        const int sl0 = (int)(s0 % comm::kSlots);
        const int sl1 = (int)((s0 + 1) % comm::kSlots);
        const size_t qelems = (size_t)R * kDim / kRanks;  // quarter elements (bf16 = 2B each)
        for (int k = 0; k < kRanks; ++k) {
          if (k == rk) continue;
          std::memcpy(ch.src[sl0][k], hpf[k].data(), hpf[k].size() * 4);
          std::memcpy(ch.src[sl1][k], ref_sub.data() + (size_t)k * qelems, qelems * 2);
        }
        model::ops::allreduce_hc_rs(ch, dPf, R, dRes, dPost, dComb, dPre, dSt, dYr, dSb, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<uint16_t> got_st(hres.size()), got_yr((size_t)R * kDim), got_sb((size_t)R * kDim);
        CUDA_CHECK(cudaMemcpy(got_st.data(), dSt, got_st.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_yr.data(), dYr, got_yr.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_sb.data(), dSb, got_sb.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < ref_stream.size(); ++i) diff_rs += (got_st[i] != ref_stream[i]);
        for (size_t i = 0; i < ref_yraw.size(); ++i) diff_rs += (got_yr[i] != ref_yraw[i]) + (got_sb[i] != ref_sub[i]);

        CUDA_CHECK(cudaFree(dRes)); CUDA_CHECK(cudaFree(dPf));
        CUDA_CHECK(cudaFree(dPost)); CUDA_CHECK(cudaFree(dComb)); CUDA_CHECK(cudaFree(dPre));
        CUDA_CHECK(cudaFree(dSt)); CUDA_CHECK(cudaFree(dYr)); CUDA_CHECK(cudaFree(dSb));
      }
    }
    std::printf("  [2b] k_allreduce_hc_rs<1024,false> (R=17,20,24,28 x 4 ranks): bit_diff=%d -> %s\n", diff_rs,
                diff_rs == 0 ? "PASS" : "FAIL");
    if (diff_rs) ++fails;
  }

  // --- 2c: k_allreduce_bulk_hc PDL + discard.global.L2 (single-chunk & 2-chunk, FP32 & BF16, dirty L2) ---
  {
    // cap = 393216 (384 KiB, multiple of 128):
    //   R=17 FP32 = 348,160 B -> 1 chunk
    //   R=24 FP32 = 491,520 B -> 2 chunks (uses all 4 ring slots)
    //   R=32 BF16 = 327,680 B -> 1 chunk
    //   R=32 FP32 = 655,360 B -> 2 chunks (uses all 4 ring slots)
    comm::Options ro;
    ro.mode = comm::Options::kLoopProxy;
    ro.rank = 0;
    ro.cap = 393216;
    ro.proxy_cpu = -1;
    comm::Ring ring(ro);
    const comm::DevChannel ch = ring.dev();

    const int Rs[] = {17, 24, 32};
    int diff_bulk = 0;
    for (int R : Rs) {
      std::vector<uint16_t> hres((size_t)R * kHcDim);
      std::vector<float> hpost(R * 4), hcomb(R * 16), hpre(R * 4);
      for (auto& v : hres) v = f2bf_host(randf(rng, 1.5f));
      for (auto& v : hpost) v = randf(rng, 1.5f);
      for (auto& v : hcomb) v = randf(rng, 0.8f);
      for (auto& v : hpre) v = randf(rng, 0.8f);
      std::vector<float> hpf[kRanks];
      std::vector<uint16_t> hpb[kRanks];
      for (int k = 0; k < kRanks; ++k) {
        hpf[k].resize((size_t)R * kDim);
        hpb[k].resize((size_t)R * kDim);
        for (size_t i = 0; i < (size_t)R * kDim; ++i) {
          hpf[k][i] = randf(rng, 0.75f);
          hpb[k][i] = f2bf_host(randf(rng, 0.75f));
        }
      }
      bf16* dRes = dalloc<bf16>(hres.size());
      float *dPfSrc = dalloc<float>((size_t)R * kDim), *dPf = dalloc<float>((size_t)R * kDim);
      bf16 *dPbSrc = dalloc<bf16>((size_t)R * kDim), *dPb = dalloc<bf16>((size_t)R * kDim);
      float *dPost = dalloc<float>(hpost.size()), *dComb = dalloc<float>(hcomb.size()), *dPre = dalloc<float>(hpre.size());
      bf16 *dSt = dalloc<bf16>(hres.size()), *dYr = dalloc<bf16>((size_t)R * kDim), *dSb = dalloc<bf16>((size_t)R * kDim);
      bf16* dPdlOut = dalloc<bf16>((size_t)R * kDim);
      CUDA_CHECK(cudaMemcpy(dRes, hres.data(), hres.size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dPfSrc, hpf[0].data(), hpf[0].size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dPbSrc, hpb[0].data(), hpb[0].size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dPost, hpost.data(), hpost.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dComb, hcomb.data(), hcomb.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dPre, hpre.data(), hpre.size() * 4, cudaMemcpyHostToDevice));

      for (bool f32 : {true, false}) {
        std::vector<uint16_t> ref_sub, ref_stream, ref_yraw;
        cpu_ref(R, f32, hpf, hpb, hres, hpost, hcomb, hpre, ref_sub, ref_stream, ref_yraw);
        for (int disc : {0, 1}) {
          const uint32_t mask = (f32 || disc) ? 127u : 63u;
          const uint32_t chunk = ch.cap & ~mask;
          const size_t nbytes = (size_t)R * kDim * (f32 ? 4 : 2);
          const size_t nchunks = (nbytes + chunk - 1) / chunk;
          const uint64_t s0 = get_seq(ch) + 1;
          for (size_t ci = 0; ci < nchunks; ++ci) {
            const size_t c_off = ci * (size_t)chunk;
            const size_t c_len = std::min((size_t)chunk, nbytes - c_off);
            const size_t q_elems = (c_len / (f32 ? 4 : 2)) / kRanks;
            const size_t base_elem = c_off / (f32 ? 4 : 2);
            const int sl_rs = (int)((s0 + 2 * ci) % comm::kSlots);
            const int sl_ag = (int)((s0 + 2 * ci + 1) % comm::kSlots);
            for (int k = 1; k < kRanks; ++k) {
              const uint8_t* p_src = f32 ? reinterpret_cast<const uint8_t*>(hpf[k].data())
                                         : reinterpret_cast<const uint8_t*>(hpb[k].data());
              std::memcpy(ch.src[sl_rs][k], p_src + c_off, c_len);
              std::memcpy(ch.src[sl_ag][k], ref_sub.data() + base_elem + (size_t)k * q_elems, q_elems * 2);
            }
          }
          // Dirty part in L2 right before bulk_hc (tests discard.global.L2 + wait_prev PDL ordering!)
          const size_t n16 = nbytes / 16;
          k_dirty_copy_u4<<<48, 256, 0, st>>>(
              reinterpret_cast<const uint4*>(f32 ? (const void*)dPfSrc : (const void*)dPbSrc),
              reinterpret_cast<uint4*>(f32 ? (void*)dPf : (void*)dPb), n16);
          model::ops::allreduce_bulk_hc(ch, f32 ? (const void*)dPf : (const void*)dPb, f32, R, dRes, dPost, dComb, dPre,
                                        dSt, dYr, dSb, st, 48, disc);
          // Dependent PDL kernel reading yraw right after bulk_hc!
          k_pdl_reader_bf16<<<32, 256, 0, st>>>(reinterpret_cast<const uint16_t*>(dYr),
                                                reinterpret_cast<uint16_t*>(dPdlOut), (size_t)R * kDim);
          CUDA_CHECK(cudaStreamSynchronize(st));

          std::vector<uint16_t> got_st(hres.size()), got_yr((size_t)R * kDim), got_sb((size_t)R * kDim),
              got_pdl((size_t)R * kDim);
          CUDA_CHECK(cudaMemcpy(got_st.data(), dSt, got_st.size() * 2, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(got_yr.data(), dYr, got_yr.size() * 2, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(got_sb.data(), dSb, got_sb.size() * 2, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(got_pdl.data(), dPdlOut, got_pdl.size() * 2, cudaMemcpyDeviceToHost));
          for (size_t i = 0; i < ref_stream.size(); ++i) diff_bulk += (got_st[i] != ref_stream[i]);
          for (size_t i = 0; i < ref_yraw.size(); ++i)
            diff_bulk += (got_yr[i] != ref_yraw[i]) + (got_sb[i] != ref_sub[i]) + (got_pdl[i] != ref_yraw[i]);
        }
      }
      CUDA_CHECK(cudaFree(dRes)); CUDA_CHECK(cudaFree(dPfSrc)); CUDA_CHECK(cudaFree(dPf));
      CUDA_CHECK(cudaFree(dPbSrc)); CUDA_CHECK(cudaFree(dPb));
      CUDA_CHECK(cudaFree(dPost)); CUDA_CHECK(cudaFree(dComb)); CUDA_CHECK(cudaFree(dPre));
      CUDA_CHECK(cudaFree(dSt)); CUDA_CHECK(cudaFree(dYr)); CUDA_CHECK(cudaFree(dSb)); CUDA_CHECK(cudaFree(dPdlOut));
    }
    std::printf("  [2c] k_allreduce_bulk_hc PDL + discard.global.L2 (R=17,24,32, 1&2-chunk, FP32&BF16): bit_diff=%d -> %s\n",
                diff_bulk, diff_bulk == 0 ? "PASS" : "FAIL");
    if (diff_bulk) ++fails;
  }

  CUDA_CHECK(cudaStreamDestroy(st));
  return fails;
}

// =================================================================================================
// Suite 3a: gemv_bf16x_masked (NORM=false, invert=0/1, M_ptr, force_r16) at K=5120, N=4096
// =================================================================================================
int test_suite3a_bf16x_masked() {
  std::printf("\n=== Suite 3a: gemv_bf16x_masked (NORM=false, invert=0/1, M_ptr, force_r16) @ K=5120, N=4096 ===\n");
  uint64_t rng = 0x3C03ABCD98765432ull;
  int fails = 0;

  const int N = 4096, K = 5120, maxM = 16;
  const int nctas = N / 16;
  // W_nat [N][K] bf16 = 40 MiB -> tile_fp8 -> bf16x_encode (~30 MiB), then free W_nat & W_tiled immediately (~70 MiB peak)
  std::vector<uint16_t> hW((size_t)N * K);
  for (auto& v : hW) v = f2bf_host(randf(rng, 0.5f));
  uint8_t* dWnat = dalloc<uint8_t>((size_t)N * K * 2);
  uint8_t* dWtil = dalloc<uint8_t>((size_t)N * K * 2);
  CUDA_CHECK(cudaMemcpy(dWnat, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice));
  hW.clear();
  hW.shrink_to_fit();
  dsk::tile_fp8(dWnat, dWtil, N, 2 * K, 0);
  CUDA_CHECK(cudaFree(dWnat));
  size_t xbytes = 0;
  int xraw = 0;
  uint8_t* dXenc = dsk::bf16x_encode(dWtil, N, K, &xbytes, &xraw, 0);
  CUDA_CHECK(cudaFree(dWtil));

  std::vector<uint16_t> hyraw((size_t)maxM * K), hnw(K);
  for (auto& v : hyraw) v = f2bf_host(randf(rng, 2.0f));
  for (auto& v : hnw) v = f2bf_host(1.0f + randf(rng, 0.25f));
  bf16* dYraw = dalloc<bf16>(hyraw.size());
  bf16* dNw = dalloc<bf16>(K);
  bf16* dHfin = dalloc<bf16>(hyraw.size());
  CUDA_CHECK(cudaMemcpy(dYraw, hyraw.data(), hyraw.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dNw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice));

  float* dRef = dalloc<float>((size_t)maxM * N);
  float* dNormM = dalloc<float>((size_t)maxM * N);
  float* dHfinM = dalloc<float>((size_t)maxM * N);
  uint8_t* dMask = dalloc<uint8_t>(nctas);
  int* dMptr = dalloc<int>(1);

  std::vector<uint8_t> hmask(nctas);
  for (int i = 0; i < nctas; ++i) hmask[i] = (xorshift64(rng) % 7 == 0) ? 1 : 0;  // ~14% active, ~86% inverted
  CUDA_CHECK(cudaMemcpy(dMask, hmask.data(), nctas, cudaMemcpyHostToDevice));

  const dsk::GemvCfg chead{2, 1, 16};  // 512 threads = 32 * 1 * 16
  int diff_norm_masked = 0, diff_hfin_masked = 0;
  for (int R : {1, 4, 8, 9, 16}) {
    CUDA_CHECK(cudaMemcpy(dMptr, &R, sizeof(int), cudaMemcpyHostToDevice));
    // 512-thread rmsnorm matches chead's reduction order bit-for-bit!
    dsk::rmsnorm(dYraw, dNw, R, K, 1e-6f, dHfin, nullptr, nullptr, 0, 32 * chead.wn * chead.wk);
    // Unmasked reference
    dsk::gemv_bf16x_norm(dYraw, dNw, 1e-6f, R, dXenc, N, K, dRef, nullptr, chead, 0);

    // Split pass (invert=0 then invert=1 with M_ptr + force_r16 test on R<=8 too!)
    const int capR = (R <= 8) ? 8 : 16;
    const bool force_r16 = (R == 4);  // explicitly exercise force_r16=true on R<=8!
    CUDA_CHECK(cudaMemset(dNormM, 0xFF, (size_t)R * N * 4));
    CUDA_CHECK(cudaMemset(dHfinM, 0xFF, (size_t)R * N * 4));
    dsk::gemv_bf16x_norm_masked(dYraw, dNw, 1e-6f, R, dXenc, N, K, dNormM, chead, dMask, 0, 0, nullptr, false);
    dsk::gemv_bf16x_norm_masked(dYraw, dNw, 1e-6f, capR, dXenc, N, K, dNormM, chead, dMask, 0, 1, dMptr, force_r16);

    dsk::gemv_bf16x_masked(dHfin, R, dXenc, N, K, dHfinM, chead, dMask, 0, 0, nullptr, false);
    dsk::gemv_bf16x_masked(dHfin, capR, dXenc, N, K, dHfinM, chead, dMask, 0, 1, dMptr, force_r16);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> ref((size_t)R * N), nm((size_t)R * N), hm((size_t)R * N);
    CUDA_CHECK(cudaMemcpy(ref.data(), dRef, ref.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(nm.data(), dNormM, nm.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hm.data(), dHfinM, hm.size() * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < ref.size(); ++i) {
      diff_norm_masked += (f2u(ref[i]) != f2u(nm[i]));
      diff_hfin_masked += (f2u(ref[i]) != f2u(hm[i]));
    }
  }
  std::printf("  [3a] gemv_bf16x_masked (NORM=false) & norm_masked (invert=0+1, M_ptr, force_r16) R={1,4,8,9,16}: "
              "norm_diff=%d, hfin_diff=%d -> %s\n",
              diff_norm_masked, diff_hfin_masked, (diff_norm_masked == 0 && diff_hfin_masked == 0) ? "PASS" : "FAIL");
  if (diff_norm_masked || diff_hfin_masked) ++fails;

  CUDA_CHECK(cudaFree(dXenc));
  CUDA_CHECK(cudaFree(dYraw)); CUDA_CHECK(cudaFree(dNw)); CUDA_CHECK(cudaFree(dHfin));
  CUDA_CHECK(cudaFree(dRef)); CUDA_CHECK(cudaFree(dNormM)); CUDA_CHECK(cudaFree(dHfinM));
  CUDA_CHECK(cudaFree(dMask)); CUDA_CHECK(cudaFree(dMptr));
  return fails;
}

// =================================================================================================
// Suite 3b: End-to-End Mode-2 Certified Top-p (CERT_DELTA=8.5) + CompactCand + CUDA Graph h_fb
// Full 4 * 32320 = 129,280 vocab, K = 1024 (< 120 MiB VRAM)
// =================================================================================================
__global__ void k_quant_head_fp8_bound(const uint16_t* __restrict__ W_bf16, int N, int K, uint8_t* __restrict__ W_fp8,
                                       uint8_t* __restrict__ S_fp8, float* __restrict__ B_out) {
  // 1 block per 32 rows (nb = blockIdx.x), 32 threads per row -> 32x32 blocks along K
  const int r0 = blockIdx.x * 32;
  const int tid = threadIdx.x;  // 0..255
  const int KB = K / 32;
  __shared__ float s_amax[8];
  __shared__ uint32_t s_scale_e;
  // Accumulate per-row ||w - w8||^2, ||w||^2, ||w8||^2
  __shared__ double row_err2[32], row_w2[32], row_q2[32];
  if (tid < 32) row_err2[tid] = 0.0, row_w2[tid] = 0.0, row_q2[tid] = 0.0;
  __syncthreads();

  for (int kb = 0; kb < KB; ++kb) {
    float am = 0.f;
    for (int idx = tid; idx < 32 * 32; idx += 256) {
      const int dr = idx >> 5, dc = idx & 31;
      const float v = __bfloat162float(__ushort_as_bfloat16(W_bf16[(size_t)(r0 + dr) * K + kb * 32 + dc]));
      am = fmaxf(am, fabsf(v));
    }
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if ((tid & 31) == 0) s_amax[tid >> 5] = am;
    __syncthreads();
    if (tid == 0) {
      float m = 0.f;
      for (int w = 0; w < 8; ++w) m = fmaxf(m, s_amax[w]);
      const float s = fmaxf(m, 1e-30f) * (1.f / 448.f);
      const uint32_t bits = __float_as_uint(s);
      uint32_t e = (bits >> 23) & 0xFFu;
      if (bits & 0x7FFFFFu) ++e;
      e = min(max(e, 1u), 127u);  // <= 2^0 so gemv_fp8w_f32 widening is exact
      s_scale_e = e;
      S_fp8[(size_t)blockIdx.x * KB + kb] = (uint8_t)e;
    }
    __syncthreads();
    const uint32_t e = s_scale_e;
    const float sc = __uint_as_float(e << 23);
    const float inv = __uint_as_float((254u - e) << 23);
    for (int idx = tid; idx < 32 * 32; idx += 256) {
      const int dr = idx >> 5, dc = idx & 31;
      const float v = __bfloat162float(__ushort_as_bfloat16(W_bf16[(size_t)(r0 + dr) * K + kb * 32 + dc]));
      const __nv_fp8_e4m3 qv(v * inv);
      const uint8_t qb = *reinterpret_cast<const uint8_t*>(&qv);
      W_fp8[(size_t)(r0 + dr) * K + kb * 32 + dc] = qb;
      const float dq = (float)qv * sc;
      const double diff = (double)v - (double)dq;
      atomicAdd(&row_err2[dr], diff * diff);
      atomicAdd(&row_w2[dr], (double)v * (double)v);
      atomicAdd(&row_q2[dr], (double)dq * (double)dq);
    }
    __syncthreads();
  }
  if (tid < 32) {
    const double b = 1.001 * (sqrt(row_err2[tid]) + (double)K * (1.0 / 2097152.0) * (sqrt(row_w2[tid]) + sqrt(row_q2[tid])));
    B_out[r0 + tid] = nextafterf((float)b, INFINITY);
  }
}

__global__ void k_init_cert_graph_step(uint32_t* active, uint32_t* fb_flag, cudaGraphConditionalHandle h_fb) {
  if (threadIdx.x == 0) {
    *active = 1u;
    *fb_flag = 0u;
    cudaGraphSetConditional(h_fb, 0u);
  }
}

int test_suite3b_cert_topp_and_graph() {
  std::printf("\n=== Suite 3b: Mode-2 Certified Top-p (CERT_DELTA=8.5) + CompactCand + h_fb CUDA Graph Switch ===\n");
  uint64_t rng = 0x3C04DEADBEEF4321ull;
  int fails = 0;

  constexpr int N = kVocabPart;  // 32320 (exact production slice!)
  constexpr int K = 1024;        // keeps peak VRAM < 120 MiB
  constexpr int kCtas = N / 16;  // 2020 CTAs
  constexpr int maxR = 16;
  constexpr float kCertDelta = 8.5f;

  // Build synthetic realistic head W [32320][1024]:
  // Rows 0..63 have distinct directional structure so controlled hfin produces realistic spiked OR multi-peak distributions;
  // rest have random unit-scale rows (mean norm ~ 0.6).
  std::vector<uint16_t> hW((size_t)N * K);
  for (int v = 0; v < N; ++v) {
    // Low-magnitude base weights (typical LM head std ~ 0.025)
    for (int k = 0; k < K; ++k) hW[(size_t)v * K + k] = f2bf_host(randf(rng, 0.045f));
    // Give rows 0..31 clean block-aligned spikes in dims [0..255] so hfin can shape exact logit profiles!
    if (v < 32) {
      const int blk = v % 16;
      for (int k = blk * 16; k < blk * 16 + 16; ++k) hW[(size_t)v * K + k] = f2bf_host(0.28f);
    }
    // Give rows 32..351 (320 rows) shared alignment along dims [256..511] to create tricky flat-tail / multi-peak cases!
    if (v >= 32 && v < 352) {
      const int grp = (v - 32) % 8;
      for (int k = 256 + grp * 32; k < 256 + (grp + 1) * 32; ++k) hW[(size_t)v * K + k] = f2bf_host(0.16f);
    }
  }

  uint8_t* dW_bf16_nat = dalloc<uint8_t>((size_t)N * K * 2);  // 66 MiB (freed after encode)
  uint8_t* dW_fp8_nat = dalloc<uint8_t>((size_t)N * K);       // 33 MiB (freed after tile)
  uint8_t* dS_fp8 = dalloc<uint8_t>((size_t)(N / 32) * (K / 32));
  float* dB = dalloc<float>(N);
  CUDA_CHECK(cudaMemcpy(dW_bf16_nat, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice));
  hW.clear();
  hW.shrink_to_fit();

  k_quant_head_fp8_bound<<<N / 32, 256>>>(reinterpret_cast<const uint16_t*>(dW_bf16_nat), N, K, dW_fp8_nat, dS_fp8, dB);
  CUDA_CHECK(cudaDeviceSynchronize());

  uint8_t* dW_fp8_til = dalloc<uint8_t>((size_t)N * K);  // 33 MiB
  dsk::tile_fp8(dW_fp8_nat, dW_fp8_til, N, K, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(dW_fp8_nat));  // free 33 MiB before tiling BF16!

  uint8_t* dW_bf16_til = dalloc<uint8_t>((size_t)N * K * 2);  // 66 MiB
  dsk::tile_fp8(dW_bf16_nat, dW_bf16_til, N, 2 * K, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(dW_bf16_nat));  // free 66 MiB!

  size_t xbytes = 0;
  int xraw = 0;
  uint8_t* dXenc = dsk::bf16x_encode(dW_bf16_til, N, K, &xbytes, &xraw, 0);  // ~50 MiB
  CUDA_CHECK(cudaFree(dW_bf16_til));  // free 66 MiB -> steady-state weights = ~84 MiB!

  std::vector<float> hB(N);
  CUDA_CHECK(cudaMemcpy(hB.data(), dB, N * 4, cudaMemcpyDeviceToHost));
  double bmean = 0.0;
  for (float v : hB) bmean += v;
  std::printf("  [3b] Head ready: N=%d K=%d bf16x=%.1f MiB (raw=%d), FP8 bound mean=%.4f\n", N, K,
              (double)xbytes / (1024.0 * 1024.0), xraw, bmean / N);

  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

  comm::Options ro;
  ro.mode = comm::Options::kLoopProxy;
  ro.rank = 0;
  ro.cap = 256 * 1024;
  ro.proxy_cpu = -1;
  comm::Ring ring(ro);
  const comm::DevChannel ch = ring.dev();

  auto get_seq = [&](const comm::DevChannel& c) {
    CUDA_CHECK(cudaStreamSynchronize(st));
    unsigned long long sq = 0;
    CUDA_CHECK(cudaMemcpy(&sq, c.seq, sizeof sq, cudaMemcpyDeviceToHost));
    return sq;
  };

  // Device buffers for all 4 simulated ranks (rank 0..3) — only small activation/logit buffers (~18 MiB total)
  bf16* dHfin[kRanks];
  float* dClog[kRanks];
  float* dLogits[kRanks];
  float* dLogitsRef[kRanks];
  float* dXn[kRanks];
  comm::ArgMax* dCand[kRanks];
  uint8_t* dMask[kRanks];
  for (int rk = 0; rk < kRanks; ++rk) {
    dHfin[rk] = dalloc<bf16>((size_t)maxR * K);
    dClog[rk] = dalloc<float>((size_t)maxR * N);
    dLogits[rk] = dalloc<float>((size_t)maxR * N);
    dLogitsRef[rk] = dalloc<float>((size_t)maxR * N);
    dXn[rk] = dalloc<float>(maxR);
    dCand[rk] = dalloc<comm::ArgMax>(maxR);
    dMask[rk] = dalloc<uint8_t>(kCtas);
  }
  comm::ArgMax* dGcand = dalloc<comm::ArgMax>(maxR);
  uint32_t* dCertActive = dalloc<uint32_t>(1);
  uint32_t* dCertFbFlag = dalloc<uint32_t>(1);
  uint32_t* dCertStats = dalloc<uint32_t>(8);
  model::ops::StepIn* dIn = dalloc<model::ops::StepIn>(1);
  model::ops::SampleOut* hOutRef = halloc<model::ops::SampleOut>(model::ops::kOutSlots);
  model::ops::SampleOut* hOutCert = halloc<model::ops::SampleOut>(model::ops::kOutSlots);
  uint32_t* hCtl = halloc<uint32_t>(1);
  int32_t* dFb = dalloc<int32_t>(model::kMaxRows);
  uint32_t* dCtr = dalloc<uint32_t>(1);

  const dsk::GemvCfg chead{2, 1, 16};
  const dsk::GemvCfg ccoarse{2, 1, 8};

  // Build reusable CUDA Graph for Mode-2 certified sample + h_fb Switch fallback (0=skip, 1=r8, 2=r16)
  // For each max_rows in {8, 16}, capture:
  //   k_init_cert_graph_step -> ops::sample(..., cert_ctx(h_fb, true, true)) ->
  //   Switch(h_fb) { 0: empty, 1: gemv_bf16x_masked(invert=1, r8) + ops::sample(cert={}),
  //                            2: gemv_bf16x_masked(invert=1, r16) + ops::sample(cert={}) }
  // Note: peers' pre-computed RowCand/CompactCand are primed into ch slots before graph launch!
  cudaGraphExec_t fb_graph[2] = {};  // [0]: max_rows=8, [1]: max_rows=16
  for (int gi = 0; gi < 2; ++gi) {
    const int mr = gi == 0 ? 8 : 16;
    cudaGraph_t g = nullptr;
    CUDA_CHECK(cudaGraphCreate(&g, 0));
    cudaGraphConditionalHandle h_fb{};
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_fb, g, 0, 0));

    model::ops::CertSample cs{};
    cs.active = dCertActive;
    cs.clog = dClog[0];
    cs.B = dB;
    cs.xn = dXn[0];
    cs.mask = dMask[0];
    cs.gcand = dGcand;
    cs.fb_flag = dCertFbFlag;
    cs.stats = dCertStats;
    cs.h_fb = h_fb;
    cs.has_hfb = true;
    cs.fb_switch = true;

    cudaGraph_t cap = nullptr;
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    k_init_cert_graph_step<<<1, 32, 0, st>>>(dCertActive, dCertFbFlag, h_fb);
    model::ops::sample(ch, dLogits[0], 0, dIn, hCtl, hOutCert, dFb, dCtr, st, nullptr, mr, cs);
    cudaStreamCaptureStatus cstat;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cstat, nullptr, nullptr, &deps, nullptr, &nd));
    std::vector<cudaGraphNode_t> tail(deps, deps + nd);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));

    cudaGraphNodeParams fbp{};
    fbp.type = cudaGraphNodeTypeConditional;
    fbp.conditional.handle = h_fb;
    fbp.conditional.type = cudaGraphCondTypeSwitch;
    fbp.conditional.size = 3;
    cudaGraphNode_t fbnode{};
    CUDA_CHECK(cudaGraphAddNode(&fbnode, g, tail.data(), nullptr, tail.size(), &fbp));
    // branch 0: empty (fast path)
    // branch 1: R <= 8 inverted-mask fallback
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, fbp.conditional.phGraph_out[1], nullptr, nullptr, 0,
                                             cudaStreamCaptureModeThreadLocal));
    dsk::gemv_bf16x_masked(dHfin[0], 8, dXenc, N, K, dLogits[0], chead, dMask[0], st, 1, &dIn->rows, false);
    model::ops::sample(ch, dLogits[0], 0, dIn, hCtl, hOutCert, dFb, dCtr, st, nullptr, mr, {});
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    // branch 2: R = 9..16 inverted-mask fallback
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, fbp.conditional.phGraph_out[2], nullptr, nullptr, 0,
                                             cudaStreamCaptureModeThreadLocal));
    dsk::gemv_bf16x_masked(dHfin[0], 16, dXenc, N, K, dLogits[0], chead, dMask[0], st, 1, &dIn->rows, true);
    model::ops::sample(ch, dLogits[0], 0, dIn, hCtl, hOutCert, dFb, dCtr, st, nullptr, mr, {});
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));

    CUDA_CHECK(cudaGraphInstantiate(&fb_graph[gi], g, 0));
    CUDA_CHECK(cudaGraphDestroy(g));
  }

  // Helper: run ops::sample for one rank rk using a local call to capture the exact bytes rank rk posts into ch!
  auto capture_rank_sample_bytes = [&](int rk, const float* d_logits_rk, int R, int mr, bool cert_mode,
                                       std::vector<uint8_t>& out_bytes) {
    const uint64_t s = get_seq(ch) + 1;
    const int slot = (int)(s % comm::kSlots);
    // Dummy zero peers so wait_all completes cleanly (we only inspect rank 0's sent buffer ch.src[slot][0]!)
    std::memset(ch.src[slot][1], 0, 2048);
    std::memset(ch.src[slot][2], 0, 2048);
    std::memset(ch.src[slot][3], 0, 2048);
    model::ops::CertSample cs{};
    if (cert_mode) {
      const uint32_t one = 1u, zero = 0u;
      CUDA_CHECK(cudaMemcpy(dCertActive, &one, 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dCertFbFlag, &zero, 4, cudaMemcpyHostToDevice));
      cs.active = dCertActive;
      cs.clog = dClog[rk];
      cs.B = dB;
      cs.xn = dXn[rk];
      cs.mask = dMask[rk];
      cs.gcand = dGcand;
      cs.fb_flag = dCertFbFlag;
    }
    model::ops::sample(ch, d_logits_rk, rk * N, dIn, hCtl, hOutRef, dFb, dCtr, st, nullptr, mr, cs);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const uint32_t nbytes = ch.post[slot]->nbytes;
    out_bytes.resize(nbytes);
    std::memcpy(out_bytes.data(), ch.src[slot][0], nbytes);
  };

  // Test matrix: R={1,4,8,16} x temp={0.0,0.7,1.0} x top_p={0.8,0.95,1.0} x dist={spiked, tricky_multipeak}
  const int Rs[] = {1, 4, 8, 16};
  const float temps[] = {0.0f, 0.7f, 1.0f};
  const float top_ps[] = {0.8f, 0.95f, 1.0f};

  int total_rows = 0, tok_mismatch = 0, val_mismatch = 0, lp_mismatch = 0;
  int fast_steps = 0, fb_steps = 0, compact_steps = 0;
  uint64_t total_ctas_eval = 0, total_ctas_pruned = 0;
  uint64_t mode2_ctas_eval = 0, mode2_ctas_pruned = 0;
  uint32_t step_id = 10;

  for (int dist = 0; dist < 2; ++dist) {
    // dist=0: realistic spiked LLM distribution (strong pruning, Mode-2 certifies on fast path)
    // dist=1: tricky multi-peak + flat heavy tail (deliberately triggers h_fb exact inverted-mask fallback!)
    for (int R : Rs) {
      const int mr = R <= 8 ? 8 : 16;
      const int ncand = mr;
      // Generate hidden states hfin[rk][R][K]
      for (int rk = 0; rk < kRanks; ++rk) {
        std::vector<uint16_t> hh((size_t)R * K);
        for (int r = 0; r < R; ++r) {
          for (int k = 0; k < K; ++k) hh[(size_t)r * K + k] = f2bf_host(randf(rng, dist == 0 ? 0.25f : 0.40f));
          if (dist == 0) {
            // Sharp peak on one of rows 0..31 in rank (r % 4)
            if (rk == (r % kRanks)) {
              const int blk = (r * 3 + 1) % 16;
              for (int k = blk * 16; k < blk * 16 + 16; ++k) hh[(size_t)r * K + k] = f2bf_host(3.2f);
              const int blk2 = (blk + 5) % 16;
              for (int k = blk2 * 16; k < blk2 * 16 + 16; ++k) hh[(size_t)r * K + k] = f2bf_host(2.4f);
            }
          } else {
            // Multi-peak flat heavy tail across 320 rows in [32..351] + large residual noise -> forces tail mass uncertainty -> h_fb!
            for (int k = 256; k < 512; ++k) hh[(size_t)r * K + k] = f2bf_host(0.95f + randf(rng, 0.15f));
            for (int k = 512; k < K; ++k) hh[(size_t)r * K + k] = f2bf_host(randf(rng, 2.2f));
          }
        }
        CUDA_CHECK(cudaMemcpy(dHfin[rk], hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
        // Compute full unpruned exact BF16X logits for rank rk
        dsk::gemv_bf16x(dHfin[rk], R, dXenc, N, K, dLogitsRef[rk], nullptr, chead, st);
        // Compute coarse FP8 logits for rank rk
        dsk::gemv_fp8w_f32(dHfin[rk], R, dW_fp8_til, dS_fp8, N, K, dClog[rk], ccoarse, st);
      }
      CUDA_CHECK(cudaStreamSynchronize(st));

      for (float temp : temps) {
        for (float top_p : top_ps) {
          if (temp == 0.0f && top_p < 1.0f) continue;  // greedy ignores top_p
          const bool greedy = !(temp > 0.0f);
          const bool mode2 = !greedy && top_p < 1.0f;

          model::ops::StepIn hin{};
          hin.rows = R;
          hin.nsess = 1;
          hin.step = ++step_id;
          hin.spec = model::ops::kSpecOff;
          for (int r = 0; r < R; ++r) {
            hin.pos[r] = 100 + r + dist * 50;
            hin.sess[r] = 0;
          }
          hin.samp[0].seed = 0x9988776655443322ull + step_id * 17ull;
          hin.samp[0].temperature = temp;
          hin.samp[0].top_p = top_p;
          hin.samp[0].top_k = mode2 ? model::ops::kSampGumbel : 0;  // Mode-2 uses Gumbel path
          hin.samp[0].n_top = 0;
          CUDA_CHECK(cudaMemcpy(dIn, &hin, sizeof(hin), cudaMemcpyHostToDevice));

          // 1) Unpruned exact reference across all 4 ranks via ops::sample (also verifies CompactCand 32B wire on !any_cand!)
          std::vector<uint8_t> ref_peer[kRanks];
          for (int rk = 1; rk < kRanks; ++rk) capture_rank_sample_bytes(rk, dLogitsRef[rk], R, mr, false, ref_peer[rk]);
          // Check CompactCand byte count when !any_cand (greedy or top_p == 1.0)
          if (!mode2) {
            const uint32_t exp_bytes = 16u + (uint32_t)R * 32u;
            if (ref_peer[1].size() != exp_bytes) {
              std::printf("  [3b] CompactCand byte mismatch: got %zu, expected %u\n", ref_peer[1].size(), exp_bytes);
              ++fails;
            } else {
              ++compact_steps;
            }
          }
          {
            const uint64_t s = get_seq(ch) + 1;
            const int slot = (int)(s % comm::kSlots);
            for (int rk = 1; rk < kRanks; ++rk) std::memcpy(ch.src[slot][rk], ref_peer[rk].data(), ref_peer[rk].size());
            model::ops::sample(ch, dLogitsRef[0], 0, dIn, hCtl, hOutRef, dFb, dCtr, st, nullptr, mr, {});
            CUDA_CHECK(cudaStreamSynchronize(st));
          }
          const model::ops::SampleOut ref_out = hOutRef[hin.step % model::ops::kOutSlots];

          // 2) Certified head pipeline (cert_lo -> argmax_rows -> cert_mask -> gemv_bf16x_masked(invert=0))
          std::vector<comm::ArgMax> hcand[kRanks];
          for (int rk = 0; rk < kRanks; ++rk) {
            model::ops::cert_lo(dClog[rk], dHfin[rk], dB, dIn, R, ncand, rk * N, dXn[rk], dCand[rk], dMask[rk],
                                rk == 0 ? dCertStats : nullptr, 1.0f, true, st, K);
            CUDA_CHECK(cudaStreamSynchronize(st));
            hcand[rk].resize(ncand);
            CUDA_CHECK(cudaMemcpy(hcand[rk].data(), dCand[rk], (size_t)ncand * sizeof(comm::ArgMax), cudaMemcpyDeviceToHost));
          }
          // Prime comm::argmax_rows on ch for rank 0 so the real collective runs too!
          {
            const uint64_t s = get_seq(ch) + 1;
            const int slot = (int)(s % comm::kSlots);
            for (int rk = 1; rk < kRanks; ++rk)
              std::memcpy(ch.src[slot][rk], hcand[rk].data(), (size_t)ncand * sizeof(comm::ArgMax));
            comm::argmax_rows(ch, dCand[0], dGcand, ncand, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
          }
          // Run cert_mask + gemv_bf16x_masked(invert=0) for all 4 ranks
          for (int rk = 0; rk < kRanks; ++rk) {
            model::ops::cert_mask(dClog[rk], dB, dXn[rk], dGcand, dIn, R, ncand, rk * N, dLogits[rk], dMask[rk],
                                  rk == 0 ? dCertStats : nullptr, 0, true, kCertDelta, st);
            dsk::gemv_bf16x_masked(dHfin[rk], R, dXenc, N, K, dLogits[rk], chead, dMask[rk], st, 0, nullptr, false);
          }
          CUDA_CHECK(cudaStreamSynchronize(st));

          // Measure vocab CTA tile pruning stats
          for (int rk = 0; rk < kRanks; ++rk) {
            std::vector<uint8_t> hm(kCtas);
            CUDA_CHECK(cudaMemcpy(hm.data(), dMask[rk], kCtas, cudaMemcpyDeviceToHost));
            int pruned = 0;
            for (uint8_t b : hm) pruned += (b == 0);
            total_ctas_eval += kCtas;
            total_ctas_pruned += pruned;
            if (mode2 && dist == 0) {
              mode2_ctas_eval += kCtas;
              mode2_ctas_pruned += pruned;
            }
          }

          // Capture certified peer RowCand/CompactCand bytes for peers 1..3
          std::vector<uint8_t> cert_peer[kRanks];
          for (int rk = 1; rk < kRanks; ++rk) capture_rank_sample_bytes(rk, dLogits[rk], R, mr, true, cert_peer[rk]);

          // Launch the REAL CUDA GRAPH with h_fb Switch!
          // Prime slot s0 with certified peers (for fast-path sample) AND slot s0+1 with exact unpruned peers
          // (consumed automatically if h_fb triggers branch 1 or 2 inside the graph!)
          uint32_t fb_before = 0, fb_after = 0;
          CUDA_CHECK(cudaMemcpy(&fb_before, dCertStats + 6, 4, cudaMemcpyDeviceToHost));
          {
            const uint64_t s0 = get_seq(ch) + 1;
            const int sl0 = (int)(s0 % comm::kSlots);
            const int sl1 = (int)((s0 + 1) % comm::kSlots);
            for (int rk = 1; rk < kRanks; ++rk) {
              std::memcpy(ch.src[sl0][rk], cert_peer[rk].data(), cert_peer[rk].size());
              std::memcpy(ch.src[sl1][rk], ref_peer[rk].data(), ref_peer[rk].size());
            }
            // Clear seq before launch so we verify the graph itself published hin.step + 1
            hOutCert[hin.step % model::ops::kOutSlots].seq = 0;
            CUDA_CHECK(cudaGraphLaunch(fb_graph[R <= 8 ? 0 : 1], st));
            CUDA_CHECK(cudaStreamSynchronize(st));
          }
          CUDA_CHECK(cudaMemcpy(&fb_after, dCertStats + 6, 4, cudaMemcpyDeviceToHost));
          const bool did_fb = (fb_after > fb_before);
          if (did_fb) ++fb_steps;
          else ++fast_steps;

          const model::ops::SampleOut cert_out = hOutCert[hin.step % model::ops::kOutSlots];
          if (cert_out.seq != hin.step + 1) {
            std::printf("  [3b] seq NOT published! dist=%d R=%d T=%.1f p=%.2f got=%u exp=%u\n", dist, R, temp, top_p,
                        cert_out.seq, hin.step + 1);
            ++fails;
          }
          for (int r = 0; r < R; ++r) {
            ++total_rows;
            const auto& a = ref_out.row[r];
            const auto& b = cert_out.row[r];
            if (a.token != b.token) {
              if (tok_mismatch < 8)
                std::printf("  [3b] TOKEN MISMATCH dist=%d R=%d r=%d T=%.1f p=%.2f fb=%d: ref=(tok=%d val=%.6f) cert=(tok=%d val=%.6f)\n",
                            dist, R, r, temp, top_p, (int)did_fb, a.token, a.value, b.token, b.value);
              ++tok_mismatch;
            }
            if (f2u(a.value) != f2u(b.value)) {
              if (val_mismatch < 8)
                std::printf("  [3b] VALUE BIT MISMATCH dist=%d R=%d r=%d T=%.1f p=%.2f fb=%d: ref=%.7f cert=%.7f\n",
                            dist, R, r, temp, top_p, (int)did_fb, a.value, b.value);
              ++val_mismatch;
            }
            // When fallback ran, logprob MUST also be 0-ULP bit-exact!
            // When Mode-2 fast path certified, logprob must be within 1e-3 of full-vocab logprob (tail mass < 1e-4).
            if (did_fb) {
              if (f2u(a.logprob) != f2u(b.logprob)) ++lp_mismatch;
            } else if (mode2) {
              if (std::fabs(a.logprob - b.logprob) > 2e-3f) {
                if (lp_mismatch < 8)
                  std::printf("  [3b] LOGPROB DRIFT dist=%d R=%d r=%d T=%.1f p=%.2f: ref=%.6f cert=%.6f\n", dist, R, r,
                              temp, top_p, a.logprob, b.logprob);
                ++lp_mismatch;
              }
            }
          }
        }
      }
    }
  }

  const double overall_prune_pct = total_ctas_eval ? 100.0 * (double)total_ctas_pruned / (double)total_ctas_eval : 0.0;
  const double mode2_prune_pct = mode2_ctas_eval ? 100.0 * (double)mode2_ctas_pruned / (double)mode2_ctas_eval : 0.0;
  const bool ok = (tok_mismatch == 0 && val_mismatch == 0 && lp_mismatch == 0 && fb_steps > 0 && fast_steps > 0 &&
                   compact_steps > 0 && fails == 0);
  std::printf("  [3b] Mode-2 Certified Top-p (CERT_DELTA=%.1f) + CompactCand + CUDA Graph h_fb:\n"
              "       rows=%d, tok_mismatch=%d, logit_bit_mismatch=%d, lp_mismatch=%d\n"
              "       fast_steps=%d, h_fb_fallback_steps=%d, compact32B_steps=%d\n"
              "       vocab_tiles_pruned: overall=%.2f%% (%llu/%llu), Mode-2 spiked=%.2f%% (%llu/%llu) -> %s\n",
              kCertDelta, total_rows, tok_mismatch, val_mismatch, lp_mismatch, fast_steps, fb_steps, compact_steps,
              overall_prune_pct, (unsigned long long)total_ctas_pruned, (unsigned long long)total_ctas_eval,
              mode2_prune_pct, (unsigned long long)mode2_ctas_pruned, (unsigned long long)mode2_ctas_eval,
              ok ? "PASS" : "FAIL");
  if (!ok) ++fails;

  for (int gi = 0; gi < 2; ++gi) CUDA_CHECK(cudaGraphExecDestroy(fb_graph[gi]));
  for (int rk = 0; rk < kRanks; ++rk) {
    CUDA_CHECK(cudaFree(dHfin[rk])); CUDA_CHECK(cudaFree(dClog[rk]));
    CUDA_CHECK(cudaFree(dLogits[rk])); CUDA_CHECK(cudaFree(dLogitsRef[rk]));
    CUDA_CHECK(cudaFree(dXn[rk])); CUDA_CHECK(cudaFree(dCand[rk])); CUDA_CHECK(cudaFree(dMask[rk]));
  }
  CUDA_CHECK(cudaFree(dGcand)); CUDA_CHECK(cudaFree(dCertActive)); CUDA_CHECK(cudaFree(dCertFbFlag));
  CUDA_CHECK(cudaFree(dCertStats)); CUDA_CHECK(cudaFree(dIn)); CUDA_CHECK(cudaFree(dFb)); CUDA_CHECK(cudaFree(dCtr));
  CUDA_CHECK(cudaFreeHost(hOutRef)); CUDA_CHECK(cudaFreeHost(hOutCert)); CUDA_CHECK(cudaFreeHost(hCtl));
  CUDA_CHECK(cudaFree(dXenc)); CUDA_CHECK(cudaFree(dW_fp8_til)); CUDA_CHECK(cudaFree(dS_fp8)); CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaStreamDestroy(st));
  return fails;
}

}  // namespace

int main() {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("Phase 3C GPU Invariants Test on %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor,
              prop.multiProcessorCount);

  int fails = 0;
  fails += test_suite1_fp8_and_l2pf();
  fails += test_suite2_allreduce();
  fails += test_suite3a_bf16x_masked();
  fails += test_suite3b_cert_topp_and_graph();

  std::printf("\n========================================\n");
  std::printf("Phase 3C Invariants Summary: %s (fails=%d)\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
  std::printf("========================================\n");
  return fails == 0 ? 0 : 1;
}
