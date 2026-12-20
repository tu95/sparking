// Phase 2B lossless GPU invariants test (real GB10 kernels, 100% Pure-FP8):
//   1. attn::sparse_attn 1-split (attn_wide_kernel) vs multi-split (attn_kernel + attn_combine_kernel) parity
//      + fused FP8 output (out_q/out_s) exact parity vs dsk::act_quant(out)
//   2. attn::index_dense (512-thread SMEM wide + overflow fallback) & index_dense_blocks wide vs narrow exact top-k parity
//   3. dsk::rmsnorm_5120_cert_fp8 exact yb/q/qs parity vs dsk::rmsnorm + rigorous Cauchy-Schwarz ||x||_2 and ||x-x8||_2 bounds
//   4. dsk::gemm_woa_fp8_p (Pure-FP8) vs dsk::gemm_woa_p numerical parity (M=32, N=2048, K=4096, group_rows=1024)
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
float e4m3_host(uint8_t c) {
  __nv_fp8_e4m3 f;
  std::memcpy(&f, &c, 1);
  return (float)f;
}
float ue8m0_host(uint8_t e) {
  uint32_t u = (uint32_t)e << 23;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

template <typename T>
T* dalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
  return p;
}

int test_sparse_attn_wide() {
  constexpr int R = 20;
  constexpr int kmax = 512;
  constexpr int ncomp = 2048;
  uint64_t rng = 0x1122334455667788ull;

  std::vector<float2> h_tab(4096 * 32);
  for (size_t i = 0; i < h_tab.size(); ++i) {
    float ang = (float)(i % 32) * 0.01f * (float)(i / 32);
    h_tab[i] = make_float2(std::cos(ang), std::sin(ang));
  }
  std::vector<uint16_t> h_q((size_t)R * attn::kHeads * attn::kHead);
  for (auto& v : h_q) v = f2bf_host(randf(rng, 0.5f));
  std::vector<int> h_pos(R);
  for (int r = 0; r < R; ++r) h_pos[r] = 1000 + r * 3;
  std::vector<uint8_t> h_wkv((size_t)attn::kRing * attn::kHead);
  std::vector<uint8_t> h_wsc((size_t)attn::kRing * (attn::kHead / 32));
  for (auto& v : h_wkv) v = (uint8_t)(xorshift64(rng) & 0x7Eu);  // valid non-NaN e4m3
  for (auto& v : h_wsc) v = (uint8_t)(124 + (xorshift64(rng) % 5));
  std::vector<uint8_t> h_ckv((size_t)ncomp * (attn::kHead / 2));
  std::vector<uint8_t> h_csc((size_t)ncomp * (attn::kHead / 16));
  for (auto& v : h_ckv) v = (uint8_t)(xorshift64(rng) & 0xFFu);
  for (auto& v : h_csc) v = (uint8_t)(0x38 + (xorshift64(rng) & 0x07u));  // positive small e4m3 scales
  std::vector<int> h_tk((size_t)R * kmax);
  for (int r = 0; r < R; ++r)
    for (int k = 0; k < kmax; ++k) h_tk[(size_t)r * kmax + k] = (k < 480) ? (k * 3 + (r & 1)) % ncomp : -1;
  std::vector<float> h_sink(attn::kHeads);
  for (auto& v : h_sink) v = randf(rng, 1.0f);

  float2* d_tab = dalloc<float2>(h_tab.size());
  uint16_t* d_q = dalloc<uint16_t>(h_q.size());
  int* d_pos = dalloc<int>(R);
  uint8_t* d_wkv = dalloc<uint8_t>(h_wkv.size());
  uint8_t* d_wsc = dalloc<uint8_t>(h_wsc.size());
  uint8_t* d_ckv = dalloc<uint8_t>(h_ckv.size());
  uint8_t* d_csc = dalloc<uint8_t>(h_csc.size());
  int* d_tk = dalloc<int>(h_tk.size());
  float* d_sink = dalloc<float>(attn::kHeads);
  uint16_t* d_o1 = dalloc<uint16_t>(h_q.size());
  uint16_t* d_o4 = dalloc<uint16_t>(h_q.size());
  uint8_t* d_oq_fused = dalloc<uint8_t>(h_q.size());
  uint8_t* d_os_fused = dalloc<uint8_t>(h_q.size() / 32);
  uint8_t* d_oq_ref = dalloc<uint8_t>(h_q.size());
  uint8_t* d_os_ref = dalloc<uint8_t>(h_q.size() / 32);
  float* d_po = dalloc<float>((size_t)R * 10 * attn::kHeads * attn::kHead);
  float* d_pml = dalloc<float>((size_t)R * 10 * attn::kHeads * 2);

  CUDA_CHECK(cudaMemcpy(d_tab, h_tab.data(), h_tab.size() * sizeof(float2), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), R * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wkv, h_wkv.data(), h_wkv.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wsc, h_wsc.data(), h_wsc.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ckv, h_ckv.data(), h_ckv.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_csc, h_csc.data(), h_csc.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_tk, h_tk.data(), h_tk.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), attn::kHeads * 4, cudaMemcpyHostToDevice));

  attn::Window win{d_wkv, d_wsc, attn::kRing - 1, 0};
  attn::Compressed ckv{d_ckv, d_csc, ncomp};
  attn::AttnScratch sc{d_po, d_pml, 10};

  // Multi-split reference (splits=5) vs 1-split attn_wide_kernel (splits=1) + fused FP8 output
  attn::sparse_attn(d_q, d_pos, {}, R, d_tab, win, ckv, d_tk, kmax, d_sink, d_o4, 5, sc, 0, false);
  attn::sparse_attn(d_q, d_pos, {}, R, d_tab, win, ckv, d_tk, kmax, d_sink, d_o1, 1, sc, 0, false, d_oq_fused, d_os_fused);
  dsk::act_quant(reinterpret_cast<const __nv_bfloat16*>(d_o1), R, attn::kHeads * attn::kHead, d_oq_ref, d_os_ref, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint16_t> ho1(h_q.size()), ho4(h_q.size());
  std::vector<uint8_t> hqf(h_q.size()), hsf(h_q.size() / 32), hqr(h_q.size()), hsr(h_q.size() / 32);
  CUDA_CHECK(cudaMemcpy(ho1.data(), d_o1, ho1.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(ho4.data(), d_o4, ho4.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hqf.data(), d_oq_fused, hqf.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hsf.data(), d_os_fused, hsf.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hqr.data(), d_oq_ref, hqr.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hsr.data(), d_os_ref, hsr.size(), cudaMemcpyDeviceToHost));

  float max_diff = 0.f;
  int nan_cnt = 0;
  for (size_t i = 0; i < ho1.size(); ++i) {
    float a = bf2f_host(ho1[i]), b = bf2f_host(ho4[i]);
    if (!std::isfinite(a) || !std::isfinite(b)) ++nan_cnt;
    max_diff = std::max(max_diff, std::fabs(a - b));
  }
  int fq_diff = 0, fs_diff = 0;
  for (size_t i = 0; i < hqf.size(); ++i)
    if (hqf[i] != hqr[i]) ++fq_diff;
  for (size_t i = 0; i < hsf.size(); ++i)
    if (hsf[i] != hsr[i]) ++fs_diff;

  cudaFree(d_tab); cudaFree(d_q); cudaFree(d_pos); cudaFree(d_wkv); cudaFree(d_wsc);
  cudaFree(d_ckv); cudaFree(d_csc); cudaFree(d_tk); cudaFree(d_sink);
  cudaFree(d_o1); cudaFree(d_o4); cudaFree(d_oq_fused); cudaFree(d_os_fused);
  cudaFree(d_oq_ref); cudaFree(d_os_ref); cudaFree(d_po); cudaFree(d_pml);

  if (nan_cnt > 0 || max_diff > 1e-2f || fq_diff > 0 || fs_diff > 0) {
    std::fprintf(stderr, "FAIL sparse_attn_wide: nan=%d max_diff=%g fq_diff=%d fs_diff=%d\n",
                 nan_cnt, max_diff, fq_diff, fs_diff);
    return 1;
  }
  std::printf("[PASS] attn_wide_kernel (splits=1 vs 5): max_diff=%.6f, fused FP8 out_q/out_s diff=0/0\n", max_diff);
  return 0;
}

int test_indexer_wide() {
  constexpr int R = 24;          // > kMaxDecodeRows (16) -> triggers wide 512-thread SMEM & overflow
  constexpr int max_scan = 20480; // > kWide16kMaxN (16384) so we exercise BOTH <=16384 fast-path AND overflow!
  constexpr int kmax = 512;
  uint64_t rng = 0x2233445566778899ull;

  std::vector<float2> h_tab(65536 * 32);
  for (size_t i = 0; i < h_tab.size(); ++i) {
    float ang = (float)(i % 32) * 0.003f * (float)(i / 32);
    h_tab[i] = make_float2(std::cos(ang), std::sin(ang));
  }
  std::vector<uint16_t> h_iq((size_t)R * attn::kIdxHeads * attn::kIdxDim);
  for (auto& v : h_iq) v = f2bf_host(randf(rng, 0.4f));
  std::vector<float> h_wp((size_t)R * attn::kIdxHeads);
  for (auto& v : h_wp) v = randf(rng, 0.5f);
  std::vector<int> h_pos(R);
  for (int r = 0; r < R; ++r) {
    // Half rows <= 16384 compressed keys (SMEM 512 fast path), half rows > 16384 (overflow fallback!)
    h_pos[r] = (r < 12) ? (12000 + r * 200) * 2 - 1 : (17000 + (r - 12) * 200) * 2 - 1;
  }
  std::vector<uint8_t> h_ik((size_t)max_scan * 64);
  std::vector<uint8_t> h_isc((size_t)max_scan * 4);
  for (auto& v : h_ik) v = (uint8_t)(xorshift64(rng) & 0xFFu);
  for (auto& v : h_isc) v = (uint8_t)(124 + (xorshift64(rng) % 5));

  const int kstride = ((max_scan + 2047) / 2048) * 2048;
  float2* d_tab = dalloc<float2>(h_tab.size());
  uint16_t* d_iq = dalloc<uint16_t>(h_iq.size());
  float* d_wp = dalloc<float>(h_wp.size());
  int* d_pos = dalloc<int>(R);
  uint8_t* d_ik = dalloc<uint8_t>(h_ik.size());
  uint8_t* d_isc = dalloc<uint8_t>(h_isc.size());
  uint16_t* d_keys = dalloc<uint16_t>((size_t)attn::kMaxDecodeRows * kstride);
  uint16_t* d_bkeys = dalloc<uint16_t>((size_t)attn::kMaxDecodeRows * (kstride / 8));
  uint32_t* d_sc = dalloc<uint32_t>(attn::index_dense_scratch() / 4);
  int* d_pos_wide = dalloc<int>((size_t)R * kmax);
  int* d_pos_ref = dalloc<int>((size_t)R * kmax);

  CUDA_CHECK(cudaMemcpy(d_tab, h_tab.data(), h_tab.size() * sizeof(float2), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wp, h_wp.data(), h_wp.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), R * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ik, h_ik.data(), h_ik.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_isc, h_isc.data(), h_isc.size(), cudaMemcpyHostToDevice));

  attn::IndexKeys ik{d_ik, d_isc, max_scan, nullptr, 0, 0};
  // Wide single-launch (rows=24 -> 12 SMEM512 + 12 overflow)
  attn::index_dense(d_iq, d_wp, d_pos, d_tab, R, 2, ik, max_scan, d_keys, kstride, d_bkeys, kstride / 8,
                    attn::IndexSel{kmax, d_pos_wide, nullptr, kmax}, attn::IndexSel{}, d_sc, false, 0);
  // Narrow reference (1 row at a time -> exact index_dense_kernel)
  for (int r = 0; r < R; ++r) {
    attn::index_dense(d_iq + (size_t)r * attn::kIdxHeads * attn::kIdxDim, d_wp + (size_t)r * attn::kIdxHeads,
                      d_pos + r, d_tab, 1, 2, ik, max_scan, d_keys, kstride, d_bkeys, kstride / 8,
                      attn::IndexSel{kmax, d_pos_ref + (size_t)r * kmax, nullptr, kmax}, attn::IndexSel{}, d_sc, false, 0);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<int> hw((size_t)R * kmax), hr((size_t)R * kmax);
  CUDA_CHECK(cudaMemcpy(hw.data(), d_pos_wide, hw.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hr.data(), d_pos_ref, hr.size() * 4, cudaMemcpyDeviceToHost));
  int mismatches = 0;
  for (size_t i = 0; i < hw.size(); ++i)
    if (hw[i] != hr[i]) ++mismatches;

  // Also test index_dense_blocks wide 512-thread SMEM (nblocks=1024 -> 8192 keys <= 16384)
  constexpr int nblk = 1024;
  std::vector<int> h_blks((size_t)R * nblk);
  for (int r = 0; r < R; ++r)
    for (int b = 0; b < nblk; ++b) h_blks[(size_t)r * nblk + b] = b;
  int* d_blks = dalloc<int>(h_blks.size());
  CUDA_CHECK(cudaMemcpy(d_blks, h_blks.data(), h_blks.size() * 4, cudaMemcpyHostToDevice));
  attn::index_dense_blocks(d_iq, d_wp, d_pos, d_tab, R, 2, ik, d_blks, nblk, d_keys, kstride,
                           attn::IndexSel{kmax, d_pos_wide, nullptr, kmax}, d_sc, false, 0);
  for (int r = 0; r < R; ++r) {
    attn::index_dense_blocks(d_iq + (size_t)r * attn::kIdxHeads * attn::kIdxDim, d_wp + (size_t)r * attn::kIdxHeads,
                             d_pos + r, d_tab, 1, 2, ik, d_blks + (size_t)r * nblk, nblk, d_keys, kstride,
                             attn::IndexSel{kmax, d_pos_ref + (size_t)r * kmax, nullptr, kmax}, d_sc, false, 0);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(hw.data(), d_pos_wide, hw.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hr.data(), d_pos_ref, hr.size() * 4, cudaMemcpyDeviceToHost));
  int bmismatches = 0;
  for (size_t i = 0; i < hw.size(); ++i)
    if (hw[i] != hr[i]) ++bmismatches;

  cudaFree(d_tab); cudaFree(d_iq); cudaFree(d_wp); cudaFree(d_pos); cudaFree(d_ik); cudaFree(d_isc);
  cudaFree(d_keys); cudaFree(d_bkeys); cudaFree(d_sc); cudaFree(d_pos_wide); cudaFree(d_pos_ref); cudaFree(d_blks);

  if (mismatches > 0 || bmismatches > 0) {
    std::fprintf(stderr, "FAIL indexer_wide: dense_mismatches=%d blocks_mismatches=%d\n", mismatches, bmismatches);
    return 1;
  }
  std::printf("[PASS] indexer_wide (512-thr SMEM + overflow + blocks): 0/%zu dense diff, 0/%zu blocks diff\n",
              hw.size(), hw.size());
  return 0;
}

int test_rmsnorm_cert_and_woa_fp8() {
  constexpr int M = 32, D = 5120;
  uint64_t rng = 0x33445566778899AAull;
  std::vector<uint16_t> h_x((size_t)M * D), h_w(D);
  for (auto& v : h_x) v = f2bf_host(randf(rng, 2.0f));
  for (auto& v : h_w) v = f2bf_host(1.0f + randf(rng, 0.25f));

  __nv_bfloat16* d_x = dalloc<__nv_bfloat16>((size_t)M * D);
  __nv_bfloat16* d_w = dalloc<__nv_bfloat16>(D);
  __nv_bfloat16* d_y1 = dalloc<__nv_bfloat16>((size_t)M * D);
  __nv_bfloat16* d_y2 = dalloc<__nv_bfloat16>((size_t)M * D);
  uint8_t* d_q1 = dalloc<uint8_t>((size_t)M * D);
  uint8_t* d_s1 = dalloc<uint8_t>((size_t)M * (D / 32));
  uint8_t* d_q2 = dalloc<uint8_t>((size_t)M * D);
  uint8_t* d_s2 = dalloc<uint8_t>((size_t)M * (D / 32));
  float* d_xn = dalloc<float>(M);
  float* d_xd = dalloc<float>(M);

  CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));

  dsk::rmsnorm(d_x, d_w, M, D, 1e-6f, d_y1, d_q1, d_s1, 0, 320);
  dsk::rmsnorm_5120_cert_fp8(d_x, d_w, M, 1e-6f, 1.0f, d_y2, d_q2, d_s2, d_xn, d_xd, 0);
  // Also test null-y rmsnorm (dead BF16 y skip on 32/40 layers!)
  dsk::rmsnorm(d_x, d_w, M, D, 1e-6f, nullptr, d_q1, d_s1, 0, 320);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint16_t> hy1((size_t)M * D), hy2((size_t)M * D);
  std::vector<uint8_t> hq1((size_t)M * D), hq2((size_t)M * D), hs1((size_t)M * (D / 32)), hs2((size_t)M * (D / 32));
  std::vector<float> hxn(M), hxd(M);
  CUDA_CHECK(cudaMemcpy(hy1.data(), d_y1, hy1.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hy2.data(), d_y2, hy2.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hq1.data(), d_q1, hq1.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hq2.data(), d_q2, hq2.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hs1.data(), d_s1, hs1.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hs2.data(), d_s2, hs2.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hxn.data(), d_xn, M * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hxd.data(), d_xd, M * 4, cudaMemcpyDeviceToHost));

  int y_diff = 0, q_diff = 0, s_diff = 0, bound_fail = 0;
  for (size_t i = 0; i < hy1.size(); ++i) if (hy1[i] != hy2[i]) ++y_diff;
  for (size_t i = 0; i < hq1.size(); ++i) if (hq1[i] != hq2[i]) ++q_diff;
  for (size_t i = 0; i < hs1.size(); ++i) if (hs1[i] != hs2[i]) ++s_diff;
  for (int r = 0; r < M; ++r) {
    double n2 = 0.0, d2 = 0.0;
    for (int c = 0; c < D; ++c) {
      double yv = bf2f_host(hy2[(size_t)r * D + c]);
      double qv = (double)e4m3_host(hq2[(size_t)r * D + c]) * (double)ue8m0_host(hs2[(size_t)r * (D / 32) + c / 32]);
      n2 += yv * yv;
      d2 += (yv - qv) * (yv - qv);
    }
    if ((double)hxn[r] < std::sqrt(n2) || (double)hxd[r] < std::sqrt(d2)) ++bound_fail;
  }

  cudaFree(d_x); cudaFree(d_w); cudaFree(d_y1); cudaFree(d_y2);
  cudaFree(d_q1); cudaFree(d_s1); cudaFree(d_q2); cudaFree(d_s2);
  cudaFree(d_xn); cudaFree(d_xd);

  if (y_diff || q_diff || s_diff || bound_fail) {
    std::fprintf(stderr, "FAIL rmsnorm_5120_cert_fp8: y=%d q=%d s=%d bound_fail=%d\n", y_diff, q_diff, s_diff, bound_fail);
    return 1;
  }
  std::printf("[PASS] rmsnorm_5120_cert_fp8 + null-y rmsnorm: 0-bit diff (yb/q/qs) & %d/%d Cauchy-Schwarz bounds exact\n",
              M, M);

  // Test Pure-FP8 gemm_woa_fp8_p vs gemm_woa_p (M=32, N=2048, K=4096, group_rows=1024 -> 2 groups)
  constexpr int WN = 2048, WK = 4096, WG = 1024;
  constexpr int NGRP = WN / WG;
  std::vector<uint16_t> ho((size_t)M * NGRP * WK);
  for (auto& v : ho) v = f2bf_host(randf(rng, 0.5f));
  std::vector<uint8_t> hW((size_t)WN * WK), hS((size_t)(WN / 32) * (WK / 32));
  for (auto& v : hW) v = (uint8_t)(xorshift64(rng) & 0x7Eu);
  for (auto& v : hS) v = (uint8_t)(124 + (xorshift64(rng) % 4));

  __nv_bfloat16* d_o = dalloc<__nv_bfloat16>(ho.size());
  uint8_t* d_W = dalloc<uint8_t>(hW.size());
  uint8_t* d_S = dalloc<uint8_t>(hS.size());
  uint8_t* d_o8q = dalloc<uint8_t>(ho.size());
  uint8_t* d_o8s = dalloc<uint8_t>(ho.size() / 32);
  uint8_t* d_qa = dalloc<uint8_t>((size_t)M * WN);
  uint8_t* d_sa = dalloc<uint8_t>((size_t)M * (WN / 32));
  uint8_t* d_qb = dalloc<uint8_t>((size_t)M * WN);
  uint8_t* d_sb = dalloc<uint8_t>((size_t)M * (WN / 32));

  CUDA_CHECK(cudaMemcpy(d_o, ho.data(), ho.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_W, hW.data(), hW.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_S, hS.data(), hS.size(), cudaMemcpyHostToDevice));

  dsk::act_quant(d_o, M, NGRP * WK, d_o8q, d_o8s, 0);
  dsk::gemm_woa_p(d_o, M, d_W, d_S, WN, WK, WG, nullptr, d_qa, d_sa, 0);
  dsk::gemm_woa_fp8_p(d_o8q, d_o8s, M, d_W, d_S, WN, WK, WG, d_qb, d_sb, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint8_t> hqa((size_t)M * WN), hsa((size_t)M * (WN / 32));
  std::vector<uint8_t> hqb((size_t)M * WN), hsb((size_t)M * (WN / 32));
  CUDA_CHECK(cudaMemcpy(hqa.data(), d_qa, hqa.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hsa.data(), d_sa, hsa.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hqb.data(), d_qb, hqb.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hsb.data(), d_sb, hsb.size(), cudaMemcpyDeviceToHost));

  double sum_sq_err = 0.0, sum_sq_ref = 0.0;
  for (int r = 0; r < M; ++r) {
    for (int c = 0; c < WN; ++c) {
      double va = (double)e4m3_host(hqa[(size_t)r * WN + c]) * (double)ue8m0_host(hsa[(size_t)r * (WN / 32) + c / 32]);
      double vb = (double)e4m3_host(hqb[(size_t)r * WN + c]) * (double)ue8m0_host(hsb[(size_t)r * (WN / 32) + c / 32]);
      sum_sq_err += (va - vb) * (va - vb);
      sum_sq_ref += va * va;
    }
  }
  const double rel_l2 = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-30));

  cudaFree(d_o); cudaFree(d_W); cudaFree(d_S); cudaFree(d_o8q); cudaFree(d_o8s);
  cudaFree(d_qa); cudaFree(d_sa); cudaFree(d_qb); cudaFree(d_sb);

  if (!std::isfinite(rel_l2) || rel_l2 > 0.08) {
    std::fprintf(stderr, "FAIL gemm_woa_fp8_p vs gemm_woa_p: rel_l2=%g\n", rel_l2);
    return 1;
  }
  std::printf("[PASS] gemm_woa_fp8_p vs gemm_woa_p (M=%d, N=%d, K=%d, grp=%d): rel_l2=%.5f\n",
              M, WN, WK, WG, rel_l2);
  return 0;
}

}  // namespace

int main() {
  int rc = 0;
  rc |= test_sparse_attn_wide();
  rc |= test_indexer_wide();
  rc |= test_rmsnorm_cert_and_woa_fp8();
  if (rc == 0) std::printf("ALL PHASE 2B INVARIANTS PASSED\n");
  return rc;
}
