// Phase 3B Prefill Super-Engine offline GPU verification test (<220 MiB peak GPU allocation):
//   Suite 0a: hc_boundary_v5_kernel (rows=64) + hc_boundary_ef_kernel (rows=2050) under DSGB10_PF_HC_V2=6,
//             discard_sub=1, discard_res=1 vs 0 -> 0-ULP bit-exact.
//   Suite 0b: DSGB10_PF_IDX_V2=3 cuts at 1M-scale (max_n=524288, nblk=1024 > 256, ratio=2, rows=128, kmax=512;
//             both normal batch=32 and tight batch=4 exercising target_cap=6656) vs exact index_score_p + index_topk -> 0 diffs.
//   Suite 1a: sparse_attn_p64<false> vs 4x sparse_attn_p (kmax=0 & kmax=512) -> nan=0, rel_l2 < 1e-3.
//   Suite 1b: sparse_attn_p64<true> vs dsk::act_quant(out_bf16) -> 0 byte diffs on out_q & out_s.
//   Suite 1c: gemm_woa_fp8_pq_p vs gemm_woa_fp8_p (M=384 128x256 tile & M=128 128x128 tile) -> 0 byte diffs on q & qs.
//   Suite 2:  Native-L3 PF_TMA W1/W3 (k_moe_up_96x192, TMA=0/1, hq_perm=false/true, CS=false/true) vs k_moe_up_p -> 0 byte diffs on hq & hs.
//   Suite 3a: k_moe_down_p24a (DMR=false, TMA=1, PERM_A=1, W2_L2REUSE=1, CS=false/true) vs k_moe_down_p + k_moe_combine -> 0 FP32 bit diffs.
//   Suite 3b: moe_down_p24a_dmr (default off check + LEAN_MEM=1 + W2_DMR=1 + TMA=1 + W2_L2REUSE=1, CS=false/true, rank=2,
//             single-box comm::Ring kLoopProxy cap=4 MiB) vs canonical down+combine+reduce_scatter_rows_f32+f32_to_bf16 -> 0 BF16 bit diffs.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>

#include "attn/attn.h"
#include "comm/collectives.h"
#include "comm/ring.h"
#include "common/check.h"
#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"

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

template <typename T>
T* dalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
  return p;
}

// ---- Suite 0a: hc_boundary_v5_kernel & hc_boundary_ef_kernel L2 discard parity -------------------
int test_mhc_v6_discard_case(const char* name, int rows) {
  constexpr int kDim = 5120, kHc = 4, kHcDim = kHc * kDim;
  uint64_t rng = 0x778899AABBCCDDEEull ^ (uint64_t)rows;

  std::vector<uint16_t> h_sub((size_t)rows * kDim);
  std::vector<uint16_t> h_res((size_t)rows * kHcDim);
  std::vector<uint16_t> h_nw(kDim);
  std::vector<float> h_pre((size_t)rows * kHc), h_post((size_t)rows * kHc), h_comb((size_t)rows * kHc * kHc);
  std::vector<float> h_fn((size_t)24 * kHcDim), h_sc(3), h_bs(24);
  for (auto& v : h_sub) v = f2bf_host(randf(rng, 0.5f));
  for (auto& v : h_res) v = f2bf_host(randf(rng, 0.5f));
  for (auto& v : h_nw) v = f2bf_host(1.0f + randf(rng, 0.2f));
  for (auto& v : h_pre) v = 0.25f + randf(rng, 0.1f);
  for (auto& v : h_post) v = 0.25f + randf(rng, 0.1f);
  for (auto& v : h_comb) v = 0.25f + randf(rng, 0.05f);
  for (auto& v : h_fn) v = randf(rng, 0.02f);
  for (auto& v : h_sc) v = 0.5f;
  for (auto& v : h_bs) v = randf(rng, 0.1f);

  // Single set of device buffers reused across discard=0 and discard=1 to stay <215 MiB @ rows=2050.
  uint16_t* d_sub = dalloc<uint16_t>(h_sub.size());
  uint16_t* d_res = dalloc<uint16_t>(h_res.size());
  uint16_t* d_nw = dalloc<uint16_t>(kDim);
  float* d_pre = dalloc<float>(h_pre.size());
  float* d_post = dalloc<float>(h_post.size());
  float* d_comb = dalloc<float>(h_comb.size());
  float* d_fn = dalloc<float>(h_fn.size());
  uint32_t* d_fnp = reinterpret_cast<uint32_t*>(dalloc<uint8_t>(dsk::hc_fn_parts_bytes()));
  float* d_sc = dalloc<float>(3);
  float* d_bs = dalloc<float>(24);
  uint16_t* d_y = dalloc<uint16_t>(h_res.size());
  uint16_t* d_x = dalloc<uint16_t>(h_sub.size());
  uint8_t* d_xq = dalloc<uint8_t>((size_t)rows * kDim);
  uint8_t* d_xs = dalloc<uint8_t>((size_t)rows * (kDim / 32));
  float* d_po = dalloc<float>(h_pre.size());
  float* d_pso = dalloc<float>(h_post.size());
  float* d_cbo = dalloc<float>(h_comb.size());

  CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), kDim * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pre, h_pre.data(), h_pre.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_post, h_post.data(), h_post.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_comb, h_comb.data(), h_comb.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_fn, h_fn.data(), h_fn.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), 12, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bs, h_bs.data(), 96, cudaMemcpyHostToDevice));
  dsk::hc_fn_parts(d_fn, d_fnp, 0);
  CUDA_CHECK(cudaFree(d_fn));  // free temp fn right away

  dsk::HcBoundary b{};
  b.sub = d_sub;
  b.res = d_res;
  b.pre = d_pre;
  b.post = d_post;
  b.comb = d_comb;
  b.fn_parts = d_fnp;
  b.scale = d_sc;
  b.base = d_bs;
  b.norm_w = d_nw;
  b.y = d_y;
  b.x_out = d_x;
  b.xq = d_xq;
  b.xs = d_xs;
  b.pre_out = d_po;
  b.post_out = d_pso;
  b.comb_out = d_cbo;
  b.write_x_out = true;

  // Run 0: discard = false
  CUDA_CHECK(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_res, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice));
  b.discard_sub = false;
  b.discard_res = false;
  dsk::hc_boundary_p(b, rows, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint16_t> y0(h_res.size()), x0(h_sub.size());
  std::vector<uint8_t> xq0((size_t)rows * kDim), xs0((size_t)rows * (kDim / 32));
  std::vector<float> po0(h_pre.size()), pso0(h_post.size()), cbo0(h_comb.size());
  CUDA_CHECK(cudaMemcpy(y0.data(), d_y, y0.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(x0.data(), d_x, x0.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(xq0.data(), d_xq, xq0.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(xs0.data(), d_xs, xs0.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(po0.data(), d_po, po0.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(pso0.data(), d_pso, pso0.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(cbo0.data(), d_cbo, cbo0.size() * 4, cudaMemcpyDeviceToHost));

  // Run 1: reload clean sub/res, zero outputs, run with discard_sub=true, discard_res=true
  CUDA_CHECK(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_res, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_y, 0, y0.size() * 2));
  CUDA_CHECK(cudaMemset(d_x, 0, x0.size() * 2));
  CUDA_CHECK(cudaMemset(d_xq, 0, xq0.size()));
  CUDA_CHECK(cudaMemset(d_xs, 0, xs0.size()));
  CUDA_CHECK(cudaMemset(d_po, 0, po0.size() * 4));
  CUDA_CHECK(cudaMemset(d_pso, 0, pso0.size() * 4));
  CUDA_CHECK(cudaMemset(d_cbo, 0, cbo0.size() * 4));
  b.discard_sub = true;
  b.discard_res = true;
  dsk::hc_boundary_p(b, rows, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint16_t> y1(h_res.size()), x1(h_sub.size());
  std::vector<uint8_t> xq1((size_t)rows * kDim), xs1((size_t)rows * (kDim / 32));
  std::vector<float> po1(h_pre.size()), pso1(h_post.size()), cbo1(h_comb.size());
  CUDA_CHECK(cudaMemcpy(y1.data(), d_y, y1.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(x1.data(), d_x, x1.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(xq1.data(), d_xq, xq1.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(xs1.data(), d_xs, xs1.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(po1.data(), d_po, po1.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(pso1.data(), d_pso, pso1.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(cbo1.data(), d_cbo, cbo1.size() * 4, cudaMemcpyDeviceToHost));

  size_t diffs = 0;
  for (size_t i = 0; i < y0.size(); ++i) diffs += (y0[i] != y1[i]);
  for (size_t i = 0; i < x0.size(); ++i) diffs += (x0[i] != x1[i]);
  for (size_t i = 0; i < xq0.size(); ++i) diffs += (xq0[i] != xq1[i]);
  for (size_t i = 0; i < xs0.size(); ++i) diffs += (xs0[i] != xs1[i]);
  for (size_t i = 0; i < po0.size(); ++i) diffs += (std::memcmp(&po0[i], &po1[i], 4) != 0);
  for (size_t i = 0; i < pso0.size(); ++i) diffs += (std::memcmp(&pso0[i], &pso1[i], 4) != 0);
  for (size_t i = 0; i < cbo0.size(); ++i) diffs += (std::memcmp(&cbo0[i], &cbo1[i], 4) != 0);

  cudaFree(d_sub);
  cudaFree(d_res);
  cudaFree(d_nw);
  cudaFree(d_pre);
  cudaFree(d_post);
  cudaFree(d_comb);
  cudaFree(d_fnp);
  cudaFree(d_sc);
  cudaFree(d_bs);
  cudaFree(d_y);
  cudaFree(d_x);
  cudaFree(d_xq);
  cudaFree(d_xs);
  cudaFree(d_po);
  cudaFree(d_pso);
  cudaFree(d_cbo);

  if (diffs != 0) {
    std::printf("[FAIL] Suite 0a %s (rows=%d): %zu bit diffs!\n", name, rows, diffs);
    return 1;
  }
  std::printf("[PASS] Suite 0a %s (rows=%d, DSGB10_PF_HC_V2=6, discard=1 vs 0): 0 bit diffs\n", name, rows);
  return 0;
}

// ---- Suite 0b: DSGB10_PF_IDX_V2=3 cuts at 1M-scale (nblk > 256) ---------------------------------
int test_idx_v3_1m() {
  constexpr int max_n = 524288;  // 1M tokens at ratio=2 -> nblk = 524288 / 512 = 1024 > 256 -> cuts {8, 48, 240, 1024}
  constexpr int ratio = 2;
  constexpr int rows = 128;
  constexpr int kmax = 512;
  constexpr int batch_ref = 32;  // keys = 32 * 524288 * 2 = 32 MiB (total GPU mem ~70 MiB!)
  uint64_t rng = 0x55AA123400001024ull;

  std::vector<uint8_t> h_ik((size_t)max_n * 64), h_isc((size_t)max_n * 4);
  for (size_t i = 0; i < h_ik.size(); ++i) h_ik[i] = (uint8_t)(xorshift64(rng) & 0xFFu);
  for (size_t i = 0; i < h_isc.size(); ++i) h_isc[i] = (uint8_t)(124 + (xorshift64(rng) % 5));

  std::vector<uint8_t> h_qq((size_t)rows * attn::kIdxHeads * 64);
  std::vector<uint32_t> h_qsc((size_t)rows * attn::kIdxHeads, 0x7f7f7f7fu);
  std::vector<float> h_qw((size_t)rows * attn::kIdxHeads);
  for (size_t i = 0; i < h_qq.size(); ++i) h_qq[i] = (uint8_t)(xorshift64(rng) & 0xFFu);
  for (size_t i = 0; i < h_qw.size(); ++i) h_qw[i] = randf(rng, 0.5f) + 0.1f;

  std::vector<int> h_pos(rows);
  for (int r = 0; r < rows; ++r) h_pos[r] = (max_n - (rows - 1 - r)) * ratio - 1;

  uint8_t* d_qq = dalloc<uint8_t>(h_qq.size());
  uint32_t* d_qsc = dalloc<uint32_t>(h_qsc.size());
  float* d_qw = dalloc<float>(h_qw.size());
  int* d_pos = dalloc<int>(rows);
  uint8_t* d_ik = dalloc<uint8_t>(h_ik.size());
  uint8_t* d_isc = dalloc<uint8_t>(h_isc.size());
  uint16_t* d_keys = dalloc<uint16_t>((size_t)batch_ref * max_n);
  int* d_pos_ref = dalloc<int>((size_t)rows * kmax);
  uint16_t* d_key_ref = dalloc<uint16_t>((size_t)rows * kmax);
  int* d_pos_v3 = dalloc<int>((size_t)rows * kmax);
  uint16_t* d_key_v3 = dalloc<uint16_t>((size_t)rows * kmax);

  CUDA_CHECK(cudaMemcpy(d_qq, h_qq.data(), h_qq.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_qsc, h_qsc.data(), h_qsc.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), rows * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ik, h_ik.data(), h_ik.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_isc, h_isc.data(), h_isc.size(), cudaMemcpyHostToDevice));

  const attn::IndexQ iq{d_qq, d_qsc, d_qw};
  const attn::IndexKeys ik{d_ik, d_isc, max_n, nullptr, 0, 0};

  // Exact brute-force reference via index_score_p + attn::index_topk
  const attn::IndexScan scan{};
  for (int r0 = 0; r0 < rows; r0 += batch_ref) {
    const int nr = std::min(batch_ref, rows - r0);
    const attn::IndexQ qb{d_qq + (size_t)r0 * attn::kIdxHeads * 64, d_qsc + (size_t)r0 * attn::kIdxHeads,
                          d_qw + (size_t)r0 * attn::kIdxHeads};
    dsk::index_score_p(qb, d_pos + r0, nr, ratio, ik, max_n, d_keys, max_n, nullptr, 0, 0);
    attn::index_topk(d_keys, max_n, d_pos + r0, nr, ratio, scan, max_n, false, kmax, d_pos_ref + (size_t)r0 * kmax,
                     d_key_ref + (size_t)r0 * kmax, kmax, 0);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  // V2=3 + DeepSelect=2 at 1M-scale (batch=32 normal + batch=4 tight cap exercising target_cap=6656)
  setenv("DSGB10_PF_IDX_PRUNE", "0", 1);
  setenv("DSGB10_PF_DEEPSELECT", "2", 1);
  setenv("DSGB10_PF_IDX_V2", "3", 1);

  std::vector<int> hr((size_t)rows * kmax), hv((size_t)rows * kmax);
  std::vector<uint16_t> kr((size_t)rows * kmax), kv((size_t)rows * kmax);
  CUDA_CHECK(cudaMemcpy(hr.data(), d_pos_ref, hr.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(kr.data(), d_key_ref, kr.size() * 2, cudaMemcpyDeviceToHost));

  int fail = 0;
  for (int b_arg : {32, 4}) {
    CUDA_CHECK(cudaMemset(d_pos_v3, 0, hr.size() * 4));
    CUDA_CHECK(cudaMemset(d_key_v3, 0, kr.size() * 2));
    dsk::index_topk_p(iq, d_pos, rows, ratio, ik, max_n, b_arg, d_keys, max_n, kmax, d_pos_v3, d_key_v3,
                      nullptr, 0, nullptr, nullptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hv.data(), d_pos_v3, hv.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(kv.data(), d_key_v3, kv.size() * 2, cudaMemcpyDeviceToHost));
    int pd = 0, kd = 0;
    for (size_t i = 0; i < hr.size(); ++i) {
      if (hr[i] != hv[i]) ++pd;
      if (kr[i] != kv[i]) ++kd;
    }
    if (pd != 0 || kd != 0) {
      std::printf("[FAIL] Suite 0b idx V2=3 1M-scale (max_n=%d, nblk=1024, batch=%d): pos_diff=%d key_diff=%d\n",
                  max_n, b_arg, pd, kd);
      fail = 1;
    } else {
      std::printf("[PASS] Suite 0b idx V2=3 1M-scale (max_n=%d, nblk=1024, batch=%d): 0/%zu pos/key diffs\n",
                  max_n, b_arg, hr.size());
    }
  }

  cudaFree(d_qq);
  cudaFree(d_qsc);
  cudaFree(d_qw);
  cudaFree(d_pos);
  cudaFree(d_ik);
  cudaFree(d_isc);
  cudaFree(d_keys);
  cudaFree(d_pos_ref);
  cudaFree(d_key_ref);
  cudaFree(d_pos_v3);
  cudaFree(d_key_v3);
  return fail;
}

// ---- Suite 1a/1b: sparse_attn_p64 (BF16 & fused FP8) --------------------------------------------
int test_sparse_attn_p64_case(int kmax) {
  constexpr int rows = 96;
  constexpr int kGroups = 4, kHeads = 16, kHead = 512, kQ = kHeads * kHead;
  constexpr int ncomp = 2048;
  constexpr int base = 500;
  constexpr int win_rows = 127 + rows + 16;  // linear window covers [base, base + win_rows)
  const size_t grp_stride = (size_t)rows * kQ;
  uint64_t rng = 0x1122334455667788ull ^ (uint64_t)kmax;

  std::vector<float2> h_tab(4096 * 32);
  for (size_t i = 0; i < h_tab.size(); ++i) {
    float ang = (float)(i % 32) * 0.01f * (float)(i / 32);
    h_tab[i] = make_float2(std::cos(ang), std::sin(ang));
  }
  std::vector<uint16_t> h_q((size_t)kGroups * grp_stride);
  for (auto& v : h_q) v = f2bf_host(randf(rng, 0.5f));
  std::vector<int> h_pos(rows);
  for (int r = 0; r < rows; ++r) h_pos[r] = base + 127 + r;
  std::vector<uint8_t> h_wkv((size_t)win_rows * kHead);
  std::vector<uint8_t> h_wsc((size_t)win_rows * (kHead / 32));
  for (auto& v : h_wkv) v = (uint8_t)(xorshift64(rng) & 0x7Eu);
  for (auto& v : h_wsc) v = (uint8_t)(124 + (xorshift64(rng) % 5));
  std::vector<uint8_t> h_ckv((size_t)ncomp * (kHead / 2));
  std::vector<uint8_t> h_csc((size_t)ncomp * (kHead / 16));
  for (auto& v : h_ckv) v = (uint8_t)(xorshift64(rng) & 0xFFu);
  for (auto& v : h_csc) v = (uint8_t)(0x38 + (xorshift64(rng) & 0x07u));
  std::vector<int> h_tk((size_t)rows * std::max(kmax, 1));
  if (kmax > 0) {
    for (int r = 0; r < rows; ++r)
      for (int k = 0; k < kmax; ++k) h_tk[(size_t)r * kmax + k] = (k < 480) ? (k * 3 + (r & 1)) % ncomp : -1;
  }
  std::vector<float> h_sink64(kGroups * kHeads);
  for (auto& v : h_sink64) v = randf(rng, 1.0f);

  float2* d_tab = dalloc<float2>(h_tab.size());
  uint16_t* d_q = dalloc<uint16_t>(h_q.size());
  int* d_pos = dalloc<int>(rows);
  uint8_t* d_wkv = dalloc<uint8_t>(h_wkv.size());
  uint8_t* d_wsc = dalloc<uint8_t>(h_wsc.size());
  uint8_t* d_ckv = dalloc<uint8_t>(h_ckv.size());
  uint8_t* d_csc = dalloc<uint8_t>(h_csc.size());
  int* d_tk = kmax > 0 ? dalloc<int>(h_tk.size()) : nullptr;
  float* d_sink = dalloc<float>(h_sink64.size());
  uint16_t* d_o_ref = dalloc<uint16_t>(h_q.size());
  uint16_t* d_o_p64 = dalloc<uint16_t>(h_q.size());
  uint8_t* d_oq_p64 = dalloc<uint8_t>(h_q.size());
  uint8_t* d_os_p64 = dalloc<uint8_t>(h_q.size() / 32);
  uint8_t* d_oq_ref = dalloc<uint8_t>(h_q.size());
  uint8_t* d_os_ref = dalloc<uint8_t>(h_q.size() / 32);

  CUDA_CHECK(cudaMemcpy(d_tab, h_tab.data(), h_tab.size() * sizeof(float2), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), rows * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wkv, h_wkv.data(), h_wkv.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wsc, h_wsc.data(), h_wsc.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ckv, h_ckv.data(), h_ckv.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_csc, h_csc.data(), h_csc.size(), cudaMemcpyHostToDevice));
  if (d_tk) CUDA_CHECK(cudaMemcpy(d_tk, h_tk.data(), h_tk.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sink, h_sink64.data(), h_sink64.size() * 4, cudaMemcpyHostToDevice));

  const attn::Window win{d_wkv, d_wsc, -1, base};
  const attn::Compressed ckv{kmax > 0 ? d_ckv : nullptr, kmax > 0 ? d_csc : nullptr, kmax > 0 ? ncomp : 0};

  // Reference: 4x sparse_attn_p
  for (int g = 0; g < kGroups; ++g) {
    dsk::sparse_attn_p(d_q + (size_t)g * grp_stride, d_pos, rows, d_tab, win, ckv, d_tk, kmax,
                       d_sink + g * kHeads, d_o_ref + (size_t)g * grp_stride, 0, 0);
  }
  // Candidate 1a: sparse_attn_p64<false> (BF16)
  dsk::sparse_attn_p64(d_q, grp_stride, d_pos, rows, d_tab, win, ckv, d_tk, kmax, d_sink, d_o_p64, 0, 0);
  // Candidate 1b: sparse_attn_p64<true> (fused FP8) vs act_quant(d_o_p64)
  dsk::sparse_attn_p64(d_q, grp_stride, d_pos, rows, d_tab, win, ckv, d_tk, kmax, d_sink, d_o_p64, 0, 0, d_oq_p64, d_os_p64);
  for (int g = 0; g < kGroups; ++g) {
    dsk::act_quant(reinterpret_cast<const __nv_bfloat16*>(d_o_p64 + (size_t)g * grp_stride), rows, kQ,
                   d_oq_ref + (size_t)g * grp_stride, d_os_ref + (size_t)g * (grp_stride / 32), 0);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint16_t> ho_ref(h_q.size()), ho_p64(h_q.size());
  std::vector<uint8_t> hq_p64(h_q.size()), hs_p64(h_q.size() / 32);
  std::vector<uint8_t> hq_ref(h_q.size()), hs_ref(h_q.size() / 32);
  CUDA_CHECK(cudaMemcpy(ho_ref.data(), d_o_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(ho_p64.data(), d_o_p64, ho_p64.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hq_p64.data(), d_oq_p64, hq_p64.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hs_p64.data(), d_os_p64, hs_p64.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hq_ref.data(), d_oq_ref, hq_ref.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hs_ref.data(), d_os_ref, hs_ref.size(), cudaMemcpyDeviceToHost));

  double err2 = 0.0, ref2 = 0.0;
  float max_diff = 0.f;
  int nan_cnt = 0;
  for (size_t i = 0; i < ho_ref.size(); ++i) {
    const float a = bf2f_host(ho_ref[i]), b = bf2f_host(ho_p64[i]);
    if (!std::isfinite(a) || !std::isfinite(b)) ++nan_cnt;
    const double d = (double)a - (double)b;
    err2 += d * d;
    ref2 += (double)a * (double)a;
    max_diff = std::max(max_diff, std::fabs(a - b));
  }
  const double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-30));

  size_t q_diffs = 0, s_diffs = 0;
  for (size_t i = 0; i < hq_p64.size(); ++i) q_diffs += (hq_p64[i] != hq_ref[i]);
  for (size_t i = 0; i < hs_p64.size(); ++i) s_diffs += (hs_p64[i] != hs_ref[i]);

  cudaFree(d_tab);
  cudaFree(d_q);
  cudaFree(d_pos);
  cudaFree(d_wkv);
  cudaFree(d_wsc);
  cudaFree(d_ckv);
  cudaFree(d_csc);
  if (d_tk) cudaFree(d_tk);
  cudaFree(d_sink);
  cudaFree(d_o_ref);
  cudaFree(d_o_p64);
  cudaFree(d_oq_p64);
  cudaFree(d_os_p64);
  cudaFree(d_oq_ref);
  cudaFree(d_os_ref);

  if (nan_cnt > 0 || rel_l2 >= 1e-3 || q_diffs != 0 || s_diffs != 0) {
    std::printf("[FAIL] Suite 1a/1b sparse_attn_p64 (kmax=%d): nan=%d rel_l2=%.6e max_diff=%.6f q_diff=%zu s_diff=%zu\n",
                kmax, nan_cnt, rel_l2, max_diff, q_diffs, s_diffs);
    return 1;
  }
  std::printf("[PASS] Suite 1a/1b sparse_attn_p64 (kmax=%d): nan=0 rel_l2=%.3e max_diff=%.5f, fused FP8 q/s diff=0/0\n",
              kmax, rel_l2, max_diff);
  return 0;
}

// ---- Suite 1c: gemm_woa_fp8_pq_p vs gemm_woa_fp8_p ----------------------------------------------
int test_woa_fp8_pq_case(int M) {
  constexpr int N = 2048, K = 4096, group_rows = 1024;
  constexpr int XCols = K * (N / group_rows);  // 8192
  uint64_t rng = 0x33445566778899AAull ^ (uint64_t)M;

  std::vector<uint8_t> h_xq((size_t)M * XCols), h_xs((size_t)M * (XCols / 32));
  std::vector<uint8_t> h_wraw((size_t)N * K), h_s((size_t)(N / 32) * (K / 32));
  for (auto& v : h_xq) v = (uint8_t)(xorshift64(rng) & 0x7Eu);
  for (auto& v : h_xs) v = (uint8_t)(124 + (xorshift64(rng) % 5));
  for (auto& v : h_wraw) v = (uint8_t)(xorshift64(rng) & 0x7Eu);
  for (auto& v : h_s) v = (uint8_t)(124 + (xorshift64(rng) % 5));

  uint8_t* d_xq = dalloc<uint8_t>(h_xq.size());
  uint8_t* d_xs = dalloc<uint8_t>(h_xs.size());
  uint8_t* d_wraw = dalloc<uint8_t>(h_wraw.size());
  uint8_t* d_w = dalloc<uint8_t>(h_wraw.size());
  uint8_t* d_s = dalloc<uint8_t>(h_s.size());
  uint8_t* d_q_ref = dalloc<uint8_t>((size_t)M * N);
  uint8_t* d_qs_ref = dalloc<uint8_t>((size_t)M * (N / 32));
  uint8_t* d_q_pq = dalloc<uint8_t>((size_t)M * N);
  uint8_t* d_qs_pq = dalloc<uint8_t>((size_t)M * (N / 32));

  CUDA_CHECK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wraw, h_wraw.data(), h_wraw.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_s, h_s.data(), h_s.size(), cudaMemcpyHostToDevice));
  dsk::tile_fp8(d_wraw, d_w, N, K, 0);
  CUDA_CHECK(cudaFree(d_wraw));

  dsk::gemm_woa_fp8_p(d_xq, d_xs, M, d_w, d_s, N, K, group_rows, d_q_ref, d_qs_ref, 0);
  dsk::gemm_woa_fp8_pq_p(d_xq, d_xs, M, d_w, d_s, N, K, group_rows, d_q_pq, d_qs_pq, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint8_t> qr((size_t)M * N), qp((size_t)M * N);
  std::vector<uint8_t> sr((size_t)M * (N / 32)), sp((size_t)M * (N / 32));
  CUDA_CHECK(cudaMemcpy(qr.data(), d_q_ref, qr.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(qp.data(), d_q_pq, qp.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(sr.data(), d_qs_ref, sr.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(sp.data(), d_qs_pq, sp.size(), cudaMemcpyDeviceToHost));

  size_t qd = 0, sd = 0;
  for (size_t i = 0; i < qr.size(); ++i) qd += (qr[i] != qp[i]);
  for (size_t i = 0; i < sr.size(); ++i) sd += (sr[i] != sp[i]);

  cudaFree(d_xq);
  cudaFree(d_xs);
  cudaFree(d_w);
  cudaFree(d_s);
  cudaFree(d_q_ref);
  cudaFree(d_qs_ref);
  cudaFree(d_q_pq);
  cudaFree(d_qs_pq);

  if (qd != 0 || sd != 0) {
    std::printf("[FAIL] Suite 1c gemm_woa_fp8_pq_p (M=%d): q_diff=%zu qs_diff=%zu\n", M, qd, sd);
    return 1;
  }
  std::printf("[PASS] Suite 1c gemm_woa_fp8_pq_p (M=%d, tile=%s): 0 byte diffs on q & qs\n", M,
              M >= 256 ? "128x256" : "128x128");
  return 0;
}

// Helper: generate E stacked tiled FP4 weights [E][N][K/2] + scales [E][N][K/32] + optional 1-bit scale code.
void make_fp4_experts(int E, int N, int K, uint64_t& rng, uint8_t*& d_wt, uint8_t*& d_st, uint32_t*& d_code,
                      uint32_t& base4) {
  const size_t w_e = (size_t)N * (K / 2);
  const size_t s_e = (size_t)N * (K / 32);
  d_wt = dalloc<uint8_t>((size_t)E * w_e);
  d_st = dalloc<uint8_t>((size_t)E * s_e);
  uint8_t* d_wraw = dalloc<uint8_t>(w_e);
  uint8_t* d_sraw = dalloc<uint8_t>(s_e);
  std::vector<uint8_t> h_w(w_e), h_s(s_e);
  for (int e = 0; e < E; ++e) {
    for (size_t i = 0; i < w_e; ++i) h_w[i] = (uint8_t)(xorshift64(rng) & 0xFFu);
    // Mix mostly {126, 127} with occasional outlier 125/128 so ScaleCode exercises BOTH coded & raw flags!
    for (size_t i = 0; i < s_e; ++i) {
      const uint64_t r = xorshift64(rng);
      h_s[i] = ((r & 63u) == 0u) ? (uint8_t)(125 + (r >> 8) % 4) : (uint8_t)(126 + (r & 1u));
    }
    CUDA_CHECK(cudaMemcpy(d_wraw, h_w.data(), w_e, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sraw, h_s.data(), s_e, cudaMemcpyHostToDevice));
    dsk::tile_fp4(d_wraw, d_sraw, d_wt + (size_t)e * w_e, d_st + (size_t)e * s_e, N, K, 0);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(d_wraw));
  CUDA_CHECK(cudaFree(d_sraw));

  const size_t cw = dsk::scale_code_words(E, N, K / 32);
  d_code = dalloc<uint32_t>(cw);
  int b = 0;
  dsk::scale_code(d_st, E, N, K / 32, d_code, &b, 0);
  base4 = (uint32_t)b * 0x01010101u;
}

void gen_routes(int M, int E, uint64_t& rng, std::vector<int>& idx, std::vector<float>& wts) {
  idx.resize((size_t)M * dsk::kTopK);
  wts.resize((size_t)M * dsk::kTopK);
  for (int r = 0; r < M; ++r) {
    // Pick kTopK distinct experts out of E, skewed slightly so experts have varying tile counts (including tail tiles).
    int perm[16];
    for (int e = 0; e < E; ++e) perm[e] = e;
    for (int k = 0; k < dsk::kTopK; ++k) {
      const int j = k + (int)(xorshift64(rng) % (uint64_t)(E - k));
      std::swap(perm[k], perm[j]);
      idx[(size_t)r * dsk::kTopK + k] = perm[k];
      wts[(size_t)r * dsk::kTopK + k] = 0.05f + 0.15f * (float)(k + 1) / (float)dsk::kTopK + randf(rng, 0.01f);
    }
  }
}

// ---- Suite 2: Native-L3 PF_TMA W1/W3 (k_moe_up_96x192) vs k_moe_up_p ----------------------------
int test_moe_up_96x192() {
  constexpr int M = 2048, E = 8, kDim = 5120, kInter = 576;
  constexpr size_t P = (size_t)M * dsk::kTopK;
  uint64_t rng = 0xCAFEBABE12345678ull;

  // Ensure moe_prefill_fuses(2048) == false and lean_mem == 0 (full workspace for ref, ~148 MiB)
  unsetenv("DSGB10_PF_LEAN_MEM");
  unsetenv("DSGB10_PF_UP96");
  unsetenv("DSGB10_PF_W2_DMR");
  dsk::PrefillTuning tune{};
  tune.down = 1;
  dsk::prefill_tuning(tune);

  uint8_t *d_w1 = nullptr, *d_s1 = nullptr, *d_w3 = nullptr, *d_s3 = nullptr;
  uint32_t *d_c1 = nullptr, *d_c3 = nullptr;
  uint32_t b1 = 0, b3 = 0;
  make_fp4_experts(E, kInter, kDim, rng, d_w1, d_s1, d_c1, b1);
  make_fp4_experts(E, kInter, kDim, rng, d_w3, d_s3, d_c3, b3);

  std::vector<uint8_t> h_xq((size_t)M * kDim), h_xs((size_t)M * (kDim / 32));
  for (auto& v : h_xq) v = (uint8_t)(xorshift64(rng) & 0x7Eu);
  for (auto& v : h_xs) v = (uint8_t)(124 + (xorshift64(rng) % 5));
  std::vector<int> h_idx;
  std::vector<float> h_wts;
  gen_routes(M, E, rng, h_idx, h_wts);

  uint8_t* d_xq = dalloc<uint8_t>(h_xq.size());
  uint8_t* d_xs = dalloc<uint8_t>(h_xs.size());
  int* d_idx = dalloc<int>(h_idx.size());
  float* d_wts = dalloc<float>(h_wts.size());
  void* d_ws = dalloc<uint8_t>(dsk::moe_prefill_workspace_bytes(M, E));

  CUDA_CHECK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

  uint8_t *ws_hq = nullptr, *ws_hs = nullptr;
  dsk::moe_prefill_ws_ptrs(d_ws, M, E, &ws_hq, &ws_hs, nullptr);

  // Reference: tu95 k_moe_up_p (phases 1 | 4, raw scales)
  dsk::MoeWeights w_nocs{};
  w_nocs.w1 = d_w1;
  w_nocs.s1 = d_s1;
  w_nocs.w3 = d_w3;
  w_nocs.s3 = d_s3;
  dsk::MoePCfg mc{};
  mc.phases = 1 | 4;
  mc.l2down = false;
  mc.decode_wide = false;
  dsk::moe_prefill(d_xq, d_xs, M, d_idx, d_wts, E, w_nocs, d_ws, nullptr, 0, mc);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint8_t> hq_ref(P * kInter), hs_ref(P * (kInter / 32));
  CUDA_CHECK(cudaMemcpy(hq_ref.data(), ws_hq, hq_ref.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hs_ref.data(), ws_hs, hs_ref.size(), cudaMemcpyDeviceToHost));

  dsk::MoeWeights w_cs = w_nocs;
  w_cs.c1 = {d_c1, b1};
  w_cs.c3 = {d_c3, b3};

  std::vector<uint8_t> hq_got(P * kInter), hs_got(P * (kInter / 32));
  int fail = 0;
  for (int cs = 0; cs <= 1; ++cs) {
    for (int tma = 0; tma <= 1; ++tma) {
      for (int perm = 0; perm <= 1; ++perm) {
        CUDA_CHECK(cudaMemset(ws_hq, 0, hq_got.size()));
        CUDA_CHECK(cudaMemset(ws_hs, 0, hs_got.size()));
        dsk::moe_up_96x192_test(d_xq, d_xs, M, E, cs ? w_cs : w_nocs, d_ws, 0, tma != 0, perm != 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hq_got.data(), ws_hq, hq_got.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hs_got.data(), ws_hs, hs_got.size(), cudaMemcpyDeviceToHost));

        size_t qd = 0, sd = 0;
        for (size_t i = 0; i < hs_ref.size(); ++i) sd += (hs_got[i] != hs_ref[i]);
        if (!perm) {
          for (size_t i = 0; i < hq_ref.size(); ++i) qd += (hq_got[i] != hq_ref[i]);
        } else {
          for (size_t p = 0; p < P; ++p) {
            for (int jb = 0; jb < kInter / 32; ++jb) {
              const size_t base = p * kInter + (size_t)jb * 32;
              for (int lane = 0; lane < 32; ++lane) {
                const int dst_lane = (((lane >> 3) | ((lane & 4) ? 4 : 0)) << 2) | (lane & 3);
                qd += (hq_got[base + dst_lane] != hq_ref[base + lane]);
              }
            }
          }
        }
        if (qd != 0 || sd != 0) {
          std::printf("[FAIL] Suite 2 k_moe_up_96x192 (TMA=%d, hq_perm=%d, CS=%d): hq_diff=%zu hs_diff=%zu\n",
                      tma, perm, cs, qd, sd);
          fail = 1;
        } else {
          std::printf("[PASS] Suite 2 k_moe_up_96x192 (TMA=%d, hq_perm=%d, CS=%d): 0 byte diffs on hq & hs\n",
                      tma, perm, cs);
        }
      }
    }
  }

  cudaFree(d_w1);
  cudaFree(d_s1);
  cudaFree(d_w3);
  cudaFree(d_s3);
  cudaFree(d_c1);
  cudaFree(d_c3);
  cudaFree(d_xq);
  cudaFree(d_xs);
  cudaFree(d_idx);
  cudaFree(d_wts);
  cudaFree(d_ws);
  return fail;
}

// ---- Suite 3a & 3b: k_moe_down_p24a (nodmr & DMR via single-box Ring) ----------------------------
int test_moe_down_p24a_and_dmr() {
  constexpr int M = 2048, Q = 512, E = 8, kDim = 5120, kInter = 576;
  constexpr size_t P = (size_t)M * dsk::kTopK;
  uint64_t rng = 0xDEADBEEF87654321ull;

  unsetenv("DSGB10_PF_LEAN_MEM");
  unsetenv("DSGB10_PF_W2_DMR");
  unsetenv("DSGB10_PF_TMA");
  dsk::PrefillTuning tune{};
  tune.down = 1;  // force moe_prefill_fuses(2048) == false
  dsk::prefill_tuning(tune);

  uint8_t *d_w2 = nullptr, *d_s2 = nullptr;
  uint32_t* d_c2 = nullptr;
  uint32_t b2 = 0;
  make_fp4_experts(E, kDim, kInter, rng, d_w2, d_s2, d_c2, b2);

  std::vector<int> h_idx;
  std::vector<float> h_wts;
  gen_routes(M, E, rng, h_idx, h_wts);

  // Synthetic valid FP8 hq, ue8m0 hs, BF16 shout (plus permuted hq for PERM_A=1!)
  std::vector<uint8_t> h_hq(P * kInter), h_hq_perm(P * kInter), h_hs(P * (kInter / 32));
  std::vector<uint16_t> h_shout((size_t)M * kDim);
  for (size_t i = 0; i < h_hq.size(); ++i) h_hq[i] = (uint8_t)(xorshift64(rng) & 0x7Eu);
  for (size_t i = 0; i < h_hs.size(); ++i) h_hs[i] = (uint8_t)(124 + (xorshift64(rng) % 5));
  for (size_t i = 0; i < h_shout.size(); ++i) h_shout[i] = f2bf_host(randf(rng, 0.25f));
  for (size_t p = 0; p < P; ++p) {
    for (int jb = 0; jb < kInter / 32; ++jb) {
      const size_t base = p * kInter + (size_t)jb * 32;
      for (int lane = 0; lane < 32; ++lane) {
        const int dst_lane = (((lane >> 3) | ((lane & 4) ? 4 : 0)) << 2) | (lane & 3);
        h_hq_perm[base + dst_lane] = h_hq[base + lane];
      }
    }
  }

  int* d_idx = dalloc<int>(h_idx.size());
  float* d_wts = dalloc<float>(h_wts.size());
  CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

  dsk::MoeWeights w_nocs{};
  w_nocs.w2 = d_w2;
  w_nocs.s2 = d_s2;
  dsk::MoeWeights w_cs = w_nocs;
  w_cs.c2 = {d_c2, b2};

  // --- Suite 3a: canonical k_moe_down_p + k_moe_combine vs k_moe_down_p24a (DMR=false) ---
  void* d_ws = dalloc<uint8_t>(dsk::moe_prefill_workspace_bytes(M, E));
  float* d_y = dalloc<float>((size_t)M * kDim);
  uint8_t *ws_hq = nullptr, *ws_hs = nullptr;
  __nv_bfloat16* ws_shout = nullptr;
  dsk::moe_prefill_ws_ptrs(d_ws, M, E, &ws_hq, &ws_hs, &ws_shout);

  // Phase 1 only (bucketing + scatter + k_moe_sortpos)
  dsk::MoePCfg mc{};
  mc.phases = 1;
  mc.l2down = false;
  mc.decode_wide = false;
  dsk::moe_prefill(nullptr, nullptr, M, d_idx, d_wts, E, w_nocs, d_ws, d_y, 0, mc);
  CUDA_CHECK(cudaMemcpy(ws_hq, h_hq.data(), h_hq.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ws_hs, h_hs.data(), h_hs.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ws_shout, h_shout.data(), h_shout.size() * 2, cudaMemcpyHostToDevice));

  // Canonical down + combine (phases 8 | 16)
  mc.phases = 8 | 16;
  dsk::moe_prefill(nullptr, nullptr, M, d_idx, d_wts, E, w_nocs, d_ws, d_y, 0, mc);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> h_y_ref((size_t)M * kDim), h_y_got((size_t)M * kDim);
  CUDA_CHECK(cudaMemcpy(h_y_ref.data(), d_y, h_y_ref.size() * 4, cudaMemcpyDeviceToHost));

  int fail = 0;
  struct NodmrCase {
    const char* label;
    bool tma, perm, l2reuse, cs;
  };
  const NodmrCase cases[] = {
      {"TMA=1 PERM_A=1 L2REUSE=1 CS=0", true, true, true, false},
      {"TMA=1 PERM_A=1 L2REUSE=1 CS=1", true, true, true, true},
      {"TMA=1 PERM_A=1 L2REUSE=0 CS=1", true, true, false, true},
      {"TMA=0 PERM_A=0 L2REUSE=0 CS=0", false, false, false, false},
  };
  for (const auto& c : cases) {
    CUDA_CHECK(cudaMemcpy(ws_hq, c.perm ? h_hq_perm.data() : h_hq.data(), h_hq.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_y, 0, h_y_got.size() * 4));
    dsk::moe_down_p24a_nodmr(d_ws, M, E, c.cs ? w_cs : w_nocs, d_y, 0, c.tma, c.perm, c.l2reuse, 1);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_y_got.data(), d_y, h_y_got.size() * 4, cudaMemcpyDeviceToHost));
    size_t bit_diffs = 0;
    for (size_t i = 0; i < h_y_ref.size(); ++i)
      bit_diffs += (std::memcmp(&h_y_ref[i], &h_y_got[i], 4) != 0);
    if (bit_diffs != 0) {
      std::printf("[FAIL] Suite 3a k_moe_down_p24a (%s): %zu/%zu FP32 bit diffs!\n", c.label, bit_diffs, h_y_ref.size());
      fail = 1;
    } else {
      std::printf("[PASS] Suite 3a k_moe_down_p24a (%s): 0/%zu FP32 bit diffs\n", c.label, h_y_ref.size());
    }
  }

  // Save deterministic Phase 1 metadata (cnt..perm_w, before hq) before freeing d_ws so Suite 3b uses the exact
  // same atomic scatter permutation (perm_tok/pos_of/pos_srt) as Suite 3a's h_y_ref!
  const size_t meta_bytes = (size_t)(ws_hq - static_cast<uint8_t*>(d_ws));
  std::vector<uint8_t> h_meta(meta_bytes);
  CUDA_CHECK(cudaMemcpy(h_meta.data(), d_ws, meta_bytes, cudaMemcpyDeviceToHost));

  // Free large full-dout workspace & d_y before creating comm::Ring so peak GPU mem stays <190 MiB!
  cudaFree(d_ws);
  cudaFree(d_y);

  // --- Suite 3b: moe_down_p24a_dmr via single-box comm::Ring(kLoopProxy, rank=2, cap=4 MiB) ---
  comm::Options ro{};
  ro.mode = comm::Options::kLoopProxy;
  ro.rank = 2;
  ro.cap = 4u << 20;  // 4 MiB per rank-slot -> 64 MiB total region (>= 2 MiB band_tx_bytes @ M=2048)
  ro.proxy_cpu = -1;
  comm::Ring ring(ro);
  const comm::DevChannel ch = ring.dev();

  // Check default-off policy: DSGB10_PF_W2_DMR unset -> must return false!
  if (dsk::moe_down_p24a_dmr_can(ch, M, Q)) {
    std::printf("[FAIL] Suite 3b default check: moe_down_p24a_dmr_can returned true when DSGB10_PF_W2_DMR unset!\n");
    fail = 1;
  } else {
    std::printf("[PASS] Suite 3b default check: moe_down_p24a_dmr_can == false when DSGB10_PF_W2_DMR=0\n");
  }

  // Enable LEAN_MEM=1 + W2_DMR=1 + TMA=1 + W2_L2REUSE=1 (verifies Upgrade 4 lean 32 MiB dout_cap_bytes!)
  setenv("DSGB10_PF_LEAN_MEM", "1", 1);
  setenv("DSGB10_PF_W2_DMR", "1", 1);
  setenv("DSGB10_PF_TMA", "1", 1);
  setenv("DSGB10_PF_W2_L2REUSE", "1", 1);

  const size_t lean_ws_bytes = dsk::moe_prefill_workspace_bytes(M, E);
  if (!dsk::moe_down_p24a_dmr_can(ch, M, Q) || lean_ws_bytes > (68u << 20)) {
    std::printf("[FAIL] Suite 3b lean+DMR check: can=%d ws=%.2f MiB\n",
                (int)dsk::moe_down_p24a_dmr_can(ch, M, Q), lean_ws_bytes / 1048576.0);
    fail = 1;
  } else {
    std::printf("[PASS] Suite 3b lean+DMR check: can=1, lean_ws=%.2f MiB (<68 MiB)\n", lean_ws_bytes / 1048576.0);
  }

  // Fill non-zero distinct constant peer values in ch.src[slot][r] (r != rank) across all 4 slots.
  const float peer_val[4] = {0.125f, -0.0625f, 0.0f, 0.03125f};
  std::vector<float> fill_buf(ch.cap / 4);
  for (int r = 0; r < 4; ++r) {
    if (r == ch.rank) continue;
    std::fill(fill_buf.begin(), fill_buf.end(), peer_val[r]);
    for (int s = 0; s < comm::kSlots; ++s) {
      CUDA_CHECK(cudaMemcpy(ch.src[s][r], fill_buf.data(), ch.cap, cudaMemcpyHostToDevice));
    }
  }

  // Compute canonical reduce_scatter_rows_f32 + f32_to_bf16 reference on GPU from h_y_ref!
  float* d_y_ref = dalloc<float>((size_t)M * kDim);
  float* d_ysum = dalloc<float>((size_t)Q * kDim);
  CUDA_CHECK(cudaMemcpy(d_y_ref, h_y_ref.data(), h_y_ref.size() * 4, cudaMemcpyHostToDevice));
  comm::reduce_scatter_rows_f32(ch, d_y_ref, kDim, d_ysum, kDim, Q, kDim, 0, 8);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> h_ysum((size_t)Q * kDim);
  CUDA_CHECK(cudaMemcpy(h_ysum.data(), d_ysum, h_ysum.size() * 4, cudaMemcpyDeviceToHost));
  std::vector<uint16_t> h_sub_ref((size_t)Q * kDim);
  for (size_t i = 0; i < h_ysum.size(); ++i) h_sub_ref[i] = f2bf_host(h_ysum[i]);
  cudaFree(d_y_ref);
  cudaFree(d_ysum);

  // Allocate lean workspace + BF16 sub output + dedicated non-blocking streams st & cs (matching production!)
  void* d_ws_lean = dalloc<uint8_t>(lean_ws_bytes);
  __nv_bfloat16* d_sub = dalloc<__nv_bfloat16>((size_t)Q * kDim);
  cudaStream_t st = nullptr, cs = nullptr;
  int lo_prio = 0, hi_prio = 0;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio));
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithPriority(&cs, cudaStreamNonBlocking, hi_prio));

  dsk::moe_prefill_ws_ptrs(d_ws_lean, M, E, &ws_hq, &ws_hs, &ws_shout);
  CUDA_CHECK(cudaMemcpyAsync(d_ws_lean, h_meta.data(), meta_bytes, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(ws_hq, h_hq_perm.data(), h_hq_perm.size(), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(ws_hs, h_hs.data(), h_hs.size(), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(ws_shout, h_shout.data(), h_shout.size() * 2, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaStreamSynchronize(st));

  std::vector<uint16_t> h_sub_dmr((size_t)Q * kDim);
  for (int cs_mode = 0; cs_mode <= 1; ++cs_mode) {
    CUDA_CHECK(cudaMemsetAsync(d_sub, 0, h_sub_dmr.size() * 2, st));
    const bool ok = dsk::moe_down_p24a_dmr(ch, d_ws_lean, M, E, Q, cs_mode ? w_cs : w_nocs, d_sub, kDim, st, cs, 2,
                                           false, true);
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaMemcpy(h_sub_dmr.data(), d_sub, h_sub_dmr.size() * 2, cudaMemcpyDeviceToHost));
    size_t bf_diffs = 0;
    for (size_t i = 0; i < h_sub_ref.size(); ++i) bf_diffs += (h_sub_dmr[i] != h_sub_ref[i]);
    if (!ok || bf_diffs != 0) {
      std::printf("[FAIL] Suite 3b moe_down_p24a_dmr (TMA=1, PERM_A=1, L2REUSE=1, CS=%d): ok=%d bf16_diffs=%zu/%zu\n",
                  cs_mode, (int)ok, bf_diffs, h_sub_ref.size());
      fail = 1;
    } else {
      std::printf("[PASS] Suite 3b moe_down_p24a_dmr (TMA=1, PERM_A=1, L2REUSE=1, CS=%d, rank=2, 20 bands): 0/%zu BF16 bit diffs\n",
                  cs_mode, h_sub_ref.size());
    }
  }

  CUDA_CHECK(cudaStreamDestroy(st));
  CUDA_CHECK(cudaStreamDestroy(cs));
  cudaFree(d_ws_lean);
  cudaFree(d_sub);
  cudaFree(d_idx);
  cudaFree(d_wts);
  cudaFree(d_w2);
  cudaFree(d_s2);
  cudaFree(d_c2);
  return fail;
}

}  // namespace

int main() {
  // Set DSGB10_PF_HC_V2=6 before any hc_boundary_p call so hc_v2_mode() caches 6.
  setenv("DSGB10_PF_HC_V2", "6", 1);

  int fails = 0;
  fails += test_mhc_v6_discard_case("hc_boundary_v5_kernel", 64);
  fails += test_mhc_v6_discard_case("hc_boundary_ef_kernel", 2050);
  fails += test_idx_v3_1m();
  fails += test_sparse_attn_p64_case(0);
  fails += test_sparse_attn_p64_case(512);
  fails += test_woa_fp8_pq_case(384);
  fails += test_woa_fp8_pq_case(128);
  fails += test_moe_up_96x192();
  fails += test_moe_down_p24a_and_dmr();

  if (fails == 0) {
    std::printf("\n=== ALL PHASE 3B PREFILL SUPER-ENGINE INVARIANTS PASSED (0 FAILURES) ===\n");
    return 0;
  }
  std::printf("\n=== PHASE 3B PREFILL SUPER-ENGINE TEST FAILED (%d FAILURES) ===\n", fails);
  return 1;
}
