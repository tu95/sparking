// Phase 2C lossless GPU invariants test (real GB10 kernels, 100% Pure-FP8, 0/N bit-exact):
//   1. Wave 4C sub-linear 1M-scale prefill indexer (DSGB10_PF_IDX_PRUNE=1 L2-4 & =2 ReLU-Chord)
//      vs brute-force exact reference (DSGB10_PF_IDX_PRUNE=0, DSGB10_PF_DEEPSELECT=0):
//      a) Clustered RAG-like 1M-token context (max_n=524288, ratio=2, rows=128, kmax=512) -> Pruned fast/multi-wave
//      b) High-noise long doc (max_n=65536, rows=128, kmax=512) -> Lazy ReLU-Chord refinement
//      c) IID unclusterable random keys (max_n=65536, rows=128, kmax=512) -> Auto DIRECT 3-wave path
//      d) Adversarial all-constant-tie + forced cand_cap=64 overflow (max_n=65536, rows=64, kmax=512) -> Stage 5 TC overflow
//   2. hc_boundary_p L2 discard (discard_sub=true, discard_res=true) vs false -> 0-bit exact parity
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>

#include "attn/attn.h"
#include "common/check.h"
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

template <typename T>
T* dalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
  return p;
}

// Helper: encode 128 floats into 64-byte MXFP4 (e2m1 pairs in 4x4 transposed layout matching attn_common.cuh) + 4 ue8m0 scales
// For bit-exactness testing, any valid raw e2m1 nibbles + valid ue8m0 exponents (in [120, 134]) form valid FP4 vectors!
void gen_clustered_keys(std::vector<uint8_t>& k, std::vector<uint8_t>& sc, int max_n, uint64_t& rng, int mode) {
  // mode 0: strongly clustered superblocks (RAG/long-doc realistic: same base byte per SB + small local flips -> triggers PRUNED)
  // mode 1: noisy moderate cluster (50% shared base + 50% random -> triggers Lazy ReLU-Chord)
  // mode 2: IID random bytes (centroid ~ 0 -> triggers DIRECT 3-wave)
  // mode 3: adversarial all-constant tie (identical keys everywhere -> forces tie-breaking & overflow)
  k.resize((size_t)max_n * 64);
  sc.resize((size_t)max_n * 4);
  if (mode == 3) {
    // Valid positive e2m1 code 0x22 (value +1.0, +1.0) and scale 127 (2^0)
    std::fill(k.begin(), k.end(), (uint8_t)0x22u);
    std::fill(sc.begin(), sc.end(), (uint8_t)127u);
    return;
  }
  const int n_sb = (max_n + 255) / 256;
  std::vector<uint8_t> sb_base(64);
  for (int b = 0; b < n_sb; ++b) {
    const bool hot_sb = (b % 37 == 3);
    for (int j = 0; j < 64; ++j) {
      // Positive-biased e2m1 nibbles (0..7) in clustered SBs so centroid norm c_l2 is large!
      uint8_t n0 = (uint8_t)(xorshift64(rng) & 7u);
      uint8_t n1 = (uint8_t)(xorshift64(rng) & 7u);
      if (mode == 0 && !hot_sb && (j & 3) == 0) {
        n0 |= 8u;  // mix signs gently
      }
      sb_base[j] = (uint8_t)(n0 | (n1 << 4));
    }
    const uint8_t base_sc = hot_sb ? (uint8_t)130u : (uint8_t)(124 + (b % 4));
    const int p0 = b * 256;
    const int p1 = std::min(max_n, p0 + 256);
    for (int p = p0; p < p1; ++p) {
      uint8_t* kp = k.data() + (size_t)p * 64;
      uint8_t* sp = sc.data() + (size_t)p * 4;
      if (mode == 0) {
        for (int j = 0; j < 64; ++j) {
          const uint64_t r = xorshift64(rng);
          kp[j] = ((r & 31u) == 0u) ? (uint8_t)(r >> 8) : sb_base[j];
        }
        for (int g = 0; g < 4; ++g) sp[g] = base_sc;
      } else if (mode == 1) {
        for (int j = 0; j < 64; ++j) {
          const uint64_t r = xorshift64(rng);
          kp[j] = (j < 36) ? sb_base[j] : (uint8_t)(r & 0xFFu);
        }
        for (int g = 0; g < 4; ++g) sp[g] = (uint8_t)(125 + (g & 1));
      } else {
        for (int j = 0; j < 64; ++j) kp[j] = (uint8_t)(xorshift64(rng) & 0xFFu);
        for (int g = 0; g < 4; ++g) sp[g] = (uint8_t)(124 + (xorshift64(rng) % 5));
      }
    }
  }
}

int run_indexer_case(const char* name, int max_n, int rows, int ratio, int key_mode, int prune_mode,
                     int cand_cap_override) {
  constexpr int kmax = 512;
  const int kstride = ((max_n + 2047) / 2048) * 2048;
  const int batch = 128;
  uint64_t rng = 0x55AA123400000001ull ^ (uint64_t)(key_mode * 997 + max_n + prune_mode * 17);

  std::vector<uint8_t> h_ik, h_isc;
  gen_clustered_keys(h_ik, h_isc, max_n, rng, key_mode);

  std::vector<uint8_t> h_qq((size_t)rows * attn::kIdxHeads * 64);
  std::vector<uint32_t> h_qsc((size_t)rows * attn::kIdxHeads);
  std::vector<float> h_qw((size_t)rows * attn::kIdxHeads);
  for (size_t i = 0; i < h_qq.size(); ++i) {
    // Positive-biased nibbles for clustered queries so ReLU activates cleanly
    uint8_t a = (uint8_t)(xorshift64(rng) & (key_mode == 0 ? 7u : 15u));
    uint8_t b = (uint8_t)(xorshift64(rng) & (key_mode == 0 ? 7u : 15u));
    h_qq[i] = (uint8_t)(a | (b << 4));
  }
  for (size_t i = 0; i < h_qsc.size(); ++i) h_qsc[i] = 0x7f7f7f7fu;
  for (size_t i = 0; i < h_qw.size(); ++i) h_qw[i] = (key_mode == 3) ? 0.25f : randf(rng, 0.5f) + 0.15f;

  std::vector<int> h_pos(rows);
  for (int r = 0; r < rows; ++r) {
    const int entry_len = max_n - (rows - 1 - r);
    h_pos[r] = entry_len * ratio - 1;
  }

  uint8_t* d_qq = dalloc<uint8_t>(h_qq.size());
  uint32_t* d_qsc = dalloc<uint32_t>(h_qsc.size());
  float* d_qw = dalloc<float>(h_qw.size());
  int* d_pos = dalloc<int>(rows);
  uint8_t* d_ik = dalloc<uint8_t>(h_ik.size());
  uint8_t* d_isc = dalloc<uint8_t>(h_isc.size());
  uint16_t* d_keys = dalloc<uint16_t>((size_t)batch * kstride);
  uint16_t* d_bmax = dalloc<uint16_t>((size_t)batch * (kstride / 8));
  int* d_pos_ref = dalloc<int>((size_t)rows * kmax);
  uint16_t* d_key_ref = dalloc<uint16_t>((size_t)rows * kmax);
  int* d_pos_pr = dalloc<int>((size_t)rows * kmax);
  uint16_t* d_key_pr = dalloc<uint16_t>((size_t)rows * kmax);

  CUDA_CHECK(cudaMemcpy(d_qq, h_qq.data(), h_qq.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_qsc, h_qsc.data(), h_qsc.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), rows * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ik, h_ik.data(), h_ik.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_isc, h_isc.data(), h_isc.size(), cudaMemcpyHostToDevice));

  const attn::IndexQ iq{d_qq, d_qsc, d_qw};
  const attn::IndexKeys ik{d_ik, d_isc, max_n, nullptr, 0, 0};

  // Reference: exact brute-force (PRUNE=0, DEEPSELECT=0)
  setenv("DSGB10_PF_IDX_PRUNE", "0", 1);
  unsetenv("DSGB10_PF_IDX_CAND_CAP");
  dsk::index_topk_p(iq, d_pos, rows, ratio, ik, max_n, batch, d_keys, kstride, kmax, d_pos_ref, d_key_ref,
                    nullptr, 0, nullptr, nullptr, 0, nullptr, d_bmax);
  CUDA_CHECK(cudaDeviceSynchronize());

  // Pruned Wave 4C under test
  char pm_buf[8];
  std::snprintf(pm_buf, sizeof(pm_buf), "%d", prune_mode);
  setenv("DSGB10_PF_IDX_PRUNE", pm_buf, 1);
  if (cand_cap_override > 0) {
    char cc_buf[16];
    std::snprintf(cc_buf, sizeof(cc_buf), "%d", cand_cap_override);
    setenv("DSGB10_PF_IDX_CAND_CAP", cc_buf, 1);
  } else {
    unsetenv("DSGB10_PF_IDX_CAND_CAP");
  }

  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  CUDA_CHECK(cudaEventRecord(e0, 0));
  dsk::index_topk_p(iq, d_pos, rows, ratio, ik, max_n, batch, d_keys, kstride, kmax, d_pos_pr, d_key_pr,
                    nullptr, 0, nullptr, nullptr, 0, nullptr, d_bmax);
  CUDA_CHECK(cudaEventRecord(e1, 0));
  CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  unsetenv("DSGB10_PF_IDX_CAND_CAP");

  std::vector<int> hr((size_t)rows * kmax), hp((size_t)rows * kmax);
  std::vector<uint16_t> kr((size_t)rows * kmax), kp((size_t)rows * kmax);
  CUDA_CHECK(cudaMemcpy(hr.data(), d_pos_ref, hr.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hp.data(), d_pos_pr, hp.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(kr.data(), d_key_ref, kr.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(kp.data(), d_key_pr, kp.size() * 2, cudaMemcpyDeviceToHost));

  int pos_diff = 0, key_diff = 0;
  for (size_t i = 0; i < hr.size(); ++i) {
    if (hr[i] != hp[i]) ++pos_diff;
    if (kr[i] != kp[i]) ++key_diff;
  }

  cudaFree(d_qq);
  cudaFree(d_qsc);
  cudaFree(d_qw);
  cudaFree(d_pos);
  cudaFree(d_ik);
  cudaFree(d_isc);
  cudaFree(d_keys);
  cudaFree(d_bmax);
  cudaFree(d_pos_ref);
  cudaFree(d_key_ref);
  cudaFree(d_pos_pr);
  cudaFree(d_key_pr);

  if (pos_diff != 0 || key_diff != 0) {
    std::printf("[FAIL] %s (prune=%d, max_n=%d, rows=%d): pos_diff=%d/%zu, key_diff=%d/%zu (%.2f ms)\n",
                name, prune_mode, max_n, rows, pos_diff, hr.size(), key_diff, kr.size(), ms);
    return 1;
  }
  std::printf("[PASS] %s (prune=%d, max_n=%d, rows=%d): 0/%zu pos diff, 0/%zu key diff (%.2f ms)\n",
              name, prune_mode, max_n, rows, hr.size(), kr.size(), ms);
  return 0;
}

int test_mhc_discard() {
  constexpr int rows = 64, kDim = 5120, kHc = 4, kHcDim = kHc * kDim;
  uint64_t rng = 0x778899AABBCCDDEEull;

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

  uint16_t* d_sub0 = dalloc<uint16_t>(h_sub.size());
  uint16_t* d_res0 = dalloc<uint16_t>(h_res.size());
  uint16_t* d_sub1 = dalloc<uint16_t>(h_sub.size());
  uint16_t* d_res1 = dalloc<uint16_t>(h_res.size());
  uint16_t* d_nw = dalloc<uint16_t>(kDim);
  float* d_pre = dalloc<float>(h_pre.size());
  float* d_post = dalloc<float>(h_post.size());
  float* d_comb = dalloc<float>(h_comb.size());
  float* d_fn = dalloc<float>(h_fn.size());
  uint32_t* d_fnp = dalloc<uint32_t>(dsk::hc_fn_parts_bytes() / 4);
  float* d_sc = dalloc<float>(3);
  float* d_bs = dalloc<float>(24);

  uint16_t* d_y0 = dalloc<uint16_t>(h_res.size());
  uint16_t* d_y1 = dalloc<uint16_t>(h_res.size());
  uint16_t* d_x0 = dalloc<uint16_t>(h_sub.size());
  uint16_t* d_x1 = dalloc<uint16_t>(h_sub.size());
  uint8_t* d_xq0 = dalloc<uint8_t>((size_t)rows * kDim);
  uint8_t* d_xq1 = dalloc<uint8_t>((size_t)rows * kDim);
  uint8_t* d_xs0 = dalloc<uint8_t>((size_t)rows * (kDim / 32));
  uint8_t* d_xs1 = dalloc<uint8_t>((size_t)rows * (kDim / 32));
  float* d_po0 = dalloc<float>(h_pre.size());
  float* d_po1 = dalloc<float>(h_pre.size());
  float* d_to0 = dalloc<float>(h_post.size());
  float* d_to1 = dalloc<float>(h_post.size());
  float* d_co0 = dalloc<float>(h_comb.size());
  float* d_co1 = dalloc<float>(h_comb.size());

  CUDA_CHECK(cudaMemcpy(d_sub0, h_sub.data(), h_sub.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_res0, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sub1, h_sub.data(), h_sub.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_res1, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), kDim * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pre, h_pre.data(), h_pre.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_post, h_post.data(), h_post.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_comb, h_comb.data(), h_comb.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_fn, h_fn.data(), h_fn.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), 12, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bs, h_bs.data(), 96, cudaMemcpyHostToDevice));
  dsk::hc_fn_parts(d_fn, d_fnp, 0);

  dsk::HcBoundary b0{};
  b0.sub = d_sub0; b0.res = d_res0; b0.pre = d_pre; b0.post = d_post; b0.comb = d_comb;
  b0.fn_parts = d_fnp; b0.scale = d_sc; b0.base = d_bs; b0.norm_w = d_nw;
  b0.y = d_y0; b0.x_out = d_x0; b0.xq = d_xq0; b0.xs = d_xs0;
  b0.pre_out = d_po0; b0.post_out = d_to0; b0.comb_out = d_co0;
  b0.discard_sub = false; b0.discard_res = false;

  dsk::HcBoundary b1 = b0;
  b1.sub = d_sub1; b1.res = d_res1;
  b1.y = d_y1; b1.x_out = d_x1; b1.xq = d_xq1; b1.xs = d_xs1;
  b1.pre_out = d_po1; b1.post_out = d_to1; b1.comb_out = d_co1;
  b1.discard_sub = true; b1.discard_res = true;

  dsk::hc_boundary_p(b0, rows, 0);
  dsk::hc_boundary_p(b1, rows, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  auto cmp_bytes = [](const void* a, const void* b, size_t bytes) -> int {
    std::vector<uint8_t> ha(bytes), hb(bytes);
    CUDA_CHECK(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost));
    int d = 0;
    for (size_t i = 0; i < bytes; ++i) if (ha[i] != hb[i]) ++d;
    return d;
  };

  int diff = cmp_bytes(d_y0, d_y1, h_res.size() * 2) +
             cmp_bytes(d_x0, d_x1, h_sub.size() * 2) +
             cmp_bytes(d_xq0, d_xq1, (size_t)rows * kDim) +
             cmp_bytes(d_xs0, d_xs1, (size_t)rows * (kDim / 32)) +
             cmp_bytes(d_po0, d_po1, h_pre.size() * 4) +
             cmp_bytes(d_to0, d_to1, h_post.size() * 4) +
             cmp_bytes(d_co0, d_co1, h_comb.size() * 4);

  cudaFree(d_sub0); cudaFree(d_res0); cudaFree(d_sub1); cudaFree(d_res1); cudaFree(d_nw);
  cudaFree(d_pre); cudaFree(d_post); cudaFree(d_comb); cudaFree(d_fn); cudaFree(d_fnp);
  cudaFree(d_sc); cudaFree(d_bs); cudaFree(d_y0); cudaFree(d_y1); cudaFree(d_x0); cudaFree(d_x1);
  cudaFree(d_xq0); cudaFree(d_xq1); cudaFree(d_xs0); cudaFree(d_xs1);
  cudaFree(d_po0); cudaFree(d_po1); cudaFree(d_to0); cudaFree(d_to1); cudaFree(d_co0); cudaFree(d_co1);

  if (diff != 0) {
    std::printf("[FAIL] hc_boundary_p L2 discard parity: byte_diff=%d\n", diff);
    return 1;
  }
  std::printf("[PASS] hc_boundary_p L2 discard (sub+res): 0-bit diff across y/x_out/xq/xs/mixes\n");
  return 0;
}

}  // namespace

int main() {
  // Force exact brute-force reference when PRUNE=0 (avoid caching DeepSelect=1)
  setenv("DSGB10_PF_DEEPSELECT", "0", 1);
  int fails = 0;
  // 1M-token scale (524,288 compressed entries at ratio=2): both PRUNE=1 (L2-4) and PRUNE=2 (ReLU-Chord)
  fails += run_indexer_case("1M-Clustered-RAG", 524288, 128, 2, 0, 1, 0);
  fails += run_indexer_case("1M-Clustered-RAG", 524288, 128, 2, 0, 2, 0);
  // Moderate-noise doc -> Lazy ReLU-Chord refinement
  fails += run_indexer_case("64K-NoisyDoc-Chord", 65536, 128, 2, 1, 2, 0);
  // IID Gaussian -> Auto DIRECT 3-wave path
  fails += run_indexer_case("64K-IID-Direct3W", 65536, 128, 2, 2, 2, 0);
  // Adversarial all-constant-tie + forced cand_cap=64 -> Stage 5 TC overflow fallback!
  fails += run_indexer_case("64K-AllConstTie-Overflow", 65536, 64, 2, 3, 2, 64);
  // mHC L2 discard parity
  fails += test_mhc_discard();
  if (fails == 0) std::printf("ALL PHASE 2C INVARIANTS PASSED\n");
  return fails ? 1 : 0;
}
