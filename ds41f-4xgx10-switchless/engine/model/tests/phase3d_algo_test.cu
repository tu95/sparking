// Phase 3D Decode Algorithmic & Long-Context GPU Verification (<220 MiB VRAM):
//   Suite 1: Upgraded R=1..16 attn_kernel (DSGB10_DEC_ATTN_V2=1: L2::evict_first + deq_e2m1x8_hw + mn0>m0 rescale-skip)
//            vs baseline (DSGB10_DEC_ATTN_V2=0) across R={1,4,8,16}, ctx={512,8192}, plus ATTN_ELIDE bits 4/8/16 parity.
//   Suite 2: Higham CSA2 0-ULP certified long-context indexer (DSGB10_DEC_CSA2=1) vs full index_dense (DSGB10_DEC_CSA2=0)
//            across n={4096,8192,65536,131072}, R={1,4,16}, adversarial heavy-tail scales, stale keys/bkeys poison,
//            partial tail pages, multi-session slots, compressor_emit auto-max_ksc + rollback, and L20 pool exclusion!
//   Suite 3: Standalone on-GPU MoE-TETRIS (tetris_gpu.cuh):
//            (a) k_tetris_tap 384-bit mask correctness, (b) committed-only tetris_commit_slot causality (BINV=1),
//            (c) shared-expert vs disjoint-expert __popcll novelty + zero-lookahead TVD=0.0 perturbation,
//            (d) deterministic Dinkelbach stop & BATCH_ALLOC_V7 allowed_mask enforcement.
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
#include "common/check.h"
#include "model/tetris_gpu.cuh"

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
  uint32_t x = (uint32_t)u << 16;
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}

template <typename T>
T* dalloc(size_t n, int init_byte = 0) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, init_byte, n * sizeof(T)));
  return p;
}

// ============================================================================
// Suite 1: Upgraded R=1..16 attn_kernel (DSGB10_DEC_ATTN_V2=1) + ATTN_ELIDE
// ============================================================================
int run_attn_v2_case(int R, int ctx, int splits) {
  constexpr int kmax = 512;
  const int comp_cap = std::max(ctx / 2, kmax + 64);
  uint64_t rng = 0x123456789ABCDEF0ull ^ (uint64_t)(R * 131 + ctx * 17 + splits);

  std::vector<uint16_t> h_q((size_t)R * attn::kHeads * attn::kHead);
  for (auto& v : h_q) v = f2bf_host(randf(rng, 0.75f));

  std::vector<int> h_pos(R);
  for (int r = 0; r < R; ++r) h_pos[r] = ctx - R + r;

  std::vector<uint8_t> h_wkv((size_t)attn::kRing * attn::kHead);
  std::vector<uint8_t> h_wsc((size_t)attn::kRing * (attn::kHead / 32));
  for (auto& v : h_wkv) {
    const uint8_t r = (uint8_t)(xorshift64(rng) & 0xFFu);
    v = (uint8_t)((r & 0x80u) | (r & 0x5Eu));  // strictly finite signed FP8 E4M3 (never 0x7F/0xFF NaN!)
  }
  for (auto& v : h_wsc) v = (uint8_t)(124 + (xorshift64(rng) % 7));

  std::vector<uint8_t> h_ckv((size_t)comp_cap * (attn::kHead / 2));
  std::vector<uint8_t> h_csc((size_t)comp_cap * 32);
  for (auto& v : h_ckv) v = (uint8_t)(xorshift64(rng) & 0xFFu);
  for (auto& v : h_csc) {
    uint8_t s = (uint8_t)(xorshift64(rng) & 0x7Eu);
    if ((s & 0x78u) == 0x78u) s = 0x38u;  // finite non-NaN positive e4m3 scale
    v = s;
  }

  std::vector<int> h_topk((size_t)R * kmax, -1);
  for (int r = 0; r < R; ++r) {
    const int avail = std::min(kmax, (h_pos[r] + 1) / 2);
    // Deliberately exercise partial warps/blocks (-1 padding) when avail < kmax or row r is odd at small ctx
    const int nvalid = (ctx == 512 && (r & 1)) ? std::min(avail, 173) : avail;
    for (int i = 0; i < nvalid; ++i) {
      h_topk[(size_t)r * kmax + i] = (int)((size_t)(i * 7 + r * 3) % (size_t)comp_cap);
    }
  }

  std::vector<float> h_sink(attn::kHeads);
  for (int h = 0; h < attn::kHeads; ++h) h_sink[h] = -2.0f + 0.1f * h;

  uint16_t* d_q = dalloc<uint16_t>(h_q.size());
  int* d_pos = dalloc<int>(R);
  float2* d_tab = dalloc<float2>((size_t)(ctx + 16) * 32);
  uint8_t* d_wkv = dalloc<uint8_t>(h_wkv.size());
  uint8_t* d_wsc = dalloc<uint8_t>(h_wsc.size());
  uint8_t* d_ckv = dalloc<uint8_t>(h_ckv.size());
  uint8_t* d_csc = dalloc<uint8_t>(h_csc.size());
  int* d_tk = dalloc<int>(h_topk.size());
  float* d_sink = dalloc<float>(attn::kHeads);
  uint16_t* d_o0 = dalloc<uint16_t>((size_t)R * attn::kHeads * attn::kHead);
  uint16_t* d_o1 = dalloc<uint16_t>((size_t)R * attn::kHeads * attn::kHead);
  const int max_sp = 2 + kmax / 64;
  float* d_po = dalloc<float>((size_t)R * max_sp * attn::kHeads * attn::kHead);
  float* d_pml = dalloc<float>((size_t)R * max_sp * attn::kHeads * 2);

  CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), R * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wkv, h_wkv.data(), h_wkv.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wsc, h_wsc.data(), h_wsc.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ckv, h_ckv.data(), h_ckv.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_csc, h_csc.data(), h_csc.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_tk, h_topk.data(), h_topk.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), attn::kHeads * 4, cudaMemcpyHostToDevice));
  attn::rope_table_build(d_tab, ctx + 16, true, 0);

  const attn::Window win{d_wkv, d_wsc, attn::kRing - 1, 0, nullptr, 0, 0};
  const attn::Compressed ckv{d_ckv, d_csc, comp_cap, nullptr, 0, 0};
  const attn::AttnScratch sc{d_po, d_pml, max_sp};

  setenv("DSGB10_DEC_ATTN_V2", "0", 1);
  attn::sparse_attn(d_q, d_pos, {}, R, d_tab, win, ckv, d_tk, kmax, d_sink, d_o0, splits, sc, 0, false);
  CUDA_CHECK(cudaDeviceSynchronize());

  setenv("DSGB10_DEC_ATTN_V2", "1", 1);
  attn::sparse_attn(d_q, d_pos, {}, R, d_tab, win, ckv, d_tk, kmax, d_sink, d_o1, splits, sc, 0, false);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint16_t> h_o0(h_q.size()), h_o1(h_q.size());
  CUDA_CHECK(cudaMemcpy(h_o0.data(), d_o0, h_o0.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_o1.data(), d_o1, h_o1.size() * 2, cudaMemcpyDeviceToHost));

  int nans = 0, bit_diffs = 0;
  float max_abs = 0.0f;
  for (size_t i = 0; i < h_o0.size(); ++i) {
    const float a = bf2f_host(h_o0[i]), b = bf2f_host(h_o1[i]);
    if (!std::isfinite(a) || !std::isfinite(b)) ++nans;
    max_abs = std::max(max_abs, std::fabs(a - b));
    if (h_o0[i] != h_o1[i]) ++bit_diffs;
  }

  cudaFree(d_q); cudaFree(d_pos); cudaFree(d_tab); cudaFree(d_wkv); cudaFree(d_wsc);
  cudaFree(d_ckv); cudaFree(d_csc); cudaFree(d_tk); cudaFree(d_sink);
  cudaFree(d_o0); cudaFree(d_o1); cudaFree(d_po); cudaFree(d_pml);

  if (nans != 0 || bit_diffs != 0 || max_abs > 1e-6f) {
    std::printf("[FAIL] Suite1 attn_v2 (R=%d, ctx=%d, splits=%d): nans=%d bit_diffs=%d/%zu max_abs=%g\n",
                R, ctx, splits, nans, bit_diffs, h_o0.size(), max_abs);
    return 1;
  }
  std::printf("[PASS] Suite1 attn_v2 (R=%2d, ctx=%4d, splits=%2d): 0 NaNs, 0/%zu bit_diffs, max_abs=%g\n",
              R, ctx, splits, h_o0.size(), max_abs);
  return 0;
}

int test_attn_elide_hook() {
  constexpr int R = 4, kmax = 512, splits = 10, ratio = 2, comp_cap = 512;
  uint64_t rng = 0xAA55112233445566ull;
  std::vector<int> h_pos = {12, 45, 70, 300};  // 12 & 45 trigger win_skip (pos<64) + empty comp splits; 70 & 300 partial comp splits
  std::vector<uint16_t> h_q((size_t)R * attn::kHeads * attn::kHead);
  for (auto& v : h_q) v = f2bf_host(randf(rng, 0.5f));
  std::vector<uint8_t> h_wkv((size_t)attn::kRing * attn::kHead);
  std::vector<uint8_t> h_wsc((size_t)attn::kRing * (attn::kHead / 32));
  for (auto& v : h_wkv) {
    const uint8_t r = (uint8_t)(xorshift64(rng) & 0xFFu);
    v = (uint8_t)((r & 0x80u) | (r & 0x5Eu));  // strictly finite signed FP8 E4M3 (never NaN)
  }
  for (auto& v : h_wsc) v = 127u;
  std::vector<uint8_t> h_ckv((size_t)comp_cap * (attn::kHead / 2));
  std::vector<uint8_t> h_csc((size_t)comp_cap * 32, 0x38u);
  for (auto& v : h_ckv) v = (uint8_t)(xorshift64(rng) & 0xFFu);
  std::vector<int> h_topk((size_t)R * kmax, -1);
  for (int r = 0; r < R; ++r) {
    const int len = std::min(kmax, (h_pos[r] + 1) / ratio);
    for (int i = 0; i < len; ++i) h_topk[(size_t)r * kmax + i] = i;
  }
  std::vector<float> h_sink(attn::kHeads, -1.5f);

  uint16_t* d_q = dalloc<uint16_t>(h_q.size());
  int* d_pos = dalloc<int>(R);
  float2* d_tab = dalloc<float2>(512 * 32);
  uint8_t* d_wkv = dalloc<uint8_t>(h_wkv.size());
  uint8_t* d_wsc = dalloc<uint8_t>(h_wsc.size());
  uint8_t* d_ckv = dalloc<uint8_t>(h_ckv.size());
  uint8_t* d_csc = dalloc<uint8_t>(h_csc.size());
  int* d_tk = dalloc<int>(h_topk.size());
  float* d_sink = dalloc<float>(attn::kHeads);
  uint16_t* d_o0 = dalloc<uint16_t>(h_q.size());
  uint16_t* d_o1 = dalloc<uint16_t>(h_q.size());
  // Pre-poison d_po with 0x7F (huge floats / NaNs) to prove elide&8 never reads elided split partials!
  float* d_po = dalloc<float>((size_t)R * splits * attn::kHeads * attn::kHead, 0x7F);
  float* d_pml = dalloc<float>((size_t)R * splits * attn::kHeads * 2);

  CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), R * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wkv, h_wkv.data(), h_wkv.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wsc, h_wsc.data(), h_wsc.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ckv, h_ckv.data(), h_ckv.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_csc, h_csc.data(), h_csc.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_tk, h_topk.data(), h_topk.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), attn::kHeads * 4, cudaMemcpyHostToDevice));
  attn::rope_table_build(d_tab, 512, true, 0);

  const attn::Window win{d_wkv, d_wsc, attn::kRing - 1, 0, nullptr, 0, 0};
  const attn::Compressed ckv{d_ckv, d_csc, comp_cap, nullptr, 0, 0};
  const attn::AttnScratch sc{d_po, d_pml, splits};

  setenv("DSGB10_DEC_ATTN_V2", "0", 1);
  attn::sparse_attn(d_q, d_pos, {}, R, d_tab, win, ckv, d_tk, kmax, d_sink, d_o0, splits, sc, 0, false, nullptr, nullptr, 0, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  // Re-poison d_po before elide=28 (bits 4|8|16) + V2=1
  CUDA_CHECK(cudaMemset(d_po, 0x7F, (size_t)R * splits * attn::kHeads * attn::kHead * 4));
  setenv("DSGB10_DEC_ATTN_V2", "1", 1);
  attn::sparse_attn(d_q, d_pos, {}, R, d_tab, win, ckv, d_tk, kmax, d_sink, d_o1, splits, sc, 0, false, nullptr, nullptr, ratio, 28);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint16_t> h_o0(h_q.size()), h_o1(h_q.size());
  CUDA_CHECK(cudaMemcpy(h_o0.data(), d_o0, h_o0.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_o1.data(), d_o1, h_o1.size() * 2, cudaMemcpyDeviceToHost));
  int diffs = 0;
  for (size_t i = 0; i < h_o0.size(); ++i)
    if (h_o0[i] != h_o1[i]) ++diffs;

  cudaFree(d_q); cudaFree(d_pos); cudaFree(d_tab); cudaFree(d_wkv); cudaFree(d_wsc);
  cudaFree(d_ckv); cudaFree(d_csc); cudaFree(d_tk); cudaFree(d_sink);
  cudaFree(d_o0); cudaFree(d_o1); cudaFree(d_po); cudaFree(d_pml);

  if (diffs != 0) {
    std::printf("[FAIL] Suite1 ATTN_ELIDE=28 + V2=1 parity: bit_diffs=%d/%zu\n", diffs, h_o0.size());
    return 1;
  }
  std::printf("[PASS] Suite1 ATTN_ELIDE=28 (bits 4|8|16, pos={12,45,70,300}) + V2=1: 0/%zu bit_diffs (0-ULP)\n", h_o0.size());
  return 0;
}

// ============================================================================
// Suite 2: Higham CSA2 0-ULP Certified Long-Context Indexer Pruning
// ============================================================================
// Generates realistic long-context keys with salient seed + scattered Pass-2 spikes + lower-scale background,
// plus optional adversarial scales (boundary scales, s=160, s=200, s=1, partial tail spike).
void gen_csa2_keys(std::vector<uint8_t>& k, std::vector<uint8_t>& sc, int n, uint64_t& rng, bool adversarial) {
  k.resize((size_t)n * 64);
  sc.resize((size_t)n * 4);
  const int npages = (n + 63) / 64;
  for (int pg = 0; pg < npages; ++pg) {
    const int p0 = pg * 64;
    const int p1 = std::min(n, p0 + 64);
    uint8_t pg_scale;
    bool positive_bias = false;
    if (pg < 32) {
      // Seed pages [0..2047]: salient keys establishing positive normal tau
      pg_scale = (uint8_t)(128 + (pg & 3));
      positive_bias = true;
    } else if (adversarial && pg == npages - 1) {
      // Tail / final page: strong high-scale spike!
      pg_scale = 132u;
      positive_bias = true;
    } else if (adversarial && (pg % 29 == 7)) {
      // Adversarial extreme scale (>=160 -> mapped to 255 sentinel -> MUST NOT prune!)
      pg_scale = (pg & 1) ? 160u : 165u;
      positive_bias = true;
    } else if (adversarial && (pg % 23 == 5)) {
      // Adversarial tiny zero-vector scale (u=1)
      pg_scale = 1u;
    } else if (pg % 19 == 3) {
      // Scattered high-scale Pass-2 salient spikes (must survive pruning!)
      pg_scale = 130u;
      positive_bias = true;
    } else if (pg % 11 == 2) {
      // Mid-scale pages near the cutoff boundary
      pg_scale = (uint8_t)(116 + (pg % 9));
    } else {
      // Low-scale background pages (prime CSA2 pruning candidates!)
      pg_scale = (uint8_t)(106 + (pg % 8));
    }
    for (int p = p0; p < p1; ++p) {
      uint8_t* kp = k.data() + (size_t)p * 64;
      uint8_t* sp = sc.data() + (size_t)p * 4;
      for (int j = 0; j < 64; ++j) {
        if (positive_bias) {
          // Positive E2M1 codes (nibbles 1..7, value +0.5..+6.0)
          const uint8_t a = (uint8_t)(3u + (xorshift64(rng) % 5u));
          const uint8_t b = (uint8_t)(3u + (xorshift64(rng) % 5u));
          kp[j] = (uint8_t)(a | (b << 4));
        } else {
          kp[j] = (uint8_t)(xorshift64(rng) & 0xFFu);
        }
      }
      for (int b = 0; b < 4; ++b) sp[b] = pg_scale;
      // Adversarial single-key spike inside a low-scale page -> max_ksc MUST capture it and NOT prune!
      if (adversarial && pg > 32 && (pg % 31 == 13) && p == p0 + 37) {
        sp[2] = 133u;
        std::memset(kp, 0x77, 64);  // +6.0 everywhere
      }
    }
  }
}

int run_csa2_case(const char* name, int n, int R, bool adversarial, bool with_pool = false, bool zero_seed = false) {
  constexpr int ratio = 2;
  constexpr int kmax = 512;
  constexpr int kpool = 2048;
  const int max_pos = n * ratio + 16;
  const int kstride = ((n + attn::kScoreAlign - 1) / attn::kScoreAlign) * attn::kScoreAlign;
  const int npages = (n + 63) / 64;
  uint64_t rng = 0xCAFEBABE00000001ull ^ (uint64_t)(n * 17 + R * 97 + (int)adversarial * 13 + (int)with_pool * 5);

  std::vector<uint8_t> h_ik, h_isc;
  gen_csa2_keys(h_ik, h_isc, n, rng, adversarial);

  std::vector<uint16_t> h_iq((size_t)R * attn::kIdxHeads * attn::kIdxDim);
  std::vector<float> h_wp((size_t)R * attn::kIdxHeads);
  for (size_t i = 0; i < h_iq.size(); ++i) h_iq[i] = f2bf_host(0.5f + fabsf(randf(rng, 0.8f)));
  for (size_t i = 0; i < h_wp.size(); ++i) {
    // Include negative weights on some heads in adversarial mode, or all negative in zero_seed mode (tau==0 fallback)!
    const float w = zero_seed ? -fabsf(randf(rng, 1.0f))
                              : ((adversarial && (i % 7 == 0)) ? -fabsf(randf(rng, 2.0f))
                                                               : (0.5f + fabsf(randf(rng, 1.5f))));
    h_wp[i] = bf2f_host(f2bf_host(w));
  }

  std::vector<int> h_pos(R);
  for (int r = 0; r < R; ++r) {
    const int entry_len = std::max(1, n - (R - 1 - r));
    h_pos[r] = entry_len * ratio - 1;
  }

  uint16_t* d_iq = dalloc<uint16_t>(h_iq.size());
  float* d_wp = dalloc<float>(h_wp.size());
  int* d_pos = dalloc<int>(R);
  float2* d_tab = dalloc<float2>((size_t)max_pos * 32);
  uint8_t* d_ik = dalloc<uint8_t>(h_ik.size());
  uint8_t* d_isc = dalloc<uint8_t>(h_isc.size());
  uint8_t* d_max_ksc = dalloc<uint8_t>(npages, 0xFF);
  uint16_t* d_keys = dalloc<uint16_t>((size_t)R * kstride);
  uint16_t* d_bkeys = dalloc<uint16_t>((size_t)R * (kstride / 8));
  uint32_t* d_scratch = dalloc<uint32_t>(attn::index_dense_scratch() / sizeof(uint32_t));
  int* d_pos0 = dalloc<int>((size_t)R * kmax);
  uint16_t* d_key0 = dalloc<uint16_t>((size_t)R * kmax);
  int* d_pos1 = dalloc<int>((size_t)R * kmax);
  uint16_t* d_key1 = dalloc<uint16_t>((size_t)R * kmax);
  int* d_pool0 = with_pool ? dalloc<int>((size_t)R * kpool) : nullptr;
  uint16_t* d_pkey0 = with_pool ? dalloc<uint16_t>((size_t)R * kpool) : nullptr;
  int* d_pool1 = with_pool ? dalloc<int>((size_t)R * kpool) : nullptr;
  uint16_t* d_pkey1 = with_pool ? dalloc<uint16_t>((size_t)R * kpool) : nullptr;

  CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wp, h_wp.data(), h_wp.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), R * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ik, h_ik.data(), h_ik.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_isc, h_isc.data(), h_isc.size(), cudaMemcpyHostToDevice));
  attn::rope_table_build(d_tab, max_pos, true, 0);

  attn::IndexKeys ik{d_ik, d_isc, n, nullptr, 0, 0, d_max_ksc, 0};
  attn::index_recompute_max_ksc(ik, 0, n, 0);

  const attn::IndexSel top0{kmax, d_pos0, d_key0, kmax};
  const attn::IndexSel top1{kmax, d_pos1, d_key1, kmax};
  const attn::IndexSel pool0 = with_pool ? attn::IndexSel{kpool, d_pool0, d_pkey0, kpool} : attn::IndexSel{};
  const attn::IndexSel pool1 = with_pool ? attn::IndexSel{kpool, d_pool1, d_pkey1, kpool} : attn::IndexSel{};

  // Reference: DSGB10_DEC_CSA2=0
  setenv("DSGB10_DEC_CSA2", "0", 1);
  attn::index_dense(d_iq, d_wp, d_pos, d_tab, R, ratio, ik, n, d_keys, kstride, d_bkeys, kstride / 8,
                    top0, pool0, d_scratch, false, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  // Poison d_keys and d_bkeys with 0xFF (0xFFFF = highest possible score!) before CSA2=1 to prove zero stale replay!
  CUDA_CHECK(cudaMemset(d_keys, 0xFF, (size_t)R * kstride * 2));
  CUDA_CHECK(cudaMemset(d_bkeys, 0xFF, (size_t)R * (kstride / 8) * 2));
  attn::index_csa2_stats_reset(0);

  setenv("DSGB10_DEC_CSA2", "1", 1);
  attn::index_dense(d_iq, d_wp, d_pos, d_tab, R, ratio, ik, n, d_keys, kstride, d_bkeys, kstride / 8,
                    top1, pool1, d_scratch, false, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const attn::IndexCsa2Stats st = attn::index_csa2_stats_read(0);

  // Verify scratch was cleanly reset to zero!
  std::vector<uint32_t> h_sc(32);
  CUDA_CHECK(cudaMemcpy(h_sc.data(), d_scratch, 32 * 4, cudaMemcpyDeviceToHost));
  int dirty_scratch = 0;
  for (uint32_t w : h_sc) if (w != 0u) ++dirty_scratch;

  std::vector<int> hp0((size_t)R * kmax), hp1((size_t)R * kmax);
  std::vector<uint16_t> hk0((size_t)R * kmax), hk1((size_t)R * kmax);
  CUDA_CHECK(cudaMemcpy(hp0.data(), d_pos0, hp0.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hp1.data(), d_pos1, hp1.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hk0.data(), d_key0, hk0.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hk1.data(), d_key1, hk1.size() * 2, cudaMemcpyDeviceToHost));

  int pos_diff = 0, key_diff = 0, pool_diff = 0;
  for (size_t i = 0; i < hp0.size(); ++i) {
    if (hp0[i] != hp1[i]) ++pos_diff;
    if (hk0[i] != hk1[i]) ++key_diff;
  }
  if (with_pool) {
    std::vector<int> pp0((size_t)R * kpool), pp1((size_t)R * kpool);
    std::vector<uint16_t> pk0((size_t)R * kpool), pk1((size_t)R * kpool);
    CUDA_CHECK(cudaMemcpy(pp0.data(), d_pool0, pp0.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pp1.data(), d_pool1, pp1.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pk0.data(), d_pkey0, pk0.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pk1.data(), d_pkey1, pk1.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < pp0.size(); ++i)
      if (pp0[i] != pp1[i] || pk0[i] != pk1[i]) ++pool_diff;
  }

  cudaFree(d_iq); cudaFree(d_wp); cudaFree(d_pos); cudaFree(d_tab);
  cudaFree(d_ik); cudaFree(d_isc); cudaFree(d_max_ksc);
  cudaFree(d_keys); cudaFree(d_bkeys); cudaFree(d_scratch);
  cudaFree(d_pos0); cudaFree(d_key0); cudaFree(d_pos1); cudaFree(d_key1);
  if (with_pool) { cudaFree(d_pool0); cudaFree(d_pkey0); cudaFree(d_pool1); cudaFree(d_pkey1); }

  const double pct = st.pages_checked ? (100.0 * (double)st.pages_pruned / (double)st.pages_checked) : 0.0;
  const bool pool_guard_fail = with_pool && (st.pages_checked != 0 || st.pages_pruned != 0);
  if (pos_diff || key_diff || pool_diff || dirty_scratch || pool_guard_fail) {
    std::printf("[FAIL] Suite2 CSA2 %s (n=%d, R=%d): pos_diff=%d key_diff=%d pool_diff=%d dirty_sc=%d pruned=%llu/%llu (%.1f%%)\n",
                name, n, R, pos_diff, key_diff, pool_diff, dirty_scratch,
                (unsigned long long)st.pages_pruned, (unsigned long long)st.pages_checked, pct);
    return 1;
  }
  std::printf("[PASS] Suite2 CSA2 %-22s (n=%6d, R=%2d): 0/%zu mismatches (0-ULP), pruned=%llu/%llu pages (%.1f%%)\n",
              name, n, R, hp0.size(), (unsigned long long)st.pages_pruned, (unsigned long long)st.pages_checked, pct);
  return 0;
}

int test_csa2_multislot_and_compressor() {
  // Part A: Multi-session slots mixing short (n=1000) and long (n=8217, 16384, 65536) sessions!
  constexpr int kSlots = 4, R = 8, ratio = 2, kmax = 512, cap = 65536;
  const int kstride = ((cap + attn::kScoreAlign - 1) / attn::kScoreAlign) * attn::kScoreAlign;
  const int pg_stride = (cap + 63) / 64;
  uint64_t rng = 0x9988776655443322ull;

  const int slot_lens[kSlots] = {1000, 8217, 16384, 65536};
  std::vector<uint8_t> h_ik((size_t)kSlots * cap * 64);
  std::vector<uint8_t> h_isc((size_t)kSlots * cap * 4);
  for (int s = 0; s < kSlots; ++s) {
    std::vector<uint8_t> sk, ssc;
    gen_csa2_keys(sk, ssc, slot_lens[s], rng, true);
    std::memcpy(h_ik.data() + (size_t)s * cap * 64, sk.data(), sk.size());
    std::memcpy(h_isc.data() + (size_t)s * cap * 4, ssc.data(), ssc.size());
  }

  std::vector<int> h_slot = {0, 0, 1, 1, 2, 2, 3, 3};
  std::vector<int> h_pos(R);
  for (int r = 0; r < R; ++r) {
    const int sl = slot_lens[h_slot[r]] - ((r & 1) == 0 ? 1 : 0);
    h_pos[r] = sl * ratio - 1;
  }
  std::vector<uint16_t> h_iq((size_t)R * attn::kIdxHeads * attn::kIdxDim);
  std::vector<float> h_wp((size_t)R * attn::kIdxHeads);
  for (auto& v : h_iq) v = f2bf_host(0.5f + fabsf(randf(rng, 0.7f)));
  for (auto& v : h_wp) v = bf2f_host(f2bf_host(0.5f + fabsf(randf(rng, 1.0f))));

  uint16_t* d_iq = dalloc<uint16_t>(h_iq.size());
  float* d_wp = dalloc<float>(h_wp.size());
  int* d_pos = dalloc<int>(R);
  int* d_slot = dalloc<int>(R);
  float2* d_tab = dalloc<float2>((size_t)(cap * ratio + 16) * 32);
  uint8_t* d_ik = dalloc<uint8_t>(h_ik.size());
  uint8_t* d_isc = dalloc<uint8_t>(h_isc.size());
  uint8_t* d_mk = dalloc<uint8_t>((size_t)kSlots * pg_stride, 0xFF);
  uint16_t* d_keys = dalloc<uint16_t>((size_t)R * kstride);
  uint16_t* d_bkeys = dalloc<uint16_t>((size_t)R * (kstride / 8));
  uint32_t* d_sc = dalloc<uint32_t>(attn::index_dense_scratch() / sizeof(uint32_t));
  int* d_p0 = dalloc<int>((size_t)R * kmax);
  uint16_t* d_k0 = dalloc<uint16_t>((size_t)R * kmax);
  int* d_p1 = dalloc<int>((size_t)R * kmax);
  uint16_t* d_k1 = dalloc<uint16_t>((size_t)R * kmax);

  CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wp, h_wp.data(), h_wp.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), R * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_slot, h_slot.data(), R * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ik, h_ik.data(), h_ik.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_isc, h_isc.data(), h_isc.size(), cudaMemcpyHostToDevice));
  attn::rope_table_build(d_tab, cap * ratio + 16, true, 0);

  for (int s = 0; s < kSlots; ++s) {
    attn::IndexKeys sik{d_ik + (size_t)s * cap * 64, d_isc + (size_t)s * cap * 4, cap, nullptr, 0, 0,
                        d_mk + (size_t)s * pg_stride, 0};
    attn::index_recompute_max_ksc(sik, 0, slot_lens[s], 0);
  }
  attn::IndexKeys ik{d_ik, d_isc, cap, d_slot, (size_t)cap * 64, (size_t)cap * 4, d_mk, (size_t)pg_stride};

  setenv("DSGB10_DEC_CSA2", "0", 1);
  attn::index_dense(d_iq, d_wp, d_pos, d_tab, R, ratio, ik, cap, d_keys, kstride, d_bkeys, kstride / 8,
                    {kmax, d_p0, d_k0, kmax}, {}, d_sc, false, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaMemset(d_keys, 0xFF, (size_t)R * kstride * 2));
  CUDA_CHECK(cudaMemset(d_bkeys, 0xFF, (size_t)R * (kstride / 8) * 2));
  attn::index_csa2_stats_reset(0);
  setenv("DSGB10_DEC_CSA2", "1", 1);
  attn::index_dense(d_iq, d_wp, d_pos, d_tab, R, ratio, ik, cap, d_keys, kstride, d_bkeys, kstride / 8,
                    {kmax, d_p1, d_k1, kmax}, {}, d_sc, false, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const attn::IndexCsa2Stats st = attn::index_csa2_stats_read(0);

  std::vector<int> hp0((size_t)R * kmax), hp1((size_t)R * kmax);
  std::vector<uint16_t> hk0((size_t)R * kmax), hk1((size_t)R * kmax);
  CUDA_CHECK(cudaMemcpy(hp0.data(), d_p0, hp0.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hp1.data(), d_p1, hp1.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hk0.data(), d_k0, hk0.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hk1.data(), d_k1, hk1.size() * 2, cudaMemcpyDeviceToHost));
  int diff = 0;
  for (size_t i = 0; i < hp0.size(); ++i)
    if (hp0[i] != hp1[i] || hk0[i] != hk1[i]) ++diff;

  cudaFree(d_iq); cudaFree(d_wp); cudaFree(d_pos); cudaFree(d_slot); cudaFree(d_tab);
  cudaFree(d_ik); cudaFree(d_isc); cudaFree(d_mk); cudaFree(d_keys); cudaFree(d_bkeys);
  cudaFree(d_sc); cudaFree(d_p0); cudaFree(d_k0); cudaFree(d_p1); cudaFree(d_k1);

  const double pct = st.pages_checked ? (100.0 * (double)st.pages_pruned / (double)st.pages_checked) : 0.0;
  if (diff != 0) {
    std::printf("[FAIL] Suite2 CSA2 MultiSlot-Mixed: diff=%d/%zu\n", diff, hp0.size());
    return 1;
  }
  std::printf("[PASS] Suite2 CSA2 %-22s (slots=4, R=%2d): 0/%zu mismatches (0-ULP), pruned=%llu/%llu pages (%.1f%%)\n",
              "MultiSlot-Mixed", R, hp0.size(), (unsigned long long)st.pages_pruned, (unsigned long long)st.pages_checked, pct);

  // Part B: Verify compressor_emit auto-updates max_ksc on page completion & invalidates on rollback!
  constexpr int kCompN = 130, kCompPages = 3;
  std::vector<float> h_kv((size_t)kCompN * attn::kHead);
  for (auto& v : h_kv) v = randf(rng, 2.0f);
  std::vector<uint16_t> h_norm(attn::kHead, f2bf_host(1.0f));
  std::vector<uint16_t> h_wk((size_t)attn::kIdxDim * attn::kHead);
  for (auto& v : h_wk) v = f2bf_host(randf(rng, 0.1f));
  std::vector<uint16_t> h_kn(attn::kIdxDim, f2bf_host(1.0f));
  std::vector<int> h_cpos(kCompN);
  for (int i = 0; i < kCompN; ++i) h_cpos[i] = i;

  float* d_kv = dalloc<float>(h_kv.size());
  uint16_t* d_norm = dalloc<uint16_t>(h_norm.size());
  uint16_t* d_wk = dalloc<uint16_t>(h_wk.size());
  uint16_t* d_kn = dalloc<uint16_t>(h_kn.size());
  int* d_cpos = dalloc<int>(kCompN);
  float2* d_ctab = dalloc<float2>(256 * 32);
  uint8_t* d_ckv = dalloc<uint8_t>((size_t)kCompN * 256);
  uint8_t* d_csc = dalloc<uint8_t>((size_t)kCompN * 32);
  uint8_t* d_cik = dalloc<uint8_t>((size_t)kCompN * 64);
  uint8_t* d_cisc = dalloc<uint8_t>((size_t)kCompN * 4);
  uint8_t* d_cmk = dalloc<uint8_t>(kCompPages, 0xFF);

  CUDA_CHECK(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wk, h_wk.data(), h_wk.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_kn, h_kn.data(), h_kn.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_cpos, h_cpos.data(), kCompN * 4, cudaMemcpyHostToDevice));
  attn::rope_table_build(d_ctab, 256, true, 0);

  attn::CompressorWeights cw{1, nullptr, nullptr, d_norm, d_wk, d_kn};
  attn::CompressorCarry cc{nullptr, nullptr};
  attn::Compressed cckv{d_ckv, d_csc, kCompN};
  attn::IndexKeys cik{d_cik, d_cisc, kCompN, nullptr, 0, 0, d_cmk, 0};
  attn::compressor_emit(d_kv, nullptr, d_cpos, kCompN, cw, cc, d_ctab, cckv, cik, nullptr, 0, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint8_t> h_cisc(kCompN * 4), h_cmk(kCompPages);
  CUDA_CHECK(cudaMemcpy(h_cisc.data(), d_cisc, h_cisc.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_cmk.data(), d_cmk, kCompPages, cudaMemcpyDeviceToHost));

  uint8_t exp_mk[2] = {0, 0};
  for (int pg = 0; pg < 2; ++pg)
    for (int i = pg * 64 * 4; i < (pg + 1) * 64 * 4; ++i)
      exp_mk[pg] = std::max(exp_mk[pg], h_cisc[i] < 160u ? h_cisc[i] : (uint8_t)255u);

  bool ok = (h_cmk[0] == exp_mk[0]) && (h_cmk[1] == exp_mk[1]) && (h_cmk[2] == 255u) && (h_cmk[0] < 160u);
  // Simulate rollback write to j=10 (page 0) -> must revert max_ksc[0] to 255!
  int rb_pos = 10;
  CUDA_CHECK(cudaMemcpy(d_cpos, &rb_pos, 4, cudaMemcpyHostToDevice));
  attn::compressor_emit(d_kv, nullptr, d_cpos, 1, cw, cc, d_ctab, cckv, cik, nullptr, 0, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_cmk.data(), d_cmk, kCompPages, cudaMemcpyDeviceToHost));
  ok = ok && (h_cmk[0] == 255u) && (h_cmk[1] == exp_mk[1]);

  cudaFree(d_kv); cudaFree(d_norm); cudaFree(d_wk); cudaFree(d_kn); cudaFree(d_cpos);
  cudaFree(d_ctab); cudaFree(d_ckv); cudaFree(d_csc); cudaFree(d_cik); cudaFree(d_cisc); cudaFree(d_cmk);

  if (!ok) {
    std::printf("[FAIL] Suite2 compressor_emit max_ksc finalize/rollback check failed!\n");
    return 1;
  }
  std::printf("[PASS] Suite2 compressor_emit max_ksc auto-finalize (pg0=%u, pg1=%u, partial pg2=255) + rollback->255\n",
              exp_mk[0], exp_mk[1]);
  return 0;
}

// ============================================================================
// Suite 3: Standalone On-GPU MoE-TETRIS (`tetris_gpu.cuh`) Verification
// ============================================================================
__global__ void k_test_tetris_commit(model::tetris::TetrisSlotState* st,
                                     const uint64_t (*masks)[model::tetris::kMaxStepRows][model::tetris::kMaskWords],
                                     int row0, int emitted, uint32_t tap_mask) {
  if (threadIdx.x == 0) model::tetris::tetris_commit_slot(*st, masks, row0, emitted, tap_mask);
}

__global__ void k_test_tetris_alloc(const model::tetris::TetrisSlotState* states, int nsess, const int* sess_on,
                                    const int* sess_slot, const int* max_drafts, const float* surv, int surv_stride,
                                    int budget, uint32_t allowed_mask, float conf_thr,
                                    model::tetris::TetrisParams params, int* out_drafts,
                                    model::tetris::TetrisStepStats* out_stats, uint64_t* out_ns = nullptr,
                                    uint64_t* out_cyc = nullptr) {
  unsigned long long t0 = 0ull, t1 = 0ull, c0 = 0ull, c1 = 0ull;
  if (out_ns && threadIdx.x == 0) {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    c0 = (unsigned long long)clock64();
  }
  model::tetris::tetris_allocate_batch(states, nsess, sess_on, sess_slot, max_drafts, surv, surv_stride,
                                       budget, allowed_mask, conf_thr, params, out_drafts, out_stats);
  __syncwarp();
  if (out_ns && threadIdx.x == 0) {
    c1 = (unsigned long long)clock64();
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    *out_ns += (uint64_t)(t1 - t0);
    if (out_cyc) *out_cyc += (uint64_t)(c1 - c0);
  }
}

int test_tetris_gpu() {
  using namespace model::tetris;
  int fails = 0;

  // --- (a) k_tetris_tap bitmask correctness ---
  {
    constexpr int R = 4;
    int h_ridx[kNumTaps][R * kTopK] = {
        {0, 63, 64, 127, 383, 0,       1, 2, 3, 4, 5, 6,       -1, 384, 999, 10, 10, 200,   70, 140, 210, 280, 350, 380},
        {5, 10, 15, 20, 25, 30,        64, 65, 66, 67, 68, 69, 128, 129, 130, 131, 132, 133, 300, 301, 302, 303, 304, 305},
        {0, 1, 2, 3, 4, 5,             6, 7, 8, 9, 10, 11,     12, 13, 14, 15, 16, 17,      18, 19, 20, 21, 22, 23},
        {378, 379, 380, 381, 382, 383, 0, 64, 128, 192, 256, 320, 1, 65, 129, 193, 257, 321, 2, 66, 130, 194, 258, 322},
    };
    int* d_ridx = dalloc<int>(R * kTopK);
    TetrisStepMasks* d_sm = dalloc<TetrisStepMasks>(1);
    for (int t = 0; t < kNumTaps; ++t) {
      CUDA_CHECK(cudaMemcpy(d_ridx, h_ridx[t], sizeof(h_ridx[t]), cudaMemcpyHostToDevice));
      k_tetris_tap<<<1, 64, 0, 0>>>(d_ridx, R, t, d_sm->masks, &d_sm->valid_taps);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    TetrisStepMasks h_sm{};
    CUDA_CHECK(cudaMemcpy(&h_sm, d_sm, sizeof(h_sm), cudaMemcpyDeviceToHost));
    bool ok = (h_sm.valid_taps == 0xFu);
    for (int t = 0; t < kNumTaps; ++t) {
      for (int r = 0; r < kMaxStepRows; ++r) {
        uint64_t exp_w[kMaskWords] = {};
        if (r < R) {
          for (int k = 0; k < kTopK; ++k) {
            const int e = h_ridx[t][r * kTopK + k];
            if (e >= 0 && e < kNumExperts) exp_w[e >> 6] |= (1ull << (e & 63));
          }
        }
        for (int w = 0; w < kMaskWords; ++w)
          if (h_sm.masks[t][r][w] != exp_w[w]) ok = false;
      }
    }
    cudaFree(d_ridx);
    cudaFree(d_sm);
    if (!ok) {
      std::printf("[FAIL] Suite3(a) k_tetris_tap bitmask mismatch\n");
      ++fails;
    } else {
      std::printf("[PASS] Suite3(a) k_tetris_tap: exact 384-bit masks across 4 taps, duplicates/OOB/padding verified\n");
    }
  }

  // --- (b) Committed-only tetris_commit_slot causality (BINV=1, rejected drafts ignored!) ---
  {
    TetrisSlotState h_init{};
    h_init.reset();
    TetrisSlotState* d_stA = dalloc<TetrisSlotState>(1);
    TetrisSlotState* d_stB = dalloc<TetrisSlotState>(1);
    CUDA_CHECK(cudaMemcpy(d_stA, &h_init, sizeof(h_init), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_stB, &h_init, sizeof(h_init), cudaMemcpyHostToDevice));

    // 4 true committed tokens' masks across 4 taps
    uint64_t tok[4][kNumTaps][kMaskWords]{};
    uint64_t rng = 0xDEAD1234567890ABull;
    for (int c = 0; c < 4; ++c)
      for (int t = 0; t < kNumTaps; ++t)
        for (int k = 0; k < kTopK; ++k) {
          const int e = (int)(xorshift64(rng) % (uint64_t)kNumExperts);
          tok[c][t][e >> 6] |= (1ull << (e & 63));
        }

    TetrisStepMasks* d_sm = dalloc<TetrisStepMasks>(1);
    TetrisStepMasks h_sm{};

    // Trajectory A (solo): 4 separate steps of emitted=1, with poisoned rejected draft rows 1..5!
    for (int c = 0; c < 4; ++c) {
      std::memset(&h_sm, 0xFF, sizeof(h_sm));  // poison ALL rejected draft rows!
      for (int t = 0; t < kNumTaps; ++t)
        std::memcpy(h_sm.masks[t][0], tok[c][t], sizeof(tok[c][t]));
      CUDA_CHECK(cudaMemcpy(d_sm, &h_sm, sizeof(h_sm), cudaMemcpyHostToDevice));
      k_test_tetris_commit<<<1, 32, 0, 0>>>(d_stA, d_sm->masks, 0, 1, 0xFu);
    }

    // Trajectory B (C8 batch): 2 steps of emitted=2 starting at row0=17 and row0=29, with DIFFERENT poisoned draft rows!
    for (int step = 0; step < 2; ++step) {
      std::memset(&h_sm, 0xAA, sizeof(h_sm));  // different poison in rejected draft rows!
      const int r0 = step == 0 ? 17 : 29;
      for (int c = 0; c < 2; ++c)
        for (int t = 0; t < kNumTaps; ++t)
          std::memcpy(h_sm.masks[t][r0 + c], tok[step * 2 + c][t], sizeof(tok[0][0]));
      CUDA_CHECK(cudaMemcpy(d_sm, &h_sm, sizeof(h_sm), cudaMemcpyHostToDevice));
      k_test_tetris_commit<<<1, 32, 0, 0>>>(d_stB, d_sm->masks, r0, 2, 0xFu);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    TetrisSlotState h_stA{}, h_stB{};
    CUDA_CHECK(cudaMemcpy(&h_stA, d_stA, sizeof(h_stA), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_stB, d_stB, sizeof(h_stB), cudaMemcpyDeviceToHost));
    const bool exact = (std::memcmp(&h_stA, &h_stB, sizeof(TetrisSlotState)) == 0) &&
                       (h_stA.obs_tokens == 4u) && (h_stA.count == 4);
    cudaFree(d_stA); cudaFree(d_stB); cudaFree(d_sm);
    if (!exact) {
      std::printf("[FAIL] Suite3(b) tetris_commit_slot BINV=1 causality failed (obs=%u/%u)\n",
                  h_stA.obs_tokens, h_stB.obs_tokens);
      ++fails;
    } else {
      std::printf("[PASS] Suite3(b) tetris_commit_slot BINV=1 causality: 0-byte diff solo(4x1) vs batch(2x2), rejected drafts ignored\n");
    }
  }

  // --- (c) Shared-expert slots beat disjoint-expert slots under identical survival curves + TVD=0.0 perturbation ---
  {
    std::vector<TetrisSlotState> h_st(kMaxSlots);
    for (auto& s : h_st) s.reset();
    auto set_slot_experts = [&](int slot, int base_e0, int base_e1, int base_e2) {
      TetrisSlotState& s = h_st[slot];
      s.obs_tokens = 8u;
      s.count = 3;
      s.head = 3;
      s.valid_taps = 0xFu;
      s.rho_rec = 0.25f;
      s.rho_win = 0.85f;  // high window stickiness so window novelty f_new dominates delta_U!
      int bases[3] = {base_e2, base_e1, base_e0};  // age=2, age=1, age=0 (most recent at idx=2)
      for (int idx = 0; idx < 3; ++idx)
        for (int t = 0; t < kNumTaps; ++t)
          for (int k = 0; k < kTopK; ++k) {
            const int e = (bases[idx] + t * 12 + k) % kNumExperts;
            s.ring[idx][t][e >> 6] |= (1ull << (e & 63));
            s.window[t][e >> 6] |= (1ull << (e & 63));
            if (idx == 2) s.recent[t][e >> 6] |= (1ull << (e & 63));
          }
    };
    // Slot 0 (anchor) & Slot 1 (shared) share ALL experts; Slot 2 (disjoint) has completely disjoint window!
    // Put Slot 0's recent covering Slot 1's ENTIRE window so Slot 1 has f_new == 0.0!
    set_slot_experts(0, 0, 6, 12);
    for (int t = 0; t < kNumTaps; ++t)
      for (int i = 0; i < kMaskWords; ++i) h_st[0].recent[t][i] = h_st[0].window[t][i];
    set_slot_experts(1, 0, 6, 12);     // 100% shared with anchor's recent -> f_new[1] == 0.0!
    set_slot_experts(2, 120, 126, 132); // 0% shared with anchor -> f_new[2] == 1.0!

    const int nsess = 3;
    int h_on[nsess] = {1, 1, 1};
    int h_sl[nsess] = {0, 1, 2};
    int h_cap[nsess] = {5, 5, 5};
    // Slot 1 (shared) and Slot 2 (disjoint) get IDENTICAL survival curves!
    float h_surv[nsess * kMaxDrafts] = {
        0.10f, 0.05f, 0.01f, 0.01f, 0.01f, 0.0f, 0.0f,
        0.78f, 0.72f, 0.66f, 0.60f, 0.54f, 0.0f, 0.0f,
        0.78f, 0.72f, 0.66f, 0.60f, 0.54f, 0.0f, 0.0f,
    };

    TetrisSlotState* d_st = dalloc<TetrisSlotState>(kMaxSlots);
    int* d_on = dalloc<int>(nsess);
    int* d_sl = dalloc<int>(nsess);
    int* d_cap = dalloc<int>(nsess);
    float* d_surv = dalloc<float>(nsess * kMaxDrafts);
    int* d_out = dalloc<int>(nsess);
    TetrisStepStats* d_stats = dalloc<TetrisStepStats>(1);

    CUDA_CHECK(cudaMemcpy(d_st, h_st.data(), h_st.size() * sizeof(TetrisSlotState), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_on, h_on, sizeof(h_on), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sl, h_sl, sizeof(h_sl), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cap, h_cap, sizeof(h_cap), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_surv, h_surv, sizeof(h_surv), cudaMemcpyHostToDevice));

    TetrisParams params{};
    params.stop_kappa = 0.0f;  // isolate pure marginal-efficiency ranking under budget=6 (3 roots + 3 drafts)
    k_test_tetris_alloc<<<1, 32, 0, 0>>>(d_st, nsess, d_on, d_sl, d_cap, d_surv, kMaxDrafts, 6, 0u, 0.05f, params, d_out, d_stats);
    CUDA_CHECK(cudaDeviceSynchronize());

    int h_out[nsess]{};
    CUDA_CHECK(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));

    // TVD=0.0 zero-lookahead perturbation test: overwrite surv[b][alloc[b] + 1 ..] with {NAN, 1.0, 0.0}
    // and assert allocation is 100% bit-identical!
    float h_surv_pert[nsess * kMaxDrafts];
    std::memcpy(h_surv_pert, h_surv, sizeof(h_surv));
    for (int b = 0; b < nsess; ++b) {
      for (int j = h_out[b] + 1; j < kMaxDrafts; ++j)
        h_surv_pert[b * kMaxDrafts + j] = (j % 3 == 0) ? NAN : ((j % 3 == 1) ? 1.0f : 0.0f);
    }
    CUDA_CHECK(cudaMemcpy(d_surv, h_surv_pert, sizeof(h_surv_pert), cudaMemcpyHostToDevice));
    k_test_tetris_alloc<<<1, 32, 0, 0>>>(d_st, nsess, d_on, d_sl, d_cap, d_surv, kMaxDrafts, 6, 0u, 0.05f, params, d_out, d_stats);
    CUDA_CHECK(cudaDeviceSynchronize());
    int h_out_pert[nsess]{};
    CUDA_CHECK(cudaMemcpy(h_out_pert, d_out, sizeof(h_out_pert), cudaMemcpyDeviceToHost));

    const bool novelty_ok = (h_out[1] > h_out[2]) && (h_out[0] + h_out[1] + h_out[2] == 3);
    const bool tvd_ok = (std::memcmp(h_out, h_out_pert, sizeof(h_out)) == 0);
    cudaFree(d_st); cudaFree(d_on); cudaFree(d_sl); cudaFree(d_cap); cudaFree(d_surv); cudaFree(d_out); cudaFree(d_stats);

    if (!novelty_ok || !tvd_ok) {
      std::printf("[FAIL] Suite3(c) novelty/TVD: alloc=[%d,%d,%d] pert=[%d,%d,%d]\n",
                  h_out[0], h_out[1], h_out[2], h_out_pert[0], h_out_pert[1], h_out_pert[2]);
      ++fails;
    } else {
      std::printf("[PASS] Suite3(c) __popcll novelty + TVD=0.0: shared=%d > disjoint=%d (budget=6, pert-invariant!)\n",
                  h_out[1], h_out[2]);
    }
  }

  // --- (d) Deterministic Dinkelbach stop & BATCH_ALLOC_V7 allowed_mask enforcement + latency check ---
  {
    constexpr int S = 8;
    std::vector<TetrisSlotState> h_st(kMaxSlots);
    for (auto& s : h_st) s.reset();
    int h_on[S], h_sl[S], h_cap[S];
    float h_surv_low[S * kMaxDrafts], h_surv_hi[S * kMaxDrafts];
    for (int b = 0; b < S; ++b) {
      h_on[b] = 1;
      h_sl[b] = b;
      h_cap[b] = 5;
      for (int j = 0; j < kMaxDrafts; ++j) {
        h_surv_low[b * kMaxDrafts + j] = 0.08f;  // well below Dinkelbach hurdle
        h_surv_hi[b * kMaxDrafts + j] = 0.99f;   // very high survival to hit allowed_mask ceiling
      }
    }

    TetrisSlotState* d_st = dalloc<TetrisSlotState>(kMaxSlots);
    int* d_on = dalloc<int>(S);
    int* d_sl = dalloc<int>(S);
    int* d_cap = dalloc<int>(S);
    float* d_surv = dalloc<float>(S * kMaxDrafts);
    int* d_out = dalloc<int>(S);
    TetrisStepStats* d_stats = dalloc<TetrisStepStats>(1);

    CUDA_CHECK(cudaMemcpy(d_st, h_st.data(), h_st.size() * sizeof(TetrisSlotState), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_on, h_on, sizeof(h_on), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sl, h_sl, sizeof(h_sl), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cap, h_cap, sizeof(h_cap), cudaMemcpyHostToDevice));

    // D1: Dinkelbach stop with kappa=1.0 vs kappa=0.0 on low survival
    CUDA_CHECK(cudaMemcpy(d_surv, h_surv_low, sizeof(h_surv_low), cudaMemcpyHostToDevice));
    TetrisParams p_on{};
    p_on.stop_kappa = 1.0f;
    k_test_tetris_alloc<<<1, 32, 0, 0>>>(d_st, S, d_on, d_sl, d_cap, d_surv, kMaxDrafts, 32, 0u, 0.01f, p_on, d_out, d_stats);
    CUDA_CHECK(cudaDeviceSynchronize());
    TetrisStepStats st_low{};
    CUDA_CHECK(cudaMemcpy(&st_low, d_stats, sizeof(st_low), cudaMemcpyDeviceToHost));

    TetrisParams p_off = p_on;
    p_off.stop_kappa = 0.0f;
    k_test_tetris_alloc<<<1, 32, 0, 0>>>(d_st, S, d_on, d_sl, d_cap, d_surv, kMaxDrafts, 32, 0u, 0.01f, p_off, d_out, d_stats);
    CUDA_CHECK(cudaDeviceSynchronize());
    TetrisStepStats st_low_off{};
    CUDA_CHECK(cudaMemcpy(&st_low_off, d_stats, sizeof(st_low_off), cudaMemcpyDeviceToHost));

    // D2: BATCH_ALLOC_V7 allowed_mask enforcement on high survival (S=8, budget=40):
    //   mask16 = bits 1..16 (forbids wide64 buckets b>=17, i.e. R<=16)
    //   mask24 = bits 1..18 (allows wide64 up to Rb=24, forbids b>=19)
    CUDA_CHECK(cudaMemcpy(d_surv, h_surv_hi, sizeof(h_surv_hi), cudaMemcpyHostToDevice));
    const uint32_t mask16 = ((1u << 17) - 1u) & ~1u;  // bits 1..16
    const uint32_t mask24 = ((1u << 19) - 1u) & ~1u;  // bits 1..18 (b=17->20, b=18->24)
    k_test_tetris_alloc<<<1, 32, 0, 0>>>(d_st, S, d_on, d_sl, d_cap, d_surv, kMaxDrafts, 40, mask16, 0.01f, p_on, d_out, d_stats);
    CUDA_CHECK(cudaDeviceSynchronize());
    TetrisStepStats st_m16{};
    CUDA_CHECK(cudaMemcpy(&st_m16, d_stats, sizeof(st_m16), cudaMemcpyDeviceToHost));

    k_test_tetris_alloc<<<1, 32, 0, 0>>>(d_st, S, d_on, d_sl, d_cap, d_surv, kMaxDrafts, 40, mask24, 0.01f, p_on, d_out, d_stats);
    CUDA_CHECK(cudaDeviceSynchronize());
    TetrisStepStats st_m24{};
    CUDA_CHECK(cudaMemcpy(&st_m24, d_stats, sizeof(st_m24), cudaMemcpyDeviceToHost));

    // Warm-slot pure GPU latency check via %globaltimer (steady-state 8 warm slots, zero host-launch overhead!)
    for (int b = 0; b < S; ++b) {
      h_st[b].obs_tokens = 8u;
      h_st[b].count = 4;
      h_st[b].head = 0;
      h_st[b].valid_taps = 0xFu;
      h_st[b].rho_rec = 0.45f;
      h_st[b].rho_win = 0.72f;
      for (int t = 0; t < kNumTaps; ++t) {
        h_st[b].recent[t][b % kMaskWords] = 0x3Full << ((b * 6) % 58);
        h_st[b].window[t][b % kMaskWords] = 0xFFFFull << ((b * 4) % 48);
        for (int w = 0; w < kWindowW; ++w) h_st[b].ring[w][t][b % kMaskWords] = h_st[b].recent[t][b % kMaskWords];
      }
    }
    CUDA_CHECK(cudaMemcpy(d_st, h_st.data(), h_st.size() * sizeof(TetrisSlotState), cudaMemcpyHostToDevice));
    uint64_t* d_ns = dalloc<uint64_t>(2);
    // Warmup
    k_test_tetris_alloc<<<1, 32, 0, 0>>>(d_st, S, d_on, d_sl, d_cap, d_surv, kMaxDrafts, 40, mask24, 0.01f, p_on, d_out, d_stats, nullptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int it = 0; it < 200; ++it)
      k_test_tetris_alloc<<<1, 32, 0, 0>>>(d_st, S, d_on, d_sl, d_cap, d_surv, kMaxDrafts, 40, mask24, 0.01f, p_on, d_out, d_stats, d_ns, d_ns + 1);
    CUDA_CHECK(cudaDeviceSynchronize());
    uint64_t h_tm[2] = {};
    CUDA_CHECK(cudaMemcpy(h_tm, d_ns, sizeof(h_tm), cudaMemcpyDeviceToHost));
    const float us_per_call = (float)h_tm[0] / (200.0f * 1000.0f);
    const float cyc_per_call = (float)h_tm[1] / 200.0f;
    cudaFree(d_ns);

    bool bucket_match = true;
    for (int r = 1; r <= kMaxStepRows; ++r) {
      if (detail::spec_body_reg(r) != model::ops::spec_body(r) ||
          detail::spec_body_rows_reg(r) != model::ops::spec_body_rows(r))
        bucket_match = false;
    }
    const bool d_ok = bucket_match &&
                      (st_low.stopped_by_renewal == 1 && st_low.total_rows == S) &&
                      (st_low_off.total_rows == 32) &&
                      (st_m16.total_rows == 16 && st_m16.stopped_by_mask == 1) &&
                      (st_m24.total_rows == 24 && st_m24.stopped_by_mask == 1);

    cudaFree(d_st); cudaFree(d_on); cudaFree(d_sl); cudaFree(d_cap); cudaFree(d_surv); cudaFree(d_out); cudaFree(d_stats);

    if (!d_ok) {
      std::printf("[FAIL] Suite3(d) Dinkelbach/allowed_mask: low=%d(ren=%d) low_off=%d m16=%d(msk=%d) m24=%d(msk=%d)\n",
                  st_low.total_rows, st_low.stopped_by_renewal, st_low_off.total_rows,
                  st_m16.total_rows, st_m16.stopped_by_mask, st_m24.total_rows, st_m24.stopped_by_mask);
      ++fails;
    } else {
      std::printf("[PASS] Suite3(d) Dinkelbach stop (8 vs 32) & allowed_mask (m16->%d, m24->%d) verified (%.2f us / %.0f cyc)\n",
                  st_m16.total_rows, st_m24.total_rows, us_per_call, cyc_per_call);
    }
  }

  return fails;
}

}  // namespace

int main() {
  int fails = 0;

  std::printf("=== Suite 1: Upgraded R=1..16 attn_kernel (DSGB10_DEC_ATTN_V2=1) & ATTN_ELIDE ===\n");
  for (int R : {1, 4, 8, 16}) {
    const int sp = R <= 2 ? 10 : (R <= 4 ? 5 : (R <= 8 ? 3 : 2));
    for (int ctx : {512, 8192}) fails += run_attn_v2_case(R, ctx, sp);
  }
  fails += test_attn_elide_hook();

  std::printf("\n=== Suite 2: Higham CSA2 0-ULP Certified Long-Context Indexer (DSGB10_DEC_CSA2=1) ===\n");
  for (int n : {4096, 8192, 65536, 131072}) {
    for (int R : {1, 4, 16}) {
      fails += run_csa2_case("LongCtx-MultiScale", n, R, false, false);
    }
  }
  fails += run_csa2_case("Adversarial-64K", 65536, 8, true, false);
  fails += run_csa2_case("PartialTail-8217", 8217, 4, true, false);
  fails += run_csa2_case("Layer20-PoolGuard", 16384, 4, false, true);
  fails += run_csa2_case("AllZeroSeed-Fallback", 8192, 4, false, false, true);
  fails += test_csa2_multislot_and_compressor();

  std::printf("\n=== Suite 3: Standalone On-GPU MoE-TETRIS (tetris_gpu.cuh) ===\n");
  fails += test_tetris_gpu();

  std::printf("\n");
  if (fails == 0) {
    std::printf("ALL PHASE 3D ALGORITHMIC & LONG-CONTEXT TESTS PASSED (0 failures)\n");
  } else {
    std::printf("PHASE 3D TESTS FAILED (%d failures)\n", fails);
  }
  return fails ? 1 : 0;
}
