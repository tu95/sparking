// Phase 4B: 100% Lossless Dynamic 2-Branch Micro-Tree Speculative Verification (DDTree, R <= 6) GPU Test Suite.
// Verifies 0-ULP / 0-byte bit-exactness across:
//   Suite 1: Full forward parity (kv_write + compressor_emit + index_dense [dense & CSA2 & L20 pool] +
//            index_dense_blocks + sparse_attn [v1, v2, wide]) on 6-node BFS 2-branch tree vs sequential
//            single-token runs along every branch, across even/odd p0, short/long context, & multi-slot offset!
//   Suite 2: k_tree_commit 0-byte-diff state compaction (ring_kv/sc 40L, ckv/csc/ik/iksc 4 sources,
//            ratio-2 carry_kv/sc, CSA2 max_ksc exact page finalization & partial sentinel, mh 15360 bf16)
//            across every winning branch (count = 1, 2 via alt-d1, 3 via alt-d2, 4 via deepest) & multi-slot!
//   Suite 3: k_tree_verify (greedy + simulated T>0 GSAMPLE Gumbel + o.row/top_id/top_lp/tokens/tetris compaction)
//            and k_tree_build_in (confidence-gated Case A1a/A1b/A2, confident Case B linear, PLD/force/batch bypass).
//   Suite 4: Tree-aware Engram 2/3/4-gram hashing (ddtree::hash_tree_positions) vs sequential engram::hash_positions
//            across p0 in {0, 1, 2, 17}, image-span -1 blocking, and both depth-3 & depth-4 tree topologies.
//   Suite 5: tree.on == 0 (with poisoned metadata) vs tree == nullptr 0-bit diff across all attention/indexer kernels.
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
#include "dspark/dspark.h"
#include "engram/engram.h"
#include "model/config.h"
#include "model/ddtree.cuh"
#include "model/ops.h"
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

template <typename T>
std::vector<T> d2h(const T* d, size_t n) {
  std::vector<T> h(n);
  CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}

template <typename T>
void h2d(T* d, const std::vector<T>& h) {
  CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
}

// ============================================================================
// Suite 1: 0-ULP Forward Attention Parity (kv_write + compressor_emit +
//          index_dense [dense/CSA2/pool] + index_dense_blocks + sparse_attn)
// ============================================================================
struct ForwardCaseCfg {
  const char* name;
  int p0;
  int ratio;
  bool with_pool_reindex;
  bool csa2;
  int nunits;
  int active_unit;
};

int run_suite1_case(const ForwardCaseCfg& cfg) {
  constexpr int R = 6;
  constexpr int kmax = 512;
  constexpr int kpool = 2048;
  const int8_t parents[6] = {-1, 0, 0, 1, 1, 3};  // 0->{1,2}, 1->{3,4}, 3->5
  const attn::TreeMeta h_tree = model::ddtree::build_meta(R, parents);
  const std::vector<std::vector<int>> branches = {{0, 1, 3, 5}, {0, 1, 4}, {0, 2}};

  const int p0 = cfg.p0;
  const int ratio = cfg.ratio;
  const int max_pos = p0 + 16;
  const int unit_cap = (((max_pos / ratio + 64) + 63) & ~63);
  const int nunits = cfg.nunits;
  const int u = cfg.active_unit;
  const int scratch_abs = nunits * unit_cap;
  const size_t total_comp_entries = (size_t)scratch_abs + 8;
  const size_t unit_pg = (size_t)((unit_cap + 63) / 64);
  const int max_scan = std::max(64, ((max_pos / ratio + 64) + 63) & ~63);
  int kstride = ((max_scan + attn::kScoreAlign - 1) / attn::kScoreAlign) * attn::kScoreAlign;
  if (cfg.with_pool_reindex) kstride = std::max(kstride, kpool * 8);

  uint64_t rng = 0xCAFEBABE12345678ull ^ (uint64_t)(p0 * 17 + ratio * 997 + (cfg.csa2 ? 13 : 0) + u * 53);

  // Shared weights
  std::vector<uint16_t> h_kv_norm(attn::kHead), h_c_norm(attn::kHead), h_c_knorm(attn::kIdxDim);
  std::vector<uint16_t> h_c_wk((size_t)attn::kIdxDim * attn::kHead);
  std::vector<float> h_sink(attn::kHeads);
  for (auto& v : h_kv_norm) v = f2bf_host(0.8f + randf(rng, 0.3f));
  for (auto& v : h_c_norm) v = f2bf_host(0.8f + randf(rng, 0.3f));
  for (auto& v : h_c_knorm) v = f2bf_host(0.8f + randf(rng, 0.3f));
  for (auto& v : h_c_wk) v = f2bf_host(randf(rng, 0.15f));
  for (auto& v : h_sink) v = randf(rng, 2.0f);

  // Initial history state [0 .. p0 - 1]
  std::vector<uint8_t> h_wkv0((size_t)nunits * attn::kRing * attn::kHead, 0);
  std::vector<uint8_t> h_wsc0((size_t)nunits * attn::kRing * 16, 127);
  for (size_t i = 0; i < h_wkv0.size(); ++i) {
    const uint8_t b = (uint8_t)(xorshift64(rng) & 0xFFu);
    h_wkv0[i] = (uint8_t)((b & 0x80u) | (b & 0x5Eu));  // strictly finite e4m3
  }
  for (size_t i = 0; i < h_wsc0.size(); ++i) h_wsc0[i] = (uint8_t)(124 + (xorshift64(rng) % 6));

  std::vector<uint8_t> h_ckv0(total_comp_entries * (attn::kHead / 2), 0);
  std::vector<uint8_t> h_csc0(total_comp_entries * 32, 0);
  std::vector<uint8_t> h_ik0(total_comp_entries * (attn::kIdxDim / 2), 0);
  std::vector<uint8_t> h_iksc0(total_comp_entries * 4, 127);
  const int hist_entries = p0 / ratio;
  const size_t e0 = (size_t)u * (size_t)unit_cap;
  for (int j = 0; j < hist_entries; ++j) {
    const size_t ej = e0 + (size_t)j;
    for (int b = 0; b < attn::kHead / 2; ++b) h_ckv0[ej * (attn::kHead / 2) + b] = (uint8_t)(xorshift64(rng) & 0xFFu);
    for (int b = 0; b < 32; ++b) {
      uint8_t s = (uint8_t)(xorshift64(rng) & 0x7Eu);
      if ((s & 0x78u) == 0x78u) s = 0x38u;
      h_csc0[ej * 32 + b] = s;
    }
    for (int b = 0; b < attn::kIdxDim / 2; ++b) h_ik0[ej * (attn::kIdxDim / 2) + b] = (uint8_t)(xorshift64(rng) & 0xFFu);
    // For CSA2 long context, give seed pages [0..2047] high scales & later pages low scales so CSA2 actually prunes!
    const uint8_t sc_base = (cfg.csa2 && j >= 2048 && j < hist_entries - 128) ? 114u : 126u;
    for (int b = 0; b < 4; ++b) h_iksc0[ej * 4 + b] = (uint8_t)(sc_base + (xorshift64(rng) % 3));
  }
  std::vector<float> h_carry_kv0((size_t)nunits * 16 * attn::kHead);
  std::vector<float> h_carry_sc0((size_t)nunits * 16 * attn::kHead);
  for (auto& v : h_carry_kv0) v = randf(rng, 1.2f);
  for (auto& v : h_carry_sc0) v = randf(rng, 1.5f);

  // Per-node inputs for all 6 tree nodes (siblings deliberately distinct!)
  std::vector<uint16_t> h_kv_pre((size_t)R * attn::kHead);
  std::vector<float> h_ckv_proj((size_t)R * attn::kHead), h_cscore((size_t)R * attn::kHead);
  std::vector<uint16_t> h_q((size_t)R * attn::kHeads * attn::kHead);
  std::vector<uint16_t> h_iq((size_t)R * attn::kIdxHeads * attn::kIdxDim);
  std::vector<float> h_wp((size_t)R * attn::kIdxHeads);
  std::vector<uint16_t> h_iq_re((size_t)R * attn::kIdxHeads * attn::kIdxDim);
  std::vector<float> h_wp_re((size_t)R * attn::kIdxHeads);
  for (int r = 0; r < R; ++r) {
    const float amp = 0.7f + 0.4f * (float)r;
    for (int c = 0; c < attn::kHead; ++c) {
      h_kv_pre[(size_t)r * attn::kHead + c] = f2bf_host(randf(rng, amp));
      h_ckv_proj[(size_t)r * attn::kHead + c] =
          (ratio == 1) ? bf2f_host(f2bf_host(randf(rng, amp))) : randf(rng, amp);
      h_cscore[(size_t)r * attn::kHead + c] = randf(rng, 2.0f);
    }
    for (int c = 0; c < attn::kHeads * attn::kHead; ++c)
      h_q[(size_t)r * attn::kHeads * attn::kHead + c] = f2bf_host(randf(rng, 0.8f));
    for (int c = 0; c < attn::kIdxHeads * attn::kIdxDim; ++c) {
      h_iq[(size_t)r * attn::kIdxHeads * attn::kIdxDim + c] = f2bf_host(randf(rng, 0.9f));
      h_iq_re[(size_t)r * attn::kIdxHeads * attn::kIdxDim + c] = f2bf_host(randf(rng, 0.9f));
    }
    for (int h = 0; h < attn::kIdxHeads; ++h) {
      h_wp[(size_t)r * attn::kIdxHeads + h] = bf2f_host(f2bf_host(0.5f + fabsf(randf(rng, 1.2f))));
      h_wp_re[(size_t)r * attn::kIdxHeads + h] = bf2f_host(f2bf_host(0.5f + fabsf(randf(rng, 1.2f))));
    }
  }

  // Device allocations (shared weights + RoPE table)
  float2* d_tab = dalloc<float2>((size_t)max_pos * 32);
  attn::rope_table_build(d_tab, max_pos, true, 0);
  uint16_t* d_kv_norm = dalloc<uint16_t>(h_kv_norm.size());
  uint16_t* d_c_norm = dalloc<uint16_t>(h_c_norm.size());
  uint16_t* d_c_wk = dalloc<uint16_t>(h_c_wk.size());
  uint16_t* d_c_knorm = dalloc<uint16_t>(h_c_knorm.size());
  float* d_sink = dalloc<float>(h_sink.size());
  h2d(d_kv_norm, h_kv_norm); h2d(d_c_norm, h_c_norm); h2d(d_c_wk, h_c_wk); h2d(d_c_knorm, h_c_knorm); h2d(d_sink, h_sink);

  // State buffers
  uint8_t* d_wkv = dalloc<uint8_t>(h_wkv0.size());
  uint8_t* d_wsc = dalloc<uint8_t>(h_wsc0.size());
  uint8_t* d_ckv = dalloc<uint8_t>(h_ckv0.size());
  uint8_t* d_csc = dalloc<uint8_t>(h_csc0.size());
  uint8_t* d_ik = dalloc<uint8_t>(h_ik0.size());
  uint8_t* d_iksc = dalloc<uint8_t>(h_iksc0.size());
  uint8_t* d_max_ksc = dalloc<uint8_t>((size_t)nunits * unit_pg, 0xFF);
  float* d_carry_kv = dalloc<float>(h_carry_kv0.size());
  float* d_carry_sc = dalloc<float>(h_carry_sc0.size());
  float* d_tcarry_kv = dalloc<float>(8 * attn::kHead);
  float* d_tcarry_sc = dalloc<float>(8 * attn::kHead);

  // Inputs & scratch
  uint16_t* d_kv_pre = dalloc<uint16_t>(h_kv_pre.size());
  float* d_ckv_proj = dalloc<float>(h_ckv_proj.size());
  float* d_cscore = dalloc<float>(h_cscore.size());
  uint16_t* d_q = dalloc<uint16_t>(h_q.size());
  uint16_t* d_iq = dalloc<uint16_t>(h_iq.size());
  float* d_wp = dalloc<float>(h_wp.size());
  uint16_t* d_iq_re = dalloc<uint16_t>(h_iq_re.size());
  float* d_wp_re = dalloc<float>(h_wp_re.size());
  int* d_pos = dalloc<int>(R);
  int* d_slot = nunits > 1 ? dalloc<int>(R) : nullptr;
  attn::TreeMeta* d_tree = dalloc<attn::TreeMeta>(1);
  uint16_t* d_keys = dalloc<uint16_t>((size_t)R * kstride);
  uint16_t* d_bkeys = dalloc<uint16_t>((size_t)R * (kstride / 8));
  uint32_t* d_idx_scratch = dalloc<uint32_t>(attn::index_dense_scratch() / sizeof(uint32_t));
  int* d_topk = dalloc<int>((size_t)R * kmax);
  int* d_pool = cfg.with_pool_reindex ? dalloc<int>((size_t)R * kpool) : nullptr;
  int* d_topk_re = cfg.with_pool_reindex ? dalloc<int>((size_t)R * kmax) : nullptr;
  float* d_po = dalloc<float>((size_t)R * 10 * attn::kHeads * attn::kHead);
  float* d_pml = dalloc<float>((size_t)R * 10 * attn::kHeads * 2);
  uint16_t* d_out_v1 = dalloc<uint16_t>((size_t)R * attn::kHeads * attn::kHead);
  uint16_t* d_out_v2 = dalloc<uint16_t>((size_t)R * attn::kHeads * attn::kHead);
  uint16_t* d_out_wide = dalloc<uint16_t>((size_t)R * attn::kHeads * attn::kHead);
  uint16_t* d_out_re = cfg.with_pool_reindex ? dalloc<uint16_t>((size_t)R * attn::kHeads * attn::kHead) : nullptr;

  auto reset_state = [&]() {
    h2d(d_wkv, h_wkv0); h2d(d_wsc, h_wsc0);
    h2d(d_ckv, h_ckv0); h2d(d_csc, h_csc0);
    h2d(d_ik, h_ik0); h2d(d_iksc, h_iksc0);
    h2d(d_carry_kv, h_carry_kv0); h2d(d_carry_sc, h_carry_sc0);
    CUDA_CHECK(cudaMemset(d_max_ksc, 0xFF, (size_t)nunits * unit_pg));
    if (hist_entries > 0) {
      attn::IndexKeys uik{d_ik + e0 * 64, d_iksc + e0 * 4, unit_cap, nullptr, 0, 0,
                          d_max_ksc + (size_t)u * unit_pg, 0, 0};
      attn::index_recompute_max_ksc(uik, 0, hist_entries, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
  };

  auto make_win = [&]() {
    attn::Window w{d_wkv, d_wsc};
    if (nunits > 1) w.slot = d_slot, w.kv_stride = attn::kRing * attn::kHead, w.sc_stride = attn::kRing * 16;
    return w;
  };
  auto make_ckv = [&]() {
    attn::Compressed c{d_ckv, d_csc, unit_cap};
    if (nunits > 1) c.slot = d_slot, c.kv_stride = (size_t)unit_cap * 256, c.sc_stride = (size_t)unit_cap * 32;
    c.scratch_base = scratch_abs;
    return c;
  };
  auto make_ik = [&]() {
    attn::IndexKeys k{d_ik, d_iksc, unit_cap, nullptr, 0, 0, d_max_ksc, 0, scratch_abs};
    if (nunits > 1) {
      k.slot = d_slot;
      k.k_stride = (size_t)unit_cap * 64;
      k.sc_stride = (size_t)unit_cap * 4;
      k.max_ksc_stride = unit_pg;
    }
    return k;
  };
  auto make_carry = [&]() {
    attn::CompressorCarry c{d_carry_kv, d_carry_sc};
    if (nunits > 1) c.slot = d_slot, c.stride = 16 * attn::kHead;
    c.tree_kv = d_tcarry_kv;
    c.tree_score = d_tcarry_sc;
    return c;
  };

  if (d_slot) {
    std::vector<int> hs(R, u);
    h2d(d_slot, hs);
  }
  const attn::CompressorWeights cw{ratio, nullptr, nullptr, d_c_norm, d_c_wk, d_c_knorm};

  // --- 1) Run DDTree parallel forward for all 6 nodes ---
  reset_state();
  const auto max_ksc_before = d2h(d_max_ksc, (size_t)nunits * unit_pg);
  h2d(d_kv_pre, h_kv_pre); h2d(d_ckv_proj, h_ckv_proj); h2d(d_cscore, h_cscore);
  h2d(d_q, h_q); h2d(d_iq, h_iq); h2d(d_wp, h_wp); h2d(d_iq_re, h_iq_re); h2d(d_wp_re, h_wp_re);
  std::vector<int> h_tpos(R);
  for (int r = 0; r < R; ++r) h_tpos[r] = p0 + (int)h_tree.depth[r];
  h2d(d_pos, h_tpos);
  CUDA_CHECK(cudaMemcpy(d_tree, &h_tree, sizeof(h_tree), cudaMemcpyHostToDevice));

  setenv("DSGB10_DEC_CSA2", cfg.csa2 ? "1" : "0", 1);
  if (cfg.csa2) {
    CUDA_CHECK(cudaMemset(d_keys, 0xFF, (size_t)R * kstride * 2));
    CUDA_CHECK(cudaMemset(d_bkeys, 0xFF, (size_t)R * (kstride / 8) * 2));
    attn::index_csa2_stats_reset(0);
  }
  attn::kv_write(d_kv_pre, d_kv_norm, d_pos, d_tab, make_win(), nullptr, R, 0, nullptr, d_tree);
  attn::compressor_emit(d_ckv_proj, ratio > 1 ? d_cscore : nullptr, d_pos, R, cw, make_carry(), d_tab, make_ckv(),
                        make_ik(), nullptr, 0, 0, nullptr, 0, d_tree);
  const attn::IndexSel top_sel{kmax, d_topk, nullptr, kmax};
  const attn::IndexSel pool_sel = cfg.with_pool_reindex ? attn::IndexSel{kpool, d_pool, nullptr, kpool} : attn::IndexSel{};
  attn::index_dense(d_iq, d_wp, d_pos, d_tab, R, ratio, make_ik(), max_scan, d_keys, kstride, d_bkeys, kstride / 8,
                    top_sel, pool_sel, d_idx_scratch, false, 0, -1, d_tree);
  if (cfg.with_pool_reindex) {
    const attn::IndexSel re_sel{kmax, d_topk_re, nullptr, kmax};
    attn::index_dense_blocks(d_iq_re, d_wp_re, d_pos, d_tab, R, ratio, make_ik(), d_pool, kpool, d_keys, kstride,
                             re_sel, d_idx_scratch, false, 0, -1, d_tree);
  }
  const attn::AttnScratch ascr{d_po, d_pml, 10};
  setenv("DSGB10_DEC_ATTN_V2", "0", 1);
  attn::sparse_attn(d_q, d_pos, {}, R, d_tab, make_win(), make_ckv(), d_topk, kmax, d_sink, d_out_v1, 5, ascr, 0,
                    false, nullptr, nullptr, ratio, 0, d_tree);
  setenv("DSGB10_DEC_ATTN_V2", "1", 1);
  attn::sparse_attn(d_q, d_pos, {}, R, d_tab, make_win(), make_ckv(), d_topk, kmax, d_sink, d_out_v2, 5, ascr, 0,
                    false, nullptr, nullptr, ratio, 0, d_tree);
  attn::sparse_attn(d_q, d_pos, {}, R, d_tab, make_win(), make_ckv(), d_topk, kmax, d_sink, d_out_wide, 1, ascr, 0,
                    false, nullptr, nullptr, ratio, 0, d_tree);
  if (cfg.with_pool_reindex) {
    attn::sparse_attn(d_q, d_pos, {}, R, d_tab, make_win(), make_ckv(), d_topk_re, kmax, d_sink, d_out_re, 5, ascr, 0,
                      false, nullptr, nullptr, ratio, 0, d_tree);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto tree_v1 = d2h(d_out_v1, (size_t)R * attn::kHeads * attn::kHead);
  const auto tree_v2 = d2h(d_out_v2, (size_t)R * attn::kHeads * attn::kHead);
  const auto tree_wide = d2h(d_out_wide, (size_t)R * attn::kHeads * attn::kHead);
  const auto tree_re = cfg.with_pool_reindex ? d2h(d_out_re, (size_t)R * attn::kHeads * attn::kHead) : std::vector<uint16_t>{};

  // Verify permanent history (permanent ckv/csc/ik/iksc, carry, max_ksc) was NEVER mutated during tree forward!
  int perm_mut = 0;
  {
    const auto ckv_now = d2h(d_ckv, (size_t)scratch_abs * (attn::kHead / 2));
    const auto csc_now = d2h(d_csc, (size_t)scratch_abs * 32);
    const auto ik_now = d2h(d_ik, (size_t)scratch_abs * (attn::kIdxDim / 2));
    const auto iksc_now = d2h(d_iksc, (size_t)scratch_abs * 4);
    const auto ckv_c = d2h(d_carry_kv, h_carry_kv0.size());
    const auto csc_c = d2h(d_carry_sc, h_carry_sc0.size());
    const auto mk_now = d2h(d_max_ksc, (size_t)nunits * unit_pg);
    if (std::memcmp(ckv_now.data(), h_ckv0.data(), ckv_now.size()) != 0) ++perm_mut;
    if (std::memcmp(csc_now.data(), h_csc0.data(), csc_now.size()) != 0) ++perm_mut;
    if (std::memcmp(ik_now.data(), h_ik0.data(), ik_now.size()) != 0) ++perm_mut;
    if (std::memcmp(iksc_now.data(), h_iksc0.data(), iksc_now.size()) != 0) ++perm_mut;
    if (std::memcmp(ckv_c.data(), h_carry_kv0.data(), ckv_c.size() * 4) != 0) ++perm_mut;
    if (std::memcmp(csc_c.data(), h_carry_sc0.data(), csc_c.size() * 4) != 0) ++perm_mut;
    if (std::memcmp(mk_now.data(), max_ksc_before.data(), mk_now.size()) != 0) ++perm_mut;
  }

  // --- 2) Compare every branch against independent sequential single-token target runs (tree = nullptr) ---
  int diff_v1 = 0, diff_v2 = 0, diff_wide = 0, diff_re = 0;
  constexpr size_t kRowElems = (size_t)attn::kHeads * attn::kHead;
  for (const auto& br : branches) {
    reset_state();
    for (size_t d = 0; d < br.size(); ++d) {
      const int node = br[d];
      const int pos_cur = p0 + (int)d;
      CUDA_CHECK(cudaMemcpy(d_pos, &pos_cur, 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_kv_pre, h_kv_pre.data() + (size_t)node * attn::kHead, attn::kHead * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_ckv_proj, h_ckv_proj.data() + (size_t)node * attn::kHead, attn::kHead * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_cscore, h_cscore.data() + (size_t)node * attn::kHead, attn::kHead * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_q, h_q.data() + (size_t)node * kRowElems, kRowElems * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data() + (size_t)node * attn::kIdxHeads * attn::kIdxDim,
                            attn::kIdxHeads * attn::kIdxDim * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_wp, h_wp.data() + (size_t)node * attn::kIdxHeads, attn::kIdxHeads * 4, cudaMemcpyHostToDevice));
      if (cfg.with_pool_reindex) {
        CUDA_CHECK(cudaMemcpy(d_iq_re, h_iq_re.data() + (size_t)node * attn::kIdxHeads * attn::kIdxDim,
                              attn::kIdxHeads * attn::kIdxDim * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wp_re, h_wp_re.data() + (size_t)node * attn::kIdxHeads, attn::kIdxHeads * 4,
                              cudaMemcpyHostToDevice));
      }
      setenv("DSGB10_DEC_CSA2", "0", 1);  // reference is ALWAYS exact non-CSA2 single-token!
      attn::kv_write(d_kv_pre, d_kv_norm, d_pos, d_tab, make_win(), nullptr, 1, 0);
      attn::compressor_emit(d_ckv_proj, ratio > 1 ? d_cscore : nullptr, d_pos, 1, cw, make_carry(), d_tab, make_ckv(),
                            make_ik(), nullptr, 0, 0);
      attn::index_dense(d_iq, d_wp, d_pos, d_tab, 1, ratio, make_ik(), max_scan, d_keys, kstride, d_bkeys,
                        kstride / 8, top_sel, pool_sel, d_idx_scratch, false, 0);
      if (cfg.with_pool_reindex) {
        const attn::IndexSel re_sel{kmax, d_topk_re, nullptr, kmax};
        attn::index_dense_blocks(d_iq_re, d_wp_re, d_pos, d_tab, 1, ratio, make_ik(), d_pool, kpool, d_keys, kstride,
                                 re_sel, d_idx_scratch, false, 0);
      }
      setenv("DSGB10_DEC_ATTN_V2", "0", 1);
      attn::sparse_attn(d_q, d_pos, {}, 1, d_tab, make_win(), make_ckv(), d_topk, kmax, d_sink, d_out_v1, 5, ascr, 0,
                        false, nullptr, nullptr, ratio, 0);
      setenv("DSGB10_DEC_ATTN_V2", "1", 1);
      attn::sparse_attn(d_q, d_pos, {}, 1, d_tab, make_win(), make_ckv(), d_topk, kmax, d_sink, d_out_v2, 5, ascr, 0,
                        false, nullptr, nullptr, ratio, 0);
      attn::sparse_attn(d_q, d_pos, {}, 1, d_tab, make_win(), make_ckv(), d_topk, kmax, d_sink, d_out_wide, 1, ascr, 0,
                        false, nullptr, nullptr, ratio, 0);
      if (cfg.with_pool_reindex) {
        attn::sparse_attn(d_q, d_pos, {}, 1, d_tab, make_win(), make_ckv(), d_topk_re, kmax, d_sink, d_out_re, 5, ascr,
                          0, false, nullptr, nullptr, ratio, 0);
      }
      CUDA_CHECK(cudaDeviceSynchronize());

      const auto ref_v1 = d2h(d_out_v1, kRowElems);
      const auto ref_v2 = d2h(d_out_v2, kRowElems);
      const auto ref_wide = d2h(d_out_wide, kRowElems);
      for (size_t i = 0; i < kRowElems; ++i) {
        if (tree_v1[(size_t)node * kRowElems + i] != ref_v1[i]) ++diff_v1;
        if (tree_v2[(size_t)node * kRowElems + i] != ref_v2[i]) ++diff_v2;
        if (tree_wide[(size_t)node * kRowElems + i] != ref_wide[i]) ++diff_wide;
      }
      if (cfg.with_pool_reindex) {
        const auto ref_re = d2h(d_out_re, kRowElems);
        for (size_t i = 0; i < kRowElems; ++i)
          if (tree_re[(size_t)node * kRowElems + i] != ref_re[i]) ++diff_re;
      }
    }
  }

  const attn::IndexCsa2Stats st = cfg.csa2 ? attn::index_csa2_stats_read(0) : attn::IndexCsa2Stats{};
  cudaFree(d_tab); cudaFree(d_kv_norm); cudaFree(d_c_norm); cudaFree(d_c_wk); cudaFree(d_c_knorm); cudaFree(d_sink);
  cudaFree(d_wkv); cudaFree(d_wsc); cudaFree(d_ckv); cudaFree(d_csc); cudaFree(d_ik); cudaFree(d_iksc);
  cudaFree(d_max_ksc); cudaFree(d_carry_kv); cudaFree(d_carry_sc); cudaFree(d_tcarry_kv); cudaFree(d_tcarry_sc);
  cudaFree(d_kv_pre); cudaFree(d_ckv_proj); cudaFree(d_cscore); cudaFree(d_q); cudaFree(d_iq); cudaFree(d_wp);
  cudaFree(d_iq_re); cudaFree(d_wp_re); cudaFree(d_pos); if (d_slot) cudaFree(d_slot); cudaFree(d_tree);
  cudaFree(d_keys); cudaFree(d_bkeys); cudaFree(d_idx_scratch); cudaFree(d_topk);
  if (d_pool) cudaFree(d_pool); if (d_topk_re) cudaFree(d_topk_re);
  cudaFree(d_po); cudaFree(d_pml); cudaFree(d_out_v1); cudaFree(d_out_v2); cudaFree(d_out_wide);
  if (d_out_re) cudaFree(d_out_re);

  if (perm_mut || diff_v1 || diff_v2 || diff_wide || diff_re) {
    std::printf("[FAIL] Suite1 (%s): perm_mut=%d diff_v1=%d diff_v2=%d diff_wide=%d diff_re=%d\n",
                cfg.name, perm_mut, diff_v1, diff_v2, diff_wide, diff_re);
    return 1;
  }
  std::printf("[PASS] Suite1 (%s): 0-ULP bit-exact across all 3 branches (v1/v2/wide%s, perm_mut=0%s",
              cfg.name, cfg.with_pool_reindex ? "/pool+reindex" : "", cfg.csa2 ? ", csa2_pruned=" : ")\n");
  if (cfg.csa2) std::printf("%llu/%llu)\n", (unsigned long long)st.pages_pruned, (unsigned long long)st.pages_checked);
  return 0;
}

int run_suite1() {
  int errs = 0;
  errs += run_suite1_case({"short_even_r2", 16, 2, false, false, 1, 0});
  errs += run_suite1_case({"short_odd_r2", 17, 2, false, false, 1, 0});
  errs += run_suite1_case({"short_odd_r1_pool_reindex", 17, 1, true, false, 1, 0});
  errs += run_suite1_case({"long_4097_r1_csa2", 4097, 1, false, true, 1, 0});
  errs += run_suite1_case({"long_8190_r2_csa2_slot1", 8190, 2, false, true, 2, 1});
  return errs;
}

// ============================================================================
// Suite 2: k_tree_commit 0-Byte-Diff Compaction (ring 40L, 4 KV sources,
//          ratio-2 carry, CSA2 max_ksc page finalization, mh 15360 bf16)
// ============================================================================
int run_suite2_case(const char* name, int p0, int nunits, int u) {
  constexpr int R = 6;
  const int8_t parents[6] = {-1, 0, 0, 1, 1, 3};
  const attn::TreeMeta h_tree = model::ddtree::build_meta(R, parents);
  const std::vector<std::vector<int>> win_branches = {
      {0}, {0, 2}, {0, 1, 4}, {0, 1, 3, 5}};
  const int kv_ratios[model::kKvSlots] = {2, 2, 2, 1};
  const int max_pos = p0 + 16;
  const int unit_cap = 256;  // multiple of 64, covers j up to 255
  const int scratch_abs = nunits * unit_cap;
  const size_t total_entries = (size_t)scratch_abs + 8;
  const size_t unit_pg = (size_t)((unit_cap + 63) / 64);

  uint64_t rng = 0xDEADBEEF99887766ull ^ (uint64_t)(p0 * 31 + u * 71);

  // Shared weights & RoPE
  float2* d_tab = dalloc<float2>((size_t)max_pos * 32);
  attn::rope_table_build(d_tab, max_pos, true, 0);
  std::vector<uint16_t> h_kv_norm(attn::kHead), h_c_norm(attn::kHead), h_c_knorm(attn::kIdxDim);
  std::vector<uint16_t> h_c_wk((size_t)attn::kIdxDim * attn::kHead);
  for (auto& v : h_kv_norm) v = f2bf_host(0.9f + randf(rng, 0.2f));
  for (auto& v : h_c_norm) v = f2bf_host(0.9f + randf(rng, 0.2f));
  for (auto& v : h_c_knorm) v = f2bf_host(0.9f + randf(rng, 0.2f));
  for (auto& v : h_c_wk) v = f2bf_host(randf(rng, 0.2f));
  uint16_t* d_kv_norm = dalloc<uint16_t>(h_kv_norm.size());
  uint16_t* d_c_norm = dalloc<uint16_t>(h_c_norm.size());
  uint16_t* d_c_wk = dalloc<uint16_t>(h_c_wk.size());
  uint16_t* d_c_knorm = dalloc<uint16_t>(h_c_knorm.size());
  h2d(d_kv_norm, h_kv_norm); h2d(d_c_norm, h_c_norm); h2d(d_c_wk, h_c_wk); h2d(d_c_knorm, h_c_knorm);

  // Per-layer ring buffers (40 layers) & per-KV-source buffers (4 sources)
  uint8_t *ring_kv[model::kLayers], *ring_sc[model::kLayers];
  uint8_t *ref_rkv[model::kLayers], *ref_rsc[model::kLayers];
  std::vector<std::vector<uint8_t>> init_rkv(model::kLayers), init_rsc(model::kLayers);
  std::vector<std::vector<uint16_t>> h_kv_pre_L(model::kLayers);
  for (int L = 0; L < model::kLayers; ++L) {
    init_rkv[L].resize((size_t)nunits * attn::kRing * attn::kHead);
    init_rsc[L].resize((size_t)nunits * attn::kRing * 16);
    for (auto& v : init_rkv[L]) v = (uint8_t)(xorshift64(rng) & 0x5Eu);
    for (auto& v : init_rsc[L]) v = (uint8_t)(124 + (xorshift64(rng) % 5));
    ring_kv[L] = dalloc<uint8_t>(init_rkv[L].size());
    ring_sc[L] = dalloc<uint8_t>(init_rsc[L].size());
    ref_rkv[L] = dalloc<uint8_t>(init_rkv[L].size());
    ref_rsc[L] = dalloc<uint8_t>(init_rsc[L].size());
    h_kv_pre_L[L].resize((size_t)R * attn::kHead);
    for (auto& v : h_kv_pre_L[L]) v = f2bf_host(randf(rng, 1.0f));
  }

  uint8_t *ckv[4], *csc[4], *ik[4], *iksc[4], *max_ksc[4];
  uint8_t *r_ckv[4], *r_csc[4], *r_ik[4], *r_iksc[4], *r_max_ksc[4];
  float *carry_kv[4], *carry_sc[4], *r_carry_kv[4], *r_carry_sc[4], *tcarry_kv[4], *tcarry_sc[4];
  std::vector<uint8_t> init_ckv[4], init_csc[4], init_ik[4], init_iksc[4];
  std::vector<float> init_car_kv[4], init_car_sc[4], h_proj[4], h_sc[4];
  for (int k = 0; k < 4; ++k) {
    init_ckv[k].resize(total_entries * 256);
    init_csc[k].resize(total_entries * 32);
    init_ik[k].resize(total_entries * 64);
    init_iksc[k].resize(total_entries * 4);
    for (auto& v : init_ckv[k]) v = (uint8_t)(xorshift64(rng) & 0xFFu);
    for (auto& v : init_csc[k]) v = (uint8_t)(xorshift64(rng) & 0x3Eu);
    for (auto& v : init_ik[k]) v = (uint8_t)(xorshift64(rng) & 0xFFu);
    for (auto& v : init_iksc[k]) v = (uint8_t)(122 + (xorshift64(rng) % 7));
    init_car_kv[k].resize((size_t)nunits * 16 * attn::kHead);
    init_car_sc[k].resize((size_t)nunits * 16 * attn::kHead);
    for (auto& v : init_car_kv[k]) v = randf(rng, 1.0f);
    for (auto& v : init_car_sc[k]) v = randf(rng, 1.0f);
    h_proj[k].resize((size_t)R * attn::kHead);
    h_sc[k].resize((size_t)R * attn::kHead);
    for (auto& v : h_proj[k]) v = (kv_ratios[k] == 1) ? bf2f_host(f2bf_host(randf(rng, 1.0f))) : randf(rng, 1.0f);
    for (auto& v : h_sc[k]) v = randf(rng, 1.5f);

    ckv[k] = dalloc<uint8_t>(init_ckv[k].size()); r_ckv[k] = dalloc<uint8_t>(init_ckv[k].size());
    csc[k] = dalloc<uint8_t>(init_csc[k].size()); r_csc[k] = dalloc<uint8_t>(init_csc[k].size());
    ik[k] = dalloc<uint8_t>(init_ik[k].size());   r_ik[k] = dalloc<uint8_t>(init_ik[k].size());
    iksc[k] = dalloc<uint8_t>(init_iksc[k].size()); r_iksc[k] = dalloc<uint8_t>(init_iksc[k].size());
    max_ksc[k] = dalloc<uint8_t>((size_t)nunits * unit_pg, 0xFF);
    r_max_ksc[k] = dalloc<uint8_t>((size_t)nunits * unit_pg, 0xFF);
    carry_kv[k] = dalloc<float>(init_car_kv[k].size()); r_carry_kv[k] = dalloc<float>(init_car_kv[k].size());
    carry_sc[k] = dalloc<float>(init_car_sc[k].size()); r_carry_sc[k] = dalloc<float>(init_car_sc[k].size());
    tcarry_kv[k] = kv_ratios[k] > 1 ? dalloc<float>(8 * attn::kHead) : nullptr;
    tcarry_sc[k] = kv_ratios[k] > 1 ? dalloc<float>(8 * attn::kHead) : nullptr;
  }

  std::vector<uint16_t> h_mh_init((size_t)R * dspark::kMainK);
  for (int r = 0; r < R; ++r)
    for (int i = 0; i < dspark::kMainK; ++i)
      h_mh_init[(size_t)r * dspark::kMainK + i] = (uint16_t)(((r + 1) * 4096 + i) & 0xFFFFu);
  uint16_t* d_mh = dalloc<uint16_t>(h_mh_init.size());

  uint16_t* d_kv_pre = dalloc<uint16_t>((size_t)R * attn::kHead);
  float* d_cproj = dalloc<float>((size_t)R * attn::kHead);
  float* d_cscore = dalloc<float>((size_t)R * attn::kHead);
  int* d_pos = dalloc<int>(R);
  int* d_slot = nunits > 1 ? dalloc<int>(R) : nullptr;
  if (d_slot) { std::vector<int> hs(R, u); h2d(d_slot, hs); }
  model::ops::StepIn* d_in = dalloc<model::ops::StepIn>(1);
  model::ops::SpecState* d_ss = dalloc<model::ops::SpecState>(1);

  model::ddtree::TreeCommitArgs tc{};
  for (int L = 0; L < model::kLayers; ++L) tc.ring_kv0[L] = ring_kv[L], tc.ring_sc0[L] = ring_sc[L];
  tc.ring_kv_stride = attn::kRing * attn::kHead;
  tc.ring_sc_stride = attn::kRing * 16;
  for (int k = 0; k < 4; ++k) {
    tc.ckv0[k] = ckv[k]; tc.csc0[k] = csc[k]; tc.ik0[k] = ik[k]; tc.iksc0[k] = iksc[k];
    tc.max_ksc0[k] = max_ksc[k]; tc.carry_kv0[k] = carry_kv[k]; tc.carry_sc0[k] = carry_sc[k];
    tc.tree_carry_kv[k] = tcarry_kv[k]; tc.tree_carry_sc[k] = tcarry_sc[k];
    tc.kv_cap[k] = unit_cap; tc.kv_ratio[k] = kv_ratios[k];
    tc.kv_scratch_abs[k] = scratch_abs; tc.max_ksc_stride[k] = unit_pg;
  }
  tc.mh = d_mh;
  tc.nunits = nunits;

  int errs = 0;
  for (const auto& path : win_branches) {
    const int count = (int)path.size();
    // Reset both tree and reference states identically
    for (int L = 0; L < model::kLayers; ++L) {
      h2d(ring_kv[L], init_rkv[L]); h2d(ring_sc[L], init_rsc[L]);
      h2d(ref_rkv[L], init_rkv[L]); h2d(ref_rsc[L], init_rsc[L]);
    }
    const size_t e0 = (size_t)u * (size_t)unit_cap;
    for (int k = 0; k < 4; ++k) {
      h2d(ckv[k], init_ckv[k]); h2d(csc[k], init_csc[k]); h2d(ik[k], init_ik[k]); h2d(iksc[k], init_iksc[k]);
      h2d(r_ckv[k], init_ckv[k]); h2d(r_csc[k], init_csc[k]); h2d(r_ik[k], init_ik[k]); h2d(r_iksc[k], init_iksc[k]);
      h2d(carry_kv[k], init_car_kv[k]); h2d(carry_sc[k], init_car_sc[k]);
      h2d(r_carry_kv[k], init_car_kv[k]); h2d(r_carry_sc[k], init_car_sc[k]);
      CUDA_CHECK(cudaMemset(max_ksc[k], 0xFF, (size_t)nunits * unit_pg));
      CUDA_CHECK(cudaMemset(r_max_ksc[k], 0xFF, (size_t)nunits * unit_pg));
      const int hist_j = p0 / kv_ratios[k];
      if (hist_j > 0) {
        attn::IndexKeys tik{ik[k] + e0 * 64, iksc[k] + e0 * 4, unit_cap, nullptr, 0, 0, max_ksc[k] + (size_t)u * unit_pg};
        attn::IndexKeys rik{r_ik[k] + e0 * 64, r_iksc[k] + e0 * 4, unit_cap, nullptr, 0, 0, r_max_ksc[k] + (size_t)u * unit_pg};
        attn::index_recompute_max_ksc(tik, 0, hist_j, 0);
        attn::index_recompute_max_ksc(rik, 0, hist_j, 0);
      }
    }
    h2d(d_mh, h_mh_init);

    // 1) Tree forward (kv_write 40L + compressor_emit 4 sources) + k_tree_commit
    model::ops::StepIn hin{};
    hin.rows = R;
    hin.slot[0] = u;
    hin.tree = h_tree;
    for (int r = 0; r < R; ++r) hin.pos[r] = p0 + (int)h_tree.depth[r];
    CUDA_CHECK(cudaMemcpy(d_in, &hin, sizeof(hin), cudaMemcpyHostToDevice));
    model::ops::SpecState hss{};
    hss.count = count;
    hss.pos0 = p0;
    for (int i = 0; i < 8; ++i) hss.win_path[i] = i < count ? (int8_t)path[i] : (int8_t)-1;
    CUDA_CHECK(cudaMemcpy(d_ss, &hss, sizeof(hss), cudaMemcpyHostToDevice));
    std::vector<int> tpos(R);
    for (int r = 0; r < R; ++r) tpos[r] = hin.pos[r];
    h2d(d_pos, tpos);

    for (int L = 0; L < model::kLayers; ++L) {
      h2d(d_kv_pre, h_kv_pre_L[L]);
      attn::Window w{ring_kv[L], ring_sc[L]};
      if (nunits > 1) w.slot = d_slot, w.kv_stride = attn::kRing * attn::kHead, w.sc_stride = attn::kRing * 16;
      attn::kv_write(d_kv_pre, d_kv_norm, d_pos, d_tab, w, nullptr, R, 0, nullptr, &d_in->tree);
    }
    for (int k = 0; k < 4; ++k) {
      h2d(d_cproj, h_proj[k]);
      h2d(d_cscore, h_sc[k]);
      attn::CompressorWeights cw{kv_ratios[k], nullptr, nullptr, d_c_norm, d_c_wk, d_c_knorm};
      attn::CompressorCarry ca{carry_kv[k], carry_sc[k], d_slot, nunits > 1 ? (size_t)16 * attn::kHead : 0u, tcarry_kv[k], tcarry_sc[k]};
      attn::Compressed cc{ckv[k], csc[k], unit_cap, d_slot, nunits > 1 ? (size_t)unit_cap * 256 : 0,
                          nunits > 1 ? (size_t)unit_cap * 32 : 0, scratch_abs};
      attn::IndexKeys ck{ik[k], iksc[k], unit_cap, d_slot, nunits > 1 ? (size_t)unit_cap * 64 : 0,
                         nunits > 1 ? (size_t)unit_cap * 4 : 0, max_ksc[k], nunits > 1 ? unit_pg : 0, scratch_abs};
      attn::compressor_emit(d_cproj, kv_ratios[k] > 1 ? d_cscore : nullptr, d_pos, R, cw, ca, d_tab, cc, ck,
                            nullptr, 0, 0, nullptr, 0, &d_in->tree);
    }
    model::ddtree::k_tree_commit<<<model::ddtree::kCommitBlocks, 128, 0, 0>>>(d_in, d_ss, tc);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 2) Reference sequential single-token execution along winning branch path[0..count-1]
    for (int d = 0; d < count; ++d) {
      const int node = path[d];
      const int p = p0 + d;
      CUDA_CHECK(cudaMemcpy(d_pos, &p, 4, cudaMemcpyHostToDevice));
      for (int L = 0; L < model::kLayers; ++L) {
        CUDA_CHECK(cudaMemcpy(d_kv_pre, h_kv_pre_L[L].data() + (size_t)node * attn::kHead, attn::kHead * 2, cudaMemcpyHostToDevice));
        attn::Window w{ref_rkv[L], ref_rsc[L]};
        if (nunits > 1) w.slot = d_slot, w.kv_stride = attn::kRing * attn::kHead, w.sc_stride = attn::kRing * 16;
        attn::kv_write(d_kv_pre, d_kv_norm, d_pos, d_tab, w, nullptr, 1, 0);
      }
      for (int k = 0; k < 4; ++k) {
        CUDA_CHECK(cudaMemcpy(d_cproj, h_proj[k].data() + (size_t)node * attn::kHead, attn::kHead * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cscore, h_sc[k].data() + (size_t)node * attn::kHead, attn::kHead * 4, cudaMemcpyHostToDevice));
        attn::CompressorWeights cw{kv_ratios[k], nullptr, nullptr, d_c_norm, d_c_wk, d_c_knorm};
        attn::CompressorCarry ca{r_carry_kv[k], r_carry_sc[k], d_slot, nunits > 1 ? (size_t)16 * attn::kHead : 0u};
        attn::Compressed cc{r_ckv[k], r_csc[k], unit_cap, d_slot, nunits > 1 ? (size_t)unit_cap * 256 : 0,
                            nunits > 1 ? (size_t)unit_cap * 32 : 0};
        attn::IndexKeys ck{r_ik[k], r_iksc[k], unit_cap, d_slot, nunits > 1 ? (size_t)unit_cap * 64 : 0,
                           nunits > 1 ? (size_t)unit_cap * 4 : 0, r_max_ksc[k], nunits > 1 ? unit_pg : 0};
        attn::compressor_emit(d_cproj, kv_ratios[k] > 1 ? d_cscore : nullptr, d_pos, 1, cw, ca, d_tab, cc, ck,
                              nullptr, 0, 0);
      }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // 3) Byte-exact comparison of ALL committed state!
    int ring_diff = 0, comp_diff = 0, carry_diff = 0, mk_diff = 0, mh_diff = 0;
    const size_t rkv_u = (size_t)u * attn::kRing * attn::kHead;
    const size_t rsc_u = (size_t)u * attn::kRing * 16;
    for (int L = 0; L < model::kLayers; ++L) {
      const auto a_kv = d2h(ring_kv[L] + rkv_u, (size_t)attn::kRing * attn::kHead);
      const auto b_kv = d2h(ref_rkv[L] + rkv_u, (size_t)attn::kRing * attn::kHead);
      const auto a_sc = d2h(ring_sc[L] + rsc_u, (size_t)attn::kRing * 16);
      const auto b_sc = d2h(ref_rsc[L] + rsc_u, (size_t)attn::kRing * 16);
      // Compare all history slots [max(0, p0-127) .. p0-1] and all committed slots [p0 .. p0+count-1]
      for (int p = std::max(0, p0 - 127); p < p0 + count; ++p) {
        const int sl = p & (attn::kRing - 1);
        if (std::memcmp(a_kv.data() + (size_t)sl * attn::kHead, b_kv.data() + (size_t)sl * attn::kHead, attn::kHead) != 0)
          ++ring_diff;
        if (std::memcmp(a_sc.data() + (size_t)sl * 16, b_sc.data() + (size_t)sl * 16, 16) != 0)
          ++ring_diff;
      }
    }
    for (int k = 0; k < 4; ++k) {
      const int n_entries = (p0 + count) / kv_ratios[k];
      const auto a_ckv = d2h(ckv[k] + e0 * 256, (size_t)n_entries * 256);
      const auto b_ckv = d2h(r_ckv[k] + e0 * 256, (size_t)n_entries * 256);
      const auto a_csc = d2h(csc[k] + e0 * 32, (size_t)n_entries * 32);
      const auto b_csc = d2h(r_csc[k] + e0 * 32, (size_t)n_entries * 32);
      const auto a_ik = d2h(ik[k] + e0 * 64, (size_t)n_entries * 64);
      const auto b_ik = d2h(r_ik[k] + e0 * 64, (size_t)n_entries * 64);
      const auto a_iksc = d2h(iksc[k] + e0 * 4, (size_t)n_entries * 4);
      const auto b_iksc = d2h(r_iksc[k] + e0 * 4, (size_t)n_entries * 4);
      if (std::memcmp(a_ckv.data(), b_ckv.data(), a_ckv.size()) != 0) ++comp_diff;
      if (std::memcmp(a_csc.data(), b_csc.data(), a_csc.size()) != 0) ++comp_diff;
      if (std::memcmp(a_ik.data(), b_ik.data(), a_ik.size()) != 0) ++comp_diff;
      if (std::memcmp(a_iksc.data(), b_iksc.data(), a_iksc.size()) != 0) ++comp_diff;

      if (kv_ratios[k] > 1) {
        const auto a_car_k = d2h(carry_kv[k] + (size_t)u * 16 * attn::kHead, 16 * attn::kHead);
        const auto b_car_k = d2h(r_carry_kv[k] + (size_t)u * 16 * attn::kHead, 16 * attn::kHead);
        const auto a_car_s = d2h(carry_sc[k] + (size_t)u * 16 * attn::kHead, 16 * attn::kHead);
        const auto b_car_s = d2h(r_carry_sc[k] + (size_t)u * 16 * attn::kHead, 16 * attn::kHead);
        if (std::memcmp(a_car_k.data(), b_car_k.data(), a_car_k.size() * 4) != 0) ++carry_diff;
        if (std::memcmp(a_car_s.data(), b_car_s.data(), a_car_s.size() * 4) != 0) ++carry_diff;
      }

      const auto a_mk = d2h(max_ksc[k] + (size_t)u * unit_pg, unit_pg);
      const auto b_mk = d2h(r_max_ksc[k] + (size_t)u * unit_pg, unit_pg);
      if (std::memcmp(a_mk.data(), b_mk.data(), unit_pg) != 0) ++mk_diff;
    }
    const auto mh_now = d2h(d_mh, (size_t)count * dspark::kMainK);
    for (int d = 0; d < count; ++d) {
      const int src = path[d];
      if (std::memcmp(mh_now.data() + (size_t)d * dspark::kMainK,
                      h_mh_init.data() + (size_t)src * dspark::kMainK, dspark::kMainK * 2) != 0)
        ++mh_diff;
    }

    if (ring_diff || comp_diff || carry_diff || mk_diff || mh_diff) {
      std::printf("[FAIL] Suite2 (%s, count=%d): ring=%d comp=%d carry=%d max_ksc=%d mh=%d\n",
                  name, count, ring_diff, comp_diff, carry_diff, mk_diff, mh_diff);
      ++errs;
    }
  }

  cudaFree(d_tab); cudaFree(d_kv_norm); cudaFree(d_c_norm); cudaFree(d_c_wk); cudaFree(d_c_knorm);
  for (int L = 0; L < model::kLayers; ++L) {
    cudaFree(ring_kv[L]); cudaFree(ring_sc[L]); cudaFree(ref_rkv[L]); cudaFree(ref_rsc[L]);
  }
  for (int k = 0; k < 4; ++k) {
    cudaFree(ckv[k]); cudaFree(csc[k]); cudaFree(ik[k]); cudaFree(iksc[k]); cudaFree(max_ksc[k]);
    cudaFree(r_ckv[k]); cudaFree(r_csc[k]); cudaFree(r_ik[k]); cudaFree(r_iksc[k]); cudaFree(r_max_ksc[k]);
    cudaFree(carry_kv[k]); cudaFree(carry_sc[k]); cudaFree(r_carry_kv[k]); cudaFree(r_carry_sc[k]);
    if (tcarry_kv[k]) cudaFree(tcarry_kv[k]);
    if (tcarry_sc[k]) cudaFree(tcarry_sc[k]);
  }
  cudaFree(d_mh); cudaFree(d_kv_pre); cudaFree(d_cproj); cudaFree(d_cscore); cudaFree(d_pos);
  if (d_slot) cudaFree(d_slot);
  cudaFree(d_in); cudaFree(d_ss);

  if (errs == 0)
    std::printf("[PASS] Suite2 (%s): 0-byte diff across all 4 winning branches (ring40L/ckv/ik/carry/max_ksc/mh)\n", name);
  return errs;
}

int run_suite2() {
  int errs = 0;
  errs += run_suite2_case("p0=62_r1_page63_finalize", 62, 1, 0);
  errs += run_suite2_case("p0=125_r2_page63_finalize_slot1", 125, 2, 1);
  return errs;
}

// ============================================================================
// Suite 3: k_tree_verify (greedy + simulated T>0 GSAMPLE) & k_tree_build_in
// ============================================================================
int run_suite3() {
  int errs = 0;
  constexpr int R = 6;
  const int8_t parents[6] = {-1, 0, 0, 1, 1, 3};
  const attn::TreeMeta h_tree = model::ddtree::build_meta(R, parents);

  model::ops::StepIn* d_in = dalloc<model::ops::StepIn>(1);
  int32_t* d_fb = dalloc<int32_t>(model::kMaxRows);
  model::ops::SampleOut* d_outs = dalloc<model::ops::SampleOut>(model::ops::kOutSlots);
  model::ops::SpecState* d_ss = dalloc<model::ops::SpecState>(1);
  model::tetris::TetrisStepMasks* d_tm = dalloc<model::tetris::TetrisStepMasks>(1);

  // Part A: k_tree_verify across all 4 branches + T>0 deterministic GSAMPLE + tree.on==0
  struct VerCase {
    const char* name;
    int32_t fb[6];
    int want_count;
    int32_t want_bonus;
    int want_path[4];
  };
  // tokens = {100, 201, 202, 301, 302, 401}
  const int32_t toks[6] = {100, 201, 202, 301, 302, 401};
  const VerCase vcases[4] = {
      {"reject_root", {999, 301, 888, 401, 777, 666}, 1, 999, {0, -1, -1, -1}},
      {"win_alt_d1",  {202, 301, 888, 401, 777, 666}, 2, 888, {0, 2, -1, -1}},
      {"win_alt_d2",  {201, 302, 888, 401, 777, 666}, 3, 777, {0, 1, 4, -1}},
      {"win_deepest", {201, 301, 888, 401, 777, 666}, 4, 666, {0, 1, 3, 5}},
  };
  for (const auto& vc : vcases) {
    model::ops::StepIn hin{};
    hin.rows = R;
    hin.step = 2;
    hin.spec = model::ops::kSpecVerify;
    hin.force = -1;
    hin.tree = h_tree;
    for (int r = 0; r < R; ++r) {
      hin.tokens[r] = toks[r];
      hin.pos[r] = 40 + (int)h_tree.depth[r];
    }
    model::ops::SampleOut hout{};
    hout.n_top = 4;
    for (int r = 0; r < R; ++r) {
      hout.row[r] = {vc.fb[r], -0.1f * (float)(r + 1), 5.0f + (float)r, (uint32_t)r};
      for (int i = 0; i < 4; ++i) {
        hout.top_id[r][i] = 1000 * r + i;
        hout.top_lp[r][i] = -0.25f * (float)(r * 4 + i);
      }
    }
    model::tetris::TetrisStepMasks htm{};
    htm.valid_taps = 0xFu;
    for (int t = 0; t < model::tetris::kNumTaps; ++t)
      for (int r = 0; r < R; ++r)
        for (int w = 0; w < model::tetris::kMaskWords; ++w)
          htm.masks[t][r][w] = ((uint64_t)(t + 1) << 40) | ((uint64_t)(r + 1) << 16) | (uint64_t)w;

    CUDA_CHECK(cudaMemcpy(d_in, &hin, sizeof(hin), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fb, vc.fb, R * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_outs + 2, &hout, sizeof(hout), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tm, &htm, sizeof(htm), cudaMemcpyHostToDevice));

    model::ddtree::k_tree_verify<<<1, 32, 0, 0>>>(d_in, d_fb, d_outs, d_ss, d_tm);
    CUDA_CHECK(cudaDeviceSynchronize());

    model::ops::StepIn gin{};
    model::ops::SampleOut gout{};
    model::ops::SpecState gss{};
    model::tetris::TetrisStepMasks gtm{};
    CUDA_CHECK(cudaMemcpy(&gin, d_in, sizeof(gin), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&gout, d_outs + 2, sizeof(gout), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&gss, d_ss, sizeof(gss), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&gtm, d_tm, sizeof(gtm), cudaMemcpyDeviceToHost));

    bool ok = (gout.rows == vc.want_count) && (gout.was_tree == 1) && (gout.pos0 == 40) &&
              (gss.count == vc.want_count) && (gss.bonus == vc.want_bonus) && (gss.pos0 == 40);
    for (int d = 0; d < vc.want_count; ++d) {
      const int src = vc.want_path[d];
      ok &= ((int)gss.win_path[d] == src);
      ok &= (gout.row[d].token == vc.fb[src] && gout.row[d].flags == (uint32_t)src);
      ok &= (gin.tokens[d] == toks[src]);
      for (int i = 0; i < 4; ++i)
        ok &= (gout.top_id[d][i] == 1000 * src + i && gout.top_lp[d][i] == -0.25f * (float)(src * 4 + i));
      for (int t = 0; t < model::tetris::kNumTaps; ++t)
        for (int w = 0; w < model::tetris::kMaskWords; ++w)
          ok &= (gtm.masks[t][d][w] == htm.masks[t][src][w]);
    }
    if (!ok) {
      std::printf("[FAIL] Suite3A k_tree_verify (%s)\n", vc.name);
      ++errs;
    }
  }

  // Simulated T > 0 GSAMPLE=1 deterministic Gumbel draw parity along alt-d2 branch
  {
    const uint64_t seed = 0x1122334455667788ull;
    const float invT = 1.0f / 0.8f;
    // Construct logits at each node over 4 candidate tokens so Gumbel-max hits 201 at root, 302 at node 1, 555 at node 4
    auto gumbel_pick = [&](int pos, const int32_t cands[4], const float lgs[4]) {
      float best = -INFINITY;
      int32_t best_id = -1;
      for (int i = 0; i < 4; ++i) {
        const uint64_t h = model::ops::mix64(seed ^ ((uint64_t)(uint32_t)pos << 32) ^ (uint64_t)(uint32_t)cands[i]);
        const float score = lgs[i] * invT + model::ops::gumbel_noise(h);
        if (score > best || (score == best && cands[i] < best_id)) best = score, best_id = cands[i];
      }
      return best_id;
    };
    const int32_t c0[4] = {201, 202, 500, 501};
    const float l0[4] = {20.f, 0.f, 0.f, 0.f};  // picks 201
    const int32_t c1[4] = {301, 302, 500, 501};
    const float l1[4] = {0.f, 20.f, 0.f, 0.f};  // picks 302
    const int32_t c4[4] = {401, 555, 500, 501};
    const float l4[4] = {0.f, 20.f, 0.f, 0.f};  // picks 555
    const int32_t s_t0 = gumbel_pick(70, c0, l0);
    const int32_t s_t1 = gumbel_pick(71, c1, l1);
    const int32_t s_t2 = gumbel_pick(72, c4, l4);
    int32_t fb_g[6] = {s_t0, s_t1, 900, 901, s_t2, 902};

    model::ops::StepIn hin{};
    hin.rows = R; hin.step = 3; hin.spec = model::ops::kSpecVerify; hin.force = -1; hin.tree = h_tree;
    for (int r = 0; r < R; ++r) { hin.tokens[r] = toks[r]; hin.pos[r] = 70 + (int)h_tree.depth[r]; }
    CUDA_CHECK(cudaMemcpy(d_in, &hin, sizeof(hin), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fb, fb_g, R * 4, cudaMemcpyHostToDevice));
    model::ddtree::k_tree_verify<<<1, 32, 0, 0>>>(d_in, d_fb, d_outs, d_ss, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    model::ops::SpecState gss{};
    CUDA_CHECK(cudaMemcpy(&gss, d_ss, sizeof(gss), cudaMemcpyDeviceToHost));
    if (gss.count != 3 || gss.bonus != s_t2 || gss.win_path[0] != 0 || gss.win_path[1] != 1 || gss.win_path[2] != 4) {
      std::printf("[FAIL] Suite3A T>0 GSAMPLE tree walk parity (count=%d bonus=%d)\n", gss.count, gss.bonus);
      ++errs;
    }
  }

  // Part B: k_tree_build_in confidence gating & topology checks
  int* d_drafts = dalloc<int>(model::ops::kDrafts);
  float* d_surv = dalloc<float>(model::ops::kDrafts);
  dspark::Cand2* d_top2 = dalloc<dspark::Cand2>(model::ops::kDrafts);
  dspark::Cand* d_d2c = dalloc<dspark::Cand>(1);
  const int h_dr[7] = {11, 21, 31, 41, 51, 61, 71};
  const dspark::Cand2 h_t2[7] = {
      {5.0f, 4.5f, 11, 12}, {5.0f, 4.2f, 21, 22}, {5.0f, 3.0f, 31, 32},
      {5.0f, 3.0f, 41, 42}, {5.0f, 3.0f, 51, 52}, {5.0f, 3.0f, 61, 62}, {5.0f, 3.0f, 71, 72}};
  const dspark::Cand h_d2c{4.8f, 29};
  CUDA_CHECK(cudaMemcpy(d_drafts, h_dr, sizeof(h_dr), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_top2, h_t2, sizeof(h_t2), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_d2c, &h_d2c, sizeof(h_d2c), cudaMemcpyHostToDevice));

  auto run_build = [&](const char* cname, int k_lin, float s0, float s1, bool use_d2c, int force, int sbatch,
                       uint8_t want_on, int want_R, const int8_t want_par[6], const int32_t want_tok[6]) {
    model::ops::StepIn hin{};
    hin.step = 5; hin.sbatch = sbatch; hin.force = force; hin.max_drafts = 5; hin.pos_end = 1000;
    model::ops::SpecState hss{};
    hss.bonus = 7; hss.next_rows = 1 + k_lin; hss.next_pos0 = 100; hss.next_tok[0] = 7;
    for (int j = 1; j <= k_lin; ++j) hss.next_tok[j] = 1000 + j;
    model::ops::SampleOut hout{};
    hout.next_rows = hss.next_rows; hout.next_pos0 = 100; hout.tree_on = 0; hout.seq = 0;
    for (int j = 0; j < hss.next_rows; ++j) hout.next_tok[j] = hss.next_tok[j];
    float hs[7] = {s0, s1, 0.3f, 0.2f, 0.1f, 0.05f, 0.01f};
    CUDA_CHECK(cudaMemcpy(d_in, &hin, sizeof(hin), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ss, &hss, sizeof(hss), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_outs + (hin.step % model::ops::kOutSlots), &hout, sizeof(hout), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_surv, hs, sizeof(hs), cudaMemcpyHostToDevice));

    model::ddtree::k_tree_build_in<<<1, 32, 0, 0>>>(d_in, d_ss, d_drafts, d_surv, d_top2, use_d2c ? d_d2c : nullptr,
                                                    d_outs, 0.72f, 0.55f);
    CUDA_CHECK(cudaDeviceSynchronize());

    model::ops::SpecState gss{};
    model::ops::SampleOut gout{};
    CUDA_CHECK(cudaMemcpy(&gss, d_ss, sizeof(gss), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&gout, d_outs + (hin.step % model::ops::kOutSlots), sizeof(gout), cudaMemcpyDeviceToHost));

    bool ok = (gout.seq == hin.step + 1) && (gout.tree_on == want_on) && (gss.next_tree.on == want_on) &&
              (gss.next_rows == want_R) && (gout.next_rows == want_R);
    if (want_on) {
      for (int r = 0; r < want_R; ++r) {
        ok &= (gss.next_tree.parent[r] == want_par[r]) && (gout.tree_parent[r] == want_par[r]) &&
              (gss.next_tok[r] == want_tok[r]) && (gout.next_tok[r] == want_tok[r]);
        if (r > 0) ok &= (gss.next_tree.depth[r] >= gss.next_tree.depth[r - 1]);  // BFS non-decreasing!
      }
    }
    if (!ok) {
      std::printf("[FAIL] Suite3B k_tree_build_in (%s): on=%u R=%d seq=%u\n",
                  cname, gout.tree_on, gss.next_rows, gout.seq);
      ++errs;
    }
  };

  const int8_t p_a1a[6] = {-1, 0, 0, 1, 2, 3};
  const int32_t t_a1a[6] = {7, 11, 12, 21, 29, 31};
  run_build("CaseA1a_d2child", 4, 0.45f, 0.25f, true, -1, 0, 1, 6, p_a1a, t_a1a);

  const int8_t p_a1b[6] = {-1, 0, 0, 1, 1, 3};
  const int32_t t_a1b[6] = {7, 11, 12, 21, 22, 31};
  run_build("CaseA1b_opt1", 4, 0.60f, 0.35f, false, -1, 0, 1, 6, p_a1b, t_a1b);

  const int8_t p_a2[6] = {-1, 0, 1, 1, 2, 4};
  const int32_t t_a2[6] = {7, 11, 21, 22, 31, 41};
  run_build("CaseA2_depth2", 4, 0.85f, 0.50f, false, -1, 0, 1, 6, p_a2, t_a2);

  const int8_t p_none[6] = {};
  const int32_t t_none[6] = {};
  run_build("CaseB_confident", 5, 0.90f, 0.80f, false, -1, 0, 0, 6, p_none, t_none);
  run_build("Bypass_k0",       0, 0.30f, 0.10f, false, -1, 0, 0, 1, p_none, t_none);
  run_build("Bypass_PLD_k10", 10, 0.30f, 0.10f, false, -1, 0, 0, 11, p_none, t_none);
  run_build("Bypass_force",    4, 0.30f, 0.10f, false, 42, 0, 0, 5, p_none, t_none);
  run_build("Bypass_sbatch",   4, 0.30f, 0.10f, false, -1, 1, 0, 5, p_none, t_none);

  cudaFree(d_in); cudaFree(d_fb); cudaFree(d_outs); cudaFree(d_ss); cudaFree(d_tm);
  cudaFree(d_drafts); cudaFree(d_surv); cudaFree(d_top2); cudaFree(d_d2c);
  if (errs == 0)
    std::printf("[PASS] Suite3: k_tree_verify (4 branches + T>0 GSAMPLE) & k_tree_build_in (8 cases) exact\n");
  return errs;
}

// ============================================================================
// Suite 4: Tree-Aware Engram 2/3/4-Gram Hashing (ddtree::hash_tree_positions)
// ============================================================================
int run_suite4() {
  engram::HashMap m;
  m.n_tokens = 2048;
  m.vocab = 1024;
  m.pad = 7;
  m.token_map.resize((size_t)m.n_tokens);
  uint64_t rng = 0x55AA123456789ABFull;
  for (int i = 0; i < m.n_tokens; ++i) m.token_map[i] = (int32_t)(xorshift64(rng) % (uint64_t)m.vocab);
  int64_t cur_p = 10007;
  auto is_prime = [](int64_t x) {
    for (int64_t d = 2; d * d <= x; ++d)
      if (x % d == 0) return false;
    return true;
  };
  for (int l = 0; l < engram::kLayers; ++l) {
    m.layer_ids[l] = (l == 0) ? 1 : 14;
    for (int s = 0; s < engram::kMaxNgram; ++s) m.mult[l][s] = (int64_t)((xorshift64(rng) & 0xFFFFFu) | 1u);
    int64_t off = 0;
    for (int o = 0; o < engram::kOrders; ++o) {
      for (int h = 0; h < engram::kHeads; ++h) {
        while (!is_prime(++cur_p)) {}
        m.prime[l][o][h] = cur_p;
        m.offset[l][o * engram::kHeads + h] = off;
        off += cur_p;
      }
    }
    m.num_embeddings[l] = off;
  }

  const int8_t topos[2][6] = {{-1, 0, 0, 1, 1, 3}, {-1, 0, 1, 1, 2, 4}};
  const int32_t toks[6] = {101, 202, 303, 404, 505, 606};
  const int p0_list[4] = {0, 1, 2, 17};

  int errs = 0;
  for (int ti = 0; ti < 2; ++ti) {
    for (int p0 : p0_list) {
      std::vector<int32_t> hist(p0);
      for (int i = 0; i < p0; ++i) hist[i] = (int32_t)(10 + (i * 37) % 1000);
      if (p0 >= 17) hist[15] = -1;  // inject image-span look-back blocker!

      std::vector<uint32_t> tree_ids((size_t)6 * engram::kLayers * engram::kCols, 0);
      model::ddtree::hash_tree_positions(m, hist.data(), (int)hist.size(), p0, 6, toks, topos[ti], tree_ids.data());

      for (int r = 0; r < 6; ++r) {
        // Reconstruct exact linear sequence from root to node r
        std::vector<int32_t> branch_rev;
        for (int c = r; c >= 0; c = (int)topos[ti][c]) branch_rev.push_back(toks[c]);
        std::reverse(branch_rev.begin(), branch_rev.end());
        std::vector<int32_t> lin = hist;
        for (int32_t t : branch_rev) lin.push_back(t);
        const int64_t pos_r = (int64_t)lin.size() - 1;
        std::vector<uint32_t> ref_ids((size_t)engram::kLayers * engram::kCols, 0);
        engram::hash_positions(m, lin.data(), nullptr, pos_r, 1, ref_ids.data());
        if (std::memcmp(tree_ids.data() + (size_t)r * engram::kLayers * engram::kCols, ref_ids.data(),
                        ref_ids.size() * 4) != 0) {
          std::printf("[FAIL] Suite4 Engram hash mismatch (topo=%d p0=%d r=%d)\n", ti, p0, r);
          ++errs;
        }
      }
    }
  }
  if (errs == 0)
    std::printf("[PASS] Suite4: Tree-aware Engram 2/3/4-gram hashing 0-bit diff across p0={0,1,2,17}, -1 spans & 2 topologies\n");
  return errs;
}

// ============================================================================
// Suite 5: Default Parity (tree.on == 0 with poisoned meta vs tree == nullptr)
// ============================================================================
int run_suite5() {
  constexpr int R = 6, p0 = 23, ratio = 2, kmax = 512;
  const int unit_cap = 128, max_scan = 128;
  const int kstride = attn::kScoreAlign;
  uint64_t rng = 0xABCDEF0123456789ull;

  attn::TreeMeta h_off{};
  std::memset(&h_off, 0x5A, sizeof(h_off));  // poison parent/depth/anc_node!
  h_off.on = 0;                              // disabled!
  attn::TreeMeta* d_off = dalloc<attn::TreeMeta>(1);
  CUDA_CHECK(cudaMemcpy(d_off, &h_off, sizeof(h_off), cudaMemcpyHostToDevice));

  float2* d_tab = dalloc<float2>(64 * 32);
  attn::rope_table_build(d_tab, 64, true, 0);

  std::vector<uint16_t> h_kv_norm(attn::kHead), h_c_norm(attn::kHead), h_c_knorm(attn::kIdxDim);
  std::vector<uint16_t> h_c_wk((size_t)attn::kIdxDim * attn::kHead);
  std::vector<float> h_sink(attn::kHeads);
  for (auto& v : h_kv_norm) v = f2bf_host(0.9f + randf(rng, 0.1f));
  for (auto& v : h_c_norm) v = f2bf_host(0.9f + randf(rng, 0.1f));
  for (auto& v : h_c_knorm) v = f2bf_host(0.9f + randf(rng, 0.1f));
  for (auto& v : h_c_wk) v = f2bf_host(randf(rng, 0.2f));
  for (auto& v : h_sink) v = randf(rng, 1.0f);
  uint16_t* d_kv_norm = dalloc<uint16_t>(h_kv_norm.size());
  uint16_t* d_c_norm = dalloc<uint16_t>(h_c_norm.size());
  uint16_t* d_c_wk = dalloc<uint16_t>(h_c_wk.size());
  uint16_t* d_c_knorm = dalloc<uint16_t>(h_c_knorm.size());
  float* d_sink = dalloc<float>(h_sink.size());
  h2d(d_kv_norm, h_kv_norm); h2d(d_c_norm, h_c_norm); h2d(d_c_wk, h_c_wk); h2d(d_c_knorm, h_c_knorm); h2d(d_sink, h_sink);

  std::vector<uint16_t> h_kv_pre((size_t)R * attn::kHead), h_q((size_t)R * attn::kHeads * attn::kHead);
  std::vector<uint16_t> h_iq((size_t)R * attn::kIdxHeads * attn::kIdxDim);
  std::vector<float> h_ckv_p((size_t)R * attn::kHead), h_csc_p((size_t)R * attn::kHead), h_wp((size_t)R * attn::kIdxHeads);
  for (auto& v : h_kv_pre) v = f2bf_host(randf(rng, 1.0f));
  for (auto& v : h_q) v = f2bf_host(randf(rng, 0.8f));
  for (auto& v : h_iq) v = f2bf_host(randf(rng, 0.8f));
  for (auto& v : h_ckv_p) v = randf(rng, 1.0f);
  for (auto& v : h_csc_p) v = randf(rng, 1.0f);
  for (auto& v : h_wp) v = bf2f_host(f2bf_host(0.5f + fabsf(randf(rng, 1.0f))));
  std::vector<int> h_pos(R);
  for (int r = 0; r < R; ++r) h_pos[r] = p0 + r;

  uint16_t* d_kv_pre = dalloc<uint16_t>(h_kv_pre.size()); h2d(d_kv_pre, h_kv_pre);
  uint16_t* d_q = dalloc<uint16_t>(h_q.size()); h2d(d_q, h_q);
  uint16_t* d_iq = dalloc<uint16_t>(h_iq.size()); h2d(d_iq, h_iq);
  float* d_ckv_p = dalloc<float>(h_ckv_p.size()); h2d(d_ckv_p, h_ckv_p);
  float* d_csc_p = dalloc<float>(h_csc_p.size()); h2d(d_csc_p, h_csc_p);
  float* d_wp = dalloc<float>(h_wp.size()); h2d(d_wp, h_wp);
  int* d_pos = dalloc<int>(R); h2d(d_pos, h_pos);

  uint8_t* wkv[2]; uint8_t* wsc[2]; uint8_t* ckv[2]; uint8_t* csc[2]; uint8_t* ik[2]; uint8_t* iksc[2];
  float* car_k[2]; float* car_s[2]; uint16_t* out[2];
  for (int i = 0; i < 2; ++i) {
    wkv[i] = dalloc<uint8_t>(attn::kRing * attn::kHead, 0x22);
    wsc[i] = dalloc<uint8_t>(attn::kRing * 16, 127);
    ckv[i] = dalloc<uint8_t>((unit_cap + 8) * 256, 0x33);
    csc[i] = dalloc<uint8_t>((unit_cap + 8) * 32, 0x38);
    ik[i] = dalloc<uint8_t>((unit_cap + 8) * 64, 0x44);
    iksc[i] = dalloc<uint8_t>((unit_cap + 8) * 4, 127);
    car_k[i] = dalloc<float>(16 * attn::kHead);
    car_s[i] = dalloc<float>(16 * attn::kHead);
    out[i] = dalloc<uint16_t>((size_t)R * attn::kHeads * attn::kHead);
  }
  uint16_t* d_keys = dalloc<uint16_t>((size_t)R * kstride);
  uint16_t* d_bkeys = dalloc<uint16_t>((size_t)R * (kstride / 8));
  uint32_t* d_iscr = dalloc<uint32_t>(attn::index_dense_scratch() / sizeof(uint32_t));
  int* d_topk = dalloc<int>((size_t)R * kmax);
  float* d_po = dalloc<float>((size_t)R * 10 * attn::kHeads * attn::kHead);
  float* d_pml = dalloc<float>((size_t)R * 10 * attn::kHeads * 2);

  const attn::CompressorWeights cw{ratio, nullptr, nullptr, d_c_norm, d_c_wk, d_c_knorm};
  setenv("DSGB10_DEC_CSA2", "0", 1);
  setenv("DSGB10_DEC_ATTN_V2", "1", 1);
  for (int i = 0; i < 2; ++i) {
    const attn::TreeMeta* tm = (i == 0) ? nullptr : d_off;
    attn::Window w{wkv[i], wsc[i]};
    attn::Compressed cc{ckv[i], csc[i], unit_cap, nullptr, 0, 0, unit_cap};
    attn::IndexKeys ck{ik[i], iksc[i], unit_cap, nullptr, 0, 0, nullptr, 0, unit_cap};
    attn::CompressorCarry ca{car_k[i], car_s[i]};
    attn::kv_write(d_kv_pre, d_kv_norm, d_pos, d_tab, w, nullptr, R, 0, nullptr, tm);
    attn::compressor_emit(d_ckv_p, d_csc_p, d_pos, R, cw, ca, d_tab, cc, ck, nullptr, 0, 0, nullptr, 0, tm);
    attn::index_dense(d_iq, d_wp, d_pos, d_tab, R, ratio, ck, max_scan, d_keys, kstride, d_bkeys, kstride / 8,
                      {kmax, d_topk, nullptr, kmax}, {}, d_iscr, false, 0, -1, tm);
    attn::sparse_attn(d_q, d_pos, {}, R, d_tab, w, cc, d_topk, kmax, d_sink, out[i], 5, {d_po, d_pml, 10}, 0,
                      false, nullptr, nullptr, ratio, 0, tm);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  int diff = 0;
  if (d2h(wkv[0], attn::kRing * attn::kHead) != d2h(wkv[1], attn::kRing * attn::kHead)) ++diff;
  if (d2h(wsc[0], attn::kRing * 16) != d2h(wsc[1], attn::kRing * 16)) ++diff;
  if (d2h(ckv[0], (unit_cap + 8) * 256) != d2h(ckv[1], (unit_cap + 8) * 256)) ++diff;
  if (d2h(ik[0], (unit_cap + 8) * 64) != d2h(ik[1], (unit_cap + 8) * 64)) ++diff;
  if (d2h(car_k[0], 16 * attn::kHead) != d2h(car_k[1], 16 * attn::kHead)) ++diff;
  if (d2h(out[0], (size_t)R * attn::kHeads * attn::kHead) != d2h(out[1], (size_t)R * attn::kHeads * attn::kHead)) ++diff;

  cudaFree(d_off); cudaFree(d_tab); cudaFree(d_kv_norm); cudaFree(d_c_norm); cudaFree(d_c_wk);
  cudaFree(d_c_knorm); cudaFree(d_sink); cudaFree(d_kv_pre); cudaFree(d_q); cudaFree(d_iq);
  cudaFree(d_ckv_p); cudaFree(d_csc_p); cudaFree(d_wp); cudaFree(d_pos);
  for (int i = 0; i < 2; ++i) {
    cudaFree(wkv[i]); cudaFree(wsc[i]); cudaFree(ckv[i]); cudaFree(csc[i]); cudaFree(ik[i]); cudaFree(iksc[i]);
    cudaFree(car_k[i]); cudaFree(car_s[i]); cudaFree(out[i]);
  }
  cudaFree(d_keys); cudaFree(d_bkeys); cudaFree(d_iscr); cudaFree(d_topk); cudaFree(d_po); cudaFree(d_pml);

  if (diff) {
    std::printf("[FAIL] Suite5: tree.on==0 vs tree==nullptr mismatch (diff=%d)\n", diff);
    return 1;
  }
  std::printf("[PASS] Suite5: tree.on==0 (poisoned meta) vs tree==nullptr 0-bit diff across all kernels\n");
  return 0;
}

}  // namespace

int main() {
  int errs = 0;
  std::printf("=== Phase 4B DDTree 0-ULP GPU Verification Suite ===\n");
  errs += run_suite1();
  errs += run_suite2();
  errs += run_suite3();
  errs += run_suite4();
  errs += run_suite5();
  if (errs == 0) {
    std::printf("=== ALL PHASE 4B DDTREE SUITES PASSED (0 ERRORS) ===\n");
    return 0;
  }
  std::printf("=== PHASE 4B DDTREE FAILED (%d ERRORS) ===\n", errs);
  return 1;
}
