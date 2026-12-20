// Phase 4B: 100% Lossless Dynamic 2-Branch Micro-Tree Speculative Verification (DDTree, R <= 6).
// Env-gated via DSGB10_DDTREE=1 (default 0 -> tree.on == 0 always, zero overhead & bit-exact linear).
// Keeps all DDTree kernels & helpers out of spec.cu to avoid merge conflicts with PLD / batch worktrees.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>

#include "attn/attn.h"
#include "dspark/dspark.h"
#include "engram/engram.h"
#include "model/config.h"
#include "model/ops.h"
#include "model/tetris_gpu.cuh"

namespace model::ddtree {

inline int mode() {
  static const int m = [] {
    const char* e = std::getenv("DSGB10_DDTREE");
    return (e && *e) ? std::atoi(e) : 0;
  }();
  return m;
}

inline bool enabled() {
  return mode() != 0;
}

inline float margin() {
  static const float mg = [] {
    const char* e = std::getenv("DSGB10_DDTREE_MARGIN");
    return (e && *e) ? (float)std::atof(e) : 1.02f;
  }();
  return mg;
}

inline float thresh() {
  static const float th = [] {
    const char* e = std::getenv("DSGB10_DDTREE_THRESH");
    return (e && *e) ? (float)std::atof(e) : 0.72f;
  }();
  return th;
}

inline bool d2child_on() {
  static const bool on = [] {
    const char* e = std::getenv("DSGB10_DDTREE_D2CHILD");
    return e && *e && std::atoi(e) != 0;
  }();
  return on;
}

inline float d2child_thresh() {
  static const float th = [] {
    const char* e = std::getenv("DSGB10_DDTREE_D2THRESH");
    return (e && *e) ? (float)std::atof(e) : 0.55f;
  }();
  return th;
}

// Builds BFS-ordered TreeMeta from parents[0..R-1] (parents[0] = -1; 0 <= parents[r] < r for r >= 1).
__host__ __device__ __forceinline__ attn::TreeMeta build_meta(int R, const int8_t* parents) {
  attn::TreeMeta t{};
  t.on = 1;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    t.parent[r] = -1;
    t.depth[r] = 0;
#pragma unroll
    for (int d = 0; d < 8; ++d) t.anc_node[r][d] = -1;
  }
  for (int r = 0; r < R && r < 8; ++r) {
    const int p = (r == 0) ? -1 : (int)parents[r];
    t.parent[r] = (int8_t)p;
    if (p < 0) {
      t.depth[r] = 0;
      t.anc_node[r][0] = (int8_t)r;
    } else {
      const int dep = (int)t.depth[p] + 1;
      t.depth[r] = (int8_t)dep;
      for (int d = 0; d < dep; ++d) t.anc_node[r][d] = t.anc_node[p][d];
      t.anc_node[r][dep] = (int8_t)r;
    }
  }
  return t;
}

#ifdef __CUDACC__

__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t scale_word_max(uint32_t w) {
  uint32_t m = 0u;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const uint32_t s = (w >> (8 * b)) & 0xFFu;
    m = max(m, s < 160u ? s : 255u);
  }
  return m;
}

// Hook called inside k_spec_in after standard linear layout of tokens/pos.
// When ss->next_tree.on == 1, installs TreeMeta and sets BFS logical positions pos[r] = p0 + depth[r].
__device__ __forceinline__ void spec_in_apply(ops::StepIn* d, const ops::SpecState* ss) {
  if (d->spec == ops::kSpecVerify) {
    d->tree = ss->next_tree;
    if (d->tree.on) {
      const int R = ss->next_rows;
      const int p0 = ss->next_pos0;
      const int d_last = R > 0 ? (int)d->tree.depth[R - 1] : 0;
      for (int r = 0; r < kMaxRows; ++r) {
        d->pos[r] = r < R ? (p0 + (int)d->tree.depth[r]) : (p0 + d_last);
      }
    }
  } else {
    d->tree.on = 0;
  }
}

// Exact tree walk verification (identical for greedy T == 0 AND sampled T > 0 Gumbel / GSAMPLE / inverse-CDF).
// Runs right after ops::sample (+ optional Mode-2 cert fallback), before k_tree_commit / k_pld_record / draft::accept.
// Compacts o.row, o.top_id, o.top_lp, in->tokens, and optional tetris_masks in-place along the winning path.
static __global__ void __launch_bounds__(32)
k_tree_verify(ops::StepIn* in, const int32_t* fb, ops::SampleOut* outs, ops::SpecState* ss,
              tetris::TetrisStepMasks* tetris_masks) {
  if (threadIdx.x != 0) return;
  ops::SampleOut& o = outs[in->step % ops::kOutSlots];
  if (!in->tree.on) {
    o.was_tree = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss->win_path[i] = (int8_t)i;
    return;
  }
  const int R = in->rows;
  int8_t path[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) path[i] = -1;
  int cur = 0;
  path[0] = 0;
  int count = 1;
  int32_t bonus = fb[0];
  for (;;) {
    const int32_t t = fb[cur];
    int next_c = -1;
    for (int c = cur + 1; c < R; ++c) {
      if ((int)in->tree.parent[c] == cur && in->tokens[c] == t) {
        next_c = c;
        break;
      }
    }
    if (next_c >= 0) {
      path[count++] = (int8_t)next_c;
      cur = next_c;
    } else {
      bonus = t;
      break;
    }
  }
  // BFS order guarantees path[d] >= d for every d in [0, count), so ascending compaction has zero overwrite hazard.
  const int nt = o.n_top;
  for (int d = 0; d < count; ++d) {
    const int src = (int)path[d];
    if (src != d) {
      o.row[d] = o.row[src];
      for (int i = 0; i < nt; ++i) {
        o.top_id[d][i] = o.top_id[src][i];
        o.top_lp[d][i] = o.top_lp[src][i];
      }
      in->tokens[d] = in->tokens[src];
      if (tetris_masks) {
        for (int t = 0; t < tetris::kNumTaps; ++t)
          for (int w = 0; w < tetris::kMaskWords; ++w)
            tetris_masks->masks[t][d][w] = tetris_masks->masks[t][src][w];
      }
    }
  }
  o.rows = count;
  o.pos0 = in->pos[0];
  o.step_rows = R;
  o.was_tree = 1;
  ss->count = count;
  ss->pos0 = in->pos[0];
  ss->bonus = in->force >= 0 ? in->force : bonus;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss->win_path[i] = path[i];
}

// Single-launch state compaction for DDTree (59 CTAs x 128 threads):
//   CTAs [0, 40)  : window ring_kv / ring_sc compaction (SMEM-staged, zero overwrite hazard)
//   CTAs [40, 44) : KV sources {L2, L8, L14, L20}: ratio-2 carry commit + scratch->permanent ckv/csc/ik/iksc + max_ksc
//   CTAs [44, 59) : DSpark main_hidden (mh) compaction across 15 CTAs (1920 uint4s = 30720 B/row, SMEM-staged)
constexpr int kCommitMhCtas = 15;
constexpr int kCommitBlocks = kLayers + kKvSlots + kCommitMhCtas;  // 40 + 4 + 15 = 59
static_assert((dspark::kMainK * 2) == kCommitMhCtas * 128 * 16, "mh compaction geometry");

struct TreeCommitArgs {
  uint8_t* ring_kv0[kLayers];
  uint8_t* ring_sc0[kLayers];
  size_t ring_kv_stride;
  size_t ring_sc_stride;
  uint8_t* ckv0[kKvSlots];
  uint8_t* csc0[kKvSlots];
  uint8_t* ik0[kKvSlots];
  uint8_t* iksc0[kKvSlots];
  uint8_t* max_ksc0[kKvSlots];
  float* carry_kv0[kKvSlots];
  float* carry_sc0[kKvSlots];
  float* tree_carry_kv[kKvSlots];
  float* tree_carry_sc[kKvSlots];
  int kv_cap[kKvSlots];
  int kv_ratio[kKvSlots];
  int kv_scratch_abs[kKvSlots];
  size_t max_ksc_stride[kKvSlots];
  uint16_t* mh;
  int nunits;
};

static __global__ void __launch_bounds__(128)
k_tree_commit(const ops::StepIn* in, const ops::SpecState* ss, TreeCommitArgs a) {
  if (!in->tree.on) return;
  const int count = ss->count;
  const int p0 = ss->pos0;
  const int u = (a.nunits > 1) ? in->slot[0] : 0;
  const int b = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;

  // Shared staging buffer (12 KiB): reused by Group 1 (ring) and Group 3 (mh).
  __shared__ uint4 sm_buf[6][128];

  if (b < kLayers) {
    // Group 1: Window ring compaction across all 40 layers.
    if (count <= 1 || !a.ring_kv0[b] || !a.ring_sc0[b]) return;
    uint8_t* rkv = a.ring_kv0[b] + (size_t)u * a.ring_kv_stride;
    uint8_t* rsc = a.ring_sc0[b] + (size_t)u * a.ring_sc_stride;
    uint32_t(*sm_kv)[128] = reinterpret_cast<uint32_t(*)[128]>(sm_buf);  // bytes [0, 3072)
    uint8_t(*sm_sc)[16] = reinterpret_cast<uint8_t(*)[16]>(sm_buf + 2);  // bytes [4096, 4192)
    for (int d = 0; d < count; ++d) {
      const int src_slot = (p0 + (int)ss->win_path[d]) & (attn::kRing - 1);
      sm_kv[d][tid] = reinterpret_cast<const uint32_t*>(rkv + (size_t)src_slot * kHead)[tid];
      if (tid < 16) sm_sc[d][tid] = rsc[(size_t)src_slot * 16 + tid];
    }
    __syncthreads();
    for (int d = 0; d < count; ++d) {
      const int dst_slot = (p0 + d) & (attn::kRing - 1);
      reinterpret_cast<uint32_t*>(rkv + (size_t)dst_slot * kHead)[tid] = sm_kv[d][tid];
      if (tid < 16) rsc[(size_t)dst_slot * 16 + tid] = sm_sc[d][tid];
    }
    return;
  }

  if (b < kLayers + kKvSlots) {
    // Group 2: Compressed KV, Index Keys, ratio-2 carry, and CSA2 max_ksc across the 4 KV sources.
    const int k = b - kLayers;
    if (!a.ckv0[k]) return;
    const int ratio = a.kv_ratio[k];
    const int cap = a.kv_cap[k];
    const int s_abs = a.kv_scratch_abs[k] > 0 ? a.kv_scratch_abs[k] : cap;
    const size_t e0 = (size_t)u * (size_t)cap;

    // 1. Commit ratio-2 carry staging for winning branch positions p0 .. p0 + count - 1.
    if (ratio > 1 && a.carry_kv0[k] && a.carry_sc0[k] && a.tree_carry_kv[k] && a.tree_carry_sc[k]) {
      float* dst_ckv = a.carry_kv0[k] + (size_t)u * (16 * kHead);
      float* dst_csc = a.carry_sc0[k] + (size_t)u * (16 * kHead);
      for (int d = 0; d < count; ++d) {
        const int r = (int)ss->win_path[d];
        const int slot = (p0 + d) & 15;
        for (int c = tid; c < kHead; c += 128) {
          dst_ckv[(size_t)slot * kHead + c] = a.tree_carry_kv[k][(size_t)r * kHead + c];
          dst_csc[(size_t)slot * kHead + c] = a.tree_carry_sc[k][(size_t)r * kHead + c];
        }
      }
    }

    // 2. Phase A: Copy winning compressed entries from scratch [s_abs + r] -> permanent [e0 + p / ratio].
    for (int d = 0; d < count; ++d) {
      const int p = p0 + d;
      if ((p + 1) % ratio != 0) continue;
      const int r = (int)ss->win_path[d];
      const size_t src_e = (size_t)(s_abs + r);
      const size_t dst_e = e0 + (size_t)(p / ratio);
      if (tid < 64) {
        reinterpret_cast<uint32_t*>(a.ckv0[k] + dst_e * 256)[tid] =
            reinterpret_cast<const uint32_t*>(a.ckv0[k] + src_e * 256)[tid];
      }
      if (tid < 8) {
        reinterpret_cast<uint32_t*>(a.csc0[k] + dst_e * 32)[tid] =
            reinterpret_cast<const uint32_t*>(a.csc0[k] + src_e * 32)[tid];
      }
      if (tid < 16) {
        reinterpret_cast<uint32_t*>(a.ik0[k] + dst_e * 64)[tid] =
            reinterpret_cast<const uint32_t*>(a.ik0[k] + src_e * 64)[tid];
      }
      if (tid == 0) {
        reinterpret_cast<uint32_t*>(a.iksc0[k])[dst_e] =
            reinterpret_cast<const uint32_t*>(a.iksc0[k])[src_e];
      }
    }
    __syncthreads();

    // 3. Phase B & C: Update CSA2 max_ksc (255u for incomplete pages, exact 64-entry max on page completion).
    if (a.max_ksc0[k]) {
      uint8_t* mk = a.max_ksc0[k] + (size_t)u * a.max_ksc_stride[k];
      if (tid == 0) {
        for (int d = 0; d < count; ++d) {
          const int p = p0 + d;
          if ((p + 1) % ratio != 0) continue;
          const int j = p / ratio;
          if ((j & 63) != 63) mk[j >> 6] = 255u;
        }
      }
      __syncthreads();
      if (tid < 32) {
        const uint32_t* sc32_base = reinterpret_cast<const uint32_t*>(a.iksc0[k]) + e0;
        for (int d = 0; d < count; ++d) {
          const int p = p0 + d;
          if ((p + 1) % ratio != 0) continue;
          const int j = p / ratio;
          if ((j & 63) != 63) continue;
          const int pg = j >> 6;
          const uint32_t* sc32 = sc32_base + (size_t)pg * 64;
          // Normal coherent L1 loads (NOT __ldg) so Phase A writes in this CTA are observed coherently.
          uint32_t m = max(scale_word_max(sc32[tid]), scale_word_max(sc32[tid + 32]));
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
          if (tid == 0) mk[pg] = (uint8_t)m;
        }
      }
    }
    return;
  }

  // Group 3: Compact DSpark main_hidden mh[path[d]] -> mh[d] across 15 CTAs (SMEM-staged).
  if (!a.mh || count <= 1) return;
  const int blk = b - (kLayers + kKvSlots);
  const int v = blk * 128 + tid;
  for (int d = 0; d < count; ++d) {
    const int src = (int)ss->win_path[d];
    sm_buf[d][tid] = reinterpret_cast<const uint4*>(a.mh + (size_t)src * dspark::kMainK)[v];
  }
  __syncthreads();
  for (int d = 0; d < count; ++d) {
    reinterpret_cast<uint4*>(a.mh + (size_t)d * dspark::kMainK)[v] = sm_buf[d][tid];
  }
}

// Dynamic confidence-gated 2-branch micro-tree builder (R <= 6, BFS-ordered).
// Runs right after k_spec_next(..., defer_pub=1) when DSGB10_DDTREE=1, and publishes o.seq.
// Preserves linear k_spec_next choice untouched on confident steps, k_lin == 0, or PLD-extended k_lin > 5.
static __global__ void __launch_bounds__(32)
k_tree_build_in(const ops::StepIn* in, ops::SpecState* ss, const int* drafts, const float* surv,
                const dspark::Cand2* top2, const dspark::Cand* d2child, ops::SampleOut* outs,
                float thresh, float d2_thresh, int tree_mode = 1, float margin = 1.02f) {
  if (threadIdx.x != 0) return;
  ops::SampleOut& o = outs[in->step % ops::kOutSlots];
  const int k_lin = ss->next_rows - 1;
  const int P = ss->next_pos0;
  const int rem = in->pos_end - P;
  auto valid_tok = [](int32_t t) { return t >= 0 && t < kVocab; };

  if (tree_mode >= 2) {
    // Mode 3 (Auto-Sampled Compact DDTree): activate only when temperature > 0 so T==0 greedy keeps
    // 100% linear exact-SHA trajectories (+14.6% qeval, 0% code drift) while T>0 sampling gets full 2-branch lift.
    if (tree_mode == 3 && !(in->samp[0].temperature > 0.f)) {
      __threadfence_system();
      st_release_sys_u32(&o.seq, in->step + 1);
      return;
    }
    // Cost-optimal compact 2-branch micro-tree selector (R = 3..6): maximizes E[tokens] / step_ms[R - 1]
    // over {linear, T3, T4, T4_d2, T5, T5_d2, T5_both, T6, T6_d2} using exact logit margin v1 - v2.
    if (!in->sbatch && in->force < 0 && top2 != nullptr && k_lin >= 0 && k_lin <= 5 && in->max_drafts >= 2 &&
        rem >= 3) {
      float ms[6];
      const bool have_ms = (in->step_ms[0] > 0.f && in->step_ms[5] > in->step_ms[0]);
      const float def_ms[6] = {18.5f, 21.3f, 24.2f, 27.1f, 30.1f, 33.1f};
      for (int i = 0; i < 6; ++i) ms[i] = have_ms ? in->step_ms[i] : def_ms[i];

      const float s0 = fmaxf(0.f, fminf(1.f, surv[0]));
      const float s1 = (in->max_drafts >= 2) ? fmaxf(0.f, fminf(s0, surv[1])) : 0.f;
      const float s2 = (in->max_drafts >= 3) ? fmaxf(0.f, fminf(s1, surv[2])) : 0.f;
      const float s3 = (in->max_drafts >= 4) ? fmaxf(0.f, fminf(s2, surv[3])) : 0.f;

      const int32_t t0 = ss->bonus;
      const int32_t t1a = drafts[0];
      const int32_t t1b = (top2[0].id1 == t1a) ? top2[0].id2 : top2[0].id1;
      const int32_t t2a = drafts[1];
      const int32_t t2b = (top2[1].id1 == t2a) ? top2[1].id2 : top2[1].id1;
      const int32_t t3a = drafts[2];
      const int32_t t4a = drafts[3];

      const bool ok1 = valid_tok(t1a) && valid_tok(t1b) && t1b != t1a;
      const bool ok2 = valid_tok(t2a) && valid_tok(t2b) && t2b != t2a;

      // Conservative top-2 acceptance probability from DSpark logit gap dv = v1 - v2.
      // When Gumbel flipped drafts[0] to id2, t1b is id1 (dv = 0).
      const float dv1 = (top2[0].id1 == t1a) ? fmaxf(0.f, top2[0].v1 - top2[0].v2) : 0.f;
      const float dv2 = (top2[1].id1 == t2a) ? fmaxf(0.f, top2[1].v1 - top2[1].v2) : 0.f;
      const float scale = (thresh > 0.f && thresh <= 1.0f) ? thresh : 0.72f;
      const float p2_d1 = ok1 ? fminf(fmaxf(0.f, 1.f - s0), scale * s0 * expf(-0.75f * dv1)) : 0.f;
      const float p2_d2 = ok2 ? fminf(fmaxf(0.f, s0 - s1), scale * s1 * expf(-0.75f * dv2)) : 0.f;
      // Optional d2child under t1b: conditional continuation probability ~ (s1/s0) * p2_d1
      const bool ok_d2c = (d2child != nullptr && valid_tok(d2child->id) && s0 > 1e-4f);
      const float p2_c = ok_d2c ? fminf(p2_d1, p2_d1 * (s1 / s0) * 0.85f) : 0.f;

      float e_lin = 1.f;
      for (int j = 0; j < k_lin && j < 5; ++j) e_lin += fmaxf(0.f, fminf(1.f, surv[j]));
      float best_rate = (e_lin / ms[k_lin]) * margin;
      int best_id = 0;  // 0 = stay linear

      auto try_cand = [&](int id, int R, float exp_tok, bool cond) {
        if (!cond || R < 3 || R > 6) return;
        const float rate = exp_tok / ms[R - 1];
        if (rate > best_rate) {
          best_rate = rate;
          best_id = id;
        }
      };

      // T3 (R=3): 0 -> {1(t1a), 2(t1b)}
      try_cand(1, 3, 1.f + s0 + p2_d1, ok1 && rem >= 2);
      // T4 (R=4): 0 -> {1(t1a), 2(t1b)}; 1 -> 3(t2a)
      try_cand(2, 4, 1.f + s0 + p2_d1 + s1, ok1 && valid_tok(t2a) && in->max_drafts >= 2 && rem >= 3);
      // T4_d2 (R=4): 0 -> 1(t1a) -> {2(t2a), 3(t2b)}
      try_cand(3, 4, 1.f + s0 + s1 + p2_d2, valid_tok(t1a) && ok2 && in->max_drafts >= 2 && rem >= 3);
      // T5 (R=5): 0 -> {1(t1a), 2(t1b)}; 1 -> 3(t2a) -> 4(t3a)
      try_cand(4, 5, 1.f + s0 + p2_d1 + s1 + s2, ok1 && valid_tok(t2a) && valid_tok(t3a) && in->max_drafts >= 3 && rem >= 4);
      // T5_d2 (R=5): 0 -> 1(t1a) -> {2(t2a), 3(t2b)}; 2 -> 4(t3a)
      try_cand(5, 5, 1.f + s0 + s1 + p2_d2 + s2, valid_tok(t1a) && ok2 && valid_tok(t3a) && in->max_drafts >= 3 && rem >= 4);
      // T5_both (R=5): 0 -> {1(t1a), 2(t1b)}; 1 -> {3(t2a), 4(t2b)}
      try_cand(6, 5, 1.f + s0 + p2_d1 + s1 + p2_d2, ok1 && ok2 && in->max_drafts >= 2 && rem >= 3);
      // T5_d2c (R=5): 0 -> {1(t1a), 2(t1b)}; 1 -> 3(t2a); 2 -> 4(d2child)
      try_cand(7, 5, 1.f + s0 + p2_d1 + s1 + p2_c, ok1 && ok_d2c && valid_tok(t2a) && in->max_drafts >= 2 && rem >= 3);
      // T6_both (R=6): 0 -> {1(t1a), 2(t1b)}; 1 -> {3(t2a), 4(t2b)}; 3 -> 5(t3a)
      try_cand(8, 6, 1.f + s0 + p2_d1 + s1 + p2_d2 + s2, ok1 && ok2 && valid_tok(t3a) && in->max_drafts >= 3 && rem >= 4);
      // T6_d2 (R=6): 0 -> 1(t1a) -> {2(t2a), 3(t2b)}; 2 -> 4(t3a) -> 5(t4a)
      try_cand(9, 6, 1.f + s0 + s1 + p2_d2 + s2 + s3,
               valid_tok(t1a) && ok2 && valid_tok(t3a) && valid_tok(t4a) && in->max_drafts >= 4 && rem >= 5);
      // T6_d2c (R=6): 0 -> {1(t1a), 2(t1b)}; 1 -> 3(t2a) -> 5(t3a); 2 -> 4(d2child)
      try_cand(10, 6, 1.f + s0 + p2_d1 + s1 + p2_c + s2,
               ok1 && ok_d2c && valid_tok(t2a) && valid_tok(t3a) && in->max_drafts >= 3 && rem >= 4);

      if (best_id > 0) {
        int R = 0;
        int32_t tok[8] = {};
        int8_t par[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        if (best_id == 1) {
          R = 3; tok[0]=t0; tok[1]=t1a; tok[2]=t1b; par[0]=-1; par[1]=0; par[2]=0;
        } else if (best_id == 2) {
          R = 4; tok[0]=t0; tok[1]=t1a; tok[2]=t1b; tok[3]=t2a; par[0]=-1; par[1]=0; par[2]=0; par[3]=1;
        } else if (best_id == 3) {
          R = 4; tok[0]=t0; tok[1]=t1a; tok[2]=t2a; tok[3]=t2b; par[0]=-1; par[1]=0; par[2]=1; par[3]=1;
        } else if (best_id == 4) {
          R = 5; tok[0]=t0; tok[1]=t1a; tok[2]=t1b; tok[3]=t2a; tok[4]=t3a; par[0]=-1; par[1]=0; par[2]=0; par[3]=1; par[4]=3;
        } else if (best_id == 5) {
          R = 5; tok[0]=t0; tok[1]=t1a; tok[2]=t2a; tok[3]=t2b; tok[4]=t3a; par[0]=-1; par[1]=0; par[2]=1; par[3]=1; par[4]=2;
        } else if (best_id == 6) {
          R = 5; tok[0]=t0; tok[1]=t1a; tok[2]=t1b; tok[3]=t2a; tok[4]=t2b; par[0]=-1; par[1]=0; par[2]=0; par[3]=1; par[4]=1;
        } else if (best_id == 7) {
          R = 5; tok[0]=t0; tok[1]=t1a; tok[2]=t1b; tok[3]=t2a; tok[4]=d2child->id; par[0]=-1; par[1]=0; par[2]=0; par[3]=1; par[4]=2;
        } else if (best_id == 8) {
          R = 6; tok[0]=t0; tok[1]=t1a; tok[2]=t1b; tok[3]=t2a; tok[4]=t2b; tok[5]=t3a; par[0]=-1; par[1]=0; par[2]=0; par[3]=1; par[4]=1; par[5]=3;
        } else if (best_id == 9) {
          R = 6; tok[0]=t0; tok[1]=t1a; tok[2]=t2a; tok[3]=t2b; tok[4]=t3a; tok[5]=t4a; par[0]=-1; par[1]=0; par[2]=1; par[3]=1; par[4]=2; par[5]=4;
        } else if (best_id == 10) {
          R = 6; tok[0]=t0; tok[1]=t1a; tok[2]=t1b; tok[3]=t2a; tok[4]=d2child->id; tok[5]=t3a; par[0]=-1; par[1]=0; par[2]=0; par[3]=1; par[4]=2; par[5]=3;
        }
        ss->next_rows = R;
        ss->next_tree = build_meta(R, par);
        for (int j = 0; j < kMaxRows; ++j) ss->next_tok[j] = j < R ? tok[j] : 0;
        o.next_rows = R;
        for (int j = 0; j < kMaxRows; ++j) o.next_tok[j] = ss->next_tok[j];
        o.tree_on = 1;
#pragma unroll
        for (int j = 0; j < 8; ++j) o.tree_parent[j] = ss->next_tree.parent[j];
      }
    }
    __threadfence_system();
    st_release_sys_u32(&o.seq, in->step + 1);
    return;
  }

  if (!in->sbatch && in->force < 0 && top2 != nullptr && k_lin >= 1 && k_lin <= 5 && in->max_drafts >= 3 &&
      rem >= 4) {
    const float s0 = surv[0];
    const float s1 = surv[1];
    const float s1_cond = (s0 > 1e-6f) ? (s1 / s0) : 0.f;
    const int32_t t0 = ss->bonus;
    const int32_t t1a = drafts[0];
    const int32_t t1b = (top2[0].id1 == t1a) ? top2[0].id2 : top2[0].id1;
    const int32_t t2a = drafts[1];
    const int32_t t2b = (top2[1].id1 == t2a) ? top2[1].id2 : top2[1].id1;
    const int32_t t3a = drafts[2];
    const int32_t t4a = drafts[3];

    int R = 0;
    int32_t tok[8] = {};
    int8_t par[8] = {-1, -1, -1, -1, -1, -1, -1, -1};

    if (s0 < thresh) {
      // Case A1: Depth-1 branch right at root (and depth-2 branch or alt child).
      if (valid_tok(t1a) && valid_tok(t1b) && t1b != t1a && valid_tok(t2a) && valid_tok(t3a)) {
        if (d2child != nullptr && s0 < d2_thresh && valid_tok(d2child->id)) {
          // 0(root) -> {1(t1a), 2(t1b)}; 1 -> 3(t2a) -> 5(t3a); 2 -> 4(d2child)
          R = 6;
          tok[0] = t0; tok[1] = t1a; tok[2] = t1b; tok[3] = t2a; tok[4] = d2child->id; tok[5] = t3a;
          par[0] = -1; par[1] = 0;   par[2] = 0;   par[3] = 1;   par[4] = 2;           par[5] = 3;
        } else if (valid_tok(t2b) && t2b != t2a) {
          // Option 1 (0 extra Markov calls): branches BOTH depth-1 AND depth-2!
          // 0(root) -> {1(t1a), 2(t1b)}; 1 -> {3(t2a), 4(t2b)}; 3 -> 5(t3a)
          R = 6;
          tok[0] = t0; tok[1] = t1a; tok[2] = t1b; tok[3] = t2a; tok[4] = t2b; tok[5] = t3a;
          par[0] = -1; par[1] = 0;   par[2] = 0;   par[3] = 1;   par[4] = 1;   par[5] = 3;
        } else {
          R = 5;
          tok[0] = t0; tok[1] = t1a; tok[2] = t1b; tok[3] = t2a; tok[4] = t3a;
          par[0] = -1; par[1] = 0;   par[2] = 0;   par[3] = 1;   par[4] = 3;
        }
      }
    } else if (s1_cond < thresh) {
      // Case A2: Depth-1 confident, branch at depth-2 under node 1.
      if (valid_tok(t1a) && valid_tok(t2a) && valid_tok(t2b) && t2b != t2a && valid_tok(t3a)) {
        if (in->max_drafts >= 4 && rem >= 5 && valid_tok(t4a)) {
          // 0(root) -> 1(t1a) -> {2(t2a), 3(t2b)}; 2 -> 4(t3a) -> 5(t4a)
          R = 6;
          tok[0] = t0; tok[1] = t1a; tok[2] = t2a; tok[3] = t2b; tok[4] = t3a; tok[5] = t4a;
          par[0] = -1; par[1] = 0;   par[2] = 1;   par[3] = 1;   par[4] = 2;   par[5] = 4;
        } else {
          // 0(root) -> 1(t1a) -> {2(t2a), 3(t2b)}; 2 -> 4(t3a)
          R = 5;
          tok[0] = t0; tok[1] = t1a; tok[2] = t2a; tok[3] = t2b; tok[4] = t3a;
          par[0] = -1; par[1] = 0;   par[2] = 1;   par[3] = 1;   par[4] = 2;
        }
      }
    }

    if (R >= 5) {
      ss->next_rows = R;
      ss->next_tree = build_meta(R, par);
      for (int j = 0; j < kMaxRows; ++j) ss->next_tok[j] = j < R ? tok[j] : 0;
      o.next_rows = R;
      for (int j = 0; j < kMaxRows; ++j) o.next_tok[j] = ss->next_tok[j];
      o.tree_on = 1;
#pragma unroll
      for (int j = 0; j < 8; ++j) o.tree_parent[j] = ss->next_tree.parent[j];
    }
  }

  __threadfence_system();
  st_release_sys_u32(&o.seq, in->step + 1);
}

#endif  // __CUDACC__

// Host-side tree-aware Engram 2/3/4-gram hashing (bit-exact with sequential engram::hash_positions along every branch).
// hist[0 .. hist_len) holds prior committed tokens (with < 0 marking image spans); pos0 is the tree root position.
inline void hash_tree_positions(const engram::HashMap& emap, const int32_t* hist, int hist_len, int pos0, int R,
                                const int32_t* tokens, const int8_t* tree_parent, uint32_t* out) {
  for (int r = 0; r < R; ++r) {
    int32_t seq4[engram::kMaxNgram];
    int cur = r;
    int hback = 0;
    for (int s = 0; s < engram::kMaxNgram; ++s) {
      int32_t tok = -1;
      if (cur >= 0) {
        tok = tokens[cur];
        cur = (int)tree_parent[cur];
      } else {
        ++hback;
        const int hp = pos0 - hback;
        if (hp >= 0 && hp < hist_len) tok = hist[hp];
      }
      seq4[engram::kMaxNgram - 1 - s] = tok;
    }
    engram::hash_positions(emap, seq4, nullptr, engram::kMaxNgram - 1, 1,
                           out + (size_t)r * engram::kLayers * engram::kCols);
  }
}

}  // namespace model::ddtree
