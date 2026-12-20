// Standalone on-GPU MoE-TETRIS 384-bit expert-affinity batch draft allocator (zero host round-trip).
//
// Mathematical guarantees (100% strictly lossless):
//   1. TVD = 0.0 (zero-lookahead stopping-time causality):
//      - `tetris_commit_slot` updates a slot ONLY from its committed rows [row0, row0 + emitted),
//        never from rejected draft rows (F_0-measurable at start of step t).
//      - `tetris_allocate_batch` inspects ONLY each slot's immediate frontier depth `d = alloc[b]`
//        (never `> d`), commits monotonically and irrevocably, and never decrements `alloc[b]`.
//   2. BINV = 1 (solo == batch trajectory invariance):
//      - Per-slot W=4 committed-token ring + per-committed-token stickiness EMA depend solely on
//        that slot's committed prefix, independent of batch size or rejected drafts.
//      - Deterministic Dinkelbach stopping `surv > kappa * max(lambda_b, E / T) * delta_T` uses
//        frozen physical GB10 constants (ZERO wall-clock EMA!).
//   3. Zero-collision standalone header: ready for 30-line wiring into spec.cu / model.cu.
#pragma once
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

#include "model/spec_batch.h"

namespace model::tetris {

inline constexpr int kNumExperts = 384;
inline constexpr int kMaskWords = 6;   // 6 * 64 = 384 bits exact
inline constexpr int kTopK = 6;
inline constexpr int kNumTaps = 4;
inline constexpr int kWindowW = 4;     // power-of-2 rolling ring of last 4 committed tokens
inline constexpr int kMaxSlots = ops::kMaxSess;  // 16 session slots
inline constexpr int kMaxStepRows = kMaxRows;    // 64 max rows (wide64)
inline constexpr int kMaxDrafts = ops::kDrafts;  // 7 max drafts/slot

// 4 representative high-variance MoE tap layers spanning early/mid/late encoder & decoder (0..39).
inline constexpr int kTapLayers[kNumTaps] = {8, 16, 24, 36};

__host__ __device__ constexpr int tap_index(int layer_id) {
  return layer_id == 8 ? 0 : (layer_id == 16 ? 1 : (layer_id == 24 ? 2 : (layer_id == 36 ? 3 : -1)));
}

// Persistent per-slot rolling expert affinity (~18.5 KiB total across all 16 slots).
struct alignas(16) TetrisSlotState {
  static constexpr float kDefaultRhoRec = 0.38f;
  static constexpr float kDefaultRhoWin = 0.62f;
  static constexpr float kStickinessAlpha = 0.15f;

  uint64_t ring[kWindowW][kNumTaps][kMaskWords];  // [4][4][6]: last W=4 committed tokens' 384-bit masks
  uint64_t recent[kNumTaps][kMaskWords];          // [4][6]: most recent committed token
  uint64_t window[kNumTaps][kMaskWords];          // [4][6]: OR union of last W=4 committed tokens
  float rho_rec;                                  // causal stickiness EMA vs recent mask
  float rho_win;                                  // causal stickiness EMA vs window mask
  int32_t head;                                   // next ring write index in [0, 3]
  int32_t count;                                  // valid ring entries in [0, 4]
  uint32_t obs_tokens;                            // total committed tokens observed (0 = cold)
  uint32_t valid_taps;                            // 4-bit mask of populated tap layers
  uint32_t pad[2];

  __host__ __device__ void reset() {
    for (int w = 0; w < kWindowW; ++w)
      for (int t = 0; t < kNumTaps; ++t)
        for (int i = 0; i < kMaskWords; ++i) ring[w][t][i] = 0ull;
    for (int t = 0; t < kNumTaps; ++t)
      for (int i = 0; i < kMaskWords; ++i) recent[t][i] = window[t][i] = 0ull;
    rho_rec = kDefaultRhoRec;
    rho_win = kDefaultRhoWin;
    head = 0;
    count = 0;
    obs_tokens = 0u;
    valid_taps = 0u;
    pad[0] = pad[1] = 0u;
  }
};

// Per-step GPU capture buffer populated by `k_tetris_tap` at layers {8, 16, 24, 36} (12 KiB VRAM).
struct alignas(16) TetrisStepMasks {
  uint64_t masks[kNumTaps][kMaxStepRows][kMaskWords];
  uint32_t valid_taps;
  uint32_t pad[3];
};

// Frozen deterministic physical GB10 cost model (ZERO wall-clock EMA -> BINV = 1).
struct TetrisParams {
  static constexpr float kPhysExpMs = 179.2f / 235.0f;  // 0.762553 ms per unique routed expert across 40L

  float exp_ms = kPhysExpMs;
  float row_ms = 0.22f;
  float base_ms = 13.5f;
  float stop_kappa = 1.00f;      // Dinkelbach renewal hurdle multiplier (0 = off)
  float stickiness_w = 1.00f;    // 0 = pure scalar Zipf, 1 = full 384-bit mask
  float e_eff = 210.0f;          // Zipf effective expert support
  float gamma_rec = 0.80f;       // depth decay for recent stickiness
  float gamma_win = 0.92f;       // depth decay for window stickiness
  float cutoff_c2 = 0.32f;       // frozen survival anchor @ B=2
  float cutoff_c4 = 0.55f;       // @ B=4
  float cutoff_c8 = 0.60f;       // @ B=8
  float cutoff_c16 = 0.62f;      // @ B=16
  float bucket_jump_ms = 0.0f;   // optional extra fixed penalty when crossing a wide64 bucket boundary
};

struct TetrisStepStats {
  float u_roots;
  float u_final;
  float t_roots_ms;
  float t_final_ms;
  float exp_tokens;
  float lambda_b;
  int32_t total_rows;
  int32_t warm_slots;
  int32_t stopped_by_renewal;
  int32_t stopped_by_mask;
};

namespace detail {

__host__ __device__ __forceinline__ int spec_body_reg(int R) {
  if (R <= kDecodeRows) return R - 1;
  if (R <= 20) return kDecodeRows + 0;
  if (R <= 24) return kDecodeRows + 1;
  if (R <= 28) return kDecodeRows + 2;
  if (R <= 32) return kDecodeRows + 3;
  if (R <= 40) return kDecodeRows + 4;
  if (R <= 48) return kDecodeRows + 5;
  if (R <= 56) return kDecodeRows + 6;
  if (R <= 64) return kDecodeRows + 7;
  if (R <= 80) return kDecodeRows + 8;
  if (R <= 96) return kDecodeRows + 9;
  if (R <= 112) return kDecodeRows + 10;
  if (R <= 128) return kDecodeRows + 11;
  if (R <= 160) return kDecodeRows + 12;
  if (R <= 208) return kDecodeRows + 13;
  return kDecodeRows + 14;
}

__host__ __device__ __forceinline__ int spec_body_rows_reg(int R) {
  if (R <= kDecodeRows) return R;
  if (R <= 20) return 20;
  if (R <= 24) return 24;
  if (R <= 28) return 28;
  if (R <= 32) return 32;
  if (R <= 40) return 40;
  if (R <= 48) return 48;
  if (R <= 56) return 56;
  if (R <= 64) return 64;
  if (R <= 80) return 80;
  if (R <= 96) return 96;
  if (R <= 112) return 112;
  if (R <= 128) return 128;
  if (R <= 160) return 160;
  if (R <= 208) return 208;
  return 256;
}

__host__ __device__ __forceinline__ bool isfinite_f(float x) {
#ifdef __CUDA_ARCH__
  return isfinite(x);
#else
  return std::isfinite(x);
#endif
}

__host__ __device__ __forceinline__ float clamp_f(float x, float lo, float hi) {
  if (!isfinite_f(x)) return lo;
  return x < lo ? lo : (x > hi ? hi : x);
}

__host__ __device__ __forceinline__ float fast_pow_f(float base, int exp) {
  float res = 1.0f;
  float b = base;
  for (int e = exp; e > 0; e >>= 1) {
    if (e & 1) res *= b;
    b *= b;
  }
  return res;
}

__host__ __device__ __forceinline__ float scalar_unique_zipf(float eff_rows, float e_eff) {
  if (!isfinite_f(eff_rows) || eff_rows <= 0.0f) return 0.0f;
  const float ee = e_eff > 12.0f ? e_eff : 12.0f;
  const float base = 1.0f - (float)kTopK / ee;
#ifdef __CUDA_ARCH__
  const float u = ee * (1.0f - __expf(eff_rows * __logf(base)));
#else
  const float u = ee * (1.0f - powf(base, eff_rows));
#endif
  return clamp_f(u, 0.0f, ee);
}

__host__ __device__ __forceinline__ float contig_eff(int idx) {
  switch (idx) {
    case 0: return 0.0f;
    case 1: return 1.0f;
    case 2: return 1.7604714f;
    case 3: return 2.3926466f;
    case 4: return 2.9618344f;
    case 5: return 3.4837432f;
    default: return 3.9219708f;
  }
}

__host__ __device__ __forceinline__ float scalar_delta_u_zipf(int cur_rows, int same_slot_depth, float e_eff) {
  constexpr float kIndepEffWeight = 0.82f;
  constexpr float kOtherRowAvgEff = 0.72f;
  constexpr float kTailSameSlotEff = 0.42f;
  if (cur_rows <= 0) return (float)kTopK;
  const int d = same_slot_depth > 0 ? same_slot_depth : 0;
  float cur_eff = 0.0f;
  if (d == 0) {
    cur_eff = 1.0f + (float)(cur_rows > 1 ? cur_rows - 1 : 0) * kOtherRowAvgEff;
  } else {
    const int own_rows = cur_rows < d ? cur_rows : d;
    const int other_rows = cur_rows > own_rows ? cur_rows - own_rows : 0;
    const float own_eff =
        own_rows <= 6 ? contig_eff(own_rows) : (3.9219708f + (float)(own_rows - 6) * kTailSameSlotEff);
    cur_eff = own_eff + (float)other_rows * kOtherRowAvgEff;
  }
  const float w =
      d == 0 ? kIndepEffWeight : (d <= 5 ? (contig_eff(d + 1) - contig_eff(d)) : kTailSameSlotEff);
  const float u0 = scalar_unique_zipf(cur_eff, e_eff);
  const float u1 = scalar_unique_zipf(cur_eff + w, e_eff);
  return u1 > u0 ? (u1 - u0) : 0.0f;
}

__host__ __device__ __forceinline__ float cutoff_for_batch(const TetrisParams& p, int B) {
  if (B <= 2) return p.cutoff_c2;
  if (B <= 4) return p.cutoff_c2 + (float)(B - 2) * 0.5f * (p.cutoff_c4 - p.cutoff_c2);
  if (B <= 8) return p.cutoff_c4 + (float)(B - 4) * 0.25f * (p.cutoff_c8 - p.cutoff_c4);
  if (B <= 16) return p.cutoff_c8 + (float)(B - 8) * 0.125f * (p.cutoff_c16 - p.cutoff_c8);
  const float v = p.cutoff_c16 + 0.005f * (float)(B - 16);
  return v < 0.85f ? v : 0.85f;
}

__host__ __device__ __forceinline__ float renewal_lambda_tok_per_ms(const TetrisParams& p, int B) {
  const int bc = B > 2 ? B : 2;
  const float du_ref = scalar_delta_u_zipf(bc * 2, 1, p.e_eff);
  const float dt_ref = fmaxf(0.10f, p.row_ms + p.exp_ms * du_ref);
  return cutoff_for_batch(p, bc) / dt_ref;
}

#ifdef __CUDACC__
__device__ __forceinline__ uint64_t quantize_eff(float eff) {
  if (!isfinite(eff) || eff <= 0.0f) return 0ull;
  const float scaled = eff * 1048576.0f;  // 2^20 fixed-point
  return scaled >= 4294967040.0f ? 4294967040ull : (uint64_t)scaled;
}
#endif

}  // namespace detail

#ifdef __CUDACC__
// 1 CTA (64 threads), < 1 us, STACK=0: packs router output `ridx[R][6]` for tap layer `tap_idx` in {0..3}
// into `d_step_masks[tap_idx][0..63][0..5]`. Optional `d_rows` supports CUDA-Graph wide64 steps.
static __global__ void __launch_bounds__(64)
k_tetris_tap(const int* __restrict__ ridx, int max_rows, int tap_idx,
             uint64_t (*__restrict__ d_step_masks)[kMaxStepRows][kMaskWords],
             uint32_t* __restrict__ d_valid_taps = nullptr, const int* __restrict__ d_rows = nullptr) {
  const int r = (int)threadIdx.x;
  if (tap_idx < 0 || tap_idx >= kNumTaps) return;
  const int R = d_rows ? min(max_rows, *d_rows) : max_rows;
  if (r < kMaxStepRows) {
    uint64_t w0 = 0ull, w1 = 0ull, w2 = 0ull, w3 = 0ull, w4 = 0ull, w5 = 0ull;
    if (r < R) {
      const int* eids = ridx + r * kTopK;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        const int e = eids[k];
        if ((unsigned)e < (unsigned)kNumExperts) {
          const int wi = e >> 6;
          const uint64_t bit = 1ull << (e & 63);
          if (wi == 0) w0 |= bit;
          else if (wi == 1) w1 |= bit;
          else if (wi == 2) w2 |= bit;
          else if (wi == 3) w3 |= bit;
          else if (wi == 4) w4 |= bit;
          else w5 |= bit;
        }
      }
    }
    uint64_t* dst = d_step_masks[tap_idx][r];
    dst[0] = w0;
    dst[1] = w1;
    dst[2] = w2;
    dst[3] = w3;
    dst[4] = w4;
    dst[5] = w5;
  }
  if (r == 0 && d_valid_taps) {
    if (tap_idx == 0)
      *d_valid_taps = 1u;
    else
      atomicOr(d_valid_taps, 1u << tap_idx);
  }
}

// Strictly causal per-committed-token update for ONE session slot (1 thread per slot).
// Reads ONLY committed rows `row0 + 0 .. row0 + emitted - 1` (NEVER rejected draft rows!) -> TVD = 0.0, BINV = 1.
__device__ __forceinline__ void tetris_commit_slot(
    TetrisSlotState& st, const uint64_t (*__restrict__ d_step_masks)[kMaxStepRows][kMaskWords],
    int row0, int emitted, uint32_t tap_mask = 0xFu) {
  tap_mask &= 0xFu;
  if (tap_mask == 0u || emitted <= 0 || row0 < 0) return;
  if (st.obs_tokens == 0u && st.rho_rec == 0.0f && st.rho_win == 0.0f) {
    st.rho_rec = TetrisSlotState::kDefaultRhoRec;
    st.rho_win = TetrisSlotState::kDefaultRhoWin;
  }

  for (int c = 0; c < emitted; ++c) {
    const int r = row0 + c;
    if (r >= kMaxStepRows) break;

    // 1. Causal stickiness update against PRIOR masks before mutating ring
    const uint32_t common = st.valid_taps & tap_mask;
    if (st.count > 0 && common != 0u) {
      int rec_hits = 0, win_hits = 0, tot_bits = 0;
#pragma unroll
      for (int t = 0; t < kNumTaps; ++t) {
        if (((common >> t) & 1u) == 0u) continue;
        const uint64_t* m = d_step_masks[t][r];
#pragma unroll
        for (int i = 0; i < kMaskWords; ++i) {
          const uint64_t mv = m[i];
          tot_bits += __popcll(mv);
          rec_hits += __popcll(mv & st.recent[t][i]);
          win_hits += __popcll(mv & st.window[t][i]);
        }
      }
      if (tot_bits > 0) {
        const float inv_tot = 1.0f / (float)tot_bits;
        const float obs_rec = (float)rec_hits * inv_tot;
        const float obs_win = (float)win_hits * inv_tot;
        st.rho_rec = detail::clamp_f(
            (1.0f - TetrisSlotState::kStickinessAlpha) * st.rho_rec + TetrisSlotState::kStickinessAlpha * obs_rec,
            0.08f, 0.92f);
        st.rho_win = detail::clamp_f(
            (1.0f - TetrisSlotState::kStickinessAlpha) * st.rho_win + TetrisSlotState::kStickinessAlpha * obs_win,
            fmaxf(0.15f, st.rho_rec), 0.96f);
      }
    }

    // 2. Push committed token into exact W=4 sliding ring buffer
    const int dst = st.head & (kWindowW - 1);
#pragma unroll
    for (int t = 0; t < kNumTaps; ++t) {
      const bool has_t = ((tap_mask >> t) & 1u) != 0u;
      const uint64_t* src = d_step_masks[t][r];
#pragma unroll
      for (int i = 0; i < kMaskWords; ++i) st.ring[dst][t][i] = has_t ? src[i] : 0ull;
    }
    st.head = (dst + 1) & (kWindowW - 1);
    if (st.count < kWindowW) ++st.count;
    st.valid_taps |= tap_mask;
    ++st.obs_tokens;

    // 3. Rebuild exact recent & W=4 union window masks
#pragma unroll
    for (int t = 0; t < kNumTaps; ++t) {
#pragma unroll
      for (int i = 0; i < kMaskWords; ++i) {
        st.recent[t][i] = st.ring[dst][t][i];
        uint64_t u = 0ull;
        for (int age = 0; age < st.count; ++age) u |= st.ring[(dst - age) & (kWindowW - 1)][t][i];
        st.window[t][i] = u;
      }
    }
  }
}

// 1-warp (< 5 us) on-GPU MoE-TETRIS submodular greedy frontier allocator.
// Must be invoked cooperatively by all 32 lanes of warp 0 in a CTA.
__device__ __forceinline__ void tetris_allocate_batch(
    const TetrisSlotState* __restrict__ states, int nsess, const int* __restrict__ sess_on,
    const int* __restrict__ sess_slot, const int* __restrict__ max_drafts,
    const float* __restrict__ surv, int surv_stride, int budget, uint32_t allowed_mask,
    float conf_thr, const TetrisParams& params, int* __restrict__ out_drafts,
    TetrisStepStats* __restrict__ out_stats = nullptr, int nstates = kMaxSlots) {
  __shared__ uint64_t sm_union[kNumTaps][kMaskWords];             // 192 B warp-0 shared union mask
  __shared__ uint64_t sm_win[kNumTaps][kMaskWords][kMaxSlots];    // 3072 B bank-conflict-free per-slot window masks
  const int lane = (int)(threadIdx.x & 31);
  const int ns = nsess < 0 ? 0 : (nsess > kMaxSlots ? kMaxSlots : nsess);
  const bool active = (lane < ns) && (sess_on[lane] != 0);
  const int my_slot = active ? sess_slot[lane] : -1;
  const int my_cap = active ? max(0, min(kMaxDrafts, max_drafts[lane])) : 0;

  const uint32_t active_mask = __ballot_sync(0xffffffffu, active);
  const int B = __popc(active_mask);
  if (B == 0) {
    if (lane < ns) out_drafts[lane] = -1;
    return;
  }

  if (lane < kNumTaps * kMaskWords) sm_union[lane / kMaskWords][lane % kMaskWords] = 0ull;
  __syncwarp();

  const TetrisSlotState* my_st = (active && my_slot >= 0 && my_slot < nstates) ? &states[my_slot] : nullptr;
  const bool is_warm = my_st && (my_st->obs_tokens > 0u) && ((my_st->valid_taps & 0xFu) != 0u);
  const uint32_t warm_mask = __ballot_sync(0xffffffffu, is_warm);
  const int warm_slots = __popc(warm_mask);

  float my_conf_w = 0.0f;
  float my_rho_rec = TetrisSlotState::kDefaultRhoRec;
  float my_rho_win = TetrisSlotState::kDefaultRhoWin;
  float my_inv_win = 0.0f;
  float my_f_new = 1.0f;
  if (is_warm) {
    const float ramp = fminf(1.0f, (float)my_st->obs_tokens * 0.5f);
    my_conf_w = detail::clamp_f(ramp * params.stickiness_w, 0.0f, 1.0f);
    my_rho_rec = my_st->rho_rec;
    my_rho_win = my_st->rho_win;
  }

  // Populate initial mandatory root expert union & bank-conflict-free sm_win cache (24-lane coalesced loads).
  uint32_t active_taps = 0u;
  for (uint32_t m = warm_mask; m; m &= m - 1) {
    const int wb = __ffs(m) - 1;
    const int ws = sess_slot[wb];
    const uint32_t vt = states[ws].valid_taps & 0xFu;
    active_taps |= vt;
    int wpc = 0;
    if (lane < kNumTaps * kMaskWords) {
      const int t = lane / kMaskWords;
      const int w = lane % kMaskWords;
      const bool has_t = ((vt >> t) & 1u) != 0u;
      const uint64_t wval = has_t ? states[ws].window[t][w] : 0ull;
      sm_win[t][w][wb] = wval;
      if (has_t) {
        sm_union[t][w] |= states[ws].recent[t][w];
        wpc = __popcll(wval);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) wpc += __shfl_xor_sync(0xffffffffu, wpc, o);
    if (lane == wb) my_inv_win = wpc > 0 ? (1.0f / (float)wpc) : 0.0f;
  }
  __syncwarp();

  const int num_active_taps = __popc(active_taps);
  int pc = 0;
  if (lane < kNumTaps * kMaskWords) {
    const int t = lane / kMaskWords;
    const int w = lane % kMaskWords;
    if ((active_taps >> t) & 1u) pc = __popcll(sm_union[t][w]);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) pc += __shfl_xor_sync(0xffffffffu, pc, o);
  const float u_measured = num_active_taps > 0 ? ((float)pc / (float)num_active_taps) : 0.0f;

  const float e_eff = fmaxf(12.0f, params.e_eff);
  const float inv_e_eff = 1.0f / e_eff;
  float u_cur = 0.0f;
  if (warm_slots == 0) {
    u_cur = detail::scalar_unique_zipf((float)B, e_eff);
  } else if (warm_slots == B) {
    u_cur = u_measured;
  } else {
    u_cur = u_measured;
    for (int c = 0; c < B - warm_slots; ++c) {
      const float miss = fmaxf(0.05f, 1.0f - u_cur * inv_e_eff);
      u_cur += (float)kTopK * miss;
    }
    u_cur = fminf(e_eff, u_cur);
  }

  const float u_roots = u_cur;
  float t_cur_ms = params.base_ms + params.exp_ms * u_cur + params.row_ms * (float)B;
  const float t_roots_ms = t_cur_ms;
  float exp_toks = (float)B;
  const float lambda_b = detail::renewal_lambda_tok_per_ms(params, B);
  const int rlim = min(budget > 0 ? budget : kMaxStepRows, kMaxStepRows);

  int alloc = active ? 0 : -1;
  bool stopped = !active;
  float prev_p = 1.0f;
  bool union_dirty = true;
  int rows = B;
  int stopped_by_renewal = 0;
  int stopped_by_mask = 0;

  while (rows < rlim) {
    // Enforce BATCH_ALLOC_V7 25-bit allowed_mask before admitting row `rows + 1` (strictly monotone -> TVD = 0.0).
    const int next_rows = rows + 1;
    const int next_b = detail::spec_body_reg(next_rows) + 1;
    if (allowed_mask != 0u && (next_b < 1 || next_b >= 32 || ((allowed_mask >> next_b) & 1u) == 0u)) {
      stopped_by_mask = 1;
      break;
    }

    // Refresh hardware __popcll exact 384-bit novelty f_new[b] across all active slots in parallel.
    if (union_dirty) {
      union_dirty = false;
      if (num_active_taps > 0 && !stopped && my_f_new > 0.0f) {
        if (!is_warm || my_inv_win <= 0.0f) {
          my_f_new = is_warm ? 0.0f : 1.0f;
        } else {
          int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
          for (int i = 0; i < kMaskWords; ++i) {
            c0 += __popcll(sm_win[0][i][lane] & ~sm_union[0][i]);
            c1 += __popcll(sm_win[1][i][lane] & ~sm_union[1][i]);
            c2 += __popcll(sm_win[2][i][lane] & ~sm_union[2][i]);
            c3 += __popcll(sm_win[3][i][lane] & ~sm_union[3][i]);
          }
          my_f_new = (float)((c0 + c1) + (c2 + c3)) * my_inv_win;
        }
      }
    }

    // Strictly causal frontier evaluation at depth `d = alloc` ONLY (never peeks surv[>alloc]!).
    bool cand = false;
    uint64_t my_qeff = 0ull;
    float my_eff_p = 0.0f, my_du = 0.0f, my_dt = 1.0f;
    if (!stopped) {
      if (alloc >= my_cap) {
        stopped = true;
      } else {
        const float raw_p = surv[lane * surv_stride + alloc];
        if (!isfinite(raw_p)) {
          stopped = true;
        } else {
          const float eff_p = fminf(prev_p, detail::clamp_f(raw_p, 0.0f, 1.0f));
          if (eff_p <= 0.0f || eff_p < conf_thr) {
            stopped = true;
          } else {
            float du;
            if (my_conf_w <= 0.0f) {
              du = detail::scalar_delta_u_zipf(rows, alloc + 1, e_eff);
            } else {
              const float gr = detail::fast_pow_f(params.gamma_rec, alloc);
              const float gw = detail::fast_pow_f(params.gamma_win, alloc);
              const float p_self = fminf(0.95f, my_rho_rec * gr);
              const float p_win_tot = fmaxf(p_self, fminf(0.98f, my_rho_win * gw));
              const float p_win = p_win_tot - p_self;
              const float p_nov = 1.0f - p_win_tot;
              const float f_miss = fmaxf(0.05f, 1.0f - u_cur * inv_e_eff);
              const float du_mask = (float)kTopK * (p_win * my_f_new + p_nov * f_miss);
              if (my_conf_w >= 0.9999f) {
                du = du_mask;
              } else {
                const float du_sc = detail::scalar_delta_u_zipf(rows, alloc + 1, e_eff);
                du = (1.0f - my_conf_w) * du_sc + my_conf_w * du_mask;
              }
            }
            const float dt = fmaxf(0.05f, params.row_ms + params.exp_ms * du);
            cand = true;
            my_eff_p = eff_p;
            my_du = du;
            my_dt = dt;
            my_qeff = detail::quantize_eff(eff_p / dt);
          }
        }
      }
    }

    // 4-step warp reduction across lanes 0..15 maximizing qeff (tie-break: smaller depth, lower lane id).
    // Pack into one 64-bit sortable key: [63:16]=qeff (u32), [15:8]=255-d, [7:0]=31-lane; 0 = invalid.
    uint64_t best_key = cand ? ((my_qeff << 16) | ((uint64_t)(255 - alloc) << 8) | (uint64_t)(31 - lane)) : 0ull;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      const uint64_t o_key = __shfl_xor_sync(0xffffffffu, best_key, off);
      if (o_key > best_key) best_key = o_key;
    }
    best_key = __shfl_sync(0xffffffffu, best_key, 0);
    if (best_key == 0ull) break;
    const int w_lane = 31 - (int)(best_key & 0xffull);
    const int w_d = 255 - (int)((best_key >> 8) & 0xffull);
    const float w_eff_p = __shfl_sync(0xffffffffu, my_eff_p, w_lane);
    const float w_du = __shfl_sync(0xffffffffu, my_du, w_lane);
    const float w_dt = __shfl_sync(0xffffffffu, my_dt, w_lane);

    // Account for wide64 bucket jump padding cost when crossing a body boundary above kDecodeRows.
    const int cur_br = detail::spec_body_rows_reg(rows);
    const int nxt_br = detail::spec_body_rows_reg(next_rows);
    const int pad_jump = (next_rows > kDecodeRows && nxt_br > cur_br) ? (nxt_br - cur_br - 1) : 0;
    const float eff_dt = w_dt + (pad_jump > 0 ? ((float)pad_jump * params.row_ms + params.bucket_jump_ms) : 0.0f);

    // Deterministic Dinkelbach renewal stop: surv > kappa * max(lambda_b, E / T) * delta_T (ZERO wall-clock EMA!).
    if (params.stop_kappa > 0.0f) {
      const float step_rate = exp_toks / fmaxf(1e-3f, t_cur_ms);
      const float lambda_eff = fmaxf(lambda_b, step_rate);
      if (!(w_eff_p > params.stop_kappa * lambda_eff * eff_dt)) {
        stopped_by_renewal = 1;
        break;
      }
    }

    // Monotonic irrevocable commit!
    if (lane == w_lane) {
      ++alloc;
      prev_p = w_eff_p;
    }
    u_cur = fminf(e_eff, u_cur + fmaxf(0.0f, w_du));
    t_cur_ms += eff_dt;
    exp_toks += w_eff_p;
    rows = next_rows;

    // Progressive submodular union expansion (24-lane parallel OR into sm_union).
    const int ws = sess_slot[w_lane];
    if (ws >= 0 && ws < nstates && states[ws].obs_tokens > 0u && (states[ws].valid_taps & 0xFu) != 0u) {
      const TetrisSlotState& wst = states[ws];
      const int age = w_d + 1;
      uint64_t diff = 0ull;
      if (lane < kNumTaps * kMaskWords) {
        const int t = lane / kMaskWords;
        const int w = lane % kMaskWords;
        if ((wst.valid_taps >> t) & 1u) {
          const uint64_t add_w =
              age < wst.count ? wst.ring[(wst.head - 1 - age) & (kWindowW - 1)][t][w] : wst.window[t][w];
          const uint64_t prev_w = sm_union[t][w];
          const uint64_t next_w = prev_w | add_w;
          sm_union[t][w] = next_w;
          diff = next_w ^ prev_w;
        }
      }
      if (__any_sync(0xffffffffu, diff != 0ull)) union_dirty = true;
      __syncwarp();
    }
  }

  if (lane < ns) out_drafts[lane] = active ? alloc : -1;
  if (lane == 0 && out_stats) {
    out_stats->u_roots = u_roots;
    out_stats->u_final = u_cur;
    out_stats->t_roots_ms = t_roots_ms;
    out_stats->t_final_ms = t_cur_ms;
    out_stats->exp_tokens = exp_toks;
    out_stats->lambda_b = lambda_b;
    out_stats->total_rows = rows;
    out_stats->warm_slots = warm_slots;
    out_stats->stopped_by_renewal = stopped_by_renewal;
    out_stats->stopped_by_mask = stopped_by_mask;
  }
}
#endif  // __CUDACC__

}  // namespace model::tetris
