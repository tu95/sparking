// DSpark draft module: kernels and host side (dspark.h, README.md).
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include "dspark/dspark.h"

#include <string>
#include <type_traits>

#include "attn/attn_common.cuh"
#include "attn/launch.h"
#include "common/check.h"
#include "kernels/common.cuh"
#include "weights/loader.h"

namespace dspark {
namespace {

using attn::bf2f;
using attn::f2bf;
using attn::launch;
using attn::pdl_trigger;
using attn::pdl_wait;

constexpr float kEps = 1e-20f;       // rms_norm_eps
constexpr float kRouteScale = 1.5f;  // route_scale
constexpr int kHcChunks = 40;        // hc_chunks(0, 20480): each rank's 10, gathered in rank order
constexpr int kChunkBytes = 10 * kDraft * 25 * 4;
constexpr int kSplits = 3;           // sparse_attn CTAs per row: the window's 3 blocks of 64 keys
constexpr int kMarkovCtas = kVocabRank / 64;  // 505 CTAs x 8 warps x 8 rows
constexpr int kStreamBytes = kDraft * kHc * kDim * 2;
constexpr int kTopKPad = dsk::kTopK;  // dsk::moe's picks per row

// blk7: the block rows of draft() (g_nd1) and of the batch passes (g_ndb) in device memory, set once by the
// first Draft (nd_init) and read by the kernels below
__device__ int g_nd1 = kDraftModel, g_ndb = kDraftModel;
__device__ float g_ctail_a = 1.f, g_ctail_b = 0.f;
__device__ int g_ctail_j0 = 999;
__global__ void nd_set_kernel(int a, int b, float ta, float tb, int tj0) {
  g_nd1 = a, g_ndb = b, g_ctail_a = ta, g_ctail_b = tb, g_ctail_j0 = tj0;
}
__global__ void nd_get_kernel(int* o) { o[0] = g_nd1, o[1] = g_ndb; }
__global__ void nd_set1_kernel(int a) { g_nd1 = a; }  // DSGB10_DRAFT_DYN: first in each body of the step's draft switch
int nd_env(const char* name) {
  const char* e = getenv(name);
  if (!e || !*e) return kDraftModel;
  const int v = atoi(e);
  if (v < kDraftModel || v > kDraft) die("%s=%s: %d..%d", name, e, kDraftModel, kDraft);
  return v;
}
int head4_max_r() {
  static const int v = [] {
    const char* e = getenv("DSGB10_HEAD4_MAX_R");
    if (!e || !*e) return 8;  // baseline parity (p.n==1 <= 8); configurable up to 512
    const int n = atoi(e);
    if (n < 1 || n > 512) die("DSGB10_HEAD4_MAX_R=%s (expected 1..512)", e);
    return n;
  }();
  return v;
}
int jacobi_step_cfg() {
  static const int v = [] {
    const char* e = getenv("DSGB10_DSPARK_JACOBI");
    return (e && *e) ? std::max(0, atoi(e)) : 0;
  }();
  return v;
}
int bchain_step_cfg() {
  static const int v = [] {
    const char* e = getenv("DSGB10_DSPARK_BCHAIN");
    return (e && *e) ? std::clamp(atoi(e), 0, kMaxAcc) : 0;
  }();
  return v;
}
int bchain_mode_cfg() {
  static const int v = [] {
    const char* e = getenv("DSGB10_DSPARK_BCHAIN_MODE");
    return (e && *e) ? std::clamp(atoi(e), 1, 3) : 1;
  }();
  return v;
}
struct ConfTailCfg {
  float a = 1.f, b = 0.f;
  int j0 = 999;
};
ConfTailCfg conf_tail_cfg() {
  static const ConfTailCfg c = [] {
    ConfTailCfg r{};
    if (const char* e = getenv("DSGB10_CONF_TAIL"); e && *e) {
      std::sscanf(e, "%f,%f,%d", &r.a, &r.b, &r.j0);
    }
    return r;
  }();
  return c;
}

__nv_bfloat16* bf(uint16_t* p) { return reinterpret_cast<__nv_bfloat16*>(p); }
const __nv_bfloat16* bf(const uint16_t* p) { return reinterpret_cast<const __nv_bfloat16*>(p); }

__device__ __forceinline__ bool better(float v, int id, float bv, int bid) { return v > bv || (v == bv && id < bid); }

// couple: the sampler's noise (model/sample.cu: mix64, unit and the two constants must stay the same there and here)
__device__ __forceinline__ uint64_t nz_mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}
__device__ __forceinline__ float nz_gumbel(uint64_t seed, int pos, int id) {
  const uint64_t base = nz_mix64(seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
  const uint64_t h = nz_mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull);
  const float v = fminf(((float)(h >> 32) + 0.5f) * (1.0f / 4294967296.0f), 0.99999994f);
  return -logf(-log1pf(-v));
}

// ---- kernels ------------------------------------------------------------------------------------------------

// torch's bf16 mean over the 4 copies: an fp32 sum in copy order, times 1/4, rounded. Block (c, r): 256 columns.
__global__ void __launch_bounds__(256) main_hidden_kernel(const uint16_t* x, int slot, uint16_t* mh) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.y, k = blockIdx.x * 256 + threadIdx.x;
  const uint16_t* p = x + (size_t)r * kHc * kDim + k;
  const float s = __fadd_rn(__fadd_rn(__fadd_rn(bf2f(p[0]), bf2f(p[kDim])), bf2f(p[2 * kDim])), bf2f(p[3 * kDim]));
  mh[(size_t)r * kMainK + slot * kDim + k] = f2bf(__fmul_rn(s, 0.25f));
}

// accept, kernel 1: act_quant of main_hidden's rows [0, count) for main_proj (later rows: zeros), and the anchor
// start = pos0 + count - 1. Block (c, r): 256 columns of row r; a warp is one scale block of 32.
// row0 (device, may be null): the rows start at main_hidden's row *row0 (a batch step's entry; docs/batching.md B3).
__global__ void __launch_bounds__(256) accept_prep_kernel(const uint16_t* mh, const int* count, const int* pos0,
                                                          const int* row0, uint8_t* hq, uint8_t* hs, int* start) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  const int n = *count, off = row0 ? *row0 : 0;
  if (r == 0 && c == 0) *start = *pos0 + n - 1;
  const float v = r < n ? bf2f(mh[(size_t)(r + off) * kMainK + c]) : 0.f;
  const float sc = attn::fp8_block_scale(attn::warp_max(fabsf(v)));
  hq[(size_t)r * kMainK + c] = attn::fp8_code(v, sc);
  if ((threadIdx.x & 31) == 0) hs[(size_t)r * (kMainK / 32) + c / 32] = attn::f_to_ue8m0(sc);
}

// accept_batch, kernel 1: quantizes up to max_rows compacted rows mh[src_rows[r]] (r < *count, else 0) into hq/hs.
__global__ void __launch_bounds__(256) accept_batch_prep_kernel(const uint16_t* mh, const int* src_rows,
                                                                const int* count, uint8_t* hq, uint8_t* hs) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  const int n = *count;
  const float v = r < n ? bf2f(mh[(size_t)src_rows[r] * kMainK + c]) : 0.f;
  const float sc = attn::fp8_block_scale(attn::warp_max(fabsf(v)));
  hq[(size_t)r * kMainK + c] = attn::fp8_code(v, sc);
  if ((threadIdx.x & 31) == 0) hs[(size_t)r * (kMainK / 32) + c / 32] = attn::f_to_ue8m0(sc);
}

// draft, kernel 1: the block's input stream (row 0 the token at start + 1, rows 1-4 the noise token; each embedded
// and copied 4 times), the rows' positions start + 1 .. start + 5 and window bounds, the identity pre-mix, ids[0].
// Block j: row j.
__global__ void __launch_bounds__(kDim / 8) draft_prep_kernel(const int* token, const int* start,
                                                              const uint16_t* embed, uint16_t* x, int* pos, int* lo,
                                                              int* hi, float* pre, int* ids) {
  pdl_trigger();
  pdl_wait();
  const int j = blockIdx.x, t = threadIdx.x;
  const int id = j == 0 ? *token : kNoiseToken;
  const uint4 v = reinterpret_cast<const uint4*>(embed + (size_t)id * kDim)[t];
  uint4* dst = reinterpret_cast<uint4*>(x + (size_t)j * kHc * kDim);
#pragma unroll
  for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + t] = v;
  if (t < kHc) pre[j * kHc + t] = t == 0 ? 1.f : 0.f;
  if (t == 0) {
    const int p = *start;
    pos[j] = p + 1 + j;
    lo[j] = max(0, p - (attn::kWindow - 1));
    hi[j] = p + g_nd1;
    if (j == 0) ids[0] = id;
  }
}

// draft_batch, kernel 1 (B3 phase 2a): draft_prep_kernel over a pass's rows. Block (j, q) is row kDraft q + j,
// entry ent[q]'s: its token (j = 0, tok[ent * tok_stride]) or the noise token, embedded and copied 4 times; its
// positions and window bounds from its own anchor start[ent]; the identity pre-mix; ids[8 ent] its token.
__global__ void __launch_bounds__(kDim / 8) draft_prep_batch_kernel(const int* ent, const int* tok, int tok_stride,
                                                                    const int* start, const uint16_t* embed,
                                                                    uint16_t* x, int* pos, int* lo, int* hi,
                                                                    float* pre, int* ids) {
  pdl_trigger();
  pdl_wait();
  const int j = blockIdx.x, q = blockIdx.y, r = q * g_ndb + j, t = threadIdx.x;
  const int e = ent[q];
  const int id = j == 0 ? tok[e * tok_stride] : kNoiseToken;
  const uint4 v = reinterpret_cast<const uint4*>(embed + (size_t)id * kDim)[t];
  uint4* dst = reinterpret_cast<uint4*>(x + (size_t)r * kHc * kDim);
#pragma unroll
  for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + t] = v;
  if (t < kHc) pre[r * kHc + t] = t == 0 ? 1.f : 0.f;
  if (t == 0) {
    const int p = start[e];
    pos[r] = p + 1 + j;
    lo[r] = max(0, p - (attn::kWindow - 1));
    hi[r] = p + g_ndb;
    if (j == 0) ids[kIdsStride * e] = id;
  }
}

// Chained Jacobi stage prep (solo & batch): rows 1..j0 take the real tokens drafted by the previous stage instead of
// kNoiseToken, leaving <= 7 trailing noise tokens per stage (100% in-distribution for mtp.0..2 non-causal block SWA).
__global__ void __launch_bounds__(kDim / 8)
draft_prep_jacobi_kernel(int j0, int cur_nd, const int* token, const int* start, const Cand* gcand,
                         const Cand2* gcand2, const uint16_t* embed, uint16_t* x, int* pos, int* lo, int* hi,
                         float* pre, int* ids) {
  pdl_trigger();
  pdl_wait();
  const int j = blockIdx.x, t = threadIdx.x;
  const int id = j == 0 ? *token : (j <= j0 ? (gcand2 ? gcand2[j - 1].id1 : gcand[j - 1].id) : kNoiseToken);
  const uint4 v = reinterpret_cast<const uint4*>(embed + (size_t)id * kDim)[t];
  uint4* dst = reinterpret_cast<uint4*>(x + (size_t)j * kHc * kDim);
#pragma unroll
  for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + t] = v;
  if (t < kHc) pre[j * kHc + t] = t == 0 ? 1.f : 0.f;
  if (t == 0) {
    const int p = *start;
    pos[j] = p + 1 + j;
    lo[j] = max(0, p - (attn::kWindow - 1));
    hi[j] = p + cur_nd;
    if (j == 0 && j0 == 0) ids[0] = id;
  }
}

__global__ void __launch_bounds__(kDim / 8)
draft_prep_jacobi_batch_kernel(int j0, int cur_nd, int full_ndb, const int* ent, const int* tok, int tok_stride,
                               const int* p_slot, const int* start, const Cand* gcand, const Cand2* gcand2,
                               const uint16_t* embed, uint16_t* x, int* pos, int* lo, int* hi, int* bslot,
                               float* pre, int* ids) {
  pdl_trigger();
  pdl_wait();
  const int j = blockIdx.x, q = blockIdx.y, r = q * cur_nd + j, t = threadIdx.x;
  const int e = ent[q];
  const int idx_prev = (j - 1) * kCandStride + q;
  const int id = j == 0 ? tok[e * tok_stride]
                        : (j <= j0 ? (gcand2 ? gcand2[idx_prev].id1 : gcand[idx_prev].id) : kNoiseToken);
  const uint4 v = reinterpret_cast<const uint4*>(embed + (size_t)id * kDim)[t];
  uint4* dst = reinterpret_cast<uint4*>(x + (size_t)r * kHc * kDim);
#pragma unroll
  for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + t] = v;
  if (t < kHc) pre[r * kHc + t] = t == 0 ? 1.f : 0.f;
  if (t == 0) {
    const int p = start[e];
    pos[r] = p + 1 + j;
    lo[r] = max(0, p - (attn::kWindow - 1));
    hi[r] = p + cur_nd;
    bslot[r] = p_slot[q * full_ndb];
    if (j == 0 && j0 == 0) ids[kIdsStride * e] = id;
  }
}

__global__ void __launch_bounds__(kDim / 8)
jacobi_slice_in_kernel(int j0, int rem, int cur_nd, const uint16_t* src_xa, const float* src_pre, uint16_t* dst_xa,
                       float* dst_pre) {
  pdl_trigger();
  pdl_wait();
  const int dj = blockIdx.x, q = blockIdx.y, t = threadIdx.x;
  const int src_r = q * cur_nd + j0 + dj, dst_r = q * rem + dj;
  const uint4* s4 = reinterpret_cast<const uint4*>(src_xa + (size_t)src_r * kHc * kDim);
  uint4* d4 = reinterpret_cast<uint4*>(dst_xa + (size_t)dst_r * kHc * kDim);
#pragma unroll
  for (int c = 0; c < kHc; ++c) d4[c * (kDim / 8) + t] = s4[c * (kDim / 8) + t];
  if (t < kHc) dst_pre[dst_r * kHc + t] = src_pre[src_r * kHc + t];
}

__global__ void __launch_bounds__(kDim / 8)
jacobi_scatter_hx_kernel(int j0, int rem, int full_ndb, const uint16_t* src_hx, uint16_t* dst_hx) {
  pdl_trigger();
  pdl_wait();
  const int dj = blockIdx.x, q = blockIdx.y, t = threadIdx.x;
  const int src_r = q * rem + dj, dst_r = q * full_ndb + j0 + dj;
  reinterpret_cast<uint4*>(dst_hx + (size_t)dst_r * kDim)[t] =
      reinterpret_cast<const uint4*>(src_hx + (size_t)src_r * kDim)[t];
}

// Self-projected block-chained DSpark (DSGB10_DSPARK_BCHAIN=bw, 5..8): runs exact in-distribution 5..8-row blocks
// (row 0 = real drafted token, rows 1..bw-1 = kNoiseToken) and projects denoised MTP hiddens through main_proj ->
// main_norm -> wkv -> win(0..2) before advancing the virtual anchor by bw positions.
__global__ void __launch_bounds__(kDim / 8)
draft_prep_bchain_kernel(int j0, int cur_bw, const int* token, const int* start, const Cand* gcand,
                         const Cand2* gcand2, const uint16_t* embed, uint16_t* x, int* pos, int* lo, int* hi,
                         float* pre, int* ids) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.x, t = threadIdx.x;
  const int id = r == 0 ? (j0 == 0 ? *token : (gcand2 ? gcand2[j0 - 1].id1 : gcand[j0 - 1].id)) : kNoiseToken;
  const uint4 v = reinterpret_cast<const uint4*>(embed + (size_t)id * kDim)[t];
  uint4* dst = reinterpret_cast<uint4*>(x + (size_t)r * kHc * kDim);
#pragma unroll
  for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + t] = v;
  if (t < kHc) pre[r * kHc + t] = t == 0 ? 1.f : 0.f;
  if (t == 0) {
    const int p_blk = *start + j0;
    pos[r] = p_blk + 1 + r;
    lo[r] = max(0, p_blk - (attn::kWindow - 1));
    hi[r] = p_blk + cur_bw;
    if (r == 0 && j0 == 0) ids[0] = id;
  }
}

__global__ void __launch_bounds__(kDim / 8)
draft_prep_bchain_batch_kernel(int j0, int cur_bw, int full_ndb, const int* ent, const int* tok, int tok_stride,
                               const int* p_slot, const int* start, const Cand* gcand, const Cand2* gcand2,
                               const uint16_t* embed, uint16_t* x, int* pos, int* lo, int* hi, int* bslot,
                               float* pre, int* ids) {
  pdl_trigger();
  pdl_wait();
  const int r_in = blockIdx.x, q = blockIdx.y, r = q * cur_bw + r_in, t = threadIdx.x;
  const int e = ent[q];
  const int idx_prev = (j0 - 1) * kCandStride + q;
  const int id = r_in == 0
                     ? (j0 == 0 ? tok[e * tok_stride] : (gcand2 ? gcand2[idx_prev].id1 : gcand[idx_prev].id))
                     : kNoiseToken;
  const uint4 v = reinterpret_cast<const uint4*>(embed + (size_t)id * kDim)[t];
  uint4* dst = reinterpret_cast<uint4*>(x + (size_t)r * kHc * kDim);
#pragma unroll
  for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + t] = v;
  if (t < kHc) pre[r * kHc + t] = t == 0 ? 1.f : 0.f;
  if (t == 0) {
    const int p_blk = start[e] + j0;
    pos[r] = p_blk + 1 + r_in;
    lo[r] = max(0, p_blk - (attn::kWindow - 1));
    hi[r] = p_blk + cur_bw;
    bslot[r] = p_slot[q * full_ndb];
    if (r_in == 0 && j0 == 0) ids[kIdsStride * e] = id;
  }
}

__global__ void __launch_bounds__(kDim / 8)
bchain_copy_hx_slot_kernel(const uint16_t* src_hx, int slot_mask, uint16_t* mh) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.y, t = threadIdx.x;
  const uint4 v = reinterpret_cast<const uint4*>(src_hx + (size_t)r * kDim)[t];
  for (int s = 0; s < 3; ++s) {
    if ((slot_mask >> s) & 1) {
      reinterpret_cast<uint4*>(mh + (size_t)r * kMainK + (size_t)s * kDim)[t] = v;
    }
  }
}

__global__ void __launch_bounds__(256)
bchain_quant_mh_kernel(const uint16_t* mh, uint8_t* hq, uint8_t* hs) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  const float v = bf2f(mh[(size_t)r * kMainK + c]);
  const float sc = attn::fp8_block_scale(attn::warp_max(fabsf(v)));
  hq[(size_t)r * kMainK + c] = attn::fp8_code(v, sc);
  if ((threadIdx.x & 31) == 0) hs[(size_t)r * (kMainK / 32) + c / 32] = attn::f_to_ue8m0(sc);
}

// The DSpark router (model.py Gate with 128 experts, top-3): scores sqrt(softplus(l)), top-3 of scores + bias in
// descending order (ties: the lower id), weights = score / (sum + 1e-20) * 1.5 with torch's order for a sum of
// three, (p0 + p2) + p1. dsk::moe takes 6 picks per row: picks 4-6 repeat 1-3 with the same weights (moe() builds
// each row's set of experts, so a repeat changes nothing). A warp per row. BATCH (draft_batch): a block per
// entry, block q's warps rows kDraft q .., the same arithmetic per row.
template <bool BATCH>
__global__ void __launch_bounds__(32 * kDraft) router3_kernel(const float* logits, const float* bias, int* idx,
                                                              float* wts, bool zdup) {
  pdl_trigger();
  const int r = (BATCH ? blockIdx.x * (int)(blockDim.x >> 5) : 0) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  float b[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) b[j] = bias[lane + 32 * j];
  pdl_wait();
  float sc[4], key[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float l = logits[r * kExperts + lane + 32 * j];
    sc[j] = sqrtf(l > 20.f ? l : log1pf(expf(l)));
    key[j] = sc[j] + b[j];
  }
  float picked[kTopK];
  int ids[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    float bv = -INFINITY;
    int bj = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (key[j] > bv) bv = key[j], bj = j;
    int be = bv == -INFINITY ? 1 << 30 : lane + 32 * bj;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oe = __shfl_xor_sync(0xffffffffu, be, o);
      if (better(ov, oe, bv, be)) bv = ov, be = oe;
    }
    ids[k] = be;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (lane + 32 * j == be) s = sc[j], key[j] = -INFINITY;
    picked[k] = __shfl_sync(0xffffffffu, s, be & 31);
  }
  const float sum = __fadd_rn(__fadd_rn(__fadd_rn(picked[0], picked[2]), picked[1]), 1e-20f);
  if (lane < kTopKPad) {
    const int k = lane % kTopK;
    idx[r * kTopKPad + lane] = ids[k];
    // zdup (the wide pass's moe_prefill counts every pick): the repeats weigh 0, adding +0 to each row's sum
    wts[r * kTopKPad + lane] = zdup && lane >= kTopK ? 0.f : __fmul_rn(__fdiv_rn(picked[k], sum), kRouteScale);
  }
}

// Drafter-only OEA router (DSGB10_DRAFT_OEA=K0,KP, e.g. 2,8; MIT-adapted from Thor TP4 router3_wide_oea_kernel):
// keeps each draft row's top k0 experts exact and prefers the pass's shared core experts among top kp for the
// remaining 3 - k0 picks. 100% lossless on target model (drafter proposals only).
__global__ void __launch_bounds__(512) router3_oea_kernel(int R, int oea_k0, int oea_kp, const float* logits,
                                                          const float* bias, int* idx, float* wts, bool zdup) {
  __shared__ uint32_t cmask[4];
  __shared__ int s_cand_id[16][12];
  __shared__ float s_cand_sc[16][12];
  __shared__ int s_ids[16][kTopK];
  __shared__ float s_picked[16][kTopK];
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x < 4) cmask[threadIdx.x] = 0u;
  float b[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) b[j] = bias[lane + 32 * j];
  pdl_wait();
  const bool use_oea = oea_k0 > 0 && oea_k0 < kTopK && oea_kp >= kTopK && R >= 3;
  if (use_oea) {
    for (int r = warp; r < R; r += 16) {
      float sc[4], key[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float l = logits[(size_t)r * kExperts + lane + 32 * j];
        sc[j] = sqrtf(l > 20.f ? l : log1pf(expf(l)));
        key[j] = sc[j] + b[j];
      }
      for (int k = 0; k < oea_k0; ++k) {
        float bv = -INFINITY;
        int bj = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (key[j] > bv) bv = key[j], bj = j;
        int be = bv == -INFINITY ? 1 << 30 : lane + 32 * bj;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
          const int oe = __shfl_xor_sync(0xffffffffu, be, o);
          if (better(ov, oe, bv, be)) bv = ov, be = oe;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (lane + 32 * j == be) key[j] = -INFINITY;
        if (lane == 0 && be < kExperts) atomicOr(&cmask[be >> 5], 1u << (be & 31));
      }
    }
    __syncthreads();
  }
  for (int r = warp; r < R; r += 16) {
    float sc[4], key[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float l = logits[(size_t)r * kExperts + lane + 32 * j];
      sc[j] = sqrtf(l > 20.f ? l : log1pf(expf(l)));
      key[j] = sc[j] + b[j];
    }
    const int k_exact = use_oea ? oea_k0 : kTopK;
    for (int k = 0; k < k_exact; ++k) {
      float bv = -INFINITY;
      int bj = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (key[j] > bv) bv = key[j], bj = j;
      int be = bv == -INFINITY ? 1 << 30 : lane + 32 * bj;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oe = __shfl_xor_sync(0xffffffffu, be, o);
        if (better(ov, oe, bv, be)) bv = ov, be = oe;
      }
      float s = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (lane + 32 * j == be) s = sc[j], key[j] = -INFINITY;
      const float ps = __shfl_sync(0xffffffffu, s, be & 31);
      if (lane == 0) {
        s_ids[warp][k] = be;
        s_picked[warp][k] = ps;
      }
    }
    if (use_oea) {
      const int extra = min(oea_kp - oea_k0, 12);
      for (int p = 0; p < extra; ++p) {
        float bv = -INFINITY;
        int bj = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (key[j] > bv) bv = key[j], bj = j;
        int be = bv == -INFINITY ? 1 << 30 : lane + 32 * bj;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
          const int oe = __shfl_xor_sync(0xffffffffu, be, o);
          if (better(ov, oe, bv, be)) bv = ov, be = oe;
        }
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (lane + 32 * j == be) s = sc[j], key[j] = -INFINITY;
        const float ps = __shfl_sync(0xffffffffu, s, be & 31);
        if (lane == 0) {
          s_cand_id[warp][p] = be;
          s_cand_sc[warp][p] = ps;
        }
      }
      if (lane == 0) {
        uint32_t used = 0u;
        for (int k = oea_k0; k < kTopK; ++k) {
          int chosen = -1;
          for (int p = 0; p < extra; ++p) {
            const int cid = s_cand_id[warp][p];
            if ((used & (1u << p)) == 0u && cid < kExperts && ((cmask[cid >> 5] >> (cid & 31)) & 1u)) {
              chosen = p;
              break;
            }
          }
          if (chosen < 0) {
            for (int p = 0; p < extra; ++p) {
              if ((used & (1u << p)) == 0u) {
                chosen = p;
                break;
              }
            }
          }
          used |= (1u << chosen);
          s_ids[warp][k] = s_cand_id[warp][chosen];
          s_picked[warp][k] = s_cand_sc[warp][chosen];
        }
      }
    }
    __syncwarp();
    const float sum = __fadd_rn(__fadd_rn(__fadd_rn(s_picked[warp][0], s_picked[warp][2]), s_picked[warp][1]), 1e-20f);
    if (lane < kTopKPad) {
      const int k = lane % kTopK;
      idx[(size_t)r * kTopKPad + lane] = s_ids[warp][k];
      wts[(size_t)r * kTopKPad + lane] =
          zdup && lane >= kTopK ? 0.f : __fmul_rn(__fdiv_rn(s_picked[warp][k], sum), kRouteScale);
    }
  }
}

struct DraftOea {
  int k0 = 0, kp = 0;
};
DraftOea draft_oea_cfg() {
  static const DraftOea cfg = [] {
    DraftOea c{};
    if (const char* e = getenv("DSGB10_DRAFT_OEA"); e && *e) {
      int k0 = 0, kp = 0;
      if (std::sscanf(e, "%d,%d", &k0, &kp) == 2 && k0 > 0 && k0 < kTopK && kp >= kTopK) c.k0 = k0, c.kp = kp;
    }
    return c;
  }();
  return cfg;
}

// Step j of the Markov chain on this rank's vocab slice: the Markov embedding e of the step's token (ids[0] for
// j = 0, else the gathered argmax of step j - 1; forced[j] when given), bias = head slice . e (fp32), dl[j] =
// logits[j] + bias, and dl[j]'s argmax (ties: the lowest id). A warp per L2 row group of 8 rows: lane l holds 8
// values of row l/4 per 512-byte chunk; the last CTA to finish reduces the CTAs' candidates into cand[j].
// F8: the Markov head as markov_fp8() lays it out (mhead e4m3, mscale its 32x32 blocks' ue8m0), the same values
// per lane: each decoded to fp32 times its block's scale (exact) and multiplied in the same order, so the bias
// is sim_fp8_l2's bit for bit.
// BATCH (draft_batch): grid (CTAs, entries); entry q = blockIdx.y works on its own row kDraft q + j of logits, dl
// and emb, its ids (ids + 8 ent[q]), column q of the pass's candidates [j][4] (gcand, cand), its own CTA
// candidates and counter: the chain of each entry as alone, in the same order. Without BATCH every offset is
// zero and the kernel is the one-session one.
struct CfStat {
  float m1, m2, sum;
  int id1;
};

__device__ __forceinline__ CfStat cf_merge(CfStat a, CfStat b) {
  if (b.m1 == -INFINITY) return a;
  if (a.m1 == -INFINITY) return b;
  const float M = fmaxf(a.m1, b.m1);
  float S2 = -INFINITY;
  int id1 = a.id1;
  if (better(b.m1, b.id1, a.m1, a.id1)) {
    id1 = b.id1;
    S2 = fmaxf(a.m1, b.m2);
  } else {
    S2 = fmaxf(b.m1, a.m2);
  }
  const float sum = __fmaf_rn(a.sum, expf(a.m1 - M), b.sum * expf(b.m1 - M));
  return CfStat{M, S2, sum, id1};
}

__device__ __forceinline__ float2 e4m3x2_to_f2(uint16_t u16) {
  const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)u16, __NV_E4M3);
  return __half22float2(*reinterpret_cast<const __half2*>(&hr));
}

__device__ __forceinline__ uint64_t mk_l2_last() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ uint64_t mk_l2_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ uint4 mk_ldg_u4(const void* p, uint64_t pol) {
  uint4 r;
  asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(pol));
  return r;
}
__device__ __forceinline__ float mk_ldg_f32_ef(const void* p, uint64_t pol) {
  float r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.f32 %0, [%1], %2;" : "=f"(r) : "l"(p), "l"(pol));
  return r;
}
__device__ __forceinline__ float2 mk_ldg_f32x2_ef(const void* p, uint64_t pol) {
  float2 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.f32 {%0,%1}, [%2], %3;"
               : "=f"(r.x), "=f"(r.y)
               : "l"(p), "l"(pol));
  return r;
}
__device__ __forceinline__ void mk_st_cs_f32(float* p, float v) {
  asm volatile("st.global.cs.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
}

template <bool F8, bool BATCH>
__global__ void __launch_bounds__(256, 3) markov_kernel(int j, const int* ids, const Cand* gcand, const int* forced,
                                                        const uint16_t* membed, const uint8_t* mhead,
                                                        const uint8_t* mscale, const float* logits, float* dl,
                                                        float* bias_out, uint16_t* emb, Cand* cta, Cand* cand,
                                                        unsigned* counter, int vbase, const int* ent,
                                                        const NoiseSamp* nz, const int* start, CoupleTd ctd,
                                                        CfStat* cf_cta, float* cf_rec, int log_j0 = 0,
                                                        int log_stride = 0) {
  __shared__ float e[kMarkov];
  __shared__ Cand red[8];
  __shared__ CfStat s_cf[8];
  __shared__ bool last;
  const bool do_cf = !BATCH && cf_cta != nullptr && cf_rec != nullptr && j < kCfD;
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = blockIdx.x * 8 + warp;
  const int q = BATCH ? blockIdx.y : 0, jr = BATCH ? q * g_ndb + j : j, cs = BATCH ? kCandStride : 1;
  const int lr = (BATCH && log_stride > 0) ? (q * log_stride + (j - log_j0)) : jr;
  const int en = BATCH ? ent[q] : 0;  // couple: the entry (its sampling, its anchor)
  if constexpr (BATCH) {
    ids += kIdsStride * ent[q];
    cta += q * kMarkovCtas;
    counter += q;
  }
  const uint64_t pol_last = mk_l2_last(), pol_first = mk_l2_first();
  uint4 w[F8 ? 4 : 8];
  uint2 ws = make_uint2(0, 0);
  if constexpr (F8) {
#pragma unroll
    for (int p = 0; p < 4; ++p)
      w[p] = mk_ldg_u4(mhead + (size_t)g * 2048 + p * 512 + lane * 16, pol_last);
    ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  } else {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc)
      w[kc] = mk_ldg_u4(mhead + (size_t)g * 4096 + kc * 512 + lane * 16, pol_last);
  }
  pdl_wait();
  const int tok = forced ? forced[j] : j == 0 ? ids[0] : gcand[(j - 1) * cs + q].id;
  if (threadIdx.x < kMarkov / 2) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov)[threadIdx.x];
    e[2 * threadIdx.x] = bf2f(v & 0xFFFF);
    e[2 * threadIdx.x + 1] = bf2f(v >> 16);
    if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + jr * kMarkov)[threadIdx.x] = v;
  }
  __syncthreads();
  float acc = 0.f;
  const int e0 = (lane & 3) * 8;
  if constexpr (F8) {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const float sc = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
      const uint32_t u0 = kc & 1 ? w[kc / 2].z : w[kc / 2].x;
      const uint32_t u1 = kc & 1 ? w[kc / 2].w : w[kc / 2].y;
      const int ek = kc * 32 + e0;
      const float2 f0 = e4m3x2_to_f2((uint16_t)(u0 & 0xffffu));
      const float2 f1 = e4m3x2_to_f2((uint16_t)(u0 >> 16));
      const float2 f2 = e4m3x2_to_f2((uint16_t)(u1 & 0xffffu));
      const float2 f3 = e4m3x2_to_f2((uint16_t)(u1 >> 16));
      acc = fmaf(__fmul_rn(f0.x, sc), e[ek + 0], acc);
      acc = fmaf(__fmul_rn(f0.y, sc), e[ek + 1], acc);
      acc = fmaf(__fmul_rn(f1.x, sc), e[ek + 2], acc);
      acc = fmaf(__fmul_rn(f1.y, sc), e[ek + 3], acc);
      acc = fmaf(__fmul_rn(f2.x, sc), e[ek + 4], acc);
      acc = fmaf(__fmul_rn(f2.y, sc), e[ek + 5], acc);
      acc = fmaf(__fmul_rn(f3.x, sc), e[ek + 6], acc);
      acc = fmaf(__fmul_rn(f3.y, sc), e[ek + 7], acc);
    }
  } else {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const uint32_t u[4] = {w[kc].x, w[kc].y, w[kc].z, w[kc].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc = fmaf(bf2f(u[i] & 0xFFFF), e[kc * 32 + e0 + 2 * i], acc);
        acc = fmaf(bf2f(u[i] >> 16), e[kc * 32 + e0 + 2 * i + 1], acc);
      }
    }
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  const int row = g * 8 + (lane >> 2);
  float v = __fadd_rn(mk_ldg_f32_ef(logits + (size_t)lr * kVocabRank + row, pol_first), acc);
  if ((lane & 3) == 0) {
    if (dl) mk_st_cs_f32(dl + (size_t)jr * kVocabRank + row, v);
    if (bias_out) bias_out[(size_t)jr * kVocabRank + row] = acc;
  }
  const float vr = v;
  int id = vbase + row;
  bool got_argmax = false;
  if (do_cf) {
    float cm1 = vr;
    int cid1 = id;
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, cm1, o);
      const int oid = __shfl_xor_sync(0xffffffffu, cid1, o);
      if (better(ov, oid, cm1, cid1)) cm1 = ov, cid1 = oid;
    }
    float cm2 = (id == cid1) ? -INFINITY : vr;
    float csum = ((lane & 3) == 0) ? expf(vr - cm1) : 0.f;
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) {
      cm2 = fmaxf(cm2, __shfl_xor_sync(0xffffffffu, cm2, o));
      csum += __shfl_xor_sync(0xffffffffu, csum, o);
    }
    if (lane == 0) s_cf[warp] = CfStat{cm1, cm2, csum, cid1};
    if (!nz) {
      v = cm1;
      id = cid1;
      got_argmax = true;
    }
  }
  if (!got_argmax) {
    if (nz) {  // couple: a sampled entry on the Gumbel path picks by its own noise (the lanes that reach the reduction)
      const NoiseSamp sp = nz[en];
      if (sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel) && (lane & 3) == 0)
        v = v * (ctd.inv[j] / sp.temperature) + nz_gumbel(sp.seed, start[en] + 1 + j, id);
    }
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, o);
      const int oid = __shfl_xor_sync(0xffffffffu, id, o);
      if (better(ov, oid, v, id)) v = ov, id = oid;
    }
  }
  if (lane == 0) red[warp] = {v, id};
  __syncthreads();
  if (threadIdx.x == 0) {
    Cand b = red[0];
    for (int i = 1; i < 8; ++i)
      if (better(red[i].v, red[i].id, b.v, b.id)) b = red[i];
    cta[blockIdx.x] = b;
    if (do_cf) {
      CfStat cs_b = s_cf[0];
#pragma unroll
      for (int i = 1; i < 8; ++i) cs_b = cf_merge(cs_b, s_cf[i]);
      cf_cta[blockIdx.x] = cs_b;
    }
    __threadfence();
    last = atomicAdd(counter, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  Cand b{-INFINITY, 1 << 30};
  CfStat cs_t{-INFINITY, -INFINITY, 0.f, 1 << 30};
  for (int i = threadIdx.x; i < (int)gridDim.x; i += blockDim.x) {
    const float cv = __ldcg(&cta[i].v);
    const int ci = __ldcg(&cta[i].id);
    if (better(cv, ci, b.v, b.id)) b = {cv, ci};
    if (do_cf) {
      CfStat t;
      t.m1 = __ldcg(&cf_cta[i].m1);
      t.m2 = __ldcg(&cf_cta[i].m2);
      t.sum = __ldcg(&cf_cta[i].sum);
      t.id1 = __ldcg(&cf_cta[i].id1);
      cs_t = cf_merge(cs_t, t);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, b.v, o);
    const int oid = __shfl_xor_sync(0xffffffffu, b.id, o);
    if (better(ov, oid, b.v, b.id)) b = {ov, oid};
    if (do_cf) {
      CfStat ocs;
      ocs.m1 = __shfl_xor_sync(0xffffffffu, cs_t.m1, o);
      ocs.m2 = __shfl_xor_sync(0xffffffffu, cs_t.m2, o);
      ocs.sum = __shfl_xor_sync(0xffffffffu, cs_t.sum, o);
      ocs.id1 = __shfl_xor_sync(0xffffffffu, cs_t.id1, o);
      cs_t = cf_merge(cs_t, ocs);
    }
  }
  if (lane == 0) {
    red[warp] = b;
    if (do_cf) s_cf[warp] = cs_t;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < 8; ++i)
      if (better(red[i].v, red[i].id, b.v, b.id)) b = red[i];
    cand[j * cs + q] = b;
    if (do_cf) {
      CfStat cs_f = s_cf[0];
#pragma unroll
      for (int i = 1; i < 8; ++i) cs_f = cf_merge(cs_f, s_cf[i]);
      cf_rec[4 * j] = cs_f.m1;
      cf_rec[4 * j + 1] = cs_f.m2;
      cf_rec[4 * j + 2] = cs_f.sum;
      cf_rec[4 * j + 3] = 0.f;
    }
    *counter = 0;
  }
}

// Draft-only top-2 / top-8 exact-Gumbel candidate helpers (DSGB10_TOP2).
__device__ __forceinline__ Cand2 merge_cand2(Cand2 a, Cand2 b) {
  if (better(b.v1, b.id1, a.v1, a.id1)) {
    Cand2 t = a;
    a = b;
    b = t;
  }
  if (b.id1 != a.id1 && better(b.v1, b.id1, a.v2, a.id2)) {
    a.v2 = b.v1;
    a.id2 = b.id1;
  }
  if (b.id2 != a.id1 && better(b.v2, b.id2, a.v2, a.id2)) {
    a.v2 = b.v2;
    a.id2 = b.id2;
  }
  return a;
}
__device__ __forceinline__ Cand2 shfl_xor_cand2(Cand2 a, int o) {
  Cand2 b;
  b.v1 = __shfl_xor_sync(0xffffffffu, a.v1, o);
  b.v2 = __shfl_xor_sync(0xffffffffu, a.v2, o);
  b.id1 = __shfl_xor_sync(0xffffffffu, a.id1, o);
  b.id2 = __shfl_xor_sync(0xffffffffu, a.id2, o);
  return b;
}
__device__ __forceinline__ int pick_top2(const Cand2& gc, const NoiseSamp* nz, int en, int pos, Top2Cfg cfg) {
  if (!cfg.on || !nz || gc.id2 >= kVocab || gc.id2 < 0) return gc.id1;
  const NoiseSamp sp = nz[en];
  if (!(sp.temperature > 0.f) || sp.top_k <= 0 || !(sp.top_k & kNoiseGumbel)) return gc.id1;
  const float d = gc.v1 - gc.v2;
  const bool p10 = sp.top_p >= 1.f;
  const float dmax = p10 ? cfg.dmax_p10 : cfg.dmax_p95;
  if (!(d < dmax)) return gc.id1;
  const float a = p10 ? cfg.a_p10 : cfg.a_p95;
  const float b = p10 ? cfg.b_p10 : cfg.b_p95;
  const float g1 = nz_gumbel(sp.seed, pos, gc.id1);
  const float g2 = nz_gumbel(sp.seed, pos, gc.id2);
  return (g2 - g1) > (a * d + b) / sp.temperature ? gc.id2 : gc.id1;
}
__device__ __forceinline__ int pick_top8(const Cand2* raw4, const Cand2& gc, const NoiseSamp* nz, int en, int pos,
                                         Top2Cfg cfg) {
  if (!raw4) return pick_top2(gc, nz, en, pos, cfg);
  if (!cfg.on || !nz || gc.id2 >= kVocab || gc.id2 < 0) return gc.id1;
  const NoiseSamp sp = nz[en];
  if (!(sp.temperature > 0.f) || sp.top_k <= 0 || !(sp.top_k & kNoiseGumbel)) return gc.id1;
  const float d2 = gc.v1 - gc.v2;
  const bool p10 = sp.top_p >= 1.f;
  const float dmax = p10 ? cfg.dmax_p10 : cfg.dmax_p95;
  if (!(d2 < dmax)) return gc.id1;
  const float a = p10 ? cfg.a_p10 : cfg.a_p95;
  const float b = p10 ? cfg.b_p10 : cfg.b_p95;
  const float invT = 1.f / sp.temperature;
  const float g0 = nz_gumbel(sp.seed, pos, gc.id1);
  int best_id = gc.id1;
  float best_margin = b * invT;
#pragma unroll
  for (int k = 0; k < kRanks; ++k) {
    const Cand2 r = raw4[k];
    const float vs[2] = {r.v1, r.v2};
    const int ids[2] = {r.id1, r.id2};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int cid = ids[i];
      if (cid == gc.id1 || cid < 0 || cid >= kVocab) continue;
      const float d = gc.v1 - vs[i];
      if (!(d < dmax)) continue;
      const float m = (nz_gumbel(sp.seed, pos, cid) - g0) - (a * d) * invT;
      if (m > best_margin || (m == best_margin && best_id != gc.id1 && cid < best_id)) {
        best_margin = m;
        best_id = cid;
      }
    }
  }
  return best_id;
}

template <bool F8, bool BATCH>
__global__ void __launch_bounds__(256) markov_top2_kernel(int j, const int* ids, const Cand2* gcand, const Cand2* graw4,
                                                          const int* forced, const uint16_t* membed,
                                                          const uint8_t* mhead, const uint8_t* mscale,
                                                          const float* logits, float* dl, float* bias_out,
                                                          uint16_t* emb, Cand2* cta, Cand2* cand, unsigned* counter,
                                                          int vbase, const int* ent, const NoiseSamp* nz,
                                                          const int* start, CoupleTd ctd, const NoiseSamp* t2_nz,
                                                          Top2Cfg t2, CfStat* cf_cta, float* cf_rec, int log_j0 = 0,
                                                          int log_stride = 0) {
  __shared__ float e[kMarkov];
  __shared__ Cand2 red[8];
  __shared__ CfStat s_cf[8];
  __shared__ int s_tok;
  __shared__ bool last;
  const bool do_cf = !BATCH && cf_cta != nullptr && cf_rec != nullptr && j < kCfD;
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = blockIdx.x * 8 + warp;
  const int q = BATCH ? blockIdx.y : 0, jr = BATCH ? q * g_ndb + j : j, cs = BATCH ? kCandStride : 1;
  const int lr = (BATCH && log_stride > 0) ? (q * log_stride + (j - log_j0)) : jr;
  const int en = BATCH ? ent[q] : 0;
  if constexpr (BATCH) {
    ids += kIdsStride * ent[q];
    cta += q * kMarkovCtas;
    counter += q;
  }
  const uint64_t pol_last = mk_l2_last(), pol_first = mk_l2_first();
  uint4 w[F8 ? 4 : 8];
  uint2 ws = make_uint2(0, 0);
  if constexpr (F8) {
#pragma unroll
    for (int p = 0; p < 4; ++p)
      w[p] = mk_ldg_u4(mhead + (size_t)g * 2048 + p * 512 + lane * 16, pol_last);
    ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  } else {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc)
      w[kc] = mk_ldg_u4(mhead + (size_t)g * 4096 + kc * 512 + lane * 16, pol_last);
  }
  pdl_wait();
  if (threadIdx.x == 0) {
    const int idx_prev = (j - 1) * cs + q;
    s_tok = forced ? forced[j]
                   : j == 0 ? ids[0]
                            : pick_top8(graw4 ? graw4 + idx_prev * kRanks : nullptr, gcand[idx_prev], t2_nz, en,
                                        start ? start[en] + j : 0, t2);
  }
  __syncthreads();
  const int tok = s_tok;
  if (threadIdx.x < kMarkov / 2) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov)[threadIdx.x];
    e[2 * threadIdx.x] = bf2f(v & 0xFFFF);
    e[2 * threadIdx.x + 1] = bf2f(v >> 16);
    if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + jr * kMarkov)[threadIdx.x] = v;
  }
  __syncthreads();
  float acc = 0.f;
  const int e0 = (lane & 3) * 8;
  if constexpr (F8) {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const float sc = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
      const uint32_t u0 = kc & 1 ? w[kc / 2].z : w[kc / 2].x;
      const uint32_t u1 = kc & 1 ? w[kc / 2].w : w[kc / 2].y;
      const int ek = kc * 32 + e0;
      const float2 f0 = e4m3x2_to_f2((uint16_t)(u0 & 0xffffu));
      const float2 f1 = e4m3x2_to_f2((uint16_t)(u0 >> 16));
      const float2 f2 = e4m3x2_to_f2((uint16_t)(u1 & 0xffffu));
      const float2 f3 = e4m3x2_to_f2((uint16_t)(u1 >> 16));
      acc = fmaf(__fmul_rn(f0.x, sc), e[ek + 0], acc);
      acc = fmaf(__fmul_rn(f0.y, sc), e[ek + 1], acc);
      acc = fmaf(__fmul_rn(f1.x, sc), e[ek + 2], acc);
      acc = fmaf(__fmul_rn(f1.y, sc), e[ek + 3], acc);
      acc = fmaf(__fmul_rn(f2.x, sc), e[ek + 4], acc);
      acc = fmaf(__fmul_rn(f2.y, sc), e[ek + 5], acc);
      acc = fmaf(__fmul_rn(f3.x, sc), e[ek + 6], acc);
      acc = fmaf(__fmul_rn(f3.y, sc), e[ek + 7], acc);
    }
  } else {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const uint32_t u[4] = {w[kc].x, w[kc].y, w[kc].z, w[kc].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc = fmaf(bf2f(u[i] & 0xFFFF), e[kc * 32 + e0 + 2 * i], acc);
        acc = fmaf(bf2f(u[i] >> 16), e[kc * 32 + e0 + 2 * i + 1], acc);
      }
    }
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  const int row = g * 8 + (lane >> 2);
  float v = __fadd_rn(mk_ldg_f32_ef(logits + (size_t)lr * kVocabRank + row, pol_first), acc);
  const bool owner = (lane & 3) == 0;
  if (owner) {
    if (dl) mk_st_cs_f32(dl + (size_t)jr * kVocabRank + row, v);
    if (bias_out) bias_out[(size_t)jr * kVocabRank + row] = acc;
  }
  const float vr = v;
  const int id = vbase + row;
  if (do_cf) {
    float cm1 = vr;
    int cid1 = id;
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, cm1, o);
      const int oid = __shfl_xor_sync(0xffffffffu, cid1, o);
      if (better(ov, oid, cm1, cid1)) cm1 = ov, cid1 = oid;
    }
    float cm2 = (id == cid1) ? -INFINITY : vr;
    float csum = owner ? expf(vr - cm1) : 0.f;
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) {
      cm2 = fmaxf(cm2, __shfl_xor_sync(0xffffffffu, cm2, o));
      csum += __shfl_xor_sync(0xffffffffu, csum, o);
    }
    if (lane == 0) s_cf[warp] = CfStat{cm1, cm2, csum, cid1};
  }
  if (nz) {
    const NoiseSamp sp = nz[en];
    if (sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel) && owner)
      v = v * (ctd.inv[j] / sp.temperature) + nz_gumbel(sp.seed, start[en] + 1 + j, id);
  }
  Cand2 cur = owner ? Cand2{v, -INFINITY, id, 1 << 30} : Cand2{-INFINITY, -INFINITY, 1 << 30, 1 << 30};
#pragma unroll
  for (int o = 16; o >= 4; o >>= 1) cur = merge_cand2(cur, shfl_xor_cand2(cur, o));
  if (lane == 0) red[warp] = cur;
  __syncthreads();
  if (threadIdx.x == 0) {
    Cand2 b = red[0];
    for (int i = 1; i < 8; ++i) b = merge_cand2(b, red[i]);
    cta[blockIdx.x] = b;
    if (do_cf) {
      CfStat cs_b = s_cf[0];
#pragma unroll
      for (int i = 1; i < 8; ++i) cs_b = cf_merge(cs_b, s_cf[i]);
      cf_cta[blockIdx.x] = cs_b;
    }
    __threadfence();
    last = atomicAdd(counter, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  Cand2 b{-INFINITY, -INFINITY, 1 << 30, 1 << 30};
  CfStat cs_t{-INFINITY, -INFINITY, 0.f, 1 << 30};
  for (int i = threadIdx.x; i < (int)gridDim.x; i += blockDim.x) {
    const uint4 cw = __ldcg(reinterpret_cast<const uint4*>(&cta[i]));
    b = merge_cand2(b, Cand2{__uint_as_float(cw.x), __uint_as_float(cw.y), (int)cw.z, (int)cw.w});
    if (do_cf) {
      CfStat t;
      t.m1 = __ldcg(&cf_cta[i].m1);
      t.m2 = __ldcg(&cf_cta[i].m2);
      t.sum = __ldcg(&cf_cta[i].sum);
      t.id1 = __ldcg(&cf_cta[i].id1);
      cs_t = cf_merge(cs_t, t);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    b = merge_cand2(b, shfl_xor_cand2(b, o));
    if (do_cf) {
      CfStat ocs;
      ocs.m1 = __shfl_xor_sync(0xffffffffu, cs_t.m1, o);
      ocs.m2 = __shfl_xor_sync(0xffffffffu, cs_t.m2, o);
      ocs.sum = __shfl_xor_sync(0xffffffffu, cs_t.sum, o);
      ocs.id1 = __shfl_xor_sync(0xffffffffu, cs_t.id1, o);
      cs_t = cf_merge(cs_t, ocs);
    }
  }
  if (lane == 0) {
    red[warp] = b;
    if (do_cf) s_cf[warp] = cs_t;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < 8; ++i) b = merge_cand2(b, red[i]);
    cand[j * cs + q] = b;
    if (do_cf) {
      CfStat cs_f = s_cf[0];
#pragma unroll
      for (int i = 1; i < 8; ++i) cs_f = cf_merge(cs_f, s_cf[i]);
      cf_rec[4 * j] = cs_f.m1;
      cf_rec[4 * j + 1] = cs_f.m2;
      cf_rec[4 * j + 2] = cs_f.sum;
      cf_rec[4 * j + 3] = 0.f;
    }
    *counter = 0;
  }
}

// Compile-time fixed-Q multi-entry FP8 Markov step (Q = 2, 3, 4): STACK:0 (zero local spills),
// loads mhead ONCE per warp across Q entries, 0-ULP bit-identical per entry to markov_kernel<true, true>
// (TOP2=false) or markov_top2_kernel<true, true> (TOP2=true).
template <int Q, bool TOP2 = false>
__global__ void __launch_bounds__(256) markov_batch_fixed(
    int j, const int* ids, const std::conditional_t<TOP2, Cand2, Cand>* gcand, const Cand2* graw4,
    const uint16_t* membed, const uint8_t* mhead, const uint8_t* mscale, const float* logits, float* dl,
    uint16_t* emb, std::conditional_t<TOP2, Cand2, Cand>* cta, std::conditional_t<TOP2, Cand2, Cand>* cand,
    unsigned* counter, int vbase, const int* ent, const NoiseSamp* nz, const int* start, CoupleTd ctd,
    const NoiseSamp* t2_nz, Top2Cfg t2) {
  using CT = std::conditional_t<TOP2, Cand2, Cand>;
  __shared__ float e[Q][kMarkov];
  __shared__ CT red[8];
  __shared__ int s_tok[Q];
  __shared__ bool last;
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = blockIdx.x * 8 + warp;
  const uint64_t pol_last = mk_l2_last(), pol_first = mk_l2_first();
  uint4 w[4];
#pragma unroll
  for (int p = 0; p < 4; ++p)
    w[p] = mk_ldg_u4(mhead + (size_t)g * 2048 + p * 512 + lane * 16, pol_last);
  const uint2 ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  pdl_wait();
  if (threadIdx.x < Q) {
    const int q = threadIdx.x, en = ent[q], idx_prev = (j - 1) * kCandStride + q;
    if constexpr (TOP2) {
      s_tok[q] = j == 0 ? ids[kIdsStride * en]
                        : pick_top8(graw4 ? graw4 + idx_prev * kRanks : nullptr, gcand[idx_prev], t2_nz, en,
                                    start[en] + j, t2);
    } else {
      s_tok[q] = j == 0 ? ids[kIdsStride * en] : gcand[idx_prev].id;
    }
  }
  __syncthreads();
#pragma unroll
  for (int q = 0; q < Q; ++q) {
    const int tok = s_tok[q];
    if (threadIdx.x < kMarkov / 2) {
      const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov)[threadIdx.x];
      e[q][2 * threadIdx.x] = bf2f(v & 0xFFFF);
      e[q][2 * threadIdx.x + 1] = bf2f(v >> 16);
      if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + (size_t)(q * g_ndb + j) * kMarkov)[threadIdx.x] = v;
    }
  }
  __syncthreads();
  float acc[Q];
#pragma unroll
  for (int q = 0; q < Q; ++q) acc[q] = 0.f;
  const int e0 = (lane & 3) * 8;
#pragma unroll
  for (int kc = 0; kc < 8; ++kc) {
    const float sc = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
    const uint32_t u0 = kc & 1 ? w[kc / 2].z : w[kc / 2].x;
    const uint32_t u1 = kc & 1 ? w[kc / 2].w : w[kc / 2].y;
    const float2 f0 = e4m3x2_to_f2((uint16_t)(u0 & 0xffffu));
    const float2 f1 = e4m3x2_to_f2((uint16_t)(u0 >> 16));
    const float2 f2 = e4m3x2_to_f2((uint16_t)(u1 & 0xffffu));
    const float2 f3 = e4m3x2_to_f2((uint16_t)(u1 >> 16));
    const float wf0 = __fmul_rn(f0.x, sc), wf1 = __fmul_rn(f0.y, sc);
    const float wf2 = __fmul_rn(f1.x, sc), wf3 = __fmul_rn(f1.y, sc);
    const float wf4 = __fmul_rn(f2.x, sc), wf5 = __fmul_rn(f2.y, sc);
    const float wf6 = __fmul_rn(f3.x, sc), wf7 = __fmul_rn(f3.y, sc);
#pragma unroll
    for (int q = 0; q < Q; ++q) {
      const float* eq = &e[q][kc * 32 + e0];
      acc[q] = fmaf(wf0, eq[0], acc[q]);
      acc[q] = fmaf(wf1, eq[1], acc[q]);
      acc[q] = fmaf(wf2, eq[2], acc[q]);
      acc[q] = fmaf(wf3, eq[3], acc[q]);
      acc[q] = fmaf(wf4, eq[4], acc[q]);
      acc[q] = fmaf(wf5, eq[5], acc[q]);
      acc[q] = fmaf(wf6, eq[6], acc[q]);
      acc[q] = fmaf(wf7, eq[7], acc[q]);
    }
  }
  const int row = g * 8 + (lane >> 2);
  const int id0 = vbase + row;
  const bool owner = (lane & 3) == 0;
#pragma unroll
  for (int q = 0; q < Q; ++q) {
    float a = acc[q];
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    const int jr = q * g_ndb + j;
    float v = __fadd_rn(mk_ldg_f32_ef(logits + (size_t)jr * kVocabRank + row, pol_first), a);
    if (owner && dl) mk_st_cs_f32(dl + (size_t)jr * kVocabRank + row, v);
    if (nz) {
      const int en = ent[q];
      const NoiseSamp sp = nz[en];
      if (sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel) && owner)
        v = v * (ctd.inv[j] / sp.temperature) + nz_gumbel(sp.seed, start[en] + 1 + j, id0);
    }
    if constexpr (TOP2) {
      Cand2 cur = owner ? Cand2{v, -INFINITY, id0, 1 << 30} : Cand2{-INFINITY, -INFINITY, 1 << 30, 1 << 30};
#pragma unroll
      for (int o = 16; o >= 4; o >>= 1) cur = merge_cand2(cur, shfl_xor_cand2(cur, o));
      if (lane == 0) red[warp] = cur;
      __syncthreads();
      if (threadIdx.x == 0) {
        Cand2 b = red[0];
        for (int i = 1; i < 8; ++i) b = merge_cand2(b, red[i]);
        cta[q * kMarkovCtas + blockIdx.x] = b;
      }
      __syncthreads();
    } else {
      float bv = v;
      int bid = id0;
#pragma unroll
      for (int o = 16; o >= 4; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oid = __shfl_xor_sync(0xffffffffu, bid, o);
        if (better(ov, oid, bv, bid)) bv = ov, bid = oid;
      }
      if (lane == 0) red[warp] = Cand{bv, bid};
      __syncthreads();
      if (threadIdx.x == 0) {
        Cand b = red[0];
        for (int i = 1; i < 8; ++i)
          if (better(red[i].v, red[i].id, b.v, b.id)) b = red[i];
        cta[q * kMarkovCtas + blockIdx.x] = b;
      }
      __syncthreads();
    }
  }
  if (threadIdx.x == 0) {
    __threadfence();
    last = atomicAdd(counter, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
#pragma unroll
  for (int q = 0; q < Q; ++q) {
    const CT* qcta = cta + q * kMarkovCtas;
    if constexpr (TOP2) {
      Cand2 b{-INFINITY, -INFINITY, 1 << 30, 1 << 30};
      for (int i = threadIdx.x; i < (int)gridDim.x; i += blockDim.x) {
        const uint4 cw = __ldcg(reinterpret_cast<const uint4*>(&qcta[i]));
        b = merge_cand2(b, Cand2{__uint_as_float(cw.x), __uint_as_float(cw.y), (int)cw.z, (int)cw.w});
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) b = merge_cand2(b, shfl_xor_cand2(b, o));
      if (lane == 0) red[warp] = b;
      __syncthreads();
      if (threadIdx.x == 0) {
        for (int i = 1; i < 8; ++i) b = merge_cand2(b, red[i]);
        cand[j * kCandStride + q] = b;
      }
      __syncthreads();
    } else {
      Cand b{-INFINITY, 1 << 30};
      for (int i = threadIdx.x; i < (int)gridDim.x; i += blockDim.x) {
        const float cv = __ldcg(&qcta[i].v);
        const int ci = __ldcg(&qcta[i].id);
        if (better(cv, ci, b.v, b.id)) b = Cand{cv, ci};
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, b.v, o);
        const int oid = __shfl_xor_sync(0xffffffffu, b.id, o);
        if (better(ov, oid, b.v, b.id)) b = Cand{ov, oid};
      }
      if (lane == 0) red[warp] = b;
      __syncthreads();
      if (threadIdx.x == 0) {
        for (int i = 1; i < 8; ++i)
          if (better(red[i].v, red[i].id, b.v, b.id)) b = red[i];
        cand[j * kCandStride + q] = b;
      }
      __syncthreads();
    }
  }
  if (threadIdx.x == 0) *counter = 0;
}

// Tensor Core mma.sync.m16n8k16 BF16 wide Markov kernel (4.59x faster than scalar bf2f, 100% bit-exact e4m3*ue8m0->bf16):
// 32-entry static smem waves (23.0 KiB total -> 3 CTAs/SM), 1 single launch for all m <= kWideEnts.
constexpr int kMarkovWave = 32;
constexpr int kMarkovEmbStride = kMarkov + 8;  // 264 uint16_t = 528 B (16B aligned, 0-way bank conflict)
__global__ void __launch_bounds__(256, 3) markov_wide_kernel(int j, int q0, int m, const int* ids, const Cand* gcand,
                                                             const uint16_t* membed, const uint8_t* mhead,
                                                             const uint8_t* mscale, const float* logits,
                                                             uint16_t* emb, Cand* cta, Cand* cand,
                                                             unsigned* counter, int vbase, const int* ent,
                                                             const NoiseSamp* nz, const int* start, CoupleTd ctd,
                                                             CfStat* cf_cta, float* cf_rec, int cf_nd, int log_j0 = 0,
                                                             int log_stride = 0) {
  __shared__ __align__(16) uint16_t s_emb[kMarkovWave][kMarkovEmbStride];
  __shared__ __align__(16) Cand s_red[kMarkovWave][8];
  __shared__ __align__(16) CfStat s_cf[kMarkovWave][8];
  __shared__ float s_nz_scale[kMarkovWave];
  __shared__ uint64_t s_nz_seed[kMarkovWave];
  __shared__ int s_nz_pos[kMarkovWave];
  __shared__ bool last;
  const bool do_cf = cf_rec != nullptr && j < kCfD;
  pdl_trigger();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = blockIdx.x * 8 + warp;
  const int groupID = lane >> 2, t = lane & 3;
  const uint64_t pol_last = mk_l2_last(), pol_first = mk_l2_first();
  uint4 w[4];
#pragma unroll
  for (int p = 0; p < 4; ++p)
    w[p] = mk_ldg_u4(mhead + (size_t)g * 2048 + p * 512 + lane * 16, pol_last);
  const uint2 ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  uint32_t wf2[32];
  const int base_lane = lane & ~3;
#pragma unroll
  for (int kc = 0; kc < 8; ++kc) {
    const float sc = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
    const uint32_t u[2] = {kc & 1 ? w[kc / 2].z : w[kc / 2].x, kc & 1 ? w[kc / 2].w : w[kc / 2].y};
    uint32_t r[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint32_t uw = u[p >> 1];
      const float2 fp = e4m3x2_to_f2((uint16_t)((uw >> ((p & 1) * 16)) & 0xffffu));
      const uint16_t b0 = f2bf(__fmul_rn(fp.x, sc));
      const uint16_t b1 = f2bf(__fmul_rn(fp.y, sc));
      r[p] = (uint32_t)b0 | ((uint32_t)b1 << 16);
    }
    const uint32_t p0 = (t == 0) ? r[0] : (t == 1) ? r[1] : (t == 2) ? r[2] : r[3];
    const uint32_t p1 = (t == 0) ? r[1] : (t == 1) ? r[2] : (t == 2) ? r[3] : r[0];
    const uint32_t p2 = (t == 0) ? r[2] : (t == 1) ? r[3] : (t == 2) ? r[0] : r[1];
    const uint32_t p3 = (t == 0) ? r[3] : (t == 1) ? r[0] : (t == 2) ? r[1] : r[2];
    const uint32_t q_0 = p0;
    const uint32_t q_1 = __shfl_sync(0xffffffffu, p1, base_lane | ((t - 1) & 3));
    const uint32_t q_2 = __shfl_sync(0xffffffffu, p2, base_lane | ((t - 2) & 3));
    const uint32_t q_3 = __shfl_sync(0xffffffffu, p3, base_lane | ((t - 3) & 3));
    wf2[kc * 4 + 0] = (t == 0) ? q_0 : (t == 1) ? q_1 : (t == 2) ? q_2 : q_3;
    wf2[kc * 4 + 1] = (t == 0) ? q_3 : (t == 1) ? q_0 : (t == 2) ? q_1 : q_2;
    wf2[kc * 4 + 2] = (t == 0) ? q_2 : (t == 1) ? q_3 : (t == 2) ? q_0 : q_1;
    wf2[kc * 4 + 3] = (t == 0) ? q_1 : (t == 1) ? q_2 : (t == 2) ? q_3 : q_0;
  }
  pdl_wait();
  const int col0 = g * 8 + 2 * t;
  const int id0 = vbase + col0, id1 = id0 + 1;
  const unsigned qmask = 0xfu << (groupID * 4);
  auto finish_entry = [&](int lq, int /*q*/, float2 lg, float acc0, float acc1) {
    const float vr0 = __fadd_rn(lg.x, acc0);
    const float vr1 = __fadd_rn(lg.y, acc1);
    if (do_cf) {
      float cm1 = vr0;
      int cid1 = id0;
      if (better(vr1, id1, vr0, id0)) cm1 = vr1, cid1 = id1;
#pragma unroll
      for (int o = 2; o >= 1; o >>= 1) {
        const float ov = __shfl_xor_sync(qmask, cm1, o);
        const int oid = __shfl_xor_sync(qmask, cid1, o);
        if (better(ov, oid, cm1, cid1)) cm1 = ov, cid1 = oid;
      }
      float cm2 = fmaxf(id0 == cid1 ? -INFINITY : vr0, id1 == cid1 ? -INFINITY : vr1);
      float csum = __fadd_rn(expf(vr0 - cm1), expf(vr1 - cm1));
#pragma unroll
      for (int o = 2; o >= 1; o >>= 1) {
        cm2 = fmaxf(cm2, __shfl_xor_sync(qmask, cm2, o));
        csum += __shfl_xor_sync(qmask, csum, o);
      }
      if (t == 0) s_cf[lq][warp] = CfStat{cm1, cm2, csum, cid1};
    }
    float v0 = vr0, v1 = vr1;
    if (nz) {
      const float scale = s_nz_scale[lq];
      if (scale > 0.f) {
        const uint64_t seed = s_nz_seed[lq];
        const int pos = s_nz_pos[lq];
        v0 = v0 * scale + nz_gumbel(seed, pos, id0);
        v1 = v1 * scale + nz_gumbel(seed, pos, id1);
      }
    }
    float v = v0;
    int id = id0;
    if (better(v1, id1, v0, id0)) v = v1, id = id1;
#pragma unroll
    for (int o = 2; o >= 1; o >>= 1) {
      const float ov = __shfl_xor_sync(qmask, v, o);
      const int oid = __shfl_xor_sync(qmask, id, o);
      if (better(ov, oid, v, id)) v = ov, id = oid;
    }
    if (t == 0) s_red[lq][warp] = {v, id};
  };

  for (int w0 = 0; w0 < m; w0 += kMarkovWave) {
    const int wm = min(kMarkovWave, m - w0);
    const int wpad = (wm + 15) & ~15;
    const int total_u32 = wpad * (kMarkov / 2);
    for (int idx = tid; idx < total_u32; idx += 256) {
      const int lq = idx / (kMarkov / 2);
      const int k2 = idx % (kMarkov / 2);
      if (lq < wm) {
        const int q = q0 + w0 + lq;
        const int en = ent[q];
        const int tok = j == 0 ? ids[kIdsStride * en] : gcand[(j - 1) * kCandStride + q].id;
        const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov) + k2);
        reinterpret_cast<uint32_t*>(s_emb[lq])[k2] = v;
        if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + (size_t)(q * g_ndb + j) * kMarkov)[k2] = v;
      } else {
        reinterpret_cast<uint32_t*>(s_emb[lq])[k2] = 0u;
      }
    }
    if (nz && tid < wm) {
      const int en = ent[q0 + w0 + tid];
      const NoiseSamp sp = nz[en];
      if (sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel)) {
        s_nz_scale[tid] = ctd.inv[j] / sp.temperature;
        s_nz_seed[tid] = sp.seed;
        s_nz_pos[tid] = start[en] + 1 + j;
      } else {
        s_nz_scale[tid] = 0.f;
      }
    }
    __syncthreads();
    for (int lq0 = 0; lq0 < wm; lq0 += 16) {
      const int lqA = lq0 + groupID, lqB = lqA + 8;
      const int qA = q0 + w0 + lqA, qB = q0 + w0 + lqB;
      const int lrA = log_stride > 0 ? (qA * log_stride + (j - log_j0)) : (qA * g_ndb + j);
      const int lrB = log_stride > 0 ? (qB * log_stride + (j - log_j0)) : (qB * g_ndb + j);
      const float2 lgA = (lqA < wm) ? mk_ldg_f32x2_ef(logits + (size_t)lrA * kVocabRank + col0, pol_first)
                                    : make_float2(0.f, 0.f);
      const float2 lgB = (lqB < wm) ? mk_ldg_f32x2_ef(logits + (size_t)lrB * kVocabRank + col0, pol_first)
                                    : make_float2(0.f, 0.f);
      const uint32_t* eA = reinterpret_cast<const uint32_t*>(s_emb[lqA]);
      const uint32_t* eB = reinterpret_cast<const uint32_t*>(s_emb[lqB]);
      float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
      for (int ks = 0; ks < 16; ++ks) {
        const int k2 = ks * 8 + t;
        const uint32_t a0 = eA[k2];
        const uint32_t a1 = eB[k2];
        const uint32_t a2 = eA[k2 + 4];
        const uint32_t a3 = eB[k2 + 4];
        const uint32_t b0 = wf2[2 * ks];
        const uint32_t b1 = wf2[2 * ks + 1];
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
      if (lqA < wm) finish_entry(lqA, qA, lgA, d0, d1);
      if (lqB < wm) finish_entry(lqB, qB, lgB, d2, d3);
    }
    __syncthreads();
    if (tid < wm) {
      Cand b = s_red[tid][0];
#pragma unroll
      for (int i = 1; i < 8; ++i)
        if (better(s_red[tid][i].v, s_red[tid][i].id, b.v, b.id)) b = s_red[tid][i];
      cta[(q0 + w0 + tid) * kMarkovCtas + blockIdx.x] = b;
      if (do_cf) {
        CfStat cs = s_cf[tid][0];
#pragma unroll
        for (int i = 1; i < 8; ++i) cs = cf_merge(cs, s_cf[tid][i]);
        cf_cta[(q0 + w0 + tid) * kMarkovCtas + blockIdx.x] = cs;
      }
    }
    __syncthreads();
  }
  __threadfence();
  if (tid == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int lq = warp; lq < m; lq += 8) {
    const int q = q0 + lq;
    Cand b{-INFINITY, 1 << 30};
    CfStat cs{-INFINITY, -INFINITY, 0.f, 1 << 30};
    const Cand* cq = cta + q * kMarkovCtas;
    const CfStat* cfq = do_cf ? cf_cta + q * kMarkovCtas : nullptr;
    for (int i = lane; i < (int)gridDim.x; i += 32) {
      const float cv = __ldcg(&cq[i].v);
      const int ci = __ldcg(&cq[i].id);
      if (better(cv, ci, b.v, b.id)) b = {cv, ci};
      if (do_cf) {
        CfStat t;
        t.m1 = __ldcg(&cfq[i].m1);
        t.m2 = __ldcg(&cfq[i].m2);
        t.sum = __ldcg(&cfq[i].sum);
        t.id1 = __ldcg(&cfq[i].id1);
        cs = cf_merge(cs, t);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, b.v, o);
      const int oid = __shfl_xor_sync(0xffffffffu, b.id, o);
      if (better(ov, oid, b.v, b.id)) b = {ov, oid};
      if (do_cf) {
        CfStat ocs;
        ocs.m1 = __shfl_xor_sync(0xffffffffu, cs.m1, o);
        ocs.m2 = __shfl_xor_sync(0xffffffffu, cs.m2, o);
        ocs.sum = __shfl_xor_sync(0xffffffffu, cs.sum, o);
        ocs.id1 = __shfl_xor_sync(0xffffffffu, cs.id1, o);
        cs = cf_merge(cs, ocs);
      }
    }
    if (lane == 0) {
      cand[j * kCandStride + q] = b;
      if (do_cf) {
        float* dst = cf_rec + (q * cf_nd + j) * 4;
        dst[0] = cs.m1, dst[1] = cs.m2, dst[2] = cs.sum, dst[3] = 0.f;
      }
    }
  }
  __syncthreads();
  if (tid == 0) *counter = 0;
}

// The confidence head: conf[j] = [x_j, e_j] . w in fp32 (x_j the head's input before its norm, e_j the Markov
// embedding of ids[j]); survival[j] = prod_{k <= j} sigmoid(conf[k]) at conf + 8; ids[1..5] = the drafts. A warp
// per row. BATCH (draft_batch): a block per entry, block q over rows kDraft q .. of hx and emb, column q of the
// candidates [j][4], into entry ent[q]'s ids (ids + 8 ent[q]) and conf (conf + 16 ent[q]).
template <bool BATCH>
__global__ void __launch_bounds__(32 * kDraft) conf_kernel(const uint16_t* hx, const uint16_t* emb,
                                                           const uint16_t* w, const Cand* gcand, int* ids,
                                                           float* conf, const int* ent, const NoiseSamp* nz, float ca,
                                                           float cb) {
  __shared__ float c[kDraft];
  pdl_trigger();
  pdl_wait();
  const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int q = BATCH ? blockIdx.x : 0, jr = BATCH ? q * g_ndb + j : j, cs = BATCH ? kCandStride : 1;
  const int nd = BATCH ? g_ndb : g_nd1;
  const int en = BATCH ? ent[q] : 0;
  if constexpr (BATCH) {
    const int e = ent[q];
    ids += kIdsStride * e;
    conf += kConfStride * e;
  }
  float acc = 0.f;
  auto dot8 = [&](const uint16_t* a, const uint16_t* b) {
    const uint4 x = *reinterpret_cast<const uint4*>(a), y = *reinterpret_cast<const uint4*>(b);
    const uint32_t xs[4] = {x.x, x.y, x.z, x.w}, ys[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc = fmaf(bf2f(xs[i] & 0xFFFF), bf2f(ys[i] & 0xFFFF), acc);
      acc = fmaf(bf2f(xs[i] >> 16), bf2f(ys[i] >> 16), acc);
    }
  };
  for (int k = lane * 8; k < kDim; k += 256) dot8(hx + (size_t)jr * kDim + k, w + k);
  dot8(emb + jr * kMarkov + lane * 8, w + kDim + lane * 8);
  acc = attn::warp_sum(acc);
  if (lane == 0) {
    c[j] = acc;
    conf[j] = acc;
    ids[1 + j] = gcand[j * cs + q].id;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float p = 1.f;
    // couple (DSGB10_GCOUPLE_CFB): a coupled entry's survival from A c + B (conf[] keeps the head's logit)
    bool cpl = false;
    if (nz) {
      const NoiseSamp sp = nz[en];
      cpl = sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel);
    }
    for (int i = 0; i < nd; ++i) {
      float lg = cpl ? __fmaf_rn(ca, c[i], cb) : c[i];
      if (i >= g_ctail_j0) lg = __fmaf_rn(g_ctail_a, lg, g_ctail_b);
      p *= 1.f / (1.f + expf(-lg));
      conf[(kConfStride / 2) + i] = p;
    }
    for (int i = nd; i < kDraft; ++i) conf[(kConfStride / 2) + i] = 0.f;
  }
}

template <bool BATCH>
__global__ void __launch_bounds__(32 * kDraft) conf_kernel_top2(const uint16_t* hx, const uint16_t* emb,
                                                                const uint16_t* w, const Cand2* gcand,
                                                                const Cand2* graw4, int* ids, float* conf,
                                                                const int* ent, const NoiseSamp* nz, float ca, float cb,
                                                                const int* start, const NoiseSamp* t2_nz, Top2Cfg t2) {
  __shared__ float c[kDraft];
  pdl_trigger();
  pdl_wait();
  const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int q = BATCH ? blockIdx.x : 0, jr = BATCH ? q * g_ndb + j : j, cs = BATCH ? kCandStride : 1;
  const int nd = BATCH ? g_ndb : g_nd1;
  const int en = BATCH ? ent[q] : 0;
  if constexpr (BATCH) {
    const int e = ent[q];
    ids += kIdsStride * e;
    conf += kConfStride * e;
  }
  float acc = 0.f;
  auto dot8 = [&](const uint16_t* a, const uint16_t* b) {
    const uint4 x = *reinterpret_cast<const uint4*>(a), y = *reinterpret_cast<const uint4*>(b);
    const uint32_t xs[4] = {x.x, x.y, x.z, x.w}, ys[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc = fmaf(bf2f(xs[i] & 0xFFFF), bf2f(ys[i] & 0xFFFF), acc);
      acc = fmaf(bf2f(xs[i] >> 16), bf2f(ys[i] >> 16), acc);
    }
  };
  for (int k = lane * 8; k < kDim; k += 256) dot8(hx + (size_t)jr * kDim + k, w + k);
  dot8(emb + jr * kMarkov + lane * 8, w + kDim + lane * 8);
  acc = attn::warp_sum(acc);
  if (lane == 0) {
    c[j] = acc;
    conf[j] = acc;
    const int idx_j = j * cs + q;
    ids[1 + j] = pick_top8(graw4 ? graw4 + idx_j * kRanks : nullptr, gcand[idx_j], t2_nz, en,
                           start ? start[en] + 1 + j : 0, t2);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float p = 1.f;
    bool cpl = false;
    if (nz) {
      const NoiseSamp sp = nz[en];
      cpl = sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel);
    }
    for (int i = 0; i < nd; ++i) {
      float lg = cpl ? __fmaf_rn(ca, c[i], cb) : c[i];
      if (i >= g_ctail_j0) lg = __fmaf_rn(g_ctail_a, lg, g_ctail_b);
      p *= 1.f / (1.f + expf(-lg));
      conf[(kConfStride / 2) + i] = p;
    }
    for (int i = nd; i < kDraft; ++i) conf[(kConfStride / 2) + i] = 0.f;
  }
}

// ---- EXPERIMENT, bench only: the probe (Draft::probe; docs/engine.md, "Draft trees") ------------------------

// a rank's record per depth, in words: its top kProbeK (value, id), its max and sum of exp(v - max), path[j]'s
// logit and whether the rank's slice holds path[j]
constexpr int kProbeRec = 2 * kProbeK + 4;
constexpr int kProbeBytes = kDraft * kProbeRec * 4;

__device__ __forceinline__ void warp_best(float& v, int& id) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oid = __shfl_xor_sync(0xffffffffu, id, o);
    if (better(ov, oid, v, id)) v = ov, id = oid;
  }
}
// the block's best (value, id) by better(), in every thread; sv, si: 32 entries of shared memory
__device__ void block_best(float& v, int& id, float* sv, int* si) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  warp_best(v, id);
  __syncthreads();
  if (lane == 0) sv[warp] = v, si[warp] = id;
  __syncthreads();
  v = lane < nw ? sv[lane] : -INFINITY;
  id = lane < nw ? si[lane] : (1 << 30);
  warp_best(v, id);
}
// the block's sum, in every thread
__device__ float block_sum(float v, float* sv) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  v = attn::warp_sum(v);
  __syncthreads();
  if (lane == 0) sv[warp] = v;
  __syncthreads();
  return attn::warp_sum(lane < nw ? sv[lane] : 0.f);
}

// The Markov chain's tokens along the path: the anchor's token, then path[0 .. 3] (a missing one: any id; the
// depths after it have no path token).
__global__ void probe_prep_kernel(const int* ids, const int* path, int* forced) {
  pdl_trigger();
  pdl_wait();
  const int j = threadIdx.x;
  if (j < kDraft) forced[j] = j == 0 ? ids[0] : max(path[j - 1], 0);
}

// This rank's record of depth j = blockIdx.x from its biased logits dl[j]: the top kProbeK in kProbeK passes,
// each taking the best below the one before (better() is a strict order).
__global__ void __launch_bounds__(1024) probe_topk_kernel(const float* dl, const int* path, int vbase, float* rec) {
  __shared__ float sv[32];
  __shared__ int si[32];
  pdl_trigger();
  pdl_wait();
  const int j = blockIdx.x;
  const float* x = dl + (size_t)j * kVocabRank;
  float* out = rec + j * kProbeRec;
  float m = -INFINITY;
  int unused = 0;
  for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) m = fmaxf(m, x[i]);
  block_best(m, unused, sv, si);
  float s = 0.f;
  for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) s += expf(x[i] - m);
  s = block_sum(s, sv);
  float pv = INFINITY;
  int pi = -1;
  for (int k = 0; k < kProbeK; ++k) {
    float bv = -INFINITY;
    int bi = (1 << 30);
    for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) {
      const float v = x[i];
      const int id = vbase + i;
      if (better(pv, pi, v, id) && better(v, id, bv, bi)) bv = v, bi = id;
    }
    block_best(bv, bi, sv, si);
    if (threadIdx.x == 0) out[2 * k] = bv, out[2 * k + 1] = __int_as_float(bi);
    pv = bv, pi = bi;
  }
  if (threadIdx.x == 0) {
    const int t = path[j];
    const bool mine = t >= vbase && t < vbase + kVocabRank;
    out[2 * kProbeK] = m;
    out[2 * kProbeK + 1] = s;
    out[2 * kProbeK + 2] = mine ? x[t - vbase] : -INFINITY;
    out[2 * kProbeK + 3] = __int_as_float(mine ? 1 : 0);
  }
}

// Every rank's records (gathered in rank order) -> ProbeOut, a thread per depth: the top kProbeK of the ranks'
// candidates, the log-sum-exp over the ranks in rank order, path[j]'s probability and rank.
__global__ void probe_merge_kernel(const float* grec, const int* path, const float* conf, ProbeOut* out) {
  pdl_trigger();
  pdl_wait();
  const int j = threadIdx.x;
  if (j >= g_nd1) return;
  auto rec = [&](int r) { return grec + (r * kDraft + j) * kProbeRec; };
  float m = -INFINITY;
  for (int r = 0; r < kRanks; ++r) m = fmaxf(m, rec(r)[2 * kProbeK]);
  float s = 0.f;
  for (int r = 0; r < kRanks; ++r) s += rec(r)[2 * kProbeK + 1] * expf(rec(r)[2 * kProbeK] - m);
  const float lse = m + logf(s);
  float pv = INFINITY;
  int pi = -1;
  for (int k = 0; k < kProbeK; ++k) {
    float bv = -INFINITY;
    int bi = (1 << 30);
    for (int r = 0; r < kRanks; ++r)
      for (int c = 0; c < kProbeK; ++c) {
        const float v = rec(r)[2 * c];
        const int id = __float_as_int(rec(r)[2 * c + 1]);
        if (better(pv, pi, v, id) && better(v, id, bv, bi)) bv = v, bi = id;
      }
    out->id[j][k] = bi, out->p[j][k] = expf(bv - lse);
    pv = bv, pi = bi;
  }
  const int t = path[j];
  int rank = -1;
  float pp = 0.f;
  if (t >= 0) {
    rank = kProbeK;
    for (int k = kProbeK - 1; k >= 0; --k)
      if (out->id[j][k] == t) rank = k;
    for (int r = 0; r < kRanks; ++r)
      if (__float_as_int(rec(r)[2 * kProbeK + 3])) pp = expf(rec(r)[2 * kProbeK + 2] - lse);
  }
  out->rank[j] = rank, out->p_path[j] = pp, out->conf[j] = conf[j], out->lse[j] = lse;
}

// ---- stack4: the confidence MLP (Draft::enable_cf) -----------------------------------------------------------
// Warp-parallel, STACK:0 confidence MLP (15 -> 64 -> 5) in fixed deterministic fp32 FMA order: identical bits on every rank.
// Per-depth (max, second, sum_exp) records are fused directly into markov_kernel (eliminates cf_scan_kernel).
__global__ void __launch_bounds__(32) cf_mlp_kernel(const float* grec, const float* w, float* conf, int dbg,
                                                    float* rawout, float tail_a, float tail_b, const NoiseSamp* nz,
                                                    float ca, float cb) {
  __shared__ float s_raw[kCfIn], s_x[kCfIn], s_c[kDraft], s_h[kCfHid], s_out[kCfD];
  pdl_trigger();
  pdl_wait();
  const int lane = threadIdx.x;
  const int nd = g_nd1;
  const float *mu = w, *sd = mu + kCfIn, *w1 = sd + kCfIn, *b1 = w1 + kCfHid * kCfIn, *w2 = b1 + kCfHid,
              *b2 = w2 + kCfD * kCfHid, *a = b2 + kCfD;
  if (lane < nd) s_c[lane] = conf[lane];
  if (lane < kCfD) {
    const int j = lane;
    auto rec = [&](int r) { return grec + (r * nd + j) * 4; };
    float M = -INFINITY;
    for (int r = 0; r < kRanks; ++r) M = fmaxf(M, rec(r)[0]);
    float S2 = -INFINITY, s = 0.f;
    bool skipped = false;
    for (int r = 0; r < kRanks; ++r) {
      const float av = rec(r)[0];
      if (av == M && !skipped) skipped = true;
      else S2 = fmaxf(S2, av);
      S2 = fmaxf(S2, rec(r)[1]);
      s = __fmaf_rn(rec(r)[2], expf(av - M), s);
    }
    s_raw[j] = s_c[j];
    s_raw[kCfD + j] = M - S2;
    s_raw[2 * kCfD + j] = -logf(fmaxf(s, 1.f));
  }
  __syncwarp();
  if (lane < kCfIn) {
    const float rv = s_raw[lane];
    rawout[lane] = rv;
    s_x[lane] = __fdiv_rn(__fsub_rn(rv, mu[lane]), sd[lane]);
  }
  __syncwarp();
  for (int k = lane; k < kCfHid; k += 32) {
    float h = b1[k];
    const float* wk = w1 + k * kCfIn;
#pragma unroll
    for (int i = 0; i < kCfIn; ++i) h = __fmaf_rn(wk[i], s_x[i], h);
    s_h[k] = fmaxf(h, 0.f);
  }
  __syncwarp();
  if (lane < kCfD) {
    const int j = lane;
    float o = b2[j];
    const float* wj = w2 + j * kCfHid;
    for (int k = 0; k < kCfHid; ++k) o = __fmaf_rn(wj[k], s_h[k], o);
    s_out[j] = o;
  }
  __syncwarp();
  if (lane == 0) {
    bool cpl = false;
    if (nz) {
      const NoiseSamp sp = nz[0];
      cpl = sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel);
    }
    float p = 1.f;
    for (int j = 0; j < kCfD; ++j) {
      float lg = __fmaf_rn(a[j], s_c[j], s_out[j]);
      if (cpl) lg = __fmaf_rn(ca, lg, cb);
      p *= 1.f / (1.f + expf(-lg));
      if (dbg == 0) conf[j] = lg, conf[(kConfStride / 2) + j] = p;
      else conf[(kConfStride / 2) + j] = s_raw[dbg * kCfD + j];
    }
    // blk7: the drafts past the MLP's depths: the shipped confidence logit, scaled (DSGB10_CF_TAIL=A,B: A c + B)
    for (int j = kCfD; j < nd; ++j) {
      float lg = __fmaf_rn(tail_a, s_c[j], tail_b);
      if (cpl) lg = __fmaf_rn(ca, lg, cb);
      p *= 1.f / (1.f + expf(-lg));
      if (dbg == 0) conf[j] = lg, conf[(kConfStride / 2) + j] = p;
      else conf[(kConfStride / 2) + j] = 0.f;
    }
    for (int j = nd; j < kDraft; ++j) conf[(kConfStride / 2) + j] = 0.f;
  }
}

// ---- STAND-IN collectives -----------------------------------------------------------------------------------

struct GatherArgs {
  GatherSeg s[kMaxGatherSegs];
  int n;
};
// all-gather: this rank's rows into every rank's slot (4-byte words)
__global__ void standin_gather_kernel(GatherArgs a) {
  pdl_trigger();
  pdl_wait();
  for (int i = 0; i < a.n; ++i) {
    const GatherSeg& g = a.s[i];
    const int words = (int)(g.width / 4), per_row = words * kRanks;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < g.rows * per_row; t += gridDim.x * blockDim.x) {
      const int r = t / per_row, q = t % per_row / words, k = t % words;
      reinterpret_cast<uint32_t*>(static_cast<char*>(g.dst) + r * g.dst_ld + q * g.width)[k] =
          reinterpret_cast<const uint32_t*>(static_cast<const char*>(g.src) + r * g.src_ld)[k];
    }
  }
}
// all-reduce: this rank's partial as the sum
__global__ void standin_reduce_kernel(const void* src, bool f32, uint16_t* dst, int n) {
  pdl_trigger();
  pdl_wait();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    dst[i] = f32 ? f2bf(static_cast<const float*>(src)[i]) : static_cast<const uint16_t*>(src)[i];
}
// argmax: this rank's candidate as the winner
__global__ void standin_argmax_kernel(const Cand* src, Cand* dst) {
  pdl_trigger();
  pdl_wait();
  if (threadIdx.x == 0) *dst = *src;
}
__global__ void standin_argmax_rows_kernel(const Cand* src, Cand* dst, int n) {
  pdl_trigger();
  pdl_wait();
  for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
__global__ void standin_argmax2_rows_kernel(const Cand2* src, Cand2* dst, Cand2* raw4, int n) {
  pdl_trigger();
  pdl_wait();
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    dst[i] = src[i];
    if (raw4) {
      raw4[i * kRanks + 0] = src[i];
      for (int k = 1; k < kRanks; ++k) raw4[i * kRanks + k] = Cand2{-INFINITY, -INFINITY, 1 << 30, 1 << 30};
    }
  }
}

class StandinComm final : public Comm {
 public:
  void all_gather(const GatherSeg* segs, int n, cudaStream_t s) override {
    if (n < 1 || n > kMaxGatherSegs) die("standin all_gather: %d segments", n);
    GatherArgs a{};
    for (int i = 0; i < n; ++i) {
      a.s[i] = segs[i];
      if (segs[i].width % 4) die("standin all_gather: width %zu", segs[i].width);
    }
    a.n = n;
    launch(standin_gather_kernel, dim3(8), dim3(256), 0, s, true, a);
  }
  void all_reduce(const void* src, bool f32, uint16_t* dst, size_t n, cudaStream_t s) override {
    launch(standin_reduce_kernel, dim3(20), dim3(256), 0, s, true, src, f32, dst, (int)n);
  }
  void argmax(const Cand* src, Cand* dst, cudaStream_t s) override {
    launch(standin_argmax_kernel, dim3(1), dim3(32), 0, s, true, src, dst);
  }
  void argmax_rows(const Cand* src, Cand* dst, int n, cudaStream_t s) override {
    launch(standin_argmax_rows_kernel, dim3(1), dim3(256), 0, s, true, src, dst, n);
  }
  void argmax2_rows(const Cand2* src, Cand2* dst, int n, cudaStream_t s, Cand2* raw4 = nullptr) override {
    launch(standin_argmax2_rows_kernel, dim3(1), dim3(256), 0, s, true, src, dst, raw4, n);
  }
};

// ---- weights --------------------------------------------------------------------------------------------------

struct Finder {
  std::initializer_list<const dsw::WeightFile*> files;
  const void* get(const std::string& name, uint64_t bytes) const {
    for (const dsw::WeightFile* f : files) {
      const dsw::DeviceTensor* t = f->find(name);
      if (!t || !t->data) continue;
      if (t->bytes != bytes) die("dspark: %s has %llu bytes, expected %llu", name.c_str(), (unsigned long long)t->bytes,
                                 (unsigned long long)bytes);
      return t->data;
    }
    die("dspark: no loaded tensor %s", name.c_str());
  }
  const uint8_t* u8(const std::string& n, uint64_t b) const { return static_cast<const uint8_t*>(get(n, b)); }
  const uint16_t* u16(const std::string& n, uint64_t elems) const {
    return static_cast<const uint16_t*>(get(n, elems * 2));
  }
  const float* f32(const std::string& n, uint64_t elems) const { return static_cast<const float*>(get(n, elems * 4)); }
};

}  // namespace

Weights weights_from(std::initializer_list<const dsw::WeightFile*> files) {
  const Finder f{files};
  Weights w{};
  for (int i = 0; i < kBlocks; ++i) {
    const std::string p = "mtp." + std::to_string(i) + ".";
    const std::string a = p + "attn.", e = p + "ffn.experts.", sh = p + "ffn.shared_experts.";
    BlockW& b = w.b[i];
    b.wq_a = f.u8(a + "wq_a.weight", 320ull * kDim), b.wq_a_s = f.u8(a + "wq_a.scale", 10 * 160);
    b.wkv = f.u8(a + "wkv.weight", 128ull * kDim), b.wkv_s = f.u8(a + "wkv.scale", 4 * 160);
    b.wq_b = f.u8(a + "wq_b.weight", 8192ull * kQLora), b.wq_b_s = f.u8(a + "wq_b.scale", 256 * 40);
    b.wo_a = f.u8(a + "wo_a.weight", 2048ull * 4096), b.wo_a_s = f.u8(a + "wo_a.scale", 64 * 128);
    b.wo_b = f.u8(a + "wo_b.weight", 5120ull * 2048), b.wo_b_s = f.u8(a + "wo_b.scale", 160 * 64);
    b.q_norm = f.u16(a + "q_norm.weight", kQLora), b.kv_norm = f.u16(a + "kv_norm.weight", 512);
    b.attn_norm = f.u16(p + "attn_norm.weight", kDim), b.ffn_norm = f.u16(p + "ffn_norm.weight", kDim);
    b.sink = f.f32(a + "attn_sink", 16);
    b.attn_fn = f.f32(p + "hc_attn_fn", 24 * kDim), b.attn_base = f.f32(p + "hc_attn_base", 24);
    b.attn_scale = f.f32(p + "hc_attn_scale", 3);
    b.ffn_fn = f.f32(p + "hc_ffn_fn", 24 * kDim), b.ffn_base = f.f32(p + "hc_ffn_base", 24);
    b.ffn_scale = f.f32(p + "hc_ffn_scale", 3);
    b.gate = f.u8(p + "ffn.gate.weight", 32ull * kDim * 2), b.gate_bias = f.f32(p + "ffn.gate.bias", kExperts);
    const uint64_t up = 128ull * 576 * 2560, up_s = 128ull * 576 * 160, dn = 128ull * 5120 * 288,
                   dn_s = 128ull * 5120 * 18;
    b.moe = {f.u8(e + "w1.weight", up),           f.u8(e + "w1.scale", up_s),         f.u8(e + "w3.weight", up),
             f.u8(e + "w3.scale", up_s),          f.u8(e + "w2.weight", dn),          f.u8(e + "w2.scale", dn_s),
             f.u8(sh + "w1.weight", 576ull * kDim), f.u8(sh + "w1.scale", 18 * 160), f.u8(sh + "w3.weight", 576ull * kDim),
             f.u8(sh + "w3.scale", 18 * 160),     f.u8(sh + "w2.weight", 576ull * kDim), f.u8(sh + "w2.scale", 160 * 18)};
  }
  w.main_proj = f.u8("mtp.0.main_proj.weight", 1280ull * kMainK);
  w.main_proj_s = f.u8("mtp.0.main_proj.scale", 40 * 480);
  w.main_norm = f.u16("mtp.0.main_norm.weight", kDim);
  w.norm = f.u16("mtp.2.norm.weight", kDim);
  w.embed = f.u16("embed.weight", (uint64_t)kVocab * kDim);
  w.head = f.u8("head.weight", (uint64_t)kVocabRank * kDim * 2);
  w.markov_embed = f.u16("mtp.2.markov_head.embed.weight", (uint64_t)kVocab * kMarkov);
  w.markov_head = f.u8("mtp.2.markov_head.head.weight", (uint64_t)kVocabRank * kMarkov * 2);
  w.conf = f.u16("mtp.2.confidence_head.proj.weight", kDim + kMarkov);
  return w;
}

int draft_rows() {
  static const int v = nd_env("DSGB10_DRAFT_MAX");
  return v;
}
int draft_rows_batch() {
  static const int v = nd_env("DSGB10_DRAFT_MAXB");
  return v;
}

void main_hidden(const uint16_t* x, int rows, int slot, uint16_t* mh, bool pdl, cudaStream_t s) {
  if (rows < 1 || rows > kMaxHidden || slot < 0 || slot > 2) die("dspark::main_hidden: rows %d slot %d", rows, slot);
  launch(main_hidden_kernel, dim3(kDim / 256, rows), dim3(256), 0, s, pdl, x, slot, mh);
}

namespace {
// head_fp8: a warp per 32x32 block, lane = column; bf16 L2 tiles [N/8][2K/64][8][64 B] in, e4m3 L1 tiles
// [N/8][K/64][8][64 B] and ue8m0 [N/32][K/32] out
__global__ void __launch_bounds__(256) head_fp8_kernel(const uint8_t* head, uint8_t* q, uint8_t* s) {
  constexpr int N = kVocabRank, K = kDim;
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane;
  float v[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 + (k % 32) * 2;
    v[i] = bf2f(*reinterpret_cast<const uint16_t*>(head + off));
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float sc = attn::fp8_block_scale(attn::warp_max(amax));
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    q[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64] = attn::fp8_code(v[i], sc);
  }
  if (lane == 0) s[blk] = attn::f_to_ue8m0(sc);
}
}  // namespace

void head_fp8(const uint8_t* head, uint8_t* q, uint8_t* s, cudaStream_t st) {
  launch(head_fp8_kernel, dim3(kVocabRank / 32 * (kDim / 32) / 8), dim3(256), 0, st, false, head, q, s);
}

namespace {
// head_fp8_kernel's walk (a warp per 32x32 block, lane = column) over the head and its finished FP8 copy
__global__ void __launch_bounds__(256) head_fp8_bound_kernel(const uint8_t* head, const uint8_t* q, const uint8_t* s,
                                                             double* acc) {
  constexpr int N = kVocabRank, K = kDim;
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane;
  const float sc = attn::ue8m0_to_f(s[blk]);
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 + (k % 32) * 2;
    const float v = bf2f(*reinterpret_cast<const uint16_t*>(head + off));
    const float w8 = __fmul_rn(attn::e4m3_to_f(q[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64]), sc);
    const float d = __fsub_rn(v, w8);
    const float d2 = attn::warp_sum(__fmul_rn(d, d)), v2 = attn::warp_sum(__fmul_rn(v, v)), q2 = attn::warp_sum(__fmul_rn(w8, w8));
    if (lane == 0) {
      atomicAdd(acc + 3 * (size_t)n, (double)d2);
      atomicAdd(acc + 3 * (size_t)n + 1, (double)v2);
      atomicAdd(acc + 3 * (size_t)n + 2, (double)q2);
    }
  }
}
}  // namespace

void head_fp8_bound(const uint8_t* head, const uint8_t* q, const uint8_t* s, double* acc, cudaStream_t st) {
  launch(head_fp8_bound_kernel, dim3(kVocabRank / 32 * (kDim / 32) / 8), dim3(256), 0, st, false, head, q, s, acc);
}

namespace {
// head_fp4: a warp per 32x32 block of the FP8 copy, lane = column, row i's 32 values one group (sim_fp4's
// walk): each value's simulated r (e2m1 under the group's g, halved into e4m3 under the block's scale doubled,
// read back), then the least power-of-two scale from g up (at most 8g) under which every r of the group is an
// e2m1 value; the codes and scales in dsk::gemv_fp4w_f32's layouts. cnt[0]: groups without one; cnt[1]: groups
// whose scale moved up from g; cnt[2]: groups whose scale is above 2 (gemv_fp4w_f32 takes ue8m0 bytes up to 128).
__global__ void __launch_bounds__(256) head_fp4_kernel(const uint8_t* q8, const uint8_t* s8, uint8_t* q4, uint8_t* s4,
                                                       unsigned* cnt) {
  constexpr int N = kVocabRank, K = kDim;
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane, kk = k % 128;
  const int e8 = s8[blk];
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const float v = attn::e4m3_to_f(q8[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64]);
    const float g = attn::fp4_e8m0_scale(attn::warp_max(fabsf(v)));
    const float q = __fmul_rn(attn::e2m1_to_f(attn::fp4_code(v, g)), g);
    const float r = __fmul_rn(attn::e4m3_to_f(attn::f_to_e4m3(__fmul_rn(q, 0.5f))), 2.0f);
    float gs = g;
    uint32_t c = attn::fp4_code(r, gs);
    int up = 0;
    while (!__all_sync(0xffffffffu, __fmul_rn(attn::e2m1_to_f(c), gs) == r) && up < 3)
      gs = __fmul_rn(gs, 2.0f), c = attn::fp4_code(r, gs), ++up;
    const bool ok = __all_sync(0xffffffffu, __fmul_rn(attn::e2m1_to_f(c), gs) == r);
    const bool zero = __all_sync(0xffffffffu, r == 0.0f);  // any scale holds them: the block's own
    const int e4 = zero ? e8 : e8 + (int)(__float_as_uint(gs) >> 23) - 127;
    const uint32_t c1 = __shfl_down_sync(0xffffffffu, c, 1);
    const size_t tile = (size_t)(n / 8) * (K / 128) + k / 128;
    if (!(lane & 1)) q4[tile * 512 + (n % 8) * 64 + (kk % 64) / 16 * 16 + kk / 64 * 8 + (kk % 16) / 2] = (uint8_t)(c | c1 << 4);
    if (lane == 0) {
      s4[tile * 32 + (n % 8) * 4 + kk / 32] = (uint8_t)e4;
      if (!(ok || zero)) atomicAdd(cnt, 1u);
      else if (e4 < 0 || e4 > 128) atomicAdd(cnt + 2, 1u);
      if (up && !zero) atomicAdd(cnt + 1, 1u);
    }
  }
}

// markov_fp8: a warp per 32x32 block, lane = column, sim_fp8_l2's values, into markov_kernel<true>'s order
__global__ void __launch_bounds__(256) markov_fp8_kernel(const uint8_t* mh, uint8_t* q, uint8_t* s) {
  constexpr int N = kVocabRank, K = kMarkov;
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, kc = blk % (K / 32), k = kc * 32 + lane;
  float v[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    v[i] = bf2f(*reinterpret_cast<const uint16_t*>(mh + ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 +
                                                   (k % 32) * 2));
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float sc = attn::fp8_block_scale(attn::warp_max(amax));
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    q[(size_t)(n / 8) * 2048 + (kc / 2) * 512 + ((n % 8) * 4 + lane / 8) * 16 + (kc % 2) * 8 + lane % 8] =
        attn::fp8_code(v[i], sc);
  }
  if (lane == 0) s[blk] = attn::f_to_ue8m0(sc);
}
}  // namespace

long head_fp4(const uint8_t* head8, const uint8_t* head8_s, uint8_t* q, uint8_t* s, cudaStream_t st) {
  unsigned* cnt;
  CUDA_CHECK(cudaMalloc(&cnt, 12));
  CUDA_CHECK(cudaMemsetAsync(cnt, 0, 12, st));
  launch(head_fp4_kernel, dim3(kVocabRank / 32 * (kDim / 32) / 8), dim3(256), 0, st, false, head8, head8_s, q, s, cnt);
  unsigned h[3];
  CUDA_CHECK(cudaMemcpyAsync(h, cnt, 12, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(cnt));
  if (h[0] || h[2])
    die("dspark::head_fp4: %u groups without an MXFP4 scale for their simulated values, %u under a scale above 2",
        h[0], h[2]);
  return h[1];
}

void markov_fp8(const uint8_t* markov_head, uint8_t* q, uint8_t* s, cudaStream_t st) {
  launch(markov_fp8_kernel, dim3(kVocabRank / 32 * (kMarkov / 32) / 8), dim3(256), 0, st, false, markov_head, q, s);
}

// ---- EXPERIMENT, measurement only: the draft pass study's rounded weights ---------------------------------------

namespace {
// a warp per 32x32 block, lane = column; row i's 32 values are one group
__global__ void __launch_bounds__(256) sim_fp4_kernel(uint8_t* w, uint8_t* s, int N, int K, bool l1) {
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane;
#pragma unroll 4
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = l1 ? ((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64 : (size_t)n * K + k;
    const float v = attn::e4m3_to_f(w[off]);  // in units of the block's scale
    const float g = attn::fp4_e8m0_scale(attn::warp_max(fabsf(v)));
    const float q = __fmul_rn(attn::e2m1_to_f(attn::fp4_code(v, g)), g);
    w[off] = attn::f_to_e4m3(__fmul_rn(q, 0.5f));
  }
  if (lane == 0) s[blk] = (uint8_t)(s[blk] + 1);
}

// DDTree optional 1-call depth-2 child prep: writes forced[1] = depth-0 runner-up token for markov_kernel(j=1).
__global__ void ddtree_alt_prep_kernel(const int* ids, const Cand2* gcand2, int* forced) {
  pdl_trigger();
  pdl_wait();
  const int main_d0 = ids[1];
  int alt = (gcand2[0].id1 == main_d0) ? gcand2[0].id2 : gcand2[0].id1;
  if (alt < 0 || alt >= kVocab) alt = main_d0;
  forced[0] = ids[0];
  forced[1] = alt;
}

__global__ void __launch_bounds__(256) sim_fp8_l2_kernel(uint8_t* w, int N, int K) {
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane;
  float v[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    v[i] = bf2f(*reinterpret_cast<const uint16_t*>(w + ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 +
                                                   (k % 32) * 2));
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float sc = attn::fp8_block_scale(attn::warp_max(amax));
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const float r = __fmul_rn(attn::e4m3_to_f(attn::fp8_code(v[i], sc)), sc);  // exact in bf16
    *reinterpret_cast<uint16_t*>(w + ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 + (k % 32) * 2) =
        attn::f2bf(r);
  }
}
}  // namespace

void sim_fp4(uint8_t* w, uint8_t* s, int N, int K, bool l1, cudaStream_t st) {
  if (N % 32 || K % (l1 ? 64 : 32)) die("dspark::sim_fp4: %d x %d", N, K);
  launch(sim_fp4_kernel, dim3((N / 32 * (K / 32) + 7) / 8), dim3(256), 0, st, false, w, s, N, K, l1);
}

void sim_fp8_l2(uint8_t* w, int N, int K, cudaStream_t st) {
  if (N % 32 || K % 32) die("dspark::sim_fp8_l2: %d x %d", N, K);
  launch(sim_fp8_l2_kernel, dim3((N / 32 * (K / 32) + 7) / 8), dim3(256), 0, st, false, w, N, K);
}

Comm* standin_comm() {
  static StandinComm c;
  return &c;
}

// ---- Draft -----------------------------------------------------------------------------------------------------

struct Draft::Buf {
  void* arena = nullptr;
  // accept
  uint8_t *hq, *hs;
  int* start;
  uint16_t *mp_r, *mp, *main_x, *mkv_r, *mkv, *chain_mh;
  attn::Window ring[kBlocks];
  // draft
  int *pos, *lo, *hi;
  uint16_t *xa, *xb;
  float *chunks_r, *chunks, *pre, *post, *comb;
  uint16_t *y, *qa_r, *kvp_r, *qa, *kvp, *qb, *o, *part, *sub, *hx, *hxn, *emb;
  uint8_t *xq, *xs, *qq, *qs, *oq, *os;
  float *so, *sml, *lg_r, *lg, *wts, *ymoe, *logits, *dl;
  int* idx;
  void* moe_ws;
  Cand *cta, *cand, *gcand;
  Cand2 *cta2, *cand2, *gcand2, *graw4;
  int* ddtree_forced;
  uint16_t* ddtree_emb;
  Cand *ddtree_cand, *ddtree_gcand;
  CfStat* cf_cta;
  unsigned* counter;
  int* ids;
  float* conf;
  // EXPERIMENT: the probe's, in their own arena (enable_probe)
  void* probe_arena = nullptr;
  int *pr_forced, *pr_ids;
  float *pr_dl, *pr_conf, *pr_rec, *pr_grec;
  uint16_t* pr_emb;
  Cand* pr_cand;
  ProbeOut* pr_out;
  // B3 phase 2a: a batch pass's buffers (enable_batch), draft()'s at kBatchRows rows, in their own arena; per
  // entry its anchor and results (bstart, bids [8], bconf [16]); the Markov chain's candidates [kDraft][4]
  void* batch_arena = nullptr;
  int *bstart, *bids;
  float* bconf;
  int *bpos, *blo, *bhi, *bslot;
  uint16_t *bxa, *bxb;
  float *bchunks_r, *bchunks, *bpre, *bpost, *bcomb;
  uint16_t *by, *bqa_r, *bkvp_r, *bqa, *bkvp, *bqb, *bo, *bpart, *bsub, *bhx, *bhxn, *bemb;
  uint8_t *bxq, *bxs, *bqq, *bqs, *boq, *bos;
  float *bso, *bsml, *blg_r, *blg, *bwts, *bymoe, *blogits, *bdl;
  int* bidx;
  void* bmoe_ws;
  void* bpws;  // wide64: moe_prefill's workspace (the wide pass)
  Cand *bcta, *bcand, *bgcand;
  Cand2 *bcta2, *bcand2, *bgcand2, *bgraw4;
  unsigned* bcounter;
  // accept_batch buffers (up to 16 compacted accepted positions across sessions)
  uint8_t *ahq, *ahs, *amx_q, *amx_s;
  uint16_t *amp_r, *amp, *amx, *amkv_r, *amkv, *bchain_mh;
};

Draft::Draft(const Weights& w, int rank, Comm* comm, const float2* table, int slots)
    : w_(w), rank_(rank), comm_(comm), table_(table), slots_(slots), b_(new Buf) {
  if (rank < 0 || rank >= kRanks || !comm || !table || slots < 1) die("dspark::Draft: rank %d, %d slots", rank, slots);
  Buf& b = *b_;
  // one arena, carved in two passes: sizes, then pointers
  size_t off = 0;
  char* base = nullptr;
  auto take = [&](auto*& p, size_t bytes) {
    off = (off + 255) / 256 * 256;
    p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base ? base + off : nullptr);
    off += bytes;
  };
  constexpr size_t R = kDraft, A = kMaxAcc;
  for (int pass = 0; pass < 2; ++pass) {
    off = 0;
    take(b.hq, A * kMainK), take(b.hs, A * kMainK / 32), take(b.start, 4);
    take(b.mp_r, A * 1280 * 2), take(b.mp, A * kDim * 2), take(b.main_x, A * kDim * 2);
    take(b.mkv_r, kBlocks * A * 128 * 2), take(b.mkv, kBlocks * A * 512 * 2), take(b.chain_mh, A * kMainK * 2);
    for (attn::Window& r : b.ring) take(r.kv, slots_ * attn::kRing * 512), take(r.sc, slots_ * attn::kRing * 16);
    take(b.pos, R * 4), take(b.lo, R * 4), take(b.hi, R * 4);
    take(b.xa, kStreamBytes), take(b.xb, kStreamBytes);
    take(b.chunks_r, kChunkBytes), take(b.chunks, kChunkBytes * kRanks);
    take(b.pre, R * 4 * 4), take(b.post, R * 4 * 4), take(b.comb, R * 16 * 4);
    take(b.y, R * kDim * 2), take(b.xq, R * kDim), take(b.xs, R * kDim / 32);
    take(b.qa_r, R * 320 * 2), take(b.kvp_r, R * 128 * 2), take(b.qa, R * kQLora * 2), take(b.kvp, R * 512 * 2);
    take(b.qq, R * kQLora), take(b.qs, R * kQLora / 32), take(b.qb, R * 8192 * 2);
    take(b.so, R * kSplits * 16 * 512 * 4), take(b.sml, R * kSplits * 16 * 2 * 4), take(b.o, R * 8192 * 2);
    take(b.oq, R * 2048), take(b.os, R * 2048 / 32), take(b.part, R * kDim * 2), take(b.sub, R * kDim * 2);
    take(b.lg_r, R * 32 * 4), take(b.lg, R * kExperts * 4), take(b.idx, R * kTopKPad * 4), take(b.wts, R * kTopKPad * 4);
    take(b.ymoe, R * kDim * 4), take(b.moe_ws, dsk::moe_workspace_bytes());
    take(b.hx, R * kDim * 2), take(b.hxn, R * kDim * 2), take(b.logits, R * kVocabRank * 4), take(b.dl, R * kVocabRank * 4);
    take(b.emb, R * kMarkov * 2), take(b.cta, kMarkovCtas * sizeof(Cand)), take(b.cand, kIdsStride * sizeof(Cand));
    take(b.gcand, kIdsStride * sizeof(Cand)), take(b.cta2, kMarkovCtas * sizeof(Cand2)), take(b.cand2, kIdsStride * sizeof(Cand2));
    take(b.gcand2, kIdsStride * sizeof(Cand2)), take(b.graw4, kIdsStride * kRanks * sizeof(Cand2));
    take(b.ddtree_forced, kIdsStride * 4), take(b.ddtree_emb, R * kMarkov * 2);
    take(b.ddtree_cand, 4 * sizeof(Cand)), take(b.ddtree_gcand, 4 * sizeof(Cand));
    take(b.counter, 4), take(b.cf_cta, kMarkovCtas * sizeof(CfStat)), take(b.ids, kIdsStride * 4), take(b.conf, kConfStride * 4);
    if (pass == 0) {
      CUDA_CHECK(cudaMalloc(&b.arena, off));
      CUDA_CHECK(cudaMemset(b.arena, 0, off));
      base = static_cast<char*>(b.arena);
    }
  }
  ids_ = b.ids;
  conf_ = b.conf;
  {  // blk7: the block rows into device memory, read back (every rank the same environment)
    int* o;
    int got[2] = {-1, -1};
    const ConfTailCfg ct = conf_tail_cfg();
    CUDA_CHECK(cudaMalloc(&o, 8));
    nd_set_kernel<<<1, 1>>>(draft_rows(), draft_rows_batch(), ct.a, ct.b, ct.j0);
    nd_get_kernel<<<1, 1>>>(o);
    CUDA_CHECK(cudaMemcpy(got, o, 8, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(o));
    if (got[0] != draft_rows() || got[1] != draft_rows_batch()) die("dspark::Draft: block rows %d %d on the device", got[0], got[1]);
    if (rank == 0)
      std::fprintf(stderr, "dspark: block rows %d (one session, DSGB10_DRAFT_MAX), %d (batch passes, DSGB10_DRAFT_MAXB; %d entries a narrow pass)\n",
                   got[0], got[1], batch_ents());
  }
  if (const char* v = getenv("DSPARK_VROWS")) {  // EXPERIMENT, bench only
    vrows_ = atoi(v);
    if (vrows_ < 64 || vrows_ > kVocabRank || vrows_ % 64) die("DSPARK_VROWS=%s", v);
  }
}

Draft::~Draft() {
  cudaFree(b_->arena);
  cudaFree(b_->probe_arena);
  cudaFree(b_->batch_arena);
  delete b_;
}

const float* Draft::logits() const { return b_->dl; }
attn::Window Draft::window(int b) const { return win(b, nullptr); }

void Draft::use_slot(int s) {
  if (s < 0 || s >= slots_) die("dspark::Draft: slot %d of %d", s, slots_);
  cur_ = s;
}

attn::Window Draft::win(int b, const int* slot) const {
  constexpr size_t kv = attn::kRing * 512, sc = attn::kRing * 16;
  attn::Window w = b_->ring[b];  // slot 0's
  if (slot && slots_ > 1) {
    w.slot = slot, w.kv_stride = kv, w.sc_stride = sc;
  } else {
    w.kv += cur_ * kv, w.sc += cur_ * sc;
  }
  return w;
}

namespace {
// tests: a Taps pointer gets a copy out, an Inject pointer is copied in (null: nothing, so no graph node)
void tap(void* dst, const void* src, size_t bytes, cudaStream_t s) {
  if (dst) CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s));
}
void copy_in(void* dst, const void* src, size_t bytes, cudaStream_t s) {
  if (src) CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s));
}
void tap_mix(float* dst, const float* pre, const float* post, const float* comb, cudaStream_t s) {
  if (!dst) return;
  CUDA_CHECK(cudaMemcpy2DAsync(dst, 24 * 4, pre, 16, 16, kDraft, cudaMemcpyDeviceToDevice, s));
  CUDA_CHECK(cudaMemcpy2DAsync(dst + 4, 24 * 4, post, 16, 16, kDraft, cudaMemcpyDeviceToDevice, s));
  CUDA_CHECK(cudaMemcpy2DAsync(dst + 8, 24 * 4, comb, 64, 64, kDraft, cudaMemcpyDeviceToDevice, s));
}

bool wide_draft_fp4_on() {
  static const bool on = !getenv("DSGB10_WIDE_DRAFT_FP4") || atoi(getenv("DSGB10_WIDE_DRAFT_FP4")) != 0;
  return on;
}

bool head4_wide_gemm_on() {
  static const bool on = !getenv("DSGB10_HEAD4_WIDE_GEMM") || atoi(getenv("DSGB10_HEAD4_WIDE_GEMM")) != 0;
  return on;
}

bool wide_draft_prep_on() {
  static const bool on = !getenv("DSGB10_WIDE_DRAFT_PREP") || atoi(getenv("DSGB10_WIDE_DRAFT_PREP")) != 0;
  return on;
}

// Exact nibble-to-BF16 widener matching dsk::gemv_fp4w_f32 (gemv_fp4.cu).
__device__ __forceinline__ void dspark_widen16_fp4(uint32_t lo, uint32_t hi, uint32_t s, uint32_t (&o)[8]) {
  const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s + 126u) << 7)));
  const uint32_t v[2] = {lo, hi};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t w4 = v[h] >> 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t y = __byte_perm(v[h], w4, (4 + j) << 12 | (4 + j) << 8 | j << 4 | j);
      uint32_t b = ((y << 12) & 0x80008000u) | ((y << 6) & 0x01C001C0u);
      __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&b), f);
      o[4 * h + j] = *reinterpret_cast<uint32_t*>(&r);
    }
  }
}

// Single-pass wide MXFP4-weight x BF16-act -> FP32 Tensor Core GEMM for DSpark head4 (R > 32, e.g. S=8 R=56, S=16 R=112).
// Streams the 87.9 MB head4 tensor ONCE into double-buffered SMEM per 64/128-row M-tile instead of 2..4x gemv_fp4w_f32 passes.
template <int WM, int WN, int MT>
__global__ void __launch_bounds__(32 * WM * WN, 2)
    k_gemm_fp4w_f32_wide(const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ W,
                         const uint8_t* __restrict__ S, int N, int K, float* __restrict__ yf) {
  constexpr int kThreads = 32 * WM * WN;
  constexpr int kNT = WN * MT;
  __shared__ uint4 sW[2][kNT][32];
  __shared__ uint32_t sS[2][kNT][8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wi_m = warp / WN, wi_n = warp % WN;
  const int n_cta = (int)blockIdx.x * (WN * 8 * MT);
  const int m_base = (int)blockIdx.y * (WM * 32) + wi_m * 32;
  const int r0 = m_base + g, r1 = m_base + g + 8, r2 = m_base + g + 16, r3 = m_base + g + 24;
  const bool live0 = r0 < M, live1 = r1 < M, live2 = r2 < M, live3 = r3 < M;

  const __nv_bfloat16* xrow0 = x + (size_t)(live0 ? r0 : 0) * K + 16 * t;
  const __nv_bfloat16* xrow1 = x + (size_t)(live1 ? r1 : 0) * K + 16 * t;
  const __nv_bfloat16* xrow2 = x + (size_t)(live2 ? r2 : 0) * K + 16 * t;
  const __nv_bfloat16* xrow3 = x + (size_t)(live3 ? r3 : 0) * K + 16 * t;
  const int sh = 8 * (t >> 1);
  const int J = K / 128;

  float c0[MT][4], c1[MT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    c0[i][0] = c0[i][1] = c0[i][2] = c0[i][3] = 0.f;
    c1[i][0] = c1[i][1] = c1[i][2] = c1[i][3] = 0.f;
  }

  auto issue_load = [&](int stg, int j) {
    for (int idx = tid; idx < kNT * 32; idx += kThreads) {
      const int nt = idx >> 5, l = idx & 31;
      const size_t n8 = (size_t)((n_cta >> 3) + nt);
      dsk::cp_async16(&sW[stg][nt][l], W + (n8 * (size_t)J + j) * 512 + 16 * l);
    }
    for (int idx = tid; idx < kNT * 8; idx += kThreads) {
      const int nt = idx >> 3, gg = idx & 7;
      const size_t n8 = (size_t)((n_cta >> 3) + nt);
      dsk::cp_async4(&sS[stg][nt][gg], S + (n8 * (size_t)J + j) * 32 + 4 * gg);
    }
    dsk::cp_async_commit();
  };

  pdl_trigger();
  issue_load(0, 0);
  if (J > 1) issue_load(1, 1);
  pdl_wait();

  for (int j = 0; j < J; ++j) {
    const int stg = j & 1;
    if (j + 1 < J)
      dsk::cp_async_wait<1>();
    else
      dsk::cp_async_wait<0>();
    __syncthreads();

    uint4 w_reg[MT];
    uint32_t s_reg[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      w_reg[i] = sW[stg][wi_n * MT + i][lane];
      s_reg[i] = sS[stg][wi_n * MT + i][g];
    }

#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int k0 = (2 * j + h) * 64;
      uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0, b0 = a0, b1 = a0;
      uint4 d0 = a0, d1 = a0, e0 = a0, e1 = a0;
      if (live0) a0 = __ldg(reinterpret_cast<const uint4*>(xrow0 + k0)), a1 = __ldg(reinterpret_cast<const uint4*>(xrow0 + k0 + 8));
      if (live1) b0 = __ldg(reinterpret_cast<const uint4*>(xrow1 + k0)), b1 = __ldg(reinterpret_cast<const uint4*>(xrow1 + k0 + 8));
      if (live2) d0 = __ldg(reinterpret_cast<const uint4*>(xrow2 + k0)), d1 = __ldg(reinterpret_cast<const uint4*>(xrow2 + k0 + 8));
      if (live3) e0 = __ldg(reinterpret_cast<const uint4*>(xrow3 + k0)), e1 = __ldg(reinterpret_cast<const uint4*>(xrow3 + k0 + 8));
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        uint32_t wv[8];
        dspark_widen16_fp4(h ? w_reg[i].z : w_reg[i].x, h ? w_reg[i].w : w_reg[i].y,
                           (s_reg[i] >> (sh + 16 * h)) & 0xFFu, wv);
        dsk::mma_bf16(c0[i], a0.x, b0.x, a0.y, b0.y, wv[0], wv[1]);
        dsk::mma_bf16(c0[i], a0.z, b0.z, a0.w, b0.w, wv[2], wv[3]);
        dsk::mma_bf16(c0[i], a1.x, b1.x, a1.y, b1.y, wv[4], wv[5]);
        dsk::mma_bf16(c0[i], a1.z, b1.z, a1.w, b1.w, wv[6], wv[7]);
        dsk::mma_bf16(c1[i], d0.x, e0.x, d0.y, e0.y, wv[0], wv[1]);
        dsk::mma_bf16(c1[i], d0.z, e0.z, d0.w, e0.w, wv[2], wv[3]);
        dsk::mma_bf16(c1[i], d1.x, e1.x, d1.y, e1.y, wv[4], wv[5]);
        dsk::mma_bf16(c1[i], d1.z, e1.z, d1.w, e1.w, wv[6], wv[7]);
      }
    }

    if (j + 2 < J) {
      __syncthreads();
      issue_load(stg, j + 2);
    }
  }

#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int col = n_cta + wi_n * 8 * MT + 8 * i + 2 * t;
    if (live0) *reinterpret_cast<float2*>(yf + (size_t)r0 * N + col) = make_float2(c0[i][0], c0[i][1]);
    if (live1) *reinterpret_cast<float2*>(yf + (size_t)r1 * N + col) = make_float2(c0[i][2], c0[i][3]);
    if (live2) *reinterpret_cast<float2*>(yf + (size_t)r2 * N + col) = make_float2(c1[i][0], c1[i][1]);
    if (live3) *reinterpret_cast<float2*>(yf + (size_t)r3 * N + col) = make_float2(c1[i][2], c1[i][3]);
  }
}

void gemm_fp4w_f32_wide(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* yf,
                        cudaStream_t st) {
  if (M < 1 || N % 64 != 0 || K % 128 != 0) die("gemm_fp4w_f32_wide: M=%d N=%d K=%d", M, N, K);
  if (M <= 64) {
    launch(k_gemm_fp4w_f32_wide<2, 4, 2>, dim3(N / 64, 1), dim3(256), 0, st, true, x, M, W, S, N, K, yf);
  } else {
    launch(k_gemm_fp4w_f32_wide<4, 2, 2>, dim3(N / 32, (M + 127) / 128), dim3(256), 0, st, true, x, M, W, S, N, K, yf);
  }
}

// Single-pass wide hardware block-scaled FP8-act x L3-MXFP4-weight -> BF16 Tensor Core GEMM (sm_121a mma_e4m3_e2m1)
// for DSpark wide drafter (wq_b_fp4, wo_b_fp4, wq_a_fp4, wkv_fp4) and 64/128-row accept_batch (main_proj_fp4).
template <int WM, int WN>
__global__ void __launch_bounds__(32 * WM * WN, (32 * WM * WN <= 128) ? 4 : 2)
    k_gemm_fp8x4_bf16_wide(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int M,
                           const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4, int N, int K,
                           __nv_bfloat16* __restrict__ y) {
  constexpr int kThreads = 32 * WM * WN;
  __shared__ uint4 sW[2][2 * WN][32];
  __shared__ uint32_t sS[2][2 * WN][8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, odd = lane & 1;
  const int wi_m = warp / WN, wi_n = warp % WN;
  const int n_cta = (int)blockIdx.x * (WN * 16);
  const int m_base = (int)blockIdx.y * (WM * 32) + wi_m * 32;

  const int r_a0 = m_base + g, r_a1 = m_base + g + 8;
  const int r_b0 = m_base + 16 + g, r_b1 = m_base + 16 + g + 8;
  const int r_sa0 = m_base + g + 8 * odd, r_sa1 = m_base + 16 + g + 8 * odd;
  const bool live_a0 = r_a0 < M, live_a1 = r_a1 < M;
  const bool live_b0 = r_b0 < M, live_b1 = r_b1 < M;
  const bool slive0 = r_sa0 < M, slive1 = r_sa1 < M;

  const int KB = K >> 5, P = K >> 6;
  const int S_stages = (P + 1) >> 1;

  const uint8_t* arow0 = xq + (size_t)(live_a0 ? r_a0 : 0) * K + 8 * t;
  const uint8_t* arow1 = xq + (size_t)(live_a1 ? r_a1 : 0) * K + 8 * t;
  const uint8_t* brow0 = xq + (size_t)(live_b0 ? r_b0 : 0) * K + 8 * t;
  const uint8_t* brow1 = xq + (size_t)(live_b1 ? r_b1 : 0) * K + 8 * t;
  const uint8_t* srow0 = xs + (size_t)(slive0 ? r_sa0 : 0) * KB;
  const uint8_t* srow1 = xs + (size_t)(slive1 ? r_sa1 : 0) * KB;

  float c0[2][4], c1[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    c0[h][0] = c0[h][1] = c0[h][2] = c0[h][3] = 0.f;
    c1[h][0] = c1[h][1] = c1[h][2] = c1[h][3] = 0.f;
  }

  auto issue_load = [&](int stg, int st_idx) {
    const int p_base = 2 * st_idx;
    for (int idx = tid; idx < 2 * WN * 32; idx += kThreads) {
      const int slot = idx >> 5, l = idx & 31;
      const int u = slot / WN, wn_i = slot % WN;
      const int pp = p_base + u;
      if (pp < P) {
        const size_t n16 = (size_t)((n_cta >> 4) + wn_i);
        dsk::cp_async16(&sW[stg][slot][l], W4 + (n16 * (size_t)P + pp) * 512 + 16 * l);
      }
    }
    for (int idx = tid; idx < 2 * WN * 8; idx += kThreads) {
      const int slot = idx >> 3, gg = idx & 7;
      const int u = slot / WN, wn_i = slot % WN;
      const int pp = p_base + u;
      if (pp < P) {
        const size_t n16 = (size_t)((n_cta >> 4) + wn_i);
        dsk::cp_async4(&sS[stg][slot][gg], S4 + (n16 * (size_t)P + pp) * 32 + 4 * gg);
      }
    }
    dsk::cp_async_commit();
  };

  pdl_trigger();
  issue_load(0, 0);
  if (S_stages > 1) issue_load(1, 1);
  pdl_wait();

  for (int st_idx = 0; st_idx < S_stages; ++st_idx) {
    const int stg = st_idx & 1;
    if (st_idx + 1 < S_stages)
      dsk::cp_async_wait<1>();
    else
      dsk::cp_async_wait<0>();
    __syncthreads();

    const int p_base = 2 * st_idx;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int pp = p_base + u;
      if (pp >= P) break;
      const uint4 w = sW[stg][u * WN + wi_n][lane];
      const uint32_t sc = sS[stg][u * WN + wi_n][g];
      const uint32_t wx0 = dsk::e2m1x4_expand(w.x & 0xFFFFu), wx1 = dsk::e2m1x4_expand_hi(w.x);
      const uint32_t wy0 = dsk::e2m1x4_expand(w.y & 0xFFFFu), wy1 = dsk::e2m1x4_expand_hi(w.y);
      const uint32_t wz0 = dsk::e2m1x4_expand(w.z & 0xFFFFu), wz1 = dsk::e2m1x4_expand_hi(w.z);
      const uint32_t ww0 = dsk::e2m1x4_expand(w.w & 0xFFFFu), ww1 = dsk::e2m1x4_expand_hi(w.w);
      const uint32_t sb0 = sc & 0xFFu, sb1 = (sc >> 8) & 0xFFu, sb2 = (sc >> 16) & 0xFFu, sb3 = sc >> 24;

      uint2 a0[2], a1[2], b0[2], b1[2];
      uint32_t sfa0[2], sfa1[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int koff = (2 * pp + h) * 32;
        a0[h] = live_a0 ? __ldg(reinterpret_cast<const uint2*>(arow0 + koff)) : make_uint2(0, 0);
        a1[h] = live_a1 ? __ldg(reinterpret_cast<const uint2*>(arow1 + koff)) : make_uint2(0, 0);
        b0[h] = live_b0 ? __ldg(reinterpret_cast<const uint2*>(brow0 + koff)) : make_uint2(0, 0);
        b1[h] = live_b1 ? __ldg(reinterpret_cast<const uint2*>(brow1 + koff)) : make_uint2(0, 0);
        sfa0[h] = slive0 ? (uint32_t)__ldg(srow0 + 2 * pp + h) : 127u;
        sfa1[h] = slive1 ? (uint32_t)__ldg(srow1 + 2 * pp + h) : 127u;
      }

      dsk::mma_e4m3_e2m1(c0[0], a0[0].x, a1[0].x, a0[0].y, a1[0].y, wx0, wx1, sfa0[0], sb0);
      dsk::mma_e4m3_e2m1(c0[0], a0[1].x, a1[1].x, a0[1].y, a1[1].y, wy0, wy1, sfa0[1], sb1);
      dsk::mma_e4m3_e2m1(c0[1], a0[0].x, a1[0].x, a0[0].y, a1[0].y, wz0, wz1, sfa0[0], sb2);
      dsk::mma_e4m3_e2m1(c0[1], a0[1].x, a1[1].x, a0[1].y, a1[1].y, ww0, ww1, sfa0[1], sb3);

      dsk::mma_e4m3_e2m1(c1[0], b0[0].x, b1[0].x, b0[0].y, b1[0].y, wx0, wx1, sfa1[0], sb0);
      dsk::mma_e4m3_e2m1(c1[0], b0[1].x, b1[1].x, b0[1].y, b1[1].y, wy0, wy1, sfa1[1], sb1);
      dsk::mma_e4m3_e2m1(c1[1], b0[0].x, b1[0].x, b0[0].y, b1[0].y, wz0, wz1, sfa1[0], sb2);
      dsk::mma_e4m3_e2m1(c1[1], b0[1].x, b1[1].x, b0[1].y, b1[1].y, ww0, ww1, sfa1[1], sb3);
    }

    if (st_idx + 2 < S_stages) {
      __syncthreads();
      issue_load(stg, st_idx + 2);
    }
  }

#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int col = n_cta + wi_n * 16 + 8 * h + 2 * t;
    if (live_a0) *reinterpret_cast<uint32_t*>(y + (size_t)r_a0 * N + col) = dsk::pack_bf16x2(c0[h][0], c0[h][1]);
    if (live_a1) *reinterpret_cast<uint32_t*>(y + (size_t)r_a1 * N + col) = dsk::pack_bf16x2(c0[h][2], c0[h][3]);
    if (live_b0) *reinterpret_cast<uint32_t*>(y + (size_t)r_b0 * N + col) = dsk::pack_bf16x2(c1[h][0], c1[h][1]);
    if (live_b1) *reinterpret_cast<uint32_t*>(y + (size_t)r_b1 * N + col) = dsk::pack_bf16x2(c1[h][2], c1[h][3]);
  }
}

void gemm_fp8x4_bf16_wide(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W4, const uint8_t* S4, int N,
                          int K, __nv_bfloat16* y, cudaStream_t st) {
  if (M < 1 || N % 32 != 0 || K % 64 != 0) die("gemm_fp8x4_bf16_wide: M=%d N=%d K=%d", M, N, K);
  if (M <= 64) {
    launch(k_gemm_fp8x4_bf16_wide<2, 2>, dim3(N / 32, 1), dim3(128), 0, st, true, xq, xs, M, W4, S4, N, K, y);
  } else {
    launch(k_gemm_fp8x4_bf16_wide<4, 2>, dim3(N / 32, (M + 127) / 128), dim3(256), 0, st, true, xq, xs, M, W4, S4, N,
           K, y);
  }
}
}  // namespace

void Draft::accept(const uint16_t* mh, const int* count, const int* pos0, cudaStream_t s, const int* slot,
                   const int* row0, int* start_out) {
  Buf& b = *b_;
  dsk::GemvCfg c8{1, 1, 16}, c8k{1, 1, 8};
  c8.tiled = c8k.tiled = true;
  tap(taps.main_hidden, mh, (size_t)kMaxAcc * kMainK * 2, s);
  launch(accept_prep_kernel, dim3(kMainK / 256, kMaxAcc), dim3(256), 0, s, true, mh, count, pos0, row0, b.hq, b.hs,
         start_out ? start_out : b.start);
  if (w_.main_proj_fp4)
    dsk::gemv_fp8x4_bf16(b.hq, b.hs, kMaxAcc, w_.main_proj_fp4, w_.main_proj_fp4_s, kDim / kRanks, kMainK, bf(b.mp_r),
                         dsk::GemvCfg{1, 1, 16}, s);
  else
    dsk::gemv_fp8(b.hq, b.hs, kMaxAcc, w_.main_proj, w_.main_proj_s, kDim / kRanks, kMainK, bf(b.mp_r), c8, s);
  const GatherSeg g{b.mp_r, 1280 * 2, b.mp, kDim * 2, 1280 * 2, kMaxAcc};
  comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of main_proj's outputs
  dsk::Fp8Seg seg[kBlocks];
  GatherSeg gk[kBlocks];
  attn::KvSets sets;
  sets.n = kBlocks;
  for (int i = 0; i < kBlocks; ++i) {
    uint16_t *part = b.mkv_r + (size_t)i * kMaxAcc * 128, *full = b.mkv + (size_t)i * kMaxAcc * 512;
    seg[i] = {w_.b[i].wkv, w_.b[i].wkv_s, bf(part), 128};
    gk[i] = {part, 128 * 2, full, 512 * 2, 128 * 2, kMaxAcc};
    sets.s[i] = {full, w_.b[i].kv_norm, win(i, slot)};
  }
  dsk::gemv_fp8_norm(bf(b.mp), bf(w_.main_norm), kEps, kMaxAcc, seg, kBlocks, kDim, c8k, s, bf(b.main_x));
  tap(taps.main_x, b.main_x, (size_t)kMaxAcc * kDim * 2, s);
  comm_->all_gather(gk, kBlocks, s);  // COLLECTIVE: all-gather of the 3 blocks' wkv(main_x)
  attn::kv_write_sets(sets, kMaxAcc, count, pos0, table_, true, s);
}

void Draft::accept_batch(const uint16_t* mh, const int* src_rows, const int* pos, const int* slot, const int* count,
                         int max_rows, cudaStream_t s) {
  Buf& b = *b_;
  if (!b.batch_arena) die("dspark::Draft: accept_batch() before enable_batch()");
  if (max_rows != 8 && max_rows != 16 && max_rows != 64 && max_rows != 128)
    die("dspark::Draft: accept_batch max_rows=%d (expected 8, 16, 64 or 128)", max_rows);
  dsk::GemvCfg c8{1, 1, 16}, c8k{1, 1, 8};
  c8.tiled = c8k.tiled = true;
  launch(accept_batch_prep_kernel, dim3(kMainK / 256, max_rows), dim3(256), 0, s, true, mh, src_rows, count, b.ahq,
         b.ahs);
  if (w_.main_proj_fp4 && max_rows <= 16) {
    dsk::gemv_fp8x4_bf16(b.ahq, b.ahs, max_rows, w_.main_proj_fp4, w_.main_proj_fp4_s, kDim / kRanks, kMainK,
                         bf(b.amp_r), dsk::GemvCfg{1, 1, 16}, s);
  } else if (w_.main_proj_fp4 && wide_draft_fp4_on()) {
    gemm_fp8x4_bf16_wide(b.ahq, b.ahs, max_rows, w_.main_proj_fp4, w_.main_proj_fp4_s, kDim / kRanks, kMainK,
                         bf(b.amp_r), s);
  } else if (max_rows <= 16) {
    dsk::gemv_fp8(b.ahq, b.ahs, max_rows, w_.main_proj, w_.main_proj_s, kDim / kRanks, kMainK, bf(b.amp_r), c8, s);
  } else {
    const dsk::Fp8Seg mp_seg{w_.main_proj, w_.main_proj_s, bf(b.amp_r), kDim / kRanks};
    dsk::gemm_fp8_p(b.ahq, b.ahs, max_rows, &mp_seg, 1, kMainK, s);
  }
  const GatherSeg g{b.amp_r, 1280 * 2, b.amp, kDim * 2, 1280 * 2, max_rows};
  comm_->all_gather(&g, 1, s);
  dsk::Fp8Seg seg[kBlocks];
  GatherSeg gk[kBlocks];
  attn::KvSets sets;
  sets.n = kBlocks;
  bool all_wkv4 = true;
  for (int i = 0; i < kBlocks; ++i) {
    uint16_t *part = b.amkv_r + (size_t)i * max_rows * 128, *full = b.amkv + (size_t)i * max_rows * 512;
    seg[i] = {w_.b[i].wkv, w_.b[i].wkv_s, bf(part), 128};
    gk[i] = {part, 128 * 2, full, 512 * 2, 128 * 2, max_rows};
    sets.s[i] = {full, w_.b[i].kv_norm, win(i, slot)};
    all_wkv4 = all_wkv4 && (w_.b[i].wkv_fp4 != nullptr);
  }
  if (all_wkv4 && max_rows > 16 && wide_draft_fp4_on()) {
    dsk::rmsnorm(bf(b.amp), bf(w_.main_norm), max_rows, kDim, kEps, bf(b.amx), b.amx_q, b.amx_s, s);
    for (int i = 0; i < kBlocks; ++i) {
      uint16_t* part = b.amkv_r + (size_t)i * max_rows * 128;
      gemm_fp8x4_bf16_wide(b.amx_q, b.amx_s, max_rows, w_.b[i].wkv_fp4, w_.b[i].wkv_fp4_s, 128, kDim, bf(part), s);
    }
  } else if (max_rows <= 8) {
    dsk::gemv_fp8_norm(bf(b.amp), bf(w_.main_norm), kEps, max_rows, seg, kBlocks, kDim, c8k, s, bf(b.amx));
  } else if (max_rows <= 16) {
    dsk::rmsnorm(bf(b.amp), bf(w_.main_norm), max_rows, kDim, kEps, bf(b.amx), b.amx_q, b.amx_s, s);
    dsk::gemv_fp8_multi(b.amx_q, b.amx_s, max_rows, seg, kBlocks, kDim, c8k, s);
  } else {
    dsk::rmsnorm(bf(b.amp), bf(w_.main_norm), max_rows, kDim, kEps, bf(b.amx), b.amx_q, b.amx_s, s);
    dsk::gemm_fp8_p(b.amx_q, b.amx_s, max_rows, seg, kBlocks, kDim, s);
  }
  comm_->all_gather(gk, kBlocks, s);
  attn::kv_write_sets(sets, max_rows, count, nullptr, table_, true, s, pos);
}

// mHC before a sublayer: this rank's projection chunks, gathered (or, with the whole projection, all 40 here),
// then the mixes, the pre-mix with the previous sublayer's pre (pre_in = pre: read, then overwritten with this
// sublayer's), the norm and act_quant -> y, xq, xs
void Draft::mix(const uint16_t* x, const float* fn, const float* fn_all, const float* scale, const float* base,
                const uint16_t* norm, cudaStream_t s) {
  Buf& b = *b_;
  const int nd = nd_cur_ ? nd_cur_ : draft_rows();
  const size_t chunk_bytes = (size_t)10 * nd * 25 * 4;  // this rank's 10 chunks of the rows
  if (fn_all) {
    attn::hc_project(x, nd, fn_all, 0, kHc * kDim, b.chunks, true, s, 0);
  } else {
    attn::hc_project(x, nd, fn, kDim * rank_, kDim * (rank_ + 1), b.chunks_r, true, s, kDim);
    const GatherSeg g{b.chunks_r, chunk_bytes, b.chunks, chunk_bytes, chunk_bytes, 1};
    comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of the hc projection chunks (40 in rank order)
  }
  attn::hc_mix(x, b.chunks, kHcChunks, nd, scale, base, norm, b.pre, b.post, b.comb, b.y, b.xq, b.xs, true, s,
               b.pre);
}

void Draft::draft(const int* token, cudaStream_t s, const int* slot, int rows) {
  Buf& b = *b_;
  if (rows && (rows < kDraftModel || rows > draft_rows())) die("dspark::Draft: draft() of %d rows", rows);
  const int nd = rows ? rows : draft_rows();
  nd_cur_ = nd;
  if (rows) nd_set1_kernel<<<1, 1, 0, s>>>(nd);  // this body's rows, before its kernels read them
  const size_t stream_bytes = (size_t)nd * kHc * kDim * 2;
  // wq_b and wo_b with two MMA tiles per warp: half the CTAs, each row's sums as with one (~10 us less per block)
  dsk::GemvCfg c8k{1, 1, 8}, cqb{2, 1, 8}, cob{2, 1, 16}, cw{1, 4, 4}, cg{1, 1, 8}, ch{2, 1, 16}, ch8{2, 1, 8};
  c8k.tiled = cqb.tiled = cob.tiled = true;
  static const bool use_compact3 = getenv("DSGB10_MOE_COMPACT3") && atoi(getenv("DSGB10_MOE_COMPACT3")) != 0;
  dsk::MoeCfg mc{};
  mc.down = 4;
  mc.compact3 = use_compact3;
  const size_t rows_bytes = (size_t)nd * kDim * 2;
  // the pass's prefetch sites (Comm::prefetch; nothing unless DSGB10_L2PF names "d:" budgets)
  auto pf_attn = [&](int site, const BlockW& w) {  // a block's attention weights, in the order it reads them
    const void* const p[4] = {w.wq_a, w.wkv, w.wq_b_fp4 ? w.wq_b_fp4 : w.wq_b, w.wo_a};
    const size_t n[4] = {(size_t)320 * kDim, (size_t)128 * kDim,
                         w.wq_b_fp4 ? (size_t)8192 * kQLora / 2 : (size_t)8192 * kQLora, (size_t)2048 * 4096};
    comm_->prefetch(site, p, n, 4, s);
  };
  const int bstep = bchain_step_cfg();
  const int bcmode = bchain_mode_cfg();
  const bool use_bchain = bstep >= kDraftModel && nd > bstep && !inject.ids && !inject.head_stream;
  if (use_bchain) {
    static const bool use_top8_bc = !getenv("DSGB10_TOP8") || atoi(getenv("DSGB10_TOP8")) != 0;
    const bool use_c2 = top2_cfg_.on || ddtree_on_;
    const Cand2* raw4_ptr = (top2_cfg_.on && use_top8_bc) ? b.graw4 : nullptr;
    dsk::GemvCfg c8_mp{1, 1, 16};
    c8_mp.tiled = true;
    for (int j0 = 0; j0 < nd;) {
      const int cur_bw = std::min(bstep, nd - j0);
      const bool has_next = (j0 + cur_bw < nd);
      nd_cur_ = cur_bw;
      if (j0 == 0) pf_attn(0, w_.b[0]);
      launch(draft_prep_bchain_kernel, dim3(cur_bw), dim3(kDim / 8), 0, s, true, j0, cur_bw, token,
             (const int*)b.start, (const Cand*)b.gcand, use_c2 ? (const Cand2*)b.gcand2 : (const Cand2*)nullptr,
             w_.embed, b.xa, b.pos, b.lo, b.hi, b.pre, ids_);
      for (int i = 0; i < kBlocks; ++i) {
        const BlockW& w = w_.b[i];
        mix(b.xa, w.attn_fn, w.attn_fn_all, w.attn_scale, w.attn_base, w.attn_norm, s);
        const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.qa_r), 320}, {w.wkv, w.wkv_s, bf(b.kvp_r), 128}};
        dsk::gemv_fp8_multi(b.xq, b.xs, cur_bw, seg, 2, kDim, c8k, s);
        const GatherSeg g[2] = {{b.qa_r, 320 * 2, b.qa, kQLora * 2, 320 * 2, cur_bw},
                                {b.kvp_r, 128 * 2, b.kvp, 512 * 2, 128 * 2, cur_bw}};
        comm_->all_gather(g, 2, s);
        attn::DecodePrep a;
        a.pos = b.pos, a.table = table_, a.qa = b.qa, a.q_norm = w.q_norm;
        a.qq = b.qq, a.qs = b.qs, a.kv_pre = b.kvp, a.kv_norm = w.kv_norm, a.win = win(i, slot);
        attn::decode_prep(a, cur_bw, true, s);
        if (w.wq_b_fp4)
          dsk::gemv_fp8x4_bf16(b.qq, b.qs, cur_bw, w.wq_b_fp4, w.wq_b_fp4_s, 8192, kQLora, bf(b.qb),
                               dsk::GemvCfg{1, 2, 4}, s);
        else
          dsk::gemv_fp8(b.qq, b.qs, cur_bw, w.wq_b, w.wq_b_s, 8192, kQLora, bf(b.qb), cqb, s);
        attn::sparse_attn(b.qb, b.pos, {b.lo, b.hi}, cur_bw, table_, win(i, slot), attn::Compressed{}, nullptr, 0,
                          w.sink, b.o, kSplits, {b.so, b.sml, kSplits}, s, true);
        dsk::gemv_woa(bf(b.o), cur_bw, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, cw, false, s, b.oq, b.os);
        if (w.wo_b_fp4)
          dsk::gemv_fp8x4_bf16(b.oq, b.os, cur_bw, w.wo_b_fp4, w.wo_b_fp4_s, kDim, 2048, bf(b.part),
                               dsk::GemvCfg{1, 1, 8}, s);
        else
          dsk::gemv_fp8(b.oq, b.os, cur_bw, w.wo_b, w.wo_b_s, kDim, 2048, bf(b.part), cob, s);
        if (!comm_->all_reduce_hc(b.part, false, cur_bw, b.xa, b.post, b.comb, b.xb, s)) {
          comm_->all_reduce(b.part, false, b.sub, (size_t)cur_bw * kDim, s);
          attn::hc_post(b.sub, b.xa, b.post, b.comb, cur_bw, b.xb, s, true);
        }
        mix(b.xb, w.ffn_fn, w.ffn_fn_all, w.ffn_scale, w.ffn_base, w.ffn_norm, s);
        if (w.gate_fp8) {
          dsk::gemv_fp8w_f32(bf(b.y), cur_bw, w.gate_fp8, w.gate_fp8_s, kExperts, kDim, b.lg, cg, s);
        } else if (w.gate_all) {
          dsk::gemv_bf16(bf(b.y), cur_bw, w.gate_all, kExperts, kDim, b.lg, nullptr, cg, false, s);
        } else {
          dsk::gemv_bf16(bf(b.y), cur_bw, w.gate, 32, kDim, b.lg_r, nullptr, cg, false, s);
          const GatherSeg gl{b.lg_r, 32 * 4, b.lg, kExperts * 4, 32 * 4, cur_bw};
          comm_->all_gather(&gl, 1, s);
        }
        launch(router3_kernel<false>, dim3(1), dim3(32 * cur_bw), 0, s, true, (const float*)b.lg, w.gate_bias, b.idx,
               b.wts, false);
        dsk::moe(b.xq, b.xs, cur_bw, b.idx, b.wts, w.moe, b.moe_ws, b.ymoe, mc, s);
        if (!comm_->all_reduce_hc(b.ymoe, true, cur_bw, b.xb, b.post, b.comb, b.xa, s)) {
          comm_->all_reduce(b.ymoe, true, b.sub, (size_t)cur_bw * kDim, s);
          attn::hc_post(b.sub, b.xb, b.post, b.comb, cur_bw, b.xa, s, true);
        }
        if (has_next) {
          if (bcmode == 1) main_hidden(b.xa, cur_bw, i, b.chain_mh, true, s);
          else if (bcmode == 3 && i >= 1) main_hidden(b.xa, cur_bw, i - 1, b.chain_mh, true, s);
        }
      }
      uint16_t* hx_blk = b.hx + (size_t)j0 * kDim;
      uint16_t* hxn_blk = b.hxn + (size_t)j0 * kDim;
      attn::hc_pre(b.xa, b.pre, cur_bw, w_.norm, hxn_blk, hx_blk, s, true);
      float* lo_new = b.logits + (size_t)j0 * kVocabRank;
      if (w_.head4) dsk::gemv_fp4w_f32(bf(hxn_blk), cur_bw, w_.head4, w_.head4_s, vrows_, kDim, lo_new, ch8, s);
      else if (w_.head8) dsk::gemv_fp8w_f32(bf(hxn_blk), cur_bw, w_.head8, w_.head8_s, vrows_, kDim, lo_new, ch8, s);
      else if (w_.head_coded) dsk::gemv_bf16x(bf(hxn_blk), cur_bw, w_.head_coded, kVocabRank, kDim, lo_new, nullptr, ch, s);
      else dsk::gemv_bf16(bf(hxn_blk), cur_bw, w_.head, kVocabRank, kDim, lo_new, nullptr, ch, false, s);
      if (use_c2) {
        for (int j = j0; j < j0 + cur_bw; ++j) {
          launch(w_.markov8 ? markov_top2_kernel<true, false> : markov_top2_kernel<false, false>, dim3(vrows_ / 64),
                 dim3(256), 0, s, true, j, (const int*)ids_, (const Cand2*)b.gcand2, raw4_ptr, (const int*)nullptr,
                 w_.markov_embed, w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.logits,
                 (float*)nullptr, (float*)nullptr, b.emb, b.cta2, b.cand2, b.counter, kVocabRank * rank_,
                 (const int*)nullptr, cpl_, (const int*)b.start, cpl_td_, top2_samp_, top2_cfg_,
                 (cf_w_ && j < kCfD) ? b.cf_cta : (CfStat*)nullptr,
                 (cf_w_ && j < kCfD) ? cf_rec_ : (float*)nullptr, 0, 0);
          comm_->argmax2(b.cand2 + j, b.gcand2 + j, s, (top2_cfg_.on && use_top8_bc) ? b.graw4 + j * kRanks : nullptr);
        }
      } else {
        for (int j = j0; j < j0 + cur_bw; ++j) {
          launch(w_.markov8 ? markov_kernel<true, false> : markov_kernel<false, false>, dim3(vrows_ / 64), dim3(256), 0, s,
                 true, j, (const int*)ids_, (const Cand*)b.gcand, (const int*)nullptr, w_.markov_embed,
                 w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.logits, (float*)nullptr,
                 (float*)nullptr, b.emb, b.cta, b.cand, b.counter, kVocabRank * rank_, (const int*)nullptr, cpl_,
                 (const int*)b.start, cpl_td_, (cf_w_ && j < kCfD) ? b.cf_cta : (CfStat*)nullptr,
                 (cf_w_ && j < kCfD) ? cf_rec_ : (float*)nullptr, 0, 0);
          comm_->argmax(b.cand + j, b.gcand + j, s);
        }
      }
      if (has_next) {
        if (bcmode == 2)
          launch(bchain_copy_hx_slot_kernel, dim3(1, cur_bw), dim3(kDim / 8), 0, s, true, (const uint16_t*)hx_blk, 7,
                 b.chain_mh);
        else if (bcmode == 3)
          launch(bchain_copy_hx_slot_kernel, dim3(1, cur_bw), dim3(kDim / 8), 0, s, true, (const uint16_t*)hx_blk, 4,
                 b.chain_mh);
        launch(bchain_quant_mh_kernel, dim3(kMainK / 256, cur_bw), dim3(256), 0, s, true, (const uint16_t*)b.chain_mh,
               b.hq, b.hs);
        if (w_.main_proj_fp4)
          dsk::gemv_fp8x4_bf16(b.hq, b.hs, cur_bw, w_.main_proj_fp4, w_.main_proj_fp4_s, kDim / kRanks, kMainK,
                               bf(b.mp_r), dsk::GemvCfg{1, 1, 16}, s);
        else
          dsk::gemv_fp8(b.hq, b.hs, cur_bw, w_.main_proj, w_.main_proj_s, kDim / kRanks, kMainK, bf(b.mp_r), c8_mp, s);
        const GatherSeg gmp{b.mp_r, 1280 * 2, b.mp, kDim * 2, 1280 * 2, cur_bw};
        comm_->all_gather(&gmp, 1, s);
        dsk::Fp8Seg seg_kv[kBlocks];
        GatherSeg gk[kBlocks];
        for (int i = 0; i < kBlocks; ++i) {
          uint16_t *part_kv = b.mkv_r + (size_t)i * cur_bw * 128, *full_kv = b.mkv + (size_t)i * cur_bw * 512;
          seg_kv[i] = {w_.b[i].wkv, w_.b[i].wkv_s, bf(part_kv), 128};
          gk[i] = {part_kv, 128 * 2, full_kv, 512 * 2, 128 * 2, cur_bw};
        }
        dsk::gemv_fp8_norm(bf(b.mp), bf(w_.main_norm), kEps, cur_bw, seg_kv, kBlocks, kDim, c8k, s, bf(b.main_x));
        comm_->all_gather(gk, kBlocks, s);
        for (int i = 0; i < kBlocks; ++i)
          attn::kv_write(b.mkv + (size_t)i * cur_bw * 512, w_.b[i].kv_norm, b.pos, table_, win(i, slot), nullptr,
                         cur_bw, s);
      }
      j0 += cur_bw;
    }
    nd_cur_ = nd;
    if (use_c2) {
      launch(conf_kernel_top2<false>, dim3(1), dim3(32 * nd), 0, s, true, (const uint16_t*)b.hx,
             (const uint16_t*)b.emb, w_.conf, (const Cand2*)b.gcand2, raw4_ptr, ids_, conf_, (const int*)nullptr,
             cpl_cfb_on_ ? (cpl_ ? cpl_ : top2_samp_) : nullptr, cpl_cfb_[0], cpl_cfb_[1], (const int*)b.start,
             top2_samp_, top2_cfg_);
      if (ddtree_d2child_ && nd >= 2) {
        launch(ddtree_alt_prep_kernel, dim3(1), dim3(1), 0, s, true, (const int*)ids_, (const Cand2*)b.gcand2,
               b.ddtree_forced);
        launch(w_.markov8 ? markov_kernel<true, false> : markov_kernel<false, false>, dim3(vrows_ / 64), dim3(256), 0, s,
               true, 1, (const int*)ids_, (const Cand*)nullptr, (const int*)b.ddtree_forced, w_.markov_embed,
               w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.logits, (float*)nullptr,
               (float*)nullptr, b.ddtree_emb, b.cta, b.ddtree_cand, b.counter, kVocabRank * rank_, (const int*)nullptr,
               cpl_, (const int*)b.start, cpl_td_, (CfStat*)nullptr, (float*)nullptr, 0, 0);
        comm_->argmax(b.ddtree_cand + 1, b.ddtree_gcand + 1, s);
      }
    } else {
      launch(conf_kernel<false>, dim3(1), dim3(32 * nd), 0, s, true, (const uint16_t*)b.hx, (const uint16_t*)b.emb,
             w_.conf, (const Cand*)b.gcand, ids_, conf_, (const int*)nullptr, cpl_cfb_on_ ? cpl_ : nullptr, cpl_cfb_[0],
             cpl_cfb_[1]);
    }
    if (cf_w_) {
      const GatherSeg g{cf_rec_, (size_t)nd * 16, cf_grec_, (size_t)nd * 16, (size_t)nd * 16, 1};
      comm_->all_gather(&g, 1, s);
      launch(cf_mlp_kernel, dim3(1), dim3(32), 0, s, true, (const float*)cf_grec_, (const float*)cf_w_, conf_, cf_dbg_,
             cf_raw_, cf_tail_[0], cf_tail_[1], cpl_cf_on_ ? (cpl_ ? cpl_ : top2_samp_) : nullptr, cpl_cf_[0],
             cpl_cf_[1]);
    }
    comm_->prefetch_join(s);
    return;
  }
  const int jstep = jacobi_step_cfg();
  const bool use_jacobi = jstep >= 5 && nd > jstep && !inject.ids && !inject.head_stream;
  if (use_jacobi) {
    static const bool use_top8_j = !getenv("DSGB10_TOP8") || atoi(getenv("DSGB10_TOP8")) != 0;
    const bool use_c2 = top2_cfg_.on || ddtree_on_;
    const Cand2* raw4_ptr = (top2_cfg_.on && use_top8_j) ? b.graw4 : nullptr;
    for (int j0 = 0; j0 < nd;) {
      const int step_w = (j0 == 0) ? jstep : (jstep + 1);
      const int j1 = (nd - j0 <= step_w + 1) ? nd : (j0 + step_w);
      const int cur_nd = j1, rem = j1 - j0;
      nd_cur_ = cur_nd;
      if (j0 == 0) pf_attn(0, w_.b[0]);
      launch(draft_prep_jacobi_kernel, dim3(cur_nd), dim3(kDim / 8), 0, s, true, j0, cur_nd, token,
             (const int*)b.start, (const Cand*)b.gcand, use_c2 ? (const Cand2*)b.gcand2 : (const Cand2*)nullptr,
             w_.embed, b.xa, b.pos, b.lo, b.hi, b.pre, ids_);
      for (int i = 0; i < kBlocks; ++i) {
        const BlockW& w = w_.b[i];
        mix(b.xa, w.attn_fn, w.attn_fn_all, w.attn_scale, w.attn_base, w.attn_norm, s);
        const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.qa_r), 320}, {w.wkv, w.wkv_s, bf(b.kvp_r), 128}};
        dsk::gemv_fp8_multi(b.xq, b.xs, cur_nd, seg, 2, kDim, c8k, s);
        const GatherSeg g[2] = {{b.qa_r, 320 * 2, b.qa, kQLora * 2, 320 * 2, cur_nd},
                                {b.kvp_r, 128 * 2, b.kvp, 512 * 2, 128 * 2, cur_nd}};
        comm_->all_gather(g, 2, s);
        for (int r0 = 0; r0 < cur_nd; r0 += 8) {
          const int m = std::min(8, cur_nd - r0);
          attn::DecodePrep a;
          a.pos = b.pos + r0, a.table = table_, a.qa = b.qa + (size_t)r0 * kQLora, a.q_norm = w.q_norm;
          a.qq = b.qq + (size_t)r0 * kQLora, a.qs = b.qs + (size_t)r0 * (kQLora / 32);
          a.kv_pre = b.kvp + (size_t)r0 * 512, a.kv_norm = w.kv_norm, a.win = win(i, slot ? slot + r0 : nullptr);
          attn::decode_prep(a, m, true, s);
        }
        if (w.wq_b_fp4)
          dsk::gemv_fp8x4_bf16(b.qq, b.qs, cur_nd, w.wq_b_fp4, w.wq_b_fp4_s, 8192, kQLora, bf(b.qb),
                               dsk::GemvCfg{1, 2, 4}, s);
        else
          dsk::gemv_fp8(b.qq, b.qs, cur_nd, w.wq_b, w.wq_b_s, 8192, kQLora, bf(b.qb), cqb, s);
        attn::sparse_attn(b.qb, b.pos, {b.lo, b.hi}, cur_nd, table_, win(i, slot), attn::Compressed{}, nullptr, 0,
                          w.sink, b.o, kSplits, {b.so, b.sml, kSplits}, s, true);
        dsk::gemv_woa(bf(b.o), cur_nd, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, cw, false, s, b.oq, b.os);
        if (w.wo_b_fp4)
          dsk::gemv_fp8x4_bf16(b.oq, b.os, cur_nd, w.wo_b_fp4, w.wo_b_fp4_s, kDim, 2048, bf(b.part),
                               dsk::GemvCfg{1, 1, 8}, s);
        else
          dsk::gemv_fp8(b.oq, b.os, cur_nd, w.wo_b, w.wo_b_s, kDim, 2048, bf(b.part), cob, s);
        if (!comm_->all_reduce_hc(b.part, false, cur_nd, b.xa, b.post, b.comb, b.xb, s)) {
          comm_->all_reduce(b.part, false, b.sub, (size_t)cur_nd * kDim, s);
          attn::hc_post(b.sub, b.xa, b.post, b.comb, cur_nd, b.xb, s, true);
        }
        mix(b.xb, w.ffn_fn, w.ffn_fn_all, w.ffn_scale, w.ffn_base, w.ffn_norm, s);
        if (w.gate_fp8) {
          dsk::gemv_fp8w_f32(bf(b.y), cur_nd, w.gate_fp8, w.gate_fp8_s, kExperts, kDim, b.lg, cg, s);
        } else if (w.gate_all) {
          dsk::gemv_bf16(bf(b.y), cur_nd, w.gate_all, kExperts, kDim, b.lg, nullptr, cg, false, s);
        } else {
          dsk::gemv_bf16(bf(b.y), cur_nd, w.gate, 32, kDim, b.lg_r, nullptr, cg, false, s);
          const GatherSeg gl{b.lg_r, 32 * 4, b.lg, kExperts * 4, 32 * 4, cur_nd};
          comm_->all_gather(&gl, 1, s);
        }
        launch(router3_kernel<false>, dim3(1), dim3(32 * cur_nd), 0, s, true, (const float*)b.lg, w.gate_bias, b.idx,
               b.wts, false);
        dsk::moe(b.xq, b.xs, cur_nd, b.idx, b.wts, w.moe, b.moe_ws, b.ymoe, mc, s);
        if (!comm_->all_reduce_hc(b.ymoe, true, cur_nd, b.xb, b.post, b.comb, b.xa, s)) {
          comm_->all_reduce(b.ymoe, true, b.sub, (size_t)cur_nd * kDim, s);
          attn::hc_post(b.sub, b.xb, b.post, b.comb, cur_nd, b.xa, s, true);
        }
      }
      attn::hc_pre(b.xa + (size_t)j0 * kHc * kDim, b.pre + (size_t)j0 * kHc, rem, w_.norm,
                   b.hxn + (size_t)j0 * kDim, b.hx + (size_t)j0 * kDim, s, true);
      const __nv_bfloat16* hx_new = bf(b.hxn) + (size_t)j0 * kDim;
      float* lo_new = b.logits + (size_t)j0 * kVocabRank;
      if (w_.head4) dsk::gemv_fp4w_f32(hx_new, rem, w_.head4, w_.head4_s, vrows_, kDim, lo_new, ch8, s);
      else if (w_.head8) dsk::gemv_fp8w_f32(hx_new, rem, w_.head8, w_.head8_s, vrows_, kDim, lo_new, ch8, s);
      else if (w_.head_coded) dsk::gemv_bf16x(hx_new, rem, w_.head_coded, kVocabRank, kDim, lo_new, nullptr, ch, s);
      else dsk::gemv_bf16(hx_new, rem, w_.head, kVocabRank, kDim, lo_new, nullptr, ch, false, s);
      if (use_c2) {
        for (int j = j0; j < j1; ++j) {
          launch(w_.markov8 ? markov_top2_kernel<true, false> : markov_top2_kernel<false, false>, dim3(vrows_ / 64),
                 dim3(256), 0, s, true, j, (const int*)ids_, (const Cand2*)b.gcand2, raw4_ptr, (const int*)nullptr,
                 w_.markov_embed, w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.logits,
                 (float*)nullptr, (float*)nullptr, b.emb, b.cta2, b.cand2, b.counter, kVocabRank * rank_,
                 (const int*)nullptr, cpl_, (const int*)b.start, cpl_td_, top2_samp_, top2_cfg_,
                 (cf_w_ && j < kCfD) ? b.cf_cta : (CfStat*)nullptr,
                 (cf_w_ && j < kCfD) ? cf_rec_ : (float*)nullptr, 0, 0);
          comm_->argmax2(b.cand2 + j, b.gcand2 + j, s, (top2_cfg_.on && use_top8_j) ? b.graw4 + j * kRanks : nullptr);
        }
      } else {
        for (int j = j0; j < j1; ++j) {
          launch(w_.markov8 ? markov_kernel<true, false> : markov_kernel<false, false>, dim3(vrows_ / 64), dim3(256), 0, s,
                 true, j, (const int*)ids_, (const Cand*)b.gcand, (const int*)nullptr, w_.markov_embed,
                 w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.logits, (float*)nullptr,
                 (float*)nullptr, b.emb, b.cta, b.cand, b.counter, kVocabRank * rank_, (const int*)nullptr, cpl_,
                 (const int*)b.start, cpl_td_, (cf_w_ && j < kCfD) ? b.cf_cta : (CfStat*)nullptr,
                 (cf_w_ && j < kCfD) ? cf_rec_ : (float*)nullptr, 0, 0);
          comm_->argmax(b.cand + j, b.gcand + j, s);
        }
      }
      j0 = j1;
    }
    nd_cur_ = nd;
    if (use_c2) {
      launch(conf_kernel_top2<false>, dim3(1), dim3(32 * nd), 0, s, true, (const uint16_t*)b.hx,
             (const uint16_t*)b.emb, w_.conf, (const Cand2*)b.gcand2, raw4_ptr, ids_, conf_, (const int*)nullptr,
             cpl_cfb_on_ ? (cpl_ ? cpl_ : top2_samp_) : nullptr, cpl_cfb_[0], cpl_cfb_[1], (const int*)b.start,
             top2_samp_, top2_cfg_);
      if (ddtree_d2child_ && nd >= 2) {
        launch(ddtree_alt_prep_kernel, dim3(1), dim3(1), 0, s, true, (const int*)ids_, (const Cand2*)b.gcand2,
               b.ddtree_forced);
        launch(w_.markov8 ? markov_kernel<true, false> : markov_kernel<false, false>, dim3(vrows_ / 64), dim3(256), 0, s,
               true, 1, (const int*)ids_, (const Cand*)nullptr, (const int*)b.ddtree_forced, w_.markov_embed,
               w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.logits, (float*)nullptr,
               (float*)nullptr, b.ddtree_emb, b.cta, b.ddtree_cand, b.counter, kVocabRank * rank_, (const int*)nullptr,
               cpl_, (const int*)b.start, cpl_td_, (CfStat*)nullptr, (float*)nullptr, 0, 0);
        comm_->argmax(b.ddtree_cand + 1, b.ddtree_gcand + 1, s);
      }
    } else {
      launch(conf_kernel<false>, dim3(1), dim3(32 * nd), 0, s, true, (const uint16_t*)b.hx, (const uint16_t*)b.emb,
             w_.conf, (const Cand*)b.gcand, ids_, conf_, (const int*)nullptr, cpl_cfb_on_ ? cpl_ : nullptr, cpl_cfb_[0],
             cpl_cfb_[1]);
    }
    if (cf_w_) {
      const GatherSeg g{cf_rec_, (size_t)nd * 16, cf_grec_, (size_t)nd * 16, (size_t)nd * 16, 1};
      comm_->all_gather(&g, 1, s);
      launch(cf_mlp_kernel, dim3(1), dim3(32), 0, s, true, (const float*)cf_grec_, (const float*)cf_w_, conf_, cf_dbg_,
             cf_raw_, cf_tail_[0], cf_tail_[1], cpl_cf_on_ ? (cpl_ ? cpl_ : top2_samp_) : nullptr, cpl_cf_[0],
             cpl_cf_[1]);
    }
    comm_->prefetch_join(s);
    return;
  }
  pf_attn(0, w_.b[0]);
  launch(draft_prep_kernel, dim3(nd), dim3(kDim / 8), 0, s, true, token, (const int*)b.start, w_.embed, b.xa,
         b.pos, b.lo, b.hi, b.pre, ids_);
  for (int i = 0; i < kBlocks; ++i) {
    const BlockW& w = w_.b[i];
    // ---- attention sublayer: SWA over the window's last 128 main positions and the block itself
    copy_in(b.xa, inject.stream[i], stream_bytes, s);
    copy_in(b.pre, inject.pre[i], nd * 16, s);
    mix(b.xa, w.attn_fn, w.attn_fn_all, w.attn_scale, w.attn_base, w.attn_norm, s);
    tap_mix(taps.mix[i][0], b.pre, b.post, b.comb, s);
    tap(taps.attn_in[i], b.y, rows_bytes, s);
    const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.qa_r), 320}, {w.wkv, w.wkv_s, bf(b.kvp_r), 128}};
    dsk::gemv_fp8_multi(b.xq, b.xs, nd, seg, 2, kDim, c8k, s);
    const GatherSeg g[2] = {{b.qa_r, 320 * 2, b.qa, kQLora * 2, 320 * 2, nd},
                            {b.kvp_r, 128 * 2, b.kvp, 512 * 2, 128 * 2, nd}};
    comm_->all_gather(g, 2, s);  // COLLECTIVE: all-gather of wq_a's and wkv's outputs
    tap(taps.qa[i], b.qa, (size_t)nd * kQLora * 2, s);
    for (int r0 = 0; r0 < nd; r0 += 8) {
      const int m = std::min(8, nd - r0);
      attn::DecodePrep a;
      a.pos = b.pos + r0, a.table = table_, a.qa = b.qa + (size_t)r0 * kQLora, a.q_norm = w.q_norm;
      a.qq = b.qq + (size_t)r0 * kQLora, a.qs = b.qs + (size_t)r0 * (kQLora / 32);
      a.kv_pre = b.kvp + (size_t)r0 * 512, a.kv_norm = w.kv_norm, a.win = win(i, slot ? slot + r0 : nullptr);
      attn::decode_prep(a, m, true, s);
    }
    if (w.wq_b_fp4)
      dsk::gemv_fp8x4_bf16(b.qq, b.qs, nd, w.wq_b_fp4, w.wq_b_fp4_s, 8192, kQLora, bf(b.qb), dsk::GemvCfg{1, 2, 4}, s);
    else
      dsk::gemv_fp8(b.qq, b.qs, nd, w.wq_b, w.wq_b_s, 8192, kQLora, bf(b.qb), cqb, s);
    tap(taps.q_pre[i], b.qb, (size_t)nd * 8192 * 2, s);
    attn::sparse_attn(b.qb, b.pos, {b.lo, b.hi}, nd, table_, win(i, slot), attn::Compressed{}, nullptr, 0, w.sink,
                      b.o, kSplits, {b.so, b.sml, kSplits}, s, true);
    tap(taps.attn_o[i], b.o, (size_t)nd * 8192 * 2, s);
    dsk::gemv_woa(bf(b.o), nd, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, cw, false, s, b.oq, b.os);
    if (w.wo_b_fp4)
      dsk::gemv_fp8x4_bf16(b.oq, b.os, nd, w.wo_b_fp4, w.wo_b_fp4_s, kDim, 2048, bf(b.part), dsk::GemvCfg{1, 1, 8}, s);
    else
      dsk::gemv_fp8(b.oq, b.os, nd, w.wo_b, w.wo_b_s, kDim, 2048, bf(b.part), cob, s);
    {  // draft-pass prefetch site 1: the router rows and the shared expert, under the all-reduce and the FFN's mHC front
      const void* const p[4] = {w.gate_fp8 ? w.gate_fp8 : w.gate_all, w.moe.sh_w1, w.moe.sh_w3, w.moe.sh_w2};
      const size_t n[4] = {w.gate_fp8 ? (size_t)kExperts * kDim : (w.gate_all ? (size_t)kExperts * kDim * 2 : 0),
                           (size_t)576 * kDim, (size_t)576 * kDim, (size_t)kDim * 576};
      comm_->prefetch(1, p, n, 4, s);
    }
    if (!taps.attn_out[i] && comm_->all_reduce_hc(b.part, false, nd, b.xa, b.post, b.comb, b.xb, s)) {
      // fused all_reduce + hc_post
    } else {
      comm_->all_reduce(b.part, false, b.sub, (size_t)nd * kDim, s);  // COLLECTIVE: all-reduce of wo_b's partial
      tap(taps.attn_out[i], b.sub, rows_bytes, s);
      attn::hc_post(b.sub, b.xa, b.post, b.comb, nd, b.xb, s, true);
    }
    tap(taps.mid[i], b.xb, stream_bytes, s);
    // ---- FFN sublayer: 128 experts, top-3, and the shared expert
    copy_in(b.xb, inject.mid[i], stream_bytes, s);
    copy_in(b.pre, inject.attn_pre[i], nd * 16, s);
    mix(b.xb, w.ffn_fn, w.ffn_fn_all, w.ffn_scale, w.ffn_base, w.ffn_norm, s);
    tap_mix(taps.mix[i][1], b.pre, b.post, b.comb, s);
    tap(taps.ffn_in[i], b.y, rows_bytes, s);
    if (w.gate_fp8) {
      dsk::gemv_fp8w_f32(bf(b.y), nd, w.gate_fp8, w.gate_fp8_s, kExperts, kDim, b.lg, cg, s);
    } else if (w.gate_all) {
      dsk::gemv_bf16(bf(b.y), nd, w.gate_all, kExperts, kDim, b.lg, nullptr, cg, false, s);
    } else {
      dsk::gemv_bf16(bf(b.y), nd, w.gate, 32, kDim, b.lg_r, nullptr, cg, false, s);
      const GatherSeg gl{b.lg_r, 32 * 4, b.lg, kExperts * 4, 32 * 4, nd};
      comm_->all_gather(&gl, 1, s);  // COLLECTIVE: all-gather of the router logits
    }
    const DraftOea doea = draft_oea_cfg();
    if (doea.k0 > 0)
      launch(router3_oea_kernel, dim3(1), dim3(512), 0, s, true, nd, doea.k0, doea.kp, (const float*)b.lg,
             w.gate_bias, b.idx, b.wts, false);
    else
      launch(router3_kernel<false>, dim3(1), dim3(32 * nd), 0, s, true, (const float*)b.lg, w.gate_bias, b.idx,
             b.wts, false);
    tap(taps.route_idx[i], b.idx, nd * kTopKPad * 4, s);
    tap(taps.route_w[i], b.wts, nd * kTopKPad * 4, s);
    dsk::moe(b.xq, b.xs, nd, b.idx, b.wts, w.moe, b.moe_ws, b.ymoe, mc, s);
    if (i + 1 < kBlocks) {  // draft-pass prefetch site 2: the next block's attention weights, under the all-reduce and its mHC front
      pf_attn(2, w_.b[i + 1]);
    } else {  // draft-pass prefetch site 3: the head the pass reads (the same choice as below)
      const void* const p[1] = {w_.head4 ? w_.head4 : w_.head8 ? w_.head8 : w_.head_coded ? w_.head_coded : w_.head};
      const size_t n[1] = {w_.head4 ? (size_t)vrows_ * kDim / 2 : w_.head8 ? (size_t)vrows_ * kDim : (size_t)8 << 20};
      comm_->prefetch(3, p, n, 1, s);
    }
    if (!taps.ffn_out[i] && comm_->all_reduce_hc(b.ymoe, true, nd, b.xb, b.post, b.comb, b.xa, s)) {
      // fused all_reduce + hc_post
    } else {
      comm_->all_reduce(b.ymoe, true, b.sub, (size_t)nd * kDim, s);  // COLLECTIVE: all-reduce of the MoE's partial
      tap(taps.ffn_out[i], b.sub, rows_bytes, s);
      attn::hc_post(b.sub, b.xb, b.post, b.comb, nd, b.xa, s, true);
    }
    tap(taps.out[i], b.xa, stream_bytes, s);
  }
  // ---- head: hc_pre with the last pre-mix, norm, the vocab slice; the Markov chain; the confidence head
  copy_in(b.xa, inject.head_stream, stream_bytes, s);
  copy_in(b.pre, inject.head_pre, nd * 16, s);
  attn::hc_pre(b.xa, b.pre, nd, w_.norm, b.hxn, b.hx, s, true);
  tap(taps.head_x, b.hx, rows_bytes, s);
  tap(taps.head_xn, b.hxn, rows_bytes, s);
  if (w_.head4)  // ch8's wk: the FP8 kernel's sums, on the MXFP4 values
    dsk::gemv_fp4w_f32(bf(b.hxn), nd, w_.head4, w_.head4_s, vrows_, kDim, b.logits, ch8, s);
  else if (w_.head8)
    dsk::gemv_fp8w_f32(bf(b.hxn), nd, w_.head8, w_.head8_s, vrows_, kDim, b.logits, ch8, s);
  else if (w_.head_coded)
    dsk::gemv_bf16x(bf(b.hxn), nd, w_.head_coded, kVocabRank, kDim, b.logits, nullptr, ch, s);
  else
    dsk::gemv_bf16(bf(b.hxn), nd, w_.head, kVocabRank, kDim, b.logits, nullptr, ch, false, s);
  tap(taps.logits, b.logits, (size_t)nd * kVocabRank * 4, s);
  static const bool use_top8 = !getenv("DSGB10_TOP8") || atoi(getenv("DSGB10_TOP8")) != 0;
  if (top2_cfg_.on || ddtree_on_) {
    const Cand2* raw4_ptr = (top2_cfg_.on && use_top8) ? b.graw4 : nullptr;
    for (int j = 0; j < nd; ++j) {
      launch(w_.markov8 ? markov_top2_kernel<true, false> : markov_top2_kernel<false, false>, dim3(vrows_ / 64),
             dim3(256), 0, s, true, j, (const int*)ids_, (const Cand2*)b.gcand2, raw4_ptr, inject.ids, w_.markov_embed,
             w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.logits, (float*)nullptr,
             taps.bias, b.emb, b.cta2, b.cand2, b.counter, kVocabRank * rank_, (const int*)nullptr, cpl_,
             (const int*)b.start, cpl_td_, top2_samp_, top2_cfg_, (cf_w_ && j < kCfD) ? b.cf_cta : (CfStat*)nullptr,
             (cf_w_ && j < kCfD) ? cf_rec_ : (float*)nullptr, 0, 0);
      comm_->argmax2(b.cand2 + j, b.gcand2 + j, s, (top2_cfg_.on && use_top8) ? b.graw4 + j * kRanks : nullptr);
    }
    tap(taps.markov_embed, b.emb, nd * kMarkov * 2, s);
    launch(conf_kernel_top2<false>, dim3(1), dim3(32 * nd), 0, s, true, (const uint16_t*)b.hx, (const uint16_t*)b.emb,
           w_.conf, (const Cand2*)b.gcand2, raw4_ptr, ids_, conf_, (const int*)nullptr,
           cpl_cfb_on_ ? (cpl_ ? cpl_ : top2_samp_) : nullptr,
           cpl_cfb_[0], cpl_cfb_[1], (const int*)b.start, top2_samp_, top2_cfg_);
    if (ddtree_d2child_ && nd >= 2) {
      launch(ddtree_alt_prep_kernel, dim3(1), dim3(1), 0, s, true, (const int*)ids_, (const Cand2*)b.gcand2,
             b.ddtree_forced);
      launch(w_.markov8 ? markov_kernel<true, false> : markov_kernel<false, false>, dim3(vrows_ / 64), dim3(256), 0, s,
             true, 1, (const int*)ids_, (const Cand*)nullptr, (const int*)b.ddtree_forced, w_.markov_embed,
             w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.logits, (float*)nullptr,
             (float*)nullptr, b.ddtree_emb, b.cta, b.ddtree_cand, b.counter, kVocabRank * rank_, (const int*)nullptr,
             cpl_, (const int*)b.start, cpl_td_, (CfStat*)nullptr, (float*)nullptr, 0, 0);
      comm_->argmax(b.ddtree_cand + 1, b.ddtree_gcand + 1, s);
    }
  } else {
    for (int j = 0; j < nd; ++j) {
      launch(w_.markov8 ? markov_kernel<true, false> : markov_kernel<false, false>, dim3(vrows_ / 64), dim3(256), 0, s,
             true, j, (const int*)ids_, (const Cand*)b.gcand, inject.ids, w_.markov_embed,
             w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.logits, (float*)nullptr, taps.bias,
             b.emb, b.cta, b.cand, b.counter, kVocabRank * rank_, (const int*)nullptr, cpl_, (const int*)b.start,
             cpl_td_, (cf_w_ && j < kCfD) ? b.cf_cta : (CfStat*)nullptr, (cf_w_ && j < kCfD) ? cf_rec_ : (float*)nullptr, 0, 0);
      comm_->argmax(b.cand + j, b.gcand + j, s);  // COLLECTIVE: argmax over the ranks' candidates
    }
    tap(taps.markov_embed, b.emb, nd * kMarkov * 2, s);
    launch(conf_kernel<false>, dim3(1), dim3(32 * nd), 0, s, true, (const uint16_t*)b.hx, (const uint16_t*)b.emb,
           w_.conf, (const Cand*)b.gcand, ids_, conf_, (const int*)nullptr, cpl_cfb_on_ ? cpl_ : nullptr, cpl_cfb_[0],
           cpl_cfb_[1]);
  }
  if (cf_w_) {  // stack4: the confidence MLP over the chain's scalars (fused into markov_kernel; no cf_scan_kernel)
    const GatherSeg g{cf_rec_, (size_t)nd * 16, cf_grec_, (size_t)nd * 16, (size_t)nd * 16, 1};
    comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of the ranks' (max, second, sum exp) per depth
    launch(cf_mlp_kernel, dim3(1), dim3(32), 0, s, true, (const float*)cf_grec_, (const float*)cf_w_, conf_, cf_dbg_, cf_raw_,
           cf_tail_[0], cf_tail_[1], cpl_cf_on_ ? (cpl_ ? cpl_ : top2_samp_) : nullptr, cpl_cf_[0], cpl_cf_[1]);
  }
  comm_->prefetch_join(s);
}

void Draft::set_couple(const NoiseSamp* samp, const float* td) {
  if (!samp) die("dspark::Draft: set_couple without the sessions' sampling");
  for (int j = 0; j < kDraft; ++j) {
    if (!(td[j] > 0.f)) die("dspark::Draft: set_couple: Td[%d] = %g", j, td[j]);
    cpl_td_.inv[j] = 1.f / td[j];
  }
  cpl_ = samp;
  auto ab = [](const char* name, float* v) {
    const char* e = getenv(name);
    if (!e || !*e) return false;
    if (std::sscanf(e, "%f,%f", &v[0], &v[1]) != 2) die("%s=%s: A,B", name, e);
    return !(v[0] == 1.f && v[1] == 0.f);
  };
  cpl_cf_on_ = ab("DSGB10_GCOUPLE_CF", cpl_cf_);
  cpl_cfb_on_ = ab("DSGB10_GCOUPLE_CFB", cpl_cfb_);
  if (rank_ == 0 && (cpl_cf_on_ || cpl_cfb_on_))
    std::fprintf(stderr, "dspark: coupled drafts' gate logit A lg + B: one-session MLP %g, %g (DSGB10_GCOUPLE_CF); shipped head %g, %g (DSGB10_GCOUPLE_CFB)\n",
                 cpl_cf_[0], cpl_cf_[1], cpl_cfb_[0], cpl_cfb_[1]);
}

void Draft::set_top2(const NoiseSamp* samp, Top2Cfg cfg) {
  if (!samp) die("dspark::Draft: set_top2 without the sessions' sampling");
  top2_samp_ = samp;
  top2_cfg_ = cfg;
  auto ab = [](const char* name, float* v) {
    const char* e = getenv(name);
    if (!e || !*e) return false;
    if (std::sscanf(e, "%f,%f", &v[0], &v[1]) != 2) die("%s=%s: A,B", name, e);
    return !(v[0] == 1.f && v[1] == 0.f);
  };
  if (!cpl_cf_on_) cpl_cf_on_ = ab("DSGB10_GCOUPLE_CF", cpl_cf_);
  if (!cpl_cfb_on_) cpl_cfb_on_ = ab("DSGB10_GCOUPLE_CFB", cpl_cfb_);
  if (rank_ == 0 && (cpl_cf_on_ || cpl_cfb_on_))
    std::fprintf(stderr, "dspark: top2 coupled gate logit A lg + B: MLP %g, %g (GCOUPLE_CF); shipped %g, %g (GCOUPLE_CFB)\n",
                 cpl_cf_[0], cpl_cf_[1], cpl_cfb_[0], cpl_cfb_[1]);
}

void Draft::enable_ddtree(bool d2child) {
  ddtree_on_ = true;
  ddtree_d2child_ = d2child;
}

const Cand2* Draft::top2() const { return (top2_cfg_.on || ddtree_on_) ? b_->gcand2 : nullptr; }

const Cand* Draft::d2child() const { return (ddtree_on_ && ddtree_d2child_) ? (b_->ddtree_gcand + 1) : nullptr; }

void Draft::enable_cf(const float* w, int dbg) {
  if (cf_w_) return;
  CUDA_CHECK(cudaMalloc(&cf_w_, kCfWords * 4));
  CUDA_CHECK(cudaMemcpy(cf_w_, w, kCfWords * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&cf_rec_, kDraft * 16));
  CUDA_CHECK(cudaMalloc(&cf_grec_, kRanks * kDraft * 16));
  CUDA_CHECK(cudaMemset(cf_rec_, 0, kDraft * 16));
  CUDA_CHECK(cudaMemset(cf_grec_, 0, kRanks * kDraft * 16));
  CUDA_CHECK(cudaMalloc(&cf_raw_, 16 * 4));
  CUDA_CHECK(cudaMemset(cf_raw_, 0, 16 * 4));
  cf_dbg_ = dbg;
  if (const char* e = getenv("DSGB10_CF_TAIL"))
    if (std::sscanf(e, "%f,%f", &cf_tail_[0], &cf_tail_[1]) != 2) die("DSGB10_CF_TAIL=%s: A,B", e);
}

// ---- B3 phase 2a: one pass over several entries (docs/batching.md) ------------------------------------------------
// draft() over a pass's rows, side by side, in the batch buffers: the same launches with rows = kDraft n and the
// kernels' row dimension (an activation row per MMA lane group; hc_mix, decode_prep and the attention a CTA per
// row; the MoE's union of the rows' experts with each row's own sum), so each row's arithmetic is draft()'s for it
// alone (dspark.h). No taps or injects here (the tests take draft()).

void Draft::enable_batch() {
  Buf& b = *b_;
  if (b.batch_arena) return;
  size_t off = 0;
  char* base = nullptr;
  auto take = [&](auto*& p, size_t bytes) {
    off = (off + 255) / 256 * 256;
    p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base ? base + off : nullptr);
    off += bytes;
  };
  // wide64: sized for the one-pass drafter's kWideRows rows of kWideEnts entries; C: a pass's candidates [kDraft][16]
  constexpr size_t R = kWideRows, E = kWideEnts, C = kDraft * kCandStride;
  for (int pass = 0; pass < 2; ++pass) {
    off = 0;
    take(b.bstart, kMaxEnts * 4), take(b.bids, kMaxEnts * kIdsStride * 4), take(b.bconf, kMaxEnts * kConfStride * 4);
    take(b.bpos, R * 4), take(b.blo, R * 4), take(b.bhi, R * 4), take(b.bslot, R * 4);
    take(b.bxa, R * kHc * kDim * 2), take(b.bxb, R * kHc * kDim * 2);
    take(b.bchunks_r, 10 * R * 25 * 4), take(b.bchunks, kHcChunks * R * 25 * 4);
    take(b.bpre, R * 4 * 4), take(b.bpost, R * 4 * 4), take(b.bcomb, R * 16 * 4);
    take(b.by, R * kDim * 2), take(b.bxq, R * kDim), take(b.bxs, R * kDim / 32);
    take(b.bqa_r, R * 320 * 2), take(b.bkvp_r, R * 128 * 2), take(b.bqa, R * kQLora * 2), take(b.bkvp, R * 512 * 2);
    take(b.bqq, R * kQLora), take(b.bqs, R * kQLora / 32), take(b.bqb, R * 8192 * 2);
    // dsp_sp == 1 for all R >= 48 (sparse_attn never touches bso/bsml when splits==1); size for 48 rows
    take(b.bso, (size_t)48 * kSplits * 16 * 512 * 4), take(b.bsml, (size_t)48 * kSplits * 16 * 2 * 4), take(b.bo, R * 8192 * 2);
    take(b.boq, R * 2048), take(b.bos, R * 2048 / 32), take(b.bpart, R * kDim * 2), take(b.bsub, R * kDim * 2);
    take(b.blg_r, R * 32 * 4), take(b.blg, R * kExperts * 4), take(b.bidx, R * kTopKPad * 4), take(b.bwts, R * kTopKPad * 4);
    take(b.bymoe, R * kDim * 4), take(b.bmoe_ws, dsk::moe_workspace_bytes());
    take(b.bhx, R * kDim * 2), take(b.bhxn, R * kDim * 2), take(b.blogits, R * kVocabRank * 4);
    b.bdl = nullptr;
    take(b.bemb, R * kMarkov * 2), take(b.bcta, E * kMarkovCtas * sizeof(Cand)), take(b.bcand, C * sizeof(Cand));
    take(b.bgcand, C * sizeof(Cand)), take(b.bcta2, E * kMarkovCtas * sizeof(Cand2)), take(b.bcand2, C * sizeof(Cand2));
    take(b.bgcand2, C * sizeof(Cand2)), take(b.bgraw4, C * kRanks * sizeof(Cand2)), take(b.bcounter, E * 4);
    take(b.bpws, dsk::moe_prefill_workspace_bytes(kWideRows, kExperts));
    constexpr size_t A16 = (size_t)kMaxAcc * kWideEnts;
    take(b.ahq, A16 * kMainK), take(b.ahs, A16 * (kMainK / 32));
    take(b.amp_r, A16 * 1280 * 2), take(b.amp, A16 * kDim * 2), take(b.amx, A16 * kDim * 2);
    take(b.amx_q, A16 * kDim), take(b.amx_s, A16 * (kDim / 32));
    take(b.amkv_r, kBlocks * A16 * 128 * 2), take(b.amkv, kBlocks * A16 * 512 * 2);
    take(b.bchain_mh, A16 * kMainK * 2);
    if (pass == 0) {
      CUDA_CHECK(cudaMalloc(&b.batch_arena, off));
      CUDA_CHECK(cudaMemset(b.batch_arena, 0, off));
      base = static_cast<char*>(b.batch_arena);
    }
  }
}

int* Draft::batch_start() const {
  if (!b_->batch_arena) die("dspark::Draft: batch_start() before enable_batch()");
  return b_->bstart;
}
const int* Draft::batch_ids(int k) const {
  if (!b_->batch_arena || k < 0 || k >= kMaxEnts) die("dspark::Draft: batch_ids(%d)", k);
  return b_->bids + kIdsStride * k;
}
const float* Draft::batch_confidence(int k) const {
  if (!b_->batch_arena || k < 0 || k >= kMaxEnts) die("dspark::Draft: batch_confidence(%d)", k);
  return b_->bconf + kConfStride * k;
}

void Draft::bmix(const uint16_t* x, int rows, const float* fn, const float* fn_all, const float* scale,
                 const float* base, const uint16_t* norm, cudaStream_t s) {
  Buf& b = *b_;
  if (fn_all) {
    attn::hc_project(x, rows, fn_all, 0, kHc * kDim, b.bchunks, true, s, 0);
  } else {
    attn::hc_project(x, rows, fn, kDim * rank_, kDim * (rank_ + 1), b.bchunks_r, true, s, kDim);
    const size_t bytes = (size_t)10 * rows * 25 * 4;  // this rank's 10 chunks of the rows
    const GatherSeg g{b.bchunks_r, bytes, b.bchunks, bytes, bytes, 1};
    comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of the hc projection chunks (40 in rank order)
  }
  attn::hc_mix(x, b.bchunks, kHcChunks, rows, scale, base, norm, b.bpre, b.bpost, b.bcomb, b.by, b.bxq, b.bxs, true,
               s, b.bpre);
}

void Draft::draft_batch(const BatchPass& p, cudaStream_t s) {
  Buf& b = *b_;
  if (!b.batch_arena) die("dspark::Draft: draft_batch() before enable_batch()");
  if (p.n < 1 || p.n > kWideEnts || !p.ent || !p.tok || p.tok_stride < 1 || !p.slot)
    die("dspark::Draft: draft_batch of %d entries (1..%d, with tokens and a slot table)", p.n, kWideEnts);
  if (p.n > batch_ents() || draft_rows_batch() * p.n > 16) return draft_batch_wide(p, s);
  const int ndb = draft_rows_batch();
  const int R = ndb * p.n;
  // draft()'s configs: the same k order, split-K slices and folds per output
  dsk::GemvCfg c8k{1, 1, 8}, cqb{2, 1, 8}, cob{2, 1, 16}, cw{1, 4, 4}, cg{1, 1, 8};
  c8k.tiled = cqb.tiled = cob.tiled = true;
  static const bool use_compact3 = getenv("DSGB10_MOE_COMPACT3") && atoi(getenv("DSGB10_MOE_COMPACT3")) != 0;
  dsk::MoeCfg mc{};
  mc.down = 4;
  mc.compact3 = use_compact3;
  launch(draft_prep_batch_kernel, dim3(ndb, p.n), dim3(kDim / 8), 0, s, true, p.ent, p.tok, p.tok_stride,
         (const int*)b.bstart, w_.embed, b.bxa, b.bpos, b.blo, b.bhi, b.bpre, b.bids);
  for (int i = 0; i < kBlocks; ++i) {
    const BlockW& w = w_.b[i];
    // ---- attention sublayer: each row's SWA over its own window's last 128 main positions and its block
    bmix(b.bxa, R, w.attn_fn, w.attn_fn_all, w.attn_scale, w.attn_base, w.attn_norm, s);
    const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.bqa_r), 320}, {w.wkv, w.wkv_s, bf(b.bkvp_r), 128}};
    dsk::gemv_fp8_multi(b.bxq, b.bxs, R, seg, 2, kDim, c8k, s);
    const GatherSeg g[2] = {{b.bqa_r, 320 * 2, b.bqa, kQLora * 2, 320 * 2, R},
                            {b.bkvp_r, 128 * 2, b.bkvp, 512 * 2, 128 * 2, R}};
    comm_->all_gather(g, 2, s);  // COLLECTIVE: all-gather of wq_a's and wkv's outputs
    attn::DecodePrep a;
    a.pos = b.bpos, a.table = table_, a.qa = b.bqa, a.q_norm = w.q_norm, a.qq = b.bqq, a.qs = b.bqs;
    a.kv_pre = b.bkvp, a.kv_norm = w.kv_norm, a.win = win(i, p.slot);
    attn::decode_prep(a, R, true, s);
    if (w.wq_b_fp4)
      dsk::gemv_fp8x4_bf16(b.bqq, b.bqs, R, w.wq_b_fp4, w.wq_b_fp4_s, 8192, kQLora, bf(b.bqb), dsk::GemvCfg{1, 2, 4}, s);
    else
      dsk::gemv_fp8(b.bqq, b.bqs, R, w.wq_b, w.wq_b_s, 8192, kQLora, bf(b.bqb), cqb, s);
    const int dsp_sp = R >= 48 ? 1 : std::max(1, std::min(kSplits, (96 + R - 1) / R));
    attn::sparse_attn(b.bqb, b.bpos, {b.blo, b.bhi}, R, table_, win(i, p.slot), attn::Compressed{}, nullptr, 0, w.sink,
                      b.bo, dsp_sp, {b.bso, b.bsml, kSplits}, s, true);
    dsk::gemv_woa(bf(b.bo), R, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, cw, false, s, b.boq, b.bos);
    if (w.wo_b_fp4)
      dsk::gemv_fp8x4_bf16(b.boq, b.bos, R, w.wo_b_fp4, w.wo_b_fp4_s, kDim, 2048, bf(b.bpart), dsk::GemvCfg{1, 1, 8}, s);
    else
      dsk::gemv_fp8(b.boq, b.bos, R, w.wo_b, w.wo_b_s, kDim, 2048, bf(b.bpart), cob, s);
    if (!comm_->all_reduce_hc(b.bpart, false, R, b.bxa, b.bpost, b.bcomb, b.bxb, s)) {
      comm_->all_reduce(b.bpart, false, b.bsub, (size_t)R * kDim, s);  // COLLECTIVE: all-reduce of wo_b's partial
      attn::hc_post(b.bsub, b.bxa, b.bpost, b.bcomb, R, b.bxb, s, true);
    }
    // ---- FFN sublayer: 128 experts, top-3 per row, and the shared expert
    bmix(b.bxb, R, w.ffn_fn, w.ffn_fn_all, w.ffn_scale, w.ffn_base, w.ffn_norm, s);
    if (w.gate_fp8) {
      dsk::gemv_fp8w_f32(bf(b.by), R, w.gate_fp8, w.gate_fp8_s, kExperts, kDim, b.blg, cg, s);
    } else if (w.gate_all) {
      dsk::gemv_bf16(bf(b.by), R, w.gate_all, kExperts, kDim, b.blg, nullptr, cg, false, s);
    } else {
      dsk::gemv_bf16(bf(b.by), R, w.gate, 32, kDim, b.blg_r, nullptr, cg, false, s);
      const GatherSeg gl{b.blg_r, 32 * 4, b.blg, kExperts * 4, 32 * 4, R};
      comm_->all_gather(&gl, 1, s);  // COLLECTIVE: all-gather of the router logits
    }
    const DraftOea doea = draft_oea_cfg();
    if (doea.k0 > 0)
      launch(router3_oea_kernel, dim3(1), dim3(512), 0, s, true, R, doea.k0, doea.kp, (const float*)b.blg,
             w.gate_bias, b.bidx, b.bwts, false);
    else
      launch(router3_kernel<true>, dim3(p.n), dim3(32 * ndb), 0, s, true, (const float*)b.blg, w.gate_bias, b.bidx,
             b.bwts, false);
    dsk::moe(b.bxq, b.bxs, R, b.bidx, b.bwts, w.moe, b.bmoe_ws, b.bymoe, mc, s);
    if (!comm_->all_reduce_hc(b.bymoe, true, R, b.bxb, b.bpost, b.bcomb, b.bxa, s)) {
      comm_->all_reduce(b.bymoe, true, b.bsub, (size_t)R * kDim, s);  // COLLECTIVE: all-reduce of the MoE's partial
      attn::hc_post(b.bsub, b.bxb, b.bpost, b.bcomb, R, b.bxa, s, true);
    }
  }
  draft_batch_head(p, R, s);
}

// The head of a pass (either kind): hc_pre with the last pre-mix, norm, the vocab slice; each entry's Markov chain;
// the confidence head.
void Draft::draft_batch_head(const BatchPass& p, int R, cudaStream_t s, int j0, int j1, bool compact_in) {
  Buf& b = *b_;
  const int ndb = draft_rows_batch(), brows = batch_rows();
  const bool partial = (j1 > 0 && (j0 > 0 || j1 < ndb));
  const int j_end = j1 > 0 ? j1 : ndb;
  const int rem = j_end - j0;
  const int log_stride = partial ? rem : 0;
  dsk::GemvCfg ch{2, 1, 16}, ch8{2, 1, 8};
  if (partial) {
    if (compact_in) {
      attn::hc_pre(b.bxa, b.bpre, R, w_.norm, b.bhxn, b.bsub, s, true);
    } else {
      launch(jacobi_slice_in_kernel, dim3(rem, p.n), dim3(kDim / 8), 0, s, true, j0, rem, j_end,
             (const uint16_t*)b.bxa, (const float*)b.bpre, b.bxb, b.bpost);
      attn::hc_pre(b.bxb, b.bpost, R, w_.norm, b.bhxn, b.bsub, s, true);
    }
    launch(jacobi_scatter_hx_kernel, dim3(rem, p.n), dim3(kDim / 8), 0, s, true, j0, rem, ndb,
           (const uint16_t*)b.bsub, b.bhx);
  } else {
    attn::hc_pre(b.bxa, b.bpre, R, w_.norm, b.bhxn, b.bhx, s, true);
  }
  // Batched HEAD4: R <= 32 runs 1 call of gemv_fp4w_f32; R > 32 runs single-pass Tensor Core gemm_fp4w_f32_wide
  // (reading the 87.9 MB head4 tensor ONCE across all R <= 128 rows instead of 2..4x gemv_fp4w_f32 passes).
  const bool use4 = w_.head4 && (R <= head4_max_r() || p.n == 1 || !w_.head8);
  if (use4) {
    if (R > 32 && head4_wide_gemm_on() && vrows_ % 64 == 0) {
      gemm_fp4w_f32_wide(bf(b.bhxn), R, w_.head4, w_.head4_s, vrows_, kDim, b.blogits, s);
    } else {
      for (int r0 = 0; r0 < R; r0 += 32) {
        const int m = std::min(32, R - r0);
        dsk::gemv_fp4w_f32(bf(b.bhxn) + (size_t)r0 * kDim, m, w_.head4, w_.head4_s, vrows_, kDim,
                           b.blogits + (size_t)r0 * kVocabRank, ch8, s);
      }
    }
  } else if (w_.head8 && R > brows && vrows_ == kVocabRank) {
    // wide64: the FP8 head as one GEMM over every entry's rows (the head read once, not once per 3 entries)
    dsk::gemm_fp8w_f32_p(bf(b.bhxn), R, w_.head8, w_.head8_s, kVocabRank, kDim, b.blogits, s);
  } else {
    for (int r0 = 0; r0 < R; r0 += brows) {  // calls of at most 3 entries (the GEMVs' 16 rows)
      const int m = std::min(brows, R - r0);
      const __nv_bfloat16* hx = bf(b.bhxn) + (size_t)r0 * kDim;
      float* lo = b.blogits + (size_t)r0 * kVocabRank;
      if (w_.head8) dsk::gemv_fp8w_f32(hx, m, w_.head8, w_.head8_s, vrows_, kDim, lo, ch8, s);
      else if (w_.head_coded) dsk::gemv_bf16x(hx, m, w_.head_coded, kVocabRank, kDim, lo, nullptr, ch, s);
      else dsk::gemv_bf16(hx, m, w_.head, kVocabRank, kDim, lo, nullptr, ch, false, s);
    }
  }
  const int ncand = (p.n + 1) & ~1;  // the pass's candidates per step, an even count (argmax_rows's 16 bytes)
  static const bool use_mk_wide = getenv("DSGB10_MARKOV_WIDE") && atoi(getenv("DSGB10_MARKOV_WIDE")) != 0;
  static const bool markov_fixed = getenv("DSGB10_MARKOV_FIXED") && atoi(getenv("DSGB10_MARKOV_FIXED")) != 0;
  static const bool use_top8 = !getenv("DSGB10_TOP8") || atoi(getenv("DSGB10_TOP8")) != 0;
  const bool run_mk_wide = use_mk_wide && !top2_cfg_.on && w_.markov8 && p.n >= 2 && vrows_ == kVocabRank;
  if (top2_cfg_.on) {
    const Cand2* braw4_ptr = use_top8 ? b.bgraw4 : nullptr;
    for (int j = j0; j < j_end; ++j) {
      if (!partial && w_.markov8 && markov_fixed && p.n == 2) {
        launch(markov_batch_fixed<2, true>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, (const int*)b.bids,
               (const Cand2*)b.bgcand2, braw4_ptr, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)b.blogits,
               (float*)nullptr, b.bemb, b.bcta2, b.bcand2, b.bcounter, kVocabRank * rank_, p.ent, cpl_,
               (const int*)b.bstart, cpl_td_, top2_samp_, top2_cfg_);
      } else if (!partial && w_.markov8 && markov_fixed && p.n == 3) {
        launch(markov_batch_fixed<3, true>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, (const int*)b.bids,
               (const Cand2*)b.bgcand2, braw4_ptr, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)b.blogits,
               (float*)nullptr, b.bemb, b.bcta2, b.bcand2, b.bcounter, kVocabRank * rank_, p.ent, cpl_,
               (const int*)b.bstart, cpl_td_, top2_samp_, top2_cfg_);
      } else if (!partial && w_.markov8 && markov_fixed && p.n == 4) {
        launch(markov_batch_fixed<4, true>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, (const int*)b.bids,
               (const Cand2*)b.bgcand2, braw4_ptr, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)b.blogits,
               (float*)nullptr, b.bemb, b.bcta2, b.bcand2, b.bcounter, kVocabRank * rank_, p.ent, cpl_,
               (const int*)b.bstart, cpl_td_, top2_samp_, top2_cfg_);
      } else {
        launch(w_.markov8 ? markov_top2_kernel<true, true> : markov_top2_kernel<false, true>, dim3(vrows_ / 64, p.n),
               dim3(256), 0, s, true, j, (const int*)b.bids, (const Cand2*)b.bgcand2, braw4_ptr, (const int*)nullptr,
               w_.markov_embed, w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.blogits,
               (float*)nullptr, (float*)nullptr, b.bemb, b.bcta2, b.bcand2, b.bcounter, kVocabRank * rank_, p.ent, cpl_,
               (const int*)b.bstart, cpl_td_, top2_samp_, top2_cfg_, (CfStat*)nullptr, (float*)nullptr, j0, log_stride);
      }
      comm_->argmax2_rows(b.bcand2 + j * kCandStride, b.bgcand2 + j * kCandStride, p.n, s,
                          use_top8 ? b.bgraw4 + (size_t)j * kCandStride * kRanks : nullptr);
    }
    if (j_end == ndb) {
      launch(conf_kernel_top2<true>, dim3(p.n), dim3(32 * ndb), 0, s, true, (const uint16_t*)b.bhx,
             (const uint16_t*)b.bemb, w_.conf, (const Cand2*)b.bgcand2, braw4_ptr, b.bids, b.bconf, p.ent,
             cpl_cfb_on_ ? (cpl_ ? cpl_ : top2_samp_) : nullptr,
             cpl_cfb_[0], cpl_cfb_[1], (const int*)b.bstart, top2_samp_, top2_cfg_);
    }
  } else {
    for (int j = j0; j < j_end; ++j) {
      if (run_mk_wide) {
        launch(markov_wide_kernel, dim3(vrows_ / 64), dim3(256), 0, s, true, j, 0, p.n, (const int*)b.bids,
               (const Cand*)b.bgcand, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)b.blogits, b.bemb,
               b.bcta, b.bcand, b.bcounter, kVocabRank * rank_, p.ent, cpl_, (const int*)b.bstart, cpl_td_,
               (CfStat*)nullptr, (float*)nullptr, 0, j0, log_stride);
      } else if (!partial && w_.markov8 && markov_fixed && p.n == 2) {
        launch(markov_batch_fixed<2, false>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, (const int*)b.bids,
               (const Cand*)b.bgcand, (const Cand2*)nullptr, w_.markov_embed, w_.markov8, w_.markov8_s,
               (const float*)b.blogits, (float*)nullptr, b.bemb, b.bcta, b.bcand, b.bcounter, kVocabRank * rank_, p.ent,
               cpl_, (const int*)b.bstart, cpl_td_, (const NoiseSamp*)nullptr, Top2Cfg{});
      } else if (!partial && w_.markov8 && markov_fixed && p.n == 3) {
        launch(markov_batch_fixed<3, false>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, (const int*)b.bids,
               (const Cand*)b.bgcand, (const Cand2*)nullptr, w_.markov_embed, w_.markov8, w_.markov8_s,
               (const float*)b.blogits, (float*)nullptr, b.bemb, b.bcta, b.bcand, b.bcounter, kVocabRank * rank_, p.ent,
               cpl_, (const int*)b.bstart, cpl_td_, (const NoiseSamp*)nullptr, Top2Cfg{});
      } else if (!partial && w_.markov8 && markov_fixed && p.n == 4) {
        launch(markov_batch_fixed<4, false>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, (const int*)b.bids,
               (const Cand*)b.bgcand, (const Cand2*)nullptr, w_.markov_embed, w_.markov8, w_.markov8_s,
               (const float*)b.blogits, (float*)nullptr, b.bemb, b.bcta, b.bcand, b.bcounter, kVocabRank * rank_, p.ent,
               cpl_, (const int*)b.bstart, cpl_td_, (const NoiseSamp*)nullptr, Top2Cfg{});
      } else {
        launch(w_.markov8 ? markov_kernel<true, true> : markov_kernel<false, true>, dim3(vrows_ / 64, p.n), dim3(256),
               0, s, true, j, (const int*)b.bids, (const Cand*)b.bgcand, (const int*)nullptr, w_.markov_embed,
               w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.blogits, (float*)nullptr,
               (float*)nullptr, b.bemb, b.bcta, b.bcand, b.bcounter, kVocabRank * rank_, p.ent, cpl_,
               (const int*)b.bstart, cpl_td_, (CfStat*)nullptr, (float*)nullptr, j0, log_stride);
      }
      comm_->argmax_rows(b.bcand + j * kCandStride, b.bgcand + j * kCandStride, ncand, s);  // COLLECTIVE
    }
    if (j_end == ndb) {
      launch(conf_kernel<true>, dim3(p.n), dim3(32 * ndb), 0, s, true, (const uint16_t*)b.bhx, (const uint16_t*)b.bemb,
             w_.conf, (const Cand*)b.bgcand, b.bids, b.bconf, p.ent, cpl_cfb_on_ ? cpl_ : nullptr, cpl_cfb_[0],
             cpl_cfb_[1]);
    }
  }
}

// wide64, the one-pass drafter: every entry's rows in one pass (up to kWideEnts entries, kWideRows rows), the dense
// projections as prefill GEMMs and the MoE as moe_prefill, so each weight is read once for all the entries instead of
// once per 3. decode_prep runs in calls of 3 entries (its 16 rows); everything else takes the pass's rows at once.
// Each row is still its own (no cross-row sums), within ~1 ulp of the 15-row pass: the drafts may differ, the
// tokens of a spec decode cannot (the target verifies every one).
void Draft::draft_batch_wide(const BatchPass& p, cudaStream_t s) {
  Buf& b = *b_;
  const int ndb = draft_rows_batch(), brows = batch_rows();
  dsk::GemvCfg c8k{1, 1, 8}, cqb{2, 1, 8}, cob{2, 1, 16}, cw{1, 4, 4}, cg{1, 1, 8};
  c8k.tiled = cqb.tiled = cob.tiled = true;
  // DSGB10_DRAFT1_GEMM=0: wq_b, wo_a and wo_b as the narrow pass's GEMV calls too (only the MoE and head wide)
  static const bool gemm = !getenv("DSGB10_DRAFT1_GEMM") || atoi(getenv("DSGB10_DRAFT1_GEMM")) != 0;
  static const bool use_rg = getenv("DSGB10_DRAFT1_RG") && atoi(getenv("DSGB10_DRAFT1_RG")) != 0;
  const int bstep = bchain_step_cfg();
  const int bcmode = bchain_mode_cfg();
  const bool use_bchain = bstep >= kDraftModel && ndb > bstep;
  const int jstep = jacobi_step_cfg();
  const bool use_jacobi = !use_bchain && jstep >= 5 && ndb > jstep;
  auto run_blocks = [&](int cur_nd, const int* slot_tab, int save_mh_mode = 0) {
    const int R = cur_nd * p.n;
    const bool rg = use_rg && R > dsk::kMaxRows && R <= 64;
    const bool wfp4 = wide_draft_fp4_on() && R > dsk::kMaxRows && (gemm || rg);
    for (int i = 0; i < kBlocks; ++i) {
      const BlockW& w = w_.b[i];
      bmix(b.bxa, R, w.attn_fn, w.attn_fn_all, w.attn_scale, w.attn_base, w.attn_norm, s);
      if (wfp4 && w.wq_a_fp4 && w.wkv_fp4) {
        gemm_fp8x4_bf16_wide(b.bxq, b.bxs, R, w.wq_a_fp4, w.wq_a_fp4_s, 320, kDim, bf(b.bqa_r), s);
        gemm_fp8x4_bf16_wide(b.bxq, b.bxs, R, w.wkv_fp4, w.wkv_fp4_s, 128, kDim, bf(b.bkvp_r), s);
      } else if (rg) {
        const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.bqa_r), 320}, {w.wkv, w.wkv_s, bf(b.bkvp_r), 128}};
        dsk::gemv_fp8_rows(b.bxq, b.bxs, R, seg, 2, kDim, c8k, s);
      } else if (gemm) {
        const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.bqa_r), 320}, {w.wkv, w.wkv_s, bf(b.bkvp_r), 128}};
        dsk::gemm_fp8_p(b.bxq, b.bxs, R, seg, 2, kDim, s);
      } else {
        for (int r0 = 0; r0 < R; r0 += brows) {
          const int m = std::min(brows, R - r0);
          const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.bqa_r) + (size_t)r0 * 320, 320},
                                      {w.wkv, w.wkv_s, bf(b.bkvp_r) + (size_t)r0 * 128, 128}};
          dsk::gemv_fp8_multi(b.bxq + (size_t)r0 * kDim, b.bxs + (size_t)r0 * (kDim / 32), m, seg, 2, kDim, c8k, s);
        }
      }
      const GatherSeg g[2] = {{b.bqa_r, 320 * 2, b.bqa, kQLora * 2, 320 * 2, R},
                              {b.bkvp_r, 128 * 2, b.bkvp, 512 * 2, 128 * 2, R}};
      comm_->all_gather(g, 2, s);
      const int dp_step = cur_nd > 8 ? 8 : std::min(brows, 16);
      if (wide_draft_prep_on() && R > dsk::kMaxRows && (gemm || rg)) {
        attn::q_norm_act_quant(b.bqa, w.q_norm, b.bqq, b.bqs, R, s);
        attn::kv_write(b.bkvp, w.kv_norm, b.bpos, table_, win(i, slot_tab), nullptr, R, s);
      } else {
        for (int r0 = 0; r0 < R; r0 += dp_step) {
          const int m = std::min(dp_step, R - r0);
          attn::DecodePrep a;
          a.pos = b.bpos + r0, a.table = table_, a.qa = b.bqa + (size_t)r0 * kQLora, a.q_norm = w.q_norm;
          a.qq = b.bqq + (size_t)r0 * kQLora, a.qs = b.bqs + (size_t)r0 * (kQLora / 32);
          a.kv_pre = b.bkvp + (size_t)r0 * 512, a.kv_norm = w.kv_norm, a.win = win(i, slot_tab + r0);
          attn::decode_prep(a, m, true, s);
        }
      }
      if (wfp4 && w.wq_b_fp4) {
        gemm_fp8x4_bf16_wide(b.bqq, b.bqs, R, w.wq_b_fp4, w.wq_b_fp4_s, 8192, kQLora, bf(b.bqb), s);
      } else if (rg) {
        const dsk::Fp8Seg qb{w.wq_b, w.wq_b_s, bf(b.bqb), 8192};
        dsk::gemv_fp8_rows(b.bqq, b.bqs, R, &qb, 1, kQLora, cqb, s);
      } else if (gemm) {
        const dsk::Fp8Seg qb{w.wq_b, w.wq_b_s, bf(b.bqb), 8192};
        dsk::gemm_fp8_p(b.bqq, b.bqs, R, &qb, 1, kQLora, s);
      } else {
        for (int r0 = 0; r0 < R; r0 += dp_step)
          dsk::gemv_fp8(b.bqq + (size_t)r0 * kQLora, b.bqs + (size_t)r0 * (kQLora / 32), std::min(dp_step, R - r0),
                        w.wq_b, w.wq_b_s, 8192, kQLora, bf(b.bqb) + (size_t)r0 * 8192, cqb, s);
      }
      const int dsp_sp = R >= 48 ? 1 : std::max(1, std::min(kSplits, (96 + R - 1) / R));
      attn::sparse_attn(b.bqb, b.bpos, {b.blo, b.bhi}, R, table_, win(i, slot_tab), attn::Compressed{}, nullptr, 0,
                        w.sink, b.bo, dsp_sp, {b.bso, b.bsml, kSplits}, s, true);
      if (rg) {
        dsk::gemv_woa_rows(bf(b.bo), R, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, cw, s, b.boq, b.bos);
        if (wfp4 && w.wo_b_fp4) {
          gemm_fp8x4_bf16_wide(b.boq, b.bos, R, w.wo_b_fp4, w.wo_b_fp4_s, kDim, 2048, bf(b.bpart), s);
        } else {
          const dsk::Fp8Seg ob{w.wo_b, w.wo_b_s, bf(b.bpart), kDim};
          dsk::gemv_fp8_rows(b.boq, b.bos, R, &ob, 1, 2048, cob, s);
        }
      } else if (gemm) {
        dsk::gemm_woa_p(bf(b.bo), R, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, b.boq, b.bos, s);
        if (wfp4 && w.wo_b_fp4) {
          gemm_fp8x4_bf16_wide(b.boq, b.bos, R, w.wo_b_fp4, w.wo_b_fp4_s, kDim, 2048, bf(b.bpart), s);
        } else {
          const dsk::Fp8Seg ob{w.wo_b, w.wo_b_s, bf(b.bpart), kDim};
          dsk::gemm_fp8_p(b.boq, b.bos, R, &ob, 1, 2048, s);
        }
      } else {
        for (int r0 = 0; r0 < R; r0 += dp_step) {
          const int m = std::min(dp_step, R - r0);
          dsk::gemv_woa(bf(b.bo) + (size_t)r0 * 8192, m, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, cw, false, s,
                        b.boq + (size_t)r0 * 2048, b.bos + (size_t)r0 * (2048 / 32));
          dsk::gemv_fp8(b.boq + (size_t)r0 * 2048, b.bos + (size_t)r0 * (2048 / 32), m, w.wo_b, w.wo_b_s, kDim, 2048,
                        bf(b.bpart) + (size_t)r0 * kDim, cob, s);
        }
      }
      if (!comm_->all_reduce_hc(b.bpart, false, R, b.bxa, b.bpost, b.bcomb, b.bxb, s)) {
        comm_->all_reduce(b.bpart, false, b.bsub, (size_t)R * kDim, s);
        attn::hc_post(b.bsub, b.bxa, b.bpost, b.bcomb, R, b.bxb, s, true);
      }
      bmix(b.bxb, R, w.ffn_fn, w.ffn_fn_all, w.ffn_scale, w.ffn_base, w.ffn_norm, s);
      if (!w.gate_all) die("dspark::Draft: the wide pass needs the whole router (gate_all)");
      if (wfp4 && gemm && w.gate_fp8) {
        dsk::gemm_fp8w_f32_p(bf(b.by), R, w.gate_fp8, w.gate_fp8_s, kExperts, kDim, b.blg, s);
      } else if (rg) {
        dsk::gemv_bf16_rows(bf(b.by), R, w.gate_all, kExperts, kDim, b.blg, cg, s);
      } else if (gemm) {
        dsk::gemm_bf16_p(bf(b.by), R, w.gate_all, kExperts, kDim, b.blg, s);
      } else {
        for (int r0 = 0; r0 < R; r0 += dp_step)
          dsk::gemv_bf16(bf(b.by) + (size_t)r0 * kDim, std::min(dp_step, R - r0), w.gate_all, kExperts, kDim,
                         b.blg + (size_t)r0 * kExperts, nullptr, cg, false, s);
      }
      const DraftOea doea = draft_oea_cfg();
      if (doea.k0 > 0)
        launch(router3_oea_kernel, dim3(1), dim3(512), 0, s, true, R, doea.k0, doea.kp, (const float*)b.blg,
               w.gate_bias, b.bidx, b.bwts, true);
      else
        launch(router3_kernel<true>, dim3(p.n), dim3(32 * cur_nd), 0, s, true, (const float*)b.blg, w.gate_bias, b.bidx,
               b.bwts, true);
      dsk::moe_prefill(b.bxq, b.bxs, R, b.bidx, b.bwts, kExperts, w.moe, b.bpws, b.bymoe, s);
      if (!comm_->all_reduce_hc(b.bymoe, true, R, b.bxb, b.bpost, b.bcomb, b.bxa, s)) {
        comm_->all_reduce(b.bymoe, true, b.bsub, (size_t)R * kDim, s);
        attn::hc_post(b.bsub, b.bxb, b.bpost, b.bcomb, R, b.bxa, s, true);
      }
      if (save_mh_mode == 1) main_hidden(b.bxa, R, i, b.bchain_mh, true, s);
      else if (save_mh_mode == 3 && i >= 1) main_hidden(b.bxa, R, i - 1, b.bchain_mh, true, s);
    }
  };
  if (use_bchain) {
    dsk::GemvCfg c8_mp{1, 1, 16};
    c8_mp.tiled = true;
    for (int j0 = 0; j0 < ndb;) {
      const int cur_bw = std::min(bstep, ndb - j0);
      const bool has_next = (j0 + cur_bw < ndb);
      const int R_blk = cur_bw * p.n;
      launch(draft_prep_bchain_batch_kernel, dim3(cur_bw, p.n), dim3(kDim / 8), 0, s, true, j0, cur_bw, ndb, p.ent,
             p.tok, p.tok_stride, p.slot, (const int*)b.bstart, (const Cand*)b.bgcand,
             top2_cfg_.on ? (const Cand2*)b.bgcand2 : (const Cand2*)nullptr, w_.embed, b.bxa, b.bpos, b.blo, b.bhi,
             b.bslot, b.bpre, b.bids);
      run_blocks(cur_bw, b.bslot, has_next ? bcmode : 0);
      draft_batch_head(p, R_blk, s, j0, j0 + cur_bw, true);
      if (has_next) {
        const uint16_t* hx_src = (j0 == 0 && j0 + cur_bw == ndb) ? b.bhx : b.bsub;
        if (bcmode == 2)
          launch(bchain_copy_hx_slot_kernel, dim3(1, R_blk), dim3(kDim / 8), 0, s, true, hx_src, 7, b.bchain_mh);
        else if (bcmode == 3)
          launch(bchain_copy_hx_slot_kernel, dim3(1, R_blk), dim3(kDim / 8), 0, s, true, hx_src, 4, b.bchain_mh);
        launch(bchain_quant_mh_kernel, dim3(kMainK / 256, R_blk), dim3(256), 0, s, true,
               (const uint16_t*)b.bchain_mh, b.ahq, b.ahs);
        if (w_.main_proj_fp4 && R_blk <= dsk::kMaxRows) {
          dsk::gemv_fp8x4_bf16(b.ahq, b.ahs, R_blk, w_.main_proj_fp4, w_.main_proj_fp4_s, kDim / kRanks, kMainK,
                               bf(b.amp_r), dsk::GemvCfg{1, 1, 16}, s);
        } else if (w_.main_proj_fp4 && wide_draft_fp4_on()) {
          gemm_fp8x4_bf16_wide(b.ahq, b.ahs, R_blk, w_.main_proj_fp4, w_.main_proj_fp4_s, kDim / kRanks, kMainK,
                               bf(b.amp_r), s);
        } else if (R_blk <= dsk::kMaxRows) {
          dsk::gemv_fp8(b.ahq, b.ahs, R_blk, w_.main_proj, w_.main_proj_s, kDim / kRanks, kMainK, bf(b.amp_r), c8_mp,
                        s);
        } else {
          const dsk::Fp8Seg mp_seg{w_.main_proj, w_.main_proj_s, bf(b.amp_r), kDim / kRanks};
          dsk::gemm_fp8_p(b.ahq, b.ahs, R_blk, &mp_seg, 1, kMainK, s);
        }
        const GatherSeg gmp{b.amp_r, 1280 * 2, b.amp, kDim * 2, 1280 * 2, R_blk};
        comm_->all_gather(&gmp, 1, s);
        dsk::rmsnorm(bf(b.amp), bf(w_.main_norm), R_blk, kDim, kEps, bf(b.amx), b.amx_q, b.amx_s, s);
        dsk::Fp8Seg seg_kv[kBlocks];
        GatherSeg gk[kBlocks];
        for (int i = 0; i < kBlocks; ++i) {
          uint16_t *part_kv = b.amkv_r + (size_t)i * R_blk * 128, *full_kv = b.amkv + (size_t)i * R_blk * 512;
          seg_kv[i] = {w_.b[i].wkv, w_.b[i].wkv_s, bf(part_kv), 128};
          gk[i] = {part_kv, 128 * 2, full_kv, 512 * 2, 128 * 2, R_blk};
        }
        if (R_blk <= dsk::kMaxRows) {
          dsk::gemv_fp8_multi(b.amx_q, b.amx_s, R_blk, seg_kv, kBlocks, kDim, c8k, s);
        } else {
          dsk::gemm_fp8_p(b.amx_q, b.amx_s, R_blk, seg_kv, kBlocks, kDim, s);
        }
        comm_->all_gather(gk, kBlocks, s);
        for (int i = 0; i < kBlocks; ++i)
          attn::kv_write(b.amkv + (size_t)i * R_blk * 512, w_.b[i].kv_norm, b.bpos, table_, win(i, b.bslot), nullptr,
                         R_blk, s);
      }
      j0 += cur_bw;
    }
    return;
  }
  if (use_jacobi) {
    for (int j0 = 0; j0 < ndb;) {
      const int step_w = (j0 == 0) ? jstep : (jstep + 1);
      const int j1 = (ndb - j0 <= step_w + 1) ? ndb : (j0 + step_w);
      const int cur_nd = j1, rem = j1 - j0;
      launch(draft_prep_jacobi_batch_kernel, dim3(cur_nd, p.n), dim3(kDim / 8), 0, s, true, j0, cur_nd, ndb, p.ent,
             p.tok, p.tok_stride, p.slot, (const int*)b.bstart, (const Cand*)b.bgcand,
             top2_cfg_.on ? (const Cand2*)b.bgcand2 : (const Cand2*)nullptr, w_.embed, b.bxa, b.bpos, b.blo,
             b.bhi, b.bslot, b.bpre, b.bids);
      run_blocks(cur_nd, b.bslot);
      draft_batch_head(p, rem * p.n, s, j0, j1);
      j0 = j1;
    }
    return;
  }
  launch(draft_prep_batch_kernel, dim3(ndb, p.n), dim3(kDim / 8), 0, s, true, p.ent, p.tok, p.tok_stride,
         (const int*)b.bstart, w_.embed, b.bxa, b.bpos, b.blo, b.bhi, b.bpre, b.bids);
  run_blocks(ndb, p.slot);
  draft_batch_head(p, ndb * p.n, s);
}

// ---- EXPERIMENT, bench only: the probe --------------------------------------------------------------------------

void Draft::enable_probe() {
  Buf& b = *b_;
  if (b.probe_arena) return;
  size_t off = 0;
  char* base = nullptr;
  auto take = [&](auto*& p, size_t bytes) {
    off = (off + 255) / 256 * 256;
    p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base ? base + off : nullptr);
    off += bytes;
  };
  for (int pass = 0; pass < 2; ++pass) {
    off = 0;
    take(b.pr_forced, kIdsStride * 4), take(b.pr_ids, kIdsStride * 4), take(b.pr_dl, (size_t)kDraft * kVocabRank * 4);
    take(b.pr_conf, kConfStride * 4), take(b.pr_rec, kProbeBytes), take(b.pr_grec, kRanks * kProbeBytes);
    take(b.pr_emb, kDraft * kMarkov * 2), take(b.pr_cand, kIdsStride * sizeof(Cand)), take(b.pr_out, sizeof(ProbeOut));
    if (pass == 0) {
      CUDA_CHECK(cudaMalloc(&b.probe_arena, off));
      CUDA_CHECK(cudaMemset(b.probe_arena, 0, off));
      base = static_cast<char*>(b.probe_arena);
    }
  }
}

const ProbeOut* Draft::probe_out() const { return b_->pr_out; }

// The Markov chain along the path into the probe's own buffers (the CTA candidates and the counter are
// draft()'s scratch, free again once its chain is done), then each rank's record, gathered, merged.
void Draft::probe(const int* path, cudaStream_t s) {
  Buf& b = *b_;
  if (!b.probe_arena) die("dspark::Draft: probe() before enable_probe()");
  const int vbase = kVocabRank * rank_;
  launch(probe_prep_kernel, dim3(1), dim3(32), 0, s, true, (const int*)ids_, path, b.pr_forced);
  const int nd = draft_rows();
  for (int j = 0; j < nd; ++j)
    launch(w_.markov8 ? markov_kernel<true, false> : markov_kernel<false, false>, dim3(kMarkovCtas), dim3(256), 0, s,
           true, j, (const int*)ids_, (const Cand*)b.gcand, (const int*)b.pr_forced, w_.markov_embed,
           w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.logits, b.pr_dl, nullptr,
           b.pr_emb, b.cta, b.pr_cand, b.counter, vbase, (const int*)nullptr, (const NoiseSamp*)nullptr,
           (const int*)nullptr, CoupleTd{}, (CfStat*)nullptr, (float*)nullptr, 0, 0);
  launch(probe_topk_kernel, dim3(nd), dim3(1024), 0, s, true, (const float*)b.pr_dl, path, vbase, b.pr_rec);
  launch(conf_kernel<false>, dim3(1), dim3(32 * nd), 0, s, true, (const uint16_t*)b.hx, (const uint16_t*)b.pr_emb,
         w_.conf, (const Cand*)b.pr_cand, b.pr_ids, b.pr_conf, (const int*)nullptr, (const NoiseSamp*)nullptr, 1.f, 0.f);
  const GatherSeg g{b.pr_rec, kProbeBytes, b.pr_grec, kProbeBytes, kProbeBytes, 1};
  comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of the ranks' probe records
  launch(probe_merge_kernel, dim3(1), dim3(32), 0, s, true, (const float*)b.pr_grec, path, (const float*)b.pr_conf,
         b.pr_out);
}

void run_markov_legacy_batch_fp8(int j, int n_ents, const int* ids, const Cand* gcand, const uint16_t* membed,
                                 const uint8_t* mhead, const uint8_t* mscale, const float* logits, float* dl,
                                 uint16_t* emb, Cand* cta, Cand* cand, unsigned* counter, int vbase, const int* ent,
                                 const NoiseSamp* nz, const int* start, CoupleTd ctd, int vrows, cudaStream_t s) {
  if (vrows < 64 || vrows > kVocabRank || vrows % 64) die("run_markov_legacy_batch_fp8: vrows=%d", vrows);
  launch(markov_kernel<true, true>, dim3(vrows / 64, n_ents), dim3(256), 0, s, false, j, ids, gcand,
         (const int*)nullptr, membed, mhead, mscale, logits, dl, (float*)nullptr, emb, cta, cand, counter, vbase, ent,
         nz, start, ctd, (CfStat*)nullptr, (float*)nullptr, 0, 0);
}

void run_markov_fixed_batch_fp8(int j, int Q, const int* ids, const Cand* gcand, const uint16_t* membed,
                                const uint8_t* mhead, const uint8_t* mscale, const float* logits, float* dl,
                                uint16_t* emb, Cand* cta, Cand* cand, unsigned* counter, int vbase, const int* ent,
                                const NoiseSamp* nz, const int* start, CoupleTd ctd, int vrows, cudaStream_t s) {
  if (vrows < 64 || vrows > kVocabRank || vrows % 64) die("run_markov_fixed_batch_fp8: vrows=%d", vrows);
  if (Q == 2)
    launch(markov_batch_fixed<2, false>, dim3(vrows / 64), dim3(256), 0, s, false, j, ids, gcand,
           (const Cand2*)nullptr, membed, mhead, mscale, logits, dl, emb, cta, cand, counter, vbase, ent, nz, start,
           ctd, (const NoiseSamp*)nullptr, Top2Cfg{});
  else if (Q == 3)
    launch(markov_batch_fixed<3, false>, dim3(vrows / 64), dim3(256), 0, s, false, j, ids, gcand,
           (const Cand2*)nullptr, membed, mhead, mscale, logits, dl, emb, cta, cand, counter, vbase, ent, nz, start,
           ctd, (const NoiseSamp*)nullptr, Top2Cfg{});
  else if (Q == 4)
    launch(markov_batch_fixed<4, false>, dim3(vrows / 64), dim3(256), 0, s, false, j, ids, gcand,
           (const Cand2*)nullptr, membed, mhead, mscale, logits, dl, emb, cta, cand, counter, vbase, ent, nz, start,
           ctd, (const NoiseSamp*)nullptr, Top2Cfg{});
  else
    die("run_markov_fixed_batch_fp8: Q=%d (expected 2, 3, 4)", Q);
}

void run_markov_fixed_top2_batch_fp8(int j, int Q, const int* ids, const Cand2* gcand, const Cand2* graw4,
                                     const uint16_t* membed, const uint8_t* mhead, const uint8_t* mscale,
                                     const float* logits, float* dl, uint16_t* emb, Cand2* cta, Cand2* cand,
                                     unsigned* counter, int vbase, const int* ent, const NoiseSamp* nz,
                                     const int* start, CoupleTd ctd, const NoiseSamp* t2_nz, Top2Cfg t2, int vrows,
                                     cudaStream_t s) {
  if (vrows < 64 || vrows > kVocabRank || vrows % 64) die("run_markov_fixed_top2_batch_fp8: vrows=%d", vrows);
  if (Q == 2)
    launch(markov_batch_fixed<2, true>, dim3(vrows / 64), dim3(256), 0, s, false, j, ids, gcand, graw4, membed, mhead,
           mscale, logits, dl, emb, cta, cand, counter, vbase, ent, nz, start, ctd, t2_nz, t2);
  else if (Q == 3)
    launch(markov_batch_fixed<3, true>, dim3(vrows / 64), dim3(256), 0, s, false, j, ids, gcand, graw4, membed, mhead,
           mscale, logits, dl, emb, cta, cand, counter, vbase, ent, nz, start, ctd, t2_nz, t2);
  else if (Q == 4)
    launch(markov_batch_fixed<4, true>, dim3(vrows / 64), dim3(256), 0, s, false, j, ids, gcand, graw4, membed, mhead,
           mscale, logits, dl, emb, cta, cand, counter, vbase, ent, nz, start, ctd, t2_nz, t2);
  else
    die("run_markov_fixed_top2_batch_fp8: Q=%d (expected 2, 3, 4)", Q);
}

int head4_max_r_cfg() { return head4_max_r(); }

}  // namespace dspark
