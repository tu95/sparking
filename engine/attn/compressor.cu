// The compressor of the kv-source layers: projections, pooling, norm, and the two things each
// completed entry produces (an index key for the indexer and an fp4 KV entry for attention).
#include "attn/attn.h"
#include "attn/attn_common.cuh"
#include "attn/compressor.cuh"
#include "common/check.h"

namespace attn {
namespace {

// One 128-thread CTA per row (compressor.cuh emit_row), into the row's session's state.
__global__ void __launch_bounds__(128) emit_kernel(const float* kv, const float* score, const int* pos, int rows,
                                                   CompressorWeights w, CompressorCarry carry, const float2* table,
                                                   Compressed ckv, IndexKeys ik, uint16_t* dbg_latent, int dbg_base,
                                                   const int* nrows, int row_base, const TreeMeta* tree) {
  const int r = blockIdx.x;
  if (nrows && r >= *nrows - row_base) return;  // wide64: a pad row
  emit_row(r, r > 0 && same_session(carry.slot, r - 1, r), kv, score, pos, w, carry_at(carry, r), table, ckv_at(ckv, r),
           ik_at(ik, r), dbg_latent, dbg_base, tree, ckv_scratch_rel(ckv, r), ik_scratch_rel(ik, r));
}

// keep the last (up to) 16 rows' ratio-2 projections, by position
__global__ void carry_kernel(const float* kv, const float* score, const int* pos, int rows, CompressorCarry carry,
                             const int* nrows, int row_base, const TreeMeta* tree) {
  if (nrows) rows = min(rows, *nrows - row_base);  // wide64: the real rows only (the last 16 of them)
  int r = rows - 1 - blockIdx.x;
  if (r < 0) return;
  carry_row(r, kv, score, pos, carry_at(carry, r), tree);
}

__device__ __forceinline__ uint32_t comp_scale_word_max(uint32_t w) {
  uint32_t m = 0u;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const uint32_t s = (w >> (8 * b)) & 0xFFu;
    m = max(m, s < 160u ? s : 255u);
  }
  return m;
}

// Strictly ordered after emit_kernel on the same stream (launched only when ik.max_ksc != nullptr).
// 1 warp per row: when a row completes page pg = j >> 6 ((j & 63) == 63), computes exact 64-key max ue8m0 scale.
__global__ void __launch_bounds__(128) finalize_max_ksc_kernel(const int* pos, int rows, int ratio, IndexKeys ik,
                                                               const int* nrows, int row_base, const TreeMeta* tree) {
  if (tree && tree->on) return;  // DDTree writes scratch only; k_tree_commit finalizes max_ksc on commit
  const int r = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int eff_rows = nrows ? min(rows, *nrows - row_base) : rows;
  if (r >= eff_rows) return;
  const int p = pos[r];
  if ((p + 1) % ratio != 0) return;
  const int j = p / ratio;
  if ((j & 63) != 63) return;
  const IndexKeys rik = ik_at(ik, r);
  if (!rik.max_ksc) return;
  const int pg = j >> 6;
  const uint32_t* sc32 = reinterpret_cast<const uint32_t*>(rik.sc) + (size_t)pg * 64;
  uint32_t m = max(comp_scale_word_max(__ldg(sc32 + lane)), comp_scale_word_max(__ldg(sc32 + lane + 32)));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (lane == 0) rik.max_ksc[pg] = (uint8_t)m;
}

}  // namespace

void compressor_project(const uint16_t* x, const CompressorWeights& w, float* kv, float* score, int rows,
                        cudaStream_t s) {
  gemv_bf16(x, rows, kDim, w.wkv, w.wgate, kHead, w.ratio > 1 ? 2 * kHead : kHead, kv, score, w.ratio == 1, s);
}

void compressor_emit(const float* kv, const float* score, const int* pos, int rows, const CompressorWeights& w,
                     CompressorCarry carry, const float2* table, Compressed ckv, IndexKeys ik,
                     uint16_t* debug_latent, int debug_base, cudaStream_t s, const int* nrows, int row_base,
                     const TreeMeta* tree) {
  // the carry keeps a call's last 16 rows, so with session slots every row (no two rows of a session on one slot)
  if (carry.slot && rows > 16) die("compressor_emit: %d rows with session slots", rows);
  check_slots(carry, "compressor_emit");
  check_slots(ckv, "compressor_emit");
  check_slots(ik, "compressor_emit");
  emit_kernel<<<rows, 128, 0, s>>>(kv, score, pos, rows, w, carry, table, ckv, ik, debug_latent, debug_base, nrows,
                                   row_base, tree);
  CUDA_CHECK(cudaGetLastError());
  if (ik.max_ksc && rows > 0) {
    finalize_max_ksc_kernel<<<(rows + 3) / 4, 128, 0, s>>>(pos, rows, w.ratio, ik, nrows, row_base, tree);
    CUDA_CHECK(cudaGetLastError());
  }
  if (w.ratio > 1) {
    carry_kernel<<<rows < 16 ? rows : 16, 128, 0, s>>>(kv, score, pos, rows, carry, nrows, row_base, tree);
    CUDA_CHECK(cudaGetLastError());
  }
}

}  // namespace attn
