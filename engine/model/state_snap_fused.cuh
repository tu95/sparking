// Single-launch fused state snapshot / restore kernels (DSGB10_FUSED_SNAP=1, default 0).
//
// Replaces 86..172 separate cudaMemcpyAsync launches in state_snap / state_restore and 94 separate
// cudaMemcpyAsync launches in state_snap_end / state_restore_end with ONE kernel launch:
//   - 1 CTA (256 threads) per segment -> 86 CTAs (window snap/restore) or 94 CTAs (end snap/restore).
//   - By-value parameter tables (< 2 KB) fit inside CUDA's 4 KB / 32 KB constant parameter bank:
//     zero device allocation, zero H2D staging races, zero memory leaks, 100% CUDA Graph safe.
//   - Vectorized 16B (uint4) 4-way unrolled bulk copy for aligned regions, with exact handling for
//     arbitrary unaligned leading/tail bytes and mutually misaligned pointers -> 0-byte diff vs cudaMemcpyAsync.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>

#include "common/check.h"

namespace model::detail {

inline bool fused_snap_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("DSGB10_FUSED_SNAP");
    return e && *e && std::atoi(e) != 0;
  }();
  return on;
}

// 40 layers * 2 (ring_kv + ring_sc) + 4 kv_slots * 2 (carry_kv + carry_sc) + 3 dspark blocks * 2 (kv + sc) = 94 <= 96.
inline constexpr int kSnapFusedMaxSegs = 96;
inline constexpr int kSnapFusedThreads = 256;

// Linear multi-segment D2D copy descriptor passed by value to k_state_snap_fused (1,928 bytes < 2 KB).
struct SnapCopyTable {
  uint8_t* dst[kSnapFusedMaxSegs];
  const uint8_t* src[kSnapFusedMaxSegs];
  uint32_t nbytes[kSnapFusedMaxSegs];
  int count;
};
static_assert(sizeof(SnapCopyTable) <= 2048, "SnapCopyTable must fit within 2 KB CUDA kernel parameter budget");

// Ring-wrapping multi-segment D2D copy descriptor passed by value to k_state_ring_snap_fused (1,928 bytes < 2 KB).
// Handles both contiguous (slot0 + n <= kRing) and ring-wrapped (slot0 + n > kRing) windows in ONE launch.
struct SnapRingTable {
  uint8_t* ring[kSnapFusedMaxSegs];
  uint8_t* lin[kSnapFusedMaxSegs];
  uint32_t row_bytes[kSnapFusedMaxSegs];
  int count;
};
static_assert(sizeof(SnapRingTable) <= 2048, "SnapRingTable must fit within 2 KB CUDA kernel parameter budget");

#ifdef __CUDACC__

// Exact byte copy for one non-overlapping segment across one CTA (256 threads).
// Handles aligned 16B bulk (4-way unrolled uint4), co-aligned leading/tail bytes, 4B co-aligned fallback,
// and arbitrary byte misalignment with 0-byte difference vs cudaMemcpyAsync.
__device__ __forceinline__ void snap_copy_bytes_cta(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src,
                                                    size_t nbytes) {
  if (nbytes == 0) return;
  const uintptr_t da = reinterpret_cast<uintptr_t>(dst);
  const uintptr_t sa = reinterpret_cast<uintptr_t>(src);
  const size_t tid = (size_t)threadIdx.x;
  const size_t stride = (size_t)blockDim.x;

  if (((da ^ sa) & 15u) == 0u && nbytes >= 16u) {
    const size_t head = (16u - (da & 15u)) & 15u;  // 0..15 < nbytes
    if (tid < head) dst[tid] = src[tid];
    uint8_t* d_al = dst + head;
    const uint8_t* s_al = src + head;
    const size_t rem = nbytes - head;
    const size_t nvec = rem >> 4;
    uint4* d4 = reinterpret_cast<uint4*>(d_al);
    const uint4* s4 = reinterpret_cast<const uint4*>(s_al);
    size_t i = tid;
    for (; i + 3 * stride < nvec; i += 4 * stride) {
      const uint4 v0 = s4[i];
      const uint4 v1 = s4[i + stride];
      const uint4 v2 = s4[i + 2 * stride];
      const uint4 v3 = s4[i + 3 * stride];
      d4[i] = v0;
      d4[i + stride] = v1;
      d4[i + 2 * stride] = v2;
      d4[i + 3 * stride] = v3;
    }
    for (; i < nvec; i += stride) d4[i] = s4[i];
    const size_t tail_off = nvec << 4;
    for (size_t t = tail_off + tid; t < rem; t += stride) d_al[t] = s_al[t];
  } else if (((da ^ sa) & 3u) == 0u && nbytes >= 4u) {
    const size_t head = (4u - (da & 3u)) & 3u;  // 0..3 < nbytes
    if (tid < head) dst[tid] = src[tid];
    uint8_t* d_al = dst + head;
    const uint8_t* s_al = src + head;
    const size_t rem = nbytes - head;
    const size_t nvec = rem >> 2;
    uint32_t* d1 = reinterpret_cast<uint32_t*>(d_al);
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(s_al);
    for (size_t i = tid; i < nvec; i += stride) d1[i] = s1[i];
    const size_t tail_off = nvec << 2;
    for (size_t t = tail_off + tid; t < rem; t += stride) d_al[t] = s_al[t];
  } else {
    for (size_t i = tid; i < nbytes; i += stride) dst[i] = src[i];
  }
}

static __global__ void __launch_bounds__(kSnapFusedThreads) k_state_snap_fused(SnapCopyTable tbl) {
  const int seg = (int)blockIdx.x;
  if (seg >= tbl.count) return;
  snap_copy_bytes_cta(tbl.dst[seg], tbl.src[seg], (size_t)tbl.nbytes[seg]);
}

static __global__ void __launch_bounds__(kSnapFusedThreads)
    k_state_ring_snap_fused(SnapRingTable tbl, uint32_t slot0, uint32_t n1, uint32_t n2, int to_lin) {
  const int seg = (int)blockIdx.x;
  if (seg >= tbl.count) return;
  uint8_t* const ring = tbl.ring[seg];
  uint8_t* const lin = tbl.lin[seg];
  const size_t rb = (size_t)tbl.row_bytes[seg];
  const size_t len1 = (size_t)n1 * rb;
  uint8_t* const ring1 = ring + (size_t)slot0 * rb;
  if (to_lin) snap_copy_bytes_cta(lin, ring1, len1);
  else snap_copy_bytes_cta(ring1, lin, len1);
  if (n2 > 0u) {
    const size_t len2 = (size_t)n2 * rb;
    uint8_t* const lin2 = lin + len1;
    if (to_lin) snap_copy_bytes_cta(lin2, ring, len2);
    else snap_copy_bytes_cta(ring, lin2, len2);
  }
}

inline void launch_state_snap_fused(const SnapCopyTable& tbl, cudaStream_t st) {
  if (tbl.count <= 0) return;
  k_state_snap_fused<<<tbl.count, kSnapFusedThreads, 0, st>>>(tbl);
  CUDA_CHECK(cudaGetLastError());
}

// Copies positions [p0, p1) (with 0 < p1 - p0 <= ring_cap, power-of-2 ring_cap) between every (ring, lin) pair in tbl.
inline void launch_state_ring_snap_fused(const SnapRingTable& tbl, int p0, int p1, int ring_cap, bool to_lin,
                                         cudaStream_t st) {
  if (tbl.count <= 0 || p1 <= p0) return;
  if (ring_cap <= 0 || (ring_cap & (ring_cap - 1)) != 0 || p1 - p0 > ring_cap)
    die("state_snap_fused: invalid ring window [%d, %d) for cap %d", p0, p1, ring_cap);
  const int total = p1 - p0;
  const uint32_t slot0 = (uint32_t)p0 & (uint32_t)(ring_cap - 1);
  const uint32_t n1 = (uint32_t)std::min(total, ring_cap - (int)slot0);
  const uint32_t n2 = (uint32_t)(total - (int)n1);
  k_state_ring_snap_fused<<<tbl.count, kSnapFusedThreads, 0, st>>>(tbl, slot0, n1, n2, to_lin ? 1 : 0);
  CUDA_CHECK(cudaGetLastError());
}

struct SnapCopyBatch {
  SnapCopyTable tbl{};
  void add(void* dst, const void* src, size_t nbytes, cudaStream_t st) {
    if (nbytes == 0) return;
    if (tbl.count == kSnapFusedMaxSegs) flush(st);
    tbl.dst[tbl.count] = static_cast<uint8_t*>(dst);
    tbl.src[tbl.count] = static_cast<const uint8_t*>(src);
    tbl.nbytes[tbl.count] = static_cast<uint32_t>(nbytes);
    ++tbl.count;
  }
  void flush(cudaStream_t st) {
    if (tbl.count > 0) {
      launch_state_snap_fused(tbl, st);
      tbl.count = 0;
    }
  }
};

struct SnapRingBatch {
  SnapRingTable tbl{};
  void add(uint8_t* ring, uint8_t* lin, size_t row_bytes, int p0, int p1, int ring_cap, bool to_lin, cudaStream_t st) {
    if (row_bytes == 0 || p1 <= p0) return;
    if (tbl.count == kSnapFusedMaxSegs) flush(p0, p1, ring_cap, to_lin, st);
    tbl.ring[tbl.count] = ring;
    tbl.lin[tbl.count] = lin;
    tbl.row_bytes[tbl.count] = static_cast<uint32_t>(row_bytes);
    ++tbl.count;
  }
  void flush(int p0, int p1, int ring_cap, bool to_lin, cudaStream_t st) {
    if (tbl.count > 0) {
      launch_state_ring_snap_fused(tbl, p0, p1, ring_cap, to_lin, st);
      tbl.count = 0;
    }
  }
};

#endif  // __CUDACC__

}  // namespace model::detail
