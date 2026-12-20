// Phase 4C Lossless 4-Turn Agent Latency & Pipeline Bubble Eliminator GPU Verification (< 35 MiB VRAM):
//   Suite 1: Exact 40-layer ring_kv/ring_sc + 3-block DSpark window state_snap & state_restore
//            (86 non-wrapping / 172 wrapping cudaMemcpyAsync vs 1-launch k_state_ring_snap_fused)
//            across boundary positions pos={128, 255, 256, 257, 300, 383, 1024, 1157} -> 0 byte diffs
//            + untouched out-of-window ring sentinel verification.
//   Suite 2: Exact state_snap_end & state_restore_end (40*2 rings + 4*2 carries + 3*2 dspark = 94 segs)
//            94 cudaMemcpyAsync vs 1-launch k_state_snap_fused -> 0 byte diffs.
//   Suite 3: Torture test of random sizes (1 B .. 65537 B), aligned / co-aligned / mutually misaligned
//            pointers, odd tail bytes, >96 segment auto-flush, odd-stride ring wrap, + canary guards -> 0 diffs.
//   Suite 4: Launch & GPU wall-clock latency microbenchmark:
//            86/172/94 separate cudaMemcpyAsync calls vs 1 fused launch.
//   Suite 5: CUDA Graph capture & replay safety for both k_state_ring_snap_fused and k_state_snap_fused -> 0 diffs.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <vector>

#include "common/check.h"
#include "model/config.h"
#include "model/state_snap_fused.cuh"

namespace {

using model::kHead;
using model::kKvSlots;
using model::kLayers;
using model::detail::SnapCopyBatch;
using model::detail::SnapCopyTable;
using model::detail::SnapRingBatch;
using model::detail::SnapRingTable;
using model::detail::kSnapFusedMaxSegs;
using model::detail::launch_state_ring_snap_fused;
using model::detail::launch_state_snap_fused;

constexpr int kRing = 256;
constexpr int kSnapRows = 128;
constexpr int kDsparkBlocks = 3;
constexpr size_t kSpecSlot = (size_t)kHead + kHead / 32;
constexpr size_t kSnapKv = (size_t)kSnapRows * kHead;
constexpr size_t kSnapSc = (size_t)kSnapRows * kHead / 32;
constexpr size_t kSnapBytes = (size_t)kLayers * (kSnapKv + kSnapSc);
constexpr size_t kSpecSnapBytes = (size_t)kDsparkBlocks * kSnapRows * kSpecSlot;
constexpr size_t kTotalSnapBytes = kSnapBytes + kSpecSnapBytes;
constexpr size_t kRingKvBytes = (size_t)kRing * kHead;
constexpr size_t kRingScBytes = (size_t)kRing * kHead / 32;
constexpr size_t kRingBytes = kRingKvBytes + kRingScBytes;
constexpr size_t kCarryHalfBytes = (size_t)16 * kHead * 4;
constexpr size_t kCarryBytes = kCarryHalfBytes * 2;
constexpr size_t kEndBytes = (size_t)kLayers * kRingBytes + (size_t)kKvSlots * kCarryBytes;
constexpr size_t kSpecEndBytes = (size_t)kDsparkBlocks * kRing * kSpecSlot;
constexpr size_t kTotalEndBytes = kEndBytes + kSpecEndBytes;

inline uint8_t* snap_kv(uint8_t* b, int L) { return b + (size_t)L * kSnapKv; }
inline uint8_t* snap_sc(uint8_t* b, int L) { return b + (size_t)kLayers * kSnapKv + (size_t)L * kSnapSc; }

uint64_t xorshift64(uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

void fill_random(std::vector<uint8_t>& v, uint64_t& rng) {
  size_t i = 0;
  for (; i + 8 <= v.size(); i += 8) {
    const uint64_t x = xorshift64(rng);
    std::memcpy(v.data() + i, &x, 8);
  }
  for (; i < v.size(); ++i) v[i] = (uint8_t)(xorshift64(rng) & 0xFFu);
}

uint8_t* dalloc_bytes(size_t n, int init_val = 0) {
  uint8_t* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n));
  CUDA_CHECK(cudaMemset(p, init_val, n));
  return p;
}

// Reference ring_rows identical to state.cu:624-632.
void ref_ring_rows(uint8_t* ring, uint8_t* lin, size_t row, int p0, int p1, bool to_lin, cudaStream_t st) {
  for (int q = p0; q < p1;) {
    const int slot = q & (kRing - 1);
    const int n = std::min(p1 - q, kRing - slot);
    uint8_t* r = ring + (size_t)slot * row;
    uint8_t* l = lin + (size_t)(q - p0) * row;
    CUDA_CHECK(cudaMemcpyAsync(to_lin ? l : r, to_lin ? r : l, (size_t)n * row, cudaMemcpyDeviceToDevice, st));
    q += n;
  }
}

size_t count_diffs(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  if (a.size() != b.size()) return std::max(a.size(), b.size());
  size_t diffs = 0;
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i] != b[i]) ++diffs;
  return diffs;
}

double now_us() {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ============================================================================
// Suite 1: 40-Layer + 3-DSpark Window Snapshot & Restore (86/172 segs -> 1)
// ============================================================================
int run_suite1_window_snap_restore(cudaStream_t st) {
  uint64_t rng = 0x4C00BEEF12345678ull;
  constexpr int kTotRings = kLayers + kDsparkBlocks;  // 43
  std::vector<uint8_t*> d_rkv_src(kTotRings), d_rsc_src(kTotRings);
  std::vector<uint8_t*> d_rkv_ref(kTotRings), d_rsc_ref(kTotRings);
  std::vector<uint8_t*> d_rkv_fus(kTotRings), d_rsc_fus(kTotRings);

  std::vector<uint8_t> h_kv(kRingKvBytes), h_sc(kRingScBytes);
  for (int i = 0; i < kTotRings; ++i) {
    d_rkv_src[i] = dalloc_bytes(kRingKvBytes);
    d_rsc_src[i] = dalloc_bytes(kRingScBytes);
    d_rkv_ref[i] = dalloc_bytes(kRingKvBytes);
    d_rsc_ref[i] = dalloc_bytes(kRingScBytes);
    d_rkv_fus[i] = dalloc_bytes(kRingKvBytes);
    d_rsc_fus[i] = dalloc_bytes(kRingScBytes);
    fill_random(h_kv, rng);
    fill_random(h_sc, rng);
    CUDA_CHECK(cudaMemcpy(d_rkv_src[i], h_kv.data(), kRingKvBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rsc_src[i], h_sc.data(), kRingScBytes, cudaMemcpyHostToDevice));
  }
  uint8_t* d_snap_ref = dalloc_bytes(kTotalSnapBytes, 0xAA);
  uint8_t* d_snap_fus = dalloc_bytes(kTotalSnapBytes, 0x55);

  const int test_pos[] = {128, 255, 256, 257, 300, 383, 1024, 1157};
  std::vector<uint8_t> h_snap_ref(kTotalSnapBytes), h_snap_fus(kTotalSnapBytes);
  std::vector<uint8_t> h_out_ref(kRingKvBytes), h_out_fus(kRingKvBytes);
  std::vector<uint8_t> h_sc_ref(kRingScBytes), h_sc_fus(kRingScBytes);

  int fails = 0;
  for (int pos : test_pos) {
    const int p0 = pos - kSnapRows;
    // Poison snapshots with distinct bytes first
    CUDA_CHECK(cudaMemsetAsync(d_snap_ref, 0xA5, kTotalSnapBytes, st));
    CUDA_CHECK(cudaMemsetAsync(d_snap_fus, 0x5A, kTotalSnapBytes, st));

    // Reference state_snap (86 or 172 cudaMemcpyAsync calls)
    for (int L = 0; L < kLayers; ++L) {
      ref_ring_rows(d_rkv_src[L], snap_kv(d_snap_ref, L), kHead, p0, pos, true, st);
      ref_ring_rows(d_rsc_src[L], snap_sc(d_snap_ref, L), kHead / 32, p0, pos, true, st);
    }
    for (int k = 0; k < kDsparkBlocks; ++k) {
      uint8_t* kv = d_snap_ref + kSnapBytes + (size_t)k * kSnapRows * kSpecSlot;
      uint8_t* sc = kv + (size_t)kSnapRows * kHead;
      ref_ring_rows(d_rkv_src[kLayers + k], kv, kHead, p0, pos, true, st);
      ref_ring_rows(d_rsc_src[kLayers + k], sc, kHead / 32, p0, pos, true, st);
    }

    // Fused state_snap (1 launch)
    {
      SnapRingBatch batch;
      for (int L = 0; L < kLayers; ++L) {
        batch.add(d_rkv_src[L], snap_kv(d_snap_fus, L), kHead, p0, pos, kRing, true, st);
        batch.add(d_rsc_src[L], snap_sc(d_snap_fus, L), kHead / 32, p0, pos, kRing, true, st);
      }
      for (int k = 0; k < kDsparkBlocks; ++k) {
        uint8_t* kv = d_snap_fus + kSnapBytes + (size_t)k * kSnapRows * kSpecSlot;
        uint8_t* sc = kv + (size_t)kSnapRows * kHead;
        batch.add(d_rkv_src[kLayers + k], kv, kHead, p0, pos, kRing, true, st);
        batch.add(d_rsc_src[kLayers + k], sc, kHead / 32, p0, pos, kRing, true, st);
      }
      batch.flush(p0, pos, kRing, true, st);
    }

    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaMemcpy(h_snap_ref.data(), d_snap_ref, kTotalSnapBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_snap_fus.data(), d_snap_fus, kTotalSnapBytes, cudaMemcpyDeviceToHost));
    const size_t snap_diffs = count_diffs(h_snap_ref, h_snap_fus);
    if (snap_diffs != 0) {
      std::printf("[FAIL] Suite1 state_snap pos=%d (slot0=%d): %zu byte diffs!\n", pos, p0 & 255, snap_diffs);
      ++fails;
    }

    // Poison destination rings with identical sentinel 0xCC so out-of-window slots must stay 0xCC
    for (int i = 0; i < kTotRings; ++i) {
      CUDA_CHECK(cudaMemsetAsync(d_rkv_ref[i], 0xCC, kRingKvBytes, st));
      CUDA_CHECK(cudaMemsetAsync(d_rsc_ref[i], 0xCC, kRingScBytes, st));
      CUDA_CHECK(cudaMemsetAsync(d_rkv_fus[i], 0xCC, kRingKvBytes, st));
      CUDA_CHECK(cudaMemsetAsync(d_rsc_fus[i], 0xCC, kRingScBytes, st));
    }

    // Reference state_restore
    for (int L = 0; L < kLayers; ++L) {
      ref_ring_rows(d_rkv_ref[L], snap_kv(d_snap_ref, L), kHead, p0, pos, false, st);
      ref_ring_rows(d_rsc_ref[L], snap_sc(d_snap_ref, L), kHead / 32, p0, pos, false, st);
    }
    for (int k = 0; k < kDsparkBlocks; ++k) {
      uint8_t* kv = d_snap_ref + kSnapBytes + (size_t)k * kSnapRows * kSpecSlot;
      uint8_t* sc = kv + (size_t)kSnapRows * kHead;
      ref_ring_rows(d_rkv_ref[kLayers + k], kv, kHead, p0, pos, false, st);
      ref_ring_rows(d_rsc_ref[kLayers + k], sc, kHead / 32, p0, pos, false, st);
    }

    // Fused state_restore (1 launch)
    {
      SnapRingBatch batch;
      for (int L = 0; L < kLayers; ++L) {
        batch.add(d_rkv_fus[L], snap_kv(d_snap_fus, L), kHead, p0, pos, kRing, false, st);
        batch.add(d_rsc_fus[L], snap_sc(d_snap_fus, L), kHead / 32, p0, pos, kRing, false, st);
      }
      for (int k = 0; k < kDsparkBlocks; ++k) {
        uint8_t* kv = d_snap_fus + kSnapBytes + (size_t)k * kSnapRows * kSpecSlot;
        uint8_t* sc = kv + (size_t)kSnapRows * kHead;
        batch.add(d_rkv_fus[kLayers + k], kv, kHead, p0, pos, kRing, false, st);
        batch.add(d_rsc_fus[kLayers + k], sc, kHead / 32, p0, pos, kRing, false, st);
      }
      batch.flush(p0, pos, kRing, false, st);
    }

    CUDA_CHECK(cudaStreamSynchronize(st));
    size_t restore_diffs = 0;
    for (int i = 0; i < kTotRings; ++i) {
      CUDA_CHECK(cudaMemcpy(h_out_ref.data(), d_rkv_ref[i], kRingKvBytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_out_fus.data(), d_rkv_fus[i], kRingKvBytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_sc_ref.data(), d_rsc_ref[i], kRingScBytes, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_sc_fus.data(), d_rsc_fus[i], kRingScBytes, cudaMemcpyDeviceToHost));
      restore_diffs += count_diffs(h_out_ref, h_out_fus) + count_diffs(h_sc_ref, h_sc_fus);
    }
    if (restore_diffs != 0) {
      std::printf("[FAIL] Suite1 state_restore pos=%d (slot0=%d): %zu byte diffs!\n", pos, p0 & 255, restore_diffs);
      ++fails;
    }
  }

  for (int i = 0; i < kTotRings; ++i) {
    CUDA_CHECK(cudaFree(d_rkv_src[i]));
    CUDA_CHECK(cudaFree(d_rsc_src[i]));
    CUDA_CHECK(cudaFree(d_rkv_ref[i]));
    CUDA_CHECK(cudaFree(d_rsc_ref[i]));
    CUDA_CHECK(cudaFree(d_rkv_fus[i]));
    CUDA_CHECK(cudaFree(d_rsc_fus[i]));
  }
  CUDA_CHECK(cudaFree(d_snap_ref));
  CUDA_CHECK(cudaFree(d_snap_fus));

  if (fails == 0)
    std::printf("[PASS] Suite1: 40L + 3-DSpark state_snap & state_restore (86/172 segs -> 1 launch) 0 byte diffs across 8 wrap/non-wrap positions\n");
  return fails;
}

// ============================================================================
// Suite 2: Full End Snapshot & Restore (94 segments -> 1 launch)
// ============================================================================
int run_suite2_end_snap_restore(cudaStream_t st) {
  uint64_t rng = 0x5EED949411223344ull;
  constexpr int kTotRings = kLayers + kDsparkBlocks;  // 43
  std::vector<uint8_t*> d_rkv_src(kTotRings), d_rsc_src(kTotRings);
  std::vector<uint8_t*> d_rkv_ref(kTotRings), d_rsc_ref(kTotRings);
  std::vector<uint8_t*> d_rkv_fus(kTotRings), d_rsc_fus(kTotRings);
  std::vector<uint8_t*> d_ckv_src(kKvSlots), d_csc_src(kKvSlots);
  std::vector<uint8_t*> d_ckv_ref(kKvSlots), d_csc_ref(kKvSlots);
  std::vector<uint8_t*> d_ckv_fus(kKvSlots), d_csc_fus(kKvSlots);

  std::vector<uint8_t> h_kv(kRingKvBytes), h_sc(kRingScBytes), h_ca(kCarryHalfBytes);
  for (int i = 0; i < kTotRings; ++i) {
    d_rkv_src[i] = dalloc_bytes(kRingKvBytes);
    d_rsc_src[i] = dalloc_bytes(kRingScBytes);
    d_rkv_ref[i] = dalloc_bytes(kRingKvBytes, 0xDD);
    d_rsc_ref[i] = dalloc_bytes(kRingScBytes, 0xDD);
    d_rkv_fus[i] = dalloc_bytes(kRingKvBytes, 0xEE);
    d_rsc_fus[i] = dalloc_bytes(kRingScBytes, 0xEE);
    fill_random(h_kv, rng);
    fill_random(h_sc, rng);
    CUDA_CHECK(cudaMemcpy(d_rkv_src[i], h_kv.data(), kRingKvBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rsc_src[i], h_sc.data(), kRingScBytes, cudaMemcpyHostToDevice));
  }
  for (int k = 0; k < kKvSlots; ++k) {
    d_ckv_src[k] = dalloc_bytes(kCarryHalfBytes);
    d_csc_src[k] = dalloc_bytes(kCarryHalfBytes);
    d_ckv_ref[k] = dalloc_bytes(kCarryHalfBytes, 0xDD);
    d_csc_ref[k] = dalloc_bytes(kCarryHalfBytes, 0xDD);
    d_ckv_fus[k] = dalloc_bytes(kCarryHalfBytes, 0xEE);
    d_csc_fus[k] = dalloc_bytes(kCarryHalfBytes, 0xEE);
    fill_random(h_ca, rng);
    CUDA_CHECK(cudaMemcpy(d_ckv_src[k], h_ca.data(), kCarryHalfBytes, cudaMemcpyHostToDevice));
    fill_random(h_ca, rng);
    CUDA_CHECK(cudaMemcpy(d_csc_src[k], h_ca.data(), kCarryHalfBytes, cudaMemcpyHostToDevice));
  }
  uint8_t* d_end_ref = dalloc_bytes(kTotalEndBytes, 0x11);
  uint8_t* d_end_fus = dalloc_bytes(kTotalEndBytes, 0x22);

  // Reference state_snap_end (94 cudaMemcpyAsync calls)
  {
    uint8_t* b = d_end_ref;
    for (int L = 0; L < kLayers; ++L, b += kRingBytes) {
      CUDA_CHECK(cudaMemcpyAsync(b, d_rkv_src[L], kRingKvBytes, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(b + kRingKvBytes, d_rsc_src[L], kRingScBytes, cudaMemcpyDeviceToDevice, st));
    }
    for (int k = 0; k < kKvSlots; ++k, b += kCarryBytes) {
      CUDA_CHECK(cudaMemcpyAsync(b, d_ckv_src[k], kCarryHalfBytes, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(b + kCarryHalfBytes, d_csc_src[k], kCarryHalfBytes, cudaMemcpyDeviceToDevice, st));
    }
    uint8_t* sb = d_end_ref + kEndBytes;
    for (int k = 0; k < kDsparkBlocks; ++k) {
      uint8_t* kv = sb + (size_t)k * kRing * kSpecSlot;
      uint8_t* sc = kv + kRingKvBytes;
      CUDA_CHECK(cudaMemcpyAsync(kv, d_rkv_src[kLayers + k], kRingKvBytes, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(sc, d_rsc_src[kLayers + k], kRingScBytes, cudaMemcpyDeviceToDevice, st));
    }
  }

  // Fused state_snap_end (1 launch, 94 CTAs)
  {
    SnapCopyBatch batch;
    uint8_t* b = d_end_fus;
    for (int L = 0; L < kLayers; ++L, b += kRingBytes) {
      batch.add(b, d_rkv_src[L], kRingKvBytes, st);
      batch.add(b + kRingKvBytes, d_rsc_src[L], kRingScBytes, st);
    }
    for (int k = 0; k < kKvSlots; ++k, b += kCarryBytes) {
      batch.add(b, d_ckv_src[k], kCarryHalfBytes, st);
      batch.add(b + kCarryHalfBytes, d_csc_src[k], kCarryHalfBytes, st);
    }
    uint8_t* sb = d_end_fus + kEndBytes;
    for (int k = 0; k < kDsparkBlocks; ++k) {
      uint8_t* kv = sb + (size_t)k * kRing * kSpecSlot;
      uint8_t* sc = kv + kRingKvBytes;
      batch.add(kv, d_rkv_src[kLayers + k], kRingKvBytes, st);
      batch.add(sc, d_rsc_src[kLayers + k], kRingScBytes, st);
    }
    batch.flush(st);
  }

  CUDA_CHECK(cudaStreamSynchronize(st));
  std::vector<uint8_t> h_end_ref(kTotalEndBytes), h_end_fus(kTotalEndBytes);
  CUDA_CHECK(cudaMemcpy(h_end_ref.data(), d_end_ref, kTotalEndBytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_end_fus.data(), d_end_fus, kTotalEndBytes, cudaMemcpyDeviceToHost));
  int fails = 0;
  const size_t snap_diffs = count_diffs(h_end_ref, h_end_fus);
  if (snap_diffs != 0) {
    std::printf("[FAIL] Suite2 state_snap_end: %zu byte diffs!\n", snap_diffs);
    ++fails;
  }

  // Reference state_restore_end
  {
    const uint8_t* b = d_end_ref;
    for (int L = 0; L < kLayers; ++L, b += kRingBytes) {
      CUDA_CHECK(cudaMemcpyAsync(d_rkv_ref[L], b, kRingKvBytes, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(d_rsc_ref[L], b + kRingKvBytes, kRingScBytes, cudaMemcpyDeviceToDevice, st));
    }
    for (int k = 0; k < kKvSlots; ++k, b += kCarryBytes) {
      CUDA_CHECK(cudaMemcpyAsync(d_ckv_ref[k], b, kCarryHalfBytes, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(d_csc_ref[k], b + kCarryHalfBytes, kCarryHalfBytes, cudaMemcpyDeviceToDevice, st));
    }
    const uint8_t* sb = d_end_ref + kEndBytes;
    for (int k = 0; k < kDsparkBlocks; ++k) {
      const uint8_t* kv = sb + (size_t)k * kRing * kSpecSlot;
      const uint8_t* sc = kv + kRingKvBytes;
      CUDA_CHECK(cudaMemcpyAsync(d_rkv_ref[kLayers + k], kv, kRingKvBytes, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(d_rsc_ref[kLayers + k], sc, kRingScBytes, cudaMemcpyDeviceToDevice, st));
    }
  }

  // Fused state_restore_end (1 launch, 94 CTAs)
  {
    SnapCopyBatch batch;
    const uint8_t* b = d_end_fus;
    for (int L = 0; L < kLayers; ++L, b += kRingBytes) {
      batch.add(d_rkv_fus[L], b, kRingKvBytes, st);
      batch.add(d_rsc_fus[L], b + kRingKvBytes, kRingScBytes, st);
    }
    for (int k = 0; k < kKvSlots; ++k, b += kCarryBytes) {
      batch.add(d_ckv_fus[k], b, kCarryHalfBytes, st);
      batch.add(d_csc_fus[k], b + kCarryHalfBytes, kCarryHalfBytes, st);
    }
    const uint8_t* sb = d_end_fus + kEndBytes;
    for (int k = 0; k < kDsparkBlocks; ++k) {
      const uint8_t* kv = sb + (size_t)k * kRing * kSpecSlot;
      const uint8_t* sc = kv + kRingKvBytes;
      batch.add(d_rkv_fus[kLayers + k], kv, kRingKvBytes, st);
      batch.add(d_rsc_fus[kLayers + k], sc, kRingScBytes, st);
    }
    batch.flush(st);
  }

  CUDA_CHECK(cudaStreamSynchronize(st));
  size_t restore_diffs = 0;
  std::vector<uint8_t> a_kv(kRingKvBytes), b_kv(kRingKvBytes);
  std::vector<uint8_t> a_sc(kRingScBytes), b_sc(kRingScBytes);
  std::vector<uint8_t> a_ca(kCarryHalfBytes), b_ca(kCarryHalfBytes);
  for (int i = 0; i < kTotRings; ++i) {
    CUDA_CHECK(cudaMemcpy(a_kv.data(), d_rkv_ref[i], kRingKvBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b_kv.data(), d_rkv_fus[i], kRingKvBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(a_sc.data(), d_rsc_ref[i], kRingScBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b_sc.data(), d_rsc_fus[i], kRingScBytes, cudaMemcpyDeviceToHost));
    restore_diffs += count_diffs(a_kv, b_kv) + count_diffs(a_sc, b_sc);
  }
  for (int k = 0; k < kKvSlots; ++k) {
    CUDA_CHECK(cudaMemcpy(a_ca.data(), d_ckv_ref[k], kCarryHalfBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b_ca.data(), d_ckv_fus[k], kCarryHalfBytes, cudaMemcpyDeviceToHost));
    restore_diffs += count_diffs(a_ca, b_ca);
    CUDA_CHECK(cudaMemcpy(a_ca.data(), d_csc_ref[k], kCarryHalfBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b_ca.data(), d_csc_fus[k], kCarryHalfBytes, cudaMemcpyDeviceToHost));
    restore_diffs += count_diffs(a_ca, b_ca);
  }
  if (restore_diffs != 0) {
    std::printf("[FAIL] Suite2 state_restore_end: %zu byte diffs!\n", restore_diffs);
    ++fails;
  }

  for (int i = 0; i < kTotRings; ++i) {
    CUDA_CHECK(cudaFree(d_rkv_src[i]));
    CUDA_CHECK(cudaFree(d_rsc_src[i]));
    CUDA_CHECK(cudaFree(d_rkv_ref[i]));
    CUDA_CHECK(cudaFree(d_rsc_ref[i]));
    CUDA_CHECK(cudaFree(d_rkv_fus[i]));
    CUDA_CHECK(cudaFree(d_rsc_fus[i]));
  }
  for (int k = 0; k < kKvSlots; ++k) {
    CUDA_CHECK(cudaFree(d_ckv_src[k]));
    CUDA_CHECK(cudaFree(d_csc_src[k]));
    CUDA_CHECK(cudaFree(d_ckv_ref[k]));
    CUDA_CHECK(cudaFree(d_csc_ref[k]));
    CUDA_CHECK(cudaFree(d_ckv_fus[k]));
    CUDA_CHECK(cudaFree(d_csc_fus[k]));
  }
  CUDA_CHECK(cudaFree(d_end_ref));
  CUDA_CHECK(cudaFree(d_end_fus));

  if (fails == 0)
    std::printf("[PASS] Suite2: 94-segment state_snap_end & state_restore_end (40L + 4 carries + 3 DSpark -> 1 launch) 0 byte diffs\n");
  return fails;
}

// ============================================================================
// Suite 3: Torture Test — Unaligned Pointers, Odd Sizes, Auto-Flush (>96), Canaries
// ============================================================================
int run_suite3_alignment_torture(cudaStream_t st) {
  uint64_t rng = 0xDEADBEEFCAFE004Cull;
  constexpr int kNumSegs = 140;  // > kSnapFusedMaxSegs (96): exercises SnapCopyBatch auto-flush
  constexpr size_t kPoolBytes = 8ull << 20;
  std::vector<uint8_t> h_src(kPoolBytes), h_dst_ref(kPoolBytes, 0x77), h_dst_fus(kPoolBytes, 0x77);
  fill_random(h_src, rng);

  uint8_t* d_src = dalloc_bytes(kPoolBytes);
  uint8_t* d_dst_ref = dalloc_bytes(kPoolBytes, 0x77);
  uint8_t* d_dst_fus = dalloc_bytes(kPoolBytes, 0x77);
  CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), kPoolBytes, cudaMemcpyHostToDevice));

  const size_t edge_sizes[] = {1, 2, 3, 4, 5, 7, 15, 16, 17, 31, 32, 33, 63, 255, 4095, 4096, 4097, 16385, 65537};
  size_t dst_cursor = 32;
  size_t src_cursor = 32;
  SnapCopyBatch batch;
  for (int i = 0; i < kNumSegs; ++i) {
    const size_t sz = (i < (int)(sizeof(edge_sizes) / sizeof(edge_sizes[0])))
                          ? edge_sizes[i]
                          : (size_t)(1 + (xorshift64(rng) % 24577));
    // Deliberately cycle across all alignment regimes: 16B aligned, co-aligned mod16, co-aligned mod4, unaligned
    size_t d_align = 0, s_align = 0;
    switch (i % 5) {
      case 0: d_align = 0; s_align = 0; break;                          // 16B aligned
      case 1: d_align = 1 + (i % 15); s_align = d_align; break;         // co-aligned mod 16 (head + uint4 + tail)
      case 2: d_align = 4; s_align = 8; break;                          // 4B aligned, != mod 16
      case 3: d_align = 1 + (i % 3); s_align = d_align + 4; break;      // co-aligned mod 4, != mod 16
      case 4: d_align = 1 + (i % 15); s_align = (d_align + 3) & 15; break;  // mutually misaligned byte path
    }
    const size_t d_off = ((dst_cursor + 31) & ~size_t(15)) + d_align;
    const size_t s_off = ((src_cursor + 31) & ~size_t(15)) + s_align;
    dst_cursor = d_off + sz + 32;  // leave 32+ bytes of 0x77 canary around every segment
    src_cursor = s_off + sz + 32;
    CUDA_CHECK(cudaMemcpyAsync(d_dst_ref + d_off, d_src + s_off, sz, cudaMemcpyDeviceToDevice, st));
    batch.add(d_dst_fus + d_off, d_src + s_off, sz, st);
  }
  batch.flush(st);
  CUDA_CHECK(cudaStreamSynchronize(st));

  CUDA_CHECK(cudaMemcpy(h_dst_ref.data(), d_dst_ref, kPoolBytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_dst_fus.data(), d_dst_fus, kPoolBytes, cudaMemcpyDeviceToHost));
  int fails = 0;
  const size_t diffs = count_diffs(h_dst_ref, h_dst_fus);
  if (diffs != 0) {
    std::printf("[FAIL] Suite3 linear alignment torture (140 segs, auto-flush + canaries): %zu byte diffs!\n", diffs);
    ++fails;
  }

  // Also test odd row_bytes ring wrap (13, 17, 33, 513 bytes/row) with unaligned linear offsets
  const size_t odd_rows[] = {13, 17, 33, 513};
  constexpr int kOddSegs = 4;
  std::vector<uint8_t*> r_src(kOddSegs), l_ref(kOddSegs), l_fus(kOddSegs);
  for (int i = 0; i < kOddSegs; ++i) {
    const size_t rbytes = kRing * odd_rows[i];
    const size_t lbytes = kSnapRows * odd_rows[i] + 32;
    r_src[i] = dalloc_bytes(rbytes);
    l_ref[i] = dalloc_bytes(lbytes, 0x66);
    l_fus[i] = dalloc_bytes(lbytes, 0x66);
    std::vector<uint8_t> tmp(rbytes);
    fill_random(tmp, rng);
    CUDA_CHECK(cudaMemcpy(r_src[i], tmp.data(), rbytes, cudaMemcpyHostToDevice));
  }
  const int odd_p0 = 211;  // wraps: n1 = 45, n2 = 83
  SnapRingBatch rbatch;
  for (int i = 0; i < kOddSegs; ++i) {
    const size_t off = (size_t)(i * 3 + 1);  // unaligned linear offset + canary before/after
    ref_ring_rows(r_src[i], l_ref[i] + off, odd_rows[i], odd_p0, odd_p0 + kSnapRows, true, st);
    rbatch.add(r_src[i], l_fus[i] + off, odd_rows[i], odd_p0, odd_p0 + kSnapRows, kRing, true, st);
  }
  rbatch.flush(odd_p0, odd_p0 + kSnapRows, kRing, true, st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  size_t odd_diffs = 0;
  for (int i = 0; i < kOddSegs; ++i) {
    const size_t lbytes = kSnapRows * odd_rows[i] + 32;
    std::vector<uint8_t> a(lbytes), b(lbytes);
    CUDA_CHECK(cudaMemcpy(a.data(), l_ref[i], lbytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), l_fus[i], lbytes, cudaMemcpyDeviceToHost));
    odd_diffs += count_diffs(a, b);
    CUDA_CHECK(cudaFree(r_src[i]));
    CUDA_CHECK(cudaFree(l_ref[i]));
    CUDA_CHECK(cudaFree(l_fus[i]));
  }
  if (odd_diffs != 0) {
    std::printf("[FAIL] Suite3 odd-row ring wrap torture: %zu byte diffs!\n", odd_diffs);
    ++fails;
  }

  CUDA_CHECK(cudaFree(d_src));
  CUDA_CHECK(cudaFree(d_dst_ref));
  CUDA_CHECK(cudaFree(d_dst_fus));
  if (fails == 0)
    std::printf("[PASS] Suite3: Alignment/tail/auto-flush torture (140 segs + odd-stride ring wrap + canaries) 0 byte diffs\n");
  return fails;
}

// ============================================================================
// Suite 4: Launch & GPU Latency Microbenchmark (86/172/94 calls vs 1 launch)
// ============================================================================
void run_suite4_timing(cudaStream_t st) {
  constexpr int kTotRings = kLayers + kDsparkBlocks;  // 43
  std::vector<uint8_t*> d_rkv(kTotRings), d_rsc(kTotRings);
  std::vector<uint8_t*> d_ckv(kKvSlots), d_csc(kKvSlots);
  for (int i = 0; i < kTotRings; ++i) {
    d_rkv[i] = dalloc_bytes(kRingKvBytes, 0x33);
    d_rsc[i] = dalloc_bytes(kRingScBytes, 0x44);
  }
  for (int k = 0; k < kKvSlots; ++k) {
    d_ckv[k] = dalloc_bytes(kCarryHalfBytes, 0x55);
    d_csc[k] = dalloc_bytes(kCarryHalfBytes, 0x66);
  }
  uint8_t* d_snap = dalloc_bytes(kTotalSnapBytes, 0x00);
  uint8_t* d_end = dalloc_bytes(kTotalEndBytes, 0x00);

  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  constexpr int kWarm = 20;
  constexpr int kIters = 200;

  auto bench = [&](const char* label, auto ref_fn, auto fus_fn) {
    for (int i = 0; i < kWarm; ++i) ref_fn();
    CUDA_CHECK(cudaStreamSynchronize(st));
    const double h0 = now_us();
    CUDA_CHECK(cudaEventRecord(ev0, st));
    for (int i = 0; i < kIters; ++i) ref_fn();
    CUDA_CHECK(cudaEventRecord(ev1, st));
    const double ref_host_us = (now_us() - h0) / kIters;
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ref_gpu_ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ref_gpu_ms, ev0, ev1));
    const double ref_gpu_us = (ref_gpu_ms * 1000.0) / kIters;

    for (int i = 0; i < kWarm; ++i) fus_fn();
    CUDA_CHECK(cudaStreamSynchronize(st));
    const double f0 = now_us();
    CUDA_CHECK(cudaEventRecord(ev0, st));
    for (int i = 0; i < kIters; ++i) fus_fn();
    CUDA_CHECK(cudaEventRecord(ev1, st));
    const double fus_host_us = (now_us() - f0) / kIters;
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float fus_gpu_ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&fus_gpu_ms, ev0, ev1));
    const double fus_gpu_us = (fus_gpu_ms * 1000.0) / kIters;

    std::printf("[BENCH] Suite4 %-26s | host: %6.1f us -> %5.1f us (%.2fx) | GPU: %6.1f us -> %5.1f us (%.2fx)\n",
                label, ref_host_us, fus_host_us, ref_host_us / std::max(0.01, fus_host_us),
                ref_gpu_us, fus_gpu_us, ref_gpu_us / std::max(0.01, fus_gpu_us));
  };

  auto snap_case = [&](const char* label, int pos) {
    const int p0 = pos - kSnapRows;
    SnapRingTable tbl{};
    for (int L = 0; L < kLayers; ++L) {
      tbl.ring[tbl.count] = d_rkv[L]; tbl.lin[tbl.count] = snap_kv(d_snap, L); tbl.row_bytes[tbl.count++] = kHead;
      tbl.ring[tbl.count] = d_rsc[L]; tbl.lin[tbl.count] = snap_sc(d_snap, L); tbl.row_bytes[tbl.count++] = kHead / 32;
    }
    for (int k = 0; k < kDsparkBlocks; ++k) {
      uint8_t* kv = d_snap + kSnapBytes + (size_t)k * kSnapRows * kSpecSlot;
      uint8_t* sc = kv + (size_t)kSnapRows * kHead;
      tbl.ring[tbl.count] = d_rkv[kLayers + k]; tbl.lin[tbl.count] = kv; tbl.row_bytes[tbl.count++] = kHead;
      tbl.ring[tbl.count] = d_rsc[kLayers + k]; tbl.lin[tbl.count] = sc; tbl.row_bytes[tbl.count++] = kHead / 32;
    }
    bench(
        label,
        [&] {
          for (int L = 0; L < kLayers; ++L) {
            ref_ring_rows(d_rkv[L], snap_kv(d_snap, L), kHead, p0, pos, true, st);
            ref_ring_rows(d_rsc[L], snap_sc(d_snap, L), kHead / 32, p0, pos, true, st);
          }
          for (int k = 0; k < kDsparkBlocks; ++k) {
            uint8_t* kv = d_snap + kSnapBytes + (size_t)k * kSnapRows * kSpecSlot;
            uint8_t* sc = kv + (size_t)kSnapRows * kHead;
            ref_ring_rows(d_rkv[kLayers + k], kv, kHead, p0, pos, true, st);
            ref_ring_rows(d_rsc[kLayers + k], sc, kHead / 32, p0, pos, true, st);
          }
        },
        [&] { launch_state_ring_snap_fused(tbl, p0, pos, kRing, true, st); });
  };

  snap_case("state_snap (86 memcpy)", 1024);
  snap_case("state_snap wrap (172)", 300);

  // state_snap_end (94 segments)
  SnapCopyTable etbl{};
  {
    uint8_t* b = d_end;
    for (int L = 0; L < kLayers; ++L, b += kRingBytes) {
      etbl.dst[etbl.count] = b; etbl.src[etbl.count] = d_rkv[L]; etbl.nbytes[etbl.count++] = kRingKvBytes;
      etbl.dst[etbl.count] = b + kRingKvBytes; etbl.src[etbl.count] = d_rsc[L]; etbl.nbytes[etbl.count++] = kRingScBytes;
    }
    for (int k = 0; k < kKvSlots; ++k, b += kCarryBytes) {
      etbl.dst[etbl.count] = b; etbl.src[etbl.count] = d_ckv[k]; etbl.nbytes[etbl.count++] = kCarryHalfBytes;
      etbl.dst[etbl.count] = b + kCarryHalfBytes; etbl.src[etbl.count] = d_csc[k]; etbl.nbytes[etbl.count++] = kCarryHalfBytes;
    }
    uint8_t* sb = d_end + kEndBytes;
    for (int k = 0; k < kDsparkBlocks; ++k) {
      uint8_t* kv = sb + (size_t)k * kRing * kSpecSlot;
      uint8_t* sc = kv + kRingKvBytes;
      etbl.dst[etbl.count] = kv; etbl.src[etbl.count] = d_rkv[kLayers + k]; etbl.nbytes[etbl.count++] = kRingKvBytes;
      etbl.dst[etbl.count] = sc; etbl.src[etbl.count] = d_rsc[kLayers + k]; etbl.nbytes[etbl.count++] = kRingScBytes;
    }
  }
  bench(
      "state_snap_end (94)",
      [&] {
        for (int i = 0; i < etbl.count; ++i)
          CUDA_CHECK(cudaMemcpyAsync(etbl.dst[i], etbl.src[i], etbl.nbytes[i], cudaMemcpyDeviceToDevice, st));
      },
      [&] { launch_state_snap_fused(etbl, st); });

  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  for (int i = 0; i < kTotRings; ++i) {
    CUDA_CHECK(cudaFree(d_rkv[i]));
    CUDA_CHECK(cudaFree(d_rsc[i]));
  }
  for (int k = 0; k < kKvSlots; ++k) {
    CUDA_CHECK(cudaFree(d_ckv[k]));
    CUDA_CHECK(cudaFree(d_csc[k]));
  }
  CUDA_CHECK(cudaFree(d_snap));
  CUDA_CHECK(cudaFree(d_end));
}

// ============================================================================
// Suite 5: CUDA Graph Capture & Replay Safety
// ============================================================================
int run_suite5_cuda_graph(cudaStream_t st) {
  uint64_t rng = 0x6AA94F0011223344ull;
  constexpr int kSegs = 8;
  std::vector<uint8_t*> d_r(kSegs), d_l_ref(kSegs), d_l_gr(kSegs), d_c_ref(kSegs), d_c_gr(kSegs);
  std::vector<uint8_t> tmp(kRingKvBytes);
  SnapRingTable rtbl{};
  SnapCopyTable ctbl{};
  for (int i = 0; i < kSegs; ++i) {
    d_r[i] = dalloc_bytes(kRingKvBytes);
    d_l_ref[i] = dalloc_bytes(kSnapKv, 0x12);
    d_l_gr[i] = dalloc_bytes(kSnapKv, 0x34);
    d_c_ref[i] = dalloc_bytes(kSnapKv, 0x56);
    d_c_gr[i] = dalloc_bytes(kSnapKv, 0x78);
    fill_random(tmp, rng);
    CUDA_CHECK(cudaMemcpy(d_r[i], tmp.data(), kRingKvBytes, cudaMemcpyHostToDevice));
    rtbl.ring[i] = d_r[i];
    rtbl.lin[i] = d_l_gr[i];
    rtbl.row_bytes[i] = kHead;
    ctbl.dst[i] = d_c_gr[i];
    ctbl.src[i] = d_l_gr[i];
    ctbl.nbytes[i] = kSnapKv;
  }
  rtbl.count = kSegs;
  ctbl.count = kSegs;

  const int p0 = 199;  // wraps: n1 = 57, n2 = 71
  // Reference eager copies
  for (int i = 0; i < kSegs; ++i) {
    ref_ring_rows(d_r[i], d_l_ref[i], kHead, p0, p0 + kSnapRows, true, st);
    CUDA_CHECK(cudaMemcpyAsync(d_c_ref[i], d_l_ref[i], kSnapKv, cudaMemcpyDeviceToDevice, st));
  }

  // Capture fused ring snap + fused linear copy into a CUDA Graph and replay
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  launch_state_ring_snap_fused(rtbl, p0, p0 + kSnapRows, kRing, true, st);
  launch_state_snap_fused(ctbl, st);
  CUDA_CHECK(cudaStreamEndCapture(st, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  CUDA_CHECK(cudaGraphDestroy(graph));

  CUDA_CHECK(cudaGraphLaunch(exec, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaGraphExecDestroy(exec));

  size_t diffs = 0;
  std::vector<uint8_t> a(kSnapKv), b(kSnapKv);
  for (int i = 0; i < kSegs; ++i) {
    CUDA_CHECK(cudaMemcpy(a.data(), d_c_ref[i], kSnapKv, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), d_c_gr[i], kSnapKv, cudaMemcpyDeviceToHost));
    diffs += count_diffs(a, b);
    CUDA_CHECK(cudaFree(d_r[i]));
    CUDA_CHECK(cudaFree(d_l_ref[i]));
    CUDA_CHECK(cudaFree(d_l_gr[i]));
    CUDA_CHECK(cudaFree(d_c_ref[i]));
    CUDA_CHECK(cudaFree(d_c_gr[i]));
  }
  if (diffs != 0) {
    std::printf("[FAIL] Suite5 CUDA Graph capture & replay: %zu byte diffs!\n", diffs);
    return 1;
  }
  std::printf("[PASS] Suite5: CUDA Graph capture & replay (k_state_ring_snap_fused + k_state_snap_fused) 0 byte diffs\n");
  return 0;
}

}  // namespace

int main() {
  static_assert(sizeof(SnapCopyTable) <= 2048);
  static_assert(sizeof(SnapRingTable) <= 2048);
  std::printf("phase4c_bubble_test: sizeof(SnapCopyTable)=%zu B, sizeof(SnapRingTable)=%zu B (max segs=%d)\n",
              sizeof(SnapCopyTable), sizeof(SnapRingTable), kSnapFusedMaxSegs);

  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

  int fails = 0;
  fails += run_suite1_window_snap_restore(st);
  fails += run_suite2_end_snap_restore(st);
  fails += run_suite3_alignment_torture(st);
  run_suite4_timing(st);
  fails += run_suite5_cuda_graph(st);

  CUDA_CHECK(cudaStreamDestroy(st));
  if (fails != 0) {
    std::printf("phase4c_bubble_test: FAILED (%d failures)\n", fails);
    return 1;
  }
  std::printf("phase4c_bubble_test: ALL SUITES PASSED (0 byte diffs)\n");
  return 0;
}
