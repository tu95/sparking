#pragma once
// Wave 6 Phase N4h: Warp-Specialized 128x128x128 (BK=128, 288T) Blackwell sm_121a
// MXFP8 TMA GEMM operating directly on Pico's existing tiled (N/8, K/64, 8, 64) weights
// and row-major UE8M0 scales (ZERO weight repacking, 0-ULP bit-exact vs k_gemm_fp8_tma).
//
// Architecture credit (Apache-2.0): Aldrise/aldrise-dsv41-spark v2.0.1
//   include/v2_w73_mxfp8_gemm.cuh (2x4 warp-specialized 128x128x128 ring, zero-SMEM
//   qmask-shuffled register epilogue, double-buffered ldmatrix + mma_mxfp8).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include "kernels/w4p_tma.cuh"
#include "kernels/common.cuh"

namespace dsk {
namespace ws128 {

using u32 = uint32_t;
using u64 = unsigned long long;

__device__ __forceinline__ u32 sm_u32(const void* p) {
  return u32(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ u32 swz128(int row, int chunk) {
  return u32(row * 128 + 16 * (chunk ^ (row & 7)));
}
__device__ __forceinline__ u32 swz64(int row, int chunk) {
  return u32(row * 64 + 16 * (chunk ^ ((row >> 1) & 3)));
}
__device__ __forceinline__ void mma_mxfp8(float (&d)[4], uint4 a, u32 b0, u32 b1,
                                          u32 sa, u32 sb, uint16_t j) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col."
      "f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
        "r"(b0), "r"(b1), "r"(sa), "h"(j), "r"(sb));
}
__device__ __forceinline__ uint4 ldm_x4(u32 addr) {
  uint4 a;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr) : "memory");
  return a;
}
__device__ __forceinline__ void mbar_arrive_c(u32 b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory");
}
__device__ __forceinline__ void st_u4_cs(void* p, u32 x, u32 y, u32 z, u32 w) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ void st_u4_wb(void* p, u32 x, u32 y, u32 z, u32 w) {
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ float ws_swiglu(float gt, float up) {
  up = fminf(fmaxf(up, -10.f), 10.f);
  gt = fminf(gt, 10.f);
  return gt / (1.0f + expf(-gt)) * up;
}

template <int Group, bool SwizzleN>
__device__ __forceinline__ void decode_tile(int tile_id, int tiles_m, int tiles_n,
                                            int& tm_i, int& tn_i) {
  if constexpr (!SwizzleN) {
    const int gt = Group * tiles_n;
    const int grp = tile_id / gt;
    const int rem = tile_id - grp * gt;
    const int m0 = grp * Group;
    const int span = min(Group, tiles_m - m0);
    tm_i = m0 + (rem % span);
    tn_i = rem / span;
  } else {
    const int gt = Group * tiles_m;
    const int grp = tile_id / gt;
    const int rem = tile_id - grp * gt;
    const int n0 = grp * Group;
    const int span = min(Group, tiles_n - n0);
    tn_i = n0 + (rem % span);
    tm_i = rem / span;
  }
}

// ---------- BF16 & ActQuant 128x128x128 Persistent WS Kernel ----------
// EPI: 0 = BF16 out (D_bf16), 2 = ActQuant FP8 out (D_fp8 + D_sf, supports 8-group woa!)
template <int STAGES, int EPI, int Group, bool SwizzleN, bool StreamStore>
__global__ __launch_bounds__(288, 1)
void k_fp8_ws128(
    const __grid_constant__ CUtensorMap tmA,
    const __grid_constant__ CUtensorMap tmB,
    const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ sB,
    void* __restrict__ D_out,
    uint8_t* __restrict__ D_sf,
    int M, int N, int K, int ldx, int group_rows, int ld_out) {
  constexpr int AStage = 128 * 128;  // 16,384 B
  constexpr int BStage = 128 * 128;  // 16,384 B (two 64-K halves of 8,192 B)
  constexpr int StageBytes = AStage + BStage;
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ u64 full_bar[STAGES], empty_bar[STAGES];

  const int t = threadIdx.x, warp = t >> 5, l = t & 31, g = l >> 2, q = l & 3;
  const u32 base = sm_u32(smem);
  const int k_tiles = K >> 7;
  const int kb32 = K >> 5;
  const int lds = ldx >> 5;
  const int tiles_m = M >> 7, tiles_n = N >> 7;
  const int n_per_g = (group_rows > 0) ? (group_rows >> 7) : tiles_n;
  const int total_tiles = tiles_m * tiles_n;

  if (!t) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      w4p::mbar_init(sm_u32(&full_bar[s]), 1u);
      w4p::mbar_init(sm_u32(&empty_bar[s]), 256u);
    }
    w4p::fence_proxy_async_cta();
  }
  __syncthreads();

  auto map_tile = [&](int tile_id, int& tm_i, int& tn_i, int& grp) {
    if (group_rows > 0) {
      const int g_tiles = tiles_m * n_per_g;
      grp = tile_id / g_tiles;
      const int rem = tile_id - grp * g_tiles;
      tm_i = rem / n_per_g;
      tn_i = grp * n_per_g + (rem - tm_i * n_per_g);
    } else {
      grp = 0;
      decode_tile<Group, SwizzleN>(tile_id, tiles_m, tiles_n, tm_i, tn_i);
    }
  };

  int iter = 0;
  if (warp == 8) {
    if (w4p::elect_one_sync()) {
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int tm_i, tn_i, grp;
        map_tile(tile_id, tm_i, tn_i, grp);
        const int m0 = tm_i << 7, n8 = tn_i << 4;
        const int a_x0 = grp * K;
#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
          const int cur = iter + kt;
          const int s = cur % STAGES;
          if (cur >= STAGES) w4p::mbar_wait_parity(sm_u32(&empty_bar[s]), u32(((cur - STAGES) / STAGES) & 1));
          const u32 dst = base + u32(s * StageBytes);
          const u32 fb = sm_u32(&full_bar[s]);
          w4p::mbar_arrive_expect_tx(fb, u32(StageBytes));
          w4p::tma_load_2d(dst, &tmA, a_x0 + (kt << 7), m0, fb);
          w4p::tma_load_4d(dst + u32(AStage), &tmB, 0, 0, kt * 2, n8, fb);
          w4p::tma_load_4d(dst + u32(AStage + 8192), &tmB, 0, 0, kt * 2 + 1, n8, fb);
        }
        iter += k_tiles;
      }
    }
    return;
  }

  const int wm = warp >> 2, wn = warp & 3;
  const int m_off = wm * 64, n_off = wn * 32;
  const int b_row_in_16 = ((l >> 4) << 3) | (l & 7);
  const unsigned qmask = 15u << (l & 28);

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int tm_i, tn_i, grp;
    map_tile(tile_id, tm_i, tn_i, grp);
    const int m0 = tm_i << 7, n0 = tn_i << 7;
    const uint32_t* sfa_p[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = m0 + m_off + 16 * r + g + (q & 1) * 8;
      sfa_p[r] = reinterpret_cast<const uint32_t*>(xs + (size_t)row * lds + (size_t)grp * kb32);
    }
    const uint32_t* sfb_p = reinterpret_cast<const uint32_t*>(sB + (size_t)((n0 + n_off) >> 5) * kb32);

    float acc[4][4][4] = {};
    u32 sa_n[4], sb_n;
#pragma unroll
    for (int r = 0; r < 4; ++r) sa_n[r] = __ldg(sfa_p[r]);
    sb_n = __ldg(sfb_p);

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
      const int cur = iter + kt;
      const int s = cur % STAGES;
      const u32 phase = u32((cur / STAGES) & 1);
      u32 sa[4], sb = sb_n;
#pragma unroll
      for (int r = 0; r < 4; ++r) sa[r] = sa_n[r];
      if (kt + 1 < k_tiles) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sa_n[r] = __ldg(sfa_p[r] + kt + 1);
        sb_n = __ldg(sfb_p + kt + 1);
      }

      w4p::mbar_wait_parity(sm_u32(&full_bar[s]), phase);
      const u32 abuf = base + u32(s * StageBytes);
      const u32 bbuf = abuf + u32(AStage);

      uint4 a_cur[4], bv0_cur, bv1_cur;
      {
        const int chunk_a = (l >> 4), chunk_b = ((l >> 3) & 1);
#pragma unroll
        for (int r = 0; r < 4; ++r)
          a_cur[r] = ldm_x4(abuf + swz128(m_off + 16 * r + (l & 15), chunk_a));
        bv0_cur = ldm_x4(bbuf + swz64(n_off + b_row_in_16, chunk_b));
        bv1_cur = ldm_x4(bbuf + swz64(n_off + 16 + b_row_in_16, chunk_b));
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint4 a_nxt[4], bv0_nxt, bv1_nxt;
        if (j < 3) {
          const int chunk_a = 2 * (j + 1) + (l >> 4);
          const int chunk_b = 2 * ((j + 1) & 1) + ((l >> 3) & 1);
          const u32 boff = u32(((j + 1) >> 1) * 8192);
#pragma unroll
          for (int r = 0; r < 4; ++r)
            a_nxt[r] = ldm_x4(abuf + swz128(m_off + 16 * r + (l & 15), chunk_a));
          bv0_nxt = ldm_x4(bbuf + boff + swz64(n_off + b_row_in_16, chunk_b));
          bv1_nxt = ldm_x4(bbuf + boff + swz64(n_off + 16 + b_row_in_16, chunk_b));

        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          mma_mxfp8(acc[r][0], a_cur[r], bv0_cur.x, bv0_cur.y, sa[r], sb, uint16_t(j));
          mma_mxfp8(acc[r][1], a_cur[r], bv0_cur.z, bv0_cur.w, sa[r], sb, uint16_t(j));
          mma_mxfp8(acc[r][2], a_cur[r], bv1_cur.x, bv1_cur.y, sa[r], sb, uint16_t(j));
          mma_mxfp8(acc[r][3], a_cur[r], bv1_cur.z, bv1_cur.w, sa[r], sb, uint16_t(j));
        }
        if (j < 3) {
#pragma unroll
          for (int r = 0; r < 4; ++r) a_cur[r] = a_nxt[r];
          bv0_cur = bv0_nxt; bv1_cur = bv1_nxt;
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); mbar_arrive_c(sm_u32(&empty_bar[s]));
    }
    iter += k_tiles;

    if constexpr (EPI == 0) {
      __nv_bfloat16* D = reinterpret_cast<__nv_bfloat16*>(D_out);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int row_g = m0 + m_off + 16 * r + 8 * half + g;
          u32 p[4];
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            __nv_bfloat162 vv = __floats2bfloat162_rn(acc[r][c][2 * half + 0], acc[r][c][2 * half + 1]);
            std::memcpy(&p[c], &vv, 4);
          }
          {
            u32 t0 = (q & 2) ? p[0] : p[2], t1 = (q & 2) ? p[1] : p[3];
            u32 s0 = __shfl_xor_sync(qmask, t0, 2, 4), s1 = __shfl_xor_sync(qmask, t1, 2, 4);
            if (!(q & 2)) { p[2] = s0; p[3] = s1; } else { p[0] = s0; p[1] = s1; }
          }
          {
            u32 u0 = (q & 1) ? p[0] : p[1], u1 = (q & 1) ? p[2] : p[3];
            u32 r0 = __shfl_xor_sync(qmask, u0, 1, 4), r1 = __shfl_xor_sync(qmask, u1, 1, 4);
            if (!(q & 1)) { p[1] = r0; p[3] = r1; } else { p[0] = r0; p[2] = r1; }
          }
          __nv_bfloat16* dst = D + (size_t)row_g * (size_t)ld_out + n0 + n_off + 8 * q;
          if constexpr (StreamStore) st_u4_cs(dst, p[0], p[1], p[2], p[3]);
          else st_u4_wb(dst, p[0], p[1], p[2], p[3]);
        }
      }
    } else {
      // EPI == 2: exact BF16-rounded ActQuant matching k_gemm_fp8_tma<..., kEpiActQuant> bit-for-bit!
      uint8_t* D = reinterpret_cast<uint8_t*>(D_out);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int row_g = m0 + m_off + 16 * r + 8 * half + g;
          u32 p[4];
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            __nv_bfloat162 vv = __floats2bfloat162_rn(acc[r][c][2 * half + 0], acc[r][c][2 * half + 1]);
            std::memcpy(&p[c], &vv, 4);
          }
          {
            u32 t0 = (q & 2) ? p[0] : p[2], t1 = (q & 2) ? p[1] : p[3];
            u32 s0 = __shfl_xor_sync(qmask, t0, 2, 4), s1 = __shfl_xor_sync(qmask, t1, 2, 4);
            if (!(q & 2)) { p[2] = s0; p[3] = s1; } else { p[0] = s0; p[1] = s1; }
          }
          {
            u32 u0 = (q & 1) ? p[0] : p[1], u1 = (q & 1) ? p[2] : p[3];
            u32 r0 = __shfl_xor_sync(qmask, u0, 1, 4), r1 = __shfl_xor_sync(qmask, u1, 1, 4);
            if (!(q & 1)) { p[1] = r0; p[3] = r1; } else { p[0] = r0; p[2] = r1; }
          }
          float v[8];
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            v[2 * c + 0] = bf16_lo(p[c]);
            v[2 * c + 1] = bf16_hi(p[c]);
          }
          float mx = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                          fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
          mx = fmaxf(mx, __shfl_xor_sync(qmask, mx, 1, 4));
          mx = fmaxf(mx, __shfl_xor_sync(qmask, mx, 2, 4));
          const u32 e = act_scale_byte(mx);
          const float inv = __uint_as_float((254u - e) << 23);
          const uint2 qv = make_uint2(e4m3x4_hw(v[0], v[1], v[2], v[3], inv),
                                      e4m3x4_hw(v[4], v[5], v[6], v[7], inv));
          *reinterpret_cast<uint2*>(D + (size_t)row_g * ld_out + n0 + n_off + 8 * q) = qv;
          if (q == 0) D_sf[(size_t)row_g * (ld_out >> 5) + ((n0 + n_off) >> 5)] = uint8_t(e);
        }
      }
    }
  }
}

// ---------- SwiGLU 128x64x128 (64 gate + 64 up cols) Persistent WS Kernel ----------
template <int STAGES, int Group>
__global__ __launch_bounds__(288, 1)
void k_fp8_ws128_swiglu(
    const __grid_constant__ CUtensorMap tmA,
    const __grid_constant__ CUtensorMap tmB0,
    const __grid_constant__ CUtensorMap tmB1,
    const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ s1,
    const uint8_t* __restrict__ s3,
    uint8_t* __restrict__ hq,
    uint8_t* __restrict__ hs,
    int M, int N, int K, int a_slice_rows, int a_slice_stride) {
  constexpr int AStage = 128 * 128;
  constexpr int BHStage = 64 * 128;
  constexpr int StageBytes = AStage + 2 * BHStage;  // 32,768 B
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ u64 full_bar[STAGES], empty_bar[STAGES];

  const int t = threadIdx.x, warp = t >> 5, l = t & 31, g = l >> 2, q = l & 3;
  const u32 base = sm_u32(smem);
  const int k_tiles = K >> 7;
  const int kb32 = K >> 5;
  const int tiles_m = M >> 7, tiles_n = N >> 6;
  const int total_tiles = tiles_m * tiles_n;

  if (!t) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      w4p::mbar_init(sm_u32(&full_bar[s]), 1u);
      w4p::mbar_init(sm_u32(&empty_bar[s]), 256u);
    }
    w4p::fence_proxy_async_cta();
  }
  __syncthreads();

  int iter = 0;
  if (warp == 8) {
    if (w4p::elect_one_sync()) {
      for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int tm_i, tn_i;
        decode_tile<Group, false>(tile_id, tiles_m, tiles_n, tm_i, tn_i);
        const int m0 = tm_i << 7;
        const int m0_phys = (a_slice_rows > 0)
                                ? ((m0 / a_slice_rows) * a_slice_stride + (m0 % a_slice_rows))
                                : m0;
        const int n8 = tn_i << 3;
#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
          const int cur = iter + kt;
          const int s = cur % STAGES;
          if (cur >= STAGES) w4p::mbar_wait_parity(sm_u32(&empty_bar[s]), u32(((cur - STAGES) / STAGES) & 1));
          const u32 dst = base + u32(s * StageBytes);
          const u32 fb = sm_u32(&full_bar[s]);
          w4p::mbar_arrive_expect_tx(fb, u32(StageBytes));
          w4p::tma_load_2d(dst, &tmA, kt << 7, m0_phys, fb);
          w4p::tma_load_4d(dst + u32(AStage), &tmB0, 0, 0, kt * 2, n8, fb);
          w4p::tma_load_4d(dst + u32(AStage + 4096), &tmB0, 0, 0, kt * 2 + 1, n8, fb);
          w4p::tma_load_4d(dst + u32(AStage + BHStage), &tmB1, 0, 0, kt * 2, n8, fb);
          w4p::tma_load_4d(dst + u32(AStage + BHStage + 4096), &tmB1, 0, 0, kt * 2 + 1, n8, fb);
        }
        iter += k_tiles;
      }
    }
    return;
  }

  const int wm = warp >> 1, wn = warp & 1;
  const int m_off = wm * 32, n_off = wn * 32;
  const int b_row_in_16 = ((l >> 4) << 3) | (l & 7);
  const unsigned qmask = 15u << (l & 28);

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int tm_i, tn_i;
    decode_tile<Group, false>(tile_id, tiles_m, tiles_n, tm_i, tn_i);
    const int m0 = tm_i << 7, n0 = tn_i << 6;
    const uint32_t* sfa_p[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row_log = m0 + m_off + 16 * r + g + (q & 1) * 8;
      const int row = (a_slice_rows > 0)
                          ? ((row_log / a_slice_rows) * a_slice_stride + (row_log % a_slice_rows))
                          : row_log;
      sfa_p[r] = reinterpret_cast<const uint32_t*>(xs + (size_t)row * kb32);
    }
    const uint32_t* sf1_p = reinterpret_cast<const uint32_t*>(s1 + (size_t)((n0 + n_off) >> 5) * kb32);
    const uint32_t* sf3_p = reinterpret_cast<const uint32_t*>(s3 + (size_t)((n0 + n_off) >> 5) * kb32);

    float ag[2][4][4] = {}, au[2][4][4] = {};
    u32 sa_n[2], sg_n, su_n;
    sa_n[0] = __ldg(sfa_p[0]); sa_n[1] = __ldg(sfa_p[1]);
    sg_n = __ldg(sf1_p); su_n = __ldg(sf3_p);

#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
      const int cur = iter + kt;
      const int s = cur % STAGES;
      const u32 phase = u32((cur / STAGES) & 1);
      u32 sa0 = sa_n[0], sa1 = sa_n[1], sg = sg_n, su = su_n;
      if (kt + 1 < k_tiles) {
        sa_n[0] = __ldg(sfa_p[0] + kt + 1); sa_n[1] = __ldg(sfa_p[1] + kt + 1);
        sg_n = __ldg(sf1_p + kt + 1); su_n = __ldg(sf3_p + kt + 1);
      }

      w4p::mbar_wait_parity(sm_u32(&full_bar[s]), phase);
      const u32 abuf = base + u32(s * StageBytes);
      const u32 b0buf = abuf + u32(AStage);
      const u32 b1buf = b0buf + u32(BHStage);

#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int chunk_a = 2 * j + (l >> 4);
        const int chunk_b = 2 * (j & 1) + ((l >> 3) & 1);
        const u32 boff = u32((j >> 1) * 4096);
        const uint4 a0 = ldm_x4(abuf + swz128(m_off + (l & 15), chunk_a));
        const uint4 a1 = ldm_x4(abuf + swz128(m_off + 16 + (l & 15), chunk_a));
        const uint4 g0 = ldm_x4(b0buf + boff + swz64(n_off + b_row_in_16, chunk_b));
        const uint4 g1 = ldm_x4(b0buf + boff + swz64(n_off + 16 + b_row_in_16, chunk_b));
        const uint4 u0 = ldm_x4(b1buf + boff + swz64(n_off + b_row_in_16, chunk_b));
        const uint4 u1 = ldm_x4(b1buf + boff + swz64(n_off + 16 + b_row_in_16, chunk_b));

        mma_mxfp8(ag[0][0], a0, g0.x, g0.y, sa0, sg, uint16_t(j));
        mma_mxfp8(ag[0][1], a0, g0.z, g0.w, sa0, sg, uint16_t(j));
        mma_mxfp8(ag[0][2], a0, g1.x, g1.y, sa0, sg, uint16_t(j));
        mma_mxfp8(ag[0][3], a0, g1.z, g1.w, sa0, sg, uint16_t(j));
        mma_mxfp8(ag[1][0], a1, g0.x, g0.y, sa1, sg, uint16_t(j));
        mma_mxfp8(ag[1][1], a1, g0.z, g0.w, sa1, sg, uint16_t(j));
        mma_mxfp8(ag[1][2], a1, g1.x, g1.y, sa1, sg, uint16_t(j));
        mma_mxfp8(ag[1][3], a1, g1.z, g1.w, sa1, sg, uint16_t(j));
        mma_mxfp8(au[0][0], a0, u0.x, u0.y, sa0, su, uint16_t(j));
        mma_mxfp8(au[0][1], a0, u0.z, u0.w, sa0, su, uint16_t(j));
        mma_mxfp8(au[0][2], a0, u1.x, u1.y, sa0, su, uint16_t(j));
        mma_mxfp8(au[0][3], a0, u1.z, u1.w, sa0, su, uint16_t(j));
        mma_mxfp8(au[1][0], a1, u0.x, u0.y, sa1, su, uint16_t(j));
        mma_mxfp8(au[1][1], a1, u0.z, u0.w, sa1, su, uint16_t(j));
        mma_mxfp8(au[1][2], a1, u1.x, u1.y, sa1, su, uint16_t(j));
        mma_mxfp8(au[1][3], a1, u1.z, u1.w, sa1, su, uint16_t(j));
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); mbar_arrive_c(sm_u32(&empty_bar[s]));
    }
    iter += k_tiles;

#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int row_g = m0 + m_off + 16 * r + 8 * half + g;
        u32 p[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float gf0 = __bfloat162float(__float2bfloat16_rn(ag[r][c][2 * half + 0]));
          const float gf1 = __bfloat162float(__float2bfloat16_rn(ag[r][c][2 * half + 1]));
          const float uf0 = __bfloat162float(__float2bfloat16_rn(au[r][c][2 * half + 0]));
          const float uf1 = __bfloat162float(__float2bfloat16_rn(au[r][c][2 * half + 1]));
          __nv_bfloat162 vv = __floats2bfloat162_rn(ws_swiglu(gf0, uf0), ws_swiglu(gf1, uf1));
          std::memcpy(&p[c], &vv, 4);
        }
        {
          u32 t0 = (q & 2) ? p[0] : p[2], t1 = (q & 2) ? p[1] : p[3];
          u32 s0 = __shfl_xor_sync(qmask, t0, 2, 4), s1 = __shfl_xor_sync(qmask, t1, 2, 4);
          if (!(q & 2)) { p[2] = s0; p[3] = s1; } else { p[0] = s0; p[1] = s1; }
        }
        {
          u32 u0 = (q & 1) ? p[0] : p[1], u1 = (q & 1) ? p[2] : p[3];
          u32 r0 = __shfl_xor_sync(qmask, u0, 1, 4), r1 = __shfl_xor_sync(qmask, u1, 1, 4);
          if (!(q & 1)) { p[1] = r0; p[3] = r1; } else { p[0] = r0; p[2] = r1; }
        }
        float v[8];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          v[2 * c + 0] = bf16_lo(p[c]);
          v[2 * c + 1] = bf16_hi(p[c]);
        }
        float mx = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        mx = fmaxf(mx, __shfl_xor_sync(qmask, mx, 1, 4));
        mx = fmaxf(mx, __shfl_xor_sync(qmask, mx, 2, 4));
        const u32 e = act_scale_byte(mx);
        const float inv = __uint_as_float((254u - e) << 23);
        const uint2 qv = make_uint2(e4m3x4_hw(v[0], v[1], v[2], v[3], inv),
                                    e4m3x4_hw(v[4], v[5], v[6], v[7], inv));
        *reinterpret_cast<uint2*>(hq + (size_t)row_g * N + n0 + n_off + 8 * q) = qv;
        if (q == 0) hs[(size_t)row_g * (N >> 5) + ((n0 + n_off) >> 5)] = uint8_t(e);
      }
    }
  }
}

}  // namespace ws128
}  // namespace dsk
