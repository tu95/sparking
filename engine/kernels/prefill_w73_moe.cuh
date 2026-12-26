// Wave 6 Phase K — Hardware 16U4_ALIGN16B + ldmatrix.m8n16.x4.b4x16_p64 Prefill MoE kernels
// for sm_121a (Blackwell GB10).
//
// Attribution (Apache-2.0):
//   The w13_64x192 and w2_tile_y_128_w4_16w kernel designs, 16U4_ALIGN16B TMA layouts,
//   and ordered expert-combine epilogue are ported from Aldrise/aldrise-dsv41-spark (v2.0.1),
//   copyright Aldrise contributors, Apache License 2.0.
//   Adapted here for Pico v2's MoeWeights (W73 in-place repack), exact Pico SwiGLU/act_scale_byte/
//   e4m3x4_hw rounding (0-ULP vs k_moe_up_p), contiguous-row DevChannel Reduce-Scatter pipelining,
//   and arbitrary M >= 1.
#pragma once

#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace dsk {
namespace w73 {

using byte = uint8_t;
using u32 = uint32_t;
using u64 = unsigned long long;

constexpr int kH = 5120;
constexpr int kI = 576;
constexpr int kK = 6;
constexpr int kColBlks = kH / 128;  // 40

// ---- PTX / TMA / mbarrier helpers ------------------------------------------------------------

__device__ __forceinline__ u32 elect_one() {
  u32 pred;
  asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }" : "=r"(pred));
  return pred;
}

__device__ __forceinline__ u32 sm(const void* p) {
  return u32(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ u32 swz64(int row, int chunk) {
  return u32(row * 64 + 16 * (chunk ^ ((row >> 1) & 3)));
}

__device__ __forceinline__ u64 stream_hint() {
  u64 p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 0.125;" : "=l"(p));
  return p;
}

__device__ __forceinline__ u64 keep_hint() {
  u64 p;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}

__device__ __forceinline__ u64 cold_hint() {
  u64 p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}

__device__ __forceinline__ u64 half_cold_hint() {
  u64 p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 0.5;" : "=l"(p));
  return p;
}

__device__ __forceinline__ void mbar_init(u32 b, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory");
}

// Mandatory sm_121a async-proxy fence before any mbarrier arrive / TMA consumer wait.
__device__ __forceinline__ void mbar_publish() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void mbar_wait(u32 b, int phase) {
  asm volatile(
      "{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }" ::"r"(b),
      "r"(phase)
      : "memory");
}

__device__ __forceinline__ void mbar_arrive(u32 b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory");
}

__device__ __forceinline__ void mbar_expect(u32 b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(bytes) : "memory");
}

__device__ __forceinline__ void tma3d(u32 dst, const CUtensorMap& obj, int x, int y, int z, u32 bar, u64 hint) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2,%3,%4}], [%5], %6;" ::"r"(dst),
      "l"(&obj), "r"(x), "r"(y), "r"(z), "r"(bar), "l"(hint)
      : "memory");
}

__device__ __forceinline__ void tma_gather4(u32 dst, const CUtensorMap& obj, int c0, int r0, int r1, int r2, int r3,
                                            u32 bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];" ::"r"(dst),
      "l"(&obj), "r"(c0), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(bar)
      : "memory");
}

__device__ __forceinline__ void cp16(u32 dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ uint4 ldm_x4(u32 addr) {
  uint4 a;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
               : "r"(addr)
               : "memory");
  return a;
}

// 16U4_ALIGN16B hardware expansion into bits 5:2 for QMMA e2m1.
__device__ __forceinline__ uint4 ldm_w4(u32 addr) {
  uint4 b;
  asm volatile("ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b4x16_p64 {%0,%1,%2,%3}, [%4];"
               : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
               : "r"(addr)
               : "memory");
  return {b.x << 2, b.y << 2, b.z << 2, b.w << 2};
}

struct Acc {
  float d[4];
};

__device__ __forceinline__ void mma_f8f4(Acc& a, uint4 x, u32 w0, u32 w1, u32 sx, u32 sw, int j) {
  float* d = a.d;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col."
      "f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w), "r"(w0), "r"(w1), "r"(sx), "h"(uint16_t(j)), "r"(sw));
}

__device__ __forceinline__ float4 read4_hint(const float* p, u64 hint) {
  float4 a;
  asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
               : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w)
               : "l"(p), "l"(hint)
               : "memory");
  return a;
}

__device__ __forceinline__ void write4_hint(float* p, float4 a, u64 hint) {
  asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "f"(a.x), "f"(a.y), "f"(a.z),
               "f"(a.w), "l"(hint)
               : "memory");
}

__device__ __forceinline__ uint4 ld_hint_u4(const void* p, u64 h) {
  uint4 r;
  asm volatile("ld.global.cg.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(h)
               : "memory");
  return r;
}

__device__ __forceinline__ void st_hint_u4(void* p, uint4 v, u64 h) {
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w), "l"(h)
               : "memory");
}

__device__ __forceinline__ void acquire_backoff32(const int* flag, int target) {
  int v;
  asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(v) : "l"(flag) : "memory");
  if (v != target) {
    do {
      __nanosleep(32);
      asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(v) : "l"(flag) : "memory");
    } while (v != target);
  }
}

__device__ __forceinline__ void release32(int* flag, int value) {
  asm volatile("st.release.gpu.global.u32 [%0],%1;" ::"l"(flag), "r"(value) : "memory");
}

__device__ __forceinline__ float bf_rt(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint16_t fp8_pair(float x, float y) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(r) : "f"(y), "f"(x));
  return r;
}

// Exact 0-ULP match to Pico's k_moe_up_p (prefill.cu:1613-1628):
//   gt = bf(acc_gate), up = bf(acc_up), v = bf(weight * swiglu(gt, up))
//   s  = act_scale_byte(peak), mul = 2^(127-s), cvt.rn.satfinite.e4m3x2.f32
// Followed by 4x4 quad-transpose via __shfl_xor_sync and 1 coalesced 8B cold store per lane.
__device__ __forceinline__ void activate_pico(Acc (&acc)[8], int h, float weight, byte* y, byte* ys, int q) {
  float a[4][2], peak = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float gt = bf_rt(acc[j].d[2 * h + i]);
      const float up = bf_rt(acc[j + 4].d[2 * h + i]);
      const float v = bf_rt(weight * swiglu(gt, up));
      peak = fmaxf(peak, fabsf(v));
      a[j][i] = v;
    }
  }
  const unsigned mask = 15u << (threadIdx.x & 28);
  peak = fmaxf(peak, __shfl_xor_sync(mask, peak, 2, 4));
  peak = fmaxf(peak, __shfl_xor_sync(mask, peak, 1, 4));
  const u32 s = act_scale_byte(peak);
  const float mul = __uint_as_float((254u - s) << 23);
  uint16_t hh[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) hh[j] = fp8_pair(a[j][0] * mul, a[j][1] * mul);
  {
    const uint16_t t0 = (q & 2) ? hh[0] : hh[2];
    const uint16_t t1 = (q & 2) ? hh[1] : hh[3];
    const uint16_t s0 = __shfl_xor_sync(mask, t0, 2, 4);
    const uint16_t s1 = __shfl_xor_sync(mask, t1, 2, 4);
    if (!(q & 2)) {
      hh[2] = s0;
      hh[3] = s1;
    } else {
      hh[0] = s0;
      hh[1] = s1;
    }
  }
  {
    const uint16_t u0 = (q & 1) ? hh[0] : hh[1];
    const uint16_t u1 = (q & 1) ? hh[2] : hh[3];
    const uint16_t r0 = __shfl_xor_sync(mask, u0, 1, 4);
    const uint16_t r1 = __shfl_xor_sync(mask, u1, 1, 4);
    if (!(q & 1)) {
      hh[1] = r0;
      hh[3] = r1;
    } else {
      hh[0] = r0;
      hh[2] = r1;
    }
  }
  const u32 w0 = u32(hh[0]) | (u32(hh[1]) << 16);
  const u32 w1 = u32(hh[2]) | (u32(hh[3]) << 16);
  asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;" ::"l"(y + q * 8), "r"(w0), "r"(w1),
               "l"(cold_hint())
               : "memory");
  if (!q) *ys = byte(s);
}

// ---- W13: M=64, N=192, BK=128 split-W1/W3 16U4_ALIGN16B LDSM persistent kernel ---------------

template <int Dx, int Dw>
struct UpW13_64x192 {
  static constexpr int M = 64, N = 192, C = 12, P = 2, T = (C + P) * 32;  // 448 threads
  static constexpr int X_step = M * 128;                                  // 8,192 B
  static constexpr int W_step = N * 128;                                  // 24,576 B
  static constexpr int S_x = M * 16;                                      // 1,024 B
  static constexpr int S_w = N * 16;                                      // 3,072 B
  static constexpr int W_off = Dx * X_step;
  static constexpr int SX_off = W_off + Dw * W_step;
  static constexpr int SW_off = SX_off + 2 * S_x;
  static constexpr int SW_bufs = (Dw == 2) ? 2 : 1;
  static constexpr int bytes = SW_off + SW_bufs * (2 * S_w);
};

// tiles: Pico int4 {e, begin, count, expert_picks} (64-row tiles in descending-count expert order).
template <int Dx, int Dw, int OrderMode>
__global__ __launch_bounds__(UpW13_64x192<Dx, Dw>::T, 1) void k_w13_64x192(
    const __grid_constant__ CUtensorMap w1, const __grid_constant__ CUtensorMap w3,
    const __grid_constant__ CUtensorMap s1, const __grid_constant__ CUtensorMap s3,
    const __grid_constant__ CUtensorMap x_map, const byte* __restrict__ xs, const int4* __restrict__ tiles,
    const int* __restrict__ token, const float* __restrict__ rw, byte* __restrict__ y, byte* __restrict__ ys,
    const int* __restrict__ nt_dev, int ldxs, int* __restrict__ claim_ctr) {
  using U = UpW13_64x192<Dx, Dw>;
  constexpr int M = U::M, N = U::N, C = U::C;
  constexpr int X_step = U::X_step, W_step = U::W_step;
  constexpr int W_off = U::W_off, SX_off = U::SX_off, SW_off = U::SW_off;
  constexpr int S_x = U::S_x, S_w = U::S_w, SW_bufs = U::SW_bufs;
  extern __shared__ __align__(1024) byte data[];
  __shared__ u64 x_full[Dx], x_empty[Dx];
  __shared__ u64 w_full[Dw], w_empty[Dw];
  __shared__ int tok_s[M];
  __shared__ int s_b0[4];
  __shared__ u64 b0_bar[4];
  const int t = threadIdx.x, warp = t / 32, lane = t % 32;
  const u32 base = sm(data);
  const u32 xf_b = sm(x_full), xe_b = sm(x_empty);
  const u32 wf_b = sm(w_full), we_b = sm(w_empty);
  if (!t) {
#pragma unroll
    for (int i = 0; i < Dx; ++i) {
      mbar_init(xf_b + 8 * i, 33);
      mbar_init(xe_b + 8 * i, C * 32);
    }
#pragma unroll
    for (int i = 0; i < Dw; ++i) {
      mbar_init(wf_b + 8 * i, 1);
      mbar_init(we_b + 8 * i, C * 32);
    }
    if constexpr (OrderMode == 2) {
      const u32 b0_b = sm(b0_bar);
#pragma unroll
      for (int i = 0; i < 4; ++i) mbar_init(b0_b + 8 * i, 1);
    }
    mbar_publish();
  }
  __syncthreads();
  const int nt = *nt_dev;
  if (nt <= 0) return;
  const int total = nt * 3;
  const int stride = int(gridDim.x);

  auto decode_b0 = [&](int b0, int& tidx, int& col) {
    if constexpr (OrderMode == 0) {
      constexpr int G = 12;
      const int start = (b0 / (G * 3)) * G;
      const int span = min(G, nt - start);
      const int off = b0 - start * 3;
      tidx = start + off % span;
      col = (off / span) * N;
    } else {
      tidx = b0 / 3;
      col = (b0 - tidx * 3) * N;
    }
  };

  if (warp == C) {
    if (elect_one()) {
      int w_step = 0;
      const u64 sh_hint = stream_hint();
      const u64 ch_hint = cold_hint();
      const u64 kp_hint = keep_hint();
      for (int b0 = int(blockIdx.x);;) {
        if constexpr (OrderMode == 2) {
          const int ti = w_step / 80;
          b0 = atomicAdd(claim_ctr, 1);
          s_b0[ti & 3] = b0;
          mbar_arrive(sm(b0_bar) + 8 * (ti & 3));
          if (b0 >= total) break;
        } else {
          if (b0 >= total) break;
        }
        int tidx, col;
        decode_b0(b0, tidx, col);
        const int4 tile = tiles[tidx];
        const int e40 = tile.x * 40;
        const int e10 = tile.x * 10;
        const u64 wh = (OrderMode == 0)
                           ? kp_hint
                           : (((tidx + 1 >= nt) || (tiles[tidx + 1].x != tile.x)) ? ch_hint : sh_hint);
#pragma unroll 1
        for (int k = 0; k < kH / 128; ++k) {
          const int sbuf = (SW_bufs == 2) ? (((w_step >> 3) & 1) * (2 * S_w)) : 0;
          {
            const int ws = w_step % Dw;
            const u32 wfb = wf_b + 8 * ws, web = we_b + 8 * ws;
            if (w_step >= Dw) mbar_wait(web, ((w_step / Dw) - 1) & 1);
            if constexpr (SW_bufs == 1) {
              if (!(k & 3) && w_step >= 2) {
                const int prev_w1 = w_step - 2;
                mbar_wait(we_b + 8 * (prev_w1 % Dw), (prev_w1 / Dw) & 1);
              }
            }
            mbar_expect(wfb, N * 64 + ((k & 3) ? 0 : N * 16));
            tma3d(base + W_off + ws * W_step, w1, 0, col, e40 + k, wfb, wh);
            if (!(k & 3)) tma3d(base + SW_off + sbuf, s1, 0, col, e10 + (k >> 2), wfb, wh);
            ++w_step;
          }
          {
            const int ws = w_step % Dw;
            const u32 wfb = wf_b + 8 * ws, web = we_b + 8 * ws;
            if (w_step >= Dw) mbar_wait(web, ((w_step / Dw) - 1) & 1);
            if constexpr (SW_bufs == 1) {
              if (!(k & 3) && w_step >= 2) {
                const int prev_w3 = w_step - 2;
                mbar_wait(we_b + 8 * (prev_w3 % Dw), (prev_w3 / Dw) & 1);
              }
            }
            mbar_expect(wfb, N * 64 + ((k & 3) ? 0 : N * 16));
            tma3d(base + W_off + ws * W_step, w3, 0, col, e40 + k, wfb, wh);
            if (!(k & 3)) tma3d(base + SW_off + sbuf + S_w, s3, 0, col, e10 + (k >> 2), wfb, wh);
            ++w_step;
          }
        }
        if constexpr (OrderMode != 2) b0 += stride;
      }
    }
  } else if (warp == C + 1) {
    int x_step = 0;
    for (int b0 = int(blockIdx.x);;) {
      if constexpr (OrderMode == 2) {
        const int ti = x_step / 40;
        mbar_wait(sm(b0_bar) + 8 * (ti & 3), (ti >> 2) & 1);
        b0 = s_b0[ti & 3];
        if (b0 >= total) break;
      } else {
        if (b0 >= total) break;
      }
      int tidx, col;
      decode_b0(b0, tidx, col);
      const int4 tile = tiles[tidx];
      const int p = tile.y, cnt = tile.z;
      const int n_g4 = (cnt + 3) >> 2;
      const int r0 = token[p + min(lane, cnt - 1)];
      const int r1 = token[p + min(lane + 32, cnt - 1)];
      tok_s[lane] = r0;
      tok_s[lane + 32] = r1;
      const byte* xs_r0 = xs + size_t(r0) * ldxs;
      const byte* xs_r1 = xs + size_t(r1) * ldxs;
      __syncwarp();
#pragma unroll 1
      for (int k = 0; k < kH / 128; ++k) {
        const int xs_slot = x_step % Dx;
        const u32 xfb = xf_b + 8 * xs_slot, xeb = xe_b + 8 * xs_slot;
        const u32 xdst = base + xs_slot * X_step;
        const u32 scx = base + SX_off + ((x_step >> 2) & 1) * S_x;
        if (x_step >= Dx) mbar_wait(xeb, ((x_step / Dx) - 1) & 1);
        if (elect_one()) {
          mbar_expect(xfb, n_g4 * 512);
          const int c0 = k * 128;
          for (int g4 = 0; g4 < n_g4; ++g4) {
            tma_gather4(xdst + u32(g4 * 512), x_map, c0, tok_s[g4 * 4 + 0], tok_s[g4 * 4 + 1], tok_s[g4 * 4 + 2],
                        tok_s[g4 * 4 + 3], xfb);
          }
        }
        if (!(k & 3)) {
          if (lane < cnt) cp16(scx + lane * 16, xs_r0 + k * 4);
          if (lane + 32 < cnt) cp16(scx + (lane + 32) * 16, xs_r1 + k * 4);
          asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(xfb) : "memory");
        } else {
          mbar_arrive(xfb);
        }
        ++x_step;
      }
      __syncwarp();
      if constexpr (OrderMode != 2) b0 += stride;
    }
  } else {
    const int m = (warp / 6) * 32, n = (warp % 6) * 32;
    const int g = lane / 4, q = lane & 3;
    const int w_lane = n + (lane & 7) + (lane >> 4) * 8;
    const int x_row0 = m + (lane & 15);
    int x_step = 0, w_step = 0;

    for (int b0 = int(blockIdx.x);;) {
      if constexpr (OrderMode == 2) {
        const int ti = x_step / 40;
        mbar_wait(sm(b0_bar) + 8 * (ti & 3), (ti >> 2) & 1);
        b0 = s_b0[ti & 3];
        if (b0 >= total) break;
      } else {
        if (b0 >= total) break;
      }
      int tidx_pre, col_pre;
      decode_b0(b0, tidx_pre, col_pre);
      const int cnt_pre = tiles[tidx_pre].z;

      Acc acc[2][8] = {};
      const bool do_r0 = (m < cnt_pre);
      const bool do_r1 = (m + 16 < cnt_pre);

#pragma unroll 1
      for (int k = 0; k < kH / 128; ++k) {
        const int xs_slot = x_step % Dx;
        const u32 xbuf = base + xs_slot * X_step;
        const int sbuf = (SW_bufs == 2) ? (((w_step >> 3) & 1) * (2 * S_w)) : 0;
        const u32* scx = reinterpret_cast<const u32*>(data + SX_off + ((x_step >> 2) & 1) * S_x) + (k & 3);
        const u32* scw1 = reinterpret_cast<const u32*>(data + SW_off + sbuf) + (k & 3);
        const u32* scw3 = reinterpret_cast<const u32*>(data + SW_off + sbuf + S_w) + (k & 3);

        const int ws1 = w_step % Dw;
        const u32 w1buf = base + W_off + ws1 * W_step;
        mbar_wait(xf_b + 8 * xs_slot, (x_step / Dx) & 1);
        mbar_wait(wf_b + 8 * ws1, (w_step / Dw) & 1);

        if (do_r0) {
          const u32 as0 = scx[4 * (m + g + (q & 1) * 8)];
          const u32 as1 = do_r1 ? scx[4 * (m + 16 + g + (q & 1) * 8)] : 0u;
          u32 bs[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) bs[j] = scw1[4 * (n + j * 8 + g)];

          auto run_half = [&](u32 wbuf, u32 rel_w, bool rel_x, u32 rel_xb, int acc_off) {
            if (do_r1) {
              uint4 a0_c = ldm_x4(xbuf + x_row0 * 128 + ((lane >> 4) ^ (lane & 7)) * 16);
              uint4 a1_c = ldm_x4(xbuf + (x_row0 + 16) * 128 + ((lane >> 4) ^ (lane & 7)) * 16);
              uint4 v0_c = ldm_w4(wbuf + w_lane * 128 + (((lane >> 3) & 1) ^ (lane & 7)) * 16);
#pragma unroll
              for (int b = 0; b < 4; ++b) {
                const int w_col = ((2 * b + ((lane >> 3) & 1)) ^ (lane & 7)) * 16;
                const uint4 v1_c = ldm_w4(wbuf + (w_lane + 16) * 128 + w_col);
                uint4 a0_n = {}, a1_n = {}, v0_n = {};
                if (b < 3) {
                  const int bn = b + 1;
                  const int aoff_n = x_row0 * 128 + ((2 * bn + (lane >> 4)) ^ (lane & 7)) * 16;
                  a0_n = ldm_x4(xbuf + aoff_n);
                  a1_n = ldm_x4(xbuf + aoff_n + 16 * 128);
                  const int w_coln = ((2 * bn + ((lane >> 3) & 1)) ^ (lane & 7)) * 16;
                  v0_n = ldm_w4(wbuf + w_lane * 128 + w_coln);
                } else {
                  if (rel_x) mbar_arrive(rel_xb);
                  mbar_arrive(rel_w);
                }
                mma_f8f4(acc[0][acc_off + 0], a0_c, v0_c.x, v0_c.y, as0, bs[0], b);
                mma_f8f4(acc[0][acc_off + 1], a0_c, v0_c.z, v0_c.w, as0, bs[1], b);
                mma_f8f4(acc[1][acc_off + 0], a1_c, v0_c.x, v0_c.y, as1, bs[0], b);
                mma_f8f4(acc[1][acc_off + 1], a1_c, v0_c.z, v0_c.w, as1, bs[1], b);
                mma_f8f4(acc[0][acc_off + 2], a0_c, v1_c.x, v1_c.y, as0, bs[2], b);
                mma_f8f4(acc[0][acc_off + 3], a0_c, v1_c.z, v1_c.w, as0, bs[3], b);
                mma_f8f4(acc[1][acc_off + 2], a1_c, v1_c.x, v1_c.y, as1, bs[2], b);
                mma_f8f4(acc[1][acc_off + 3], a1_c, v1_c.z, v1_c.w, as1, bs[3], b);
                a0_c = a0_n;
                a1_c = a1_n;
                v0_c = v0_n;
              }
            } else {
#pragma unroll
              for (int b = 0; b < 4; ++b) {
                const int aoff = x_row0 * 128 + ((2 * b + (lane >> 4)) ^ (lane & 7)) * 16;
                const uint4 a0 = ldm_x4(xbuf + aoff);
                if (b == 3 && rel_x) mbar_arrive(rel_xb);
                const int w_col = ((2 * b + ((lane >> 3) & 1)) ^ (lane & 7)) * 16;
                const uint4 v0 = ldm_w4(wbuf + w_lane * 128 + w_col);
                const uint4 v1 = ldm_w4(wbuf + (w_lane + 16) * 128 + w_col);
                if (b == 3) mbar_arrive(rel_w);
                mma_f8f4(acc[0][acc_off + 0], a0, v0.x, v0.y, as0, bs[0], b);
                mma_f8f4(acc[0][acc_off + 1], a0, v0.z, v0.w, as0, bs[1], b);
                mma_f8f4(acc[0][acc_off + 2], a0, v1.x, v1.y, as0, bs[2], b);
                mma_f8f4(acc[0][acc_off + 3], a0, v1.z, v1.w, as0, bs[3], b);
              }
            }
          };

          run_half(w1buf, we_b + 8 * ws1, false, 0u, 0);
          ++w_step;

          const int ws3 = w_step % Dw;
          const u32 w3buf = base + W_off + ws3 * W_step;
          mbar_wait(wf_b + 8 * ws3, (w_step / Dw) & 1);
#pragma unroll
          for (int j = 0; j < 4; ++j) bs[j] = scw3[4 * (n + j * 8 + g)];
          run_half(w3buf, we_b + 8 * ws3, true, xe_b + 8 * xs_slot, 4);
          ++w_step;
        } else {
          mbar_arrive(we_b + 8 * ws1);
          ++w_step;
          const int ws3 = w_step % Dw;
          mbar_wait(wf_b + 8 * ws3, (w_step / Dw) & 1);
          mbar_arrive(xe_b + 8 * xs_slot);
          mbar_arrive(we_b + 8 * ws3);
          ++w_step;
        }
        ++x_step;
      }
      int tidx_ep, col_ep;
      decode_b0(b0, tidx_ep, col_ep);
      const int4 tile_ep = tiles[tidx_ep];
      const int p = tile_ep.y, cnt = tile_ep.z;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const int r = m + g + 8 * h, pos = (p + r) * kI + col_ep + n;
        if (r < cnt) activate_pico(acc[h / 2], h & 1, rw[p + r], y + pos, ys + pos / 32, q);
      }
      if constexpr (OrderMode != 2) b0 += stride;
    }
  }
}

// ---- W2: 128-row Resident-Y 16-warp Hardware-LDSM kernel (512 threads, STACK:0, LOCAL:0) ----

constexpr int YBytes128 = 128 * kI;           // 73,728 B
constexpr int WStage64 = 128 * 64;           // 8,192 B
constexpr int WScale128 = 128 * (kI / 32);   // 2,304 B
constexpr int TileY128Bytes = YBytes128 + 2 * WStage64 + 128 * (kI / 32) + 2 * WScale128;  // 97,024 B
static_assert(TileY128Bytes == 97024, "TileY128Bytes mismatch");

// tiles128: Pico int4 {e, begin, count, expert_picks} in STRICT ASCENDING EXPERT ID ORDER!
// pair[p] = token * 6 + ord (ord = 0..5 in ascending expert ID order).
// kRs == false: writes BF16 [rows][5120] to flat_out (adds optional ws_shout BF16 [rows][5120]).
// kRs == true:  writes contiguous quarter BF16 bands into comm::send_buf(ch, s0 + w), pipelines
//               kOpReduceScatter across waves w = 0 .. (40 / band_slices - 1), adds optional
//               ws_shout before RS and/or sh_sub after RS, and writes BF16 out [n_own][ld_out].
template <bool kRs, int TmpMode, bool PersistFast = false>
__global__ __launch_bounds__(512, 1) void k_w2_tile_y_128_w4_16w(
    const __grid_constant__ CUtensorMap y, const __grid_constant__ CUtensorMap y_tail,
    const __grid_constant__ CUtensorMap w64, const __grid_constant__ CUtensorMap tail64,
    const byte* __restrict__ ys, const byte* __restrict__ ws, const int4* __restrict__ tiles,
    const int* __restrict__ nt_dev, const int* __restrict__ pair, int rows, int rq, int band_slices,
    const __nv_bfloat16* __restrict__ ws_shout, const __nv_bfloat16* __restrict__ sh_sub,
    byte* __restrict__ tmp_raw, __nv_bfloat16* __restrict__ flat_out, size_t ld_out,
    const __grid_constant__ comm::DevChannel ch, int cold_w_mode,
    const __grid_constant__ W73HcPost hc_post, int shout_lr0, int shout_rq) {
  static_assert(TmpMode == 0 || TmpMode == 1, "TmpMode 0=FP32, 1=BF16");
  auto grid = cooperative_groups::this_grid();
  extern __shared__ __align__(1024) byte data[];
  __shared__ u64 bars[5], sbars[2];
  __shared__ int claim;
  __shared__ int s_wv_slices;

  const int t = threadIdx.x, warp = t >> 5, l = t & 31, g = l >> 2, q = l & 3;
  const int mq = warp >> 1, cq = warp & 1;
  const int m = mq * 16, n = cq * 32;
  const int nt = *nt_dev;
  const int band_cols = band_slices * 128;
  const int num_waves = (kColBlks + band_slices - 1) / band_slices;
  const uint64_t s0 = kRs ? comm::next_seq(ch) : 0ull;

  byte* const stage_mem = data + YBytes128;
  uint16_t* const sy = reinterpret_cast<uint16_t*>(stage_mem + 2 * WStage64);
  uint16_t* const sw = sy + 128 * 9;
  const u32 base = sm(data), bar = sm(bars);


  const size_t part_bytes = (size_t)band_slices * (size_t)rows * 128u *
                            (TmpMode == 0 ? sizeof(float) : sizeof(uint16_t));
  int* const flags = reinterpret_cast<int*>(tmp_raw + part_bytes);
  int* const counters = flags + (size_t)band_slices * rows;
  float* const tmp_f32 = reinterpret_cast<float*>(tmp_raw);

  const int tid_g = blockIdx.x * 512 + t;
  const int stride_g = gridDim.x * 512;
  for (int i = tid_g; i < band_slices * rows; i += stride_g) flags[i] = 0;
  if (!blockIdx.x && t < kColBlks) counters[t] = 0;
  if (!t) {
    mbar_init(bar, 1);
    mbar_init(bar + 8, 1);
    mbar_init(bar + 16, 512);
    mbar_init(bar + 24, 512);
    mbar_init(bar + 32, 5);
    mbar_init(sm(&sbars[0]), 1);
    mbar_init(sm(&sbars[1]), 1);
    mbar_publish();
  }
  grid.sync();

  auto reduce_band = [&](int rw, uint64_t seq) {
    if constexpr (kRs) {
      const int n_own = max(0, min(rq, rows - ch.rank * rq));
      if (n_own <= 0) return;
      const int bc0 = rw * band_cols;
      const int rw_slices = min(band_slices, kColBlks - rw * band_slices);
      const int rw_cols = rw_slices * 128;
      const int cols8 = rw_cols >> 3;
      const size_t qbytes = (size_t)rq * (size_t)rw_cols * 2u;
      const size_t qoff = (size_t)ch.rank * qbytes;
      const size_t tot8 = (size_t)n_own * (size_t)cols8;
      for (size_t i = (size_t)tid_g; i < tot8; i += (size_t)stride_g) {
        const int r = (int)(i / (size_t)cols8);
        const int c8 = (int)(i - (size_t)r * (size_t)cols8) << 3;
        float f[8];
        comm::sum8_bf16(ch, seq, qoff + i * 16u, f);
        if (sh_sub) {
          const uint4 sv = ld_hint_u4(sh_sub + (size_t)r * ld_out + bc0 + c8, cold_hint());
          f[0] += bf16_lo(sv.x), f[1] += bf16_hi(sv.x);
          f[2] += bf16_lo(sv.y), f[3] += bf16_hi(sv.y);
          f[4] += bf16_lo(sv.z), f[5] += bf16_hi(sv.z);
          f[6] += bf16_lo(sv.w), f[7] += bf16_hi(sv.w);
        }
        const uint4 sub_bits = make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                                          pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
        if (hc_post.x_out == nullptr) {
          st_hint_u4(flat_out + (size_t)r * ld_out + bc0 + c8, sub_bits, cold_hint());
        } else {
          // 0-ULP fused FFN hc_post_comb during RDMA wave overlap (Apache-2.0 concept credit:
          // Aldrise/aldrise-dsv41-spark v2.0.1 FUSE_RS_MHC / W73_RS_MHC_L2OPT).
          const float sf0 = bf16_lo(sub_bits.x), sf1 = bf16_hi(sub_bits.x);
          const float sf2 = bf16_lo(sub_bits.y), sf3 = bf16_hi(sub_bits.y);
          const float sf4 = bf16_lo(sub_bits.z), sf5 = bf16_hi(sub_bits.z);
          const float sf6 = bf16_lo(sub_bits.w), sf7 = bf16_hi(sub_bits.w);
          const __nv_bfloat16* const mrow = hc_post.mid + (size_t)r * (4u * kH) + (size_t)(bc0 + c8);
          const uint4 mx0 = ld_hint_u4(mrow + (size_t)0 * kH, cold_hint());
          const uint4 mx1 = ld_hint_u4(mrow + (size_t)1 * kH, cold_hint());
          const uint4 mx2 = ld_hint_u4(mrow + (size_t)2 * kH, cold_hint());
          const uint4 mx3 = ld_hint_u4(mrow + (size_t)3 * kH, cold_hint());
          __nv_bfloat16* const xrow = hc_post.x_out + (size_t)r * (4u * kH) + (size_t)(bc0 + c8);
#pragma unroll 1
          for (int j = 0; j < 4; ++j) {
            const float mp = __ldg(hc_post.f_post + (size_t)r * 4u + j);
            const float c0 = __ldg(hc_post.f_comb + (size_t)r * 16u + j);
            const float c1 = __ldg(hc_post.f_comb + (size_t)r * 16u + 4u + j);
            const float c2 = __ldg(hc_post.f_comb + (size_t)r * 16u + 8u + j);
            const float c3 = __ldg(hc_post.f_comb + (size_t)r * 16u + 12u + j);
            auto mix1 = [&](float sv, float x0, float x1, float x2, float x3) -> float {
              float v = __fadd_rn(__fmul_rn(c0, x0), __fmul_rn(c1, x1));
              v = __fadd_rn(v, __fmul_rn(c2, x2));
              v = __fadd_rn(v, __fmul_rn(c3, x3));
              return __fadd_rn(__fmul_rn(mp, sv), v);
            };
            const uint4 out_bits = make_uint4(
                pack_bf16x2(mix1(sf0, bf16_lo(mx0.x), bf16_lo(mx1.x), bf16_lo(mx2.x), bf16_lo(mx3.x)),
                            mix1(sf1, bf16_hi(mx0.x), bf16_hi(mx1.x), bf16_hi(mx2.x), bf16_hi(mx3.x))),
                pack_bf16x2(mix1(sf2, bf16_lo(mx0.y), bf16_lo(mx1.y), bf16_lo(mx2.y), bf16_lo(mx3.y)),
                            mix1(sf3, bf16_hi(mx0.y), bf16_hi(mx1.y), bf16_hi(mx2.y), bf16_hi(mx3.y))),
                pack_bf16x2(mix1(sf4, bf16_lo(mx0.z), bf16_lo(mx1.z), bf16_lo(mx2.z), bf16_lo(mx3.z)),
                            mix1(sf5, bf16_hi(mx0.z), bf16_hi(mx1.z), bf16_hi(mx2.z), bf16_hi(mx3.z))),
                pack_bf16x2(mix1(sf6, bf16_lo(mx0.w), bf16_lo(mx1.w), bf16_lo(mx2.w), bf16_lo(mx3.w)),
                            mix1(sf7, bf16_hi(mx0.w), bf16_hi(mx1.w), bf16_hi(mx2.w), bf16_hi(mx3.w))));
            st_hint_u4(xrow + (size_t)j * kH, out_bits, cold_hint());
          }
        }
      }
    }
  };

  const uint16_t* const ys16 = reinterpret_cast<const uint16_t*>(ys);
  const unsigned qmask = 15u << (l & 28);
  int iter = 0, yphase = 0, sphase = 0;

#pragma unroll 1
  for (int wv = 0; wv < num_waves; ++wv) {
    const int start_col = wv * band_cols;
    if (!t) s_wv_slices = min(band_slices, kColBlks - wv * band_slices);
    __syncthreads();
    const int epoch = start_col * kK;
    __nv_bfloat16* const mr = kRs ? reinterpret_cast<__nv_bfloat16*>(comm::send_buf(ch, s0 + wv)) : flat_out;

    for (;;) {
      if (!t) claim = atomicAdd(counters + wv, 1);
      __syncthreads();
      const int task = claim;
      __syncthreads();
      if (task >= nt) break;
      const int4 tile = tiles[task];
      const int e = tile.x, first = tile.y, cnt = tile.z;
      if (cnt <= 0) continue;
      const int pcs = (cnt + 31) >> 5;
      const bool last_exp = (task + 1 >= nt) || (tiles[task + 1].x != e);
      const u64 w_hint = (cold_w_mode == 1) ? cold_hint()
                       : (cold_w_mode == 2) ? (last_exp ? cold_hint() : half_cold_hint())
                                            : (last_exp ? cold_hint() : stream_hint());

      if (warp < 5 && elect_one()) {
        const u32 yb = bar + 32;
        if (warp < 4) {
          mbar_expect(yb, pcs * 32 * 128);
          const u32 dst = base + warp * 16384;
#pragma unroll
          for (int p = 0; p < 4; ++p)
            if (p < pcs) tma3d(dst + p * 4096, y, 128 * warp, first + p * 32, 0, yb, cold_hint());
        } else {
          mbar_expect(yb, pcs * 32 * 64);
#pragma unroll
          for (int p = 0; p < 4; ++p)
            if (p < pcs) tma3d(base + 65536 + p * 2048, y_tail, 512, first + p * 32, 0, yb, cold_hint());
        }
      }
      for (int i = t; i < cnt * 9; i += 512) sy[i] = ys16[(size_t)first * 9 + i];
      const int row_l = m + (l & 15);
      const int sig_l = pair[first + min(row_l, cnt - 1)];

      auto stage_w = [&](int sl, int step, int it_base) {
        const int s = (it_base + step) & 1;
        const int k = step >> 1, nh = step & 1;
        const u32 dst = base + YBytes128 + s * WStage64, fb = bar + s * 8;
        const int ccol = start_col + 128 * sl + 64 * nh;
        if (k == 4) {
          mbar_expect(fb, 32 * 64);
          tma3d(dst, tail64, 0, ccol >> 1, e, fb, w_hint);
        } else {
          mbar_expect(fb, 64 * 64);
          tma3d(dst, w64, 0, ccol, e * 4 + k, fb, w_hint);
        }
      };
      auto stage_scales = [&](int sl) {
        mbar_expect(sm(&sbars[sl & 1]), WScale128);
        const u32 dst = sm(sw) + (sl & 1) * WScale128;
        const byte* src = ws + ((size_t)e * kH + start_col + sl * 128) * 18;
        asm volatile(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
            "[%0], [%1], %2, [%3];" ::"r"(dst),
            "l"(src), "r"(WScale128), "r"(sm(&sbars[sl & 1]))
            : "memory");
      };
      if (warp == 0 && elect_one()) {
        stage_w(0, 0, iter);
        stage_w(0, 1, iter);
        stage_scales(0);
      }
      mbar_wait(bar + 32, yphase);
      yphase ^= 1;
      __syncthreads();

#pragma unroll 1
      for (int slice = 0; slice < s_wv_slices; ++slice) {
        const int col = start_col + 128 * slice;
        const uint16_t* const sc = sw + (slice & 1) * (WScale128 / 2);
        if (slice + 1 < s_wv_slices && warp == 0 && elect_one()) stage_scales(slice + 1);
        mbar_wait(sm(&sbars[slice & 1]), (sphase >> (slice & 1)) & 1);
        sphase ^= 1 << (slice & 1);
        Acc acc[2][4] = {};

#pragma unroll
        for (int step = 0; step < 10; ++step) {
          const int k = step >> 1, nh = step & 1;
          const int s = (iter + step) & 1;
          const u32 wbuf = base + YBytes128 + s * WStage64;
          const uint16_t* const sc_nh = sc + nh * (64 * 9);
          mbar_wait(bar + 8 * s, ((iter + step) >> 1) & 1);
          if (m < cnt) {
            const int nj = (k == 4) ? 2 : 4;
            const int yr = m + (l & 15);
            int sr = m + g + (q & 1) * 8;
            if (sr >= cnt) sr = cnt - 1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              if (j >= nj) break;
              uint4 a;
              if (k == 4) {
                const int chunk_y = 2 * j + (l >> 4);
                a = ldm_x4(base + 65536 + swz64(yr, chunk_y));
              } else {
                const int seg_y = (2 * j + (l >> 4)) ^ (l & 7);
                a = ldm_x4(base + k * 16384 + yr * 128 + seg_y * 16);
              }
              const int si = 2 * k + (j >> 1);
              const u32 sa = sy[sr * 9 + si];
#pragma unroll
              for (int c = 0; c < 4; c += 2) {
                const int row = n + c * 8 + (l & 7) + (l >> 4) * 8;
                const int wr = (k == 4) ? (row >> 1) : row;
                const int seg = 2 * j + ((l >> 3) & 1) + ((k == 4) ? (row & 1) * 4 : 0);
                const uint4 v = ldm_w4(wbuf + wr * 128 + (seg ^ (wr & 7)) * 16);
                const int sb = (n + c * 8 + g) * 9 + si;
                const u32 sb0 = sc_nh[sb];
                const u32 sb1 = sc_nh[sb + 72];
                if (j == nj - 1 && c == 2) mbar_arrive(bar + 16 + 8 * s);
                mma_f8f4(acc[nh][c], a, v.x, v.y, sa, sb0, j & 1);
                mma_f8f4(acc[nh][c + 1], a, v.z, v.w, sa, sb1, j & 1);
              }
            }
          } else {
            mbar_arrive(bar + 16 + 8 * s);
          }
          if (warp == 0 && elect_one()) {
            if (step < 8) {
              mbar_wait(bar + 16 + 8 * s, ((iter + step) >> 1) & 1);
              stage_w(slice, step + 2, iter);
            } else if (slice + 1 < s_wv_slices) {
              mbar_wait(bar + 16 + 8 * s, ((iter + step) >> 1) & 1);
              stage_w(slice + 1, step - 8, iter + 10);
            }
          }
        }
        iter += 10;

        int* const myflag = flags + (size_t)slice * rows + sig_l / kK;
        if (cq == 0 && l < 16 && row_l < cnt && (sig_l % kK)) acquire_backoff32(myflag, epoch + sig_l % kK);
        asm volatile("bar.sync %0, 64;" ::"r"(1 + mq) : "memory");
#pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int lrow = g + 8 * half;
            const int rr = m + lrow;
            const int idh = __shfl_sync(0xffffffffu, sig_l, lrow);
            float2 a[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) a[c] = make_float2(acc[nh][c].d[2 * half], acc[nh][c].d[2 * half + 1]);
            {
              const float2 t0 = (q & 2) ? a[0] : a[2];
              const float2 t1 = (q & 2) ? a[1] : a[3];
              const float2 s0 = make_float2(__shfl_xor_sync(qmask, t0.x, 2, 4), __shfl_xor_sync(qmask, t0.y, 2, 4));
              const float2 s1 = make_float2(__shfl_xor_sync(qmask, t1.x, 2, 4), __shfl_xor_sync(qmask, t1.y, 2, 4));
              if (!(q & 2)) {
                a[2] = s0;
                a[3] = s1;
              } else {
                a[0] = s0;
                a[1] = s1;
              }
            }
            {
              const float2 u0 = (q & 1) ? a[0] : a[1];
              const float2 u1 = (q & 1) ? a[2] : a[3];
              const float2 r0 = make_float2(__shfl_xor_sync(qmask, u0.x, 1, 4), __shfl_xor_sync(qmask, u0.y, 1, 4));
              const float2 r1 = make_float2(__shfl_xor_sync(qmask, u1.x, 1, 4), __shfl_xor_sync(qmask, u1.y, 1, 4));
              if (!(q & 1)) {
                a[1] = r0;
                a[3] = r1;
              } else {
                a[0] = r0;
                a[2] = r1;
              }
            }
            if (rr < cnt) {
              const int token = idh / kK, ord = idh % kK;
              const int coloff = nh * 64 + n + 8 * q;
              auto store_final = [&]() {
                if (ws_shout) {
                  const int sh_tok = (kRs && shout_rq > 0) ? ((token / rq) * shout_rq + shout_lr0 + (token % rq)) : token;
                  const uint4 sv = __ldcs(reinterpret_cast<const uint4*>(ws_shout + (size_t)sh_tok * kH + col + coloff));
                  a[0].x += bf16_lo(sv.x), a[0].y += bf16_hi(sv.x);
                  a[1].x += bf16_lo(sv.y), a[1].y += bf16_hi(sv.y);
                  a[2].x += bf16_lo(sv.z), a[2].y += bf16_hi(sv.z);
                  a[3].x += bf16_lo(sv.w), a[3].y += bf16_hi(sv.w);
                }
                const uint4 bits = make_uint4(pack_bf16x2(a[0].x, a[0].y), pack_bf16x2(a[1].x, a[1].y),
                                              pack_bf16x2(a[2].x, a[2].y), pack_bf16x2(a[3].x, a[3].y));
                if constexpr (kRs) {
                  const size_t pos = (size_t)token * (size_t)(s_wv_slices * 128) + (size_t)slice * 128u + (size_t)coloff;
                  st_hint_u4(mr + pos, bits, cold_hint());
                } else {
                  st_hint_u4(mr + (size_t)token * kH + col + coloff, bits, cold_hint());
                }
              };
              if constexpr (TmpMode == 0) {
                float* ptr = tmp_f32 + ((size_t)slice * rows + token) * 128u + coloff;
                if (ord) {
                  float4 p0, p1;
                  if constexpr (PersistFast) {
                    // L1-bypass (cq==1 safe) + no L2::cache_hint/createpolicy when tmp_f32 is HW-pinned in persisting L2.
                    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                                 : "=f"(p0.x), "=f"(p0.y), "=f"(p0.z), "=f"(p0.w)
                                 : "l"(ptr) : "memory");
                    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                                 : "=f"(p1.x), "=f"(p1.y), "=f"(p1.z), "=f"(p1.w)
                                 : "l"(ptr + 4) : "memory");
                  } else {
                    const u64 rh = (ord == kK - 1) ? cold_hint() : keep_hint();
                    p0 = read4_hint(ptr, rh);
                    p1 = read4_hint(ptr + 4, rh);
                  }
                  a[0].x += p0.x;
                  a[0].y += p0.y;
                  a[1].x += p0.z;
                  a[1].y += p0.w;
                  a[2].x += p1.x;
                  a[2].y += p1.y;
                  a[3].x += p1.z;
                  a[3].y += p1.w;
                }
                if (ord == kK - 1) {
                  store_final();
                } else if constexpr (PersistFast) {
                  asm volatile("st.global.wb.v4.f32 [%0], {%1,%2,%3,%4};"
                               :: "l"(ptr), "f"(a[0].x), "f"(a[0].y), "f"(a[1].x), "f"(a[1].y) : "memory");
                  asm volatile("st.global.wb.v4.f32 [%0], {%1,%2,%3,%4};"
                               :: "l"(ptr + 4), "f"(a[2].x), "f"(a[2].y), "f"(a[3].x), "f"(a[3].y) : "memory");
                } else {
                  write4_hint(ptr, make_float4(a[0].x, a[0].y, a[1].x, a[1].y), keep_hint());
                  write4_hint(ptr + 4, make_float4(a[2].x, a[2].y, a[3].x, a[3].y), keep_hint());
                }
              } else {
                __nv_bfloat16* ptr = reinterpret_cast<__nv_bfloat16*>(tmp_raw) +
                                     ((size_t)slice * rows + token) * 128u + coloff;
                if (ord) {
                  const uint4 pv = ld_hint_u4(ptr, keep_hint());
                  a[0].x += bf16_lo(pv.x), a[0].y += bf16_hi(pv.x);
                  a[1].x += bf16_lo(pv.y), a[1].y += bf16_hi(pv.y);
                  a[2].x += bf16_lo(pv.z), a[2].y += bf16_hi(pv.z);
                  a[3].x += bf16_lo(pv.w), a[3].y += bf16_hi(pv.w);
                }
                if (ord == kK - 1) {
                  store_final();
                } else {
                  const uint4 bits = make_uint4(pack_bf16x2(a[0].x, a[0].y), pack_bf16x2(a[1].x, a[1].y),
                                                pack_bf16x2(a[2].x, a[2].y), pack_bf16x2(a[3].x, a[3].y));
                  st_hint_u4(ptr, bits, keep_hint());
                }
              }
            }
          }
        }
        asm volatile("bar.sync %0, 64;" ::"r"(1 + mq) : "memory");
        if (cq == 0 && l < 16 && row_l < cnt) {
          if (sig_l % kK != kK - 1) {
            release32(myflag, epoch + sig_l % kK + 1);
          } else if constexpr (TmpMode == 0) {
            if constexpr (!PersistFast) {
              byte* dp = tmp_raw + ((size_t)slice * rows + (sig_l / kK)) * 512u;
              asm volatile("discard.global.L2 [%0],128;" ::"l"(dp) : "memory");
              asm volatile("discard.global.L2 [%0],128;" ::"l"(dp + 128) : "memory");
              asm volatile("discard.global.L2 [%0],128;" ::"l"(dp + 256) : "memory");
              asm volatile("discard.global.L2 [%0],128;" ::"l"(dp + 384) : "memory");
            }
          } else {
            byte* dp = tmp_raw + ((size_t)slice * rows + (sig_l / kK)) * 256u;
            asm volatile("discard.global.L2 [%0],128;" ::"l"(dp) : "memory");
            asm volatile("discard.global.L2 [%0],128;" ::"l"(dp + 128) : "memory");
          }
        }
        if (slice == s_wv_slices - 1) __syncthreads();
      }
    }

    if constexpr (kRs) {
      // Zero any padding rows [rows, 4*rq) in mr (send_buf for wave wv) before posting.
      const int total_rows = 4 * rq;
      if (rows < total_rows) {
        const size_t pad_start = (size_t)rows * (size_t)(s_wv_slices << 4);
        const size_t pad_end = (size_t)total_rows * (size_t)(s_wv_slices << 4);
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (size_t i = pad_start + (size_t)tid_g; i < pad_end; i += (size_t)stride_g)
          reinterpret_cast<uint4*>(mr)[i] = z4;
      }
      const size_t qbytes = (size_t)rq * (size_t)(s_wv_slices * 128) * 2u;
      if (wv == 0) {
        comm::post_grid(ch, s0, (uint32_t)(4u * qbytes), comm::kOpReduceScatter);
      } else {
        comm::wait_all(ch, s0 + wv - 1);
        comm::post_grid(ch, s0 + wv, (uint32_t)(4u * qbytes), comm::kOpReduceScatter);
        reduce_band(wv - 1, s0 + wv - 1);
      }
    }
    grid.sync();
  }

  if constexpr (kRs) {
    comm::wait_all(ch, s0 + num_waves - 1);
    reduce_band(num_waves - 1, s0 + num_waves - 1);
    comm::finish_grid(ch, s0 + num_waves - 1);
  }
}

// ---- Host TMA map cache & launchers ----------------------------------------------------------

inline cudaError_t encode_map_3d(CUtensorMap& tm, const byte* ptr, int width, int rows, int experts, int bw, int bh,
                                 bool fp4, CUtensorMapSwizzle swz) {
  cuuint64_t dim[] = {uint64_t(fp4 ? width * 2 : width), uint64_t(rows), uint64_t(experts)};
  cuuint64_t stride[] = {uint64_t(width), size_t(width) * size_t(rows)};
  cuuint32_t box[] = {uint32_t(bw), uint32_t(bh), 1u}, elem[] = {1u, 1u, 1u};
  CUresult res = cuTensorMapEncodeTiled(
      &tm, fp4 ? CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B : CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<byte*>(ptr), dim,
      stride, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE, swz, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return res == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

inline cudaError_t encode_x_map_2d(CUtensorMap& tm, const byte* xq, int max_rows) {
  cuuint64_t dim[] = {uint64_t(kH), uint64_t(max_rows)};
  cuuint64_t stride[] = {uint64_t(kH)};  // Pico xq is tightly packed [M][5120]
  cuuint32_t box[] = {128u, 1u}, elem[] = {1u, 1u};
  CUresult res = cuTensorMapEncodeTiled(
      &tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<byte*>(xq), dim, stride, box, elem,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return res == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

struct WeightMaps {
  const byte* w1 = nullptr;
  const byte* w3 = nullptr;
  const byte* s1 = nullptr;
  const byte* s3 = nullptr;
  const byte* w2 = nullptr;
  int E = 0;
  CUtensorMap w1_192{}, w3_192{}, s1_192{}, s3_192{};
  CUtensorMap w64{}, tail64{};
};

inline const WeightMaps& get_weight_maps(const MoeWeights& w, int E) {
  static std::mutex mu;
  static std::vector<WeightMaps> cache;
  std::lock_guard<std::mutex> lk(mu);
  for (const auto& m : cache) {
    if (m.w1 == w.w1 && m.w3 == w.w3 && m.s1 == w.s1 && m.s3 == w.s3 && m.w2 == w.w2 && m.E == E) return m;
  }
  WeightMaps m{};
  m.w1 = w.w1;
  m.w3 = w.w3;
  m.s1 = w.s1;
  m.s3 = w.s3;
  m.w2 = w.w2;
  m.E = E;
  CUDA_CHECK(encode_map_3d(m.w1_192, w.w1, 64, kI, E * 40, 128, 192, true, CU_TENSOR_MAP_SWIZZLE_128B));
  CUDA_CHECK(encode_map_3d(m.w3_192, w.w3, 64, kI, E * 40, 128, 192, true, CU_TENSOR_MAP_SWIZZLE_128B));
  CUDA_CHECK(encode_map_3d(m.s1_192, w.s1, 16, kI, E * 10, 16, 192, false, CU_TENSOR_MAP_SWIZZLE_NONE));
  CUDA_CHECK(encode_map_3d(m.s3_192, w.s3, 16, kI, E * 10, 16, 192, false, CU_TENSOR_MAP_SWIZZLE_NONE));
  CUDA_CHECK(encode_map_3d(m.w64, w.w2, 64, kH, E * 4, 128, 64, true, CU_TENSOR_MAP_SWIZZLE_128B));
  CUDA_CHECK(encode_map_3d(m.tail64, w.w2 + (size_t)E * kH * 256u, 64, kH / 2, E, 128, 32, true,
                           CU_TENSOR_MAP_SWIZZLE_128B));
  cache.push_back(m);
  return cache.back();
}

inline void ensure_w13_smem(bool& ok_dw3) {
  static std::once_flag once;
  static bool cached_ok_dw3 = false;
  std::call_once(once, [&]() {
    using U32 = UpW13_64x192<3, 2>;
    using U23 = UpW13_64x192<2, 3>;
    CUDA_CHECK(cudaFuncSetAttribute(k_w13_64x192<3, 2, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, U32::bytes));
    CUDA_CHECK(cudaFuncSetAttribute(k_w13_64x192<3, 2, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, U32::bytes));
    int max_smem = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
        max_smem >= U23::bytes + 1024 &&
        cudaFuncSetAttribute(k_w13_64x192<2, 3, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, U23::bytes) ==
            cudaSuccess &&
        cudaFuncSetAttribute(k_w13_64x192<2, 3, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, U23::bytes) ==
            cudaSuccess) {
      cached_ok_dw3 = true;
    }
  });
  ok_dw3 = cached_ok_dw3;
}

inline void ensure_w2_smem() {
  static std::once_flag once;
  std::call_once(once, []() {
    CUDA_CHECK(
        cudaFuncSetAttribute(k_w2_tile_y_128_w4_16w<false, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, TileY128Bytes));
      CUDA_CHECK(cudaFuncSetAttribute(k_w2_tile_y_128_w4_16w<false, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, TileY128Bytes));
    CUDA_CHECK(
        cudaFuncSetAttribute(k_w2_tile_y_128_w4_16w<false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, TileY128Bytes));
    CUDA_CHECK(
        cudaFuncSetAttribute(k_w2_tile_y_128_w4_16w<true, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, TileY128Bytes));
      CUDA_CHECK(cudaFuncSetAttribute(k_w2_tile_y_128_w4_16w<true, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, TileY128Bytes));
    CUDA_CHECK(
        cudaFuncSetAttribute(k_w2_tile_y_128_w4_16w<true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, TileY128Bytes));
  });
}

inline int w73_w13_mode_env() {
  const char* v = std::getenv("DSGB10_W73_W13_MODE");
  return (v && *v) ? std::atoi(v) : 0;  // 0: auto (<3,2,0>), 1:<3,2,2>, 2:<2,3,0>, 3:<3,2,0>, 4:<2,3,2>
}

inline int w73_w2_tmp_bf16_env() {
  const char* v = std::getenv("DSGB10_W73_W2_TMP_BF16");
  return (v && *v) ? (std::atoi(v) != 0 ? 1 : 0) : 0;  // Wave 6 Phase N2: strict pure-FP32 default (TmpMode=0)
}

inline int w73_w2_cold_w_env() {
  const char* v = std::getenv("DSGB10_W73_W2_COLD_W");
  const int x = (v && *v) ? std::atoi(v) : 1;  // default 1 (all cold() on W2 TMA loads, matches ALDRISE COLD_W=2)
  return (x >= 0 && x <= 2) ? x : 1;
}

inline int choose_band_slices(int M, int rq, bool rs, uint32_t ch_cap, int tmp_mode) {
  static const int l2_pers_env = [] {
    const char* e = std::getenv("DSGB10_W73_L2_PERSIST");
    return (e && *e) ? std::atoi(e) : 1;
  }();
  const uint64_t eb = (tmp_mode == 0) ? 4ull : 2ull;
  // GB10 persisting L2 cap is 16 MiB; exceeding it disables PersistFast and loses ~1,450 tok/s!
  const uint64_t l2_budget = (tmp_mode == 0 && l2_pers_env > 0 && M >= 2048) ? (16ull << 20) : (21ull << 20);
  auto ok = [&](int b) {
    if ((uint64_t)b * (uint64_t)M * 128ull * eb > l2_budget && b > 1) return false;
    if (rs) {
      const uint64_t post_bytes = 4ull * (uint64_t)rq * (uint64_t)b * 128ull * 2ull;
      if (post_bytes > (uint64_t)ch_cap) return false;
    }
    return true;
  };
  if (const char* ev = std::getenv("DSGB10_W73_W2_B"); ev && *ev) {
    const int forced = std::atoi(ev);
    if (forced >= 1 && forced <= 40 &&
        (!rs || 4ull * (uint64_t)rq * (uint64_t)forced * 128ull * 2ull <= (uint64_t)ch_cap)) {
      return forced;
    }
  }
  const int max_b = (rs && M >= 4096) ? 5 : 40;
  for (int b : {40, 20, 10, 8, 5, 4, 3, 2, 1}) {
    if (b > max_b) continue;
    if (ok(b)) return b;
  }
  return 1;
}

inline size_t w2_scratch_bytes(int M, int band_slices, int tmp_mode) {
  const size_t part = (size_t)band_slices * (size_t)M * 128u * (tmp_mode == 0 ? sizeof(float) : sizeof(uint16_t));
  return part + ((size_t)band_slices * (size_t)M + (size_t)kColBlks) * sizeof(int);
}

inline void launch_w13_64x192(const MoeWeights& w, int E, const uint8_t* xq, const uint8_t* xs, int M,
                             const int4* tiles, const int* nt_dev, const int* perm_tok, const float* perm_w,
                             uint8_t* hq, uint8_t* hs, int* claim_ctr, cudaStream_t st, int x_rows = 0) {
  if (!w.w73 || w.w73_E != E) die("w73::launch_w13_64x192: w.w73=%d w73_E=%d E=%d", (int)w.w73, w.w73_E, E);
  bool ok_dw3 = false;
  ensure_w13_smem(ok_dw3);
  const WeightMaps& wm = get_weight_maps(w, E);
  CUtensorMap x_map{};
  CUDA_CHECK(encode_x_map_2d(x_map, xq, x_rows > 0 ? x_rows : M));
  const int mode = w73_w13_mode_env();
  const int blocks = 48;
  const bool pick_32_0 = (mode == 3) || (mode == 0) || (mode == 2 && !ok_dw3);
  const bool pick_23_0 = (mode == 2 && ok_dw3);
  const bool pick_23_2 = (mode == 4 && ok_dw3);
  if (pick_23_0) {
    using U = UpW13_64x192<2, 3>;
    k_w13_64x192<2, 3, 0><<<blocks, U::T, U::bytes, st>>>(wm.w1_192, wm.w3_192, wm.s1_192, wm.s3_192, x_map, xs,
                                                          tiles, perm_tok, perm_w, hq, hs, nt_dev, kH / 32, nullptr);
  } else if (pick_23_2) {
    using U = UpW13_64x192<2, 3>;
    k_w13_64x192<2, 3, 2><<<blocks, U::T, U::bytes, st>>>(wm.w1_192, wm.w3_192, wm.s1_192, wm.s3_192, x_map, xs,
                                                          tiles, perm_tok, perm_w, hq, hs, nt_dev, kH / 32, claim_ctr);
  } else if (pick_32_0) {
    using U = UpW13_64x192<3, 2>;
    k_w13_64x192<3, 2, 0><<<blocks, U::T, U::bytes, st>>>(wm.w1_192, wm.w3_192, wm.s1_192, wm.s3_192, x_map, xs,
                                                          tiles, perm_tok, perm_w, hq, hs, nt_dev, kH / 32, nullptr);
  } else {
    using U = UpW13_64x192<3, 2>;
    k_w13_64x192<3, 2, 2><<<blocks, U::T, U::bytes, st>>>(wm.w1_192, wm.w3_192, wm.s1_192, wm.s3_192, x_map, xs,
                                                          tiles, perm_tok, perm_w, hq, hs, nt_dev, kH / 32, claim_ctr);
  }
  CUDA_CHECK(cudaGetLastError());
}

inline bool w2_can_persist(size_t part_bytes, int tmp_mode) {
  static const int l2_pers_env = [] {
    const char* e = std::getenv("DSGB10_W73_L2_PERSIST");
    return (e && *e) ? std::atoi(e) : 1;
  }();
  static const int max_persist = [] {
    int dev = 0, mp = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&mp, cudaDevAttrMaxPersistingL2CacheSize, dev) != cudaSuccess) return 0;
    return mp;
  }();
  return (l2_pers_env > 0) && (max_persist >= (16 << 20)) && (tmp_mode == 0) &&
         (part_bytes >= (4u << 20)) && (part_bytes <= (16u << 20));
}

inline bool begin_w2_persist(void* tmp_buf, size_t part_bytes, int tmp_mode, cudaStream_t st) {
  if (!w2_can_persist(part_bytes, tmp_mode)) return false;
  static const int max_persist = [] {
    int dev = 0, mp = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&mp, cudaDevAttrMaxPersistingL2CacheSize, dev) != cudaSuccess) return 0;
    return mp;
  }();
  CUDA_CHECK(cudaStreamSynchronize(st));
  const size_t lim = std::min((size_t)max_persist, part_bytes);
  (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, lim);
  cudaStreamAttrValue av{};
  av.accessPolicyWindow.base_ptr = tmp_buf;
  av.accessPolicyWindow.num_bytes = part_bytes;
  av.accessPolicyWindow.hitRatio = 1.0f;
  av.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
  av.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
  CUDA_CHECK(cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &av));
  return true;
}

inline void end_w2_persist(void* /*tmp_buf*/, size_t /*part_bytes*/, cudaStream_t st) {
  cudaStreamAttrValue av{};
  av.accessPolicyWindow.num_bytes = 0;
  CUDA_CHECK(cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &av));
  CUDA_CHECK(cudaStreamSynchronize(st));
  (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
}

inline void launch_w2(const MoeWeights& w, int E, const uint8_t* hq, const uint8_t* hs, int M, const int4* tiles128,
                      const int* nt128_dev, const int* pair, void* tmp_buf, size_t tmp_cap_bytes,
                      const __nv_bfloat16* ws_shout, __nv_bfloat16* out, cudaStream_t st, bool rs,
                      const comm::DevChannel* ch_ptr, int rq, const __nv_bfloat16* sh_sub, size_t ld_out,
                      W73HcPost hc_post = {}, int hq_rows = 0, bool manage_persist = true,
                      bool persist_active = false, int forced_b = 0, int shout_lr0 = 0, int shout_rq = 0) {
  if (!w.w73 || w.w73_E != E) die("w73::launch_w2: w.w73=%d w73_E=%d E=%d", (int)w.w73, w.w73_E, E);
  if ((reinterpret_cast<uintptr_t>(tmp_buf) & 127u) != 0) die("w73::launch_w2: tmp_buf not 128B aligned");
  ensure_w2_smem();
  const int tmp_mode = w73_w2_tmp_bf16_env();
  const int cold_w = w73_w2_cold_w_env();
  const uint32_t ch_cap = rs ? ch_ptr->cap : 0u;
  const int band_slices = (forced_b >= 1 && forced_b <= 40) ? forced_b : choose_band_slices(M, rq, rs, ch_cap, tmp_mode);
  const size_t need = w2_scratch_bytes(M, band_slices, tmp_mode);
  if (need > tmp_cap_bytes)
    die("w73::launch_w2: scratch need=%zu > cap=%zu (M=%d B=%d tmp=%d)", need, tmp_cap_bytes, M, band_slices, tmp_mode);
  if (rs && (4ull * (uint64_t)rq * (uint64_t)band_slices * 128ull * 2ull > (uint64_t)ch_cap))
    die("w73::launch_w2: ch.cap=%u too small for rq=%d B=%d", ch_cap, rq, band_slices);

  const WeightMaps& wm = get_weight_maps(w, E);
  const int P = (hq_rows > 0) ? hq_rows : (M * kK);
  CUtensorMap y_map{}, y_tail_map{};
  CUDA_CHECK(encode_map_3d(y_map, hq, kI, P, 1, 128, 32, false, CU_TENSOR_MAP_SWIZZLE_128B));
  CUDA_CHECK(encode_map_3d(y_tail_map, hq, kI, P, 1, 64, 32, false, CU_TENSOR_MAP_SWIZZLE_64B));

  comm::DevChannel ch_val = rs ? *ch_ptr : comm::DevChannel{};
  byte* tmp_raw = static_cast<byte*>(tmp_buf);
  const byte* ws_ptr = w.s2;
  const int cold_w_arg = cold_w;
  const int rows_arg = M;
  const int rq_arg = rq;
  const int bs_arg = band_slices;
  const size_t ld_arg = ld_out;
  // Wave 6 Phase N4d/N4e: pin tmp_f32 (<= 16 MiB, leaving 8 MiB L2 free on GB10) in hardware L2 persisting cache
  // across all 20 k_w2 waves, and dispatch PersistFast (L1-bypass cg/wb, no L2::cache_hint, no discard) when pinned.
  const size_t part_bytes = (size_t)band_slices * (size_t)M * 128u * (tmp_mode == 0 ? sizeof(float) : sizeof(uint16_t));
  static const int pf_env = [] {
    const char* e = std::getenv("DSGB10_W73_PERSIST_FAST");
    return (e && *e) ? std::atoi(e) : 1;
  }();
  const bool use_pers = manage_persist && w2_can_persist(part_bytes, tmp_mode);
  const bool use_pfast = (manage_persist ? use_pers : (persist_active && tmp_mode == 0)) && (pf_env > 0);
  const void* k = rs ? (tmp_mode ? (const void*)k_w2_tile_y_128_w4_16w<true, 1, false>
                                 : (use_pfast ? (const void*)k_w2_tile_y_128_w4_16w<true, 0, true>
                                              : (const void*)k_w2_tile_y_128_w4_16w<true, 0, false>))
                     : (tmp_mode ? (const void*)k_w2_tile_y_128_w4_16w<false, 1, false>
                                 : (use_pfast ? (const void*)k_w2_tile_y_128_w4_16w<false, 0, true>
                                              : (const void*)k_w2_tile_y_128_w4_16w<false, 0, false>));
  void* args[] = {&y_map,
                  &y_tail_map,
                  const_cast<CUtensorMap*>(&wm.w64),
                  const_cast<CUtensorMap*>(&wm.tail64),
                  const_cast<byte**>(&hs),
                  const_cast<byte**>(&ws_ptr),
                  const_cast<int4**>(&tiles128),
                  const_cast<int**>(&nt128_dev),
                  const_cast<int**>(&pair),
                  const_cast<int*>(&rows_arg),
                  const_cast<int*>(&rq_arg),
                  const_cast<int*>(&bs_arg),
                  const_cast<__nv_bfloat16**>(&ws_shout),
                  const_cast<__nv_bfloat16**>(&sh_sub),
                  &tmp_raw,
                  &out,
                  const_cast<size_t*>(&ld_arg),
                  &ch_val,
                  const_cast<int*>(&cold_w_arg),
                  &hc_post,
                  &shout_lr0,
                  &shout_rq};
  const bool did_pers = use_pers ? begin_w2_persist(tmp_raw, part_bytes, tmp_mode, st) : false;
  CUDA_CHECK(cudaLaunchCooperativeKernel(k, dim3(48), dim3(512), args, TileY128Bytes, st));
  if (did_pers) end_w2_persist(tmp_raw, part_bytes, st);
}

}  // namespace w73
}  // namespace dsk
