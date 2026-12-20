// RMSNorm (fp32 math, bf16 out, optionally fused with act_quant of the output) and the router's
// selection step (sqrt(softplus), bias for selection only, top-k, normalise, scale), as model.py.
#include <cmath>
#include <cuda_fp16.h>
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"

namespace dsk {

namespace {

// One CTA per row (K/8 threads, at most 1024).
__global__ void __launch_bounds__(1024) k_rmsnorm(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                  int D, float eps, __nv_bfloat16* __restrict__ y, uint8_t* __restrict__ q,
                                                  uint8_t* __restrict__ s) {
  __shared__ float red[264];
  const size_t row = blockIdx.x;
  pdl_wait();
  rmsnorm_rows(x + row * D, D, w, 1, D, eps, red, y ? y + row * D : nullptr, D, q ? q + row * D : nullptr, D,
               s ? s + row * (D / 32) : nullptr, nullptr, nullptr);
  pdl_launch_dependents();
}

// One warp per row (generic E <= 512).
__global__ void __launch_bounds__(128) k_router_topk(const float* __restrict__ logits, const float* __restrict__ bias,
                                                     int E, int M, int* __restrict__ idx, float* __restrict__ wts,
                                                     float route_scale) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  pdl_wait();
  if (warp >= M) {
    pdl_launch_dependents();
    return;
  }
  int id;
  float wv;
  router_row(logits + (size_t)warp * E, bias, E, route_scale, id, wv);
  pdl_launch_dependents();
  if (lane < kTopK) idx[warp * kTopK + lane] = id, wts[warp * kTopK + lane] = wv;
}

// Fast E=384 router_topk: KPER=12 (25% fewer SFU ops & zero bounds checks), bias preloaded before pdl_wait,
// pdl_launch_dependents right before stores (0-bit diff vs k_router_topk including exact tie-breaking).
template <int WPC>
__global__ void __launch_bounds__(32 * WPC) k_router_topk_384(const float* __restrict__ logits,
                                                              const float* __restrict__ bias, int M,
                                                              int* __restrict__ idx, float* __restrict__ wts,
                                                              float route_scale) {
  constexpr int kPer = 12;
  const int lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  float breg[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) breg[j] = __ldg(bias + lane + 32 * j);
  pdl_wait();
  if (warp >= M) {
    pdl_launch_dependents();
    return;
  }
  const float* lr = logits + (size_t)warp * 384;
  float sc[kPer], key[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) sc[j] = __ldcg(lr + lane + 32 * j);
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const float l = sc[j];
    const float sv = sqrtf(l > 20.f ? l : log1pf(expf(l)));
    sc[j] = sv;
    key[j] = sv + breg[j];
  }
  int my_id = 0;
  float my_sc = 0.f;
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    float bv = -INFINITY, bs = 0.f;
    int bj = 0;
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if (key[j] > bv) {
        bv = key[j];
        bs = sc[j];
        bj = j;
      }
    int be = bv == -INFINITY ? (1 << 30) : (lane + 32 * bj);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oe = __shfl_xor_sync(0xffffffffu, be, o);
      if (ov > bv || (ov == bv && oe < be)) bv = ov, be = oe;
    }
    const float sb = (be < 384) ? __shfl_sync(0xffffffffu, bs, be & 31) : 0.f;
    if (lane == k) my_id = be, my_sc = sb;
    if (lane == (be & 31) && be < 384) {
#pragma unroll
      for (int j = 0; j < kPer; ++j)
        if (j == bj) key[j] = -INFINITY;
    }
  }
  const float p0 = __shfl_sync(0xffffffffu, my_sc, 0);
  const float p1 = __shfl_sync(0xffffffffu, my_sc, 1);
  const float p2 = __shfl_sync(0xffffffffu, my_sc, 2);
  const float p3 = __shfl_sync(0xffffffffu, my_sc, 3);
  const float p4 = __shfl_sync(0xffffffffu, my_sc, 4);
  const float p5 = __shfl_sync(0xffffffffu, my_sc, 5);
  const float sum = (((p0 + p4) + p2) + ((p1 + p5) + p3)) + 1e-20f;
  pdl_launch_dependents();
  if (lane < kTopK)
    idx[warp * kTopK + lane] = (unsigned)my_id < 384u ? my_id : lane, wts[warp * kTopK + lane] = my_sc / sum * route_scale;
}

// wide64: batch-aware re-routing (night T3, common.cuh router_row_oea) for a whole step's rows in one CTA: the
// batch's core (every row's top k0), then each row's picks preferring the core among its top kp.
__global__ void __launch_bounds__(1024) k_router_topk_oea(const float* __restrict__ logits, const float* __restrict__ bias,
                                                          int E, int M, int* __restrict__ idx, float* __restrict__ wts,
                                                          float route_scale, int k0, int kp, const int* sess,
                                                          const int* rows) {
  __shared__ uint32_t cmask[16];
  const int tid = threadIdx.x, lane = tid & 31;
  pdl_launch_dependents();
  pdl_wait();
  if (tid < 16) cmask[tid] = 0;
  const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
  __syncthreads();
  for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
    int id;
    float w;
    router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);
    if (lane < k0) atomicOr(&cmask[id >> 5], 1u << (id & 31));
  }
  __syncthreads();
  for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
    int id;
    float w;
    if (multi) router_row_oea(logits + (size_t)r * E, bias, E, route_scale, cmask, k0, kp, id, w);
    else router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);  // exact: one session's rows: router_topk's
    if (lane < kTopK) idx[r * kTopK + lane] = id, wts[r * kTopK + lane] = w;
  }
}

// 1-read 320-thread RMSNorm for D=5120 (pure BF16 / FP8 only, 0-bit diff vs k_rmsnorm(..., threads=320)).
// Preloads static weight w before pdl_wait, streams x with L2::evict_first.
template <bool PIPE>
__global__ void __launch_bounds__(320) k_rmsnorm_5120(const __nv_bfloat16* __restrict__ x,
                                                      const __nv_bfloat16* __restrict__ w, int M, float eps,
                                                      __nv_bfloat16* __restrict__ yb, uint8_t* __restrict__ q,
                                                      uint8_t* __restrict__ qs) {
  __shared__ float ws[10];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint4 w0 = *reinterpret_cast<const uint4*>(w + 8 * tid);
  const uint4 w1 = *reinterpret_cast<const uint4*>(w + 8 * (tid + 320));
  pdl_wait();
  pdl_launch_dependents();
  size_t row = blockIdx.x;
  if (row >= (size_t)M) return;
  auto acc8 = [](const uint4& v, float& ss) {
    const uint32_t* vv = &v.x;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = bf16_lo(vv[j]), b = bf16_hi(vv[j]);
      ss = fmaf(a, a, ss);
      ss = fmaf(b, b, ss);
    }
  };
  auto emit8 = [&](size_t r_idx, const uint4& v, const uint4& wv, int c, float r) {
    const uint32_t* vv = &v.x;
    const uint32_t* wp = &wv.x;
    uint32_t p[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      p[j] = pack_bf16x2(bf16_lo(wp[j]) * (bf16_lo(vv[j]) * r),
                         bf16_hi(wp[j]) * (bf16_hi(vv[j]) * r));
    }
    if (yb) {
      *reinterpret_cast<uint4*>(yb + r_idx * 5120 + 8 * c) = make_uint4(p[0], p[1], p[2], p[3]);
    }
    if (q) {
      float y[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        y[2 * j] = bf16_lo(p[j]);
        y[2 * j + 1] = bf16_hi(p[j]);
      }
      float amax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                         fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      const uint32_t e = act_scale_byte(amax);
      const float inv = __uint_as_float((254u - e) << 23);
      const uint2 qv = make_uint2(e4m3x4_hw(y[0], y[1], y[2], y[3], inv), e4m3x4_hw(y[4], y[5], y[6], y[7], inv));
      *reinterpret_cast<uint2*>(q + r_idx * 5120 + 8 * c) = qv;
      if ((tid & 3) == 0 && qs) qs[r_idx * 160 + (c >> 2)] = (uint8_t)e;
    }
  };

  const uint64_t pol_ef = l2_policy_ef();
  uint4 v0 = ldg_ef128(x + row * 5120 + 8 * tid, pol_ef);
  uint4 v1 = ldg_ef128(x + row * 5120 + 8 * (tid + 320), pol_ef);
  for (;;) {
    float ss = 0.f;
    acc8(v0, ss);
    acc8(v1, ss);
    ss = warp_sum(ss);
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.f;
#pragma unroll
      for (int i = 0; i < 10; ++i) tot += ws[i];
      ws[0] = rsqrtf(tot * (1.0f / 5120.f) + eps);
    }
    __syncthreads();
    const float r = ws[0];
    if constexpr (PIPE) {
      const size_t next_row = row + gridDim.x;
      uint4 nv0, nv1;
      if (next_row < (size_t)M) {
        nv0 = ldg_ef128(x + next_row * 5120 + 8 * tid, pol_ef);
        nv1 = ldg_ef128(x + next_row * 5120 + 8 * (tid + 320), pol_ef);
      }
      emit8(row, v0, w0, tid, r);
      emit8(row, v1, w1, tid + 320, r);
      if (next_row >= (size_t)M) break;
      __syncthreads();
      row = next_row;
      v0 = nv0;
      v1 = nv1;
    } else {
      emit8(row, v0, w0, tid, r);
      emit8(row, v1, w1, tid + 320, r);
      break;
    }
  }
}

// 1-read 160-thread RMSNorm for D=1280 (pure BF16 / FP8 only, 0-bit diff vs k_rmsnorm(D=1280)).
// Preloads static weight w before pdl_wait.
template <bool PIPE>
__global__ void __launch_bounds__(160) k_rmsnorm_1280(const __nv_bfloat16* __restrict__ x,
                                                      const __nv_bfloat16* __restrict__ w, int M, float eps,
                                                      __nv_bfloat16* __restrict__ yb, uint8_t* __restrict__ q8,
                                                      uint8_t* __restrict__ s8) {
  __shared__ float ws[5];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint4 wv = *reinterpret_cast<const uint4*>(w + 8 * tid);
  pdl_wait();
  pdl_launch_dependents();
  size_t row = blockIdx.x;
  if (row >= (size_t)M) return;
  uint4 v = *reinterpret_cast<const uint4*>(x + row * 1280 + 8 * tid);
  const uint32_t* wp = &wv.x;
  const int blk = tid >> 2, t = tid & 3;
  for (;;) {
    const uint32_t* vv = &v.x;
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = bf16_lo(vv[j]), b = bf16_hi(vv[j]);
      ss = fmaf(a, a, ss);
      ss = fmaf(b, b, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    if (tid == 0) {
      float tot = ws[0] + ws[1] + ws[2] + ws[3] + ws[4];
      ws[0] = rsqrtf(tot * (1.0f / 1280.f) + eps);
    }
    __syncthreads();
    const float r = ws[0];
    size_t next_row = row + gridDim.x;
    uint4 nv;
    if constexpr (PIPE) {
      if (next_row < (size_t)M) nv = *reinterpret_cast<const uint4*>(x + next_row * 1280 + 8 * tid);
    }
    uint32_t p[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      p[j] = pack_bf16x2(bf16_lo(wp[j]) * (bf16_lo(vv[j]) * r),
                         bf16_hi(wp[j]) * (bf16_hi(vv[j]) * r));
    }
    if (yb) *reinterpret_cast<uint4*>(yb + row * 1280 + 8 * tid) = make_uint4(p[0], p[1], p[2], p[3]);
    if (q8) {
      float y[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) y[2 * j] = bf16_lo(p[j]), y[2 * j + 1] = bf16_hi(p[j]);
      float amax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                         fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      const uint32_t e = act_scale_byte(amax);
      const float inv = __uint_as_float((254u - e) << 23);
      const uint2 qv = make_uint2(e4m3x4_hw(y[0], y[1], y[2], y[3], inv), e4m3x4_hw(y[4], y[5], y[6], y[7], inv));
      *reinterpret_cast<uint2*>(q8 + row * 1280 + 8 * tid) = qv;
      if (t == 0 && s8) s8[row * 40 + blk] = (uint8_t)e;
    }
    if constexpr (PIPE) {
      if (next_row >= (size_t)M) break;
      __syncthreads();
      row = next_row;
      v = nv;
    } else {
      break;
    }
  }
}

// Fused RMSNorm(5120) + BF16 out + FP8 act_quant + exact ||x||_2 and ||x - x8||_2 row norms
// for Wide CERT=2 Cauchy-Schwarz bounds (bit-identical yb/q/qs to k_rmsnorm, STACK: 0).
__global__ void __launch_bounds__(320) k_rmsnorm_5120_cert_fp8(const __nv_bfloat16* __restrict__ x,
                                                               const __nv_bfloat16* __restrict__ w, int M, float eps,
                                                               float bscale, __nv_bfloat16* __restrict__ yb,
                                                               uint8_t* __restrict__ q, uint8_t* __restrict__ qs,
                                                               float* __restrict__ xn, float* __restrict__ xd) {
  __shared__ float ws[10], wn[10], wd[10];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint4 w0 = *reinterpret_cast<const uint4*>(w + 8 * tid);
  const uint4 w1 = *reinterpret_cast<const uint4*>(w + 8 * (tid + 320));
  pdl_wait();
  const size_t row = blockIdx.x;
  if (row >= (size_t)M) return;

  const uint64_t pol_ef = l2_policy_ef();
  const uint4 v0 = ldg_ef128(x + row * 5120 + 8 * tid, pol_ef);
  const uint4 v1 = ldg_ef128(x + row * 5120 + 8 * (tid + 320), pol_ef);
  float ss = 0.f;
  auto acc8 = [&](const uint4& v) {
    const uint32_t* vv = &v.x;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = bf16_lo(vv[j]), b = bf16_hi(vv[j]);
      ss = fmaf(a, a, ss);
      ss = fmaf(b, b, ss);
    }
  };
  acc8(v0);
  acc8(v1);
  ss = warp_sum(ss);
  if (lane == 0) ws[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) tot += ws[i];
    ws[0] = rsqrtf(tot * (1.0f / 5120.f) + eps);
  }
  __syncthreads();
  const float r = ws[0];

  float sn2 = 0.f, sd2 = 0.f;
  auto emit_and_norm = [&](const uint4& v, const uint4& wv, int c) {
    const uint32_t* vv = &v.x;
    const uint32_t* wp = &wv.x;
    uint32_t p[4];
    float y[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      p[j] = pack_bf16x2(bf16_lo(wp[j]) * (bf16_lo(vv[j]) * r),
                         bf16_hi(wp[j]) * (bf16_hi(vv[j]) * r));
      y[2 * j] = bf16_lo(p[j]);
      y[2 * j + 1] = bf16_hi(p[j]);
    }
    *reinterpret_cast<uint4*>(yb + row * 5120 + 8 * c) = make_uint4(p[0], p[1], p[2], p[3]);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                       fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t e = act_scale_byte(amax);
    const float inv = __uint_as_float((254u - e) << 23);
    const uint32_t q0 = e4m3x4_hw(y[0], y[1], y[2], y[3], inv);
    const uint32_t q1 = e4m3x4_hw(y[4], y[5], y[6], y[7], inv);
    *reinterpret_cast<uint2*>(q + row * 5120 + 8 * c) = make_uint2(q0, q1);
    if ((tid & 3) == 0) qs[row * 160 + (c >> 2)] = (uint8_t)e;

    const float sc = ue8m0_to_f32(e);
    const uint32_t qw[2] = {q0, q1};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint16_t pair = (uint16_t)(qw[j >> 1] >> (16 * (j & 1)));
      uint32_t h2;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
      const float2 dq = __half22float2(*reinterpret_cast<const __half2*>(&h2));
      const float a = y[2 * j], b = y[2 * j + 1];
      const float da = a - dq.x * sc, db = b - dq.y * sc;
      sn2 = fmaf(a, a, fmaf(b, b, sn2));
      sd2 = fmaf(da, da, fmaf(db, db, sd2));
    }
  };
  emit_and_norm(v0, w0, tid);
  emit_and_norm(v1, w1, tid + 320);

  sn2 = warp_sum(sn2);
  sd2 = warp_sum(sd2);
  if (lane == 0) wn[warp] = sn2, wd[warp] = sd2;
  __syncthreads();
  if (tid == 0) {
    float tn = 0.f, td = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) tn += wn[i], td += wd[i];
    const float rn = sqrtf(tn) * 1.001f * bscale;
    const float rd = sqrtf(td) * 1.001f * bscale;
    xn[row] = isfinite(rn) ? nextafterf(rn, INFINITY) : INFINITY;
    xd[row] = isfinite(rd) ? nextafterf(rd, INFINITY) : INFINITY;
  }
}

}  // namespace

void rmsnorm_5120_cert_fp8(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, float eps, float bscale,
                           __nv_bfloat16* yb, uint8_t* q, uint8_t* qs, float* xn, float* xd, cudaStream_t st) {
  launch_pdl(k_rmsnorm_5120_cert_fp8, dim3(M), dim3(320), 0, st, true, x, w, M, eps, bscale, yb, q, qs, xn, xd);
}

void router_topk_oea(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale, int k0,
                     int kp, cudaStream_t st, const int* sess, const int* rows) {
  if (E > 512 || k0 < 1 || k0 >= kTopK || kp < kTopK || kp > 16) die("router_topk_oea: E=%d k0=%d kp=%d", E, k0, kp);
  launch_pdl(k_router_topk_oea, dim3(1), dim3(1024), 0, st, true, logits, bias, E, M, idx, wts, route_scale, k0, kp, sess, rows);
}

void rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, int D, float eps, __nv_bfloat16* y, uint8_t* q,
             uint8_t* s, cudaStream_t st, int threads) {
  if (D % 256 || D > 8192 || threads < 0 || threads % 32 || threads > 1024) die("rmsnorm: D=%d threads=%d", D, threads);
  if (D == 5120 && threads == 0) {
    launch_pdl(k_rmsnorm_5120<false>, dim3(M), dim3(320), 0, st, true, x, w, M, eps, y, q, s);
    return;
  }
  if (D == 1280 && threads == 0) {
    launch_pdl(k_rmsnorm_1280<false>, dim3(M), dim3(160), 0, st, true, x, w, M, eps, y, q, s);
    return;
  }
  launch_pdl(k_rmsnorm, dim3(M), dim3(threads ? threads : D / 8), 0, st, true, x, w, D, eps, y, q, s);
}

void router_topk(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale,
                 cudaStream_t st) {
  if (E > 512) die("router_topk: E=%d", E);
  if (E == 384) {
    if (M <= 48)
      launch_pdl(k_router_topk_384<1>, dim3(M), dim3(32), 0, st, true, logits, bias, M, idx, wts, route_scale);
    else if (M <= 256)
      launch_pdl(k_router_topk_384<2>, dim3((M + 1) / 2), dim3(64), 0, st, true, logits, bias, M, idx, wts, route_scale);
    else
      launch_pdl(k_router_topk_384<4>, dim3((M + 3) / 4), dim3(128), 0, st, true, logits, bias, M, idx, wts, route_scale);
    return;
  }
  launch_pdl(k_router_topk, dim3((M + 3) / 4), dim3(128), 0, st, true, logits, bias, E, M, idx, wts, route_scale);
}

}  // namespace dsk
