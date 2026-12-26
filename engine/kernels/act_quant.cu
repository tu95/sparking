// act_quant: bf16 -> e4m3 per 32 elements with a power-of-two (ue8m0) scale, as the reference.
// Wave 13: vectorized uint4 (8x bf16) load, 4 lanes per 32-block, hardware cvt.rn.satfinite.e4m3x2.f32, uint2 store.
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"

namespace dsk {

__global__ void k_act_quant(const __nv_bfloat16* __restrict__ x, int n8, uint8_t* __restrict__ q,
                            uint8_t* __restrict__ s) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n8) return;  // n is a multiple of 32 -> n8 is a multiple of 4 (full 4-lane sub-warps)
  const uint4 u = reinterpret_cast<const uint4*>(x)[i];
  const float v0 = bf16_lo(u.x), v1 = bf16_hi(u.x);
  const float v2 = bf16_lo(u.y), v3 = bf16_hi(u.y);
  const float v4 = bf16_lo(u.z), v5 = bf16_hi(u.z);
  const float v6 = bf16_lo(u.w), v7 = bf16_hi(u.w);
  float m = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                  fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  const uint32_t e = act_scale_byte(m);
  const float inv = __uint_as_float((254u - e) << 23);
  reinterpret_cast<uint2*>(q)[i] = make_uint2(e4m3x4_hw(v0, v1, v2, v3, inv), e4m3x4_hw(v4, v5, v6, v7, inv));
  if ((threadIdx.x & 3) == 0) s[i >> 2] = (uint8_t)e;
}

void act_quant(const __nv_bfloat16* x, int M, int K, uint8_t* q, uint8_t* s, cudaStream_t st) {
  const int n8 = (M * K) >> 3;
  k_act_quant<<<(n8 + 255) / 256, 256, 0, st>>>(x, n8, q, s);
  CUDA_CHECK(cudaGetLastError());
}


// Wave 6 Phase N4g: exact 0-ULP fusion of attn::q_norm + dsk::act_quant for N=1280 (kQLora).
// Preserves rmsnorm_warp<1280>'s exact lane=l+32*j accumulation order + BF16 rounding
// and k_act_quant's exact 4-lane sub-warp amax + act_scale_byte + e4m3x4_hw packing.
__global__ void __launch_bounds__(128)
k_rmsnorm_1280_fp8(const uint16_t* __restrict__ qa, const uint16_t* __restrict__ w,
                   int rows, float eps, uint8_t* __restrict__ q, uint8_t* __restrict__ s) {
  constexpr int N = 1280;
  constexpr int WPB = 4;
  __shared__ uint16_t sm[WPB][N];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * WPB + warp;
  if (row >= rows) return;

  const uint16_t* x = qa + (size_t)row * N;
  float v[N / 32];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < N / 32; ++j) {
    const int idx = lane + 32 * j;
    v[j] = __uint_as_float((uint32_t)x[idx] << 16);
    ss = __fadd_rn(ss, __fmul_rn(v[j], v[j]));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, off));
  const float r = rsqrtf(__fadd_rn(__fmul_rn(ss, 1.0f / N), eps));
#pragma unroll
  for (int j = 0; j < N / 32; ++j) {
    const int idx = lane + 32 * j;
    const float wf = __uint_as_float((uint32_t)__ldg(w + idx) << 16);
    sm[warp][idx] = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(wf, __fmul_rn(v[j], r))));
  }
  __syncwarp();

  uint8_t* qrow = q + (size_t)row * N;
  uint8_t* srow = s + (size_t)row * (N / 32);
  const uint4* sx = reinterpret_cast<const uint4*>(sm[warp]);
  uint2* q2 = reinterpret_cast<uint2*>(qrow);
#pragma unroll
  for (int pass = 0; pass < (N / 8) / 32; ++pass) {
    const int i = pass * 32 + lane;
    const uint4 u = sx[i];
    const float v0 = bf16_lo(u.x), v1 = bf16_hi(u.x);
    const float v2 = bf16_lo(u.y), v3 = bf16_hi(u.y);
    const float v4 = bf16_lo(u.z), v5 = bf16_hi(u.z);
    const float v6 = bf16_lo(u.w), v7 = bf16_hi(u.w);
    float m = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                    fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    const uint32_t e = act_scale_byte(m);
    const float inv = __uint_as_float((254u - e) << 23);
    q2[i] = make_uint2(e4m3x4_hw(v0, v1, v2, v3, inv), e4m3x4_hw(v4, v5, v6, v7, inv));
    if ((lane & 3) == 0) srow[i >> 2] = (uint8_t)e;
  }
}

void rmsnorm_1280_fp8_p(const __nv_bfloat16* qa, const __nv_bfloat16* w, int rows, float eps,
                        uint8_t* q, uint8_t* s, cudaStream_t st) {
  if (rows <= 0) return;
  k_rmsnorm_1280_fp8<<<(rows + 3) / 4, 128, 0, st>>>(
      reinterpret_cast<const uint16_t*>(qa), reinterpret_cast<const uint16_t*>(w), rows, eps, q, s);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace dsk
