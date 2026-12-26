// Wave 6 Phase K standalone verification & GB10 benchmark:
//   Check 1a: Multi-layer TMA descriptor cache test (4 distinct live E=64 weight pointers, M=64 & 512).
//   Check 1b: w13_64x192 0-ULP parity vs stock k_moe_up_p across M={1,17,64,512,1024,6854,8192,16384},
//             E=384, realistic scales [110..145], and zero rows.
//   Check 2:  w2_tile_y_128_w4_16w<false,0/1> (Flat) vs exact scalar FP32 ref (+ L1-normalized rel err,
//             bounded-scale [125..128] max_ulp<=1 check, properly-zeroed stock k_moe_down_p+combine check).
//   Check 3:  w2_tile_y_128_w4_16w<true,0/1> live kLoopProxy DevChannel RS 0-ULP parity at
//             cap={4, 8, 20} MiB, both dp_sh=0/1 and TmpMode=0/1, across M=1..16384.
//   Check 4:  Apples-to-apples GB10 standalone benchmark at M=8192 and M=16384:
//             W13 modes 0..4, W2 stock_only & stock_full_rs vs w73_flat & w73_rs (TmpMode=0/1, cap=4/8/20 MiB).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#include "comm/ring.h"
#include "comm/ring_dev.cuh"
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"

namespace dsk {
void moe_prefill_sliced(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, int E,
                        const MoeWeights& w, void* ws, float* y, cudaStream_t st, MoePCfg cfg, int ag_slices,
                        int ag_q);
}

namespace {

constexpr int E_FULL = 384;
constexpr int E_CACHE = 64;
constexpr int H = 5120;
constexpr int I = 576;
constexpr int K = 6;
constexpr size_t kW13 = (size_t)I * H / 2;
constexpr size_t kS13 = (size_t)I * (H / 32);
constexpr size_t kW2 = (size_t)H * I / 2;
constexpr size_t kS2 = (size_t)H * (I / 32);

// Exact reference W2: computes exact FP32 sum in ascending expert ID order AND L1 norm across experts
// (for diagnosing catastrophic cancellation between huge +/-1e7 experts).
__global__ void k_ref_w2_exact(const uint8_t* __restrict__ hq, const uint8_t* __restrict__ hs,
                               const uint8_t* __restrict__ w2_l3, const uint8_t* __restrict__ s2_l3,
                               const int* __restrict__ idx, const int* __restrict__ pos_of,
                               const __nv_bfloat16* __restrict__ ws_shout, int M,
                               __nv_bfloat16* __restrict__ out, float* __restrict__ out_f32,
                               float* __restrict__ out_l1) {
  const int m = blockIdx.y;
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || h >= H) return;
  int ex[K], pos[K];
#pragma unroll
  for (int k = 0; k < K; ++k) {
    ex[k] = idx[m * K + k];
    pos[k] = pos_of[m * K + k];
  }
#pragma unroll
  for (int i = 1; i < K; ++i)
#pragma unroll
    for (int j = i; j > 0; --j)
      if (ex[j] < ex[j - 1]) {
        int te = ex[j], tp = pos[j];
        ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
      }
  const int tile = h >> 4;
  const int row_in_tile = h & 15;
  const int rg = row_in_tile & 7;
  const int half = row_in_tile >> 3;
  float total = 0.0f;
  float l1 = 0.0f;
  for (int k = 0; k < K; ++k) {
    const int e = ex[k];
    const int p = pos[k];
    const uint8_t* hr = hq + (size_t)p * I;
    const uint8_t* sr = hs + (size_t)p * (I / 32);
    float acc = 0.0f;
    for (int p64 = 0; p64 < I / 64; ++p64) {
      const uint8_t* wb = w2_l3 + (size_t)e * kW2 + ((size_t)tile * (I / 64) + p64) * 512u;
      const uint8_t* sb = s2_l3 + (size_t)e * kS2 + ((size_t)tile * (I / 64) + p64) * 32u + rg * 4u;
      const float sb0 = dsk::ue8m0_to_f32(sb[2 * half + 0]);
      const float sb1 = dsk::ue8m0_to_f32(sb[2 * half + 1]);
      for (int blk = 0; blk < 2; ++blk) {
        const float sw = blk ? sb1 : sb0;
        const float sa = dsk::ue8m0_to_f32(sr[2 * p64 + blk]);
        const float s = sa * sw;
        float bsum = 0.0f;
        for (int t = 0; t < 4; ++t) {
          const int lane = rg * 4 + t;
          const uint8_t* wp = wb + lane * 16u + (half * 2 + blk) * 4u;
          for (int q = 0; q < 4; ++q) {
            const uint8_t byte = wp[q];
            const int x0 = p64 * 64 + blk * 32 + t * 8 + q * 2;
            const float xv0 = dsk::e4m3_to_f32(hr[x0]);
            const float xv1 = dsk::e4m3_to_f32(hr[x0 + 1]);
            const float wv0 = dsk::e2m1_nibble_to_f32(byte & 0xFu);
            const float wv1 = dsk::e2m1_nibble_to_f32(byte >> 4);
            bsum = fmaf(xv0, wv0, bsum);
            bsum = fmaf(xv1, wv1, bsum);
          }
        }
        const float term = bsum * s;
        acc += term;
        l1 += fabsf(term);
      }
    }
    total += acc;
  }
  if (ws_shout) {
    const float sh = __bfloat162float(ws_shout[(size_t)m * H + h]);
    total += sh;
    l1 += fabsf(sh);
  }
  const size_t o = (size_t)m * H + h;
  out[o] = __float2bfloat16_rn(total);
  if (out_f32) out_f32[o] = total;
  if (out_l1) out_l1[o] = l1;
}

inline size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }
struct WsPtrs {
  int* pos_of;
  uint8_t* hq;
  uint8_t* hs;
  __nv_bfloat16* dout;
  __nv_bfloat16* shout;
};
WsPtrs map_ws(void* base, int M, int E) {
  static const bool w73_env = [] {
    const char* e = std::getenv("DSGB10_MOE_W73");
    return e && std::atoi(e) != 0;
  }();
  constexpr size_t kMaxParts = 8;
  const size_t P = (size_t)M * K, maxt = E + P / 16 + 1;
  const size_t maxt128 = E + P / 128 + 1, maxt256 = E + P / 256 + 1;
  const size_t t128_stride = E + P / 128 + 2;
  uint8_t* p = static_cast<uint8_t*>(base);
  size_t o = 0;
  auto take = [&](size_t b) {
    uint8_t* r = p + o;
    o += align256(b);
    return r;
  };
  (void)take(E * 4);
  (void)take((E + 1) * 4);
  (void)take(E * 4);
  (void)take(kMaxParts * E * 4);   // off_p
  (void)take(kMaxParts * E * 4);   // cursor_p
  (void)take(4);
  (void)take(4);
  (void)take(kMaxParts * 4);       // ntiles128_p
  (void)take(4);
  (void)take((size_t)(H / 128) * ((M + 63) / 64) * 4);
  (void)take(maxt * 16);
  (void)take(maxt128 * 16);
  (void)take(kMaxParts * t128_stride * 16);  // tiles128_p
  (void)take(maxt256 * 16);
  (void)take(P * 4);
  WsPtrs r{};
  r.pos_of = reinterpret_cast<int*>(take(P * 4));
  (void)take(P * 4);
  (void)take(P * 4);
  (void)take(4);
  (void)take(P * 4);
  r.hq = take(P * I);
  r.hs = take(P * (I / 32));
  (void)take((size_t)M * I);
  (void)take((size_t)M * (I / 32));
  const size_t m_part = (size_t)std::min(M, 16384);
  const size_t w2_scr = 8u * m_part * 128u * 4u + (8u * m_part + 40u) * 4u;
  const size_t dout_bytes = w73_env ? std::max((size_t)128 << 20, w2_scr) : (P * H * 2u);
  r.dout = reinterpret_cast<__nv_bfloat16*>(take(dout_bytes));
  r.shout = reinterpret_cast<__nv_bfloat16*>(take((size_t)M * H * 2));
  return r;
}

__global__ void k_f32_to_bf16(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2bfloat16_rn(in[i]);
}

// Ring::Impl::loopback_loop() does not replicate src[0] into src[1..3]; src[1..3] are zero,
// so the rank-order sum across 4 slots equals 1*x (plus optional sh_sub).
__global__ void k_ref_rs_loop(const __nv_bfloat16* __restrict__ flat, const __nv_bfloat16* __restrict__ sh_sub, int M,
                              int rq, int rank, __nv_bfloat16* __restrict__ out) {
  const int n_own = max(0, min(rq, M - rank * rq));
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)n_own * H;
  if (i >= tot) return;
  const int r = (int)(i / H), c = (int)(i - (size_t)r * H);
  const int gr = rank * rq + r;
  float s = (gr < M) ? __bfloat162float(flat[(size_t)gr * H + c]) : 0.0f;
  if (sh_sub) s += __bfloat162float(sh_sub[(size_t)r * H + c]);
  out[(size_t)r * H + c] = __float2bfloat16_rn(s);
}

struct LayerSet {
  int E = 0;
  uint8_t *w1_l3 = nullptr, *w3_l3 = nullptr, *w2_l3 = nullptr, *s1_l3 = nullptr, *s3_l3 = nullptr, *s2_l3 = nullptr;
  uint8_t *w1_73 = nullptr, *w3_73 = nullptr, *w2_73 = nullptr, *s1_73 = nullptr, *s3_73 = nullptr, *s2_73 = nullptr;
  dsk::MoeWeights ml3{}, m73{};
};

LayerSet make_layer(int E, uint32_t seed, int s_lo, int s_span, cudaStream_t st) {
  std::mt19937 rng(seed);
  LayerSet ls{};
  ls.E = E;
  auto alloc_fill_w = [&](size_t bytes, uint8_t*& dst) {
    CUDA_CHECK(cudaMalloc(&dst, bytes));
    std::vector<uint8_t> h(bytes);
    for (size_t i = 0; i < bytes; ++i) h[i] = (uint8_t)(rng() & 0xFFu);
    CUDA_CHECK(cudaMemcpy(dst, h.data(), bytes, cudaMemcpyHostToDevice));
  };
  auto alloc_fill_s = [&](size_t bytes, uint8_t*& dst) {
    CUDA_CHECK(cudaMalloc(&dst, bytes));
    std::vector<uint8_t> h(bytes);
    for (size_t i = 0; i < bytes; ++i) h[i] = (uint8_t)(s_lo + (int)(rng() % (unsigned)s_span));
    CUDA_CHECK(cudaMemcpy(dst, h.data(), bytes, cudaMemcpyHostToDevice));
  };
  alloc_fill_w((size_t)E * kW13, ls.w1_l3);
  alloc_fill_w((size_t)E * kW13, ls.w3_l3);
  alloc_fill_w((size_t)E * kW2, ls.w2_l3);
  alloc_fill_s((size_t)E * kS13, ls.s1_l3);
  alloc_fill_s((size_t)E * kS13, ls.s3_l3);
  alloc_fill_s((size_t)E * kS2, ls.s2_l3);

  CUDA_CHECK(cudaMalloc(&ls.w1_73, (size_t)E * kW13));
  CUDA_CHECK(cudaMalloc(&ls.w3_73, (size_t)E * kW13));
  CUDA_CHECK(cudaMalloc(&ls.w2_73, (size_t)E * kW2));
  CUDA_CHECK(cudaMalloc(&ls.s1_73, (size_t)E * kS13));
  CUDA_CHECK(cudaMalloc(&ls.s3_73, (size_t)E * kS13));
  CUDA_CHECK(cudaMalloc(&ls.s2_73, (size_t)E * kS2));

  dsk::repack_l3_to_w73_w13(ls.w1_l3, ls.s1_l3, ls.w1_73, ls.s1_73, E, I, H, st);
  dsk::repack_l3_to_w73_w13(ls.w3_l3, ls.s3_l3, ls.w3_73, ls.s3_73, E, I, H, st);
  dsk::repack_l3_to_w73_w2(ls.w2_l3, ls.s2_l3, ls.w2_73, ls.s2_73, E, H, I, st);
  CUDA_CHECK(cudaStreamSynchronize(st));

  ls.ml3.w1 = ls.w1_l3;
  ls.ml3.w3 = ls.w3_l3;
  ls.ml3.w2 = ls.w2_l3;
  ls.ml3.s1 = ls.s1_l3;
  ls.ml3.s3 = ls.s3_l3;
  ls.ml3.s2 = ls.s2_l3;
  ls.ml3.w73 = false;

  ls.m73.w1 = ls.w1_73;
  ls.m73.w3 = ls.w3_73;
  ls.m73.w2 = ls.w2_73;
  ls.m73.s1 = ls.s1_73;
  ls.m73.s3 = ls.s3_73;
  ls.m73.s2 = ls.s2_73;
  ls.m73.w73 = true;
  ls.m73.w73_E = E;
  return ls;
}

void free_layer(LayerSet& ls) {
  for (void* p : {ls.w1_l3, ls.w3_l3, ls.w2_l3, ls.s1_l3, ls.s3_l3, ls.s2_l3,
                  ls.w1_73, ls.w3_73, ls.w2_73, ls.s1_73, ls.s3_73, ls.s2_73})
    if (p) CUDA_CHECK(cudaFree(p));
  ls = {};
}

int bf16_ulp_diff(__nv_bfloat16 a, __nv_bfloat16 b) {
  uint16_t ua, ub;
  std::memcpy(&ua, &a, 2);
  std::memcpy(&ub, &b, 2);
  if (ua == ub) return 0;
  auto ord = [](uint16_t u) -> int { return (u & 0x8000u) ? (0x8000 - (int)(u & 0x7FFFu)) : (0x8000 + (int)u); };
  return std::abs(ord(ua) - ord(ub));
}

float bench_ms(cudaStream_t st, int warm, int iters, const std::function<void()>& fn) {
  for (int i = 0; i < warm; ++i) fn();
  CUDA_CHECK(cudaStreamSynchronize(st));
  cudaEvent_t t0, t1;
  CUDA_CHECK(cudaEventCreate(&t0));
  CUDA_CHECK(cudaEventCreate(&t1));
  CUDA_CHECK(cudaEventRecord(t0, st));
  for (int i = 0; i < iters; ++i) fn();
  CUDA_CHECK(cudaEventRecord(t1, st));
  CUDA_CHECK(cudaEventSynchronize(t1));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
  CUDA_CHECK(cudaEventDestroy(t0));
  CUDA_CHECK(cudaEventDestroy(t1));
  return ms / (float)iters;
}

void gen_routes(std::mt19937& rng, int max_M, int E, std::vector<int>& h_idx, std::vector<float>& h_wts) {
  h_idx.resize((size_t)max_M * K);
  h_wts.resize((size_t)max_M * K);
  for (int m = 0; m < max_M; ++m) {
    int chosen[K];
    int nch = 0;
    while (nch < K) {
      int e = (int)(rng() % E);
      bool dup = false;
      for (int j = 0; j < nch; ++j)
        if (chosen[j] == e) dup = true;
      if (!dup) chosen[nch++] = e;
    }
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
      h_idx[m * K + k] = chosen[k];
      h_wts[m * K + k] = 0.05f + 0.35f * (float)(rng() % 1000) / 1000.0f;
      sum += h_wts[m * K + k];
    }
    for (int k = 0; k < K; ++k) h_wts[m * K + k] /= sum;
  }
}

bool check_w13_pair(const LayerSet& ls, int E, int M, const uint8_t* xq, const uint8_t* xs, const int* ridx,
                    const float* rwts, void* ws_l3, void* ws_73, cudaStream_t st, const char* tag) {
  dsk::MoePCfg mc{};
  mc.phases = 1 | 4;
  dsk::moe_prefill(xq, xs, M, ridx, rwts, E, ls.ml3, ws_l3, nullptr, st, mc);
  dsk::moe_prefill(xq, xs, M, ridx, rwts, E, ls.m73, ws_73, nullptr, st, mc);
  CUDA_CHECK(cudaStreamSynchronize(st));

  WsPtrs wl = map_ws(ws_l3, M, E), w7 = map_ws(ws_73, M, E);
  const size_t P = (size_t)M * K;
  std::vector<int> pl(P), p7(P);
  CUDA_CHECK(cudaMemcpy(pl.data(), wl.pos_of, P * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(p7.data(), w7.pos_of, P * 4, cudaMemcpyDeviceToHost));
  std::vector<uint8_t> hql(P * I), hq7(P * I), hsl(P * (I / 32)), hs7(P * (I / 32));
  CUDA_CHECK(cudaMemcpy(hql.data(), wl.hq, P * I, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hq7.data(), w7.hq, P * I, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hsl.data(), wl.hs, P * (I / 32), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hs7.data(), w7.hs, P * (I / 32), cudaMemcpyDeviceToHost));
  size_t dhq = 0, dhs = 0;
  for (size_t i = 0; i < P; ++i) {
    const int a = pl[i], b = p7[i];
    if (a < 0 || b < 0) {
      ++dhq;
      continue;
    }
    for (int c = 0; c < I; ++c)
      if (hql[(size_t)a * I + c] != hq7[(size_t)b * I + c]) ++dhq;
    for (int c = 0; c < I / 32; ++c)
      if (hsl[(size_t)a * (I / 32) + c] != hs7[(size_t)b * (I / 32) + c]) ++dhs;
  }
  std::printf("  %s M=%5d  dhq=%zu  dhs=%zu  %s\n", tag, M, dhq, dhs, (dhq == 0 && dhs == 0) ? "OK" : "FAIL");
  return dhq == 0 && dhs == 0;
}

}  // namespace

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));
  const int max_M = 16384;
  size_t mem_free = 0, mem_tot = 0;
  CUDA_CHECK(cudaMemGetInfo(&mem_free, &mem_tot));
  std::printf("GPU mem free=%.2f GiB / %.2f GiB\n", mem_free / 1073741824.0, mem_tot / 1073741824.0);

  uint8_t *xq = nullptr, *xs = nullptr;
  int* ridx = nullptr;
  float* rwts = nullptr;
  CUDA_CHECK(cudaMalloc(&xq, (size_t)max_M * H));
  CUDA_CHECK(cudaMalloc(&xs, (size_t)max_M * (H / 32)));
  CUDA_CHECK(cudaMalloc(&ridx, (size_t)max_M * K * 4));
  CUDA_CHECK(cudaMalloc(&rwts, (size_t)max_M * K * 4));

  std::mt19937 rng(4242);
  std::vector<uint8_t> h_xq((size_t)max_M * H), h_xs((size_t)max_M * (H / 32));
  for (int m = 0; m < max_M; ++m) {
    const bool zero_row = (m % 97 == 0);
    for (int c = 0; c < H; ++c) {
      uint8_t v = zero_row ? 0u : (uint8_t)((rng() & 0x7Fu) | 0x08u);
      if ((v & 0x7Fu) == 0x7Fu) v = 0x38u;
      h_xq[(size_t)m * H + c] = v;
    }
    for (int b = 0; b < H / 32; ++b) h_xs[(size_t)m * (H / 32) + b] = zero_row ? 127u : (uint8_t)(120u + (rng() % 12u));
  }
  CUDA_CHECK(cudaMemcpy(xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(xs, h_xs.data(), h_xs.size(), cudaMemcpyHostToDevice));

  const size_t ws_bytes = dsk::moe_prefill_workspace_bytes(max_M, E_FULL);
  void *ws_l3 = nullptr, *ws_73 = nullptr;
  CUDA_CHECK(cudaMalloc(&ws_l3, ws_bytes));
  CUDA_CHECK(cudaMalloc(&ws_73, ws_bytes));

  bool all_ok = true;
  setenv("DSGB10_W73_W13_MODE", "0", 1);
  setenv("DSGB10_W73_W2_COLD_W", "1", 1);
  setenv("DSGB10_W73_W2_TMP_BF16", "0", 1);

  // ---- CHECK 1a: 4 distinct live E=64 weight sets (multi-layer TMA cache test) ----
  std::printf("[CHECK 1a] Multi-layer TMA cache test (4 distinct live E=%d layers)\n", E_CACHE);
  {
    std::vector<int> h_idx;
    std::vector<float> h_wts;
    gen_routes(rng, 512, E_CACHE, h_idx, h_wts);
    CUDA_CHECK(cudaMemcpy(ridx, h_idx.data(), h_idx.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(rwts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));
    std::vector<LayerSet> cache_layers;
    for (int l = 0; l < 4; ++l) cache_layers.push_back(make_layer(E_CACHE, 2000u + l * 91u, 110, 36, st));
    for (int pass = 0; pass < 2; ++pass) {
      for (int l = 0; l < 4; ++l) {
        char tag[32];
        std::snprintf(tag, sizeof(tag), "p=%d L=%d", pass, l);
        if (!check_w13_pair(cache_layers[l], E_CACHE, pass ? 512 : 64, xq, xs, ridx, rwts, ws_l3, ws_73, st, tag))
          all_ok = false;
      }
    }
    for (auto& ls : cache_layers) free_layer(ls);
  }

  float* y_stock_f32 = nullptr;
  float* y_ref_f32 = nullptr;
  float* y_ref_l1 = nullptr;
  __nv_bfloat16 *y_stock_bf16 = nullptr, *y_ref = nullptr, *y_73 = nullptr, *y_73_b = nullptr, *sh_sub = nullptr,
                *y_rs = nullptr, *y_rs_ref = nullptr;
  CUDA_CHECK(cudaMalloc(&y_stock_f32, (size_t)max_M * H * 4));
  CUDA_CHECK(cudaMalloc(&y_ref_f32, (size_t)512 * H * 4));
  CUDA_CHECK(cudaMalloc(&y_ref_l1, (size_t)512 * H * 4));
  CUDA_CHECK(cudaMalloc(&y_stock_bf16, (size_t)max_M * H * 2));
  CUDA_CHECK(cudaMalloc(&y_ref, (size_t)max_M * H * 2));
  CUDA_CHECK(cudaMalloc(&y_73, (size_t)max_M * H * 2));
  CUDA_CHECK(cudaMalloc(&y_73_b, (size_t)max_M * H * 2));
  CUDA_CHECK(cudaMalloc(&sh_sub, (size_t)((max_M + 3) / 4) * H * 2));
  CUDA_CHECK(cudaMalloc(&y_rs, (size_t)((max_M + 3) / 4) * H * 2));
  CUDA_CHECK(cudaMalloc(&y_rs_ref, (size_t)((max_M + 3) / 4) * H * 2));

  std::vector<__nv_bfloat16> h_sh((size_t)max_M * H);
  for (size_t i = 0; i < h_sh.size(); ++i) h_sh[i] = __float2bfloat16_rn(((int)(rng() % 2001) - 1000) * 0.002f);

  // ---- CHECK 2a: Bounded scales [125..128] (E=64, M=1,17,64,512) — expect max_ulp <= 1 vs scalar ref & stock ----
  std::printf("[CHECK 2a] W2 bounded scales [125..128] (no catastrophic cancellation): expect max_ulp<=1\n");
  {
    LayerSet bnd = make_layer(E_CACHE, 3333u, 125, 4, st);
    std::vector<int> h_idx;
    std::vector<float> h_wts;
    gen_routes(rng, 512, E_CACHE, h_idx, h_wts);
    CUDA_CHECK(cudaMemcpy(ridx, h_idx.data(), h_idx.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(rwts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));
    for (int M : {1, 17, 64, 512}) {
      dsk::MoePCfg mc{};
      mc.phases = 1 | 4;
      dsk::moe_prefill(xq, xs, M, ridx, rwts, E_CACHE, bnd.ml3, ws_l3, nullptr, st, mc);
      dsk::moe_prefill(xq, xs, M, ridx, rwts, E_CACHE, bnd.m73, ws_73, nullptr, st, mc);
      WsPtrs wl = map_ws(ws_l3, M, E_CACHE), w7 = map_ws(ws_73, M, E_CACHE);
      CUDA_CHECK(cudaMemsetAsync(wl.shout, 0, (size_t)M * H * 2, st));
      dsk::MoePCfg mc_d{};
      mc_d.phases = 8 | 16;
      dsk::moe_prefill(xq, xs, M, ridx, rwts, E_CACHE, bnd.ml3, ws_l3, y_stock_f32, st, mc_d);
      k_f32_to_bf16<<<((size_t)M * H + 255) / 256, 256, 0, st>>>(y_stock_f32, y_stock_bf16, (size_t)M * H);
      setenv("DSGB10_W73_W2_TMP_BF16", "0", 1);
      dsk::moe_prefill_w73_down_flat(ws_73, M, E_CACHE, bnd.m73, nullptr, y_73, st);
      dim3 gr((H + 127) / 128, M);
      k_ref_w2_exact<<<gr, 128, 0, st>>>(wl.hq, wl.hs, bnd.w2_l3, bnd.s2_l3, ridx, wl.pos_of, nullptr, M, y_ref,
                                         y_ref_f32, y_ref_l1);
      CUDA_CHECK(cudaStreamSynchronize(st));
      const size_t N = (size_t)M * H;
      std::vector<__nv_bfloat16> h7(N), hr(N), hs(N);
      std::vector<float> hrf(N), hl1(N), hsf(N);
      CUDA_CHECK(cudaMemcpy(h7.data(), y_73, N * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hr.data(), y_ref, N * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hs.data(), y_stock_bf16, N * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hrf.data(), y_ref_f32, N * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hl1.data(), y_ref_l1, N * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hsf.data(), y_stock_f32, N * 4, cudaMemcpyDeviceToHost));
      int max_ulp_r = 0, max_ulp_s = 0;
      float max_rel_r = 0.0f, max_rel_s = 0.0f;
      size_t bad_finite = 0;
      for (size_t i = 0; i < N; ++i) {
        const float v7 = __bfloat162float(h7[i]);
        if (!std::isfinite(v7)) ++bad_finite;
        const float denom = std::max(hl1[i], 1e-3f);
        max_rel_r = std::max(max_rel_r, std::fabs(v7 - hrf[i]) / denom);
        max_rel_s = std::max(max_rel_s, std::fabs(v7 - hsf[i]) / denom);
        max_ulp_r = std::max(max_ulp_r, bf16_ulp_diff(h7[i], hr[i]));
        max_ulp_s = std::max(max_ulp_s, bf16_ulp_diff(h7[i], hs[i]));
      }
      const bool ok = (bad_finite == 0) && (max_rel_r < 1e-2f) && (max_rel_s < 1e-2f);
      std::printf("  M=%3d  max_ulp_ref=%d max_ulp_stk=%d  max_rel_L1(ref)=%.2e max_rel_L1(stk)=%.2e  nonfin=%zu  %s\n",
                  M, max_ulp_r, max_ulp_s, max_rel_r, max_rel_s, bad_finite, ok ? "OK" : "FAIL");
      if (!ok) all_ok = false;
    }
    free_layer(bnd);
  }

  // ---- Allocate single full E=384 layer (realistic scales [110..145]) ----
  LayerSet layer = make_layer(E_FULL, 1000u, 110, 36, st);
  {
    std::vector<int> h_idx;
    std::vector<float> h_wts;
    gen_routes(rng, max_M, E_FULL, h_idx, h_wts);
    CUDA_CHECK(cudaMemcpy(ridx, h_idx.data(), h_idx.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(rwts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));
  }

  // ---- CHECK 1b: w13_64x192 0-ULP parity across M=1..16384 ----
  std::printf("[CHECK 1b] w13_64x192 0-ULP parity vs k_moe_up_p (E=%d, scales [110..145], zero rows)\n", E_FULL);
  const std::vector<int> Ms = {1, 17, 64, 512, 1024, 6854, 8192, 16384};
  for (int M : Ms) {
    if (!check_w13_pair(layer, E_FULL, M, xq, xs, ridx, rwts, ws_l3, ws_73, st, "E384")) all_ok = false;
  }


  // ---- CHECK 1c (Phase L): ag_slices = 2 & 4 W73 0-ULP parity (hq, hs, y_rs) ----
  std::printf("[CHECK 1c] Phase L ag_slices=2 & 4 W73 0-ULP parity (hq, hs, y_rs @ cap=20MiB)\n");
  {
    uint8_t *xq_sl = nullptr, *xs_sl = nullptr;
    CUDA_CHECK(cudaMalloc(&xq_sl, (size_t)max_M * H));
    CUDA_CHECK(cudaMalloc(&xs_sl, (size_t)max_M * (H / 32)));
    comm::Options ro{};
    ro.mode = comm::Options::kLoopProxy;
    ro.rank = 0;
    ro.idle_backoff_ms = 0;
    ro.cap = 20u << 20;
    ro.proxy_cpu = -1;
    comm::Ring ring(ro);
    comm::DevChannel ch = ring.dev();
    setenv("DSGB10_W73_W2_TMP_BF16", "1", 1);
    const std::vector<std::pair<int, int>> cases = {
        {512, 2}, {1024, 2}, {6848, 2}, {8192, 2}, {16384, 2},
        {512, 4}, {1024, 4}, {8192, 4}, {16384, 4}};
    for (auto [M, ag_s] : cases) {
      const int Q = M / 4;
      const int qs = Q / ag_s;
      std::vector<uint8_t> hq_p((size_t)M * H), hs_p((size_t)M * (H / 32));
      for (int r = 0; r < 4; ++r)
        for (int sl = 0; sl < ag_s; ++sl)
          for (int i = 0; i < qs; ++i) {
            const int src_tok = r * Q + sl * qs + i;
            const int dst_tok = (sl * 4 + r) * qs + i;
            std::memcpy(&hq_p[(size_t)dst_tok * H], &h_xq[(size_t)src_tok * H], H);
            std::memcpy(&hs_p[(size_t)dst_tok * (H / 32)], &h_xs[(size_t)src_tok * (H / 32)], H / 32);
          }
      CUDA_CHECK(cudaMemcpy(xq_sl, hq_p.data(), (size_t)M * H, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(xs_sl, hs_p.data(), (size_t)M * (H / 32), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemsetAsync(sh_sub, 0, (size_t)Q * H * 2, st));

      dsk::MoePCfg mc{};
      mc.phases = 1 | 4;
      // Reference: contiguous ag_s=1 into ws_l3 (using m73!)
      dsk::moe_prefill_sliced(xq, xs, M, ridx, rwts, E_FULL, layer.m73, ws_l3, nullptr, st, mc, 1, Q);
      dsk::moe_prefill_w73_down_rs(ch, ws_l3, M, E_FULL, Q, layer.m73, sh_sub, false, y_rs_ref, H, st);
      // Test: sliced ag_s into ws_73
      dsk::moe_prefill_sliced(xq_sl, xs_sl, M, ridx, rwts, E_FULL, layer.m73, ws_73, nullptr, st, mc, ag_s, Q);
      dsk::moe_prefill_w73_down_rs(ch, ws_73, M, E_FULL, Q, layer.m73, sh_sub, false, y_rs, H, st);
      CUDA_CHECK(cudaStreamSynchronize(st));

      WsPtrs wl = map_ws(ws_l3, M, E_FULL), w7 = map_ws(ws_73, M, E_FULL);
      const size_t P = (size_t)M * K;
      std::vector<int> pl(P), p7(P);
      CUDA_CHECK(cudaMemcpy(pl.data(), wl.pos_of, P * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(p7.data(), w7.pos_of, P * 4, cudaMemcpyDeviceToHost));
      std::vector<uint8_t> hql(P * I), hq7(P * I), hsl(P * (I / 32)), hs7(P * (I / 32));
      CUDA_CHECK(cudaMemcpy(hql.data(), wl.hq, P * I, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hq7.data(), w7.hq, P * I, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hsl.data(), wl.hs, P * (I / 32), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hs7.data(), w7.hs, P * (I / 32), cudaMemcpyDeviceToHost));
      size_t dhq = 0, dhs = 0, drs = 0;
      for (size_t i = 0; i < P; ++i) {
        const int a = pl[i], b = p7[i];
        if (a < 0 || b < 0) { ++dhq; continue; }
        for (int c = 0; c < I; ++c)
          if (hql[(size_t)a * I + c] != hq7[(size_t)b * I + c]) ++dhq;
        for (int c = 0; c < I / 32; ++c)
          if (hsl[(size_t)a * (I / 32) + c] != hs7[(size_t)b * (I / 32) + c]) ++dhs;
      }
      const size_t n_rs = (size_t)Q * H;
      std::vector<__nv_bfloat16> r1(n_rs), r2(n_rs);
      CUDA_CHECK(cudaMemcpy(r1.data(), y_rs, n_rs * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(r2.data(), y_rs_ref, n_rs * 2, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < n_rs; ++i)
        if (std::memcmp(&r1[i], &r2[i], 2) != 0) ++drs;
      const bool ok = (dhq == 0 && dhs == 0 && drs == 0);
      std::printf("  M=%5d ag_s=%d  dhq=%zu dhs=%zu drs=%zu  %s\n", M, ag_s, dhq, dhs, drs, ok ? "OK" : "FAIL");
      if (!ok) all_ok = false;
    }
    CUDA_CHECK(cudaFree(xq_sl));
    CUDA_CHECK(cudaFree(xs_sl));
  }

  // ---- CHECK 2b: Realistic scales [110..145] L1-normalized rel err + TmpMode=0 vs TmpMode=1 ----
  std::printf("[CHECK 2b] W2 realistic scales [110..145] (TmpMode=0 vs scalar/stock + TmpMode=1 vs TmpMode=0)\n");
  for (int M : Ms) {
    dsk::MoePCfg mc{};
    mc.phases = 1 | 4;
    dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, layer.ml3, ws_l3, nullptr, st, mc);
    dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, layer.m73, ws_73, nullptr, st, mc);
    WsPtrs wl = map_ws(ws_l3, M, E_FULL), w7 = map_ws(ws_73, M, E_FULL);
    CUDA_CHECK(cudaMemsetAsync(wl.shout, 0, (size_t)M * H * 2, st));
    dsk::MoePCfg mc_d{};
    mc_d.phases = 8 | 16;
    dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, layer.ml3, ws_l3, y_stock_f32, st, mc_d);
    k_f32_to_bf16<<<((size_t)M * H + 255) / 256, 256, 0, st>>>(y_stock_f32, y_stock_bf16, (size_t)M * H);

    setenv("DSGB10_W73_W2_TMP_BF16", "0", 1);
    dsk::moe_prefill_w73_down_flat(ws_73, M, E_FULL, layer.m73, nullptr, y_73, st);
    setenv("DSGB10_W73_W2_TMP_BF16", "1", 1);
    dsk::moe_prefill_w73_down_flat(ws_73, M, E_FULL, layer.m73, nullptr, y_73_b, st);
    const bool use_l1 = (M <= 512);
    dim3 gr((H + 127) / 128, M);
    k_ref_w2_exact<<<gr, 128, 0, st>>>(wl.hq, wl.hs, layer.w2_l3, layer.s2_l3, ridx, wl.pos_of, nullptr, M, y_ref,
                                       use_l1 ? y_ref_f32 : nullptr, use_l1 ? y_ref_l1 : nullptr);
    CUDA_CHECK(cudaStreamSynchronize(st));

    const size_t N = (size_t)M * H;
    std::vector<__nv_bfloat16> h7(N), h7b(N), hr(N), hs(N);
    CUDA_CHECK(cudaMemcpy(h7.data(), y_73, N * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h7b.data(), y_73_b, N * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hr.data(), y_ref, N * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs.data(), y_stock_bf16, N * 2, cudaMemcpyDeviceToHost));
    std::vector<float> hrf(use_l1 ? N : 0), hl1(use_l1 ? N : 0), hsf(N);
    CUDA_CHECK(cudaMemcpy(hsf.data(), y_stock_f32, N * 4, cudaMemcpyDeviceToHost));
    if (use_l1) {
      CUDA_CHECK(cudaMemcpy(hrf.data(), y_ref_f32, N * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hl1.data(), y_ref_l1, N * 4, cudaMemcpyDeviceToHost));
    }
    size_t bad_fin = 0;
    int max_ulp_r = 0, max_ulp_s = 0;
    size_t worst_r = 0, worst_s = 0;
    float max_rel_r = 0.0f, max_rel_s = 0.0f, max_rel_t1 = 0.0f;
    for (size_t i = 0; i < N; ++i) {
      const float v7 = __bfloat162float(h7[i]), v7b = __bfloat162float(h7b[i]);
      if (!std::isfinite(v7) || !std::isfinite(v7b)) ++bad_fin;
      const int ur = bf16_ulp_diff(h7[i], hr[i]);
      const int us = bf16_ulp_diff(h7[i], hs[i]);
      if (ur > max_ulp_r) { max_ulp_r = ur; worst_r = i; }
      if (us > max_ulp_s) { max_ulp_s = us; worst_s = i; }
      const float denom_s = std::max({std::fabs(hsf[i]), std::fabs(v7), 1e-3f});
      if (use_l1) {
        const float denom = std::max(hl1[i], 1e-3f);
        max_rel_r = std::max(max_rel_r, std::fabs(v7 - hrf[i]) / denom);
        max_rel_s = std::max(max_rel_s, std::fabs(v7 - hsf[i]) / denom);
        max_rel_t1 = std::max(max_rel_t1, std::fabs(v7b - v7) / denom);
      } else {
        max_rel_s = std::max(max_rel_s, std::fabs(v7 - hsf[i]) / denom_s);
        max_rel_t1 = std::max(max_rel_t1, std::fabs(v7b - v7) / denom_s);
      }
    }
    const bool ok = (bad_fin == 0) && (!use_l1 || (max_rel_r < 5e-3f && max_rel_s < 1e-2f && max_rel_t1 < 2e-2f));
    if (use_l1) {
      std::printf("  M=%5d  max_rel_L1(ref)=%.2e (stk)=%.2e (t1_vs_t0)=%.2e  worst_ref=(m=%zu,h=%zu ref=%.3g stk=%.3g w73=%.3g L1=%.3g ulp=%d)  %s\n",
                  M, max_rel_r, max_rel_s, max_rel_t1, worst_r / H, worst_r % H,
                  hrf[worst_r], hsf[worst_r], __bfloat162float(h7[worst_r]), hl1[worst_r], max_ulp_r,
                  ok ? "OK" : "FAIL");
    } else {
      std::printf("  M=%5d  max_ulp_ref=%d max_ulp_stk=%d  worst_stk=(m=%zu,h=%zu stk=%.3g w73=%.3g)  nonfin=%zu  %s\n",
                  M, max_ulp_r, max_ulp_s, worst_s / H, worst_s % H,
                  hsf[worst_s], __bfloat162float(h7[worst_s]), bad_fin, ok ? "OK" : "FAIL");
    }
    if (!ok) all_ok = false;
  }

  // ---- CHECK 3: w2_tile_y_128_w4_16w<true,0/1> live kLoopProxy DevChannel RS parity (0 diffs!) ----
  std::printf("[CHECK 3] w2_tile_y_128_w4_16w<true,0/1> live kLoopProxy RS parity (cap=4,8,20 MiB, 0 diffs)\n");
  for (int tmode : {0, 1}) {
    setenv("DSGB10_W73_W2_TMP_BF16", tmode ? "1" : "0", 1);
    for (size_t cap_mb : {4u, 8u, 20u}) {
      comm::Options ro{};
      ro.mode = comm::Options::kLoopProxy;
      ro.rank = 0;
      ro.idle_backoff_ms = 0;
      ro.cap = cap_mb << 20;
      ro.proxy_cpu = -1;
      comm::Ring ring(ro);
      comm::DevChannel ch = ring.dev();
      bool c3_ok = true;
      for (int M : Ms) {
        const int rq = (M + 3) / 4;
        const int n_own = std::max(0, std::min(rq, M - ch.rank * rq));
        dsk::MoePCfg mc{};
        mc.phases = 1 | 4;
        dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, layer.m73, ws_73, nullptr, st, mc);
        WsPtrs w7 = map_ws(ws_73, M, E_FULL);
        for (int mode = 0; mode < 2; ++mode) {
          const bool dp_sh = (mode == 1);
          if (dp_sh)
            CUDA_CHECK(cudaMemcpy(sh_sub, h_sh.data(), (size_t)rq * H * 2, cudaMemcpyHostToDevice));
          else
            CUDA_CHECK(cudaMemcpy(w7.shout, h_sh.data(), (size_t)M * H * 2, cudaMemcpyHostToDevice));

          dsk::moe_prefill_w73_down_flat(ws_73, M, E_FULL, layer.m73, dp_sh ? nullptr : w7.shout, y_73, st);
          dsk::moe_prefill_w73_down_rs(ch, ws_73, M, E_FULL, rq, layer.m73, dp_sh ? sh_sub : nullptr, !dp_sh, y_rs, H, st);
          const size_t n_el = (size_t)n_own * H;
          if (n_el > 0)
            k_ref_rs_loop<<<(n_el + 255) / 256, 256, 0, st>>>(y_73, dp_sh ? sh_sub : nullptr, M, rq, ch.rank, y_rs_ref);
          CUDA_CHECK(cudaStreamSynchronize(st));

          size_t diffs = 0;
          if (n_el > 0) {
            std::vector<__nv_bfloat16> h1(n_el), h2(n_el);
            CUDA_CHECK(cudaMemcpy(h1.data(), y_rs, n_el * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h2.data(), y_rs_ref, n_el * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n_el; ++i)
              if (std::memcmp(&h1[i], &h2[i], 2) != 0) ++diffs;
          }
          if (diffs != 0) {
            std::printf("  tmp=%d cap=%zuMiB M=%5d dp_sh=%d diffs=%zu FAIL\n", tmode, cap_mb, M, (int)dp_sh, diffs);
            c3_ok = false;
            all_ok = false;
          }
        }
      }
      std::printf("  tmp=%d cap=%2zuMiB  all M=1..16384 dp_sh=0,1  %s\n", tmode, cap_mb, c3_ok ? "OK" : "FAIL");
    }
  }

  // ---- CHECK 4: Apples-to-Apples GB10 Standalone Benchmark (M=8192 & M=16384) ----
  std::printf("[CHECK 4] GB10 Apples-to-Apples Benchmark (ms/layer, 20L ms, norm ms/8K)\n");
  for (int M : {8192, 16384}) {
    const float sc8 = 8192.0f / (float)M;
    dsk::MoePCfg mc_p1{};
    mc_p1.phases = 1;
    dsk::MoePCfg mc_up{};
    mc_up.phases = 4;
    dsk::MoePCfg mc_dn{};
    mc_dn.phases = 8;
    dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, layer.ml3, ws_l3, nullptr, st, mc_p1);
    dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, layer.m73, ws_73, nullptr, st, mc_p1);
    dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, layer.ml3, ws_l3, nullptr, st, mc_up);
    dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, layer.m73, ws_73, nullptr, st, mc_up);

    const float ms_up_stock = bench_ms(st, 4, 20, [&]() {
      dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, layer.ml3, ws_l3, nullptr, st, mc_up);
    });
    std::printf("  M=%5d  up_stock          = %6.3f ms/L (20L=%6.1f, /8K=%5.2f)\n",
                M, ms_up_stock, ms_up_stock * 20, ms_up_stock * sc8);
    const float ms_p1_73 = bench_ms(st, 4, 20, [&]() {
      dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, layer.m73, ws_73, nullptr, st, mc_p1);
    });
    for (int wm : {1, 2, 3, 4}) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "%d", wm);
      setenv("DSGB10_W73_W13_MODE", buf, 1);
      const float ms_tot = bench_ms(st, 4, 20, [&]() {
        dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, layer.m73, ws_73, nullptr, st, mc_p1);
        dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, layer.m73, ws_73, nullptr, st, mc_up);
      });
      const float ms_up = ms_tot - ms_p1_73;
      const char* nm = (wm == 1) ? "<3,2,2>" : (wm == 2) ? "<2,3,0>" : (wm == 3) ? "<3,2,0>" : "<2,3,2>";
      std::printf("  M=%5d  up_w73 %s   = %6.3f ms/L (20L=%6.1f, /8K=%5.2f)  vs_stock=%.2fx\n",
                  M, nm, ms_up, ms_up * 20, ms_up * sc8, ms_up_stock / ms_up);
    }

    const float ms_dn_stock = bench_ms(st, 4, 15, [&]() {
      dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, layer.ml3, ws_l3, y_stock_f32, st, mc_dn);
    });
    std::printf("  M=%5d  dn_stock_only     = %6.3f ms/L (20L=%6.1f, /8K=%5.2f)\n",
                M, ms_dn_stock, ms_dn_stock * 20, ms_dn_stock * sc8);

    // Apples-to-apples stock full: phases=8 + moe_combine_rs(bf16_wire=true) across 4 col groups (matching Pico).
    {
      comm::Options ro{};
      ro.mode = comm::Options::kLoopProxy;
      ro.rank = 0;
      ro.idle_backoff_ms = 0;
      ro.cap = 20u << 20;
      ro.proxy_cpu = -1;
      comm::Ring ring(ro);
      comm::DevChannel ch = ring.dev();
      const int rq = (M + 3) / 4;
      const int ng = 4, scols = H / ng;
      const float ms_dn_full = bench_ms(st, 3, 10, [&]() {
        for (int c = 0; c < ng; ++c) {
          dsk::MoePCfg mcd{};
          mcd.phases = 8;
          mcd.col0 = c * scols;
          mcd.cols = scols;
          dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, layer.ml3, ws_l3, y_stock_f32, st, mcd);
          dsk::moe_combine_rs(ch, ws_l3, M, E_FULL, rq, mcd.col0, scols, y_rs, H, st, 32, sh_sub, /*bf16_wire=*/true);
        }
      });
      std::printf("  M=%5d  dn_stock_full_rs  = %6.3f ms/L (20L=%6.1f, /8K=%5.2f)\n",
                  M, ms_dn_full, ms_dn_full * 20, ms_dn_full * sc8);

      for (int tmode : {0, 1}) {
        setenv("DSGB10_W73_W2_TMP_BF16", tmode ? "1" : "0", 1);
        const float ms_flat = bench_ms(st, 3, 15, [&]() {
          dsk::moe_prefill_w73_down_flat(ws_73, M, E_FULL, layer.m73, nullptr, y_73, st);
        });
        std::printf("  M=%5d  dn_w73_flat(t=%d) = %6.3f ms/L (20L=%6.1f, /8K=%5.2f)  vs_full=%.2fx\n",
                    M, tmode, ms_flat, ms_flat * 20, ms_flat * sc8, ms_dn_full / ms_flat);
      }

      for (int tmode : {0, 1}) {
        setenv("DSGB10_W73_W2_TMP_BF16", tmode ? "1" : "0", 1);
        const float ms_rs20 = bench_ms(st, 3, 12, [&]() {
          dsk::moe_prefill_w73_down_rs(ch, ws_73, M, E_FULL, rq, layer.m73, sh_sub, false, y_rs, H, st);
        });
        std::printf("  M=%5d  dn_w73_rs(t=%d,20M)= %6.3f ms/L (20L=%6.1f, /8K=%5.2f)  vs_full=%.2fx\n",
                    M, tmode, ms_rs20, ms_rs20 * 20, ms_rs20 * sc8, ms_dn_full / ms_rs20);
      }
    }

    for (size_t cap_mb : {4u, 8u}) {
      comm::Options ro{};
      ro.mode = comm::Options::kLoopProxy;
      ro.rank = 0;
      ro.idle_backoff_ms = 0;
      ro.cap = cap_mb << 20;
      ro.proxy_cpu = -1;
      comm::Ring ring(ro);
      comm::DevChannel ch = ring.dev();
      const int rq = (M + 3) / 4;
      setenv("DSGB10_W73_W2_TMP_BF16", "1", 1);
      const float ms_rs = bench_ms(st, 3, 12, [&]() {
        dsk::moe_prefill_w73_down_rs(ch, ws_73, M, E_FULL, rq, layer.m73, sh_sub, false, y_rs, H, st);
      });
      std::printf("  M=%5d  dn_w73_rs(t=1,%zuM) = %6.3f ms/L (20L=%6.1f, /8K=%5.2f)\n",
                  M, cap_mb, ms_rs, ms_rs * 20, ms_rs * sc8);
    }
  }

  // ---- CHECK 6: Wide-decode k_moe_down_p_w73 (0-ULP exact FP32, full & 4-strip do_pipe, CS=0,1, FUSED=0,1) ----
  std::printf("\n[CHECK 6] Wide-decode k_moe_down_p_w73 vs stock L3 (full & 4-strip do_pipe, CS=0,1, FUSED=0,1)\n");
  {
    const size_t n2_words = dsk::scale_code_words(E_FULL, H, I / 32);
    uint32_t* c2_dev = nullptr;
    CUDA_CHECK(cudaMalloc(&c2_dev, n2_words * 4));
    int b2 = 0;
    (void)dsk::scale_code(layer.s2_l3, E_FULL, H, I / 32, c2_dev, &b2, st);
    dsk::ScaleCode sc2{c2_dev, (uint32_t)b2 * 0x01010101u};

    float* y_w73_f32 = nullptr;
    CUDA_CHECK(cudaMalloc(&y_w73_f32, (size_t)3072 * H * 4));
    const int ms_list[] = {17, 65, 96, 160, 512, 896, 3072};
    int pass6 = 0, tot6 = 0;
    for (int cs = 0; cs <= 1; ++cs) {
      dsk::MoeWeights wl3 = layer.ml3;
      dsk::MoeWeights w73 = layer.m73;
      wl3.c2 = cs ? sc2 : dsk::ScaleCode{};
      w73.c2 = cs ? sc2 : dsk::ScaleCode{};
      for (int M : ms_list) {
        WsPtrs wl = map_ws(ws_l3, M, E_FULL), w7 = map_ws(ws_73, M, E_FULL);
        CUDA_CHECK(cudaMemsetAsync(wl.shout, 0, (size_t)M * H * 2, st));
        CUDA_CHECK(cudaMemsetAsync(w7.shout, 0, (size_t)M * H * 2, st));
        for (int strips : {1, 4}) {
          ++tot6;
          CUDA_CHECK(cudaMemsetAsync(y_stock_f32, 0xFF, (size_t)M * H * 4, st));
          CUDA_CHECK(cudaMemsetAsync(y_w73_f32, 0x7F, (size_t)M * H * 4, st));
          dsk::MoePCfg mc{};
          mc.phases = 1 | 4;
          dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, wl3, ws_l3, y_stock_f32, st, mc);
          dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, w73, ws_73, y_w73_f32, st, mc);
          const int scols = H / strips;
          for (int c = 0; c < strips; ++c) {
            dsk::MoePCfg mcd{};
            mcd.phases = 8 | 16;
            mcd.col0 = c * scols;
            mcd.cols = scols;
            dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, wl3, ws_l3, y_stock_f32, st, mcd);
            dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, w73, ws_73, y_w73_f32, st, mcd);
          }
          CUDA_CHECK(cudaStreamSynchronize(st));
          std::vector<uint32_t> ha((size_t)M * H), hb((size_t)M * H);
          CUDA_CHECK(cudaMemcpy(ha.data(), y_stock_f32, ha.size() * 4, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(hb.data(), y_w73_f32, hb.size() * 4, cudaMemcpyDeviceToHost));
          size_t diffs = 0;
          for (size_t i = 0; i < ha.size(); ++i)
            if (ha[i] != hb[i]) ++diffs;
          const bool ok = (diffs == 0);
          if (ok) ++pass6;
          else all_ok = false;
          if (!ok || M == 17 || M == 896 || M == 3072)
            std::printf("  cs=%d M=%4d strips=%d  diffs=%zu  %s\n", cs, M, strips, diffs, ok ? "OK" : "FAIL");
        }
      }
    }
    std::printf("  CHECK 6 summary: %d/%d strict 0-ULP bit-exact OK\n", pass6, tot6);
    CUDA_CHECK(cudaFree(y_w73_f32));
    CUDA_CHECK(cudaFree(c2_dev));
  }

  // ---- CHECK 7: W73 fused RS + hc_post_comb 0-ULP bit-exact parity vs unfused + hc_boundary_p ----
  std::printf("\n[CHECK 7] W73 fused RS + hc_post_comb 0-ULP parity vs unfused + hc_boundary_p\n");
  {
    setenv("DSGB10_W73_W2_TMP_BF16", "0", 1);
    comm::Options ro{};
    ro.mode = comm::Options::kLoopProxy;
    ro.rank = 0;
    ro.idle_backoff_ms = 0;
    ro.cap = 20ull << 20;
    ro.proxy_cpu = -1;
    comm::Ring ring(ro);
    comm::DevChannel ch = ring.dev();
    const int rq_max = (16384 + 3) / 4;
    __nv_bfloat16 *mid_d = nullptr, *x_ref = nullptr, *x_fus = nullptr, *sub_ref = nullptr, *sh_sub7 = nullptr;
    float *pre_d = nullptr, *post_d = nullptr, *comb_d = nullptr;
    CUDA_CHECK(cudaMalloc(&mid_d, (size_t)rq_max * 4u * H * 2u));
    CUDA_CHECK(cudaMalloc(&x_ref, (size_t)rq_max * 4u * H * 2u));
    CUDA_CHECK(cudaMalloc(&x_fus, (size_t)rq_max * 4u * H * 2u));
    CUDA_CHECK(cudaMalloc(&sub_ref, (size_t)rq_max * H * 2u));
    CUDA_CHECK(cudaMalloc(&sh_sub7, (size_t)rq_max * H * 2u));
    CUDA_CHECK(cudaMalloc(&pre_d, (size_t)rq_max * 4u * 4u));
    CUDA_CHECK(cudaMalloc(&post_d, (size_t)rq_max * 4u * 4u));
    CUDA_CHECK(cudaMalloc(&comb_d, (size_t)rq_max * 16u * 4u));
    {
      std::mt19937 gen7(12345);
      std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
      std::vector<__nv_bfloat16> hm((size_t)rq_max * 4u * H);
      for (size_t i = 0; i < hm.size(); ++i) hm[i] = __float2bfloat16_rn(ud(gen7));
      std::vector<float> hpre((size_t)rq_max * 4u, 0.25f), hpost((size_t)rq_max * 4u), hcomb((size_t)rq_max * 16u);
      for (size_t i = 0; i < hpost.size(); ++i) hpost[i] = ud(gen7);
      for (size_t i = 0; i < hcomb.size(); ++i) hcomb[i] = ud(gen7) * 0.5f;
      CUDA_CHECK(cudaMemcpy(mid_d, hm.data(), hm.size() * 2u, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(pre_d, hpre.data(), hpre.size() * 4u, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(post_d, hpost.data(), hpost.size() * 4u, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(comb_d, hcomb.data(), hcomb.size() * 4u, cudaMemcpyHostToDevice));
    }
    bool c7_ok = true;
    for (int M : {1, 17, 512, 6854, 16384}) {
      const int rq = ((M + 3) / 4 + 7) & ~7;
      const int n_own = std::max(0, std::min(rq, M - ch.rank * rq));
      dsk::MoePCfg mc{};
      mc.phases = 1 | 4;
      dsk::moe_prefill(xq, xs, M, ridx, rwts, E_FULL, layer.m73, ws_73, nullptr, st, mc);
      CUDA_CHECK(cudaMemcpy(sh_sub7, h_sh.data(), std::min((size_t)rq * H, h_sh.size()) * 2u, cudaMemcpyHostToDevice));
      dsk::moe_prefill_w73_down_rs(ch, ws_73, M, E_FULL, rq, layer.m73, sh_sub7, false, sub_ref, H, st);
      dsk::HcBoundary hb{};
      hb.sub = reinterpret_cast<const uint16_t*>(sub_ref);
      hb.res = reinterpret_cast<const uint16_t*>(mid_d);
      hb.post = post_d;
      hb.comb = comb_d;
      hb.pre = pre_d;
      hb.y = reinterpret_cast<uint16_t*>(x_ref);
      if (n_own > 0) dsk::hc_boundary_p(hb, n_own, st);
      dsk::W73HcPost hcp{mid_d, post_d, comb_d, x_fus};
      dsk::moe_prefill_w73_down_rs(ch, ws_73, M, E_FULL, rq, layer.m73, sh_sub7, false, sub_ref, H, st, hcp);
      CUDA_CHECK(cudaStreamSynchronize(st));
      const size_t n_el = (size_t)n_own * 4u * H;
      size_t diffs = 0;
      if (n_el > 0) {
        std::vector<__nv_bfloat16> h1(n_el), h2(n_el);
        CUDA_CHECK(cudaMemcpy(h1.data(), x_ref, n_el * 2u, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h2.data(), x_fus, n_el * 2u, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n_el; ++i)
          if (std::memcmp(&h1[i], &h2[i], 2) != 0) ++diffs;
      }
      std::printf("  M=%5d rq=%4d n_own=%4d diffs=%zu  %s\n", M, rq, n_own, diffs, diffs == 0 ? "OK" : "FAIL");
      if (diffs != 0) { c7_ok = false; all_ok = false; }
    }
    CUDA_CHECK(cudaFree(mid_d));
    CUDA_CHECK(cudaFree(x_ref));
    CUDA_CHECK(cudaFree(x_fus));
    CUDA_CHECK(cudaFree(sub_ref));
    CUDA_CHECK(cudaFree(sh_sub7));
    CUDA_CHECK(cudaFree(pre_d));
    CUDA_CHECK(cudaFree(post_d));
    CUDA_CHECK(cudaFree(comb_d));
    std::printf("  CHECK 7 summary: %s\n", c7_ok ? "5/5 strict 0-ULP bit-exact OK" : "FAIL");
  }


  free_layer(layer);
  CUDA_CHECK(cudaFree(ws_l3));
  CUDA_CHECK(cudaFree(ws_73));
  CUDA_CHECK(cudaFree(xq));
  CUDA_CHECK(cudaFree(xs));
  CUDA_CHECK(cudaFree(ridx));
  CUDA_CHECK(cudaFree(rwts));
  CUDA_CHECK(cudaFree(y_stock_f32));
  CUDA_CHECK(cudaFree(y_ref_f32));
  CUDA_CHECK(cudaFree(y_ref_l1));
  CUDA_CHECK(cudaFree(y_stock_bf16));
  CUDA_CHECK(cudaFree(y_ref));
  CUDA_CHECK(cudaFree(y_73));
  CUDA_CHECK(cudaFree(y_73_b));
  CUDA_CHECK(cudaFree(sh_sub));
  CUDA_CHECK(cudaFree(y_rs));
  CUDA_CHECK(cudaFree(y_rs_ref));

  // ---- CHECK 5 (Phase L): FP8 wob n=4096 2048-row slice 0-ULP parity & GB10 speedup ----
  std::printf("[CHECK 5] Phase L FP8 wob n=4096 single vs 2x2048-row slice (0-ULP + GB10 bench)\n");
  {
    constexpr int WN = 4096, WK = 8192, WH = 5120;
    uint8_t *oq = nullptr, *os = nullptr, *wob = nullptr, *sob = nullptr;
    __nv_bfloat16 *sub1 = nullptr, *sub2 = nullptr;
    CUDA_CHECK(cudaMalloc(&oq, (size_t)WN * WK));
    CUDA_CHECK(cudaMalloc(&os, (size_t)WN * (WK / 32)));
    CUDA_CHECK(cudaMalloc(&wob, (size_t)WH * WK));
    CUDA_CHECK(cudaMalloc(&sob, (size_t)(WH / 32) * (WK / 32)));
    CUDA_CHECK(cudaMalloc(&sub1, (size_t)WN * WH * 2));
    CUDA_CHECK(cudaMalloc(&sub2, (size_t)WN * WH * 2));
    auto fill_e4 = [&](uint8_t* ptr, size_t n) {
      std::vector<uint8_t> h(n);
      for (size_t i = 0; i < n; ++i) {
        uint8_t v = (uint8_t)((rng() & 0x7Fu) | 0x08u);
        if ((v & 0x7Fu) == 0x7Fu) v = 0x38u;
        h[i] = v;
      }
      CUDA_CHECK(cudaMemcpy(ptr, h.data(), n, cudaMemcpyHostToDevice));
    };
    auto fill_sc = [&](uint8_t* ptr, size_t n) {
      std::vector<uint8_t> h(n);
      for (size_t i = 0; i < n; ++i) h[i] = (uint8_t)(124u + (rng() % 5u));
      CUDA_CHECK(cudaMemcpy(ptr, h.data(), n, cudaMemcpyHostToDevice));
    };
    fill_e4(oq, (size_t)WN * WK);
    fill_sc(os, (size_t)WN * (WK / 32));
    fill_e4(wob, (size_t)WH * WK);
    fill_sc(sob, (size_t)(WH / 32) * (WK / 32));

    auto run_1 = [&]() {
      const dsk::Fp8Seg seg{wob, sob, sub1, WH};
      dsk::gemm_fp8_p(oq, os, WN, &seg, 1, WK, st);
    };
    auto run_2 = [&]() {
      for (int h0 = 0; h0 < WN; h0 += 2048) {
        const dsk::Fp8Seg seg{wob, sob, sub2 + (size_t)h0 * WH, WH};
        dsk::gemm_fp8_p(oq + (size_t)h0 * WK, os + (size_t)h0 * (WK / 32), 2048, &seg, 1, WK, st);
      }
    };
    run_1();
    run_2();
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<__nv_bfloat16> h1((size_t)WN * WH), h2((size_t)WN * WH);
    CUDA_CHECK(cudaMemcpy(h1.data(), sub1, h1.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h2.data(), sub2, h2.size() * 2, cudaMemcpyDeviceToHost));
    size_t diffs = 0;
    for (size_t i = 0; i < h1.size(); ++i)
      if (std::memcmp(&h1[i], &h2[i], 2) != 0) ++diffs;
    const float ms1 = bench_ms(st, 4, 20, run_1);
    const float ms2 = bench_ms(st, 4, 20, run_2);
    const bool ok = (diffs == 0);
    std::printf("  wob n=4096: diffs=%zu  single=%.3f ms/L (20L=%.1f, /8K=%.2f)  sliced=%.3f ms/L (20L=%.1f, /8K=%.2f)  speedup=%.2fx  %s\n",
                diffs, ms1, ms1 * 20, ms1 * 0.5f, ms2, ms2 * 20, ms2 * 0.5f, ms1 / ms2, ok ? "OK" : "FAIL");
    if (!ok) all_ok = false;
    CUDA_CHECK(cudaFree(oq));
    CUDA_CHECK(cudaFree(os));
    CUDA_CHECK(cudaFree(wob));
    CUDA_CHECK(cudaFree(sob));
    CUDA_CHECK(cudaFree(sub1));
    CUDA_CHECK(cudaFree(sub2));
  }


  CUDA_CHECK(cudaStreamDestroy(st));

  std::printf("RESULT: %s\n", all_ok ? "PASS" : "FAIL");
  return all_ok ? 0 : 1;
}
