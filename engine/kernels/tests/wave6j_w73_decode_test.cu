// Wave 6J verification test:
// 1. Exact 0-byte equivalence between Pico tile_fp4 + repack_l3_to_w73_{w13,w2}
//    and ALDRISE v2.0.1 detail::pack<false/true> (credited to Aldrise/aldrise-dsv41-spark, Apache-2.0).
// 2. Exact 0-ULP decode parity across all 6 moe.cu kernels (M=1,4,8,9,12,16,17,33,64,128? capped at kWRows=64),
//    both CS=true (coded scales) and CS=false (raw scales), including hq, hs, and y!
// 3. Decode bandwidth / latency parity L3 vs W73 (CS=true) at M=1,4,8,16,64.

#include "common/check.h"
#include "kernels/dsk.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int E = 384, H = 5120, I = 576, TopK = 6;
constexpr int KB1 = H / 32, KB2 = I / 32;
constexpr size_t W13_E = (size_t)I * H / 2, S13_E = (size_t)I * KB1;
constexpr size_t W2_E = (size_t)H * I / 2, S2_E = (size_t)H * KB2;

__device__ __forceinline__ uint32_t mix32(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du;
  x ^= x >> 15; x *= 0x846ca68bu;
  x ^= x >> 16; return x;
}

__global__ void k_fill_nat(uint8_t* p, size_t n, uint32_t seed, int mode) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t h = mix32((uint32_t)i ^ seed);
    if (mode == 0) p[i] = (uint8_t)(h & 0xffu);
    else if (mode == 1) {
      // Realistic scale distribution: ~92% in {124, 125}, ~8% outside -> exercises BOTH coded & raw fallback!
      p[i] = (h % 100u < 92u) ? (uint8_t)(124u + (h & 1u)) : (uint8_t)(120u + (h % 9u));
    } else {
      // Activation e4m3 (avoid NaN 0x7f/0xff)
      uint8_t v = (uint8_t)(h & 0x7eu);
      if ((h & 128u) && v != 0) v |= 0x80u;
      p[i] = v;
    }
  }
}

// Exact copy of ALDRISE detail::pack<Down> (Apache-2.0, Aldrise/aldrise-dsv41-spark) for Check 1 ground truth.
template <bool Down>
__global__ void k_aldrise_pack_ref(const uint4* w, uint4* dst, const uint4* scales, uint4* sdst) {
  constexpr int N = Down ? H : I, D = Down ? I : H;
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int r = (int)(i / (D / 32)), j = (int)(i % (D / 32));
  const int e = r / N, n = r % N;
  size_t offset = (((size_t)e * (D / 128) + j / 4) * N + n) * 4 + (j & 3);
  if constexpr (Down) {
    if (j >= 16) offset = (size_t)E * H * 16 + (size_t)r * 2 + (j - 16);
  } else if (i < (size_t)E * I * 10) {
    const size_t sr = i / 10;
    sdst[((sr / I) * 10 + i % 10) * I + sr % I] = scales[i];
  }
  dst[offset] = w[i];
}

__global__ void k_fill_routes(int* idx, float* wts, int M, uint32_t seed) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  const uint32_t h = mix32((uint32_t)m ^ seed);
  // Mix shared/overlapping experts across rows so RG & r16 multi-row groups fire.
  for (int k = 0; k < TopK; ++k) {
    int e = (int)((h + k * 13 + (m / 3) * 7) % E);
    // Guarantee distinct experts per token
    for (int p = 0; p < k; ++p)
      if (idx[m * TopK + p] == e) { e = (e + 1) % E; p = -1; }
    idx[m * TopK + k] = e;
    wts[m * TopK + k] = 0.08f + 0.04f * (float)k;
  }
}

__global__ void k_diff_bytes(const uint8_t* a, const uint8_t* b, size_t n, unsigned long long* cnt) {
  unsigned long long loc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    if (a[i] != b[i]) ++loc;
  if (loc) atomicAdd(cnt, loc);
}

static size_t diff_bytes(const void* a, const void* b, size_t n) {
  unsigned long long* d;
  CUDA_CHECK(cudaMalloc(&d, 8));
  CUDA_CHECK(cudaMemset(d, 0, 8));
  k_diff_bytes<<<512, 256>>>((const uint8_t*)a, (const uint8_t*)b, n, d);
  unsigned long long h = 0;
  CUDA_CHECK(cudaMemcpy(&h, d, 8, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d));
  return (size_t)h;
}

static float bench_ms(auto&& fn, int warmup = 10, int iters = 50) {
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaEventRecord(e0));
  for (int i = 0; i < iters; ++i) fn();
  CUDA_CHECK(cudaEventRecord(e1));
  CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  return ms / (float)iters;
}

}  // namespace

int main() {
  bool all_ok = true;
  const size_t w13_b = (size_t)E * W13_E, s13_b = (size_t)E * S13_E;
  const size_t w2_b = (size_t)E * W2_E, s2_b = (size_t)E * S2_E;

  uint8_t *w1_nat, *s1_nat, *w3_nat, *s3_nat, *w2_nat, *s2_nat;
  uint8_t *w1_l3, *s1_l3, *w3_l3, *s3_l3, *w2_l3, *s2_l3;
  uint8_t *w1_w73, *s1_w73, *w3_w73, *s3_w73, *w2_w73, *s2_w73;
  uint8_t *ref_w, *ref_s;
  uint8_t *sh_w1, *sh_s1, *sh_w3, *sh_s3, *sh_w2, *sh_s2;

  CUDA_CHECK(cudaMalloc(&w1_nat, w13_b)); CUDA_CHECK(cudaMalloc(&s1_nat, s13_b));
  CUDA_CHECK(cudaMalloc(&w3_nat, w13_b)); CUDA_CHECK(cudaMalloc(&s3_nat, s13_b));
  CUDA_CHECK(cudaMalloc(&w2_nat, w2_b));  CUDA_CHECK(cudaMalloc(&s2_nat, s2_b));
  CUDA_CHECK(cudaMalloc(&w1_l3, w13_b));  CUDA_CHECK(cudaMalloc(&s1_l3, s13_b));
  CUDA_CHECK(cudaMalloc(&w3_l3, w13_b));  CUDA_CHECK(cudaMalloc(&s3_l3, s13_b));
  CUDA_CHECK(cudaMalloc(&w2_l3, w2_b));   CUDA_CHECK(cudaMalloc(&s2_l3, s2_b));
  CUDA_CHECK(cudaMalloc(&w1_w73, w13_b)); CUDA_CHECK(cudaMalloc(&s1_w73, s13_b));
  CUDA_CHECK(cudaMalloc(&w3_w73, w13_b)); CUDA_CHECK(cudaMalloc(&s3_w73, s13_b));
  CUDA_CHECK(cudaMalloc(&w2_w73, w2_b));  CUDA_CHECK(cudaMalloc(&s2_w73, s2_b));
  CUDA_CHECK(cudaMalloc(&ref_w, w13_b));  CUDA_CHECK(cudaMalloc(&ref_s, s13_b));
  CUDA_CHECK(cudaMalloc(&sh_w1, (size_t)I * H)); CUDA_CHECK(cudaMalloc(&sh_s1, (size_t)(I / 32) * (H / 32)));
  CUDA_CHECK(cudaMalloc(&sh_w3, (size_t)I * H)); CUDA_CHECK(cudaMalloc(&sh_s3, (size_t)(I / 32) * (H / 32)));
  CUDA_CHECK(cudaMalloc(&sh_w2, (size_t)H * I)); CUDA_CHECK(cudaMalloc(&sh_s2, (size_t)(H / 32) * (I / 32)));

  k_fill_nat<<<512, 256>>>(w1_nat, w13_b, 0x1111u, 0);
  k_fill_nat<<<512, 256>>>(s1_nat, s13_b, 0x2222u, 1);
  k_fill_nat<<<512, 256>>>(w3_nat, w13_b, 0x3333u, 0);
  k_fill_nat<<<512, 256>>>(s3_nat, s13_b, 0x4444u, 1);
  k_fill_nat<<<512, 256>>>(w2_nat, w2_b, 0x5555u, 0);
  k_fill_nat<<<512, 256>>>(s2_nat, s2_b, 0x6666u, 1);
  k_fill_nat<<<256, 256>>>(sh_w1, (size_t)I * H, 0x7111u, 2);
  k_fill_nat<<<64, 256>>>(sh_s1, (size_t)(I / 32) * (H / 32), 0x7222u, 1);
  k_fill_nat<<<256, 256>>>(sh_w3, (size_t)I * H, 0x7333u, 2);
  k_fill_nat<<<64, 256>>>(sh_s3, (size_t)(I / 32) * (H / 32), 0x7444u, 1);
  k_fill_nat<<<256, 256>>>(sh_w2, (size_t)H * I, 0x7555u, 2);
  k_fill_nat<<<64, 256>>>(sh_s2, (size_t)(H / 32) * (I / 32), 0x7666u, 1);

  // Path A: nat -> L3 -> W73
  dsk::tile_fp4(w1_nat, s1_nat, w1_l3, s1_l3, E * I, H, 0);
  dsk::tile_fp4(w3_nat, s3_nat, w3_l3, s3_l3, E * I, H, 0);
  dsk::tile_fp4(w2_nat, s2_nat, w2_l3, s2_l3, E * H, I, 0);
  dsk::repack_l3_to_w73_w13(w1_l3, s1_l3, w1_w73, s1_w73, E, I, H, 0);
  dsk::repack_l3_to_w73_w13(w3_l3, s3_l3, w3_w73, s3_w73, E, I, H, 0);
  dsk::repack_l3_to_w73_w2(w2_l3, s2_l3, w2_w73, s2_w73, E, H, I, 0);

  // Path B: ALDRISE pack reference directly from nat
  k_aldrise_pack_ref<false><<<E * I * H / 32 / 256, 256>>>(
      (const uint4*)w1_nat, (uint4*)ref_w, (const uint4*)s1_nat, (uint4*)ref_s);
  size_t d_w1 = diff_bytes(w1_w73, ref_w, w13_b);
  size_t d_s1 = diff_bytes(s1_w73, ref_s, s13_b);
  k_aldrise_pack_ref<true><<<E * I * H / 32 / 256, 256>>>(
      (const uint4*)w2_nat, (uint4*)ref_w, nullptr, nullptr);
  size_t d_w2 = diff_bytes(w2_w73, ref_w, w2_b);
  size_t d_s2 = diff_bytes(s2_w73, s2_nat, s2_b);
  std::printf("[CHECK 1 LAYOUT] d_w1=%zu d_s1=%zu d_w2=%zu d_s2=%zu\n", d_w1, d_s1, d_w2, d_s2);
  if (d_w1 || d_s1 || d_w2 || d_s2) all_ok = false;

  // Build scale codes on L3 scales
  const size_t n13 = dsk::scale_code_words(E, I, KB1);
  const size_t n2 = dsk::scale_code_words(E, H, KB2);
  uint32_t* code;
  CUDA_CHECK(cudaMalloc(&code, (2 * n13 + n2) * 4));
  int b1, b3, b2;
  double cs1 = dsk::scale_code(s1_l3, E, I, KB1, code, &b1, 0);
  double cs3 = dsk::scale_code(s3_l3, E, I, KB1, code + n13, &b3, 0);
  double cs2 = dsk::scale_code(s2_l3, E, H, KB2, code + 2 * n13, &b2, 0);
  std::printf("[SCALE CODE] share w1=%.3f w3=%.3f w2=%.3f (mixed coded+raw!)\n", cs1, cs3, cs2);

  dsk::MoeWeights wl3{}, ww73{};
  wl3.w1 = w1_l3; wl3.s1 = s1_l3; wl3.w3 = w3_l3; wl3.s3 = s3_l3; wl3.w2 = w2_l3; wl3.s2 = s2_l3;
  wl3.sh_w1 = sh_w1; wl3.sh_s1 = sh_s1; wl3.sh_w3 = sh_w3; wl3.sh_s3 = sh_s3; wl3.sh_w2 = sh_w2; wl3.sh_s2 = sh_s2;
  ww73 = wl3;
  ww73.w1 = w1_w73; ww73.s1 = s1_w73; ww73.w3 = w3_w73; ww73.s3 = s3_w73; ww73.w2 = w2_w73; ww73.s2 = s2_w73;
  ww73.w73 = true; ww73.w73_E = E;

  const size_t ws_sz = std::max(dsk::moe_workspace_bytes(), dsk::moe_rows_workspace_bytes());
  uint8_t *ws_a, *ws_b, *xq, *xs;
  float *y_a, *y_b, *wts;
  int* idx;
  CUDA_CHECK(cudaMalloc(&ws_a, ws_sz)); CUDA_CHECK(cudaMalloc(&ws_b, ws_sz));
  CUDA_CHECK(cudaMalloc(&xq, (size_t)64 * H)); CUDA_CHECK(cudaMalloc(&xs, (size_t)64 * KB1));
  CUDA_CHECK(cudaMalloc(&y_a, (size_t)64 * H * 4)); CUDA_CHECK(cudaMalloc(&y_b, (size_t)64 * H * 4));
  CUDA_CHECK(cudaMalloc(&idx, (size_t)64 * TopK * 4)); CUDA_CHECK(cudaMalloc(&wts, (size_t)64 * TopK * 4));
  k_fill_nat<<<64, 256>>>(xq, (size_t)64 * H, 0x8111u, 2);
  k_fill_nat<<<16, 256>>>(xs, (size_t)64 * KB1, 0x8222u, 1);
  k_fill_routes<<<4, 64>>>(idx, wts, 64, 0x9999u);

  // Check 2: 0-ULP parity across ALL 6 kernels, CS=false and CS=true
  auto run_parity = [&](int M, bool use_cs, int upv, int downv) {
    dsk::MoeWeights a = wl3, b = ww73;
    if (use_cs) {
      a.c1 = b.c1 = {code, (uint32_t)b1 * 0x01010101u};
      a.c3 = b.c3 = {code + n13, (uint32_t)b3 * 0x01010101u};
      a.c2 = b.c2 = {code + 2 * n13, (uint32_t)b2 * 0x01010101u};
    }
    CUDA_CHECK(cudaMemset(ws_a, 0, ws_sz)); CUDA_CHECK(cudaMemset(ws_b, 0, ws_sz));
    CUDA_CHECK(cudaMemset(y_a, 0, (size_t)M * H * 4)); CUDA_CHECK(cudaMemset(y_b, 0, (size_t)M * H * 4));
    if (M <= 16) {
      dsk::MoeCfg cfg{};
      cfg.up = upv; cfg.down = downv; cfg.up16 = upv; cfg.down16 = downv;
      dsk::moe(xq, xs, M, idx, wts, a, ws_a, y_a, cfg, 0);
      dsk::moe(xq, xs, M, idx, wts, b, ws_b, y_b, cfg, 0);
    } else {
      dsk::moe_rows(xq, xs, M, idx, wts, a, ws_a, y_a, 0, 0);
      dsk::moe_rows(xq, xs, M, idx, wts, b, ws_b, y_b, 0, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    size_t dy = diff_bytes(y_a, y_b, (size_t)M * H * 4);
    size_t dws = (M <= 16) ? diff_bytes(ws_a, ws_b, (size_t)(TopK * M) * M * I) : diff_bytes(ws_a, ws_b, (size_t)M * TopK * I);
    std::printf("[CHECK 2 M=%2d cs=%d u=%d d=%d] dy=%zu dhq_sample=%zu %s\n",
                M, (int)use_cs, upv, downv, dy, dws, (dy == 0 && dws == 0) ? "OK" : "FAIL");
    if (dy != 0 || dws != 0) all_ok = false;
  };

  for (int use_cs = 0; use_cs <= 1; ++use_cs) {
    run_parity(1, use_cs, 0, 2);
    run_parity(4, use_cs, 0, 4);
    run_parity(8, use_cs, 0, 4);
    if (!use_cs) {
      run_parity(4, 0, 2, 0);  // KUE=1 up=2 + down=0
      run_parity(12, 0, 3, 2); // KU=1 up16=3
    }
    run_parity(9, use_cs, 4, 2);
    run_parity(12, use_cs, 4, 2);
    run_parity(16, use_cs, 4, 2);
    run_parity(17, use_cs, 0, 0);
    run_parity(33, use_cs, 0, 0);
    run_parity(64, use_cs, 0, 0);
  }

  // Check 3: Bandwidth / latency parity (CS=true production defaults)
  wl3.c1 = ww73.c1 = {code, (uint32_t)b1 * 0x01010101u};
  wl3.c3 = ww73.c3 = {code + n13, (uint32_t)b3 * 0x01010101u};
  wl3.c2 = ww73.c2 = {code + 2 * n13, (uint32_t)b2 * 0x01010101u};
  for (int M : {1, 4, 8, 16, 64}) {
    float ms_l3 = 0.f, ms_w73 = 0.f;
    if (M <= 16) {
      dsk::MoeCfg cfg{};
      cfg.up = 0; cfg.down = (M == 1 ? 2 : 4); cfg.up16 = 4; cfg.down16 = 2;
      ms_l3 = bench_ms([&] { dsk::moe(xq, xs, M, idx, wts, wl3, ws_a, y_a, cfg, 0); });
      ms_w73 = bench_ms([&] { dsk::moe(xq, xs, M, idx, wts, ww73, ws_b, y_b, cfg, 0); });
    } else {
      ms_l3 = bench_ms([&] { dsk::moe_rows(xq, xs, M, idx, wts, wl3, ws_a, y_a, 0, 0); });
      ms_w73 = bench_ms([&] { dsk::moe_rows(xq, xs, M, idx, wts, ww73, ws_b, y_b, 0, 0); });
    }
    std::printf("[CHECK 3 BENCH M=%2d CS=1] L3=%.4f ms  W73=%.4f ms  ratio(L3/W73)=%.3fx\n",
                M, ms_l3, ms_w73, ms_l3 / ms_w73);
  }

  std::printf("RESULT: %s\n", all_ok ? "PASS" : "FAIL");
  return all_ok ? 0 : 1;
}
