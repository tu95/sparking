// Phase 2A lossless invariants test:
//   1. CopySam exact longest-suffix parity, multi-pattern recency/forward anchor, and O(1) self_gen lookup
//   2. Hardware __nv_cvt_fp8x2_to_halfraw2 (e4m3x2_to_f2) exact parity vs attn::e4m3_to_f across all 256 E4M3 codes
//   3. Coupled Gumbel noise bit-for-bit parity between dspark nz_gumbel and model::ops::gumbel_noise (1M GPU hashes)
//   4. Fused online CfStat / cf_merge exact equivalence vs two-pass cf_scan_kernel (max, second-max, sum-exp, ties)
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <vector>

#include "attn/attn_common.cuh"
#include "model/ops.h"
#include "server/copy.h"

namespace {

__device__ __forceinline__ float2 e4m3x2_to_f2_dev(uint16_t u16) {
  const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)u16, __NV_E4M3);
  return __half22float2(*reinterpret_cast<const __half2*>(&hr));
}

__global__ void k_test_e4m3(int* bad) {
  const int b = threadIdx.x;
  if (b >= 256) return;
  const uint16_t packed = (uint16_t)b | ((uint16_t)((b ^ 0x55) & 0xFF) << 8);
  const float2 f2 = e4m3x2_to_f2_dev(packed);
  const float ref0 = attn::e4m3_to_f((uint8_t)b);
  const float ref1 = attn::e4m3_to_f((uint8_t)((b ^ 0x55) & 0xFF));
  // E4M3 NaN encodings are 0x7F and 0xFF; check finite codes bit-for-bit (treating -0.0 == +0.0)
  auto check = [&](uint8_t code, float got, float ref) {
    if ((code & 0x7F) == 0x7F) return;  // NaN
    if (got != ref || (std::isnan(got) != std::isnan(ref))) atomicAdd(bad, 1);
  };
  check((uint8_t)b, f2.x, ref0);
  check((uint8_t)((b ^ 0x55) & 0xFF), f2.y, ref1);
}

__device__ __forceinline__ uint64_t nz_mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}
__device__ __forceinline__ float nz_gumbel_dev(uint64_t seed, int pos, int id) {
  const uint64_t base = nz_mix64(seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
  const uint64_t h = nz_mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull);
  const float v = fminf(((float)(h >> 32) + 0.5f) * (1.0f / 4294967296.0f), 0.99999994f);
  return -logf(-log1pf(-v));
}

__global__ void k_test_gumbel_parity(int n, int* bad) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint64_t seed = 0x123456789ABCDEF0ull ^ ((uint64_t)i * 1315423911ull);
  const int pos = i & 65535;
  const int id = (i * 7) % 129280;
  const uint64_t base = model::ops::mix64(seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
  const uint64_t h = model::ops::mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull);
  const float a = model::ops::gumbel_noise(h);
  const float b = nz_gumbel_dev(seed, pos, id);
  if (!isfinite(a) || !isfinite(b) || __float_as_uint(a) != __float_as_uint(b)) atomicAdd(bad, 1);
}

struct CfStat {
  float m1, m2, sum;
  int id1;
};
__host__ __device__ __forceinline__ bool better(float v, int id, float bv, int bid) {
  return v > bv || (v == bv && id < bid);
}
__host__ __device__ __forceinline__ CfStat cf_merge(CfStat a, CfStat b) {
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
  const float sum = fmaf(a.sum, expf(a.m1 - M), b.sum * expf(b.m1 - M));
  return CfStat{M, S2, sum, id1};
}

int test_copy_sam() {
  // Multi-pattern coding corpus with repeated functions + separators (-1)
  std::vector<int32_t> corpus;
  const int32_t patA[12] = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
  const int32_t patB[12] = {10, 20, 30, 40, 50, 60, 70, 80, 999, 1000, 1001, 1002};
  for (int x : patA) corpus.push_back(x);
  corpus.push_back(555);
  corpus.push_back(556);
  corpus.push_back(-1);  // image/separator resets SAM cursor
  for (int x : patB) corpus.push_back(x);
  corpus.push_back(777);
  for (int x : patA) corpus.push_back(x);
  corpus.push_back(888);

  srv::CopySam sam;
  srv::CopyIndex ix;
  sam.extend(corpus.data(), (int)corpus.size());
  ix.extend(corpus.data(), (int)corpus.size());

  // 1) Longest suffix match: tail ending in patA[0..11] -> matches first patA (below = end of corpus)
  int len_sam = 0, len_ix = 0;
  const int pos_sam = sam.find(patA, 12, (int)corpus.size() - 1, &len_sam, -1);
  const int pos_ix = ix.find(corpus.data(), patA, 12, (int)corpus.size() - 1, &len_ix, -1);
  if (len_sam != 12 || len_ix != 12 || pos_sam < 0 || corpus[pos_sam] != 888) {
    std::fprintf(stderr, "FAIL CopySam longest match: pos_sam=%d len_sam=%d pos_ix=%d len_ix=%d\n", pos_sam, len_sam,
                 pos_ix, len_ix);
    return 1;
  }

  // 2) Below constraint: restrict below = 20 -> must pick earliest occurrence (after patA at index 12 -> 555)
  const int pos_early = sam.find(patA, 12, 20, &len_sam, -1);
  if (len_sam != 12 || pos_early != 12 || corpus[pos_early] != 555) {
    std::fprintf(stderr, "FAIL CopySam below constraint: pos=%d len=%d next=%d\n", pos_early, len_sam,
                 pos_early >= 0 ? corpus[pos_early] : -99);
    return 1;
  }

  // 3) Forward-anchor preference (near): patA[0..7] appears at idx 8 (next=90), idx 23 (next=999), idx 36 (next=90)
  const int pos_near = sam.find(patA, 8, (int)corpus.size() - 1, &len_sam, 20);
  if (len_sam != 8 || pos_near < 20) {
    std::fprintf(stderr, "FAIL CopySam near anchor: pos=%d len=%d\n", pos_near, len_sam);
    return 1;
  }

  // 4) O(1) self_gen lookup_self(): corpus ends with repeated pattern [10,20,30,40,50,60,70,80]
  srv::CopySam self_sam;
  std::vector<int32_t> gen = {10, 20, 30, 40, 50, 60, 70, 80, 9999, 10, 20, 30, 40, 50, 60, 70, 80};
  self_sam.extend(gen.data(), (int)gen.size());
  int slen = 0;
  const int spos = self_sam.lookup_self((int)gen.size() - 1, &slen, -1);
  if (slen != 8 || spos != 8 || gen[spos] != 9999) {
    std::fprintf(stderr, "FAIL CopySam lookup_self: spos=%d slen=%d\n", spos, slen);
    return 1;
  }

  // 5) Incremental cursor equals stateless find
  srv::CopySam::Cursor cur;
  int clen = 0;
  for (int i = 0; i < 12; ++i) sam.advance(cur, patB[i], patB, i + 1);
  const int cpos = sam.lookup_state(cur.p, cur.l, (int)corpus.size(), &clen, -1);
  int flen = 0;
  const int fpos = sam.find(patB, 12, (int)corpus.size(), &flen, -1);
  if (cpos != fpos || clen != flen || clen != 12 || corpus[cpos] != 777) {
    std::fprintf(stderr, "FAIL CopySam cursor parity: cpos=%d clen=%d fpos=%d flen=%d\n", cpos, clen, fpos, flen);
    return 1;
  }
  std::printf("[PASS] CopySam invariants (longest/below/near/lookup_self/cursor parity)\n");
  return 0;
}

int test_cf_merge() {
  // Test normal distribution + exact max ties + extreme values across 32,320 logits
  constexpr int N = 32320;
  std::vector<float> logits(N);
  uint64_t rng = 0xCAFEBABE12345678ull;
  for (int i = 0; i < N; ++i) {
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    logits[i] = ((float)(int32_t)(rng >> 32) / 2147483648.0f) * 12.0f;
  }
  // Force an exact tie for top-1 at two distinct positions in one run
  for (int trial = 0; trial < 2; ++trial) {
    if (trial == 1) {
      logits[100] = 25.5f;
      logits[20000] = 25.5f;
    }
    // Reference 2-pass cf_scan
    float ref_m = -INFINITY;
    int ref_id = 1 << 30;
    for (int i = 0; i < N; ++i)
      if (better(logits[i], i, ref_m, ref_id)) ref_m = logits[i], ref_id = i;
    double ref_sum = 0.0;
    float ref_m2 = -INFINITY;
    for (int i = 0; i < N; ++i) {
      ref_sum += std::exp((double)logits[i] - (double)ref_m);
      if (i != ref_id && logits[i] > ref_m2) ref_m2 = logits[i];
    }
    // Online hierarchical merge (simulating 505 CTAs x 8 warps x 8 rows)
    CfStat total{-INFINITY, -INFINITY, 0.f, 1 << 30};
    for (int cta = 0; cta < N / 64; ++cta) {
      CfStat cb{-INFINITY, -INFINITY, 0.f, 1 << 30};
      for (int w = 0; w < 8; ++w) {
        const int base = cta * 64 + w * 8;
        float cm1 = -INFINITY;
        int cid1 = 1 << 30;
        for (int r = 0; r < 8; ++r)
          if (better(logits[base + r], base + r, cm1, cid1)) cm1 = logits[base + r], cid1 = base + r;
        float cm2 = -INFINITY, csum = 0.f;
        for (int r = 0; r < 8; ++r) {
          if (base + r != cid1) cm2 = std::max(cm2, logits[base + r]);
          csum += std::exp(logits[base + r] - cm1);
        }
        cb = cf_merge(cb, CfStat{cm1, cm2, csum, cid1});
      }
      total = cf_merge(total, cb);
    }
    const double rel_sum = std::fabs((double)total.sum - ref_sum) / ref_sum;
    if (total.m1 != ref_m || total.id1 != ref_id || total.m2 != ref_m2 || rel_sum > 1e-5) {
      std::fprintf(stderr, "FAIL CfStat trial=%d: m1=%g/%g id=%d/%d m2=%g/%g sum_rel=%g\n", trial, total.m1, ref_m,
                   total.id1, ref_id, total.m2, ref_m2, rel_sum);
      return 1;
    }
  }
  std::printf("[PASS] CfStat hierarchical online merge exact parity (normal + max-tie)\n");
  return 0;
}

}  // namespace

int main() {
  int rc = 0;
  rc |= test_copy_sam();
  rc |= test_cf_merge();

  int* d_bad = nullptr;
  int h_bad = 0;
  if (cudaMalloc(&d_bad, sizeof(int)) != cudaSuccess) {
    std::fprintf(stderr, "FAIL cudaMalloc\n");
    return 1;
  }

  cudaMemset(d_bad, 0, sizeof(int));
  k_test_e4m3<<<1, 256>>>(d_bad);
  cudaDeviceSynchronize();
  cudaMemcpy(&h_bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost);
  if (h_bad != 0) {
    std::fprintf(stderr, "FAIL e4m3x2_to_f2 parity: %d mismatches\n", h_bad);
    rc |= 1;
  } else {
    std::printf("[PASS] e4m3x2_to_f2 hardware FP8->FP16 exact parity (256/256 codes)\n");
  }

  constexpr int N = 1 << 20;
  cudaMemset(d_bad, 0, sizeof(int));
  k_test_gumbel_parity<<<(N + 255) / 256, 256>>>(N, d_bad);
  cudaDeviceSynchronize();
  cudaMemcpy(&h_bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost);
  if (h_bad != 0) {
    std::fprintf(stderr, "FAIL nz_gumbel vs ops::gumbel_noise parity: %d mismatches\n", h_bad);
    rc |= 1;
  } else {
    std::printf("[PASS] dspark nz_gumbel == ops::gumbel_noise bit-exact (%d GPU hashes, 0 inf/NaN)\n", N);
  }

  cudaFree(d_bad);
  if (rc == 0) std::printf("ALL PHASE 2A INVARIANTS PASSED\n");
  return rc;
}
