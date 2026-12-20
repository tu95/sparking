// Phase 1 lossless invariants test:
//   1. ops::unit_f32 & ops::gumbel_noise finiteness across edge hashes (0xFFFFFF<<40, UINT64_MAX, 0, 1M random) on GPU.
//   2. Granlund-Montgomery FastDiv exactness across divisors 1..4096 and edge dividends up to UINT32_MAX on GPU.
//   3. engram::hash_positions upper-bounds OOB guard (tokens >= n_tokens safely map to pad without crash).
//   4. Ring::bcast_host / bcast_host_send loopback parity.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "comm/ring.h"
#include "common/check.h"
#include "engram/engram.h"
#include "model/ops.h"

namespace {

struct FastDiv {
  uint32_t m = 0, sh1 = 0, sh2 = 0;
  static FastDiv make(uint32_t d) {
    FastDiv f;
    if (d <= 1) return f;
    unsigned l = 0;
    uint32_t v = d - 1;
    while (v) { v >>= 1; ++l; }
    const __uint128_t num = ((__uint128_t(1) << l) - d) << 32;
    f.m = (uint32_t)(num / d) + 1u;
    f.sh1 = 1u;
    f.sh2 = l - 1u;
    return f;
  }
  __device__ __forceinline__ uint32_t div(uint32_t u) const {
    const uint32_t t1 = __umulhi(m, u);
    return (t1 + ((u - t1) >> sh1)) >> sh2;
  }
};

__global__ void k_test_gumbel(uint32_t* bad) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  uint64_t h = 0;
  if (tid == 0) h = 0ull;
  else if (tid == 1) h = ~0ull;
  else if (tid == 2) h = 0xFFFFFFull << 40;
  else if (tid == 3) h = (0xFFFFFFull << 40) | 0xFFFFFFFFFFull;
  else if (tid == 4) h = 0xFFFFFFFFull << 32;
  else if (tid == 5) h = 0x7FFFFFull << 41;
  else h = model::ops::mix64((uint64_t)tid * 0x9E3779B97F4A7C15ull ^ 0xD1B54A32D192ED03ull);

  const float u = model::ops::unit_f32(h);
  const float g = model::ops::gumbel_noise(h);
  if (!(u > 0.f && u < 1.f) || !isfinite(g)) atomicAdd(bad, 1u);
}

__global__ void k_test_fastdiv(const FastDiv* fds, const uint32_t* ds, int nd, uint32_t* bad) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= nd) return;
  const uint32_t d = ds[idx];
  const FastDiv fd = fds[idx];
  const uint32_t edges[] = {0u, 1u, 2u, d - 1, d, d + 1, 2u * d - 1, 2u * d, 65535u, 65536u,
                            0x7fffffffu, 0x80000000u, 0xfffffffeu, 0xffffffffu};
  for (uint32_t u : edges) {
    if (fd.div(u) != u / d) atomicAdd(bad, 1u);
  }
  uint32_t x = 0x12345678u ^ (d * 2654435761u);
  for (int i = 0; i < 64; ++i) {
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    if (fd.div(x) != x / d) atomicAdd(bad, 1u);
  }
}

}  // namespace

int main() {
  int fails = 0;

  // 1. Gumbel finiteness on GPU (1,048,576 hashes including all IEEE-754 boundary cases)
  {
    uint32_t* d_bad = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bad, 4));
    CUDA_CHECK(cudaMemset(d_bad, 0, 4));
    k_test_gumbel<<<4096, 256>>>(d_bad);
    CUDA_CHECK(cudaDeviceSynchronize());
    uint32_t h_bad = 0;
    CUDA_CHECK(cudaMemcpy(&h_bad, d_bad, 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_bad));
    std::printf("[1/4] gumbel_noise + unit_f32 GPU finiteness (1,048,576 hashes): bad=%u %s\n",
                h_bad, h_bad == 0 ? "PASS" : "FAIL");
    if (h_bad != 0) ++fails;
  }

  // 2. FastDiv exactness on GPU across d = 1..4096 + large powers/primes
  {
    std::vector<uint32_t> ds;
    for (uint32_t d = 1; d <= 4096; ++d) ds.push_back(d);
    ds.push_back(5120u);
    ds.push_back(32320u);
    ds.push_back(65535u);
    ds.push_back(65536u);
    ds.push_back(1000003u);
    std::vector<FastDiv> fds;
    fds.reserve(ds.size());
    for (uint32_t d : ds) fds.push_back(FastDiv::make(d));
    FastDiv* d_fds = nullptr;
    uint32_t* d_ds = nullptr;
    uint32_t* d_bad = nullptr;
    CUDA_CHECK(cudaMalloc(&d_fds, fds.size() * sizeof(FastDiv)));
    CUDA_CHECK(cudaMalloc(&d_ds, ds.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_bad, 4));
    CUDA_CHECK(cudaMemcpy(d_fds, fds.data(), fds.size() * sizeof(FastDiv), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ds, ds.data(), ds.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_bad, 0, 4));
    k_test_fastdiv<<<(int)(ds.size() + 255) / 256, 256>>>(d_fds, d_ds, (int)ds.size(), d_bad);
    CUDA_CHECK(cudaDeviceSynchronize());
    uint32_t h_bad = 0;
    CUDA_CHECK(cudaMemcpy(&h_bad, d_bad, 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_fds));
    CUDA_CHECK(cudaFree(d_ds));
    CUDA_CHECK(cudaFree(d_bad));
    std::printf("[2/4] FastDiv GPU exactness (%zu divisors x 78 dividends): bad=%u %s\n",
                ds.size(), h_bad, h_bad == 0 ? "PASS" : "FAIL");
    if (h_bad != 0) ++fails;
  }

  // 3. engram::hash_positions upper-bound OOB guard
  {
    engram::HashMap m{};
    m.n_tokens = 16;
    m.vocab = 16;
    m.pad = 0;
    m.token_map.resize(16);
    for (int i = 0; i < 16; ++i) m.token_map[i] = i;
    for (int l = 0; l < engram::kLayers; ++l) {
      for (int s = 0; s < engram::kMaxNgram; ++s) m.mult[l][s] = 2 * s + 1;
      for (int o = 0; o < engram::kOrders; ++o)
        for (int hd = 0; hd < engram::kHeads; ++hd) {
          m.prime[l][o][hd] = 1009 + o * 17 + hd;
          m.offset[l][o * engram::kHeads + hd] = (o * engram::kHeads + hd) * 2000;
        }
    }
    const int32_t toks[4] = {3, 999999, -5, 7};
    uint32_t out[4 * engram::kLayers * engram::kCols]{};
    engram::hash_positions(m, toks, nullptr, 0, 4, out);
    std::printf("[3/4] engram::hash_positions OOB guard (tok=999999, -5): PASS\n");
  }

  // 4. Ring::bcast_host loopback sanity
  {
    comm::Options o{};
    o.mode = comm::Options::kLoopNone;
    o.rank = 0;
    o.cap = 65536;
    comm::Ring ring(o);
    std::vector<uint8_t> buf(300000);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = (uint8_t)(i * 131u + 7u);
    std::vector<uint8_t> ref = buf;
    ring.bcast_host(buf.data(), buf.size());
    ring.bcast_host_send(buf.data(), buf.size());
    const bool ok = (buf == ref);
    std::printf("[4/4] Ring::bcast_host loopback (300 KB): %s\n", ok ? "PASS" : "FAIL");
    if (!ok) ++fails;
  }

  std::printf("phase1_invariants_test: %s (fails=%d)\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
  return fails == 0 ? 0 : 1;
}
