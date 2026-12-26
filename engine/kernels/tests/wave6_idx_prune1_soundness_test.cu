// Adversarial 0-ULP soundness torture test for DSGB10_PF_IDX_PRUNE=1 (SB256 L2-4 Cauchy-Schwarz).
// Verifies bit-exact equality (both out_pos AND out_key) vs brute-force DSGB10_PF_IDX_PRUNE=0.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "attn/attn.h"
#include "common/check.h"
#include "kernels/prefill_attn.h"

namespace {

// Pack E2M1 nibble index: 0..7 positive {0,0.5,1,1.5,2,3,4,6}, 8..15 negative
static uint8_t make_byte(uint8_t lo_nib, uint8_t hi_nib) { return (uint8_t)((lo_nib & 0xFu) | ((hi_nib & 0xFu) << 4)); }

template <typename T>
struct DevBuf {
  T* p = nullptr;
  size_t n = 0;
  explicit DevBuf(size_t count) : n(count) { CUDA_CHECK(cudaMalloc(&p, count * sizeof(T))); }
  ~DevBuf() { if (p) cudaFree(p); }
  void upload(const std::vector<T>& h) { CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
  std::vector<T> download() const {
    std::vector<T> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

struct CaseResult {
  const char* name;
  int rows, n, kmax;
  int bad_pos, bad_key;
  bool pass;
};

CaseResult run_case(const char* name, int R, int n, int ratio, int kmax, int batch,
                    const std::vector<uint8_t>& h_qq, const std::vector<uint32_t>& h_qsc,
                    const std::vector<float>& h_qw, const std::vector<uint8_t>& h_kk,
                    const std::vector<uint8_t>& h_ksc, const std::vector<int>& h_pos) {
  const int stride = ((n + 255) / 256) * 256;
  const int cap = n + 64;

  DevBuf<uint8_t> d_qq(h_qq.size()), d_kk(h_kk.size()), d_ksc(h_ksc.size());
  DevBuf<uint32_t> d_qsc(h_qsc.size());
  DevBuf<float> d_qw(h_qw.size());
  DevBuf<int> d_pos(h_pos.size());
  d_qq.upload(h_qq);
  d_qsc.upload(h_qsc);
  d_qw.upload(h_qw);
  d_kk.upload(h_kk);
  d_ksc.upload(h_ksc);
  d_pos.upload(h_pos);

  attn::IndexQ q{d_qq.p, d_qsc.p, d_qw.p};
  attn::IndexKeys ik{d_kk.p, d_ksc.p, cap};

  DevBuf<uint16_t> scratch((size_t)batch * stride);
  DevBuf<uint16_t> bmax((size_t)batch * (stride / 8));
  DevBuf<uint32_t> gh((size_t)batch * 2048);
  DevBuf<int> pos_ref((size_t)R * kmax), pos_got((size_t)R * kmax);
  DevBuf<uint16_t> key_ref((size_t)R * kmax), key_got((size_t)R * kmax);

  CUDA_CHECK(cudaMemset(gh.p, 0, gh.n * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(pos_ref.p, 0xAA, pos_ref.n * sizeof(int)));
  CUDA_CHECK(cudaMemset(key_ref.p, 0xAA, key_ref.n * sizeof(uint16_t)));
  setenv("DSGB10_PF_IDX_PRUNE", "0", 1);
  setenv("DSGB10_PF_IDX_NTHRESH", "8192", 1);
  dsk::index_topk_p(q, d_pos.p, R, ratio, ik, n, batch, scratch.p, stride, kmax,
                    pos_ref.p, key_ref.p, nullptr, 0, nullptr, nullptr, 0, gh.p, bmax.p);
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaMemset(gh.p, 0, gh.n * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(pos_got.p, 0x55, pos_got.n * sizeof(int)));
  CUDA_CHECK(cudaMemset(key_got.p, 0x55, key_got.n * sizeof(uint16_t)));
  setenv("DSGB10_PF_IDX_PRUNE", "1", 1);
  setenv("DSGB10_PF_IDX_NTHRESH", "8192", 1);
  dsk::index_topk_p(q, d_pos.p, R, ratio, ik, n, batch, scratch.p, stride, kmax,
                    pos_got.p, key_got.p, nullptr, 0, nullptr, nullptr, 0, gh.p, bmax.p);
  CUDA_CHECK(cudaDeviceSynchronize());

  auto pr = pos_ref.download(), pg = pos_got.download();
  auto kr = key_ref.download(), kg = key_got.download();
  int bad_p = 0, bad_k = 0;
  for (int r = 0; r < R; ++r) {
    bool rp = false, rk = false;
    for (int i = 0; i < kmax; ++i) {
      const size_t idx = (size_t)r * kmax + i;
      if (pr[idx] != pg[idx]) rp = true;
      if (kr[idx] != kg[idx]) rk = true;
    }
    if (rp) {
      if (bad_p < 2) {
        std::printf("  [DIFF %s] row=%d first diffs:\n", name, r);
        int shown = 0;
        for (int i = 0; i < kmax && shown < 5; ++i) {
          const size_t idx = (size_t)r * kmax + i;
          if (pr[idx] != pg[idx] || kr[idx] != kg[idx]) {
            std::printf("    i=%d ref=(%d,0x%04x) got=(%d,0x%04x)\n", i, pr[idx], kr[idx], pg[idx], kg[idx]);
            ++shown;
          }
        }
      }
      ++bad_p;
    }
    if (rk) ++bad_k;
  }
  const bool pass = (bad_p == 0 && bad_k == 0);
  std::printf("%-38s R=%4d N=%6d K=%4d | bad_pos=%d bad_key=%d | %s\n",
              name, R, n, kmax, bad_p, bad_k, pass ? "PASS" : "FAIL");
  return CaseResult{name, R, n, kmax, bad_p, bad_k, pass};
}

void fill_base(int R, int n, int ratio, int cap, uint32_t seed, int mode,
               std::vector<uint8_t>& qq, std::vector<uint32_t>& qsc, std::vector<float>& qw,
               std::vector<uint8_t>& kk, std::vector<uint8_t>& ksc, std::vector<int>& pos) {
  std::mt19937 rng(seed);
  qq.assign((size_t)R * 32 * 64, 0);
  qsc.assign((size_t)R * 32, 0);
  qw.assign((size_t)R * 32, 0.f);
  kk.assign((size_t)cap * 64, 0);
  ksc.assign((size_t)cap * 4, 0);
  pos.resize(R);
  for (int r = 0; r < R; ++r) pos[r] = (n - R + r) * ratio + (ratio - 1);

  std::uniform_int_distribution<int> byte_d(0, 255);
  std::uniform_int_distribution<int> nib_pos(1, 7);
  std::uniform_int_distribution<int> nib_any(0, 15);
  std::uniform_int_distribution<int> sc_norm(120, 130);
  std::uniform_real_distribution<float> w_mix(-2.5f, 2.5f);

  if (mode == 0) {
    // Clustered high-cosine keys (triggers PRUNED mode=0!) with mixed +/- q_w
    for (int i = 0; i < n; ++i) {
      const int sb = i / 256;
      const uint8_t base_nib = (sb & 1) ? 5 : 4;  // strong cluster centroid per SB
      for (int j = 0; j < 64; ++j) {
        const uint8_t lo = (rng() % 8 == 0) ? (uint8_t)nib_any(rng) : base_nib;
        const uint8_t hi = (rng() % 8 == 0) ? (uint8_t)nib_any(rng) : base_nib;
        kk[(size_t)i * 64 + j] = make_byte(lo, hi);
      }
      const uint8_t e = (uint8_t)(125 + (sb % 3));
      for (int g = 0; g < 4; ++g) ksc[(size_t)i * 4 + g] = e;
    }
    for (int r = 0; r < R; ++r) {
      for (int h = 0; h < 32; ++h) {
        for (int j = 0; j < 64; ++j) {
          const uint8_t lo = (rng() % 4 == 0) ? (uint8_t)nib_any(rng) : 4;
          const uint8_t hi = (rng() % 4 == 0) ? (uint8_t)nib_any(rng) : 4;
          qq[((size_t)r * 32 + h) * 64 + j] = make_byte(lo, hi);
        }
        qsc[(size_t)r * 32 + h] = 0x7E7E7E7Eu;
        qw[(size_t)r * 32 + h] = w_mix(rng);
      }
    }
  } else if (mode == 1) {
    // Unclustered random (triggers DIRECT mode=1)
    for (size_t i = 0; i < (size_t)n * 64; ++i) kk[i] = (uint8_t)byte_d(rng);
    for (size_t i = 0; i < (size_t)n * 4; ++i) ksc[i] = (uint8_t)sc_norm(rng);
    for (size_t i = 0; i < qq.size(); ++i) qq[i] = (uint8_t)byte_d(rng);
    for (int r = 0; r < R; ++r) {
      for (int h = 0; h < 32; ++h) {
        qsc[(size_t)r * 32 + h] = 0x7D7E7F7Du;
        qw[(size_t)r * 32 + h] = w_mix(rng);
      }
    }
  } else if (mode == 2) {
    // Adversarial subnormal (eb=0,1,2) & near-overflow (eb=250,251,254,255) + negative q_w (f2bf_rd stress!)
    const uint8_t adv_eb[] = {0, 1, 2, 3, 127, 250, 251, 254, 255};
    for (int i = 0; i < n; ++i) {
      const int sb = i / 256;
      // Leave most SBs clustered at normal scale so mode=PRUNED runs, inject adversarial SBs every 8th SB
      const bool is_adv = (sb % 8 == 3);
      const bool is_ov_cent = (sb % 16 == 7);  // eb=250 all max +6 -> sum overflows FLT_MAX!
      for (int j = 0; j < 64; ++j) {
        kk[(size_t)i * 64 + j] = is_ov_cent ? make_byte(7, 7) :
                                 is_adv ? make_byte((uint8_t)nib_any(rng), (uint8_t)nib_any(rng)) :
                                 make_byte(4, 4);
      }
      uint8_t e = is_ov_cent ? 250 : is_adv ? adv_eb[sb % 9] : 127;
      for (int g = 0; g < 4; ++g) ksc[(size_t)i * 4 + g] = e;
    }
    for (int r = 0; r < R; ++r) {
      for (int h = 0; h < 32; ++h) {
        for (int j = 0; j < 64; ++j) {
          qq[((size_t)r * 32 + h) * 64 + j] = make_byte((uint8_t)(h % 2 ? 7 : 5), (uint8_t)(h % 2 ? 5 : 4));
        }
        uint8_t qe = (r % 16 == 1) ? adv_eb[h % 9] : 127;
        qsc[(size_t)r * 32 + h] = (uint32_t)qe | ((uint32_t)qe << 8) | ((uint32_t)qe << 16) | ((uint32_t)qe << 24);
        // Strongly mixed negative & positive weights including near-exact cancellations
        qw[(size_t)r * 32 + h] = (h % 2 == 0) ? 1.5f : -1.49609375f;
      }
    }
  } else if (mode == 3) {
    // All-tie & near-tie (checks tie-breaking key DESC, pos ASC!)
    for (int i = 0; i < n; ++i) {
      const uint8_t b = (i % 1024 == 512) ? make_byte(6, 6) : make_byte(4, 4);
      for (int j = 0; j < 64; ++j) kk[(size_t)i * 64 + j] = b;
      for (int g = 0; g < 4; ++g) ksc[(size_t)i * 4 + g] = 127;
    }
    for (int r = 0; r < R; ++r) {
      for (int h = 0; h < 32; ++h) {
        for (int j = 0; j < 64; ++j) qq[((size_t)r * 32 + h) * 64 + j] = make_byte(4, 4);
        qsc[(size_t)r * 32 + h] = 0x7F7F7F7Fu;
        qw[(size_t)r * 32 + h] = (h < 16) ? 1.0f : -0.9921875f;
      }
    }
  } else {
    // Cancellation-heavy negative-weight stress specifically hammering lo_bf * w (f2bf_rd!)
    for (int i = 0; i < n; ++i) {
      const int sb = i / 256;
      const uint8_t nib = (sb % 3 == 0) ? 5 : 4;
      for (int j = 0; j < 64; ++j) {
        kk[(size_t)i * 64 + j] = make_byte(
            (rng() % 3 == 0) ? (uint8_t)nib_pos(rng) : nib,
            (rng() % 3 == 0) ? (uint8_t)nib_pos(rng) : nib);
      }
      const uint8_t e = (uint8_t)(126 + (sb % 2));
      for (int g = 0; g < 4; ++g) ksc[(size_t)i * 4 + g] = e;
    }
    for (int r = 0; r < R; ++r) {
      for (int h = 0; h < 32; ++h) {
        for (int j = 0; j < 64; ++j) {
          qq[((size_t)r * 32 + h) * 64 + j] = make_byte((uint8_t)nib_pos(rng), (uint8_t)nib_pos(rng));
        }
        qsc[(size_t)r * 32 + h] = 0x7F7F7F7Fu;
        // Almost all negative weights plus tiny positive anchor so lo_bf rounding direction is decisive!
        qw[(size_t)r * 32 + h] = (h == 0) ? 32.0f : -1.0f;
      }
    }
  }
}

}  // namespace

int main() {
  int fails = 0;
  std::vector<uint8_t> qq, kk, ksc;
  std::vector<uint32_t> qsc;
  std::vector<float> qw;
  std::vector<int> pos;

  struct Spec { const char* name; int R, n, ratio, kmax, batch, mode; uint32_t seed; };
  const Spec specs[] = {
      {"clustered_65k_k2048",    256,  65536, 1, 2048, 256, 0, 101},
      {"clustered_131k_k2048",   256, 131072, 1, 2048, 256, 0, 102},
      {"random_65k_k2048",       256,  65536, 1, 2048, 256, 1, 201},
      {"random_131k_k2048",      256, 131072, 1, 2048, 256, 1, 202},
      {"adv_eb_ovf_65k_k2048",   256,  65536, 1, 2048, 256, 2, 301},
      {"adv_eb_ovf_131k_k2048",  256, 131072, 1, 2048, 256, 2, 302},
      {"all_tie_65k_k2048",      256,  65536, 1, 2048, 256, 3, 401},
      {"all_tie_131k_k2048",     256, 131072, 1, 2048, 256, 3, 402},
      {"neg_w_f2bf_rd_65k",      256,  65536, 1, 2048, 256, 4, 501},
      {"neg_w_f2bf_rd_131k",     256, 131072, 1, 2048, 256, 4, 502},
      {"clustered_65k_r2_k512",  128,  65536, 2,  512, 128, 0, 601},
  };
  for (const auto& s : specs) {
    fill_base(s.R, s.n, s.ratio, s.n + 64, s.seed, s.mode, qq, qsc, qw, kk, ksc, pos);
    CaseResult r = run_case(s.name, s.R, s.n, s.ratio, s.kmax, s.batch, qq, qsc, qw, kk, ksc, pos);
    if (!r.pass) ++fails;
  }
  std::printf("RESULT: %s (fails=%d/%zu)\n", fails == 0 ? "PASS" : "FAIL", fails,
              sizeof(specs) / sizeof(specs[0]));
  return fails == 0 ? 0 : 1;
}
