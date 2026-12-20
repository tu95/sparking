// Phase 4A: 100% Lossless Agentic GPU Hybrid Copy+DSpark PLD v13 & Multi-User Copy Verification Suite.
// Covers:
//   1. pld_mode=12 regression parity (0 bit diffs vs exact CPU reference; greedy-only bailout; 4096 window).
//   2. pld_mode=13 Dual-window 20K lookback: JSON tool schema at offset 120 in pld_prefix matched at P=50,000,
//      16K recent ring lookback at distance 12,000, cross-window consensus, overlap dedup, and boundary OOB guard.
//   3. pld_mode=13 Sampled T=0.7 & T=2.0 PLD: fires for T>0, exact temperature-scaled survival decay
//      max(0.80, 0.94 - 0.12*T), and k_spec_next raw_cap=15 unlock under kGateThresh & kGateRatio.
//   4. pld_mode=13 Depth-0 copy splice + DSpark tail-fill: 6-token tool-call key splice, aligned DSpark tail
//      preservation, incompatible tail clearing, high-confidence DSpark backoff, and single 4-gram <0.70 gate.
//   5. Batch-mode GPU PLD (S=8 & S=16): independent per-session pld_prefix/pld_hist lookup with trap patterns
//      in neighboring slots (zero cross-session leakage), unit_to_slot mapping, scap[k] bounds, total_rows <= 64.
//   6. spec_batch.h copy_fit & DSGB10_COPY_TAILFILL unit assertions (TAILFILL=0 parity, TAILFILL=1 short-copy
//      retention, compatible DSpark tail-fill, exact_solo copy_fit deadlock resolution, shared S=4 layout/verdicts).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "common/check.h"
#include "dspark/dspark.h"
#include "model/batch_cost.h"
#include "model/ops.h"
#include "model/spec.h"
#include "model/spec_batch.h"

namespace {

using namespace model;
using namespace model::ops;
using namespace model::detail;

int g_checks = 0;
int g_fails = 0;

void require(bool ok, const char* msg) {
  ++g_checks;
  if (ok) return;
  ++g_fails;
  std::fprintf(stderr, "FAIL: %s\n", msg);
}

bool float_bit_eq(float a, float b) {
  uint32_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, 4);
  std::memcpy(&ub, &b, 4);
  return ua == ub;
}

bool float_near(float a, float b, float tol = 1e-5f) {
  return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

// =================================================================================================
// Exact CPU reference for legacy pld_mode=12 (bit-identical to original k_spec_pld_ext).
// =================================================================================================
void cpu_pld_v12_ref(const StepIn& in, const SpecState& ss, const int* drafts, const float* surv, int draft_rows,
                     int dynL, int* ctok, float* csurv, int cap, const int* pld_hist, int pld_lo, int pld_mode,
                     float pld_thresh) {
  constexpr int kMask = 8191;
  constexpr int kTrainedK = dspark::kDraftModel;  // 5
  const int dr = (dynL > 0 && draft_rows > kTrainedK && ss.count - 1 < dynL) ? kTrainedK : draft_rows;
  const int base_k = std::min(dr, std::max(0, in.max_drafts));
  for (int i = 0; i < kDecodeRows; ++i) {
    ctok[i] = (i < base_k) ? drafts[i] : 0;
    csurv[i] = (i < base_k) ? surv[i] : 0.f;
  }
  const bool greedy = !(in.samp[0].temperature > 0.f);
  const int P = ss.pos0 + ss.count;
  const bool adaptive = (pld_mode == 7);
  const bool consensus = (pld_mode >= 8 && pld_mode <= 12);
  const bool use_sg = (pld_mode >= 9 && pld_mode <= 12);
  const bool use_ng2 = (pld_mode >= 10 && pld_mode <= 12);
  const bool use_v11 = (pld_mode == 11);
  const bool use_v12 = (pld_mode == 12);
  const int min_ng = (adaptive || consensus) ? 3 : pld_mode;
  const bool can_ext = greedy && pld_mode >= 4 && in.max_drafts > 0 && base_k >= 2 && cap > base_k &&
                       (P + base_k + 1 < in.pos_end);
  if (!can_ext) return;

  auto ins2 = [](unsigned long long& b1, unsigned long long& b2, unsigned long long sc) {
    if (sc == 0ull) return;
    const int sj = (int)(sc & 0xFFFFFFFFu);
    const int j1 = (int)(b1 & 0xFFFFFFFFu);
    const int d1 = sj > j1 ? (sj - j1) : (j1 - sj);
    if (sc > b1) {
      if (b1 > 0ull && d1 >= 2) b2 = b1;
      b1 = sc;
    } else if (sc > b2 && d1 >= 2) {
      b2 = sc;
    }
  };
  auto search_suffix_top2 = [&](int end_k, int req_ng, unsigned long long& out1, unsigned long long& out2) {
    out1 = out2 = 0ull;
    const int max_m = std::min(end_k + 1, 8);
    int pat[8] = {};
    for (int i = 0; i < end_k && i < 8; ++i) pat[i] = ctok[end_k - 1 - i];
    if (end_k < 8) pat[end_k] = pld_hist[P & kMask];
    const int lo = std::max(pld_lo, P - 4096);
    for (int j = lo + req_ng - 1; j < P; ++j) {
      if (pld_hist[j & kMask] != pat[0]) continue;
      if (pld_hist[(j - 1) & kMask] != pat[1]) continue;
      int ng = 2;
      while (ng < max_m && pld_hist[(j - ng) & kMask] == pat[ng]) ++ng;
      if (ng >= req_ng) {
        const unsigned long long sc = ((unsigned long long)ng << 32) | (unsigned int)j;
        ins2(out1, out2, sc);
      }
    }
  };

  int emitted = 0;
  if (csurv[base_k - 1] >= pld_thresh) {
    unsigned long long b1 = 0ull, b2 = 0ull;
    search_suffix_top2(base_k, min_ng, b1, b2);
    if (b1 > 0ull) {
      const int ng1 = (int)(b1 >> 32);
      const int bj1 = (int)(b1 & 0xFFFFFFFFu);
      const int max_lim = std::min(std::min(cap - base_k, P - bj1), in.pos_end - 1 - (P + base_k));
      if (consensus) {
        int avail = 0;
        float decay = 0.96f;
        const int ng2 = (b2 > 0ull) ? (int)(b2 >> 32) : 0;
        const bool valid_pair = (b2 > 0ull) && (ng2 >= std::min(ng1, 4));
        if (valid_pair) {
          const int bj2 = (int)(b2 & 0xFFFFFFFFu);
          const int lim = std::min(max_lim, P - bj2);
          int agree = 0;
          while (agree < lim && pld_hist[(bj1 + 1 + agree) & kMask] == pld_hist[(bj2 + 1 + agree) & kMask]) ++agree;
          if (agree >= 2) {
            avail = agree;
            decay = 0.96f;
          } else if (ng1 >= 6 && ng2 < 5) {
            avail = std::min(5, max_lim);
            decay = 0.92f;
          }
        } else if (ng1 >= 5) {
          avail = std::min((ng1 >= 6) ? 6 : 4, max_lim);
          decay = (ng1 >= 6) ? 0.94f : 0.90f;
        } else if (use_v11 && b2 == 0ull && ng1 == 4 && csurv[base_k - 1] >= 0.45f) {
          avail = std::min(4, max_lim);
          decay = 0.88f;
        }
        if (avail >= 3 || (avail == 2 && csurv[base_k - 1] >= 0.40f)) {
          float p = std::fmax(csurv[base_k - 1], 0.25f);
          for (int q = 0; q < avail; ++q) {
            p *= decay;
            ctok[base_k + q] = pld_hist[(bj1 + 1 + q) & kMask];
            csurv[base_k + q] = p;
          }
          emitted = avail;
        }
      }
    }
    if (use_sg && emitted == 0) {
      int ctx[16];
      const int nh = 16 - base_k;
      for (int i = 0; i < nh; ++i) ctx[i] = pld_hist[(P - (nh - 1) + i) & kMask];
      for (int i = 0; i < base_k; ++i) ctx[nh + i] = ctok[i];
      const int tail0 = ctx[15], tail1 = ctx[14];
      const int lo = std::max(pld_lo, P - 4096);
      unsigned long long o1 = 0ull, o2 = 0ull;
      for (int j = lo + 12; j < P; ++j) {
        if (pld_hist[j & kMask] != tail0) continue;
        const int tlen = (pld_hist[(j - 1) & kMask] == tail1) ? 2 : 1;
        int best_sc = 0;
        for (int c = 1; c <= 9 && (15 - tlen - c - 2) >= 0; ++c) {
          const int a0 = ctx[15 - tlen - c];
          const int a1 = ctx[15 - tlen - c - 1];
          const int a2 = ctx[15 - tlen - c - 2];
          for (int g = 1; g <= 12 && (j - tlen - g - 2) >= lo; ++g) {
            if (pld_hist[(j - tlen - g) & kMask] == a0 && pld_hist[(j - tlen - g - 1) & kMask] == a1 &&
                pld_hist[(j - tlen - g - 2) & kMask] == a2) {
              best_sc = 6 + tlen;
              break;
            }
          }
          if (best_sc > 0) break;
        }
        if (best_sc > 0) ins2(o1, o2, ((unsigned long long)best_sc << 32) | (unsigned int)j);
      }
      if (o1 > 0ull && o2 > 0ull) {
        const int bj1 = (int)(o1 & 0xFFFFFFFFu), bj2 = (int)(o2 & 0xFFFFFFFFu);
        const int lim = std::min(std::min(std::min(cap - base_k, P - bj1), P - bj2), in.pos_end - 1 - (P + base_k));
        int agree = 0;
        while (agree < lim && pld_hist[(bj1 + 1 + agree) & kMask] == pld_hist[(bj2 + 1 + agree) & kMask]) ++agree;
        if (agree >= 3 || (agree == 2 && csurv[base_k - 1] >= 0.45f)) {
          float p = std::fmax(csurv[base_k - 1], 0.25f);
          for (int q = 0; q < agree; ++q) {
            p *= 0.94f;
            ctok[base_k + q] = pld_hist[(bj1 + 1 + q) & kMask];
            csurv[base_k + q] = p;
          }
          emitted = agree;
        }
      }
    }
    if (use_ng2 && emitted == 0) {
      unsigned long long n1 = 0ull, n2 = 0ull;
      search_suffix_top2(base_k, 2, n1, n2);
      if (n1 > 0ull && n2 > 0ull) {
        const int bj1 = (int)(n1 & 0xFFFFFFFFu), bj2 = (int)(n2 & 0xFFFFFFFFu);
        const int lim = std::min(std::min(std::min(cap - base_k, P - bj1), P - bj2), in.pos_end - 1 - (P + base_k));
        int agree = 0;
        while (agree < lim && pld_hist[(bj1 + 1 + agree) & kMask] == pld_hist[(bj2 + 1 + agree) & kMask]) ++agree;
        if (agree >= 3) {
          float p = std::fmax(csurv[base_k - 1], 0.25f);
          for (int q = 0; q < agree; ++q) {
            p *= 0.92f;
            ctok[base_k + q] = pld_hist[(bj1 + 1 + q) & kMask];
            csurv[base_k + q] = p;
          }
          emitted = agree;
        }
      }
    }
    if (use_v12 && emitted == 0 && base_k > kTrainedK && csurv[kTrainedK - 1] >= 0.35f && csurv[base_k - 1] < 0.75f) {
      unsigned long long r1 = 0ull, r2 = 0ull;
      const int ek6 = base_k - 1;
      search_suffix_top2(ek6, 3, r1, r2);
      if (r1 > 0ull && r2 > 0ull) {
        const int ng1 = (int)(r1 >> 32), ng2 = (int)(r2 >> 32);
        if (ng2 >= std::min(ng1, 4)) {
          const int bj1 = (int)(r1 & 0xFFFFFFFFu), bj2 = (int)(r2 & 0xFFFFFFFFu);
          const int lim = std::min(std::min(std::min(cap - ek6, P - bj1), P - bj2), in.pos_end - 1 - (P + ek6));
          int agree = 0;
          while (agree < lim && pld_hist[(bj1 + 1 + agree) & kMask] == pld_hist[(bj2 + 1 + agree) & kMask]) ++agree;
          if (agree >= 4) {
            float p = std::fmax(csurv[ek6 - 1], 0.30f);
            for (int q = 0; q < agree; ++q) {
              p *= 0.96f;
              ctok[ek6 + q] = pld_hist[(bj1 + 1 + q) & kMask];
              csurv[ek6 + q] = p;
            }
            for (int q = ek6 + agree; q < kDecodeRows; ++q) csurv[q] = 0.f;
            emitted = agree;
          }
        }
      }
      if (emitted == 0) {
        unsigned long long k1 = 0ull, k2 = 0ull;
        search_suffix_top2(kTrainedK, 3, k1, k2);
        if (k1 > 0ull && k2 > 0ull) {
          const int ng1 = (int)(k1 >> 32), ng2 = (int)(k2 >> 32);
          if (ng2 >= std::min(ng1, 4)) {
            const int bj1 = (int)(k1 & 0xFFFFFFFFu), bj2 = (int)(k2 & 0xFFFFFFFFu);
            const int lim =
                std::min(std::min(std::min(cap - kTrainedK, P - bj1), P - bj2), in.pos_end - 1 - (P + kTrainedK));
            int agree = 0;
            while (agree < lim && pld_hist[(bj1 + 1 + agree) & kMask] == pld_hist[(bj2 + 1 + agree) & kMask]) ++agree;
            if (agree >= 5) {
              float p = std::fmax(csurv[kTrainedK - 1], 0.30f);
              for (int q = 0; q < agree; ++q) {
                p *= 0.96f;
                ctok[kTrainedK + q] = pld_hist[(bj1 + 1 + q) & kMask];
                csurv[kTrainedK + q] = p;
              }
              for (int q = kTrainedK + agree; q < kDecodeRows; ++q) csurv[q] = 0.f;
              emitted = agree;
            }
          }
        }
      }
    }
  }
}

struct SoloBufs {
  StepIn* in_d = nullptr;
  SpecState* ss_d = nullptr;
  SampleOut* out_d = nullptr;
  int* drafts_d = nullptr;
  float* surv_d = nullptr;
  int* ctok_d = nullptr;
  float* csurv_d = nullptr;
  int* hist_d = nullptr;
  int* lo_d = nullptr;
  int* pref_d = nullptr;
  int* plen_d = nullptr;
  void alloc() {
    CUDA_CHECK(cudaMalloc(&in_d, sizeof(StepIn)));
    CUDA_CHECK(cudaMalloc(&ss_d, sizeof(SpecState)));
    CUDA_CHECK(cudaMalloc(&out_d, kOutSlots * sizeof(SampleOut)));
    CUDA_CHECK(cudaMalloc(&drafts_d, kDecodeRows * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&surv_d, kDecodeRows * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctok_d, kDecodeRows * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&csurv_d, kDecodeRows * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&hist_d, kPldHistCap * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&lo_d, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&pref_d, kPldPrefixCap * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&plen_d, sizeof(int)));
  }
  void free() {
    cudaFree(in_d);
    cudaFree(ss_d);
    cudaFree(out_d);
    cudaFree(drafts_d);
    cudaFree(surv_d);
    cudaFree(ctok_d);
    cudaFree(csurv_d);
    cudaFree(hist_d);
    cudaFree(lo_d);
    cudaFree(pref_d);
    cudaFree(plen_d);
  }
};

void fill_unique_bg(std::vector<int>& v, int base) {
  for (size_t i = 0; i < v.size(); ++i) v[i] = base + (int)(i * 7 + (i >> 3));
}

// =================================================================================================
// Test 1: pld_mode=12 Regression Parity (0 diffs)
// =================================================================================================
void test_pld_v12_parity(SoloBufs& b, cudaStream_t st) {
  std::printf("\n=== Test 1: pld_mode=12 Regression Parity (0 bit diffs) ===\n");
  std::vector<int> h_hist(kPldHistCap);
  std::vector<int> h_pref(kPldPrefixCap);
  int ctok_gpu[kDecodeRows], ctok_ref[kDecodeRows];
  float csurv_gpu[kDecodeRows], csurv_ref[kDecodeRows];

  auto run_cmp = [&](const char* label, const StepIn& h_in, const SpecState& h_ss, const int* drafts,
                     const float* surv, int draft_rows, int cap, int h_lo, int h_plen, int allow_samp = 0) {
    CUDA_CHECK(cudaMemcpyAsync(b.in_d, &h_in, sizeof h_in, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.ss_d, &h_ss, sizeof h_ss, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.drafts_d, drafts, kDecodeRows * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.surv_d, surv, kDecodeRows * sizeof(float), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.hist_d, h_hist.data(), kPldHistCap * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.lo_d, &h_lo, sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.pref_d, h_pref.data(), kPldPrefixCap * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.plen_d, &h_plen, sizeof(int), cudaMemcpyHostToDevice, st));
    test_pld_ext(b.in_d, b.ss_d, b.drafts_d, b.surv_d, draft_rows, 0, b.ctok_d, b.csurv_d, cap, b.hist_d, b.lo_d,
                 b.pref_d, b.plen_d, nullptr, 1, 12, 0.15f, allow_samp, st);
    CUDA_CHECK(cudaMemcpyAsync(ctok_gpu, b.ctok_d, sizeof ctok_gpu, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(csurv_gpu, b.csurv_d, sizeof csurv_gpu, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    cpu_pld_v12_ref(h_in, h_ss, drafts, surv, draft_rows, 0, ctok_ref, csurv_ref, cap, h_hist.data(), h_lo, 12, 0.15f);
    int diffs = 0;
    for (int i = 0; i < kDecodeRows; ++i)
      if (ctok_gpu[i] != ctok_ref[i] || !float_bit_eq(csurv_gpu[i], csurv_ref[i])) ++diffs;
    require(diffs == 0, label);
  };

  // 1a. 2-occurrence suffix consensus match inside 4096 window.
  {
    fill_unique_bg(h_hist, 20000);
    fill_unique_bg(h_pref, 80000);
    const int P = 1000;
    const int pat[10] = {10, 11, 12, 13, 14, 15, 21, 22, 23, 24};
    for (int i = 0; i < 10; ++i) h_hist[(200 + i) & 8191] = pat[i];
    for (int i = 0; i < 10; ++i) h_hist[(600 + i) & 8191] = pat[i];
    h_hist[P & 8191] = pat[0];
    int drafts[kDecodeRows] = {11, 12, 13, 14, 15};
    float surv[kDecodeRows] = {0.95f, 0.90f, 0.85f, 0.80f, 0.70f};
    StepIn in{};
    in.max_drafts = 5;
    in.pos_end = 10000;
    in.samp[0].temperature = 0.f;
    SpecState ss{};
    ss.pos0 = P - 1;
    ss.count = 1;
    ss.bonus = pat[0];
    run_cmp("v12 consensus 2-occ 0-ULP parity", in, ss, drafts, surv, 5, 15, 0, 500);
    require(ctok_gpu[5] == 21 && ctok_gpu[8] == 24, "v12 consensus actually extended tokens [5..8]");

    // 1b. Sampled T=0.7 with v12 & allow_samp=0 must bail out cleanly.
    in.samp[0].temperature = 0.7f;
    run_cmp("v12 sampled T=0.7 bailout parity", in, ss, drafts, surv, 5, 15, 0, 500, 0);
    require(csurv_gpu[5] == 0.f, "v12 sampled bailout leaves csurv[5] == 0");
  }

  // 1c. 1-gap skip-gram consensus parity.
  {
    fill_unique_bg(h_hist, 25000);
    const int P = 1200;
    // Anchor 3-gram [301, 302, 303], 2-token gap, then tail [310, 311], followed by [320, 321, 322, 323].
    const int occ1[11] = {301, 302, 303, 901, 902, 310, 311, 320, 321, 322, 323};
    const int occ2[11] = {301, 302, 303, 951, 952, 310, 311, 320, 321, 322, 323};
    for (int i = 0; i < 11; ++i) h_hist[(300 + i) & 8191] = occ1[i];
    for (int i = 0; i < 11; ++i) h_hist[(700 + i) & 8191] = occ2[i];
    // Put anchor [301, 302, 303] in recent history before P, different gap, tail [310, 311] in drafts[3..4].
    h_hist[(P - 3) & 8191] = 301;
    h_hist[(P - 2) & 8191] = 302;
    h_hist[(P - 1) & 8191] = 303;
    h_hist[P & 8191] = 970;
    int drafts[kDecodeRows] = {971, 972, 973, 310, 311};
    float surv[kDecodeRows] = {0.9f, 0.85f, 0.8f, 0.75f, 0.60f};
    StepIn in{};
    in.max_drafts = 5;
    in.pos_end = 10000;
    SpecState ss{};
    ss.pos0 = P - 1;
    ss.count = 1;
    ss.bonus = 970;
    run_cmp("v12 skip-gram consensus 0-ULP parity", in, ss, drafts, surv, 5, 15, 0, 0);
    require(ctok_gpu[5] == 320 && ctok_gpu[8] == 323, "v12 skip-gram actually extended tokens [5..8]");
  }

  // 1d. v12 trim-back at ek6 (draft_rows=7, csurv[6] < 0.75).
  {
    fill_unique_bg(h_hist, 30000);
    const int P = 1500;
    const int seq[12] = {400, 401, 402, 403, 404, 405, 406, 410, 411, 412, 413, 414};
    for (int i = 0; i < 12; ++i) h_hist[(400 + i) & 8191] = seq[i];
    for (int i = 0; i < 12; ++i) h_hist[(900 + i) & 8191] = seq[i];
    h_hist[P & 8191] = 400;
    // Drafts[0..5] match seq[1..6], draft[6] = 9999 diverges!
    int drafts[kDecodeRows] = {401, 402, 403, 404, 405, 406, 9999};
    float surv[kDecodeRows] = {0.95f, 0.90f, 0.85f, 0.80f, 0.75f, 0.70f, 0.50f};
    StepIn in{};
    in.max_drafts = 7;
    in.pos_end = 10000;
    SpecState ss{};
    ss.pos0 = P - 1;
    ss.count = 1;
    ss.bonus = 400;
    run_cmp("v12 trim-back ek6 0-ULP parity", in, ss, drafts, surv, 7, 15, 0, 0);
    require(ctok_gpu[6] == 410 && ctok_gpu[10] == 414, "v12 trim-back replaced draft[6] and extended to [10]");
  }

  // 1e. Pattern ONLY in pld_prefix at P=50,000 must NOT fire in pld_mode=12.
  {
    fill_unique_bg(h_hist, 35000);
    fill_unique_bg(h_pref, 40000);
    const int schema[12] = {501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512};
    for (int i = 0; i < 12; ++i) h_pref[120 + i] = schema[i];
    const int P = 50000;
    h_hist[P & 8191] = schema[0];
    int drafts[kDecodeRows] = {502, 503, 504, 505, 506};
    float surv[kDecodeRows] = {0.9f, 0.85f, 0.8f, 0.75f, 0.7f};
    StepIn in{};
    in.max_drafts = 5;
    in.pos_end = 60000;
    SpecState ss{};
    ss.pos0 = P - 1;
    ss.count = 1;
    ss.bonus = schema[0];
    run_cmp("v12 ignores pld_prefix at P=50,000", in, ss, drafts, surv, 5, 15, P - 4096, 4096);
    require(csurv_gpu[5] == 0.f, "v12 must not read pld_prefix");
  }

  // 1f. k_pld_record v12 clamps lo to P - 4096 and wraps mod 8192.
  {
    StepIn in{};
    in.spec = kSpecVerify;
    in.tokens[0] = 777;
    in.tokens[1] = 778;
    SpecState ss{};
    ss.pos0 = 10000;
    ss.count = 2;
    ss.bonus = 779;
    int h_lo = 0;
    CUDA_CHECK(cudaMemcpyAsync(b.in_d, &in, sizeof in, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.ss_d, &ss, sizeof ss, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.lo_d, &h_lo, sizeof h_lo, cudaMemcpyHostToDevice, st));
    test_pld_record(b.in_d, b.ss_d, b.hist_d, b.lo_d, nullptr, 1, 12, st);
    CUDA_CHECK(cudaMemcpyAsync(h_hist.data(), b.hist_d, 8192 * sizeof(int), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(&h_lo, b.lo_d, sizeof h_lo, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    require(h_lo == 10002 - 4096 && h_hist[10000 & 8191] == 777 && h_hist[10001 & 8191] == 778 &&
                h_hist[10002 & 8191] == 779,
            "k_pld_record v12 wraps mod 8192 and clamps lo to P - 4096");
  }
  std::printf("  Test 1 (pld_mode=12 parity) complete.\n");
}

// =================================================================================================
// Test 2: pld_mode=13 Dual-Window 20K Lookback (4K pld_prefix + 16K pld_hist)
// =================================================================================================
void test_pld_v13_dual_window(SoloBufs& b, cudaStream_t st) {
  std::printf("\n=== Test 2: pld_mode=13 Dual-Window 20K Lookback (P=50,000 -> offset 120) ===\n");
  std::vector<int> h_hist(kPldHistCap);
  std::vector<int> h_pref(kPldPrefixCap);
  int ctok[kDecodeRows];
  float csurv[kDecodeRows];

  auto run_v13 = [&](const StepIn& h_in, const SpecState& h_ss, const int* drafts, const float* surv, int draft_rows,
                     int cap, int h_lo, int h_plen, int allow_samp = 1) {
    CUDA_CHECK(cudaMemcpyAsync(b.in_d, &h_in, sizeof h_in, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.ss_d, &h_ss, sizeof h_ss, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.drafts_d, drafts, kDecodeRows * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.surv_d, surv, kDecodeRows * sizeof(float), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.hist_d, h_hist.data(), kPldHistCap * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.lo_d, &h_lo, sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.pref_d, h_pref.data(), kPldPrefixCap * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.plen_d, &h_plen, sizeof(int), cudaMemcpyHostToDevice, st));
    test_pld_ext(b.in_d, b.ss_d, b.drafts_d, b.surv_d, draft_rows, 0, b.ctok_d, b.csurv_d, cap, b.hist_d, b.lo_d,
                 b.pref_d, b.plen_d, nullptr, 1, 13, 0.15f, allow_samp, st);
    CUDA_CHECK(cudaMemcpyAsync(ctok, b.ctok_d, sizeof ctok, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(csurv, b.csurv_d, sizeof csurv, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
  };

  // Synthetic JSON tool schema at offset 120 in pld_prefix (length 24 tokens).
  const int schema[24] = {1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 1012,
                          1013, 1014, 1015, 1016, 1017, 1018, 1019, 1020, 1021, 1022, 1023, 1024};

  // 2a. Post-base_k extension from pld_prefix[120..] at P = 50,000 (completely beyond 4096 & 16384 windows!).
  {
    fill_unique_bg(h_hist, 50000);
    fill_unique_bg(h_pref, 90000);
    for (int i = 0; i < 24; ++i) h_pref[120 + i] = schema[i];
    const int P = 50000;
    // Committed history ends at schema[0] only (so depth-0 doesn't match), while DSpark drafts match schema[1..5]!
    h_hist[P & kPldHistMask13] = schema[0];
    int drafts[kDecodeRows] = {schema[1], schema[2], schema[3], schema[4], schema[5]};
    float surv[kDecodeRows] = {0.95f, 0.90f, 0.85f, 0.80f, 0.70f};
    StepIn in{};
    in.max_drafts = 5;
    in.pos_end = 60000;
    in.thresh = 0.15f;
    SpecState ss{};
    ss.pos0 = P - 1;
    ss.count = 1;
    ss.bonus = schema[0];
    run_v13(in, ss, drafts, surv, 5, 15, P - kPldHistMask13, kPldPrefixCap);
    bool ok = true;
    for (int q = 0; q < 8; ++q) ok = ok && (ctok[5 + q] == schema[6 + q]) && (csurv[5 + q] > 0.25f);
    require(ok, "v13 post-base_k matches JSON tool schema at pld_prefix[120] when P=50,000");

    // Verify k_spec_next accepts extended tokens.
    SampleOut h_out{};
    CUDA_CHECK(cudaMemsetAsync(b.out_d, 0, kOutSlots * sizeof(SampleOut), st));
    test_pld_next(b.in_d, b.ss_d, b.ctok_d, b.csurv_d, b.out_d, 15, -1.f, 5, 0, 1, 1, st);
    CUDA_CHECK(cudaMemcpyAsync(&h_out, b.out_d, sizeof h_out, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    require(h_out.next_rows >= 14 && h_out.next_rows <= 16 && h_out.next_tok[0] == schema[0] &&
                h_out.next_tok[6] == schema[6] && h_out.next_tok[13] == schema[13] &&
                h_out.next_tok[h_out.next_rows - 1] == schema[h_out.next_rows - 1],
            "v13 k_spec_next publishes extended drafts from pld_prefix at P=50,000");
  }

  // 2b. Depth-0 lookup directly into pld_prefix[120..] at P = 50,000!
  {
    fill_unique_bg(h_hist, 55000);
    fill_unique_bg(h_pref, 95000);
    for (int i = 0; i < 24; ++i) h_pref[120 + i] = schema[i];
    const int P = 50000;
    // Last 6 committed tokens [P-5..P] match schema[0..5] in pld_prefix[120..125].
    for (int i = 0; i < 6; ++i) h_hist[(P - 5 + i) & kPldHistMask13] = schema[i];
    int drafts[kDecodeRows] = {7701, 7702, 7703, 7704, 7705};
    float surv[kDecodeRows] = {0.55f, 0.45f, 0.35f, 0.25f, 0.20f};
    StepIn in{};
    in.max_drafts = 5;
    in.pos_end = 60000;
    SpecState ss{};
    ss.pos0 = P - 1;
    ss.count = 1;
    ss.bonus = schema[5];
    run_v13(in, ss, drafts, surv, 5, 15, P - kPldHistMask13, kPldPrefixCap);
    bool ok = true;
    for (int j = 0; j < 15; ++j) ok = ok && (ctok[j] == schema[6 + j]) && (csurv[j] > 0.30f);
    require(ok, "v13 depth-0 matches 6-gram in pld_prefix[120..125] at P=50,000 and extends to 15 drafts");
  }

  // 2c. 16K recent ring lookback at distance 12,000 (beyond v12's 4096, inside v13's 16383).
  {
    fill_unique_bg(h_hist, 60000);
    fill_unique_bg(h_pref, 100000);
    const int P = 30000;
    const int pos_old = P - 12000;  // 18000 (outside 4096, inside 16383!)
    for (int i = 0; i < 14; ++i) h_hist[(pos_old + i) & kPldHistMask13] = schema[i];
    h_hist[P & kPldHistMask13] = schema[0];
    int drafts[kDecodeRows] = {schema[1], schema[2], schema[3], schema[4], schema[5]};
    float surv[kDecodeRows] = {0.9f, 0.85f, 0.8f, 0.75f, 0.7f};
    StepIn in{};
    in.max_drafts = 5;
    in.pos_end = 60000;
    SpecState ss{};
    ss.pos0 = P - 1;
    ss.count = 1;
    ss.bonus = schema[0];
    run_v13(in, ss, drafts, surv, 5, 15, P - kPldHistMask13, kPldPrefixCap);
    require(ctok[5] == schema[6] && ctok[12] == schema[13] && csurv[12] > 0.25f,
            "v13 16K ring matches pattern at distance 12,000 (beyond v12 4K window)");
  }

  // 2d. Cross-window 2-occurrence consensus (hit 1 in pld_prefix[200], hit 2 in pld_hist[P - 10,000]).
  {
    fill_unique_bg(h_hist, 65000);
    fill_unique_bg(h_pref, 105000);
    const int P = 45000;
    const int cross_seq[14] = {2001, 2002, 2003, 2004, 2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108, 2109, 2110};
    for (int i = 0; i < 14; ++i) h_pref[200 + i] = cross_seq[i];
    for (int i = 0; i < 14; ++i) h_hist[(P - 10000 + i) & kPldHistMask13] = cross_seq[i];
    // Last 4 committed tokens match cross_seq[0..3] (only 4-gram, but 2 agreeing hits across windows!).
    for (int i = 0; i < 4; ++i) h_hist[(P - 3 + i) & kPldHistMask13] = cross_seq[i];
    int drafts[kDecodeRows] = {8801, 8802, 8803, 8804, 8805};
    // DSpark csurv[0] = 0.78 >= 0.70 (so single 4-gram would NOT fire; ONLY cross-window consensus fires!).
    float surv[kDecodeRows] = {0.78f, 0.70f, 0.60f, 0.50f, 0.40f};
    StepIn in{};
    in.max_drafts = 5;
    in.pos_end = 60000;
    SpecState ss{};
    ss.pos0 = P - 1;
    ss.count = 1;
    ss.bonus = cross_seq[3];
    run_v13(in, ss, drafts, surv, 5, 15, P - kPldHistMask13, kPldPrefixCap);
    bool ok = true;
    for (int j = 0; j < 10; ++j) ok = ok && (ctok[j] == cross_seq[4 + j]);
    require(ok && float_near(csurv[0], 0.84f) && float_near(csurv[1], 0.84f * 0.96f),
            "v13 cross-window 2-occ consensus (pld_prefix + pld_hist) fires with 0.96 decay");
  }

  // 2e. No false duplicate when lo == 0 and P < 4096 (prefix and hist overlap!).
  {
    fill_unique_bg(h_hist, 70000);
    for (int i = 0; i < kPldPrefixCap; ++i) h_pref[i] = h_hist[i];
    const int P = 600;
    const int uniq4[10] = {3101, 3102, 3103, 3104, 3201, 3202, 3203, 3204, 3205, 3206};
    for (int i = 0; i < 10; ++i) h_hist[50 + i] = h_pref[50 + i] = uniq4[i];
    for (int i = 0; i < 4; ++i) h_hist[P - 3 + i] = h_pref[P - 3 + i] = uniq4[i];
    int drafts[kDecodeRows] = {8901, 8902, 8903, 8904, 8905};
    // DSpark csurv[0] = 0.78 >= 0.70 -> single 4-gram must NOT trigger; if overlap caused fake 2-occ it WOULD!
    float surv[kDecodeRows] = {0.78f, 0.70f, 0.60f, 0.50f, 0.40f};
    StepIn in{};
    in.max_drafts = 5;
    in.pos_end = 10000;
    SpecState ss{};
    ss.pos0 = P - 1;
    ss.count = 1;
    ss.bonus = uniq4[3];
    run_v13(in, ss, drafts, surv, 5, 15, 0, P);
    require(ctok[0] == 8901 && csurv[5] == 0.f, "v13 does not double-count overlapping [0..plen) when lo==0");
  }

  // 2f. Prefix end boundary OOB guard (6-gram ending at plen - 1 = 4095 when !contiguous).
  {
    fill_unique_bg(h_hist, 75000);
    fill_unique_bg(h_pref, 110000);
    const int P = 50000;
    for (int i = 0; i < 6; ++i) h_pref[4090 + i] = schema[i];
    for (int i = 0; i < 6; ++i) h_hist[(P - 5 + i) & kPldHistMask13] = schema[i];
    int drafts[kDecodeRows] = {9101, 9102, 9103, 9104, 9105};
    float surv[kDecodeRows] = {0.50f, 0.45f, 0.40f, 0.35f, 0.30f};
    StepIn in{};
    in.max_drafts = 5;
    in.pos_end = 60000;
    SpecState ss{};
    ss.pos0 = P - 1;
    ss.count = 1;
    ss.bonus = schema[5];
    run_v13(in, ss, drafts, surv, 5, 15, P - kPldHistMask13, kPldPrefixCap);
    require(ctok[0] == 9101 && csurv[5] == 0.f, "v13 prefix boundary at plen-1 produces 0 OOB tokens");
  }
  std::printf("  Test 2 (Dual-Window 20K lookback) complete.\n");
}

// =================================================================================================
// Test 3: pld_mode=13 Sampled (T = 0.7 & T = 2.0) PLD & Temperature-Scaled Decay
// =================================================================================================
void test_pld_v13_sampled(SoloBufs& b, cudaStream_t st) {
  std::printf("\n=== Test 3: pld_mode=13 Sampled T=0.7 & T=2.0 PLD ===\n");
  std::vector<int> h_hist(kPldHistCap);
  std::vector<int> h_pref(kPldPrefixCap);
  fill_unique_bg(h_hist, 40000);
  fill_unique_bg(h_pref, 80000);

  const int P = 2000;
  const int pat[14] = {601, 602, 603, 604, 605, 606, 611, 612, 613, 614, 615, 616, 617, 618};
  for (int i = 0; i < 14; ++i) h_hist[(300 + i) & kPldHistMask13] = pat[i];
  for (int i = 0; i < 14; ++i) h_hist[(900 + i) & kPldHistMask13] = pat[i];
  h_hist[P & kPldHistMask13] = pat[0];

  int drafts[kDecodeRows] = {602, 603, 604, 605, 606};
  float surv[kDecodeRows] = {0.95f, 0.90f, 0.85f, 0.80f, 0.70f};
  int ctok_g[kDecodeRows], ctok_t07[kDecodeRows], ctok_t20[kDecodeRows];
  float csurv_g[kDecodeRows], csurv_t07[kDecodeRows], csurv_t20[kDecodeRows];

  auto run_temp = [&](float temp, int* out_tok, float* out_surv) {
    StepIn in{};
    in.max_drafts = 5;
    in.pos_end = 10000;
    in.thresh = 0.15f;
    in.samp[0].temperature = temp;
    SpecState ss{};
    ss.pos0 = P - 1;
    ss.count = 1;
    ss.bonus = pat[0];
    int h_lo = 0, h_plen = 0;
    CUDA_CHECK(cudaMemcpyAsync(b.in_d, &in, sizeof in, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.ss_d, &ss, sizeof ss, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.drafts_d, drafts, kDecodeRows * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.surv_d, surv, kDecodeRows * sizeof(float), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.hist_d, h_hist.data(), kPldHistCap * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.lo_d, &h_lo, sizeof h_lo, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.pref_d, h_pref.data(), kPldPrefixCap * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.plen_d, &h_plen, sizeof h_plen, cudaMemcpyHostToDevice, st));
    test_pld_ext(b.in_d, b.ss_d, b.drafts_d, b.surv_d, 5, 0, b.ctok_d, b.csurv_d, 15, b.hist_d, b.lo_d, b.pref_d,
                 b.plen_d, nullptr, 1, 13, 0.15f, 1, st);
    CUDA_CHECK(cudaMemcpyAsync(out_tok, b.ctok_d, kDecodeRows * sizeof(int), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(out_surv, b.csurv_d, kDecodeRows * sizeof(float), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
  };

  run_temp(0.0f, ctok_g, csurv_g);
  run_temp(0.7f, ctok_t07, csurv_t07);
  run_temp(2.0f, ctok_t20, csurv_t20);

  const float exp_decay_07 = std::fmax(0.80f, 0.94f - 0.12f * 0.7f);  // 0.856f
  const float exp_decay_20 = std::fmax(0.80f, 0.94f - 0.12f * 2.0f);  // 0.800f
  bool tok_ok = true;
  for (int q = 0; q < 8; ++q) tok_ok = tok_ok && (ctok_t07[5 + q] == pat[6 + q]) && (ctok_t20[5 + q] == pat[6 + q]);
  require(tok_ok, "v13 sampled T=0.7 and T=2.0 extend all 8 consensus tokens");
  require(float_near(csurv_g[5], 0.70f * 0.96f) && float_near(csurv_t07[5], 0.70f * exp_decay_07) &&
              float_near(csurv_t07[6], 0.70f * exp_decay_07 * exp_decay_07) &&
              float_near(csurv_t20[5], 0.70f * exp_decay_20),
          "v13 sampled decay matches exact max(0.80, 0.94 - 0.12*T) formula");
  require(csurv_g[12] > csurv_t07[12] && csurv_t07[12] > csurv_t20[12] && csurv_t20[12] > 0.f,
          "v13 survival monotonically decreases with higher temperature");

  // Verify k_spec_next unlocks raw_cap=15 for T=0.7 when allow_samp=1, and caps at 5 when allow_samp=0.
  {
    StepIn in{};
    in.max_drafts = 5;
    in.pos_end = 10000;
    in.thresh = 0.15f;
    in.gate = kGateThresh;
    in.samp[0].temperature = 0.7f;
    SpecState ss{};
    ss.pos0 = P - 1;
    ss.count = 1;
    ss.bonus = pat[0];
    CUDA_CHECK(cudaMemcpyAsync(b.in_d, &in, sizeof in, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.ss_d, &ss, sizeof ss, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.ctok_d, ctok_t07, sizeof ctok_t07, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.csurv_d, csurv_t07, sizeof csurv_t07, cudaMemcpyHostToDevice, st));
    SampleOut out_on{}, out_off{};
    CUDA_CHECK(cudaMemsetAsync(b.out_d, 0, kOutSlots * sizeof(SampleOut), st));
    test_pld_next(b.in_d, b.ss_d, b.ctok_d, b.csurv_d, b.out_d, 15, -1.f, 5, 0, 1, 1, st);
    CUDA_CHECK(cudaMemcpyAsync(&out_on, b.out_d, sizeof out_on, cudaMemcpyDeviceToHost, st));
    test_pld_next(b.in_d, b.ss_d, b.ctok_d, b.csurv_d, b.out_d, 15, -1.f, 5, 0, 0, 0, st);
    CUDA_CHECK(cudaMemcpyAsync(&out_off, b.out_d, sizeof out_off, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    require(out_on.next_rows == 14 && out_off.next_rows == 6,
            "k_spec_next unlocks R=14 for T=0.7 with allow_samp=1 and stays R=6 with allow_samp=0");

    // Also check kGateRatio with base_k=5 and 13 drafts (verifies k==base_max extension fix!).
    in.gate = kGateRatio;
    for (int n = 0; n <= kDrafts; ++n) in.step_ms[n] = 20.0f + 2.0f * (float)n;
    CUDA_CHECK(cudaMemcpyAsync(b.in_d, &in, sizeof in, cudaMemcpyHostToDevice, st));
    test_pld_next(b.in_d, b.ss_d, b.ctok_d, b.csurv_d, b.out_d, 15, 0.15f, 5, 0, 1, 1, st);
    CUDA_CHECK(cudaMemcpyAsync(&out_on, b.out_d, sizeof out_on, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    require(out_on.next_rows == 14, "k_spec_next kGateRatio extends past kDrafts=7 to 13 drafts in v13");
  }
  std::printf("  Test 3 (Sampled T=0.7 & T=2.0 PLD) complete.\n");
}

// =================================================================================================
// Test 4: pld_mode=13 Depth-0 Copy Splice + DSpark Tail-Fill
// =================================================================================================
void test_pld_v13_depth0_tailfill(SoloBufs& b, cudaStream_t st) {
  std::printf("\n=== Test 4: pld_mode=13 Depth-0 Copy Splice + DSpark Tail-Fill ===\n");
  std::vector<int> h_hist(kPldHistCap);
  std::vector<int> h_pref(kPldPrefixCap);
  int ctok[kDecodeRows];
  float csurv[kDecodeRows];

  auto run_d0 = [&](const int* drafts, const float* surv, int P, int h_lo, int h_plen, int cap = 15) {
    StepIn in{};
    in.max_drafts = 5;
    in.pos_end = 60000;
    in.samp[0].temperature = 0.f;
    SpecState ss{};
    ss.pos0 = P - 1;
    ss.count = 1;
    ss.bonus = h_hist[P & kPldHistMask13];
    CUDA_CHECK(cudaMemcpyAsync(b.in_d, &in, sizeof in, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.ss_d, &ss, sizeof ss, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.drafts_d, drafts, kDecodeRows * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.surv_d, surv, kDecodeRows * sizeof(float), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.hist_d, h_hist.data(), kPldHistCap * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.lo_d, &h_lo, sizeof h_lo, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.pref_d, h_pref.data(), kPldPrefixCap * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b.plen_d, &h_plen, sizeof h_plen, cudaMemcpyHostToDevice, st));
    test_pld_ext(b.in_d, b.ss_d, b.drafts_d, b.surv_d, 5, 0, b.ctok_d, b.csurv_d, cap, b.hist_d, b.lo_d, b.pref_d,
                 b.plen_d, nullptr, 1, 13, 0.15f, 1, st);
    CUDA_CHECK(cudaMemcpyAsync(ctok, b.ctok_d, sizeof ctok, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(csurv, b.csurv_d, sizeof csurv, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
  };

  // 4a. 6-token tool-call key match splices at depth 0 (replacing weaker DSpark) and extends to 8 tokens.
  {
    fill_unique_bg(h_hist, 41000);
    fill_unique_bg(h_pref, 81000);
    const int P = 40000;
    const int key6[6] = {701, 702, 703, 704, 705, 706};
    const int val8[8] = {711, 712, 713, 714, 715, 716, 717, 718};
    // Place key6 + val8 at end of pld_prefix (plen = 214) so continuation is exactly 8 tokens.
    for (int i = 0; i < 6; ++i) h_pref[200 + i] = key6[i];
    for (int i = 0; i < 8; ++i) h_pref[206 + i] = val8[i];
    for (int i = 0; i < 6; ++i) h_hist[(P - 5 + i) & kPldHistMask13] = key6[i];
    int drafts[kDecodeRows] = {9001, 9002, 9003, 9004, 9005};
    float surv[kDecodeRows] = {0.60f, 0.50f, 0.40f, 0.30f, 0.20f};
    run_d0(drafts, surv, P, P - kPldHistMask13, 214);
    bool ok = true;
    for (int j = 0; j < 8; ++j) ok = ok && (ctok[j] == val8[j]) && float_near(csurv[j], 0.90f * std::pow(0.94f, j));
    require(ok && csurv[8] == 0.f, "Depth-0 6-gram splices 8 copy tokens from depth 0 with exact decay");
  }

  // 4b. Tail-Fill: copy ends at m=3 < base_k=5 AND c[2] == drafts[2] -> keeps DSpark tail [3..4]!
  {
    fill_unique_bg(h_hist, 42000);
    fill_unique_bg(h_pref, 82000);
    const int P = 40000;
    const int key6[6] = {721, 722, 723, 724, 725, 726};
    const int val3[3] = {731, 732, 9003};  // val3[2] == drafts[2] == 9003!
    // Place at plen - 9 so exact continuation length is 3 tokens.
    for (int i = 0; i < 6; ++i) h_pref[100 + i] = key6[i];
    for (int i = 0; i < 3; ++i) h_pref[106 + i] = val3[i];
    for (int i = 0; i < 6; ++i) h_hist[(P - 5 + i) & kPldHistMask13] = key6[i];
    int drafts[kDecodeRows] = {9001, 9002, 9003, 9004, 9005};
    float surv[kDecodeRows] = {0.55f, 0.50f, 0.45f, 0.40f, 0.35f};
    run_d0(drafts, surv, P, P - kPldHistMask13, 109);
    require(ctok[0] == 731 && ctok[1] == 732 && ctok[2] == 9003 && ctok[3] == 9004 && ctok[4] == 9005 &&
                float_near(csurv[0], 0.90f) && float_near(csurv[3], 0.40f) && float_near(csurv[4], 0.35f),
            "Depth-0 aligned short copy (m=3) splices [0..2] and tail-fills DSpark [3..4]");
  }

  // 4c. Incompatible short copy (m=3, c[2] != drafts[2]) clears incompatible DSpark tail [3..4].
  {
    fill_unique_bg(h_hist, 43000);
    fill_unique_bg(h_pref, 83000);
    const int P = 40000;
    const int key6[6] = {741, 742, 743, 744, 745, 746};
    const int val3[3] = {751, 752, 753};  // val3[2] != drafts[2]
    for (int i = 0; i < 6; ++i) h_pref[100 + i] = key6[i];
    for (int i = 0; i < 3; ++i) h_pref[106 + i] = val3[i];
    for (int i = 0; i < 6; ++i) h_hist[(P - 5 + i) & kPldHistMask13] = key6[i];
    int drafts[kDecodeRows] = {9001, 9002, 9003, 9004, 9005};
    float surv[kDecodeRows] = {0.55f, 0.50f, 0.45f, 0.40f, 0.35f};
    run_d0(drafts, surv, P, P - kPldHistMask13, 109);
    require(ctok[0] == 751 && ctok[1] == 752 && ctok[2] == 753 && csurv[3] == 0.f && csurv[4] == 0.f,
            "Depth-0 incompatible short copy clears unaligned DSpark tail [3..4]");
  }

  // 4d. Backoff when DSpark confidence is higher (DSpark surv[0]=0.95 > copy base_conf=0.82 for 5-gram).
  {
    fill_unique_bg(h_hist, 44000);
    fill_unique_bg(h_pref, 84000);
    const int P = 40000;
    const int key5[5] = {761, 762, 763, 764, 765};
    for (int i = 0; i < 5; ++i) h_pref[100 + i] = key5[i];
    for (int i = 0; i < 6; ++i) h_pref[105 + i] = 770 + i;
    for (int i = 0; i < 5; ++i) h_hist[(P - 4 + i) & kPldHistMask13] = key5[i];
    int drafts[kDecodeRows] = {9201, 9202, 9203, 9204, 9205};
    float surv[kDecodeRows] = {0.95f, 0.90f, 0.85f, 0.80f, 0.75f};
    run_d0(drafts, surv, P, P - kPldHistMask13, 120);
    require(ctok[0] == 9201 && ctok[4] == 9205 && float_bit_eq(csurv[0], 0.95f) && csurv[5] == 0.f,
            "Depth-0 backs off when DSpark confidence (0.95) exceeds copy base_conf (0.82)");
  }

  // 4e. Single 4-gram triggers ONLY when DSpark csurv[0] < 0.70.
  {
    fill_unique_bg(h_hist, 45000);
    fill_unique_bg(h_pref, 85000);
    const int P = 40000;
    const int key4[4] = {781, 782, 783, 784};
    for (int i = 0; i < 4; ++i) h_pref[100 + i] = key4[i];
    for (int i = 0; i < 5; ++i) h_pref[104 + i] = 790 + i;
    for (int i = 0; i < 4; ++i) h_hist[(P - 3 + i) & kPldHistMask13] = key4[i];
    int drafts[kDecodeRows] = {9301, 9302, 9303, 9304, 9305};
    float surv_hi[kDecodeRows] = {0.72f, 0.65f, 0.55f, 0.45f, 0.35f};
    float surv_lo[kDecodeRows] = {0.50f, 0.45f, 0.40f, 0.35f, 0.30f};
    run_d0(drafts, surv_hi, P, P - kPldHistMask13, 120);
    require(ctok[0] == 9301, "Depth-0 single 4-gram does NOT trigger when DSpark csurv[0] >= 0.70");
    run_d0(drafts, surv_lo, P, P - kPldHistMask13, 120);
    require(ctok[0] == 790 && ctok[4] == 794 && float_near(csurv[0], 0.76f),
            "Depth-0 single 4-gram triggers when DSpark csurv[0] < 0.70");
  }
  std::printf("  Test 4 (Depth-0 Copy Splice + DSpark Tail-Fill) complete.\n");
}

// =================================================================================================
// Test 5: Batch-Mode GPU PLD (S = 8 & S = 16, Strict Session Isolation + total_rows <= 64)
// =================================================================================================
void test_pld_batch_isolation_and_budget(cudaStream_t st) {
  std::printf("\n=== Test 5: Batch-Mode GPU PLD (S=8 & S=16, Isolation + R<=64) ===\n");
  constexpr int kSlots = kMaxSlots;  // 16

  StepIn* in_d = nullptr;
  SpecState* ss_d = nullptr;
  SampleOut* out_d = nullptr;
  int* row0_d = nullptr;
  int* tok0_d = nullptr;
  float* surv0_d = nullptr;
  int* btok_d = nullptr;
  float* bsurv_d = nullptr;
  int* hist_d = nullptr;
  int* lo_d = nullptr;
  int* pref_d = nullptr;
  int* plen_d = nullptr;
  int* u2s_d = nullptr;

  CUDA_CHECK(cudaMalloc(&in_d, sizeof(StepIn)));
  CUDA_CHECK(cudaMalloc(&ss_d, kMaxSess * sizeof(SpecState)));
  CUDA_CHECK(cudaMalloc(&out_d, kOutSlots * sizeof(SampleOut)));
  CUDA_CHECK(cudaMalloc(&row0_d, kMaxSess * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&tok0_d, kMaxSess * 8 * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&surv0_d, kMaxSess * 16 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&btok_d, kMaxSess * kDecodeRows * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&bsurv_d, kMaxSess * kDecodeRows * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&hist_d, (size_t)kSlots * kPldHistCap * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&lo_d, kSlots * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&pref_d, (size_t)kSlots * kPldPrefixCap * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&plen_d, kSlots * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&u2s_d, kMaxUnits * sizeof(int)));

  // Non-trivial physical unit -> logical slot mapping (unit = slot * 4, like big_slots).
  int h_u2s[kMaxUnits] = {};
  for (int s = 0; s < kSlots; ++s) h_u2s[s * 4] = s;
  CUDA_CHECK(cudaMemcpyAsync(u2s_d, h_u2s, sizeof h_u2s, cudaMemcpyHostToDevice, st));

  std::vector<int> h_hist((size_t)kSlots * kPldHistCap);
  std::vector<int> h_pref((size_t)kSlots * kPldPrefixCap);
  std::vector<int> h_lo(kSlots, 0);
  std::vector<int> h_plen(kSlots, kPldPrefixCap);

  auto run_batch_case = [&](int S, int gmode, const char* tag) {
    // Disjoint per-session alphabets + trap matches planted in neighbor slot (s + 1) % S!
    for (int s = 0; s < kSlots; ++s) {
      int* hs = h_hist.data() + (size_t)s * kPldHistCap;
      int* ps = h_pref.data() + (size_t)s * kPldPrefixCap;
      for (int i = 0; i < kPldHistCap; ++i) hs[i] = 1000000 + s * 50000 + i;
      for (int i = 0; i < kPldPrefixCap; ++i) ps[i] = 2000000 + s * 50000 + i;
      h_lo[s] = 40000 - kPldHistMask13;
      h_plen[s] = 512;
    }

    StepIn h_in{};
    SpecState h_ss[kMaxSess]{};
    int h_row0[kMaxSess]{};
    int h_tok0[kMaxSess * 8]{};
    float h_surv0[kMaxSess * 16]{};

    h_in.step = 0;
    h_in.spec = kSpecVerify;
    h_in.sbatch = 1;
    h_in.nsess = S;
    h_in.rbudget = kMaxRows;  // 64
    h_in.batch_global_r16 = gmode;
    h_in.batch_lambda_q = 20000u;  // low lambda so high-conf drafts fill up to 64
    h_in.batch_allowed_mask = batch_allowed_mask(S, kMaxRows, 0u);
    for (int b = 0; b < kBatchCostBuckets; ++b) h_in.batch_cost_us[b] = kBatchCostUsV7[S][b];

    int r_cur = 0;
    for (int k = 0; k < S; ++k) {
      h_in.sess_on[k] = 1;
      h_in.sess_slot[k] = k * 4;  // physical unit -> logical slot k via u2s_d!
      // Make last 2 sessions in S=16 have explicit tight scap[k]=2 to test cap enforcement.
      h_in.scap[k] = (S == 16 && k >= 14) ? 2 : 7;
      h_in.spos_end[k] = 60000;
      h_in.sthresh[k] = 0.20f;
      // Mix greedy (even k) and sampled T=0.7 (odd k)!
      h_in.samp[k].temperature = (k & 1) ? 0.7f : 0.0f;

      const int P = 40000;
      h_row0[k] = r_cur;
      h_ss[k].pos0 = P - 2;
      h_ss[k].count = 2;  // verify 2 accepted tokens + 1 bonus recorded via k_pld_record_batch!
      // Unique 6-token trigger key for session k: 10000*(k+1) + [0..5]
      const int key_base = 10000 * (k + 1);
      // Put [0..3] in hist before pos0, [4..5] in in.tokens[r0..r0+1] and bonus = key_base + 5!
      int* hs = h_hist.data() + (size_t)k * kPldHistCap;
      for (int i = 0; i < 4; ++i) hs[(P - 5 + i) & kPldHistMask13] = key_base + i;
      h_in.tokens[r_cur + 0] = key_base + 3;  // at P - 2
      h_in.tokens[r_cur + 1] = key_base + 4;  // at P - 1
      h_ss[k].bonus = key_base + 5;           // at P
      r_cur += 2;

      // Plant session k's TRUE continuation in slot k's pld_prefix[120..133]:
      // values = 20000*(k+1) + [0..7]
      int* ps = h_pref.data() + (size_t)k * kPldPrefixCap;
      for (int i = 0; i < 6; ++i) ps[120 + i] = key_base + i;
      for (int i = 0; i < 8; ++i) ps[126 + i] = 20000 * (k + 1) + i;

      // Plant a TRAP with session k's EXACT key inside NEIGHBOR slot (k+1)%S's pld_prefix[120..] with poison tokens!
      const int nbr = (k + 1) % S;
      int* p_nbr = h_pref.data() + (size_t)nbr * kPldPrefixCap;
      for (int i = 0; i < 6; ++i) p_nbr[300 + i] = key_base + i;
      for (int i = 0; i < 8; ++i) p_nbr[306 + i] = 999000 + k * 10 + i;

      // DSpark drafts (base_k = 5) with lower survival so depth-0 copy splice triggers cleanly!
      for (int j = 0; j < 5; ++j) {
        h_tok0[k * 8 + j] = 50000 + k * 10 + j;
        h_surv0[k * 16 + j] = (S == 16 && k >= 8 && k < 14) ? 0.10f : 0.50f;
      }
    }
    h_in.rows = r_cur;

    CUDA_CHECK(cudaMemcpyAsync(in_d, &h_in, sizeof h_in, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(ss_d, h_ss, sizeof h_ss, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(row0_d, h_row0, sizeof h_row0, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(tok0_d, h_tok0, sizeof h_tok0, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(surv0_d, h_surv0, sizeof h_surv0, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(hist_d, h_hist.data(), h_hist.size() * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(lo_d, h_lo.data(), h_lo.size() * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(pref_d, h_pref.data(), h_pref.size() * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(plen_d, h_plen.data(), h_plen.size() * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemsetAsync(btok_d, 0, kMaxSess * kDecodeRows * sizeof(int), st));
    CUDA_CHECK(cudaMemsetAsync(bsurv_d, 0, kMaxSess * kDecodeRows * sizeof(float), st));
    CUDA_CHECK(cudaMemsetAsync(out_d, 0, kOutSlots * sizeof(SampleOut), st));

    // Step 1: Record verified tokens + bonus per session on GPU.
    test_pld_record_batch(in_d, ss_d, row0_d, hist_d, lo_d, u2s_d, kSlots, S, st);
    // Step 2: Run S-CTA batch GPU PLD v13 (draft_rows_b = 5, cap_k up to 7).
    test_pld_ext_batch(in_d, ss_d, tok0_d, 8, surv0_d, 16, 5, btok_d, bsurv_d, hist_d, lo_d, pref_d, plen_d, u2s_d,
                       kSlots, S, 13, 0.15f, 1, st);
    // Step 3: Run global budget gate across all S sessions.
    test_spec_gate_batch_all(in_d, ss_d, btok_d, kDecodeRows, bsurv_d, kDecodeRows, out_d, st);

    int h_btok[kMaxSess * kDecodeRows];
    float h_bsurv[kMaxSess * kDecodeRows];
    SampleOut h_out{};
    SpecState h_ss_after[kMaxSess]{};
    CUDA_CHECK(cudaMemcpyAsync(h_btok, btok_d, sizeof h_btok, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(h_bsurv, bsurv_d, sizeof h_bsurv, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(&h_out, out_d, sizeof h_out, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(h_ss_after, ss_d, sizeof h_ss_after, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    int total_rows = 0;
    bool iso_ok = true;
    bool cap_ok = true;
    bool ext_ok = true;
    for (int k = 0; k < S; ++k) {
      const int nr = h_out.next_srows[k];
      total_rows += nr;
      if (nr < 1 || nr > kSessTok || nr - 1 > h_in.scap[k]) cap_ok = false;
      // Check every draft token came ONLY from session k's own prefix (never neighbor poison 999000+!).
      for (int j = 0; j < h_in.scap[k]; ++j) {
        const int want = 20000 * (k + 1) + j;
        if (h_btok[k * kDecodeRows + j] != want) iso_ok = false;
        if (h_btok[k * kDecodeRows + j] >= 999000) iso_ok = false;
      }
      for (int j = 1; j < nr; ++j)
        if (h_out.next_stok[k][j] != 20000 * (k + 1) + (j - 1)) iso_ok = false;
      // In S=8 (8*8 = 64 fits budget!), every session should extend all the way to 7 drafts (8 rows)!
      if (S == 8 && nr != 8) ext_ok = false;
    }
    require(iso_ok, tag);
    require(cap_ok, "Batch GPU PLD strictly respects scap[k] and kSessTok per session");
    require(total_rows >= S && total_rows <= kMaxRows, "Batch GPU PLD total_rows strictly <= 64");
    if (S == 8) require(ext_ok && total_rows == 64, "Batch GPU PLD S=8 extends all 8 sessions from 5->7 drafts (R=64)");

    // Step 4: Verify spec_batch_layout handles the gated SpecStates cleanly.
    StepIn layout_in = h_in;
    int layout_row0[kMaxSess]{};
    const int R = spec_batch_layout(layout_in, h_ss_after, layout_row0);
    require(R == total_rows && R <= kMaxRows, "spec_batch_layout matches Batch GPU PLD total_rows <= 64");
  };

  run_batch_case(8, 2, "Batch GPU PLD S=8 (V7 gmode=2): zero cross-session leakage & exact prefix match");
  run_batch_case(16, 2, "Batch GPU PLD S=16 (V7 gmode=2): zero cross-session leakage & R<=64 cap");
  run_batch_case(16, 0, "Batch GPU PLD S=16 (legacy budget gmode=0): zero cross-session leakage & R<=64 cap");

  cudaFree(in_d);
  cudaFree(ss_d);
  cudaFree(out_d);
  cudaFree(row0_d);
  cudaFree(tok0_d);
  cudaFree(surv0_d);
  cudaFree(btok_d);
  cudaFree(bsurv_d);
  cudaFree(hist_d);
  cudaFree(lo_d);
  cudaFree(pref_d);
  cudaFree(plen_d);
  cudaFree(u2s_d);
  std::printf("  Test 5 (Batch-Mode GPU PLD S=8 & S=16) complete.\n");
}

// =================================================================================================
// Test 6: spec_batch.h copy_fit & DSGB10_COPY_TAILFILL Unit Assertions
// =================================================================================================
void test_spec_batch_copy_tailfill() {
  std::printf("\n=== Test 6: spec_batch.h copy_fit & DSGB10_COPY_TAILFILL ===\n");

  // 6a. copy_fit exact bucket assertions.
  require(copy_fit(15, 0) == 15, "copy_fit(xb=0) is identity");
  require(copy_fit(7, 0xFF) == 7, "copy_fit(n<=7, xb!=0) preserves n<=kLowRows-1");
  require(copy_fit(12, 0xFF) == 7, "copy_fit(12, 0xFF) clamps R=13<=16 to kLowRows-1=7");
  require(copy_fit(19, 0xFF) == 19, "copy_fit(19, 0xFF) keeps R=20 (bucket 0 exact)");
  require(copy_fit(25, (1 << 3)) == 7, "copy_fit(25, bit3=32-only) clamps R=26 down past 20,24 to 7");
  require(copy_fit(31, (1 << 3)) == 31, "copy_fit(31, bit3=32-only) keeps R=32 exact");
  require(copy_fit(45, (1 << 0) | (1 << 7)) == 19, "copy_fit(45, {20,64}) clamps down to R=20 (n=19)");
  require(copy_fit(63, (1 << 0) | (1 << 7)) == 63, "copy_fit(63, {20,64}) keeps R=64 (n=63)");
  // Bit 1 (kCopyBitTailFill) must not affect (copy_on >> 8).
  const int32_t co_solo = kCopyBitOn | kCopyBitTailFill | (0xA5 << 8);
  require((co_solo >> 8) == 0xA5, "kCopyBitTailFill (bit 1) does not disturb exact_solo mask in bits 8..15");

  auto make_step = [](int32_t copy_on, const int* dspark_tok, int copy_drafts, const int* copy_seq,
                      int copy_cap = 32, int mode = 0) {
    StepIn d{};
    d.nsess = 1;
    d.sbatch = 1;
    d.spec = kSpecVerify;
    d.sess_on[0] = 1;
    d.sess_slot[0] = 2;
    d.spos_end[0] = 10000;
    d.copy_on = copy_on;
    d.copy_cap = copy_cap;
    d.copy[0] = CopyWin{0, 100, 0, 1 + copy_drafts, copy_cap, mode};
    for (int w = 1; w < kCopyWin; ++w) d.copy[w].ent = -1, d.copy[w].n = 0;
    d.copy_tok[0] = dspark_tok[0];
    for (int i = 0; i < copy_drafts; ++i) d.copy_tok[1 + i] = copy_seq[i];
    return d;
  };

  // 6b. TAILFILL=0 (default): short copy n=5 with nk=6 (or n=4 with nk=8) MUST be discarded (legacy parity).
  {
    SpecState ss[kMaxSess]{};
    const int ds[8] = {500, 501, 502, 503, 504, 505, 506, 507};
    const int cp[5] = {801, 802, 803, 804, 505};
    ss[0].next_rows = 6;
    ss[0].next_pos0 = 100;
    for (int i = 0; i < 8; ++i) ss[0].next_tok[i] = ds[i];
    StepIn d = make_step(kCopyBitOn, ds, 5, cp);
    int row0[kMaxSess]{}, ncopy[kMaxSess]{};
    const int R = spec_batch_layout(d, ss, row0, ncopy);
    require(R == 6 && ncopy[0] == 0 && d.tokens[1] == 501, "TAILFILL=0 discards n=5 copy when nk=6 (exact legacy)");
  }

  // 6c. TAILFILL=1: short copy n=4 with nk=8 AND compatible boundary cp[3]==ds[4] -> copy[1..4] + DSpark[5..7]!
  {
    SpecState ss[kMaxSess]{};
    const int ds[8] = {500, 501, 502, 503, 504, 505, 506, 507};
    const int cp[4] = {801, 802, 803, 504};  // cp[3] == ds[4] (aligned at depth 4!)
    ss[0].next_rows = 8;
    ss[0].next_pos0 = 100;
    for (int i = 0; i < 8; ++i) ss[0].next_tok[i] = ds[i];
    StepIn d = make_step(kCopyBitOn | kCopyBitTailFill, ds, 4, cp);
    int row0[kMaxSess]{}, ncopy[kMaxSess]{};
    const int R = spec_batch_layout(d, ss, row0, ncopy);
    require(R == 8 && ncopy[0] == 4 && d.tokens[0] == 500 && d.tokens[1] == 801 && d.tokens[4] == 504 &&
                d.tokens[5] == 505 && d.tokens[6] == 506 && d.tokens[7] == 507,
            "TAILFILL=1 emits 4 copy tokens + 3 compatible DSpark tail tokens (R=8)");
  }

  // 6d. TAILFILL=1: short copy n=5 with nk=8 and INCOMPATIBLE boundary cp[4]!=ds[5] -> retains 5-token copy (R=6)!
  {
    SpecState ss[kMaxSess]{};
    const int ds[8] = {500, 501, 502, 503, 504, 505, 506, 507};
    const int cp[5] = {811, 812, 813, 814, 815};  // incompatible with ds[5]=505
    ss[0].next_rows = 8;
    ss[0].next_pos0 = 100;
    for (int i = 0; i < 8; ++i) ss[0].next_tok[i] = ds[i];
    StepIn d = make_step(kCopyBitOn | kCopyBitTailFill, ds, 5, cp);
    int row0[kMaxSess]{}, ncopy[kMaxSess]{};
    const int R = spec_batch_layout(d, ss, row0, ncopy);
    require(R == 6 && ncopy[0] == 5 && d.tokens[1] == 811 && d.tokens[5] == 815,
            "TAILFILL=1 retains 5-token incompatible short copy instead of discarding");
  }

  // 6e. TAILFILL=1 + EXACT_SOLO: copy_fit clamps n=12 to 7 when nk=8 -> retains 7 copy drafts (breaks deadlock!).
  {
    SpecState ss[kMaxSess]{};
    const int ds[8] = {500, 501, 502, 503, 504, 505, 506, 507};
    const int cp[12] = {821, 822, 823, 824, 825, 826, 827, 828, 829, 830, 831, 832};
    ss[0].next_rows = 8;
    ss[0].next_pos0 = 100;
    for (int i = 0; i < 8; ++i) ss[0].next_tok[i] = ds[i];
    StepIn d = make_step(kCopyBitOn | kCopyBitTailFill | (0xFF << 8), ds, 12, cp, 64);
    int row0[kMaxSess]{}, ncopy[kMaxSess]{};
    const int R = spec_batch_layout(d, ss, row0, ncopy);
    require(R == 8 && ncopy[0] == 7 && d.tokens[1] == 821 && d.tokens[7] == 827,
            "TAILFILL=1 + EXACT_SOLO retains 7 copied drafts when copy_fit clamps 12->7 at nk=8");
  }

  // 6f. TAILFILL=1: tiny copy n=2 incompatible -> backs off to DSpark; tiny copy n=2 compatible -> tail-fills!
  {
    SpecState ss[kMaxSess]{};
    const int ds[8] = {500, 501, 502, 503, 504, 505, 506, 507};
    const int cp_bad[2] = {831, 832};
    const int cp_ok[2] = {831, 502};
    ss[0].next_rows = 6;
    ss[0].next_pos0 = 100;
    for (int i = 0; i < 8; ++i) ss[0].next_tok[i] = ds[i];
    int row0[kMaxSess]{}, ncopy[kMaxSess]{};
    StepIn d1 = make_step(kCopyBitOn | kCopyBitTailFill, ds, 2, cp_bad);
    const int R1 = spec_batch_layout(d1, ss, row0, ncopy);
    require(R1 == 6 && ncopy[0] == 0 && d1.tokens[1] == 501, "TAILFILL=1 backs off on tiny incompatible copy (n=2)");
    StepIn d2 = make_step(kCopyBitOn | kCopyBitTailFill, ds, 2, cp_ok);
    const int R2 = spec_batch_layout(d2, ss, row0, ncopy);
    require(R2 == 6 && ncopy[0] == 2 && d2.tokens[1] == 831 && d2.tokens[2] == 502 && d2.tokens[5] == 505,
            "TAILFILL=1 tail-fills compatible tiny copy (n=2 -> 2 copy + 3 DSpark)");
  }

  // 6g. Multi-user S=4 shared step with copy_on = kCopyBitOn | kCopyBitTailFill (bits 8.. == 0, shared unlock!).
  {
    StepIn d{};
    SpecState ss[kMaxSess]{};
    d.nsess = 4;
    d.sbatch = 1;
    d.spec = kSpecVerify;
    d.copy_on = kCopyBitOn | kCopyBitTailFill;  // shared step: bits 8.. == 0!
    d.copy_cap = 32;
    for (int k = 0; k < 4; ++k) {
      d.sess_on[k] = 1;
      d.sess_slot[k] = k;
      d.spos_end[k] = 10000;
      ss[k].next_rows = 6;
      ss[k].next_pos0 = 200 + 50 * k;
      for (int j = 0; j < 6; ++j) ss[k].next_tok[j] = 1000 * (k + 1) + j;
    }
    // Session 0: 10-token long copy; Session 2: 3-token aligned copy + 2-token DSpark tail-fill.
    d.copy[0] = CopyWin{0, 200, 0, 11, 10, 0};
    d.copy_tok[0] = ss[0].next_tok[0];
    for (int j = 1; j <= 10; ++j) d.copy_tok[j] = 7000 + j;
    d.copy[1] = CopyWin{2, 300, 20, 4, 10, 0};
    d.copy_tok[20] = ss[2].next_tok[0];
    d.copy_tok[21] = 7201;
    d.copy_tok[22] = 7202;
    d.copy_tok[23] = ss[2].next_tok[3];  // aligned with DSpark depth 3!
    d.copy[2].ent = d.copy[3].ent = -1;

    int row0[kMaxSess]{}, ncopy[kMaxSess]{};
    const int R = spec_batch_layout(d, ss, row0, ncopy);
    // Expected rows: sess0=11, sess1=6, sess2=6 (1+3 copy+2 tail), sess3=6 -> R = 29 <= 32!
    require(R == 29 && ncopy[0] == 10 && ncopy[1] == 0 && ncopy[2] == 3 && ncopy[3] == 0 && row0[0] == 0 &&
                row0[1] == 11 && row0[2] == 17 && row0[3] == 23 && d.tokens[18] == 7201 && d.tokens[20] == 3003 &&
                d.tokens[21] == 3004 && d.tokens[22] == 3005,
            "Multi-user S=4 shared copy layout combines long copy, tail-filled copy, and DSpark cleanly");

    // Verify verdicts on the shared copy layout.
    int32_t fb[kMaxRows]{};
    for (int r = 0; r < R - 1; ++r) fb[r] = d.tokens[r + 1];  // accept all drafts!
    fb[10] = 9990;
    fb[16] = 9991;
    fb[22] = 9992;
    fb[28] = 9993;
    SpecVerdict v[kMaxSess]{};
    spec_batch_verdicts(d, fb, true, v);
    require(v[0].rows == 11 && v[0].bonus == 9990 && v[1].rows == 6 && v[1].bonus == 9991 && v[2].rows == 6 &&
                v[2].bonus == 9992 && v[3].rows == 6 && v[3].bonus == 9993,
            "spec_batch_verdicts produces exact per-session verdicts on S=4 shared copy + tail-fill layout");
  }
  std::printf("  Test 6 (spec_batch.h copy_fit & COPY_TAILFILL) complete.\n");
}

}  // namespace

int main() {
  CUDA_CHECK(cudaSetDevice(0));
  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreate(&st));

  SoloBufs sb;
  sb.alloc();
  test_pld_v12_parity(sb, st);
  test_pld_v13_dual_window(sb, st);
  test_pld_v13_sampled(sb, st);
  test_pld_v13_depth0_tailfill(sb, st);
  sb.free();

  test_pld_batch_isolation_and_budget(st);
  test_spec_batch_copy_tailfill();

  CUDA_CHECK(cudaStreamDestroy(st));
  std::printf("\n============================================================\n");
  std::printf("Phase 4A Agentic PLD Test: %d checks, %d failures\n", g_checks, g_fails);
  std::printf("============================================================\n");
  return g_fails ? 1 : 0;
}
