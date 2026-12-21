// DSpark in the decode loop (spec.h, model.h, DESIGN.md decision 7, engine/dspark/README.md).
//
// A spec step is one graph: spec_in (the step's rows: the host's, or the ones the step before chose), a
// switch over the row count whose body R - 1 runs R rows through the model (main_hidden at the inputs
// of layers 37-39 on the way), the sampling (a verify step also judges each draft by the sample of the
// row before it), the draft module's accept of the step's final rows and its draft from the token after
// them, and spec_next, which picks the next step's drafts by the confidence head's survival and publishes
// the step. The device decides the next step's rows, tokens and positions, so the host queues it before
// this one ends; every rank decides the same from the same bits.
#include <cstddef>
#include "model/spec.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <ctime>

#include "comm/ring_dev.cuh"
#include "model/batch_cost.h"
#include "model/ddtree.cuh"
#include "model/nvtx.h"
#include "model/prefill.h"
#include "model/spec_batch.h"

namespace model {

using namespace detail;

namespace detail {

// wide64 (docs/wide64.md): DSGB10_WIDE=W (kDecodeRows < W <= kMaxRows) lets batch spec steps reach W rows through the
// wide bodies; unset or <= kDecodeRows: the steps stay within kDecodeRows (the build of before wide64).
int spec_wide_rows() {
  static const int w = [] {
    const char* e = getenv("DSGB10_WIDE");
    int v = e ? atoi(e) : 0;
    return v > kDecodeRows ? std::min(v, kMaxRows) : 0;
  }();
  return w;
}
int spec_row_cap() { return spec_wide_rows() ? spec_wide_rows() : kDecodeRows; }
// copy drafts (spec.h, server/copy.h): DSGB10_COPY=1
bool spec_copy_env() {
  static const bool on = [] {
    const char* e = getenv("DSGB10_COPY");
    return e && atoi(e) > 0;
  }();
  return on;
}
// Phase 4A: unlock multi-user (S >= 2) copy drafts in bgraphs when DSGB10_COPY_SHARED > 0 AND !has_oea (100% lossless).
// Default (unset or 0, or when DSGB10_OEA is set): preserves exact legacy behavior bit-for-bit.
bool spec_copy_shared_unlock() {
  static const bool on = [] {
    const char* cs = getenv("DSGB10_COPY_SHARED");
    const bool shared_pos = cs && *cs && atoi(cs) > 0;
    const char* oea = getenv("DSGB10_OEA");
    const bool has_oea = oea && *oea;
    return shared_pos && !has_oea;
  }();
  return on;
}
// Phase 4A: DSGB10_COPY_TAILFILL=1 (default 0): retain 4..7-token copies and fill remaining DSpark tail when compatible.
bool spec_copy_tailfill_env() {
  static const bool on = [] {
    const char* e = getenv("DSGB10_COPY_TAILFILL");
    return e && *e && atoi(e) > 0;
  }();
  return on;
}
// wide64: DSGB10_DRAFT1=T (> dspark::kBatchEnts): batch steps of T or more entries draft them in one pass
int draft1_min() {
  static const int t = [] {
    const char* e = getenv("DSGB10_DRAFT1");
    const int v = e ? atoi(e) : 0;
    return v > dspark::batch_ents() ? std::min(v, (int)dspark::kWideEnts) : 0;
  }();
  return t;
}

namespace {

constexpr int kSegs = dspark::kMaxGatherSegs;
struct GatherArgs {
  dspark::GatherSeg s[kSegs];
  uint32_t off[kSegs];  // the segment's bytes in a rank's block
  uint32_t used_words;  // exact 4-byte words before 16-byte tail alignment
  uint32_t total;       // a rank's block, rounded up to 16 bytes
  int n;
};

// Single-launch fused all-gather for DSpark's small segments (eliminates pack/allgather/unpack launch & global roundtrip;
// bit-identical to the 3-kernel path), tailored for switchless ring_dev.cuh.
__global__ void __launch_bounds__(256, 2) k_spec_allgather(comm::DevChannel ch, GatherArgs a) {
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb_bytes = comm::send_buf(ch, s);
  uint32_t* sb = reinterpret_cast<uint32_t*>(sb_bytes);
  for (int i = 0; i < a.n; ++i) {
    const dspark::GatherSeg& g = a.s[i];
    const bool align16 = ((g.width | a.off[i] | g.src_ld) & 15u) == 0 && (((uintptr_t)g.src) & 15u) == 0;
    if (align16) {
      const int vecs = (int)(g.width / 16);
      for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < g.rows * vecs; t += gridDim.x * blockDim.x) {
        const int r = t / vecs, k = t % vecs;
        reinterpret_cast<uint4*>(sb_bytes + a.off[i] + r * g.width)[k] =
            reinterpret_cast<const uint4*>(static_cast<const char*>(g.src) + r * g.src_ld)[k];
      }
    } else {
      const int words = (int)(g.width / 4);
      for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < g.rows * words; t += gridDim.x * blockDim.x) {
        const int r = t / words, k = t % words;
        sb[(a.off[i] + r * g.width) / 4 + k] =
            reinterpret_cast<const uint32_t*>(static_cast<const char*>(g.src) + r * g.src_ld)[k];
      }
    }
  }
  if (blockIdx.x == 0 && threadIdx.x < 4 && a.used_words + threadIdx.x < a.total / 4)
    sb[a.used_words + threadIdx.x] = 0u;
  comm::post_grid(ch, s, a.total);
  comm::wait_all(ch, s);
  for (int i = 0; i < a.n; ++i) {
    const dspark::GatherSeg& g = a.s[i];
    const bool align16 = ((g.width | a.off[i] | g.dst_ld) & 15u) == 0 && (((uintptr_t)g.dst) & 15u) == 0;
    if (align16) {
      const int vecs = (int)(g.width / 16), per = g.rows * vecs;
      for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < kRanks * per; t += gridDim.x * blockDim.x) {
        const int q = t / per, r = t % per / vecs, k = t % vecs;
        const uint32_t byte_off = (a.off[i] + r * (uint32_t)g.width) + (uint32_t)k * 16u;
        const uint8_t* sp = comm::src(ch, s, q) + byte_off;
        reinterpret_cast<uint4*>(static_cast<char*>(g.dst) + r * g.dst_ld + q * g.width)[k] = comm::ld_cv16(sp);
      }
    } else {
      const int words = (int)(g.width / 4), per = g.rows * words;
      for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < kRanks * per; t += gridDim.x * blockDim.x) {
        const int q = t / per, r = t % per / words, k = t % words;
        const uint32_t byte_off = (a.off[i] + r * (uint32_t)g.width) + (uint32_t)k * 4u;
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(comm::src(ch, s, q) + byte_off);
        reinterpret_cast<uint32_t*>(static_cast<char*>(g.dst) + r * g.dst_ld + q * g.width)[k] = __ldcv(sp);
      }
    }
  }
  comm::finish_grid(ch, s);
}

// this rank's rows of each segment into its block (4-byte words)
__global__ void k_gather_pack(GatherArgs a, uint32_t* send) {
  for (int i = 0; i < a.n; ++i) {
    const dspark::GatherSeg& g = a.s[i];
    const int words = (int)(g.width / 4);
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < g.rows * words; t += gridDim.x * blockDim.x) {
      const int r = t / words, k = t % words;
      send[(a.off[i] + r * g.width) / 4 + k] =
          reinterpret_cast<const uint32_t*>(static_cast<const char*>(g.src) + r * g.src_ld)[k];
    }
  }
}
// every rank's block into place: dst + r * dst_ld + q * width <- rank q's row r
__global__ void k_gather_unpack(GatherArgs a, const uint32_t* recv) {
  for (int i = 0; i < a.n; ++i) {
    const dspark::GatherSeg& g = a.s[i];
    const int words = (int)(g.width / 4), per = g.rows * words;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < kRanks * per; t += gridDim.x * blockDim.x) {
      const int q = t / per, r = t % per / words, k = t % words;
      reinterpret_cast<uint32_t*>(static_cast<char*>(g.dst) + r * g.dst_ld + q * g.width)[k] =
          recv[(q * a.total + a.off[i] + r * g.width) / 4 + k];
    }
  }
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

ops::StepSamp samp_of(const Sampling& s) { return ops::StepSamp{s.seed, s.temperature, s.top_p, s.top_k, s.n_top}; }

// The step's input (as ops::step_in), a verify step's rows, tokens and positions from the spec state;
// then the switch's value, the row count - 1.
// stack4 / Phase 3C: cert_bodies > 0: h_body selects the shared 40-layer body (0..plain_bodies-1), while
// h_head selects plain head (0..plain_bodies-1) or certified head (plain_bodies..plain_bodies+cert_bodies-1).
__global__ void k_spec_in(const ops::StepIn* ring, uint32_t* counter, const ops::SpecState* ss, ops::StepIn* d,
                          cudaGraphConditionalHandle h_body, int has_hhead, cudaGraphConditionalHandle h_head,
                          int plain_bodies, int cert_bodies, int cert_sampled, int cert_mode2,
                          uint32_t* cert_active, uint32_t* cert_fb_flag, uint8_t* skip_ix_d,
                          uint32_t* tetris_valid_taps) {
  constexpr int n = sizeof(ops::StepIn) / 4;
  static_assert(sizeof(ops::StepIn) % 4 == 0, "StepIn");
  const uint32_t slot = *counter % ops::kInSlots;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    reinterpret_cast<uint32_t*>(d)[i] = reinterpret_cast<const volatile uint32_t*>(ring + slot)[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    if (d->spec == ops::kSpecVerify) {
      const int R = ss->next_rows;
      d->rows = R;
      for (int r = 0; r < kMaxRows; ++r) {
        d->tokens[r] = r < R ? ss->next_tok[r] : 0;
        d->pos[r] = ss->next_pos0 + min(r, R - 1);
      }
    }
    ddtree::spec_in_apply(d, ss);
    *counter += 1;
    bool ok = false;
    if (cert_bodies > 0) {
      ok = d->rows >= 1 && d->rows <= cert_bodies;
      for (int r = 0; ok && r < d->rows; ++r) {
        const ops::StepSamp& sp = d->samp[min(max(d->sess[r], 0), ops::kMaxSess - 1)];
        ok = ops::cert_row_ok(sp, cert_sampled != 0, cert_mode2 != 0);
      }
    }
    if (cert_active) *cert_active = ok ? 1u : 0u;
    if (cert_fb_flag) *cert_fb_flag = 0u;
    if (skip_ix_d) {
      int mp = 0;
      for (int r = 0; r < d->rows; ++r) mp = max(mp, d->pos[r]);
      skip_ix_d[0] = (uint8_t)(!d->tree.on && mp <= 511);   // ratio=1: (mp+1)/1 <= 512 (kIdxTopk)
      skip_ix_d[1] = (uint8_t)(!d->tree.on && mp <= 1024);  // ratio=2: (mp+1)/2 <= 512 (kIdxTopk)
    }
    if (tetris_valid_taps) *tetris_valid_taps = 0u;
    const unsigned body = (unsigned)(d->rows - 1);
    cudaGraphSetConditional(h_body, body);
    if (has_hhead) cudaGraphSetConditional(h_head, body + (ok ? (unsigned)plain_bodies : 0u));
  }
}

// stack4 (DSGB10_MH_DUMP, data collection only): the step's rows of main_hidden (the rejected rows' too) into the
// pinned ring's slot of this step, for the host to write out (cmd.cpp).
__global__ void k_mh_dump(const uint16_t* mh, const ops::StepIn* in, uint16_t* buf) {
  const int r = blockIdx.x;
  if (r >= in->rows) return;
  uint16_t* d = buf + ((size_t)(in->step % ops::kOutSlots) * kMaxSessRows + r) * dspark::kMainK;
  const uint16_t* s = mh + (size_t)r * dspark::kMainK;
  for (int i = threadIdx.x; i < dspark::kMainK; i += blockDim.x) d[i] = s[i];
}

// blk7 (DSGB10_DRAFT_DYN=L): which draft pass this step runs: the long block after a step that accepted at least L
// drafts (the text is being predicted well), else the model's own 5 rows.
__global__ void k_spec_dyn(const ops::SpecState* ss, cudaGraphConditionalHandle h, int L) {
  if (threadIdx.x == 0) cudaGraphSetConditional(h, ss->count - 1 >= L ? 1u : 0u);
}

// ---- Drafter MXFP4 & Consensus PLD (100% target-lossless speculative drafting) ----
// DSGB10_DRAFT_FP4: 0=off, 1=wq_b+wo_b FP4 + gate FP8, 2=wo_b FP4 + gate FP8, 3=1+main_proj FP4, 4=2+main_proj FP4.
int spec_draft_fp4() {
  static const int m = [] {
    const char* e = getenv("DSGB10_DRAFT_FP4");
    return (e && *e) ? atoi(e) : 0;
  }();
  return m;
}
int spec_pld_mode() {
  static const int m = [] {
    const char* e = getenv("DSGB10_PLD");
    return (e && *e) ? atoi(e) : 0;
  }();
  return m;
}
// Phase 4A: unlock sampled (T > 0) PLD when DSGB10_PLD >= 13 or DSGB10_PLD_SAMP=1.
bool spec_pld_samp_on() {
  static const bool on = [] {
    if (spec_pld_mode() >= 13) return true;
    const char* e = getenv("DSGB10_PLD_SAMP");
    return e && *e && atoi(e) != 0;
  }();
  return on;
}
// Phase 4A: DSGB10_PLD_BATCH=1 (default 0): multi-session GPU PLD in spec_batch_graph (zero CPU-GPU sync).
bool spec_pld_batch_on() {
  static const bool on = [] {
    const char* e = getenv("DSGB10_PLD_BATCH");
    return e && *e && atoi(e) > 0;
  }();
  return on;
}
int spec_pld_cap() {
  static const int cap = [] {
    const char* e = getenv("DSGB10_PLD_CAP");
    const int v = (e && *e) ? atoi(e) : (kDecodeRows - 1);
    return std::max(dspark::draft_rows(), std::min(kDecodeRows - 1, v));
  }();
  return cap;
}
float spec_pld_thresh() {
  static const float th = [] {
    const char* e = getenv("DSGB10_PLD_THRESH");
    return (e && *e) ? (float)atof(e) : 0.15f;
  }();
  return th;
}
float spec_pld_accept() {
  static const float th = [] {
    const char* e = getenv("DSGB10_PLD_ACCEPT");
    return (e && *e) ? (float)atof(e) : -1.f;
  }();
  return th;
}
struct StepMs16 {
  int mode;  // 0: off (use in->gate), 1: full 0..15 ratio, 2: hybrid (thresh for 0..base_k, ratio for base_k..15)
  float ms[kDecodeRows];
};
StepMs16 spec_step_ms16() {
  static const StepMs16 cfg = [] {
    StepMs16 c{};
    const char* re = getenv("DSGB10_PLD_RATIO");
    c.mode = (re && *re) ? atoi(re) : 0;
    const float def[kDecodeRows] = {
        21.1f, 25.4f, 29.3f, 32.8f, 35.6f, 38.7f, 41.7f, 44.7f,
        47.0f, 49.2f, 51.3f, 53.4f, 55.5f, 57.6f, 59.7f, 61.8f};
    for (int i = 0; i < kDecodeRows; ++i) c.ms[i] = def[i];
    if (const char* e = getenv("DSGB10_STEP_MS16")) {
      char* p = const_cast<char*>(e);
      for (int i = 0; i < kDecodeRows && *p; ++i) {
        char* end = nullptr;
        const float v = strtof(p, &end);
        if (end == p) break;
        if (v > 0.f) c.ms[i] = v;
        p = (*end == ',' || *end == ' ') ? end + 1 : end;
      }
    }
    return c;
  }();
  return cfg;
}

__global__ void k_spec_acc_split(const ops::SpecState* ss, int* c1, int* p1, int* c2, int* p2,
                                 cudaGraphConditionalHandle hacc2) {
  if (threadIdx.x != 0) return;
  const int n = ss->count;
  const int p0 = ss->pos0;
  *c1 = min(n, dspark::kMaxAcc);
  *p1 = p0;
  if (n > dspark::kMaxAcc) {
    *c2 = n - dspark::kMaxAcc;
    *p2 = p0 + dspark::kMaxAcc;
    cudaGraphSetConditional(hacc2, 1u);
  } else {
    *c2 = 1;
    *p2 = p0;
    cudaGraphSetConditional(hacc2, 0u);
  }
}

__global__ void k_pld_record(const ops::StepIn* in, const ops::SpecState* ss, int* pld_hist, int* pld_lo,
                             const int* unit_to_slot, int nslots, int pld_mode) {
  const int raw_u = in->slot[0];
  int sl = 0;
  if (unit_to_slot && raw_u >= 0 && raw_u < kMaxUnits) sl = unit_to_slot[raw_u];
  if (sl < 0 || sl >= nslots) sl = 0;
  int* hist = pld_hist + (size_t)sl * kPldHistCap;
  int* lo_p = pld_lo + sl;
  const int mask = (pld_mode >= 13) ? kPldHistMask13 : kPldHistMask12;
  const int win = (pld_mode >= 13) ? kPldHistMask13 : 4096;
  const int cnt = ss->count;
  const int p0 = ss->pos0;
  for (int t = threadIdx.x; t < cnt; t += blockDim.x) hist[(p0 + t) & mask] = in->tokens[t];
  if (threadIdx.x == 0) {
    const int P = p0 + cnt;
    hist[P & mask] = ss->bonus;
    int lo = *lo_p;
    if (in->spec == ops::kSpecGiven && p0 < lo) lo = p0;
    if (P - lo > win) lo = P - win;
    *lo_p = lo;
  }
}

// Phase 4A: per-session GPU history ring recorder for batch spec steps (gridDim.x = sp.bents, blockDim.x = 32).
__global__ void k_pld_record_batch(const ops::StepIn* in, const ops::SpecState* ss, const int* row0, int* pld_hist,
                                   int* pld_lo, const int* unit_to_slot, int nslots) {
  const int k = blockIdx.x;
  if (k >= ops::kMaxSess || k >= in->nsess || !in->sess_on[k]) return;
  const int raw_u = in->sess_slot[k];
  int sl = k;
  if (unit_to_slot && raw_u >= 0 && raw_u < kMaxUnits) sl = unit_to_slot[raw_u];
  if (sl < 0 || sl >= nslots) return;
  int* hist = pld_hist + (size_t)sl * kPldHistCap;
  int* lo_p = pld_lo + sl;
  const int r0 = row0[k];
  const int cnt = ss[k].count;
  const int p0 = ss[k].pos0;
  for (int t = threadIdx.x; t < cnt; t += blockDim.x) {
    const int r = r0 + t;
    if (r >= 0 && r < kMaxRows) hist[(p0 + t) & kPldHistMask13] = in->tokens[r];
  }
  if (threadIdx.x == 0) {
    const int P = p0 + cnt;
    hist[P & kPldHistMask13] = ss[k].bonus;
    int lo = *lo_p;
    if (in->spec == ops::kSpecGiven && p0 < lo) lo = p0;
    if (P - lo > kPldHistMask13) lo = P - kPldHistMask13;
    *lo_p = lo;
  }
}

// Compact shared-memory scratch for PLD v13 (232 B; guarantees LOCAL=0 / STACK=0).
struct PldSmem {
  unsigned long long b1[8];
  unsigned long long b2[8];
  int pat[8];
  int ctx[16];
  int emitted;
  int d0_stop;
};

// Phase 4A: GPU Hybrid Copy+DSpark PLD v13 block engine (1 CTA of 256 threads per session).
// - Dual-window 20K lookback: pld_prefix[0..plen) (4K system prompt + JSON tool schemas) + pld_hist[lo..P] (16K ring).
// - Sampled (T > 0) unlock with temperature-scaled survival decay: greedy ? 0.96f : max(0.80f, 0.94f - 0.12f * temp).
// - Depth-0 Agentic Copy Splice + DSpark Tail-Fill + Post-base_k dual-window consensus / skip-gram / 2-gram / trim-back.
// 100% target-lossless: every proposed token is strictly verified by the full-precision target model.
__device__ void pld_ext_v13_block(PldSmem& sm, const int* drafts, const float* surv, int base_k, int cap, int P,
                                  int pos_end, float temp, int allow_samp, float pld_thresh, const int* hist,
                                  int hist_lo, const int* prefix, int pref_len, int* ctok, float* csurv,
                                  float empty_surv, int buf_cap = kDecodeRows) {
  constexpr int kTrainedK = dspark::kDraftModel;  // 5
  const int tid = threadIdx.x;
  const int init_k = min(max(0, base_k), max(0, cap));
  if (tid < buf_cap) {
    if (tid < init_k) {
      ctok[tid] = drafts[tid];
      csurv[tid] = surv[tid];
    } else {
      ctok[tid] = 0;
      csurv[tid] = empty_surv;
    }
  }
  if (tid == 0) {
    sm.emitted = 0;
    sm.d0_stop = 0;
  }
  __syncthreads();

  const bool greedy = !(temp > 0.f);
  const bool pld_allowed = greedy || (allow_samp != 0);
  const int max_tot = min(min(max(0, cap), buf_cap - 1), pos_end - 1 - P);
  if (!pld_allowed || max_tot <= 0 || P <= 0) return;

  // Non-aliasing 16K ring lower bound and 4K prefix length clamped to P.
  const int lo = max(0, max(hist_lo, P - kPldHistMask13));
  const int plen = (prefix && pref_len > 0) ? min(pref_len, min(kPldPrefixCap, P)) : 0;
  const bool contiguous = (lo <= plen);  // true => [0, P] is covered without any gap

  // Smooth temperature-scaled survival decay.
  const float decay_hi = greedy ? 0.96f : fmaxf(0.80f, 0.94f - 0.12f * temp);
  auto scale_decay = [&](float d_greedy) -> float {
    return greedy ? d_greedy : fmaxf(0.76f, d_greedy * (decay_hi / 0.96f));
  };

  auto valid_pos = [&](int pos) -> bool { return (pos >= lo && pos <= P) || (pos >= 0 && pos < plen); };
  auto read_tok = [&](int pos) -> int { return (pos >= lo) ? hist[pos & kPldHistMask13] : prefix[pos]; };
  auto cont_end = [&](int bj) -> int { return (bj >= lo || contiguous) ? P : (plen - 1); };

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

  auto reduce_top2 = [&](unsigned long long my_b1, unsigned long long my_b2, unsigned long long& out1,
                         unsigned long long& out2) {
    for (int o = 16; o > 0; o >>= 1) {
      const unsigned long long o1 = __shfl_xor_sync(0xffffffffu, my_b1, o);
      const unsigned long long o2 = __shfl_xor_sync(0xffffffffu, my_b2, o);
      ins2(my_b1, my_b2, o1);
      ins2(my_b1, my_b2, o2);
    }
    if ((tid & 31) == 0) {
      sm.b1[tid >> 5] = my_b1;
      sm.b2[tid >> 5] = my_b2;
    }
    __syncthreads();
    out1 = 0ull;
    out2 = 0ull;
    if (tid == 0) {
      const int nw = min(8, (int)((blockDim.x + 31) >> 5));
      for (int w = 0; w < nw; ++w) {
        ins2(out1, out2, sm.b1[w]);
        ins2(out1, out2, sm.b2[w]);
      }
    }
  };

  // Upper bound of prefix-only scan: when !contiguous, exclude j == plen - 1 since it has 0 continuation tokens.
  const int pref_hi = contiguous ? min(plen, lo) : max(0, min(plen - 1, lo));

  // Unified dual-window top-2 suffix search across pld_prefix[0..pref_hi) and pld_hist[lo..P).
  // end_k == 0: matches committed tokens ending at P; end_k > 0: matches ctok[end_k-1..0] + committed tokens.
  auto search_dual_top2 = [&](int end_k, int req_ng, unsigned long long& out1, unsigned long long& out2) {
    if (tid == 0) {
      int k = 0;
      for (int i = 0; i < end_k && k < 8; ++i) {
        const int tok = ctok[end_k - 1 - i];
        if (tok < 0) break;
        sm.pat[k++] = tok;
      }
      if (k == end_k || k == 8) {
        for (int d = 0; k < 8; ++d) {
          const int pos = P - d;
          if (!valid_pos(pos)) break;
          const int tok = read_tok(pos);
          if (tok < 0) break;
          sm.pat[k++] = tok;
        }
      }
      for (; k < 8; ++k) sm.pat[k] = -1;
    }
    __syncthreads();
    int max_m = 0;
    while (max_m < 8 && sm.pat[max_m] >= 0) ++max_m;
    unsigned long long my_b1 = 0ull, my_b2 = 0ull;
    if (max_m >= req_ng) {
      const int p0 = sm.pat[0];
      const int p1 = sm.pat[1];
      if (pref_hi >= req_ng) {
        for (int j = req_ng - 1 + tid; j < pref_hi; j += blockDim.x) {
          if (prefix[j] != p0) continue;
          if (prefix[j - 1] != p1) continue;
          int ng = 2;
          while (ng < max_m && j - ng >= 0 && prefix[j - ng] == sm.pat[ng]) ++ng;
          if (ng >= req_ng) {
            const unsigned long long sc = ((unsigned long long)ng << 32) | (unsigned int)j;
            ins2(my_b1, my_b2, sc);
          }
        }
      }
      const int hist_start = contiguous ? max(lo, req_ng - 1) : (lo + req_ng - 1);
      const int hist_min = contiguous ? 0 : lo;
      for (int j = hist_start + tid; j < P; j += blockDim.x) {
        if (hist[j & kPldHistMask13] != p0) continue;
        if (read_tok(j - 1) != p1) continue;
        int ng = 2;
        while (ng < max_m && j - ng >= hist_min && read_tok(j - ng) == sm.pat[ng]) ++ng;
        if (ng >= req_ng) {
          const unsigned long long sc = ((unsigned long long)ng << 32) | (unsigned int)j;
          ins2(my_b1, my_b2, sc);
        }
      }
    }
    reduce_top2(my_b1, my_b2, out1, out2);
  };

  // ---- Stage A: Depth-0 Agentic Copy Splice + DSpark Tail-Fill ----
  {
    unsigned long long d1 = 0ull, d2 = 0ull;
    search_dual_top2(0, 4, d1, d2);
    if (tid == 0 && d1 > 0ull) {
      const int ng1 = (int)(d1 >> 32);
      const int bj1 = (int)(d1 & 0xFFFFFFFFu);
      const int lim1 = min(max_tot, cont_end(bj1) - bj1);
      int m = 0;
      float base_conf = 0.f;
      float decay = decay_hi;
      const int ng2 = (d2 > 0ull) ? (int)(d2 >> 32) : 0;
      const bool valid_pair = (d2 > 0ull) && (ng2 >= min(ng1, 4));
      if (lim1 >= 1) {
        if (valid_pair) {
          const int bj2 = (int)(d2 & 0xFFFFFFFFu);
          const int lim_p = min(lim1, cont_end(bj2) - bj2);
          int agree = 0;
          while (agree < lim_p) {
            const int t1 = read_tok(bj1 + 1 + agree);
            const int t2 = read_tok(bj2 + 1 + agree);
            if (t1 < 0 || t1 != t2) break;
            ++agree;
          }
          if (agree >= 2) {
            m = agree;
            base_conf = (ng1 >= 6) ? 0.94f : ((ng1 >= 5) ? 0.90f : 0.84f);
            decay = decay_hi;
          } else if (ng1 >= 6 && ng1 >= ng2 + 2) {
            // Best hit is a strictly longer unique suffix than the second hit.
            const int cap_m = min(lim1, max_tot);
            while (m < cap_m && read_tok(bj1 + 1 + m) >= 0) ++m;
            base_conf = (ng1 >= 7) ? 0.90f : 0.86f;
            decay = scale_decay(0.93f);
          }
        } else if (ng1 >= 5) {
          const int cap_m = min(lim1, (ng1 >= 6) ? max_tot : min(max_tot, 10));
          while (m < cap_m && read_tok(bj1 + 1 + m) >= 0) ++m;
          base_conf = (ng1 >= 6) ? 0.90f : 0.80f;
          decay = scale_decay((ng1 >= 6) ? 0.94f : 0.88f);
        } else if (ng1 == 4 && (init_k == 0 || csurv[0] < 0.55f)) {
          const int cap_m = min(lim1, 5);
          while (m < cap_m && read_tok(bj1 + 1 + m) >= 0) ++m;
          base_conf = 0.76f;
          decay = scale_decay(0.86f);
        }
      }
      if (m >= 1) {
        // Walk while copy aligns with DSpark; at first divergence j < init_k, take copy only if
        // csurv_copy(j) = base_conf * pow(decay, j) > surv[j] (never degrade strong DSpark predictions).
        int div_j = -1;
        float sc_j = base_conf;
        for (int j = 0; j < m && j < init_k; ++j) {
          if (read_tok(bj1 + 1 + j) != drafts[j]) {
            div_j = j;
            break;
          }
          sc_j *= decay;
        }
        const bool copy_wins = (div_j < 0) || (sc_j > surv[div_j]);
        if (copy_wins) {
          float p = base_conf;
          for (int j = 0; j < m; ++j) {
            const int cj = read_tok(bj1 + 1 + j);
            ctok[j] = cj;
            csurv[j] = (j < init_k && cj == drafts[j]) ? fmaxf(surv[j], p) : p;
            p *= decay;
          }
          if (m < init_k) {
            // Tail-Fill: if copy ends at m < init_k AND aligns with DSpark (c[m-1] == drafts[m-1]),
            // keep DSpark's tail tokens m..init_k-1 (monotone survival); otherwise clear incompatible tail.
            if (ctok[m - 1] == drafts[m - 1]) {
              float prev_s = csurv[m - 1];
              for (int j = m; j < init_k; ++j) {
                ctok[j] = drafts[j];
                const float sj = fminf(surv[j], prev_s);
                csurv[j] = sj;
                prev_s = sj;
              }
              for (int j = init_k; j < buf_cap; ++j) ctok[j] = 0, csurv[j] = empty_surv;
            } else {
              for (int j = m; j < buf_cap; ++j) ctok[j] = 0, csurv[j] = empty_surv;
              sm.emitted = m;
              sm.d0_stop = 1;
            }
          } else {
            for (int j = m; j < buf_cap; ++j) ctok[j] = 0, csurv[j] = empty_surv;
            if (m > init_k) {
              sm.emitted = m - init_k;
              sm.d0_stop = 1;
            }
          }
        }
      }
    }
    __syncthreads();
  }

  // ---- Stage B: Post-base_k Dual-Window 20K Extension ----
  if (sm.d0_stop != 0 || init_k < 2 || max_tot <= init_k) return;

  const int max_ext_lim = max_tot - init_k;
  const float last_s = csurv[init_k - 1];
  const float trained_s = (init_k > kTrainedK) ? csurv[kTrainedK - 1] : 0.f;

  if (last_s >= pld_thresh) {
    unsigned long long b1 = 0ull, b2 = 0ull;
    search_dual_top2(init_k, 3, b1, b2);
    if (tid == 0 && b1 > 0ull) {
      const int ng1 = (int)(b1 >> 32);
      const int bj1 = (int)(b1 & 0xFFFFFFFFu);
      const int lim1 = min(max_ext_lim, cont_end(bj1) - bj1);
      int avail = 0;
      float decay = decay_hi;
      const int ng2 = (b2 > 0ull) ? (int)(b2 >> 32) : 0;
      const bool valid_pair = (b2 > 0ull) && (ng2 >= min(ng1, 4));
      if (lim1 >= 1) {
        if (valid_pair) {
          const int bj2 = (int)(b2 & 0xFFFFFFFFu);
          const int lim_p = min(lim1, cont_end(bj2) - bj2);
          int agree = 0;
          while (agree < lim_p) {
            const int t1 = read_tok(bj1 + 1 + agree);
            const int t2 = read_tok(bj2 + 1 + agree);
            if (t1 < 0 || t1 != t2) break;
            ++agree;
          }
          if (agree >= 2) {
            avail = agree;
            decay = decay_hi;
          } else if (ng1 >= 4 && ng1 > ng2) {
            const int cap_a = min((ng1 >= 6) ? max_ext_lim : 10, lim1);
            while (avail < cap_a && read_tok(bj1 + 1 + avail) >= 0) ++avail;
            decay = scale_decay((ng1 >= 6) ? 0.94f : 0.90f);
          }
        } else if (ng1 >= 4) {
          const int cap_a = min((ng1 >= 6) ? max_ext_lim : ((ng1 == 5) ? 12 : 6), lim1);
          while (avail < cap_a && read_tok(bj1 + 1 + avail) >= 0) ++avail;
          decay = scale_decay((ng1 >= 6) ? 0.94f : ((ng1 == 5) ? 0.92f : 0.89f));
        }
      }
      if (avail >= 3 || (avail == 2 && last_s >= 0.34f)) {
        float p = fmaxf(last_s, 0.25f);
        for (int q = 0; q < avail; ++q) {
          p *= decay;
          ctok[init_k + q] = read_tok(bj1 + 1 + q);
          csurv[init_k + q] = p;
        }
        sm.emitted = avail;
      }
    }
    __syncthreads();
    // 1-gap skip-gram consensus across dual window.
    if (sm.emitted == 0) {
      if (tid == 0) {
        const int take_k = min(init_k, 16);
        const int nh = 16 - take_k;
        for (int i = 0; i < nh; ++i) {
          const int pos = P - (nh - 1) + i;
          sm.ctx[i] = valid_pos(pos) ? read_tok(pos) : -1;
        }
        for (int i = 0; i < take_k; ++i) sm.ctx[nh + i] = ctok[init_k - take_k + i];
      }
      __syncthreads();
      const int tail0 = sm.ctx[15], tail1 = sm.ctx[14];
      unsigned long long sg1 = 0ull, sg2 = 0ull;
      if (tail0 >= 0) {
        for (int j = 12 + tid; j < pref_hi; j += blockDim.x) {
          if (prefix[j] != tail0) continue;
          const int tlen = (tail1 >= 0 && prefix[j - 1] == tail1) ? 2 : 1;
          int best_sc = 0;
          for (int c = 1; c <= 9 && (15 - tlen - c - 2) >= 0; ++c) {
            const int a0 = sm.ctx[15 - tlen - c];
            const int a1 = sm.ctx[15 - tlen - c - 1];
            const int a2 = sm.ctx[15 - tlen - c - 2];
            if ((a0 | a1 | a2) < 0) continue;
            for (int g = 1; g <= 12 && (j - tlen - g - 2) >= 0; ++g) {
              if (prefix[j - tlen - g] == a0 && prefix[j - tlen - g - 1] == a1 && prefix[j - tlen - g - 2] == a2) {
                best_sc = 6 + tlen;
                break;
              }
            }
            if (best_sc > 0) break;
          }
          if (best_sc > 0) {
            const unsigned long long sc = ((unsigned long long)best_sc << 32) | (unsigned int)j;
            ins2(sg1, sg2, sc);
          }
        }
        const int sg_min = contiguous ? 0 : lo;
        const int sg_start = contiguous ? max(lo, 12) : (lo + 12);
        for (int j = sg_start + tid; j < P; j += blockDim.x) {
          if (hist[j & kPldHistMask13] != tail0) continue;
          const int tlen = (tail1 >= 0 && read_tok(j - 1) == tail1) ? 2 : 1;
          int best_sc = 0;
          for (int c = 1; c <= 9 && (15 - tlen - c - 2) >= 0; ++c) {
            const int a0 = sm.ctx[15 - tlen - c];
            const int a1 = sm.ctx[15 - tlen - c - 1];
            const int a2 = sm.ctx[15 - tlen - c - 2];
            if ((a0 | a1 | a2) < 0) continue;
            for (int g = 1; g <= 12 && (j - tlen - g - 2) >= sg_min; ++g) {
              if (read_tok(j - tlen - g) == a0 && read_tok(j - tlen - g - 1) == a1 &&
                  read_tok(j - tlen - g - 2) == a2) {
                best_sc = 6 + tlen;
                break;
              }
            }
            if (best_sc > 0) break;
          }
          if (best_sc > 0) {
            const unsigned long long sc = ((unsigned long long)best_sc << 32) | (unsigned int)j;
            ins2(sg1, sg2, sc);
          }
        }
      }
      unsigned long long o1 = 0ull, o2 = 0ull;
      reduce_top2(sg1, sg2, o1, o2);
      if (tid == 0 && o1 > 0ull && o2 > 0ull) {
        const int bj1 = (int)(o1 & 0xFFFFFFFFu);
        const int bj2 = (int)(o2 & 0xFFFFFFFFu);
        const int lim = min(max_ext_lim, min(cont_end(bj1) - bj1, cont_end(bj2) - bj2));
        int agree = 0;
        while (agree < lim) {
          const int t1 = read_tok(bj1 + 1 + agree);
          const int t2 = read_tok(bj2 + 1 + agree);
          if (t1 < 0 || t1 != t2) break;
          ++agree;
        }
        if (agree >= 3 || (agree == 2 && last_s >= 0.45f)) {
          const float decay = scale_decay(0.94f);
          float p = fmaxf(last_s, 0.25f);
          for (int q = 0; q < agree; ++q) {
            p *= decay;
            ctok[init_k + q] = read_tok(bj1 + 1 + q);
            csurv[init_k + q] = p;
          }
          sm.emitted = agree;
        }
      }
    }
    __syncthreads();
    // 2-gram consensus across dual window.
    if (sm.emitted == 0) {
      unsigned long long n1 = 0ull, n2 = 0ull;
      search_dual_top2(init_k, 2, n1, n2);
      if (tid == 0 && n1 > 0ull && n2 > 0ull) {
        const int bj1 = (int)(n1 & 0xFFFFFFFFu);
        const int bj2 = (int)(n2 & 0xFFFFFFFFu);
        const int lim = min(max_ext_lim, min(cont_end(bj1) - bj1, cont_end(bj2) - bj2));
        int agree = 0;
        while (agree < lim) {
          const int t1 = read_tok(bj1 + 1 + agree);
          const int t2 = read_tok(bj2 + 1 + agree);
          if (t1 < 0 || t1 != t2) break;
          ++agree;
        }
        if (agree >= 3) {
          const float decay = scale_decay(0.92f);
          float p = fmaxf(last_s, 0.25f);
          for (int q = 0; q < agree; ++q) {
            p *= decay;
            ctok[init_k + q] = read_tok(bj1 + 1 + q);
            csurv[init_k + q] = p;
          }
          sm.emitted = agree;
        }
      }
    }
    __syncthreads();
    // Trim-back consensus when init_k > kTrainedK (e.g. 7 -> 6 or 5).
    if (sm.emitted == 0 && init_k > kTrainedK && trained_s >= 0.35f && last_s < 0.75f) {
      unsigned long long r1 = 0ull, r2 = 0ull;
      const int ek6 = init_k - 1;
      search_dual_top2(ek6, 3, r1, r2);
      if (tid == 0 && r1 > 0ull && r2 > 0ull) {
        const int ng1 = (int)(r1 >> 32), ng2 = (int)(r2 >> 32);
        if (ng2 >= min(ng1, 4)) {
          const int bj1 = (int)(r1 & 0xFFFFFFFFu), bj2 = (int)(r2 & 0xFFFFFFFFu);
          const int lim = min(max_tot - ek6, min(cont_end(bj1) - bj1, cont_end(bj2) - bj2));
          int agree = 0;
          while (agree < lim) {
            const int t1 = read_tok(bj1 + 1 + agree);
            const int t2 = read_tok(bj2 + 1 + agree);
            if (t1 < 0 || t1 != t2) break;
            ++agree;
          }
          if (agree >= 4) {
            float p = fmaxf(csurv[ek6 - 1], 0.30f);
            for (int q = 0; q < agree; ++q) {
              p *= decay_hi;
              ctok[ek6 + q] = read_tok(bj1 + 1 + q);
              csurv[ek6 + q] = p;
            }
            for (int q = ek6 + agree; q < buf_cap; ++q) ctok[q] = 0, csurv[q] = empty_surv;
            sm.emitted = agree;
          }
        }
      }
      __syncthreads();
      if (sm.emitted == 0) {
        unsigned long long k1 = 0ull, k2 = 0ull;
        search_dual_top2(kTrainedK, 3, k1, k2);
        if (tid == 0 && k1 > 0ull && k2 > 0ull) {
          const int ng1 = (int)(k1 >> 32), ng2 = (int)(k2 >> 32);
          if (ng2 >= min(ng1, 4)) {
            const int bj1 = (int)(k1 & 0xFFFFFFFFu), bj2 = (int)(k2 & 0xFFFFFFFFu);
            const int lim = min(max_tot - kTrainedK, min(cont_end(bj1) - bj1, cont_end(bj2) - bj2));
            int agree = 0;
            while (agree < lim) {
              const int t1 = read_tok(bj1 + 1 + agree);
              const int t2 = read_tok(bj2 + 1 + agree);
              if (t1 < 0 || t1 != t2) break;
              ++agree;
            }
            if (agree >= 5) {
              float p = fmaxf(trained_s, 0.30f);
              for (int q = 0; q < agree; ++q) {
                p *= decay_hi;
                ctok[kTrainedK + q] = read_tok(bj1 + 1 + q);
                csurv[kTrainedK + q] = p;
              }
              for (int q = kTrainedK + agree; q < buf_cap; ++q) ctok[q] = 0, csurv[q] = empty_surv;
              sm.emitted = agree;
            }
          }
        }
      }
    }
  } else if (init_k > kTrainedK && trained_s >= 0.45f && last_s < 0.25f) {
    unsigned long long b1 = 0ull, b2 = 0ull;
    search_dual_top2(kTrainedK, 4, b1, b2);
    if (tid == 0 && b1 > 0ull) {
      const int ng1 = (int)(b1 >> 32);
      const int bj1 = (int)(b1 & 0xFFFFFFFFu);
      const int lim1 = min(max_tot - kTrainedK, cont_end(bj1) - bj1);
      int avail = 0;
      if (lim1 >= 1) {
        if (b2 > 0ull) {
          const int bj2 = (int)(b2 & 0xFFFFFFFFu);
          const int lim_p = min(lim1, cont_end(bj2) - bj2);
          while (avail < lim_p) {
            const int t1 = read_tok(bj1 + 1 + avail);
            const int t2 = read_tok(bj2 + 1 + avail);
            if (t1 < 0 || t1 != t2) break;
            ++avail;
          }
        } else if (ng1 >= 5) {
          const int cap_a = min(max_tot - kTrainedK, lim1);
          while (avail < cap_a && read_tok(bj1 + 1 + avail) >= 0) ++avail;
        }
      }
      if (avail >= 2) {
        const float decay = scale_decay((ng1 >= 5) ? 0.94f : 0.88f);
        float p = trained_s;
        for (int q = 0; q < avail; ++q) {
          p *= decay;
          ctok[kTrainedK + q] = read_tok(bj1 + 1 + q);
          csurv[kTrainedK + q] = p;
        }
        for (int q = kTrainedK + avail; q < buf_cap; ++q) ctok[q] = 0, csurv[q] = empty_surv;
        sm.emitted = avail;
      }
    }
  }
}

// Consensus PLD extension (~0.005 ms on GPU): extends DSpark's base_k drafts (5 or 7) up to cap <= 15.
// pld_mode <= 12 (with allow_samp=0): preserves exact legacy greedy v12 behavior bit-for-bit.
// pld_mode >= 13: dispatches to Hybrid Copy+DSpark PLD v13 (20K dual-window, sampled T>0 unlock, depth-0 splice + tail-fill).
// Every extended draft is strictly verified by the exact target model: zero target quality change.
__global__ void __launch_bounds__(256, 2)
k_spec_pld_ext(const ops::StepIn* in, const ops::SpecState* ss, const int* drafts, const float* surv, int draft_rows,
               int dynL, int* ctok, float* csurv, int cap, const int* pld_hist_all, const int* pld_lo_all,
               const int* pld_prefix_all, const int* pld_prefix_len_all, const int* unit_to_slot, int nslots,
               int pld_mode, float pld_thresh, int allow_samp) {
  constexpr int kMask = kPldHistMask12;
  constexpr int kTrainedK = dspark::kDraftModel;  // 5
  __shared__ PldSmem sm;
  const int raw_u = in->slot[0];
  int sl = 0;
  if (unit_to_slot && raw_u >= 0 && raw_u < kMaxUnits) sl = unit_to_slot[raw_u];
  if (sl < 0 || sl >= nslots) sl = 0;
  const int* pld_hist = pld_hist_all + (size_t)sl * kPldHistCap;
  const int* pld_lo = pld_lo_all + sl;
  const int dr = (dynL > 0 && draft_rows > kTrainedK && ss->count - 1 < dynL) ? kTrainedK : draft_rows;
  const int base_k = min(dr, max(0, in->max_drafts));
  if (pld_mode >= 13) {
    const int eff_cap = (in->max_drafts > 0) ? cap : 0;
    const int* pref = pld_prefix_all ? (pld_prefix_all + (size_t)sl * kPldPrefixCap) : nullptr;
    const int plen = pld_prefix_len_all ? pld_prefix_len_all[sl] : 0;
    pld_ext_v13_block(sm, drafts, surv, base_k, eff_cap, ss->pos0 + ss->count, in->pos_end, in->samp[0].temperature,
                      allow_samp, pld_thresh, pld_hist, *pld_lo, pref, plen, ctok, csurv, 0.f);
    return;
  }
  const int tid = threadIdx.x;
  if (tid < kDecodeRows) {
    if (tid < base_k) {
      ctok[tid] = drafts[tid];
      csurv[tid] = surv[tid];
    } else {
      ctok[tid] = 0;
      csurv[tid] = 0.f;
    }
  }
  if (tid == 0) sm.emitted = 0;
  __syncthreads();
  const float temp = in->samp[0].temperature;
  const bool greedy = !(temp > 0.f);
  const bool pld_allowed = greedy || (allow_samp != 0);
  const float decay_hi = greedy ? 0.96f : fmaxf(0.80f, 0.94f - 0.12f * temp);
  auto scale_d = [&](float d_greedy) -> float {
    return greedy ? d_greedy : fmaxf(0.76f, d_greedy * (decay_hi / 0.96f));
  };
  const int P = ss->pos0 + ss->count;
  const bool adaptive = (pld_mode == 7);
  const bool consensus = (pld_mode >= 8 && pld_mode <= 12);
  const bool use_sg = (pld_mode >= 9 && pld_mode <= 12);
  const bool use_ng2 = (pld_mode >= 10 && pld_mode <= 12);
  const bool use_v11 = (pld_mode == 11);
  const bool use_v12 = (pld_mode == 12);
  const int min_ng = (adaptive || consensus) ? 3 : pld_mode;
  const bool can_ext = pld_allowed && pld_mode >= 4 && in->max_drafts > 0 && base_k >= 2 && cap > base_k &&
                       (P + base_k + 1 < in->pos_end);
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

  auto reduce_top2 = [&](unsigned long long my_b1, unsigned long long my_b2, unsigned long long& out1,
                         unsigned long long& out2) {
    for (int o = 16; o > 0; o >>= 1) {
      const unsigned long long o1 = __shfl_xor_sync(0xffffffffu, my_b1, o);
      const unsigned long long o2 = __shfl_xor_sync(0xffffffffu, my_b2, o);
      ins2(my_b1, my_b2, o1);
      ins2(my_b1, my_b2, o2);
    }
    if ((tid & 31) == 0) {
      sm.b1[tid >> 5] = my_b1;
      sm.b2[tid >> 5] = my_b2;
    }
    __syncthreads();
    out1 = 0ull;
    out2 = 0ull;
    if (tid == 0) {
      for (int w = 0; w < 8; ++w) {
        ins2(out1, out2, sm.b1[w]);
        ins2(out1, out2, sm.b2[w]);
      }
    }
  };

  auto search_suffix_top2 = [&](int end_k, int req_ng, unsigned long long& out1, unsigned long long& out2) {
    unsigned long long my_b1 = 0ull, my_b2 = 0ull;
    const int max_m = min(end_k + 1, 8);
    int pat[8];
    for (int i = 0; i < end_k && i < 8; ++i) pat[i] = ctok[end_k - 1 - i];
    if (end_k < 8) pat[end_k] = pld_hist[P & kMask];
    const int lo = max(*pld_lo, P - 4096);
    for (int j = lo + req_ng - 1 + tid; j < P; j += blockDim.x) {
      if (pld_hist[j & kMask] != pat[0]) continue;
      if (pld_hist[(j - 1) & kMask] != pat[1]) continue;
      int ng = 2;
      while (ng < max_m && pld_hist[(j - ng) & kMask] == pat[ng]) ++ng;
      if (ng >= req_ng) {
        const unsigned long long sc = ((unsigned long long)ng << 32) | (unsigned int)j;
        ins2(my_b1, my_b2, sc);
      }
    }
    reduce_top2(my_b1, my_b2, out1, out2);
  };

  if (csurv[base_k - 1] >= pld_thresh) {
    unsigned long long b1 = 0ull, b2 = 0ull;
    search_suffix_top2(base_k, min_ng, b1, b2);
    if (tid == 0 && b1 > 0ull) {
      const int ng1 = (int)(b1 >> 32);
      const int bj1 = (int)(b1 & 0xFFFFFFFFu);
      const int max_lim = min(min(cap - base_k, P - bj1), in->pos_end - 1 - (P + base_k));
      if (consensus) {
        int avail = 0;
        float decay = scale_d(0.96f);
        const int ng2 = (b2 > 0ull) ? (int)(b2 >> 32) : 0;
        const bool valid_pair = (b2 > 0ull) && (ng2 >= min(ng1, 4));
        if (valid_pair) {
          const int bj2 = (int)(b2 & 0xFFFFFFFFu);
          const int lim = min(max_lim, P - bj2);
          int agree = 0;
          while (agree < lim && pld_hist[(bj1 + 1 + agree) & kMask] == pld_hist[(bj2 + 1 + agree) & kMask]) ++agree;
          if (agree >= 2) {
            avail = agree;
            decay = scale_d(0.96f);
          } else if (ng1 >= 6 && ng2 < 5) {
            avail = min(5, max_lim);
            decay = scale_d(0.92f);
          }
        } else if (ng1 >= 5) {
          avail = min((ng1 >= 6) ? 6 : 4, max_lim);
          decay = scale_d((ng1 >= 6) ? 0.94f : 0.90f);
        } else if (use_v11 && b2 == 0ull && ng1 == 4 && csurv[base_k - 1] >= 0.45f) {
          avail = min(4, max_lim);
          decay = scale_d(0.88f);
        }
        if (avail >= 3 || (avail == 2 && csurv[base_k - 1] >= 0.40f)) {
          float p = fmaxf(csurv[base_k - 1], 0.25f);
          for (int q = 0; q < avail; ++q) {
            p *= decay;
            ctok[base_k + q] = pld_hist[(bj1 + 1 + q) & kMask];
            csurv[base_k + q] = p;
          }
          sm.emitted = avail;
        }
      } else {
        const bool ok_ng = !adaptive || ng1 >= 4 || (csurv[base_k - 1] >= fmaxf(pld_thresh, 0.40f));
        if (ok_ng) {
          int max_ext = cap - base_k;
          if (adaptive) {
            if (ng1 == 3) max_ext = min(max_ext, 4);
            else if (ng1 == 4) max_ext = min(max_ext, 6);
          }
          const int avail = min(max_ext, max_lim);
          if (avail >= 1) {
            const float decay = scale_d((ng1 >= 6) ? 0.96f : ((ng1 == 5) ? 0.92f : ((ng1 == 4) ? 0.85f : 0.78f)));
            float p = csurv[base_k - 1];
            for (int q = 0; q < avail; ++q) {
              p *= decay;
              ctok[base_k + q] = pld_hist[(bj1 + 1 + q) & kMask];
              csurv[base_k + q] = p;
            }
            sm.emitted = avail;
          }
        }
      }
    }
    __syncthreads();
    if (use_sg && sm.emitted == 0) {
      int ctx[16];
      const int nh = 16 - base_k;
      for (int i = 0; i < nh; ++i) ctx[i] = pld_hist[(P - (nh - 1) + i) & kMask];
      for (int i = 0; i < base_k; ++i) ctx[nh + i] = ctok[i];
      const int tail0 = ctx[15], tail1 = ctx[14];
      const int lo = max(*pld_lo, P - 4096);
      unsigned long long sg1 = 0ull, sg2 = 0ull;
      for (int j = lo + 12 + tid; j < P; j += blockDim.x) {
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
        if (best_sc > 0) {
          const unsigned long long sc = ((unsigned long long)best_sc << 32) | (unsigned int)j;
          ins2(sg1, sg2, sc);
        }
      }
      unsigned long long o1 = 0ull, o2 = 0ull;
      reduce_top2(sg1, sg2, o1, o2);
      if (tid == 0 && o1 > 0ull && o2 > 0ull) {
        const int bj1 = (int)(o1 & 0xFFFFFFFFu);
        const int bj2 = (int)(o2 & 0xFFFFFFFFu);
        const int lim = min(min(min(cap - base_k, P - bj1), P - bj2), in->pos_end - 1 - (P + base_k));
        int agree = 0;
        while (agree < lim && pld_hist[(bj1 + 1 + agree) & kMask] == pld_hist[(bj2 + 1 + agree) & kMask]) ++agree;
        if (agree >= 3 || (agree == 2 && csurv[base_k - 1] >= 0.45f)) {
          const float decay = scale_d(0.94f);
          float p = fmaxf(csurv[base_k - 1], 0.25f);
          for (int q = 0; q < agree; ++q) {
            p *= decay;
            ctok[base_k + q] = pld_hist[(bj1 + 1 + q) & kMask];
            csurv[base_k + q] = p;
          }
          sm.emitted = agree;
        }
      }
    }
    __syncthreads();
    if (use_ng2 && sm.emitted == 0) {
      unsigned long long n1 = 0ull, n2 = 0ull;
      search_suffix_top2(base_k, 2, n1, n2);
      if (tid == 0 && n1 > 0ull && n2 > 0ull) {
        const int bj1 = (int)(n1 & 0xFFFFFFFFu);
        const int bj2 = (int)(n2 & 0xFFFFFFFFu);
        const int lim = min(min(min(cap - base_k, P - bj1), P - bj2), in->pos_end - 1 - (P + base_k));
        int agree = 0;
        while (agree < lim && pld_hist[(bj1 + 1 + agree) & kMask] == pld_hist[(bj2 + 1 + agree) & kMask]) ++agree;
        if (agree >= 3) {
          const float decay = scale_d(0.92f);
          float p = fmaxf(csurv[base_k - 1], 0.25f);
          for (int q = 0; q < agree; ++q) {
            p *= decay;
            ctok[base_k + q] = pld_hist[(bj1 + 1 + q) & kMask];
            csurv[base_k + q] = p;
          }
          sm.emitted = agree;
        }
      }
    }
    __syncthreads();
    if (use_v12 && sm.emitted == 0 && base_k > kTrainedK && csurv[kTrainedK - 1] >= 0.35f &&
        csurv[base_k - 1] < 0.75f) {
      unsigned long long r1 = 0ull, r2 = 0ull;
      const int ek6 = base_k - 1;
      search_suffix_top2(ek6, 3, r1, r2);
      if (tid == 0 && r1 > 0ull && r2 > 0ull) {
        const int ng1 = (int)(r1 >> 32), ng2 = (int)(r2 >> 32);
        if (ng2 >= min(ng1, 4)) {
          const int bj1 = (int)(r1 & 0xFFFFFFFFu), bj2 = (int)(r2 & 0xFFFFFFFFu);
          const int lim = min(min(min(cap - ek6, P - bj1), P - bj2), in->pos_end - 1 - (P + ek6));
          int agree = 0;
          while (agree < lim && pld_hist[(bj1 + 1 + agree) & kMask] == pld_hist[(bj2 + 1 + agree) & kMask]) ++agree;
          if (agree >= 4) {
            const float decay = scale_d(0.96f);
            float p = fmaxf(csurv[ek6 - 1], 0.30f);
            for (int q = 0; q < agree; ++q) {
              p *= decay;
              ctok[ek6 + q] = pld_hist[(bj1 + 1 + q) & kMask];
              csurv[ek6 + q] = p;
            }
            for (int q = ek6 + agree; q < kDecodeRows; ++q) csurv[q] = 0.f;
            sm.emitted = agree;
          }
        }
      }
      __syncthreads();
      if (sm.emitted == 0) {
        unsigned long long k1 = 0ull, k2 = 0ull;
        search_suffix_top2(kTrainedK, 3, k1, k2);
        if (tid == 0 && k1 > 0ull && k2 > 0ull) {
          const int ng1 = (int)(k1 >> 32), ng2 = (int)(k2 >> 32);
          if (ng2 >= min(ng1, 4)) {
            const int bj1 = (int)(k1 & 0xFFFFFFFFu), bj2 = (int)(k2 & 0xFFFFFFFFu);
            const int lim = min(min(min(cap - kTrainedK, P - bj1), P - bj2), in->pos_end - 1 - (P + kTrainedK));
            int agree = 0;
            while (agree < lim && pld_hist[(bj1 + 1 + agree) & kMask] == pld_hist[(bj2 + 1 + agree) & kMask]) ++agree;
            if (agree >= 5) {
              const float decay = scale_d(0.96f);
              float p = fmaxf(csurv[kTrainedK - 1], 0.30f);
              for (int q = 0; q < agree; ++q) {
                p *= decay;
                ctok[kTrainedK + q] = pld_hist[(bj1 + 1 + q) & kMask];
                csurv[kTrainedK + q] = p;
              }
              for (int q = kTrainedK + agree; q < kDecodeRows; ++q) csurv[q] = 0.f;
              sm.emitted = agree;
            }
          }
        }
      }
    }
    __syncthreads();
    if (use_v11 && sm.emitted == 0 && base_k > kTrainedK && csurv[kTrainedK - 1] >= 0.55f &&
        csurv[base_k - 1] < 0.40f) {
      unsigned long long r1 = 0ull, r2 = 0ull;
      search_suffix_top2(kTrainedK, 4, r1, r2);
      if (tid == 0 && r1 > 0ull && r2 > 0ull) {
        const int bj1 = (int)(r1 & 0xFFFFFFFFu), bj2 = (int)(r2 & 0xFFFFFFFFu);
        const int lim = min(min(min(cap - kTrainedK, P - bj1), P - bj2), in->pos_end - 1 - (P + kTrainedK));
        int agree = 0;
        while (agree < lim && pld_hist[(bj1 + 1 + agree) & kMask] == pld_hist[(bj2 + 1 + agree) & kMask]) ++agree;
        if (agree >= 3) {
          const float decay = scale_d(0.95f);
          float p = csurv[kTrainedK - 1];
          for (int q = 0; q < agree; ++q) {
            p *= decay;
            ctok[kTrainedK + q] = pld_hist[(bj1 + 1 + q) & kMask];
            csurv[kTrainedK + q] = p;
          }
          for (int q = kTrainedK + agree; q < kDecodeRows; ++q) csurv[q] = 0.f;
          sm.emitted = agree;
        }
      }
    }
  } else if ((adaptive || consensus) && base_k > kTrainedK && csurv[kTrainedK - 1] >= 0.45f &&
             csurv[base_k - 1] < 0.25f) {
    unsigned long long b1 = 0ull, b2 = 0ull;
    search_suffix_top2(kTrainedK, 4, b1, b2);
    if (tid == 0 && b1 > 0ull) {
      const int ng1 = (int)(b1 >> 32);
      const int bj1 = (int)(b1 & 0xFFFFFFFFu);
      const int max_lim = min(min(cap - kTrainedK, P - bj1), in->pos_end - 1 - (P + kTrainedK));
      int avail = 0;
      if (consensus && b2 > 0ull) {
        const int bj2 = (int)(b2 & 0xFFFFFFFFu);
        const int lim = min(max_lim, P - bj2);
        while (avail < lim && pld_hist[(bj1 + 1 + avail) & kMask] == pld_hist[(bj2 + 1 + avail) & kMask]) ++avail;
      } else if (!consensus || ng1 >= 5) {
        const int max_ext = (ng1 >= 5) ? (cap - kTrainedK) : min(cap - kTrainedK, 6);
        avail = min(max_ext, max_lim);
      }
      if (avail >= 2) {
        const float decay = scale_d((ng1 >= 5) ? 0.94f : 0.88f);
        float p = csurv[kTrainedK - 1];
        for (int q = 0; q < avail; ++q) {
          p *= decay;
          ctok[kTrainedK + q] = pld_hist[(bj1 + 1 + q) & kMask];
          csurv[kTrainedK + q] = p;
        }
        for (int q = kTrainedK + avail; q < kDecodeRows; ++q) csurv[q] = 0.f;
        sm.emitted = avail;
      }
    }
  }
}

// Phase 4A: Multi-session GPU PLD v13 for batch spec steps (gridDim.x = sp.bents, blockDim.x = 256).
// Each CTA k processes session k independently using ONLY its own slot's pld_prefix[sl] + pld_hist[sl],
// respecting cap_k = min(ops::kDrafts, in->scap[k]) and in->spos_end[k], with zero CPU-GPU sync.
__global__ void __launch_bounds__(256, 2)
k_spec_pld_ext_batch(const ops::StepIn* in, const ops::SpecState* ss, const int* tok0, int tok_stride,
                     const float* surv0, int surv_stride, int draft_rows_b, int* btok, float* bsurv,
                     const int* pld_hist_all, const int* pld_lo_all, const int* pld_prefix_all,
                     const int* pld_prefix_len_all, const int* unit_to_slot, int nslots, int pld_mode,
                     float pld_thresh, int allow_samp, int out_stride = kDecodeRows) {
  __shared__ PldSmem sm;
  const int k = blockIdx.x;
  if (k >= ops::kMaxSess || k >= in->nsess || !in->sess_on[k]) return;
  const int raw_u = in->sess_slot[k];
  int sl = k;
  if (unit_to_slot && raw_u >= 0 && raw_u < kMaxUnits) sl = unit_to_slot[raw_u];
  if (sl < 0 || sl >= nslots) sl = (nslots > 0) ? (k % nslots) : 0;
  const int cap_k = min(out_stride - 1, max(0, in->scap[k]));
  const int base_k = min(draft_rows_b, cap_k);
  const int P = ss[k].pos0 + ss[k].count;
  const int* hist = pld_hist_all + (size_t)sl * kPldHistCap;
  const int lo = pld_lo_all[sl];
  const int* pref = pld_prefix_all ? (pld_prefix_all + (size_t)sl * kPldPrefixCap) : nullptr;
  const int plen = pld_prefix_len_all ? pld_prefix_len_all[sl] : 0;
  (void)pld_mode;
  pld_ext_v13_block(sm, tok0 + k * tok_stride, surv0 + k * surv_stride, base_k, cap_k, P, in->spos_end[k],
                    in->samp[k].temperature, allow_samp, pld_thresh, hist, lo, pref, plen, btok + k * out_stride,
                    bsurv + k * out_stride, -1.f, out_stride);
}

// After the draft pass: the drafts the next step verifies, by the gate (ops.h; at most max_drafts or ext_cap
// for PLD, its rows below pos_end); then the step is published.
__global__ void k_spec_next(const ops::StepIn* in, ops::SpecState* ss, const int* drafts, const float* surv,
                            ops::SampleOut* outs, const float* cf, int ext_cap, float ext_thresh, StepMs16 ms16,
                            int draft_rows, int dynL, int allow_samp = 0, int pld_v13 = 0, int defer_pub = 0) {
  if (threadIdx.x != 0) return;
  ops::SampleOut& o = outs[in->step % ops::kOutSlots];
  const int P = ss->pos0 + ss->count;
  const bool greedy = !(in->samp[0].temperature > 0.f);
  const bool pld_ok = greedy || (allow_samp != 0);
  const int dr = (dynL > 0 && draft_rows > dspark::kDraftModel && ss->count - 1 < dynL) ? dspark::kDraftModel : draft_rows;
  const int base_k = min(dr, max(0, in->max_drafts));
  const int raw_cap = (in->max_drafts > 0 && pld_ok && ext_cap > base_k) ? ext_cap : min(ops::kDrafts, in->max_drafts);
  const int maxk = min(min(raw_cap, kDecodeRows - 1), in->pos_end - 1 - P);
  int k = 0;
  if (ext_cap > base_k && pld_ok && ms16.mode == 1) {
    float e = 1.f, best = 1.f / ms16.ms[0];
    for (int n = 1; n <= maxk; ++n) {
      if (surv[n - 1] <= 0.f) break;
      e += surv[n - 1];
      const float r = e / ms16.ms[n];
      if (r > best) best = r, k = n;
    }
  } else if (ext_cap > base_k && pld_ok && ms16.mode == 2) {
    const int base_max = min(maxk, base_k);
    while (k < base_max && surv[k] >= in->thresh && (!pld_v13 || surv[k] > 0.f)) ++k;
    if (k == base_k && maxk > base_k && surv[base_k] > 0.f) {
      float e = 1.f;
      for (int j = 0; j < base_k; ++j) e += surv[j];
      float best = e / ms16.ms[base_k];
      for (int n = base_k + 1; n <= maxk; ++n) {
        if (surv[n - 1] <= 0.f) break;
        e += surv[n - 1];
        const float r = e / ms16.ms[n];
        if (r > best) best = r, k = n;
      }
    }
  } else if (in->gate == ops::kGateRatio) {
    // a step emits 1 + its accepted drafts, and d_1 .. d_n are all accepted with probability survival[n - 1]
    const int base_max = min(maxk, base_k);
    float e = 1.f, best = 1.f / in->step_ms[0];
    for (int n = 1; n <= base_max; ++n) {
      if (pld_v13 && !(surv[n - 1] > 0.f)) break;
      e += surv[n - 1];
      const float r = e / in->step_ms[n];
      if (r > best) best = r, k = n;
    }
    if ((pld_v13 ? (k == base_max || k == base_k) : (k == base_k)) && maxk > k) {
      const float th2 = ext_thresh >= 0.f ? ext_thresh : 0.15f;
      while (k < maxk && surv[k] >= th2 && (!pld_v13 || surv[k] > 0.f)) ++k;
    }
  } else if (in->gate == ops::kGateMarginal) {
    const int base_max = min(maxk, base_k);
    while (k < base_max && surv[k] >= in->thresh * (in->step_ms[k + 1] - in->step_ms[k]) && (!pld_v13 || surv[k] > 0.f))
      ++k;
    if ((pld_v13 ? (k == base_max || k == base_k) : (k == base_k)) && maxk > k) {
      const float th2 = ext_thresh >= 0.f ? ext_thresh : in->thresh * (in->step_ms[min(base_k, ops::kDrafts)] - in->step_ms[max(0, min(base_k, ops::kDrafts) - 1)]);
      while (k < maxk && surv[k] >= th2 && (!pld_v13 || surv[k] > 0.f)) ++k;
    }
  } else if (in->gate == ops::kGateNet) {
    const int base_max = min(maxk, base_k);
    const float lam = in->thresh;
    float e = 1.f;
    float best_net = e - lam * in->step_ms[0];
    float prev_v = 1.f;
    for (int n = 1; n <= base_max; ++n) {
      if (pld_v13 && !(surv[n - 1] > 0.f)) break;
      float v = surv[n - 1];
      if (!(v >= 0.f)) v = 0.f;
      if (v > prev_v) v = prev_v;
      prev_v = v;
      e += v;
      const float net = e - lam * in->step_ms[n];
      if (net > best_net) best_net = net, k = n;
    }
    if ((pld_v13 ? (k == base_max || k == base_k) : (k == base_k)) && maxk > k) {
      const float th2 = ext_thresh >= 0.f ? ext_thresh : 0.15f;
      while (k < maxk && surv[k] >= th2 && (!pld_v13 || surv[k] > 0.f)) ++k;
    }
  } else {
    while (k < maxk) {
      if (pld_v13 && !(surv[k] > 0.f)) break;
      const float th = (k >= base_k && ext_thresh >= 0.f) ? ext_thresh : in->thresh;
      if (!(surv[k] >= th)) break;
      ++k;
    }
  }
  ss->next_rows = 1 + k;
  ss->next_pos0 = P;
  ss->next_tok[0] = ss->bonus;
  for (int j = 1; j < kMaxRows; ++j) ss->next_tok[j] = j <= k ? drafts[j - 1] : 0;
  ss->next_tree.on = 0;
  o.next_rows = 1 + k;
  o.next_pos0 = P;
  o.tree_on = 0;
  for (int j = 0; j < 8; ++j) o.tree_parent[j] = (int8_t)(j - 1);
  for (int j = 0; j < kMaxRows; ++j) o.next_tok[j] = ss->next_tok[j];
  for (int j = 0; j < ops::kDrafts; ++j) o.drafts[j] = drafts[j], o.survival[j] = surv[j];
  if (cf)
    for (int j = 0; j < 16; ++j) o.cf[j] = cf[j];
  if (!defer_pub) {
    __threadfence_system();
    st_release_sys_u32(&o.seq, in->step + 1);
  }
}

// ---- B3: the batch spec step (docs/batching.md), drafts across sessions ----------------------------
// The batch step's input (as k_spec_in), its rows laid out on the device: the entries on (sess_on) in
// entry order, each its rows (a verify step: the rows the step before chose for it, its bonus token then
// its drafts; a given step: the host's one row per entry), with its slot in slot[] and its entry index
// in sess[]; row0[k] entry k's first row; stab the entries' slot tables (every entry of entry k's its
// slot); bent and pstab the draft passes' compact list and slot tables (spec_batch_passes); then the
// switch's value (the row count - 1), each entry's if (on or not), the passes' switch (the entries on - 1)
// and the check ifs' (--bgraph-check; as the entries').
struct IfHandles {
  cudaGraphConditionalHandle h[ops::kMaxSess];
  int n;  // entries with an if node (the batch graph's bents); the others' handles do not exist
};
__global__ void k_spec_in_batch(const ops::StepIn* ring, uint32_t* counter, const ops::SpecState* ss, ops::StepIn* d,
                                int* row0, int* stab, int* bent, int* pstab, cudaGraphConditionalHandle hsw,
                                int has_hhead, cudaGraphConditionalHandle h_head, int total_bodies, int cert_bodies,
                                int cert_sampled, int cert_mode2, uint32_t* cert_active, uint32_t* cert_fb_flag,
                                uint8_t* skip_ix_d, uint32_t* tetris_valid_taps, IfHandles hif,
                                cudaGraphConditionalHandle hpass, IfHandles hchk, int ndb, int xmask, int xbase,
                                int cgm) {
  constexpr int n = sizeof(ops::StepIn) / 4;
  const uint32_t slot = *counter % ops::kInSlots;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    reinterpret_cast<uint32_t*>(d)[i] = reinterpret_cast<const volatile uint32_t*>(ring + slot)[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    if (d->spec == ops::kSpecVerify) ops::spec_batch_layout(*d, ss, row0);  // spec_batch.h
    else ops::spec_batch_row0(*d, row0);  // a given step: the host's layout, one row per entry on
    for (int k = 0; k < ops::kMaxSess; ++k)
      for (int j = 0; j < dspark::kMaxAcc; ++j) stab[k * dspark::kMaxAcc + j] = d->sess_slot[k];
    const int S = ops::spec_batch_passes(*d, bent, pstab, ndb);
    *counter += 1;
    int body = ops::spec_body(d->rows);  // wide64: a bucket's body past kDecodeRows
    // copy drafts (DSGB10_EXACT_SOLO): a wide step of ONE entry's rows (a copy step) takes its bucket's exact body
    if (cgm) {  // the copy graph: bodies 0 .. xbase - 1 run 1 .. xbase rows, then the exact buckets of the mask
      if (d->rows <= xbase) {
        body = d->rows - 1;
      } else {  // the smallest exact bucket that holds the rows (the layout keeps a copy step to those: copy_fit)
        int bi = d->rows > kDecodeRows ? body - kDecodeRows : 0, top = 0;
        for (int i = 0; i < ops::kNumWideBuckets; ++i)
          if ((xmask >> i) & 1) top = i;
        while (bi < top && !((xmask >> bi) & 1)) ++bi;
        if (bi > top) bi = top;
        int j = 0;
        for (int i = 0; i < bi; ++i) j += (xmask >> i) & 1;
        body = xbase + j;
      }
    } else if (xmask && S == 1 && d->rows > kDecodeRows && ((xmask >> (body - kDecodeRows)) & 1)) {
      int j = 0;
      for (int i = 0; i < body - kDecodeRows; ++i) j += (xmask >> i) & 1;
      body = xbase + j;
    }
    bool ok = false;
    if (cert_bodies > 0 && body < cert_bodies && d->rows >= 1 && d->rows <= cert_bodies) {
      ok = true;
      for (int r = 0; ok && r < d->rows; ++r) {
        const ops::StepSamp& sp = d->samp[min(max(d->sess[r], 0), ops::kMaxSess - 1)];
        ok = ops::cert_row_ok(sp, cert_sampled != 0, cert_mode2 != 0);
      }
    }
    if (cert_active) *cert_active = ok ? 1u : 0u;
    if (cert_fb_flag) *cert_fb_flag = 0u;
    if (skip_ix_d) {
      int mp = 0;
      for (int r = 0; r < d->rows; ++r) mp = max(mp, d->pos[r]);
      skip_ix_d[0] = (uint8_t)(mp <= 511);   // ratio=1: (mp+1)/1 <= 512 (kIdxTopk)
      skip_ix_d[1] = (uint8_t)(mp <= 1024);  // ratio=2: (mp+1)/2 <= 512 (kIdxTopk)
    }
    if (tetris_valid_taps) *tetris_valid_taps = 0u;
    cudaGraphSetConditional(hsw, (unsigned)body);
    if (has_hhead) cudaGraphSetConditional(h_head, ok ? (unsigned)(total_bodies + body) : (unsigned)body);
    for (int k = 0; k < hif.n; ++k) cudaGraphSetConditional(hif.h[k], d->sess_on[k] ? 1u : 0u);
    cudaGraphSetConditional(hpass, (unsigned)(S - 1));
    for (int k = 0; k < hchk.n; ++k) cudaGraphSetConditional(hchk.h[k], d->sess_on[k] ? 1u : 0u);
  }
}

// MoE-TETRIS (DSGB10_TETRIS=1): strictly causal commit of ONLY accepted/committed rows (TVD=0.0, BINV=1).
__global__ void __launch_bounds__(32)
k_tetris_commit_solo(const ops::StepIn* in, const ops::SpecState* ss, tetris::TetrisSlotState* states,
                     const tetris::TetrisStepMasks* masks, int nstates) {
  if (threadIdx.x != 0) return;
  const int sl = in->slot[0];
  if (sl < 0 || sl >= nstates) return;
  tetris::tetris_commit_slot(states[sl], masks->masks, 0, ss->count, masks->valid_taps);
}

__global__ void __launch_bounds__(32)
k_tetris_commit_batch(const ops::StepIn* in, const ops::SpecState* ss, const int* row0,
                      tetris::TetrisSlotState* states, const tetris::TetrisStepMasks* masks, int nstates) {
  const int k = threadIdx.x;
  if (k >= ops::kMaxSess || k >= in->nsess || !in->sess_on[k]) return;
  const int sl = in->sess_slot[k];
  if (sl < 0 || sl >= nstates) return;
  tetris::tetris_commit_slot(states[sl], masks->masks, row0[k], ss[k].count, masks->valid_taps);
}

// Early verified token publisher when DSGB10_VERIFIED_PUBLISH > 0 and DSGB10_BATCH_ACC == 0.
__global__ void k_ver_pub(const ops::StepIn* in, uint32_t* ver_seq) {
  if (threadIdx.x != 0) return;
  __threadfence_system();
  st_release_sys_u32(ver_seq + (in->step % ops::kOutSlots) * 16, in->step + 1);
}

// Batched accept prep for spec_batch_graph: updates bstart[k] for all active entries, compacts all
// accepted rows into ab_src/pos/slot (<= kMaxRows), populates the first chunk (8, 16, 64, or 128 rows),
// and drives h_acc_sw / h_acc_wh.
__global__ void k_accept_batch_init(const ops::StepIn* in, const ops::SpecState* ss, const int* row0, int* bstart,
                                    int* ab_src, int* ab_pos, int* ab_slot, int* ab_csrc, int* ab_cpos, int* ab_cslot,
                                    int* ab_meta, cudaGraphConditionalHandle h_acc_sw,
                                    cudaGraphConditionalHandle h_acc_wh, uint32_t* ver_seq) {
  if (threadIdx.x != 0) return;
  if (ver_seq) {
    __threadfence_system();
    st_release_sys_u32(ver_seq + (in->step % ops::kOutSlots) * 16, in->step + 1);
  }
  int N = 0;
  for (int k = 0; k < ops::kMaxSess && k < in->nsess; ++k) {
    if (!in->sess_on[k]) continue;
    const int cnt = ss[k].count;
    const int p0 = ss[k].pos0;
    bstart[k] = p0 + cnt - 1;
    const int r0 = row0[k];
    const int sl = in->sess_slot[k];
    for (int j = 0; j < cnt && N < kMaxRows; ++j) {
      ab_src[N] = r0 + j;
      ab_pos[N] = p0 + j;
      ab_slot[N] = sl;
      ++N;
    }
  }
  const int cap0 = N <= 8 ? 8 : (N <= 16 ? 16 : (N <= 64 ? 64 : 128));
  const int c0 = min(N, cap0);
  for (int i = 0; i < cap0; ++i) {
    ab_csrc[i] = i < c0 ? ab_src[i] : 0;
    ab_cpos[i] = i < c0 ? ab_pos[i] : -1;
    ab_cslot[i] = i < c0 ? ab_slot[i] : 0;
  }
  ab_meta[0] = N;
  ab_meta[1] = c0;
  ab_meta[2] = c0;
  cudaGraphSetConditional(h_acc_sw, N <= 8 ? 0u : (N <= 16 ? 1u : (N <= 64 ? 2u : 3u)));
  cudaGraphSetConditional(h_acc_wh, c0 < N ? 1u : 0u);
}

__global__ void k_accept_batch_next(const int* ab_src, const int* ab_pos, const int* ab_slot, int* ab_csrc,
                                    int* ab_cpos, int* ab_cslot, int* ab_meta, cudaGraphConditionalHandle h_acc_wh) {
  if (threadIdx.x != 0) return;
  const int N = ab_meta[0], off = ab_meta[1];
  const int c = min(128, max(0, N - off));
  for (int i = 0; i < 128; ++i) {
    ab_csrc[i] = i < c ? ab_src[off + i] : 0;
    ab_cpos[i] = i < c ? ab_pos[off + i] : -1;
    ab_cslot[i] = i < c ? ab_slot[off + i] : 0;
  }
  ab_meta[1] = off + c;
  ab_meta[2] = c;
  cudaGraphSetConditional(h_acc_wh, off + c < N ? 1u : 0u);
}

// Select active sessions that can actually use draft proposals (maxk > 0) after accept updates SpecState.
// Populates compact bent/pstab tables and sets hpass = Sd (0 = empty no-draft body, 1..bents = draft passes).
__global__ void k_spec_draft_select(const ops::StepIn* in, const ops::SpecState* ss, int* bent, int* pstab,
                                    cudaGraphConditionalHandle hpass, int ndb, int skip_zero) {
  if (threadIdx.x != 0) return;
  const int ns = min(max(in->nsess, 1), ops::kMaxSess);
  int Sd = 0;
  for (int k = 0; k < ns; ++k) {
    if (!in->sess_on[k]) continue;
    if (skip_zero) {
      const int P = ss[k].pos0 + ss[k].count;
      const int maxk = max(0, min(min(ops::kDrafts, in->scap[k]), in->spos_end[k] - 1 - P));
      if (maxk <= 0) continue;
    }
    bent[Sd] = k;
    const int sl = in->sess_slot[k];
    for (int j = 0; j < ndb; ++j) pstab[Sd * ndb + j] = sl;
    ++Sd;
  }
  cudaGraphSetConditional(hpass, (unsigned)Sd);
}

// After the draft pass over the entries: each entry k on, the drafts its rows of the next step verify,
// by the gate (ops.h) under its own cap (scap[k]), position bound (spos_end[k]) and threshold
// (sthresh[k]): k_spec_next's choice, for its rows alone. Into its spec state (the next step's layout)
// and the step's SampleOut (next_s*[k]). A thread per entry; an entry off keeps its state (the host
// ignores it). tok0 / surv0: entry 0's drafts and survival in the draft module's batch results, entry
// k's a stride on.
__global__ void k_spec_gate_batch_all(const ops::StepIn* in, ops::SpecState* ss, const int* tok0, int tok_stride,
                                      const float* surv0, int surv_stride, ops::SampleOut* outs,
                                      const tetris::TetrisSlotState* tetris_states = nullptr,
                                      tetris::TetrisParams tetris_params = {}, int tetris_nstates = 0,
                                      int pld_ext_on = -1) {
  constexpr int kMaxBatchDrafts = ops::kSessTok - 1;
  const int k = threadIdx.x;
  __shared__ int sn[ops::kMaxSess];
  __shared__ int smaxk[ops::kMaxSess];
  __shared__ float ssv[ops::kMaxSess][kMaxBatchDrafts];
  __shared__ uint32_t svq[ops::kMaxSess][kMaxBatchDrafts];
  const bool on = k < ops::kMaxSess && k < in->nsess && in->sess_on[k];
  const bool pld_wide = pld_ext_on >= 0 ? (pld_ext_on != 0) : (tok_stride >= kDecodeRows && tok_stride != dspark::kIdsStride);
  const int dlim = pld_wide ? kMaxBatchDrafts : ops::kDrafts;
  int n = 0;
  int maxk = 0;
  if (on) {
    const float* surv = surv0 + k * surv_stride;
    const ops::SpecState& s = ss[k];
    const int P = s.pos0 + s.count;
    maxk = max(0, min(min(dlim, in->scap[k]), in->spos_end[k] - 1 - P));
    const float thresh = in->sthresh[k];
    const float pld_th = fminf(thresh, 0.12f);
    if (in->gate == ops::kGateRatio) {
      const int bmax = min(maxk, ops::kDrafts);
      float e = 1.f, best = 1.f / in->step_ms[0];
      for (int j = 1; j <= bmax; ++j) {
        if (pld_wide && !(surv[j - 1] > 0.f)) break;
        e += surv[j - 1];
        const float r = e / in->step_ms[j];
        if (r > best) best = r, n = j;
      }
      while (n >= bmax && n < maxk && surv[n] >= pld_th) ++n;
    } else if (in->gate == ops::kGateMarginal) {
      const int bmax = min(maxk, ops::kDrafts);
      while (n < bmax && surv[n] >= thresh * (in->step_ms[n + 1] - in->step_ms[n]) && (!pld_wide || surv[n] > 0.f)) ++n;
      while (n >= bmax && n < maxk && surv[n] >= pld_th) ++n;
    } else {
      while (n < maxk && (!pld_wide || surv[n] > 0.f) && surv[n] >= (n >= dspark::kDraftModel && pld_wide ? pld_th : thresh)) ++n;
    }
    uint32_t prev_q = 1000000u;
    bool bad = false;
    for (int j = 0; j < kMaxBatchDrafts; ++j) {
      const float v = (maxk > 0 && j < maxk) ? surv[j] : 0.f;
      ssv[k][j] = v;
      if (bad || j >= maxk || !isfinite(v) || (pld_wide && !(v > 0.f))) {
        bad = true;
        svq[k][j] = 0u;
      } else {
        const float vc = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
        uint32_t qv = (uint32_t)llrintf(vc * 1000000.f);
        if (qv > prev_q) qv = prev_q;  // enforce non-increasing survival prefix
        prev_q = qv;
        svq[k][j] = qv;
      }
    }
  } else if (k < ops::kMaxSess) {
    for (int j = 0; j < kMaxBatchDrafts; ++j) ssv[k][j] = 0.f, svq[k][j] = 0u;
  }
  if (k < ops::kMaxSess) {
    sn[k] = on ? n : -1;
    smaxk[k] = on ? maxk : -1;
  }
  __syncthreads();
  // On-GPU MoE-TETRIS submodular expert-affinity allocator (DSGB10_TETRIS=1; strictly causal, TVD=0.0, BINV=1).
  // Invoked cooperatively across all 32 warp lanes; when DSGB10_TETRIS=0 (tetris_states == nullptr), runs exact Phase 3B path.
  const int act_c_warp = __popc(__ballot_sync(0xffffffffu, on));
  const int pf_res = max(0, in->pf_reserve);
  if (tetris_states != nullptr && act_c_warp >= 2) {
    const int raw_tb = in->rbudget > 0 ? min(in->rbudget, kMaxRows) : kMaxRows;
    const int tbudget = max(act_c_warp, raw_tb - pf_res);
    tetris::tetris_allocate_batch(tetris_states, in->nsess, in->sess_on, in->sess_slot, smaxk, surv0, surv_stride,
                                  tbudget, in->batch_allowed_mask, 0.05f, tetris_params, sn, nullptr,
                                  tetris_nstates > 0 ? tetris_nstates : tetris::kMaxSlots);
  } else if (k == 0 && in->rbudget > 0) {
  // Unified nonlinear verification-row allocator across S=2..16 and R<=64 (BATCH_ALLOC_V7).
  // Bypasses flat per-session sthresh pre-pruning and evaluates every feasible R in [act_c, min(rbudget, kMaxRows)]
  // via exact survival-ordered prefix merging, calibrated bucket costs batch_cost_us[spec_body(R)+1], and ITL cap mask.
    int act_c = 0;
    for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q)
      if (smaxk[q] >= 0) ++act_c;
    const int gmode = in->batch_global_r16;
    const int init_rows = min(kMaxRows, act_c + pf_res);
    const int b0 = act_c >= 1 ? (ops::spec_body(init_rows) + 1) : 0;
    if (gmode > 0 && act_c >= 2 && b0 >= 1 && b0 < (int)(sizeof(in->batch_cost_us) / sizeof(in->batch_cost_us[0])) && in->batch_cost_us[b0] > 0) {
      int cur[ops::kMaxSess], keep[ops::kMaxSess];
      for (int q = 0; q < ops::kMaxSess; ++q)
        cur[q] = keep[q] = (q < in->nsess && smaxk[q] >= 0) ? 0 : -1;
      int rows = init_rows;
      const int rlim = min(in->rbudget, kMaxRows);
      uint64_t etok_q = (uint64_t)act_c * 1000000ULL;
      uint64_t best_etok_q = etok_q;
      uint32_t best_us = in->batch_cost_us[b0];
      const uint64_t lam_q = (uint64_t)in->batch_lambda_q;
      const uint32_t amask = in->batch_allowed_mask;
      int64_t best_net = (int64_t)(etok_q * 1000ULL) - (int64_t)(lam_q * (uint64_t)best_us);
      while (rows < rlim) {
        int bq = -1;
        uint32_t bsv = 0;
        for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q) {
          if (cur[q] >= 0 && cur[q] < smaxk[q]) {
            const uint32_t v = svq[q][cur[q]];
            if (bq < 0 || v > bsv) bsv = v, bq = q;  // deterministic tie-break: lower session index q wins
          }
        }
        if (bq < 0) break;
        ++cur[bq];
        ++rows;
        etok_q += (uint64_t)bsv;
        const int b = ops::spec_body(rows) + 1;
        if (b < 1 || b >= (int)(sizeof(in->batch_cost_us) / sizeof(in->batch_cost_us[0]))) continue;
        const uint32_t cur_us = in->batch_cost_us[b];
        if (cur_us == 0 || (amask != 0 && ((amask >> b) & 1u) == 0)) continue;
        bool better = false;
        if (gmode == 1) {
          better = etok_q * (uint64_t)best_us > best_etok_q * (uint64_t)cur_us;
        } else {
          const int64_t net = (int64_t)(etok_q * 1000ULL) - (int64_t)(lam_q * (uint64_t)cur_us);
          better = net > best_net;
          if (better) best_net = net;
        }
        if (better) {
          best_etok_q = etok_q;
          best_us = cur_us;
          for (int q = 0; q < ops::kMaxSess; ++q) keep[q] = cur[q];
        }
      }
      for (int q = 0; q < ops::kMaxSess; ++q) sn[q] = keep[q];
    } else {
      // night T2/T4: a row budget across the entries: while the rows exceed it, drop the draft with the least
      // survival among the entries' last kept drafts (survival falls along a session's drafts, so this keeps the
      // drafts with the most expected tokens). Ties: the higher entry. Every rank computes the same.
      int rows = pf_res;
      for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q)
        if (sn[q] >= 0) rows += 1 + sn[q];
      while (rows > in->rbudget) {
        int bq = -1;
        float bv = 2.f;
        for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q)
          if (sn[q] > 0 && ssv[q][sn[q] - 1] <= bv) bv = ssv[q][sn[q] - 1], bq = q;
        if (bq < 0) break;
        --sn[bq], --rows;
      }
      // wide64 (docs/wide64.md): past kDecodeRows rows the gate picks by expected tokens per ms (in->wcost's step
      // model, by the bucket's rows). It trims the lowest-survival last drafts one at a time (drafts below wsmin go
      // first, unconditionally) and keeps the best point of that order from the full step down to kDecodeRows rows,
      // so a step goes wide only when its drafts pay for the wide body. Lossless: only which drafts are verified.
      if (in->rbudget > kDecodeRows && rows > kDecodeRows) {
        auto cost = [&](int R) {
          return R <= kDecodeRows ? in->wcost[0] + in->wcost[1] * R
                                  : in->wcost[2] + in->wcost[3] * ops::spec_body_rows(R);
        };
        auto low = [&](float* v) {  // the entry whose last kept draft has the least survival (ties: the higher entry)
          int bq = -1;
          float bv = 2.f;
          for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q)
            if (sn[q] > 0 && ssv[q][sn[q] - 1] <= bv) bv = ssv[q][sn[q] - 1], bq = q;
          *v = bv;
          return bq;
        };
        float etok = 0.f;  // expected tokens: each entry's bonus, plus the survival of every kept draft
        for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q)
          if (sn[q] >= 0) {
            etok += 1.f;
            for (int j = 0; j < sn[q]; ++j) etok += ssv[q][j];
          }
        for (float v; rows > kDecodeRows;) {  // drafts below wsmin never take a row past 16
          const int q = low(&v);
          if (q < 0 || v >= in->wsmin) break;
          --sn[q], --rows, etok -= v;
        }
        int keep[ops::kMaxSess];
        for (int q = 0; q < ops::kMaxSess; ++q) keep[q] = sn[q];
        float best = etok / cost(rows);
        for (float v; rows > kDecodeRows;) {
          const int q = low(&v);
          if (q < 0) break;
          --sn[q], --rows, etok -= v;
          if (etok / cost(rows) > best) {
            best = etok / cost(rows);
            for (int k2 = 0; k2 < ops::kMaxSess; ++k2) keep[k2] = sn[k2];
          }
        }
        for (int q = 0; q < ops::kMaxSess; ++q) sn[q] = keep[q];
      }
    }
  }
  __syncthreads();
  if (!on) return;
  n = sn[k];
  const int* drafts = tok0 + k * tok_stride;
  ops::SampleOut& o = outs[in->step % ops::kOutSlots];
  ops::SpecState& s = ss[k];
  const int P = s.pos0 + s.count;
  s.next_rows = 1 + n;
  s.next_pos0 = P;
  s.next_tok[0] = s.bonus;
  for (int j = 1; j < kMaxRows; ++j) s.next_tok[j] = j <= n ? drafts[j - 1] : 0;
  o.next_srows[k] = 1 + n;
  o.next_spos0[k] = P;
  for (int j = 0; j < ops::kSessTok; ++j) o.next_stok[k][j] = s.next_tok[j];
  __threadfence_system();
}

// ---- copy drafts (spec.h) ------------------------------------------------------------------------------
// The next chunk of final rows the loop accepts into the draft module's windows: the entries on in order, each its
// final rows before its last dspark::kMaxAcc (those are its own accept's), kMaxAcc at a time, into lp (spec.h clp).
__device__ __forceinline__ bool copy_chunk(const ops::StepIn* in, const ops::SpecState* ss, const int* row0, int* lp) {
  int k = lp[4], done = lp[5];
  const int ns = min(max(in->nsess, 1), ops::kMaxSess);
  for (; k < ns; ++k, done = 0) {
    if (!in->sess_on[k]) continue;
    const int left = ss[k].count - dspark::kMaxAcc - done;
    if (left <= 0) continue;
    const int n = min(left, (int)dspark::kMaxAcc);
    lp[0] = n, lp[1] = ss[k].pos0 + done, lp[2] = row0[k] + done;
    for (int j = 0; j < dspark::kMaxAcc; ++j) lp[8 + j] = in->sess_slot[k];
    lp[4] = k, lp[5] = done + n;
    return true;
  }
  lp[4] = ns, lp[5] = 0;
  return false;
}
// After the verdicts: each entry's accept (acc: its last kMaxAcc final rows; an entry of at most kMaxAcc final rows:
// all of them, as before), and the loop's first chunk and condition.
__global__ void k_copy_acc(const ops::StepIn* in, const ops::SpecState* ss, const int* row0, int* acc, int* lp,
                           cudaGraphConditionalHandle hw) {
  if (threadIdx.x != 0) return;
  for (int k = 0; k < ops::kMaxSess; ++k) {
    const int c = ss[k].count, over = c > dspark::kMaxAcc ? c - dspark::kMaxAcc : 0;
    acc[k] = c - over, acc[ops::kMaxSess + k] = ss[k].pos0 + over, acc[2 * ops::kMaxSess + k] = row0[k] + over;
  }
  lp[4] = 0, lp[5] = 0;
  cudaGraphSetConditional(hw, copy_chunk(in, ss, row0, lp) ? 1u : 0u);
}
__global__ void k_copy_next(const ops::StepIn* in, const ops::SpecState* ss, const int* row0, int* lp,
                            cudaGraphConditionalHandle hw) {
  if (threadIdx.x != 0) return;
  cudaGraphSetConditional(hw, copy_chunk(in, ss, row0, lp) ? 1u : 0u);
}
// A wide body's rows' ratio-2 projections and scores (block r: row r) into save [2][kMaxRows][kHead].
__global__ void k_copy_save(const float* kv, const float* sc, float* save) {
  const int r = blockIdx.x;
  for (int c = threadIdx.x; c < kHead; c += blockDim.x) {
    save[(size_t)r * kHead + c] = kv[(size_t)r * kHead + c];
    save[((size_t)kMaxRows + r) * kHead + c] = sc[(size_t)r * kHead + c];
  }
}
// After the verdicts of a wide step: an entry with more than 16 rows left each ratio-2 carry holding its last 16
// rows by position (attn's carry_row), rejected ones among them; its last 16 final rows go back in, so that the
// next step's first row finds the projection of the position before it. Block (j, y): the entry's final row
// count - 1 - j, kv source y. carry: the three sources' kv and score, a unit `stride` floats.
struct CopyCarry {
  float* kv[3];
  float* sc[3];
  size_t stride;
};
__global__ void k_copy_repair(const ops::StepIn* in, const ops::SpecState* ss, const int* row0, const float* save,
                              CopyCarry carry) {
  const int j = blockIdx.x, y = blockIdx.y;
  const int ns = min(max(in->nsess, 1), ops::kMaxSess);
  if (in->rows <= kDecodeRows) return;
  for (int k = 0; k < ns; ++k) {
    if (!in->sess_on[k]) continue;
    int sr = 0;
    for (int r = row0[k]; r < in->rows && in->sess[r] == k; ++r) ++sr;
    if (sr <= 16) continue;
    const int q = ss[k].count - 1 - j;
    if (q < 0) continue;
    const int row = row0[k] + q, slot = (ss[k].pos0 + q) & 15;
    const float* s = save + (size_t)y * 2 * kMaxRows * kHead;
    float* dkv = carry.kv[y] + (size_t)in->sess_slot[k] * carry.stride + (size_t)slot * kHead;
    float* dsc = carry.sc[y] + (size_t)in->sess_slot[k] * carry.stride + (size_t)slot * kHead;
    for (int c = threadIdx.x; c < kHead; c += blockDim.x) {
      dkv[c] = s[(size_t)row * kHead + c];
      dsc[c] = s[((size_t)kMaxRows + row) * kHead + c];
    }
  }
}

// DIAGNOSTICS (Options::bgraph_check): one entry's drafts from the one-session draft() (a: ids [6], conf [5]
// and survival [5]) against the pass's (b), word by word; mism counts the words that differ.
__global__ void k_spec_draft_check(const int* a_ids, const float* a_conf, const int* b_ids, const float* b_conf,
                                   unsigned* mism) {
  const int t = threadIdx.x;
  bool bad = false;
  if (t < 6) bad = a_ids[t] != b_ids[t];
  else if (t < 11) bad = __float_as_int(a_conf[t - 6]) != __float_as_int(b_conf[t - 6]);
  else if (t < 16) bad = __float_as_int(a_conf[dspark::kConfStride / 2 + t - 11]) != __float_as_int(b_conf[dspark::kConfStride / 2 + t - 11]);
  if (bad) atomicAdd(mism, 1u);
}

// The batch step's publication, after every entry's draft pass.
__global__ void k_spec_publish_batch(const ops::StepIn* in, ops::SampleOut* outs) {
  if (threadIdx.x != 0) return;
  ops::SampleOut& o = outs[in->step % ops::kOutSlots];
  __threadfence_system();
  st_release_sys_u32(&o.seq, in->step + 1);
}

// EXPERIMENT (Options::tree_probe): the drafter's probe into the step's SampleOut, before k_spec_next
// publishes it.
__global__ void k_probe_out(const ops::StepIn* in, const dspark::ProbeOut* p, ops::SampleOut* outs) {
  static_assert(sizeof(dspark::ProbeOut) == sizeof(ops::SampleOut::probe), "ProbeOut");
  ops::SampleOut& o = outs[in->step % ops::kOutSlots];
  for (int i = threadIdx.x; i < ops::kProbeWords; i += blockDim.x) o.probe[i] = reinterpret_cast<const uint32_t*>(p)[i];
  __threadfence_system();
}

// The positions of a pass over [a, a + M) that enter the draft module's windows, in ranges in this order:
// - the 128 before each snapshot inside the pass (from its first row);
// - its last 256: every slot of the windows, what the main model's ring holds after the chunk. A
//   snapshot at a + M is taken after them.
// Snapshots outside (a, a + M] are not the pass's (CED: the encoder's, which hold no decoder state).
// They go to accept() in groups of up to 8 rows. A group stays within one rank's rows of the pass
// (prefill.h: rank r owns rows [r rq, r rq + rq)), so it is a run of rows in that rank's block.
struct PfGroup {
  int pos, rows, owner, row;  // row: the group's first in its owner's block
  int snap;                   // >= 0: the last group before this snapshot
};
std::vector<PfGroup> pf_groups(int a, int M, int rq, std::vector<int> snaps, int& per_rank) {
  std::sort(snaps.begin(), snaps.end());
  std::vector<std::array<int, 3>> ranges;  // [lo, hi), the snapshot after it (-1: none)
  for (int s : snaps)
    if (s > a && s < a + M) ranges.push_back({std::max(a, s - kSnapRows), s, s});
  const bool at_end = std::count(snaps.begin(), snaps.end(), a + M) > 0;
  ranges.push_back({std::max(a, a + M - kSpecPfRows), a + M, at_end ? a + M : -1});
  std::vector<PfGroup> g;
  int used[kRanks] = {};
  for (const auto& rg : ranges) {
    for (int p = rg[0]; p < rg[1];) {
      const int r = (p - a) / rq;
      const int n = std::min({dspark::kMaxAcc, rg[1] - p, a + (r + 1) * rq - p});
      g.push_back({p, n, r, used[r], -1});
      used[r] += n, p += n;
    }
    if (rg[1] > rg[0]) g.back().snap = rg[2];
  }
  per_rank = *std::max_element(used, used + kRanks);
  return g;
}

// ---- EXPERIMENT, measurement only (the draft pass study): host references of dspark::sim_fp4 and sim_fp8_l2 on
// one 32x32 block, so a run says whether the rounded weights are what the format would hold
float e4m3_host(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  const float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
  return (b >> 7) ? -v : v;
}
float round_pow2_host(float amax, float inv) {  // attn::fast_round_scale
  const float p = amax * inv;
  uint32_t b;
  std::memcpy(&b, &p, 4);
  return std::ldexp(1.0f, (int)((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFF) != 0));
}
float e2m1_host(float y) {  // attn::f_to_e2m1's thresholds, |y| <= 6
  const float a = std::fabs(y);
  float q = 0.f;
  if (a > 0.25f) q = 0.5f;
  if (a >= 0.75f) q = 1.f;
  if (a > 1.25f) q = 1.5f;
  if (a >= 1.75f) q = 2.f;
  if (a > 2.5f) q = 3.f;
  if (a >= 3.5f) q = 4.f;
  if (a > 5.0f) q = 6.f;
  return y < 0 ? -q : q;
}
float e4m3_round_host(float y) {  // round to nearest even e4m3, saturating
  const float a = std::fabs(y);
  if (a == 0.f) return 0.f;
  int e;
  std::frexp(a, &e);  // a in [2^(e-1), 2^e)
  const float step = a < 0x1p-6f ? 0x1p-9f : std::ldexp(1.0f, e - 4);
  const float r = std::min(448.f, std::nearbyint(a / step) * step);
  return y < 0 ? -r : r;
}
// block (rows 0-31, columns 0-31) of an e4m3 matrix [N][K] (L1 or natural), as host bytes
std::vector<uint8_t> e4m3_block0(const uint8_t* w, int K, bool l1) {
  std::vector<uint8_t> h(32 * 32);
  for (int n = 0; n < 32; ++n)
    CUDA_CHECK(cudaMemcpy(h.data() + n * 32, w + (l1 ? (size_t)(n / 8) * (K / 64) * 512 + (n % 8) * 64 : (size_t)n * K), 32,
                          cudaMemcpyDeviceToHost));
  return h;
}
// sim_fp4 on block 0: of 1024 values, how many hold MXFP4's (the e2m1 value under the group's scale) halved, as e4m3
// stores it (exact but in rows ~2^9 below the block's amax, whose halves fall below e4m3's range)
int check_fp4(const std::vector<uint8_t>& before, const std::vector<uint8_t>& after) {
  int ok = 0;
  for (int n = 0; n < 32; ++n) {
    float amax = 0.f;
    for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(e4m3_host(before[n * 32 + k])));
    const float g = round_pow2_host(std::max(amax, 6.0f * 0x1p-126f), 1.0f / 6.0f);
    for (int k = 0; k < 32; ++k) {
      const float v = e4m3_host(before[n * 32 + k]);
      const float q = e2m1_host(std::min(6.f, std::max(-6.f, v / g))) * g;
      ok += e4m3_host(after[n * 32 + k]) == e4m3_round_host(q * 0.5f);
    }
  }
  return ok;
}
// bf16 L2 block 0 of [N][K]
std::vector<float> bf16_l2_block0(const uint8_t* w, int K) {
  std::vector<uint16_t> h(32 * 32);
  for (int n = 0; n < 32; ++n)
    CUDA_CHECK(cudaMemcpy(h.data() + n * 32, w + (size_t)(n / 8) * (2 * K / 64) * 512 + (n % 8) * 64, 64,
                          cudaMemcpyDeviceToHost));
  std::vector<float> f(32 * 32);
  for (int i = 0; i < 32 * 32; ++i) {
    const uint32_t u = (uint32_t)h[i] << 16;
    std::memcpy(&f[i], &u, 4);
  }
  return f;
}
int check_fp8(const std::vector<float>& before, const std::vector<float>& after) {
  float amax = 0.f;
  for (float v : before) amax = std::max(amax, std::fabs(v));
  const float sc = round_pow2_host(std::max(amax, 1e-4f), 1.0f / 448.0f);
  int ok = 0;
  for (int i = 0; i < 32 * 32; ++i) ok += after[i] == e4m3_round_host(before[i] / sc) * sc;
  return ok;
}

}  // namespace

// The draft module's collectives over the ring (dspark::Comm): a gather is one all-gather of a packed
// block per rank, the all-reduces engine/comm's (fp32 sums in rank order), argmax argmax_rows.
class RingComm final : public dspark::Comm {
 public:
  explicit RingComm(const comm::DevChannel& ch) : ch_(ch) {
    send_ = dalloc<uint32_t>(kBlock / 4);
    recv_ = dalloc<uint32_t>(kRanks * kBlock / 4);
    f32_ = dalloc<float>((size_t)dspark::kWideRows * dspark::kDim);  // a batch pass's rows at most (wide64: 80)
  }
  ~RingComm() override {
    cudaFree(send_);
    cudaFree(recv_);
    cudaFree(f32_);
  }
  void all_gather(const dspark::GatherSeg* segs, int n, cudaStream_t s) override {
    if (n < 1 || n > kSegs) die("spec: all_gather of %d segments", n);
    GatherArgs a{};
    uint32_t off = 0;
    int words = 0;
    for (int i = 0; i < n; ++i) {
      const dspark::GatherSeg& g = segs[i];
      if (g.width % 4 || g.src_ld % 4 || g.dst_ld % 4) die("spec: all_gather of width %zu", g.width);
      a.s[i] = g;
      a.off[i] = off;
      off += (uint32_t)(g.width * g.rows);
      words = std::max(words, (int)(g.rows * g.width / 4));
    }
    a.used_words = off / 4;
    a.total = (off + 15) / 16 * 16;
    a.n = n;
    if (a.total > kBlock) die("spec: all_gather of %u bytes", a.total);
    static const bool fuse_ag = !std::getenv("DSGB10_SPEC_FUSE_AG") || std::atoi(std::getenv("DSGB10_SPEC_FUSE_AG")) != 0;
    if (fuse_ag && a.total <= ch_.cap) {
      const int blocks = std::max(1, std::min(16, (4 * words + 255) / 256));
      k_spec_allgather<<<blocks, 256, 0, s>>>(ch_, a);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
    const int blocks = std::max(1, std::min(16, (words + 255) / 256));
    k_gather_pack<<<blocks, 256, 0, s>>>(a, send_);
    comm::allgather(ch_, send_, recv_, a.total, s);
    k_gather_unpack<<<std::min(64, 4 * blocks), 256, 0, s>>>(a, recv_);
  }
  bool all_reduce_hc(const void* src, bool f32, int R, const uint16_t* res, const float* post, const float* comb,
                     uint16_t* dst, cudaStream_t s) override {
    static const bool fuse_hc = !std::getenv("DSGB10_SPEC_FUSE_HC") || std::atoi(std::getenv("DSGB10_SPEC_FUSE_HC")) != 0;
    if (!fuse_hc || R < 1) return false;
    static const bool wide_bulk =
        !std::getenv("DSGB10_SPEC_WIDE_BULK_HC") || std::atoi(std::getenv("DSGB10_SPEC_WIDE_BULK_HC")) != 0;
    if (R > kDecodeRows && wide_bulk) {
      ops::allreduce_bulk_hc(ch_, src, f32, R, reinterpret_cast<const ops::bf16*>(res), post, comb, nullptr,
                             reinterpret_cast<ops::bf16*>(dst), nullptr, nullptr, s, 40);
      return true;
    }
    if (R > kMaxRows || (size_t)R * kDim * (f32 ? 4 : 2) > ch_.cap) return false;
    ops::allreduce_hc(ch_, src, f32, R, reinterpret_cast<const ops::bf16*>(res), post, comb, nullptr,
                      reinterpret_cast<ops::bf16*>(dst), nullptr, nullptr, s);
    return true;
  }
  void all_reduce(const void* src, bool f32, uint16_t* dst, size_t n, cudaStream_t s) override {
    if (n > (size_t)dspark::kWideRows * dspark::kDim) die("spec: all_reduce of %zu", n);
    if (!f32) {
      comm::allreduce_bf16(ch_, static_cast<const bf16*>(src), reinterpret_cast<bf16*>(dst), n, s);
    } else {
      comm::allreduce_f32(ch_, static_cast<const float*>(src), f32_, n, s);
      ops::f32_to_bf16(f32_, reinterpret_cast<bf16*>(dst), (int)n, s);
    }
  }
  // argmax_rows takes rows in pairs: the second is the candidate after src, whose result lands in dst[1]
  // (the draft's next argmax overwrites it, or it is past the five)
  void argmax(const dspark::Cand* src, dspark::Cand* dst, cudaStream_t s) override {
    static_assert(sizeof(dspark::Cand) == sizeof(comm::ArgMax), "Cand");
    comm::argmax_rows(ch_, reinterpret_cast<const comm::ArgMax*>(src), reinterpret_cast<comm::ArgMax*>(dst), 2, s);
  }
  // a batch pass's entries' candidates in one collective (an even count: argmax_rows's 16-byte posts)
  void argmax_rows(const dspark::Cand* src, dspark::Cand* dst, int rows, cudaStream_t s) override {
    if (rows < 1 || rows % 2) die("spec: argmax_rows of %d candidates", rows);
    comm::argmax_rows(ch_, reinterpret_cast<const comm::ArgMax*>(src), reinterpret_cast<comm::ArgMax*>(dst), rows, s);
  }
  void argmax2(const dspark::Cand2* src, dspark::Cand2* dst, cudaStream_t s, dspark::Cand2* raw4 = nullptr) override {
    static_assert(sizeof(dspark::Cand2) == sizeof(comm::ArgMax2), "Cand2");
    comm::argmax2_rows(ch_, reinterpret_cast<const comm::ArgMax2*>(src), reinterpret_cast<comm::ArgMax2*>(dst), 1, s,
                       reinterpret_cast<comm::ArgMax2*>(raw4));
  }
  void argmax2_rows(const dspark::Cand2* src, dspark::Cand2* dst, int rows, cudaStream_t s,
                    dspark::Cand2* raw4 = nullptr) override {
    if (rows < 1) die("spec: argmax2_rows of %d candidates", rows);
    comm::argmax2_rows(ch_, reinterpret_cast<const comm::ArgMax2*>(src), reinterpret_cast<comm::ArgMax2*>(dst), rows, s,
                       reinterpret_cast<comm::ArgMax2*>(raw4));
  }
  // the draft pass's prefetch on the model's L2-prefetch stream (set_pf; without it, nothing)
  void set_pf(cudaStream_t side) {
    pf_s_ = side;
    CUDA_CHECK(cudaEventCreateWithFlags(&pf_fork_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&pf_join_, cudaEventDisableTiming));
  }
  void prefetch(int site, const void* const* p, const size_t* n, int count, cudaStream_t s) override {
    if (!pf_s_ || !dsk::l2pf_draft_on()) return;
    CUDA_CHECK(cudaEventRecord(pf_fork_, s));
    CUDA_CHECK(cudaStreamWaitEvent(pf_s_, pf_fork_, 0));
    dsk::l2pf_draft(p, n, count, site, pf_s_);
    pf_used_ = true;
  }
  void prefetch_join(cudaStream_t s) override {
    if (!pf_used_) return;
    CUDA_CHECK(cudaEventRecord(pf_join_, pf_s_));
    CUDA_CHECK(cudaStreamWaitEvent(s, pf_join_, 0));
    pf_used_ = false;
  }

 private:
  cudaStream_t pf_s_ = nullptr;
  cudaEvent_t pf_fork_ = nullptr, pf_join_ = nullptr;
  bool pf_used_ = false;
  static constexpr uint32_t kBlock = 1048576;  // wide256 + Jacobi DSpark: up to kWideRows (448) rows of wq_a + wkv (403 KB)
  comm::DevChannel ch_;
  uint32_t *send_, *recv_;
  float* f32_;
};

Spec::~Spec() {
  for (auto& g : graphs) cudaGraphExecDestroy(g.second);
  for (auto& g : bgraphs) cudaGraphExecDestroy(g.second);
  for (auto& g : cgraphs) cudaGraphExecDestroy(g.second);
  for (void* p : whole) cudaFree(p);
  // rope is aliased to Model::Impl::rope_plain (freed by Model::Impl)
  cudaFree(mh);
  cudaFree(ss);
  cudaFree(row0);
  cudaFree(stab);
  cudaFree(bent);
  cudaFree(pstab);
  cudaFree(mism);
  cudaFree(ab_src);
  cudaFree(ab_pos);
  cudaFree(ab_slot);
  cudaFree(ab_csrc);
  cudaFree(ab_cpos);
  cudaFree(ab_cslot);
  cudaFree(ab_meta);
  cudaFreeHost(ver_seq_h);
  cudaFree(acc);
  cudaFree(clp);
  cudaFree(csave);
  cudaFree(pf_mh);
  cudaFree(pf_acc);
  cudaFreeHost(pf_acc_h);
  cudaFree(pld_tok);
  cudaFree(pld_surv);
  cudaFree(pld_btok);
  cudaFree(pld_bsurv);
  cudaFree(acc1_cnt);
  cudaFree(acc1_pos);
  cudaFree(acc2_cnt);
  cudaFree(acc2_pos);
  cudaFree(pld_hist);
  cudaFree(pld_lo);
  cudaFree(pld_prefix);
  cudaFree(pld_prefix_len);
  cudaFree(pld_unit_to_slot);
  cudaFreeHost(pld_stage_h);
  cudaFreeHost(pld_prefix_stage_h);
}

// Phase 4A: Seed a logical slot's GPU PLD ring (pld_hist) and prompt prefix window (pld_prefix[0..4096)).
// v13_win=false (DSGB10_PLD<=12 without DSGB10_PLD_BATCH): preserves exact 4096-token / 8192-ring seeding.
// v13_win=true  (DSGB10_PLD>=13 or DSGB10_PLD_BATCH=1): seeds 16383-token ring + 4096-token prefix and cleanly
// resets pld_lo & pld_prefix_len on new session / slot reuse.
void seed_pld_slot(Spec& sp, int sl, int pos0, const std::vector<int32_t>& h, bool v13_win, cudaStream_t st,
                   int prefix_end = -1) {
  if (!sp.pld_hist || sl < 0 || sl >= sp.pld_slots) return;
  const int mask = v13_win ? kPldHistMask13 : kPldHistMask12;
  const int win = v13_win ? kPldHistMask13 : 4096;
  const int ring_sz = v13_win ? kPldHistCap : 8192;
  int* hist_d = sp.pld_hist + (size_t)sl * kPldHistCap;
  int* stage_h = sp.pld_stage_h + (size_t)sl * (kPldHistCap + 1);
  const int n_avail = (int)std::min<size_t>(h.size(), (size_t)std::max(0, pos0));
  const int lo = std::max(0, n_avail - win);
  if (n_avail > lo) {
    for (int p = lo; p < n_avail; ++p) stage_h[p & mask] = h[p];
    stage_h[kPldHistCap] = lo;
    const int i0 = lo & mask, i1 = (n_avail - 1) & mask;
    if (i0 <= i1) {
      CUDA_CHECK(cudaMemcpyAsync(hist_d + i0, stage_h + i0, (size_t)(i1 - i0 + 1) * sizeof(int),
                                 cudaMemcpyHostToDevice, st));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(hist_d + i0, stage_h + i0, (size_t)(ring_sz - i0) * sizeof(int),
                                 cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(hist_d, stage_h, (size_t)(i1 + 1) * sizeof(int), cudaMemcpyHostToDevice, st));
    }
    CUDA_CHECK(cudaMemcpyAsync(sp.pld_lo + sl, stage_h + kPldHistCap, sizeof(int), cudaMemcpyHostToDevice, st));
  } else {
    stage_h[kPldHistCap] = pos0;
    CUDA_CHECK(cudaMemcpyAsync(sp.pld_lo + sl, stage_h + kPldHistCap, sizeof(int), cudaMemcpyHostToDevice, st));
  }
  if (v13_win && sp.pld_prefix && sp.pld_prefix_len && sp.pld_prefix_stage_h) {
    const int p_avail = prefix_end > n_avail ? std::min<int>((int)h.size(), prefix_end) : n_avail;
    const int plen = std::min(p_avail, kPldPrefixCap);
    int* pstage_h = sp.pld_prefix_stage_h + (size_t)sl * (kPldPrefixCap + 1);
    if (plen > 0) {
      std::memcpy(pstage_h, h.data(), (size_t)plen * sizeof(int));
      CUDA_CHECK(cudaMemcpyAsync(sp.pld_prefix + (size_t)sl * kPldPrefixCap, pstage_h, (size_t)plen * sizeof(int),
                                 cudaMemcpyHostToDevice, st));
    }
    pstage_h[kPldPrefixCap] = plen;
    CUDA_CHECK(cudaMemcpyAsync(sp.pld_prefix_len + sl, pstage_h + kPldPrefixCap, sizeof(int),
                               cudaMemcpyHostToDevice, st));
  }
}

void seed_pld_prefix_prefill(Spec& sp, int sl, int prompt_end, const std::vector<int32_t>& h, cudaStream_t st) {
  if (!sp.pld_prefix || !sp.pld_prefix_len || !sp.pld_prefix_stage_h || sl < 0 || sl >= sp.pld_slots) return;
  const int plen = std::min({(int)h.size(), std::max(0, prompt_end), kPldPrefixCap});
  int* pstage_h = sp.pld_prefix_stage_h + (size_t)sl * (kPldPrefixCap + 1);
  if (plen > 0) {
    std::memcpy(pstage_h, h.data(), (size_t)plen * sizeof(int));
    CUDA_CHECK(cudaMemcpyAsync(sp.pld_prefix + (size_t)sl * kPldPrefixCap, pstage_h, (size_t)plen * sizeof(int),
                               cudaMemcpyHostToDevice, st));
  }
  pstage_h[kPldPrefixCap] = plen;
  CUDA_CHECK(cudaMemcpyAsync(sp.pld_prefix_len + sl, pstage_h + kPldPrefixCap, sizeof(int),
                             cudaMemcpyHostToDevice, st));
}

}  // namespace detail

// ---- setup ------------------------------------------------------------------------------------------

void Model::Impl::bind_spec(dsw::WeightFile& wf, const dsw::WeightFile* draft) {
  if (!bound) die("model: bind_spec before bind");
  if (head_coded) die("model: bind_spec after code_head (the FP8 head is made from the raw head)");
  if (opt.first_layer != 0 || opt.n_layers != kLayers) die("model: DSpark needs the whole model");
  spec = std::make_unique<Spec>();
  Spec& sp = *spec;
  sp.comm = std::make_unique<RingComm>(ch);
  if (sc) sp.comm->set_pf(sc);  // DSGB10_L2PF "d:" budgets (default: nothing launched)
  sp.rope = rope_plain;  // shared with Model::Impl::rope_plain (max_ctx + 8, identical non-YaRN table)
  // the drafter's mHC projections and router rows whole on every rank (dspark.h BlockW): 9 collectives fewer
  // in each draft, the same bits
  dspark::Weights dw = draft ? dspark::weights_from({draft, &wf}) : dspark::weights_from({&wf});
  float* hc_tmp = dalloc<float>((size_t)kMix * kHcDim);
  for (dspark::BlockW& b : dw.b) {
    for (int h = 0; h < 2; ++h) {
      float* all = dalloc<float>((size_t)kMix * kHcDim);
      comm::allgather(ch, h ? b.ffn_fn : b.attn_fn, hc_tmp, (size_t)kMix * kDim * 4, st);  // rank r: [24][5120r, +5120)
      for (int r = 0; r < kRanks; ++r)
        CUDA_CHECK(cudaMemcpy2DAsync(all + (size_t)kDim * r, (size_t)kHcDim * 4, hc_tmp + (size_t)kMix * kDim * r,
                                     (size_t)kDim * 4, (size_t)kDim * 4, kMix, cudaMemcpyDeviceToDevice, st));
      (h ? b.ffn_fn_all : b.attn_fn_all) = all;
      sp.whole.push_back(all);
    }
    uint8_t* g = dalloc<uint8_t>((size_t)dspark::kExperts * kDim * 2);  // the L2 tiles of 8 rows concatenate
    comm::allgather(ch, b.gate, g, (size_t)dspark::kExperts / kRanks * kDim * 2, st);
    b.gate_all = g;
    sp.whole.push_back(g);
    static const bool draft_sc = !getenv("DSGB10_DRAFT_SC") || atoi(getenv("DSGB10_DRAFT_SC")) != 0;
    if (draft_sc) {
      const size_t n13 = dsk::scale_code_words(dspark::kExperts, kInterPart, kDim / 32);
      const size_t n2 = dsk::scale_code_words(dspark::kExperts, kDim, kInterPart / 32);
      uint32_t* code = dalloc<uint32_t>(2 * n13 + n2);
      int b1, b3, b2;
      dsk::scale_code(b.moe.s1, dspark::kExperts, kInterPart, kDim / 32, code, &b1, st);
      dsk::scale_code(b.moe.s3, dspark::kExperts, kInterPart, kDim / 32, code + n13, &b3, st);
      dsk::scale_code(b.moe.s2, dspark::kExperts, kDim, kInterPart / 32, code + 2 * n13, &b2, st);
      b.moe.c1 = {code, (uint32_t)b1 * 0x01010101u};
      b.moe.c3 = {code + n13, (uint32_t)b3 * 0x01010101u};
      b.moe.c2 = {code + 2 * n13, (uint32_t)b2 * 0x01010101u};
      sp.whole.push_back(code);
    }
    const int dfp4 = spec_draft_fp4();
    if (dfp4 > 0) {
      const bool use_wqa = (dfp4 >= 8) && ((dfp4 & 8) != 0);
      const bool use_wkv = (dfp4 >= 8) && ((dfp4 & 16) != 0);
      const bool use_wqb = (dfp4 == 1 || dfp4 == 3 || ((dfp4 >= 8) && ((dfp4 & 1) != 0)));
      const bool use_wob = (dfp4 < 8) || ((dfp4 & 3) != 0);
      const bool use_gate8 = (dfp4 < 8) || ((dfp4 & 7) != 0);
      if (use_wqa) {
        uint8_t* wqa4 = dalloc<uint8_t>((size_t)320 * kDim / 2);
        uint8_t* sqa4 = dalloc<uint8_t>((size_t)320 * kDim / 32);
        dsk::quant_fp8_l1_to_mxfp4_l3(b.wq_a, b.wq_a_s, 320, kDim, wqa4, sqa4, st);
        b.wq_a_fp4 = wqa4, b.wq_a_fp4_s = sqa4;
        sp.whole.push_back(wqa4), sp.whole.push_back(sqa4);
      }
      if (use_wkv) {
        uint8_t* wkv4 = dalloc<uint8_t>((size_t)128 * kDim / 2);
        uint8_t* skv4 = dalloc<uint8_t>((size_t)128 * kDim / 32);
        dsk::quant_fp8_l1_to_mxfp4_l3(b.wkv, b.wkv_s, 128, kDim, wkv4, skv4, st);
        b.wkv_fp4 = wkv4, b.wkv_fp4_s = skv4;
        sp.whole.push_back(wkv4), sp.whole.push_back(skv4);
      }
      if (use_wqb) {
        uint8_t* wqb4 = dalloc<uint8_t>((size_t)8192 * dspark::kQLora / 2);
        uint8_t* sqb4 = dalloc<uint8_t>((size_t)8192 * dspark::kQLora / 32);
        dsk::quant_fp8_l1_to_mxfp4_l3(b.wq_b, b.wq_b_s, 8192, dspark::kQLora, wqb4, sqb4, st);
        b.wq_b_fp4 = wqb4, b.wq_b_fp4_s = sqb4;
        sp.whole.push_back(wqb4), sp.whole.push_back(sqb4);
      }
      if (use_wob) {
        uint8_t* wob4 = dalloc<uint8_t>((size_t)kDim * 2048 / 2);
        uint8_t* sob4 = dalloc<uint8_t>((size_t)kDim * 2048 / 32);
        dsk::quant_fp8_l1_to_mxfp4_l3(b.wo_b, b.wo_b_s, kDim, 2048, wob4, sob4, st);
        b.wo_b_fp4 = wob4, b.wo_b_fp4_s = sob4;
        sp.whole.push_back(wob4), sp.whole.push_back(sob4);
      }
      if (use_gate8) {
        uint8_t* gq = dalloc<uint8_t>((size_t)dspark::kExperts * kDim);
        uint8_t* gs = dalloc<uint8_t>((size_t)(dspark::kExperts / 32) * (kDim / 32));
        dsk::quant_bf16_l2_to_fp8_l1(b.gate_all, dspark::kExperts, kDim, gq, gs, st);
        b.gate_fp8 = gq, b.gate_fp8_s = gs;
        sp.whole.push_back(gq), sp.whole.push_back(gs);
      }
    }
  }
  {
    const int dfp4 = spec_draft_fp4();
    const bool use_mp = (dfp4 == 3 || dfp4 == 4 || ((dfp4 >= 8) && ((dfp4 & 4) != 0 || (dfp4 & 3) == 3)));
    if (use_mp) {
      uint8_t* mp4 = dalloc<uint8_t>((size_t)(kDim / kRanks) * dspark::kMainK / 2);
      uint8_t* smp4 = dalloc<uint8_t>((size_t)(kDim / kRanks) * dspark::kMainK / 32);
      dsk::quant_fp8_l1_to_mxfp4_l3(dw.main_proj, dw.main_proj_s, kDim / kRanks, dspark::kMainK, mp4, smp4, st);
      dw.main_proj_fp4 = mp4, dw.main_proj_fp4_s = smp4;
      sp.whole.push_back(mp4), sp.whole.push_back(smp4);
    }
    if (dfp4 > 0 && rank == 0)
      std::fprintf(stderr,
                   "spec: drafter MXFP4/FP8 enabled (DSGB10_DRAFT_FP4=%d: wq_a=%d, wkv=%d, wq_b=%d, wo_b=%d, "
                   "gate_fp8=%d, main_proj=%d)\n",
                   dfp4, dw.b[0].wq_a_fp4 ? 1 : 0, dw.b[0].wkv_fp4 ? 1 : 0, dw.b[0].wq_b_fp4 ? 1 : 0,
                   dw.b[0].wo_b_fp4 ? 1 : 0, dw.b[0].gate_fp8 ? 1 : 0, dw.main_proj_fp4 ? 1 : 0);
  }
  if (opt.draft_fp8 || opt.draft_head4) {
    uint8_t* q = dalloc<uint8_t>((size_t)dspark::kVocabRank * kDim);
    uint8_t* s = dalloc<uint8_t>((size_t)dspark::kVocabRank * kDim / 1024);
    dspark::head_fp8(dw.head, q, s, st);
    dw.head8 = q, dw.head8_s = s;
    cert_setup(dw.head, q, s);  // stack4: the certified head's bounds (DSGB10_CERT), while the head is raw
    if (opt.draft_head4) {  // the MXFP4 head from it, then the FP8 copy goes
      uint8_t* q4 = dalloc<uint8_t>((size_t)dspark::kVocabRank * kDim / 2);
      uint8_t* s4 = dalloc<uint8_t>((size_t)dspark::kVocabRank * kDim / 32);
      const long moved = dspark::head_fp4(q, s, q4, s4, st);
      if (rank == 0)
        std::printf("draft head as MXFP4: %ld of %d groups under a scale above sim_fp4's (its e4m3 rounding)\n",
                    moved, dspark::kVocabRank * kDim / 32);
      dw.head4 = q4, dw.head4_s = s4;
      // stack4: DSGB10_HEAD4_C1=1 keeps the FP8 copy for the batch passes (dspark.cu draft_batch_head): the MXFP4 head
      // then serves one-session drafts only, and steps of several sessions draft as without --draft-head4
      static const bool keep8 = getenv("DSGB10_HEAD4_C1") && atoi(getenv("DSGB10_HEAD4_C1")) != 0;
      if (keep8) {
        sp.whole.push_back(q), sp.whole.push_back(s);
        if (rank == 0) std::printf("draft head: MXFP4 for one-session drafts, the FP8 copy kept for batch passes\n");
      } else {
        if (cert.on) die("model: DSGB10_CERT needs the FP8 head copy kept (DSGB10_HEAD4_C1=1 with --draft-head4)");
        dw.head8 = dw.head8_s = nullptr;
        sync();
        CUDA_CHECK(cudaFree(q));
        CUDA_CHECK(cudaFree(s));
      }
      sp.whole.push_back(q4), sp.whole.push_back(s4);
    } else {
      sp.whole.push_back(q), sp.whole.push_back(s);
    }
  }
  if (opt.draft_markov8) {
    uint8_t* q = dalloc<uint8_t>((size_t)dspark::kVocabRank * dspark::kMarkov);
    uint8_t* s = dalloc<uint8_t>((size_t)dspark::kVocabRank * dspark::kMarkov / 1024);
    dspark::markov_fp8(dw.markov_head, q, s, st);
    dw.markov8 = q, dw.markov8_s = s;
    sp.whole.push_back(q), sp.whole.push_back(s);
  }
  // EXPERIMENT, measurement only (the draft pass study): DSPARK_SIM, a comma list of fp4blocks (the blocks' e4m3
  // matrices and main_proj), fp4head (the FP8 head copy) and fp8markov (the Markov head), rounds those weights of
  // the drafter in place to the cheaper format's values (dspark::sim_fp4, sim_fp8_l2). Drafts only: the tokens
  // cannot change.
  if (const char* sim = getenv("DSPARK_SIM")) {
    const std::string s = std::string(",") + sim + ",";
    auto has = [&](const char* k) { return s.find(std::string(",") + k + ",") != std::string::npos; };
    int n = 0;
    if (has("fp4blocks")) {
      std::vector<std::string> names = {"mtp.0.main_proj"};
      for (int i = 0; i < dspark::kBlocks; ++i) {
        const std::string p = "mtp." + std::to_string(i) + ".";
        for (const char* m : {"attn.wq_a", "attn.wkv", "attn.wq_b", "attn.wo_a", "attn.wo_b", "ffn.shared_experts.w1",
                              "ffn.shared_experts.w3", "ffn.shared_experts.w2"})
          names.push_back(p + m);
      }
      for (const std::string& nm : names) {
        const dsw::DeviceTensor *t = wf.find(nm + ".weight"), *ts = wf.find(nm + ".scale");
        if (!t || !ts || !t->data || !ts->data || t->dtype != dsw::DType::F8_E4M3 || t->ndim != 2 ||
            ts->layout != dsw::Layout::Natural ||
            (t->layout != dsw::Layout::L1 && t->layout != dsw::Layout::Natural) ||
            ts->bytes != (uint64_t)(t->shape[0] / 32) * (t->shape[1] / 32))
          die("DSPARK_SIM: %s is not an e4m3 matrix with ue8m0 32x32 scales", nm.c_str());
        const bool l1 = t->layout == dsw::Layout::L1;
        uint8_t* wp = static_cast<uint8_t*>(t->data);
        sync();
        const std::vector<uint8_t> before = e4m3_block0(wp, (int)t->shape[1], l1);
        dspark::sim_fp4(wp, static_cast<uint8_t*>(ts->data), (int)t->shape[0], (int)t->shape[1], l1, st);
        sync();
        const int ok = check_fp4(before, e4m3_block0(wp, (int)t->shape[1], l1));
        if (rank == 0 && n == 0) std::printf("DSPARK_SIM: %s block 0: %d of 1024 values MXFP4's\n", nm.c_str(), ok);
        if (ok < 1024) die("DSPARK_SIM: %s block 0: only %d of 1024 values MXFP4's", nm.c_str(), ok);
        ++n;
      }
    }
    if (has("fp4head")) {
      if (!dw.head8) die("DSPARK_SIM=fp4head needs --draft-fp8 (and not --draft-head4)");
      uint8_t* hp = const_cast<uint8_t*>(dw.head8);
      sync();
      const std::vector<uint8_t> before = e4m3_block0(hp, kDim, true);
      dspark::sim_fp4(hp, const_cast<uint8_t*>(dw.head8_s), dspark::kVocabRank, kDim, true, st);
      sync();
      const int ok = check_fp4(before, e4m3_block0(hp, kDim, true));
      if (rank == 0) std::printf("DSPARK_SIM: the FP8 head copy, block 0: %d of 1024 values MXFP4's\n", ok);
      if (ok < 1024) die("DSPARK_SIM: the head copy's block 0: only %d of 1024 values MXFP4's", ok);
      ++n;
    }
    if (has("fp8markov")) {
      if (dw.markov8) die("DSPARK_SIM=fp8markov with --draft-markov8: the pass reads the FP8 copy");
      uint8_t* mp = const_cast<uint8_t*>(dw.markov_head);
      sync();
      const std::vector<float> before = bf16_l2_block0(mp, dspark::kMarkov);
      dspark::sim_fp8_l2(mp, dspark::kVocabRank, dspark::kMarkov, st);
      sync();
      const int ok = check_fp8(before, bf16_l2_block0(mp, dspark::kMarkov));
      if (rank == 0) std::printf("DSPARK_SIM: the Markov head, block 0: %d of 1024 values e4m3's\n", ok);
      if (ok < 1024) die("DSPARK_SIM: the Markov head's block 0: only %d of 1024 values e4m3's", ok);
      ++n;
    }
    if (rank == 0) std::printf("DSPARK_SIM=%s: %d tensors rounded in place\n", sim, n);
  }
  sync();
  cudaFree(hc_tmp);
  sp.draft = std::make_unique<dspark::Draft>(dw, rank, sp.comm.get(), sp.rope, nunits);
  sp.draft->use_slot(cur_unit);
  if (opt.tree_probe) sp.draft->enable_probe();
  // stack4: DSGB10_CF_MLP=FILE (dspark::kCfWords fp32 words; the same file on every rank, or the start dies) turns the
  // learned confidence gate of one-session drafts on; DSGB10_CF_DBG=1|2: measurement only (dspark.h enable_cf)
  if (const char* cf = getenv("DSGB10_CF_MLP"); cf && *cf) {
    std::string path = cf;
    if (path.rfind("~/", 0) == 0 && getenv("HOME")) path = std::string(getenv("HOME")) + path.substr(1);
    std::vector<float> w(dspark::kCfWords + 1);
    FILE* f = std::fopen(path.c_str(), "rb");
    const size_t n = f ? std::fread(w.data(), 4, w.size(), f) : 0;
    if (f) std::fclose(f);
    if (n != (size_t)dspark::kCfWords) die("spec: DSGB10_CF_MLP=%s: %zu words, not %d", path.c_str(), n, dspark::kCfWords);
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n * 4; ++i) h = (h ^ reinterpret_cast<const uint8_t*>(w.data())[i]) * 16777619u;
    const int dbg = getenv("DSGB10_CF_DBG") ? atoi(getenv("DSGB10_CF_DBG")) : 0;
    sp.draft->enable_cf(w.data(), dbg);
    std::fprintf(stderr, "spec: rank %d: confidence MLP %s (hash %08x, dbg %d) for one-session drafts\n", rank, path.c_str(), h, dbg);
  }
  // couple: DSGB10_GCOUPLE=Td[,Td2,..] (the drafter temperature factor per depth, the last one repeats; unset or 0: off):
  // sessions on the Gumbel path (DSGB10_GSAMPLE; ops::kSampGumbel) get Gumbel-coupled drafts (dspark.h)
  if (const char* e = getenv("DSGB10_GCOUPLE"); e && *e && atof(e) > 0.) {
    static_assert(sizeof(dspark::NoiseSamp) == sizeof(ops::StepSamp) && offsetof(dspark::NoiseSamp, seed) == offsetof(ops::StepSamp, seed) &&
                  offsetof(dspark::NoiseSamp, temperature) == offsetof(ops::StepSamp, temperature) &&
                  offsetof(dspark::NoiseSamp, top_k) == offsetof(ops::StepSamp, top_k) && dspark::kNoiseGumbel == ops::kSampGumbel,
                  "dspark::NoiseSamp is ops::StepSamp");
    float td[dspark::kDraft];
    int n = 0;
    for (const char* p = e; n < dspark::kDraft && *p;) {
      char* end = nullptr;
      const float v = std::strtof(p, &end);
      if (end == p || !(v > 0.f) || v > 4.f) die("spec: DSGB10_GCOUPLE=%s: Td[,Td2,..], each in (0, 4]", e);
      td[n++] = v;
      p = *end == ',' ? end + 1 : end;
      if (*end && *end != ',') die("spec: DSGB10_GCOUPLE=%s", e);
    }
    for (int j = n; j < dspark::kDraft; ++j) td[j] = td[n - 1];
    if (!in_d) die("spec: DSGB10_GCOUPLE before the step input exists");
    sp.draft->set_couple(reinterpret_cast<const dspark::NoiseSamp*>(in_d->samp), td);
    if (rank == 0)
      std::fprintf(stderr, "spec: coupled drafts for sessions on the Gumbel path (DSGB10_GCOUPLE): Td %.3g %.3g %.3g %.3g %.3g %.3g %.3g\n",
                   td[0], td[1], td[2], td[3], td[4], td[5], td[6]);
  }
  // DSGB10_TOP2 (default 0): draft-only top-8 (4 ranks x top-2) exact-Gumbel draft switcher for T > 0.
  if (const char* e = getenv("DSGB10_TOP2"); e && *e && std::strcmp(e, "0") != 0) {
    static_assert(sizeof(dspark::NoiseSamp) == sizeof(ops::StepSamp) &&
                      offsetof(dspark::NoiseSamp, seed) == offsetof(ops::StepSamp, seed) &&
                      offsetof(dspark::NoiseSamp, temperature) == offsetof(ops::StepSamp, temperature) &&
                      offsetof(dspark::NoiseSamp, top_k) == offsetof(ops::StepSamp, top_k) &&
                      dspark::kNoiseGumbel == ops::kSampGumbel,
                  "dspark::NoiseSamp is ops::StepSamp");
    dspark::Top2Cfg cfg{};
    cfg.on = 1;
    if (std::strcmp(e, "1") != 0) {
      const int got = std::sscanf(e, "%f,%f,%f,%f,%f,%f", &cfg.a_p95, &cfg.b_p95, &cfg.dmax_p95, &cfg.a_p10, &cfg.b_p10,
                                  &cfg.dmax_p10);
      if (got != 6) die("spec: DSGB10_TOP2=%s (0, 1, or a95,b95,d95,a10,b10,d10)", e);
    }
    if (!in_d) die("spec: DSGB10_TOP2 before step input exists");
    sp.draft->set_top2(reinterpret_cast<const dspark::NoiseSamp*>(in_d->samp), cfg);
    if (rank == 0)
      std::fprintf(stderr, "spec: exact-Gumbel top-8 draft switcher (DSGB10_TOP2): p95(%.2f,%.2f,%.2f) p10(%.2f,%.2f,%.2f)\n",
                   cfg.a_p95, cfg.b_p95, cfg.dmax_p95, cfg.a_p10, cfg.b_p10, cfg.dmax_p10);
  }
  if (ddtree::enabled()) {
    sp.draft->enable_ddtree(ddtree::d2child_on());
    if (rank == 0)
      std::fprintf(stderr, "spec: DDTree Phase 4B enabled (DSGB10_DDTREE=%d, thresh=%.2f, margin=%.2f, d2child=%d)\n",
                   ddtree::mode(), ddtree::thresh(), ddtree::margin(), ddtree::d2child_on() ? 1 : 0);
  }
  static_assert(kDecodeRows <= dspark::kMaxHidden, "a batch spec step's rows fit the draft module's main_hidden tap");
  sp.mh = dalloc<uint16_t>((size_t)kMaxRows * dspark::kMainK);
  if (const char* e = getenv("DSGB10_MH_DUMP"); e && *e && rank == (getenv("DSGB10_MH_RANK") ? atoi(getenv("DSGB10_MH_RANK")) : 3))
    sp.mhd = halloc<uint16_t>((size_t)ops::kOutSlots * kMaxSessRows * dspark::kMainK);
  sp.ss = dalloc<ops::SpecState>(ops::kMaxSess);  // [0] the one-session step's; B3's entries' [k]
  sp.bents = std::min({ops::kMaxSess, nslots, spec_wide_rows() ? ops::kMaxSess : kMaxSpecEnts});  // wide64: 16
  sp.row0 = dalloc<int>(ops::kMaxSess);
  sp.stab = dalloc<int>((size_t)ops::kMaxSess * dspark::kMaxAcc);
  // B3 phase 2a: the draft passes over the entries (spec_batch_passes' list and tables, the draft module's
  // batch buffers), with session slots only
  static_assert(ops::kMaxSess <= dspark::kMaxEnts, "every batch entry keeps an anchor and results in the draft module");
  static_assert(ops::kDrafts == dspark::kDraft, "a pass's rows per entry are the drafter's");
  sp.bent = dalloc<int>(ops::kMaxSess);
  sp.pstab = dalloc<int>((size_t)ops::kMaxSess * ops::kDrafts);
  sp.mism = dalloc<unsigned>(1);
  if (sp.bents >= 2) {
    sp.draft->enable_batch();
    sp.ab_src = dalloc<int>(kMaxRows);
    sp.ab_pos = dalloc<int>(kMaxRows);
    sp.ab_slot = dalloc<int>(kMaxRows);
    sp.ab_csrc = dalloc<int>(kMaxRows);
    sp.ab_cpos = dalloc<int>(kMaxRows);
    sp.ab_cslot = dalloc<int>(kMaxRows);
    sp.ab_meta = dalloc<int>(4);
    sp.ver_seq_h = halloc<Spec::VerSeq>(ops::kOutSlots);
    std::memset(sp.ver_seq_h, 0, sizeof(Spec::VerSeq) * ops::kOutSlots);
  }
  sp.copy = spec_copy_env() && sp.bents >= 2;  // copy drafts (spec.h)
  const bool wide_multi_chunk = sp.bents >= 2 && (sp.copy || spec_wide_rows() > kDecodeRows);
  if (wide_multi_chunk) {
    sp.acc = dalloc<int>(3 * (size_t)ops::kMaxSess);
    sp.clp = dalloc<int>(16);
    sp.csave = dalloc<float>((size_t)3 * 2 * kMaxRows * kHead);
    CUDA_CHECK(cudaMemsetAsync(sp.clp, 0, 16 * sizeof(int), st));
    CUDA_CHECK(cudaMemsetAsync(sp.csave, 0, (size_t)3 * 2 * kMaxRows * kHead * sizeof(float), st));
    if (rank == 0 && sp.copy)
      std::printf("spec: copy drafts on (DSGB10_COPY): batch spec steps take copy windows, up to %d rows a step\n",
                  spec_row_cap());
  }
  // the prefill's seed rows, sized for a 4096-row chunk with snapshots every 1024 (768 rows in 96
  // groups, 384 on the last rank), so that a prefill rarely has to grow them (which synchronises)
  sp.pf_rows = kSpecPfRows + 2 * kSnapRows, sp.pf_groups = 128;
  sp.pf_mh = dalloc<uint16_t>((size_t)kRanks * sp.pf_rows * dspark::kMainK);
  sp.pf_acc = dalloc<int>(2 * (size_t)sp.pf_groups);
  sp.pf_acc_h = halloc<int>(2 * (size_t)sp.pf_groups);
  if (spec_pld_mode() > 0 || spec_pld_batch_on() || dspark::draft_rows() > kMaxSessRows - 1) {
    sp.acc1_cnt = dalloc<int>(1);
    sp.acc1_pos = dalloc<int>(1);
    sp.acc2_cnt = dalloc<int>(1);
    sp.acc2_pos = dalloc<int>(1);
  }
  if (spec_pld_mode() > 0 || spec_pld_batch_on()) {
    sp.pld_slots = std::max(1, std::min(nslots, kMaxSlots));
    sp.pld_tok = dalloc<int>(kDecodeRows);
    sp.pld_surv = dalloc<float>(kDecodeRows);
    sp.pld_btok = dalloc<int>((size_t)ops::kMaxSess * ops::kSessTok);
    sp.pld_bsurv = dalloc<float>((size_t)ops::kMaxSess * ops::kSessTok);
    sp.pld_hist = dalloc<int>((size_t)sp.pld_slots * kPldHistCap);
    sp.pld_lo = dalloc<int>(sp.pld_slots);
    sp.pld_prefix = dalloc<int>((size_t)sp.pld_slots * kPldPrefixCap);
    sp.pld_prefix_len = dalloc<int>(sp.pld_slots);
    sp.pld_unit_to_slot = dalloc<int>(kMaxUnits);
    sp.pld_stage_h = halloc<int>((size_t)sp.pld_slots * (kPldHistCap + 1));
    sp.pld_prefix_stage_h = halloc<int>((size_t)sp.pld_slots * (kPldPrefixCap + 1));
    int u2s[kMaxUnits] = {};
    for (int s = 0; s < nslots && s < sp.pld_slots; ++s)
      if (unit_of[s] >= 0 && unit_of[s] < kMaxUnits) u2s[unit_of[s]] = s;
    CUDA_CHECK(cudaMemcpyAsync(sp.pld_unit_to_slot, u2s, sizeof u2s, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemsetAsync(sp.pld_tok, 0, kDecodeRows * sizeof(int), st));
    CUDA_CHECK(cudaMemsetAsync(sp.pld_surv, 0, kDecodeRows * sizeof(float), st));
    CUDA_CHECK(cudaMemsetAsync(sp.pld_btok, 0, (size_t)ops::kMaxSess * ops::kSessTok * sizeof(int), st));
    CUDA_CHECK(cudaMemsetAsync(sp.pld_bsurv, 0, (size_t)ops::kMaxSess * ops::kSessTok * sizeof(float), st));
    CUDA_CHECK(cudaMemsetAsync(sp.pld_hist, 0, (size_t)sp.pld_slots * kPldHistCap * sizeof(int), st));
    CUDA_CHECK(cudaMemsetAsync(sp.pld_lo, 0, (size_t)sp.pld_slots * sizeof(int), st));
    CUDA_CHECK(cudaMemsetAsync(sp.pld_prefix, 0, (size_t)sp.pld_slots * kPldPrefixCap * sizeof(int), st));
    CUDA_CHECK(cudaMemsetAsync(sp.pld_prefix_len, 0, (size_t)sp.pld_slots * sizeof(int), st));
    if (rank == 0)
      std::fprintf(stderr,
                   "spec: Consensus PLD on (DSGB10_PLD=%d, cap=%d, thresh=%.2f, accept=%.2f, ratio=%d, samp=%d, "
                   "batch=%d, slots=%d, hist=%d+prefix=%d)\n",
                   spec_pld_mode(), spec_pld_cap(), spec_pld_thresh(), spec_pld_accept(), spec_step_ms16().mode,
                   spec_pld_samp_on() ? 1 : 0, spec_pld_batch_on() ? 1 : 0, sp.pld_slots,
                   (spec_pld_mode() >= 13 || spec_pld_batch_on()) ? kPldHistCap : 8192,
                   (spec_pld_mode() >= 13 || spec_pld_batch_on()) ? kPldPrefixCap : 0);
  }
  sync();
}

void Model::Impl::spec_head_coded() {
  if (!spec->graphs.empty()) die("model: code_head after a spec step was captured");
  if (!opt.draft_fp8 && !opt.draft_head4) spec->draft->set_head_coded(head);  // dspark's Weights::head is this slot too
}

void Model::Impl::spec_copy_save(int k, int R, cudaStream_t s) {
  if (!spec || !spec->csave || k < 0 || k > 2) return;
  if (!g_ctail && (!spec->copy || exact_solo())) return;
  k_copy_save<<<R, 128, 0, s>>>(ckvf, cscf, spec->csave + (size_t)k * 2 * kMaxRows * kHead);
  CUDA_CHECK(cudaGetLastError());
}

void Model::Impl::spec_hidden(int L, int R) {
  dspark::main_hidden(U(x), R, L - kSpecLayer0, spec->mh, true, st);
}

// ---- prefill: the draft module's windows -------------------------------------------------------------

void Model::Impl::spec_prefill_hidden(int L, int a, int M, const std::vector<int>& snaps) {
  if (L < kSpecLayer0) return;
  NVTX_RANGE("spec_hidden L%02d", L);
  Spec& sp = *spec;
  const Prefill& p = *pf;
  int C;
  const auto gs = pf_groups(a, M, p.rq, snaps, C);
  if (C > sp.pf_rows || (int)gs.size() > sp.pf_groups) {  // more rows than room for
    sync();
    cudaFree(sp.pf_mh);
    cudaFree(sp.pf_acc);
    cudaFreeHost(sp.pf_acc_h);
    sp.pf_rows = std::max(sp.pf_rows, C), sp.pf_groups = std::max(sp.pf_groups, (int)gs.size());
    sp.pf_mh = dalloc<uint16_t>((size_t)kRanks * sp.pf_rows * dspark::kMainK);
    sp.pf_acc = dalloc<int>(2 * (size_t)sp.pf_groups);
    sp.pf_acc_h = halloc<int>(2 * (size_t)sp.pf_groups);
  }
  // this rank's rows (p.x row 0 is the chunk's row p.r0) into its block
  for (const PfGroup& g : gs)
    if (g.owner == rank)
      dspark::main_hidden(U(p.x) + (size_t)(g.pos - a - p.r0) * kHcDim, g.rows, L - kSpecLayer0,
                          sp.pf_mh + ((size_t)rank * C + g.row) * dspark::kMainK, false, st);
}

void Model::Impl::spec_prefill_accept(int a, int M, int handle, const std::vector<int>& snaps, bool ced,
                                      bool sampled) {
  NVTX_RANGE("spec_accept");
  if (ced) {  // the replay's rows (ced_replay: spec_prefill_hidden(L, P - 128, 128, {})), then a snapshot at P
    if (!sampled) return;
    const int P = a + M;
    std::vector<int> at_end;
    if (std::count(snaps.begin(), snaps.end(), P)) at_end.push_back(P);
    return spec_prefill_accept(P - kReplay, kReplay, handle, at_end, false, true);
  }
  Spec& sp = *spec;
  int C;
  const auto gs = pf_groups(a, M, pf->rq, snaps, C);
  const comm::AgSeg seg{sp.pf_mh + (size_t)rank * C * dspark::kMainK, sp.pf_mh, (size_t)C * dspark::kMainK * 2};
  comm::allgather_multi(ch, &seg, 1, st);
  for (size_t i = 0; i < gs.size(); ++i) sp.pf_acc_h[2 * i] = gs[i].rows, sp.pf_acc_h[2 * i + 1] = gs[i].pos;
  // pinned staging: the next chunk's prefill() drains before it is written again
  CUDA_CHECK(cudaMemcpyAsync(sp.pf_acc, sp.pf_acc_h, gs.size() * 8, cudaMemcpyHostToDevice, st));
  for (size_t i = 0; i < gs.size(); ++i) {
    const PfGroup& g = gs[i];
    sp.draft->accept(sp.pf_mh + ((size_t)g.owner * C + g.row) * dspark::kMainK, sp.pf_acc + 2 * i,
                     sp.pf_acc + 2 * i + 1, st);
    if (g.snap >= 0) state_snap_spec(handle, g.snap);  // a snapshot's windows
  }
  // Phase 4A: Seed per-slot pld_prefix[0..min(4096, prompt_len)) during prompt start prefill chunks.
  if (a < kPldPrefixCap && (spec_pld_mode() >= 13 || spec_pld_batch_on()) && sp.pld_prefix)
    seed_pld_prefix_prefill(sp, cur_slot, a + M, hist, st);
}

// ---- the spec step -------------------------------------------------------------------------------------

cudaGraphExec_t Model::Impl::spec_graph(int ctx) {
  Spec& sp = *spec;
  const auto it = sp.graphs.find(graph_key(ctx));
  if (it != sp.graphs.end()) return it->second;
  const clock_t t0 = clock();
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  const auto mode = cudaStreamCaptureModeThreadLocal;
  cudaGraph_t g, cap;
  CUDA_CHECK(cudaGraphCreate(&g, 0));
  cudaGraphConditionalHandle h_body{}, h_head{}, h_fb{};
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_body, g, 0, 0));
  const int pld_mode = spec_pld_mode();
  const int pld_cap = pld_mode > 0 ? spec_pld_cap() : 0;
  const bool pld_on = pld_mode > 0 && (pld_cap > dspark::draft_rows() || pld_mode >= 13);
  const bool need_r16 = pld_on || dspark::draft_rows() > kMaxSessRows - 1;
  const int pld_samp = spec_pld_samp_on() ? 1 : 0;
  const int kBodies =
      need_r16 ? std::min(kDecodeRows, std::max(dspark::draft_rows(), pld_on ? pld_cap : 0) + 1) : kMaxSessRows;
  const int cert_bodies = (cert.on && head_coded) ? kBodies : 0;  // stack4 + Phase 3C: Mode 0/1/2 certified head for R=1..kBodies
  const bool cert_fb = cert_bodies > 0 && cert.delta_scale > 0.f;
  const bool fb_switch = need_r16;
  if (cert_bodies > 0) CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_head, g, 0, 0));
  if (cert_fb) CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_fb, g, 0, 0));
  // the step's rows, and the switch's value
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, nullptr, nullptr, 0, mode));
  k_spec_in<<<1, 128, 0, st>>>(in_h, in_ctr, sp.ss, in_d, h_body, cert_bodies > 0 ? 1 : 0, h_head, kBodies,
                               cert_bodies, cert.sampled ? 1 : 0, cert.delta_scale > 0.f ? 1 : 0, cert.active,
                               cert.fb_flag, skip_ix_d, tetris_on ? &tetris_masks->valid_taps : nullptr);
  CUDA_CHECK(cudaGetLastError());
  cudaStreamCaptureStatus cs;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
  const std::vector<cudaGraphNode_t> head(deps, deps + nd);
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  // the body switch: body R - 1 runs R rows (shared between plain and certified heads when cert_bodies > 0).
  cudaGraphNodeParams cp{};
  cp.type = cudaGraphNodeTypeConditional;
  cp.conditional.handle = h_body;
  cp.conditional.type = cudaGraphCondTypeSwitch;
  cp.conditional.size = kBodies;
  cudaGraphNode_t sw;
  CUDA_CHECK(cudaGraphAddNode(&sw, g, head.data(), nullptr, head.size(), &cp));
  const ops::CertSample cs_ctx = cert_bodies > 0 ? cert_sample_ctx(h_fb, cert_fb, fb_switch) : ops::CertSample{};
  mh_on = true;
  for (int i = 0; i < kBodies; ++i) {
    const int R = i + 1;
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, cp.conditional.phGraph_out[i], nullptr, nullptr, 0, mode));
    if (cert_bodies > 0) {
      forward_body(R, ctx, 0, nullptr, 0);
    } else {
      forward_rows(R, ctx, 0, nullptr, 0);
      if (need_r16)
        ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss,
                    R <= ops::kLowRows ? ops::kLowRows : kDecodeRows);
    }
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  }
  mh_on = false;
  size_t nodes = 0;
  for (int i = 0; i < kBodies; ++i) {
    size_t k = 0;
    CUDA_CHECK(cudaGraphGetNodes(cp.conditional.phGraph_out[i], nullptr, &k));
    nodes += k;
  }
  cudaGraphNode_t after_sw = sw;
  if (cert_bodies > 0) {
    cudaGraphNodeParams hp{};
    hp.type = cudaGraphNodeTypeConditional;
    hp.conditional.handle = h_head;
    hp.conditional.type = cudaGraphCondTypeSwitch;
    hp.conditional.size = kBodies + cert_bodies;
    cudaGraphNode_t sw_head;
    CUDA_CHECK(cudaGraphAddNode(&sw_head, g, &sw, nullptr, 1, &hp));
    for (int i = 0; i < kBodies + cert_bodies; ++i) {
      const bool is_cert = i >= kBodies;
      const int R = is_cert ? (i - kBodies + 1) : (i + 1);
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, hp.conditional.phGraph_out[i], nullptr, nullptr, 0, mode));
      forward_head(R, is_cert, 0, nullptr, 0);
      if (need_r16)
        ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss,
                    R <= ops::kLowRows ? ops::kLowRows : kDecodeRows, cs_ctx);
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
      size_t k = 0;
      CUDA_CHECK(cudaGraphGetNodes(hp.conditional.phGraph_out[i], nullptr, &k));
      nodes += k;
    }
    after_sw = sw_head;
  }
  // the verdicts, optional Mode-2 exact fallback (h_fb), optional DDTree verify/commit, optional TETRIS commit, draft accept, draft, spec_next
  const int* slot = nunits > 1 ? in_d->slot : nullptr;
  static const int dynL = getenv("DSGB10_DRAFT_DYN") ? atoi(getenv("DSGB10_DRAFT_DYN")) : 0;
  const int draft_rows = dspark::draft_rows();
  const bool ddtree_on = ddtree::enabled();
  ddtree::TreeCommitArgs ddtree_tc{};
  if (ddtree_on) {
    for (int L = 0; L < kLayers; ++L) {
      ddtree_tc.ring_kv0[L] = ring_kv0[L];
      ddtree_tc.ring_sc0[L] = ring_sc0[L];
    }
    ddtree_tc.ring_kv_stride = kRingKvBytes;
    ddtree_tc.ring_sc_stride = kRingScBytes;
    for (int L : {2, 8, 14, 20}) {
      const int k = kv_slot(L);
      ddtree_tc.ckv0[k] = kvs0[k].ckv;
      ddtree_tc.csc0[k] = kvs0[k].csc;
      ddtree_tc.ik0[k] = kvs0[k].ik;
      ddtree_tc.iksc0[k] = kvs0[k].iksc;
      ddtree_tc.max_ksc0[k] = kvs0[k].max_ksc;
      ddtree_tc.carry_kv0[k] = kvs0[k].carry_kv;
      ddtree_tc.carry_sc0[k] = kvs0[k].carry_sc;
      ddtree_tc.tree_carry_kv[k] = kvs0[k].tree_carry_kv;
      ddtree_tc.tree_carry_sc[k] = kvs0[k].tree_carry_sc;
      ddtree_tc.kv_cap[k] = kvs0[k].cap;
      ddtree_tc.kv_ratio[k] = ratio_of(L);
      ddtree_tc.kv_scratch_abs[k] = nunits * kvs0[k].cap;
      ddtree_tc.max_ksc_stride[k] = kvs0[k].max_ksc_stride();
    }
    ddtree_tc.mh = sp.mh;
    ddtree_tc.nunits = nunits;
  }
  if (need_r16) {
    cudaGraphNode_t post_samp = after_sw;
    if (cert_fb) {
      cudaGraphNodeParams fbp{};
      fbp.type = cudaGraphNodeTypeConditional;
      fbp.conditional.handle = h_fb;
      fbp.conditional.type = cudaGraphCondTypeSwitch;
      fbp.conditional.size = 3;  // 0: no-op, 1: R<=8 fallback, 2: R=9..16 fallback
      cudaGraphNode_t n_fb;
      CUDA_CHECK(cudaGraphAddNode(&n_fb, g, &post_samp, nullptr, 1, &fbp));
      for (int c = 1; c <= 2; ++c) {
        const int mr = c == 1 ? ops::kLowRows : kDecodeRows;
        CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, fbp.conditional.phGraph_out[c], nullptr, nullptr, 0, mode));
        cert_head_fallback(mr, c == 2);
        ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, mr);
        CUDA_CHECK(cudaStreamEndCapture(st, &cap));
        size_t k = 0;
        CUDA_CHECK(cudaGraphGetNodes(fbp.conditional.phGraph_out[c], nullptr, &k));
        nodes += k;
      }
      post_samp = n_fb;
    }
    sp.nodes = nodes;
    cudaGraphConditionalHandle hacc2;
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&hacc2, g, 0, 0));
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, &post_samp, nullptr, 1, mode));
    if (ddtree_on) {
      ddtree::k_tree_verify<<<1, 32, 0, st>>>(in_d, fb, out_h, sp.ss, tetris_on ? tetris_masks : nullptr);
      ddtree::k_tree_commit<<<ddtree::kCommitBlocks, 128, 0, st>>>(in_d, sp.ss, ddtree_tc);
      CUDA_CHECK(cudaGetLastError());
    }
    if (pld_on && sp.pld_hist)
      k_pld_record<<<1, 32, 0, st>>>(in_d, sp.ss, sp.pld_hist, sp.pld_lo, sp.pld_unit_to_slot, sp.pld_slots, pld_mode);
    if (tetris_on) k_tetris_commit_solo<<<1, 32, 0, st>>>(in_d, sp.ss, tetris_states, tetris_masks, kMaxUnits);
    if (sp.mhd) k_mh_dump<<<kMaxSessRows, 256, 0, st>>>(sp.mh, in_d, sp.mhd);
    k_spec_acc_split<<<1, 32, 0, st>>>(sp.ss, sp.acc1_cnt, sp.acc1_pos, sp.acc2_cnt, sp.acc2_pos, hacc2);
    sp.draft->accept(sp.mh, sp.acc1_cnt, sp.acc1_pos, st, slot);
    CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
    const std::vector<cudaGraphNode_t> acc1_tail(deps, deps + nd);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));

    cudaGraphNodeParams ap2{};
    ap2.type = cudaGraphNodeTypeConditional;
    ap2.conditional.handle = hacc2;
    ap2.conditional.type = cudaGraphCondTypeIf;
    ap2.conditional.size = 1;
    cudaGraphNode_t if_acc2;
    CUDA_CHECK(cudaGraphAddNode(&if_acc2, g, acc1_tail.data(), nullptr, acc1_tail.size(), &ap2));
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, ap2.conditional.phGraph_out[0], nullptr, nullptr, 0, mode));
    sp.draft->accept(sp.mh + (size_t)dspark::kMaxAcc * dspark::kMainK, sp.acc2_cnt, sp.acc2_pos, st,
                     slot ? slot + dspark::kMaxAcc : nullptr);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, &if_acc2, nullptr, 1, mode));
  } else {
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, &after_sw, nullptr, 1, mode));
    ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, ops::kLowRows, cs_ctx);
    if (cert_fb) {
      CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
      const std::vector<cudaGraphNode_t> samp_tail(deps, deps + nd);
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
      cudaGraphNodeParams fbp{};
      fbp.type = cudaGraphNodeTypeConditional;
      fbp.conditional.handle = h_fb;
      fbp.conditional.type = cudaGraphCondTypeIf;
      fbp.conditional.size = 1;
      cudaGraphNode_t n_fb;
      CUDA_CHECK(cudaGraphAddNode(&n_fb, g, samp_tail.data(), nullptr, samp_tail.size(), &fbp));
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, fbp.conditional.phGraph_out[0], nullptr, nullptr, 0, mode));
      cert_head_fallback(ops::kLowRows, false);
      ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, ops::kLowRows);
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
      size_t k = 0;
      CUDA_CHECK(cudaGraphGetNodes(fbp.conditional.phGraph_out[0], nullptr, &k));
      nodes += k;
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, &n_fb, nullptr, 1, mode));
    }
    sp.nodes = nodes;
    if (ddtree_on) {
      ddtree::k_tree_verify<<<1, 32, 0, st>>>(in_d, fb, out_h, sp.ss, tetris_on ? tetris_masks : nullptr);
      ddtree::k_tree_commit<<<ddtree::kCommitBlocks, 128, 0, st>>>(in_d, sp.ss, ddtree_tc);
      CUDA_CHECK(cudaGetLastError());
    }
    if (tetris_on) k_tetris_commit_solo<<<1, 32, 0, st>>>(in_d, sp.ss, tetris_states, tetris_masks, kMaxUnits);
    if (sp.mhd) k_mh_dump<<<kMaxSessRows, 256, 0, st>>>(sp.mh, in_d, sp.mhd);  // stack4: data collection
    // the step's session's windows (every entry of its slot table holds its slot)
    sp.draft->accept(sp.mh, &sp.ss->count, &sp.ss->pos0, st, slot);
  }
  if (dynL > 0 && draft_rows > dspark::kDraftModel) {  // blk7: a switch over two draft passes (5 rows / the long block)
    cudaGraphConditionalHandle hd;
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&hd, g, 0, 0));
    k_spec_dyn<<<1, 32, 0, st>>>(sp.ss, hd, dynL);
    CUDA_CHECK(cudaGetLastError());
    const cudaGraphNode_t* ddeps = nullptr;
    size_t dn = 0;
    CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &ddeps, nullptr, &dn));
    const std::vector<cudaGraphNode_t> dtail(ddeps, ddeps + dn);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    cudaGraphNodeParams dp{};
    dp.type = cudaGraphNodeTypeConditional;
    dp.conditional.handle = hd;
    dp.conditional.type = cudaGraphCondTypeSwitch;
    dp.conditional.size = 2;
    cudaGraphNode_t dsw;
    CUDA_CHECK(cudaGraphAddNode(&dsw, g, dtail.data(), nullptr, dtail.size(), &dp));
    for (int b = 0; b < 2; ++b) {
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, dp.conditional.phGraph_out[b], nullptr, nullptr, 0, mode));
      sp.draft->draft(&sp.ss->bonus, st, slot, b ? draft_rows : dspark::kDraftModel);
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    }
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, &dsw, nullptr, 1, mode));
    if (rank == 0 && !sp.quiet) std::printf("spec: draft pass by step (DSGB10_DRAFT_DYN=%d): %d rows after %d accepted drafts, else %d\n", dynL, draft_rows, dynL, dspark::kDraftModel);
  } else {
    sp.draft->draft(&sp.ss->bonus, st, slot);
  }
  if (opt.tree_probe) {  // EXPERIMENT (docs/engine.md, "Draft trees")
    sp.draft->probe(in_d->probe, st);
    k_probe_out<<<1, 128, 0, st>>>(in_d, sp.draft->probe_out(), out_h);
  }
  const StepMs16 ms16 = spec_step_ms16();
  if (pld_on) {
    k_spec_pld_ext<<<1, 256, 0, st>>>(in_d, sp.ss, sp.draft->tokens(), sp.draft->survival(), draft_rows, dynL,
                                      sp.pld_tok, sp.pld_surv, pld_cap, sp.pld_hist, sp.pld_lo, sp.pld_prefix,
                                      sp.pld_prefix_len, sp.pld_unit_to_slot, sp.pld_slots, pld_mode,
                                      spec_pld_thresh(), pld_samp);
    CUDA_CHECK(cudaGetLastError());
    k_spec_next<<<1, 32, 0, st>>>(in_d, sp.ss, sp.pld_tok, sp.pld_surv, out_h, sp.draft->cf_raw(), pld_cap,
                                  spec_pld_accept(), ms16, draft_rows, dynL, pld_samp, pld_mode >= 13 ? 1 : 0,
                                  ddtree_on ? 1 : 0);
  } else {
    k_spec_next<<<1, 32, 0, st>>>(in_d, sp.ss, sp.draft->tokens(), sp.draft->survival(), out_h, sp.draft->cf_raw(),
                                  0, -1.f, ms16, draft_rows, dynL, 0, 0, ddtree_on ? 1 : 0);
  }
  if (ddtree_on) {
    ddtree::k_tree_build_in<<<1, 32, 0, st>>>(in_d, sp.ss, pld_on ? sp.pld_tok : sp.draft->tokens(),
                                              pld_on ? sp.pld_surv : sp.draft->survival(), sp.draft->top2(),
                                              sp.draft->d2child(), out_h, ddtree::thresh(), ddtree::d2child_thresh(),
                                              ddtree::mode(), ddtree::margin());
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  cudaGraphExec_t e;
  CUDA_CHECK(cudaGraphInstantiate(&e, g, cudaGraphInstantiateFlagUseNodePriority));
  CUDA_CHECK(cudaGraphDestroy(g));
  CUDA_CHECK(cudaGraphUpload(e, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  sp.graphs.emplace(graph_key(ctx), e);
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  if (rank == 0 && !sp.quiet)
    std::printf("spec: the step graph of context %d (%zu nodes in its bodies) in %.2f s (CPU), %.1f MiB of device "
                "memory\n", ctx, nodes, (double)(clock() - t0) / CLOCKS_PER_SEC, ((double)free0 - (double)free1) / 1048576.0);
  return e;
}

// B3 (docs/batching.md): the batch spec step of a context bucket, drafts across sessions. The one-session
// step's shape, with the rows laid out on the device (k_spec_in_batch), the verdicts per entry (k_sample);
// then the accepts under if nodes, one per entry (from its rows (row0) into its slot's windows (its slot
// table), its anchor into the draft module's batch_start()[k]); then one draft pass over the entries on
// (phase 2a: a switch over their number S, body S - 1 running passes of at most dspark::kBatchEnts entries
// over the compact list, each pass draft_batch with the weights read once); then one gate kernel over the
// entries and the publication. The passes run one after the other (they share the draft module's batch
// buffers, and the ring's collectives run in one order on every rank). Captured only with Options::slots
// > 1; the one-session graph above is not touched.
cudaGraphExec_t Model::Impl::spec_batch_graph(int ctx, bool cg) {
  Spec& sp = *spec;
  // copy drafts: with DSGB10_EXACT_SOLO, verify steps of one entry with a copy window run cgraphs (cg=true) with
  // exact solo bodies (1..kLowRows + exact wide buckets). Phase 4A: when DSGB10_COPY_SHARED > 0 && !has_oea (100%
  // lossless), bgraphs (cg=false) also captures copyt (copy tail + carry save) while keeping xmask=0 (EXACT_SOLO
  // stays strictly in cgraphs for S==1, zero capture explosion in bgraphs). Default (DSGB10_COPY_SHARED=0/unset or
  // DSGB10_OEA set): exact legacy behavior bit-for-bit.
  const bool two = sp.copy && exact_solo() != 0;
  if (!two) cg = false;
  const bool shared_copy = spec_copy_shared_unlock();
  const bool multi_acc = sp.csave != nullptr && (dspark::draft_rows_batch() > dspark::kMaxAcc - 1 || spec_pld_batch_on());
  const bool copyt = (sp.copy && (!two || cg || shared_copy)) || (!cg && multi_acc);  // this graph holds the copy tail
  const bool pld_batch = spec_pld_batch_on() && sp.pld_hist && sp.pld_btok && sp.pld_bsurv;
  auto& gmap = cg ? sp.cgraphs : sp.bgraphs;
  const auto it = gmap.find(graph_key(ctx));
  if (it != gmap.end()) return it->second;
  if (sp.bents < 2) die("model: a batch spec step needs Options::slots > 1");
  const clock_t t0 = clock();
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  const auto mode = cudaStreamCaptureModeThreadLocal;
  cudaGraph_t g, cap;
  CUDA_CHECK(cudaGraphCreate(&g, 0));
  cudaGraphConditionalHandle hsw, hpass;
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&hsw, g, 0, 0));
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&hpass, g, 0, 0));
  // DIAGNOSTICS (the batch graph's first instantiation failed on the ring, 2026-10-13): --bgraph-bodies N
  // captures N switch bodies only; --bgraph-noif runs the entries' accepts without if nodes (every entry's,
  // on or not: a check of the graph's structure, not of the outputs); --bgraph-check runs every entry's
  // one-session draft after the pass and counts the words that differ (k_spec_draft_check)
  // wide64 (DSGB10_WIDE=W, W > kDecodeRows): after the bodies of 1..16 rows, one per wide bucket up to W rows
  const int wide = spec_wide_rows();
  const int nwide = wide > kDecodeRows ? ops::spec_body(wide) - kDecodeRows + 1 : 0;
  const int bodies = opt.bgraph_bodies > 0 ? std::min(kDecodeRows, opt.bgraph_bodies) : kDecodeRows + nwide;
  // copy drafts (DSGB10_EXACT_SOLO): after them, an exact body for each wide bucket of the mask (one-entry steps)
  const int xall = (1 << nwide) - 1;
  const int xmask = (opt.bgraph_bodies > 0 || nwide == 0 || (two && !cg)) ? 0 : (exact_solo() & xall);
  const int pb = cg ? (int)dsk::kLowRows : bodies;  // the bodies of exact row counts (the copy graph: 1..kLowRows rows)
  int xbodies = 0, xrows[ops::kNumWideBuckets] = {};
  for (int i = 0; i < ops::kNumWideBuckets; ++i)
    if ((xmask >> i) & 1) xrows[xbodies++] = ops::wide_bucket_rows(i);
  const bool noif = opt.bgraph_noif, check = opt.bgraph_check;
  static const bool batch_acc_env = getenv("DSGB10_BATCH_ACC") && atoi(getenv("DSGB10_BATCH_ACC")) != 0;
  const bool batch_acc = batch_acc_env && !noif;
  const int total_bodies = pb + xbodies;
  const int cert_bodies = (cert.on && head_coded) ? std::min(pb, kDecodeRows) : 0;
  const bool cert_fb = cert_bodies > 0 && cert.delta_scale > 0.f;
  const bool fb_switch = cert_bodies > ops::kLowRows;
  cudaGraphConditionalHandle h_head{}, h_fb{};
  if (cert_bodies > 0) CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_head, g, 0, 0));
  if (cert_fb) CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_fb, g, 0, 0));
  IfHandles hif{}, hchk{};
  hif.n = (noif || batch_acc) ? 0 : sp.bents;  // a handle per if node, no more: a handle no node uses is an error at instantiate
  for (int k = 0; k < hif.n; ++k) CUDA_CHECK(cudaGraphConditionalHandleCreate(&hif.h[k], g, 0, 0));
  hchk.n = check ? sp.bents : 0;
  for (int k = 0; k < hchk.n; ++k) CUDA_CHECK(cudaGraphConditionalHandleCreate(&hchk.h[k], g, 0, 0));
  // the step's rows, the switch's value, the ifs' and the passes' switch's
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, nullptr, nullptr, 0, mode));
  k_spec_in_batch<<<1, 128, 0, st>>>(in_h, in_ctr, sp.ss, in_d, sp.row0, sp.stab, sp.bent, sp.pstab, hsw,
                                     cert_bodies > 0 ? 1 : 0, h_head, total_bodies, cert_bodies,
                                     cert.sampled ? 1 : 0, cert.delta_scale > 0.f ? 1 : 0, cert.active, cert.fb_flag,
                                     skip_ix_d, tetris_on ? &tetris_masks->valid_taps : nullptr, hif, hpass, hchk,
                                     dspark::draft_rows_batch(), xmask, pb, cg ? 1 : 0);
  CUDA_CHECK(cudaGetLastError());
  cudaStreamCaptureStatus cs;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
  const std::vector<cudaGraphNode_t> head(deps, deps + nd);
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  // the body switch: body b runs b + 1 rows, or a wide bucket's rows (shared with certified heads when cert_bodies > 0)
  cudaGraphNodeParams cp{};
  cp.type = cudaGraphNodeTypeConditional;
  cp.conditional.handle = hsw;
  cp.conditional.type = cudaGraphCondTypeSwitch;
  cp.conditional.size = total_bodies;
  cudaGraphNode_t sw;
  CUDA_CHECK(cudaGraphAddNode(&sw, g, head.data(), nullptr, head.size(), &cp));
  const ops::CertSample cs_ctx = cert_bodies > 0 ? cert_sample_ctx(h_fb, cert_fb, fb_switch) : ops::CertSample{};
  mh_on = true;
  for (int b = 0; b < total_bodies; ++b) {  // body b: b + 1 rows, or a wide bucket's rows (pad rows past the step's)
    const int R = b >= pb ? xrows[b - pb] : b < kDecodeRows ? b + 1 : ops::wide_bucket_rows(b - kDecodeRows);
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, cp.conditional.phGraph_out[b], nullptr, nullptr, 0, mode));
    g_xbody = b >= pb;  // copy drafts: the exact kernels (DSGB10_NORM_EXACT, DSGB10_WIDE_EXACT) in these bodies only
    g_ctail = copyt;
    if (cert_bodies > 0) {
      forward_body(R, ctx, 0, nullptr, 0);
    } else {
      forward_rows(R, ctx, 0, nullptr, 0);
    }
    g_xbody = false, g_ctail = false;
    if (cert_bodies == 0) {
      // the verdicts, per entry: the sampler's grid by the body's rows (16 rows: the launch of before wide64)
      ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss,
                  R > kDecodeRows ? kMaxRows : kDecodeRows);
    }
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  }
  mh_on = false;
  size_t nodes = 0;
  if (xbodies && rank == 0 && gmap.empty()) {
    std::fprintf(stderr, "model: DSGB10_EXACT_SOLO=%d: %d exact bodies (", xmask, xbodies);
    for (int i = 0; i < xbodies; ++i) std::fprintf(stderr, "%s%d", i ? ", " : "", xrows[i]);
    std::fprintf(stderr, " rows) for wide steps of one entry%s; every other step runs the bodies of before\n",
                 cg ? ", in the copy step graph (verify steps that carry a copy window)" : "");
  }
  for (int b = 0; b < total_bodies; ++b) {
    size_t k = 0;
    CUDA_CHECK(cudaGraphGetNodes(cp.conditional.phGraph_out[b], nullptr, &k));
    nodes += k;
  }
  cudaGraphNode_t after_sw = sw;
  if (cert_bodies > 0) {
    cudaGraphNodeParams hp{};
    hp.type = cudaGraphNodeTypeConditional;
    hp.conditional.handle = h_head;
    hp.conditional.type = cudaGraphCondTypeSwitch;
    hp.conditional.size = total_bodies + cert_bodies;
    cudaGraphNode_t sw_head;
    CUDA_CHECK(cudaGraphAddNode(&sw_head, g, &sw, nullptr, 1, &hp));
    for (int b = 0; b < total_bodies + cert_bodies; ++b) {
      const bool is_cert = b >= total_bodies;
      const int idx = is_cert ? (b - total_bodies) : b;
      const int R = idx >= pb ? xrows[idx - pb] : idx < kDecodeRows ? idx + 1 : ops::wide_bucket_rows(idx - kDecodeRows);
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, hp.conditional.phGraph_out[b], nullptr, nullptr, 0, mode));
      g_xbody = !is_cert && (idx >= pb);
      forward_head(R, is_cert, 0, nullptr, 0);
      g_xbody = false;
      const int smr = is_cert ? (R <= ops::kLowRows ? ops::kLowRows : kDecodeRows)
                              : (R > kDecodeRows ? kMaxRows : kDecodeRows);
      ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, smr, cs_ctx);
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
      size_t k = 0;
      CUDA_CHECK(cudaGraphGetNodes(hp.conditional.phGraph_out[b], nullptr, &k));
      nodes += k;
    }
    after_sw = sw_head;
  }
  std::vector<cudaGraphNode_t> tail(1, after_sw);
  // Mode-2 certified top-p exact fallback (only runs on rare uncertified steps; 0-ULP exact!)
  if (cert_fb) {
    cudaGraphNodeParams fbp{};
    fbp.type = cudaGraphNodeTypeConditional;
    fbp.conditional.handle = h_fb;
    fbp.conditional.type = fb_switch ? cudaGraphCondTypeSwitch : cudaGraphCondTypeIf;
    fbp.conditional.size = fb_switch ? 3 : 1;
    cudaGraphNode_t n_fb;
    CUDA_CHECK(cudaGraphAddNode(&n_fb, g, tail.data(), nullptr, tail.size(), &fbp));
    if (fb_switch) {
      for (int c = 1; c <= 2; ++c) {
        const int mr = c == 1 ? ops::kLowRows : kDecodeRows;
        CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, fbp.conditional.phGraph_out[c], nullptr, nullptr, 0, mode));
        cert_head_fallback(mr, c == 2);
        ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, mr);
        CUDA_CHECK(cudaStreamEndCapture(st, &cap));
        size_t k = 0;
        CUDA_CHECK(cudaGraphGetNodes(fbp.conditional.phGraph_out[c], nullptr, &k));
        nodes += k;
      }
    } else {
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, fbp.conditional.phGraph_out[0], nullptr, nullptr, 0, mode));
      cert_head_fallback(ops::kLowRows, false);
      ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, ops::kLowRows);
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
      size_t k = 0;
      CUDA_CHECK(cudaGraphGetNodes(fbp.conditional.phGraph_out[0], nullptr, &k));
      nodes += k;
    }
    tail.assign(1, n_fb);
  }
  // MoE-TETRIS (DSGB10_TETRIS=1): commit ONLY verified/accepted rows [row0[k], row0[k] + ss[k].count) before gate!
  if (tetris_on) {
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), mode));
    k_tetris_commit_batch<<<1, 32, 0, st>>>(in_d, sp.ss, sp.row0, tetris_states, tetris_masks, kMaxUnits);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
    tail.assign(deps, deps + nd);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  }
  // Phase 4A (DSGB10_PLD_BATCH=1): record each active session's newly verified tokens + bonus into its GPU ring.
  if (pld_batch) {
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), mode));
    k_pld_record_batch<<<sp.bents, 32, 0, st>>>(in_d, sp.ss, sp.row0, sp.pld_hist, sp.pld_lo, sp.pld_unit_to_slot,
                                                sp.pld_slots);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
    tail.assign(deps, deps + nd);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  }
  // copy drafts (spec.h): the entries' accepts and the loop's first chunk; a wide step's carries
  cudaGraphConditionalHandle hw{};
  if (copyt) {
    if (!batch_acc) CUDA_CHECK(cudaGraphConditionalHandleCreate(&hw, g, 0, 0));
    if (!batch_acc || wide > kDecodeRows) {
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), mode));
      if (!batch_acc) k_copy_acc<<<1, 32, 0, st>>>(in_d, sp.ss, sp.row0, sp.acc, sp.clp, hw);
      if (wide > kDecodeRows) {
        CopyCarry cc{};
        for (int y = 0; y < 3; ++y) cc.kv[y] = kvs0[y].carry_kv, cc.sc[y] = kvs0[y].carry_sc;
        cc.stride = KvSrc::kCarryStride;
        k_copy_repair<<<dim3(16, 3), 128, 0, st>>>(in_d, sp.ss, sp.row0, sp.csave, cc);
      }
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
      tail.assign(deps, deps + nd);
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    }
  }
  // the entries' accepts: batched (1 pass for <=64 accepted rows) when DSGB10_BATCH_ACC=1 && !noif,
  // else per-entry If nodes (exact legacy).
  std::vector<cudaGraph_t> ifbody;
  if (batch_acc) {
    cudaGraphConditionalHandle h_acc_sw, h_acc_wh;
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_acc_sw, g, 0, 0));
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_acc_wh, g, 0, 0));
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), mode));
    k_accept_batch_init<<<1, 32, 0, st>>>(in_d, sp.ss, sp.row0, sp.draft->batch_start(), sp.ab_src, sp.ab_pos,
                                          sp.ab_slot, sp.ab_csrc, sp.ab_cpos, sp.ab_cslot, sp.ab_meta, h_acc_sw,
                                          h_acc_wh, (sp.ver_seq_h && verified_publish() > 0) ? &sp.ver_seq_h[0].v : nullptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
    tail.assign(deps, deps + nd);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    // First chunk: Switch(0: 8 rows when N<=8, 1: 16 rows when N<=16, 2: 64 rows when N<=64, 3: 128 rows when N>64)
    cudaGraphNodeParams ap{};
    ap.type = cudaGraphNodeTypeConditional;
    ap.conditional.handle = h_acc_sw;
    ap.conditional.type = cudaGraphCondTypeSwitch;
    ap.conditional.size = 4;
    cudaGraphNode_t asw;
    CUDA_CHECK(cudaGraphAddNode(&asw, g, tail.data(), nullptr, tail.size(), &ap));
    for (int m = 0; m < 4; ++m) {
      const int mr = (m == 0) ? 8 : (m == 1 ? 16 : (m == 2 ? 64 : 128));
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, ap.conditional.phGraph_out[m], nullptr, nullptr, 0, mode));
      sp.draft->accept_batch(sp.mh, sp.ab_csrc, sp.ab_cpos, sp.ab_cslot, sp.ab_meta + 2, mr, st);
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
      size_t kn = 0;
      CUDA_CHECK(cudaGraphGetNodes(ap.conditional.phGraph_out[m], nullptr, &kn));
      nodes += kn;
    }
    tail.assign(1, asw);
    // Remaining 128-row chunks (only when N > 128, e.g. WIDE=160..256)
    cudaGraphNodeParams awp{};
    awp.type = cudaGraphNodeTypeConditional;
    awp.conditional.handle = h_acc_wh;
    awp.conditional.type = cudaGraphCondTypeWhile;
    awp.conditional.size = 1;
    cudaGraphNode_t awn;
    CUDA_CHECK(cudaGraphAddNode(&awn, g, tail.data(), nullptr, tail.size(), &awp));
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, awp.conditional.phGraph_out[0], nullptr, nullptr, 0, mode));
    k_accept_batch_next<<<1, 32, 0, st>>>(sp.ab_src, sp.ab_pos, sp.ab_slot, sp.ab_csrc, sp.ab_cpos, sp.ab_cslot,
                                          sp.ab_meta, h_acc_wh);
    CUDA_CHECK(cudaGetLastError());
    sp.draft->accept_batch(sp.mh, sp.ab_csrc, sp.ab_cpos, sp.ab_cslot, sp.ab_meta + 2, 128, st);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    size_t kn = 0;
    CUDA_CHECK(cudaGraphGetNodes(awp.conditional.phGraph_out[0], nullptr, &kn));
    nodes += kn;
    tail.assign(1, awn);
  } else {
    if (sp.ver_seq_h && verified_publish() > 0) {
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), mode));
      k_ver_pub<<<1, 32, 0, st>>>(in_d, &sp.ver_seq_h[0].v);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
      tail.assign(deps, deps + nd);
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    }
    for (int k = 0; k < sp.bents; ++k) {
      cudaGraph_t body = nullptr;
      cudaGraphNode_t node = nullptr;
      if (!noif) {
        cudaGraphNodeParams ip{};
        ip.type = cudaGraphNodeTypeConditional;
        ip.conditional.handle = hif.h[k];
        ip.conditional.type = cudaGraphCondTypeIf;
        ip.conditional.size = 1;
        CUDA_CHECK(cudaGraphAddNode(&node, g, tail.data(), nullptr, tail.size(), &ip));
        body = ip.conditional.phGraph_out[0];
        CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, body, nullptr, nullptr, 0, mode));
      } else {
        CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), mode));
      }
      const int* slot = sp.stab + (size_t)k * dspark::kMaxAcc;
      if (copyt)  // its last kMaxAcc final rows (k_copy_acc); the anchor is the last final row either way
        sp.draft->accept(sp.mh, sp.acc + k, sp.acc + ops::kMaxSess + k, st, slot, sp.acc + 2 * ops::kMaxSess + k,
                         sp.draft->batch_start() + k);
      else
        sp.draft->accept(sp.mh, &sp.ss[k].count, &sp.ss[k].pos0, st, slot, sp.row0 + k, sp.draft->batch_start() + k);
      if (!noif) {
        CUDA_CHECK(cudaStreamEndCapture(st, &cap));
        size_t kn = 0;
        CUDA_CHECK(cudaGraphGetNodes(body, nullptr, &kn));
        nodes += kn;
        ifbody.push_back(body);
        tail.assign(1, node);
      } else {
        CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
        tail.assign(deps, deps + nd);
        CUDA_CHECK(cudaStreamEndCapture(st, &cap));
      }
    }
  }
  // copy drafts: the loop over the final rows before the entries' last kMaxAcc, a chunk an iteration
  if (copyt && !batch_acc) {
    cudaGraphNodeParams wp{};
    wp.type = cudaGraphNodeTypeConditional;
    wp.conditional.handle = hw;
    wp.conditional.type = cudaGraphCondTypeWhile;
    wp.conditional.size = 1;
    cudaGraphNode_t wn;
    CUDA_CHECK(cudaGraphAddNode(&wn, g, tail.data(), nullptr, tail.size(), &wp));
    cudaGraph_t body = wp.conditional.phGraph_out[0];
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, body, nullptr, nullptr, 0, mode));
    sp.draft->accept(sp.mh, sp.clp, sp.clp + 1, st, sp.clp + 8, sp.clp + 2, sp.clp + 3);
    k_copy_next<<<1, 32, 0, st>>>(in_d, sp.ss, sp.row0, sp.clp, hw);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    size_t kn = 0;
    CUDA_CHECK(cudaGraphGetNodes(body, nullptr, &kn));
    nodes += kn;
    tail.assign(1, wn);
  }
  // the draft passes over the entries on, after the last accept: when DSGB10_DSPARK_SKIP_ZERO=1,
  // k_spec_draft_select compacts sessions with maxk > 0 and sets hpass = Sd (body 0 = empty skip body, body S = S entries).
  {
    static const bool skip_zero =
        std::getenv("DSGB10_DSPARK_SKIP_ZERO") && std::atoi(std::getenv("DSGB10_DSPARK_SKIP_ZERO")) != 0;
    if (skip_zero) {
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), mode));
      k_spec_draft_select<<<1, 32, 0, st>>>(in_d, sp.ss, sp.bent, sp.pstab, hpass, dspark::draft_rows_batch(), 1);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
      tail.assign(deps, deps + nd);
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    }
    cudaGraphNodeParams pp{};
    pp.type = cudaGraphNodeTypeConditional;
    pp.conditional.handle = hpass;
    pp.conditional.type = cudaGraphCondTypeSwitch;
    pp.conditional.size = skip_zero ? (sp.bents + 1) : sp.bents;
    cudaGraphNode_t psw;
    CUDA_CHECK(cudaGraphAddNode(&psw, g, tail.data(), nullptr, tail.size(), &pp));
    for (int S = 1; S <= sp.bents; ++S) {
      cudaGraph_t body = pp.conditional.phGraph_out[skip_zero ? S : (S - 1)];
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, body, nullptr, nullptr, 0, mode));
      // wide64: DSGB10_DRAFT1=T: T or more entries draft in one pass (Draft::draft_batch_wide), not passes of 3
      const int per = draft1_min() > 0 && S >= draft1_min() ? S : dspark::batch_ents();
      for (int c0 = 0; c0 < S; c0 += per) {
        dspark::Draft::BatchPass bp{};
        bp.ent = sp.bent + c0;
        bp.n = std::min(per, S - c0);
        bp.tok = &sp.ss[0].bonus;
        bp.tok_stride = (int)(sizeof(ops::SpecState) / sizeof(int32_t));
        bp.slot = sp.pstab + (size_t)c0 * dspark::draft_rows_batch();
        sp.draft->draft_batch(bp, st);
      }
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
      size_t kn = 0;
      CUDA_CHECK(cudaGraphGetNodes(body, nullptr, &kn));
      nodes += kn;
    }
    tail.assign(1, psw);
  }
  // DIAGNOSTICS (--bgraph-check): every entry's one-session draft after the pass, under its own if (its
  // accept once more, so that its anchor is in draft()'s buffer; the windows get the same values again),
  // and the words of its drafts and confidence that differ from the pass's, counted in sp.mism
  for (int k = 0; k < hchk.n; ++k) {
    cudaGraphNodeParams ip{};
    ip.type = cudaGraphNodeTypeConditional;
    ip.conditional.handle = hchk.h[k];
    ip.conditional.type = cudaGraphCondTypeIf;
    ip.conditional.size = 1;
    cudaGraphNode_t node = nullptr;
    CUDA_CHECK(cudaGraphAddNode(&node, g, tail.data(), nullptr, tail.size(), &ip));
    cudaGraph_t body = ip.conditional.phGraph_out[0];
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, body, nullptr, nullptr, 0, mode));
    const int* slot = sp.stab + (size_t)k * dspark::kMaxAcc;
    sp.draft->accept(sp.mh, &sp.ss[k].count, &sp.ss[k].pos0, st, slot, sp.row0 + k);
    sp.draft->draft(&sp.ss[k].bonus, st, slot);
    k_spec_draft_check<<<1, 32, 0, st>>>(sp.draft->ids(), sp.draft->confidence(), sp.draft->batch_ids(k),
                                         sp.draft->batch_confidence(k), sp.mism);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    size_t kn = 0;
    CUDA_CHECK(cudaGraphGetNodes(body, nullptr, &kn));
    nodes += kn;
    ifbody.push_back(body);
    tail.assign(1, node);
  }
  if (!cg) sp.bnodes = nodes;
  // Phase 4A (DSGB10_PLD_BATCH=1): per-session GPU PLD v13 splice/extension before global budget gate, then publish.
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), mode));
  if (pld_batch) {
    const int b_pld_mode = std::max(13, spec_pld_mode());
    k_spec_pld_ext_batch<<<sp.bents, 256, 0, st>>>(in_d, sp.ss, sp.draft->batch_tokens(0), dspark::kIdsStride,
                                                   sp.draft->batch_survival(0), dspark::kConfStride,
                                                   dspark::draft_rows_batch(), sp.pld_btok, sp.pld_bsurv, sp.pld_hist,
                                                   sp.pld_lo, sp.pld_prefix, sp.pld_prefix_len, sp.pld_unit_to_slot,
                                                   sp.pld_slots, b_pld_mode, spec_pld_thresh(), 1, ops::kSessTok);
    CUDA_CHECK(cudaGetLastError());
  }
  static_assert(ops::kMaxSess <= 32, "k_spec_gate_batch_all: a thread per entry");
  k_spec_gate_batch_all<<<1, 32, 0, st>>>(in_d, sp.ss,
                                          pld_batch ? sp.pld_btok : sp.draft->batch_tokens(0),
                                          pld_batch ? ops::kSessTok : dspark::kIdsStride,
                                          pld_batch ? sp.pld_bsurv : sp.draft->batch_survival(0),
                                          pld_batch ? ops::kSessTok : dspark::kConfStride,
                                          out_h, tetris_on ? tetris_states : nullptr, tetris_params, kMaxUnits,
                                          pld_batch ? 1 : 0);
  k_spec_publish_batch<<<1, 32, 0, st>>>(in_d, out_h);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  cudaGraphExec_t e;
  const cudaError_t ie = cudaGraphInstantiate(&e, g, cudaGraphInstantiateFlagUseNodePriority);
  if (ie != cudaSuccess) {  // DIAGNOSTICS: what the graph holds, then the error
    size_t ng = 0;
    cudaGraphGetNodes(g, nullptr, &ng);
    std::fprintf(stderr, "spec batch graph: instantiate failed (%s): %zu top nodes, %d switch bodies, %d if bodies\n",
                 cudaGetErrorString(ie), ng, bodies, (int)ifbody.size());
    for (size_t b = 0; b < ifbody.size() && b < 1; ++b) {
      size_t kn = 0;
      cudaGraphGetNodes(ifbody[b], nullptr, &kn);
      std::vector<cudaGraphNode_t> nodes_(kn);
      cudaGraphGetNodes(ifbody[b], nodes_.data(), &kn);
      int types[16] = {};
      for (size_t i = 0; i < kn; ++i) {
        cudaGraphNodeType t;
        if (cudaGraphNodeGetType(nodes_[i], &t) == cudaSuccess && (int)t < 16) ++types[(int)t];
      }
      std::fprintf(stderr, "spec batch graph: if body %zu: %zu nodes; by type:", b, kn);
      for (int t = 0; t < 16; ++t)
        if (types[t]) std::fprintf(stderr, " %d:%d", t, types[t]);
      std::fprintf(stderr, "\n");
    }
    cudaGetLastError();
    CUDA_CHECK(ie);
  }
  CUDA_CHECK(cudaGraphDestroy(g));
  CUDA_CHECK(cudaGraphUpload(e, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  gmap.emplace(graph_key(ctx), e);
  if (cg) sp.cnodes = nodes;
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  if (rank == 0 && !sp.quiet)
    std::printf("spec: the batch step graph of context %d (%d entries, %zu nodes in its bodies) in %.2f s (CPU), %.1f "
                "MiB of device memory\n", ctx, sp.bents, nodes, (double)(clock() - t0) / CLOCKS_PER_SEC,
                ((double)free0 - (double)free1) / 1048576.0);
  return e;
}

// The step graphs of every context now (serve's startup): the device memory a graph takes (its conditional
// bodies live on the device) would otherwise have to be free in the middle of a session. One graph serves
// every context (scan_ctx), so the sweep captures one. With session slots, the batch step's graphs too.
void Model::Impl::spec_graphs() {
  if (!spec) die("model: spec_graphs without bind_spec");
  const clock_t t0 = clock();
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  spec->quiet = true;
  for (int p = 0; p < opt.max_ctx; p += kCtxBucket) spec_graph(scan_ctx(p));
  spec_graph(scan_ctx(opt.max_ctx - 1));
  spec->quiet = false;
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  if (rank == 0)
    std::printf("spec: %zu step graph%s for contexts up to %d (%zu nodes in its bodies) in %.1f s (CPU), %.2f GiB of "
                "device memory\n", spec->graphs.size(), spec->graphs.size() == 1 ? "" : "s", opt.max_ctx, spec->nodes,
                (double)(clock() - t0) / CLOCKS_PER_SEC, ((double)free0 - (double)free1) / 1073741824.0);
  if (spec->bents < 2) return;
  const clock_t t1 = clock();
  size_t free2 = 0;
  spec->quiet = true;
  for (int p = 0; p < opt.max_ctx; p += kCtxBucket) spec_batch_graph(scan_ctx(p));
  spec_batch_graph(scan_ctx(opt.max_ctx - 1));
  CUDA_CHECK(cudaMemGetInfo(&free2, &total));
  if (spec->copy && exact_solo()) {  // copy drafts: the copy step graphs
    const clock_t t2 = clock();
    for (int p = 0; p < opt.max_ctx; p += kCtxBucket) spec_batch_graph(scan_ctx(p), true);
    spec_batch_graph(scan_ctx(opt.max_ctx - 1), true);
    size_t free3 = 0;
    CUDA_CHECK(cudaMemGetInfo(&free3, &total));
    if (rank == 0)
      std::printf("spec: %zu copy step graph%s (%zu nodes in its bodies) in %.1f s (CPU), %.2f GiB of device memory\n",
                  spec->cgraphs.size(), spec->cgraphs.size() == 1 ? "" : "s", spec->cnodes,
                  (double)(clock() - t2) / CLOCKS_PER_SEC, ((double)free2 - (double)free3) / 1073741824.0);
  }
  spec->quiet = false;
  if (rank == 0)
    std::printf("spec: %zu batch step graph%s of up to %d entries (%zu nodes in its bodies) in %.1f s (CPU), %.2f GiB "
                "of device memory\n", spec->bgraphs.size(), spec->bgraphs.size() == 1 ? "" : "s", spec->bents,
                spec->bnodes, (double)(clock() - t1) / CLOCKS_PER_SEC, ((double)free1 - (double)free2) / 1073741824.0);
}

void Model::Impl::spec_use_slot(int s) {
  if (spec && spec->draft) spec->draft->use_slot(s);
}

void Model::Impl::spec_fill(ops::StepIn& in, int mode, const SpecCfg& c) {
  in.spec = mode;
  in.thresh = c.thresh;
  in.max_drafts = std::max(0, std::min(dspark::draft_rows(), c.max_drafts));  // blk7: the one-session pass's rows
  in.pos_end = std::min(c.pos_end, opt.max_ctx);
  in.force = c.force;
  std::copy(c.probe, c.probe + ops::kDrafts, in.probe);
  in.gate = c.gate;
  std::copy(c.step_ms, c.step_ms + ops::kDrafts + 1, in.step_ms);
}

uint64_t Model::Impl::launch_spec(int R, int pos0, const int32_t* tokens, const Sampling& sp, const SpecCfg& c) {
  dsk::l2pf_tune_tick();  // DSGB10_L2PF=@FILE
  if (!spec) die("model: launch_spec without bind_spec");
  const int pos_last = pos0 + R - 1;
  if (R < 1 || R > kMaxSessRows || pos0 < 0 || pos_last >= slot_ctx_[cur_slot])  // the switch has kMaxSessRows bodies
    die("model: bad spec step R=%d pos0=%d (at most %d rows: one session's)", R, pos0, kMaxSessRows);
  for (int r = 0; r < R; ++r)
    if (tokens[r] < 0) die("model: launch_spec takes the step's tokens");
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  ops::StepIn& in = next_in(n, R, pos0, tokens, sp);
  spec_fill(in, ops::kSpecGiven, c);
  if (store) {
    if (late.on) die("model: a step waits for its tokens");
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    if (n) wait_done(n - 1);  // the previous step has read the Engram buffers
    if ((int)hist.size() < pos0) die("model: history ends at %zu, spec step at %d", hist.size(), pos0);
    for (int r = 0; r < R; ++r) {
      const int p = pos0 + r;
      if (p < (int)hist.size()) {
        if (hist[p] != tokens[r]) {
          hist.resize((size_t)p);
          hist.push_back(tokens[r]);
        }
      } else {
        hist.push_back(tokens[r]);
      }
    }
    engram_prepare(pos0, R, seq);
  }
  if (spec_pld_mode() > 0 && spec->pld_hist) {
    if (n && !store) wait_done(n - 1);  // ensure prior step finished reading pinned staging
    const bool v13_win = spec_pld_mode() >= 13 || spec_pld_batch_on();
    seed_pld_slot(*spec, cur_slot, pos0, hist, v13_win, st);
  }
  const cudaGraphExec_t e = spec_graph(scan_ctx(pos_last));
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaGraphLaunch(e, st));
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  n_steps = n + 1;
  return n;
}

uint64_t Model::Impl::launch_verify(const Sampling& sp, const SpecCfg& c, int pos_bound) {
  dsk::l2pf_tune_tick();  // DSGB10_L2PF=@FILE
  if (!spec) die("model: launch_verify without bind_spec");
  if (pos_bound < 0) die("model: launch_verify(%d)", pos_bound);
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  const int32_t none = 0;
  ops::StepIn& in = next_in(n, 1, 0, &none, sp);
  spec_fill(in, ops::kSpecVerify, c);
  if (store) {
    if (late.on) die("model: two steps wait for their tokens");
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    late.on = true, late.any = true, late.batch = false;
    late.pos0 = -1, late.R = 0, late.seq[0] = seq[0], late.seq[1] = seq[1];
  }
  const cudaGraphExec_t e = spec_graph(scan_ctx(std::min(pos_bound, opt.max_ctx - 1)));
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaGraphLaunch(e, st));
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  if (store && n > 0) {
    static thread_local const void* tl_impl = nullptr;
    static thread_local uint64_t tl_pf_step = ~0ull;
    uint64_t ready_m = ~0ull;
    for (uint64_t off = 1; off <= 2 && off <= n; ++off) {
      const uint64_t m = n - off;
      const ops::SampleOut& po = out_h[m % ops::kOutSlots];
      if (__atomic_load_n(&po.seq, __ATOMIC_ACQUIRE) == (uint32_t)(m + 1)) {
        ready_m = m;
        break;
      }
    }
    if (ready_m != ~0ull && (tl_impl != this || tl_pf_step != ready_m)) {
      tl_impl = this;
      tl_pf_step = ready_m;
      const ops::SampleOut& po = out_h[ready_m % ops::kOutSlots];
      const int p0 = po.next_pos0;
      const int cap = std::min(ops::kDrafts, c.max_drafts);
      if (p0 >= 0 && p0 < slot_ctx_[cur_slot] && po.next_tok[0] >= 0 && po.next_tok[0] < kVocab) {
        int32_t pf_tok[1 + ops::kDrafts];
        pf_tok[0] = po.next_tok[0];
        int got = 1;
        for (int j = 0; j < cap && p0 + got < slot_ctx_[cur_slot]; ++j) {
          if (po.drafts[j] < 0 || po.drafts[j] >= kVocab) break;
          pf_tok[got++] = po.drafts[j];
        }
        if (got >= 2) engram_prefetch_tokens(cur_slot, p0, pf_tok, got);
      }
    }
  }
  n_steps = n + 1;
  return n;
}

// ---- B3: batch spec steps ----------------------------------------------------------------------------

void Model::Impl::spec_fill_batch(ops::StepIn& in, int mode, const SpecBatch& b) {
  const bool wide_pld = spec_pld_batch_on() && spec && spec_wide_rows() > kDecodeRows;
  const int cfg_max_d = std::max(0, std::min(ops::kDrafts, b.cfg.max_drafts));
  spec_fill(in, mode, b.cfg);
  in.sbatch = 1;
  int active_s = 0;
  for (int k = 0; k < b.n && k < ops::kMaxSess; ++k) active_s += b.on[k] ? 1 : 0;
  const int ndb = dspark::draft_rows_batch();
  const bool pld_b = spec_pld_batch_on();
  const int budget_cap = b.budget > 0 ? std::min(b.budget, spec_row_cap()) : 0;
  for (int k = 0; k < ops::kMaxSess; ++k) {
    const bool has = k < b.n;
    in.sess_on[k] = has && b.on[k] ? 1 : 0;
    in.sess_slot[k] = has ? unit_of[b.slot[k]] : 0;
    int cap_k = has ? std::max(0, std::min(ndb, b.cap[k])) : 0;  // blk7: a batch pass's rows
    if (has && pld_b && budget_cap > active_s && b.cap[k] >= ndb) {
      const int hi = wide_pld ? std::min(ops::kSessTok - 1, b.cap[k]) : std::min(ops::kDrafts, cfg_max_d);
      if (hi > cap_k) cap_k = std::min(hi, budget_cap - active_s);
    }
    in.scap[k] = cap_k;
    in.spos_end[k] = has ? std::min(b.pos_end[k], slot_ctx_[b.slot[k]]) : 0;
    in.sthresh[k] = has ? b.thresh[k] : 0.f;
    const int pfr = (has && b.on[k] && b.pf_rows[k] > 0) ? std::min<int>(b.pf_rows[k], ops::kPfChunkTok) : 0;
    in.pf_rows[k] = pfr;
    in.pf_pos0[k] = pfr > 0 ? b.pf_pos0[k] : 0;
    in.pf_last[k] = (pfr > 0 && b.pf_last[k]) ? 1 : 0;
    in.pf_next[k] = pfr > 0 ? b.pf_next[k] : 0;
    for (int j = 0; j < ops::kPfChunkTok; ++j) in.pf_tok[k][j] = (j < pfr) ? b.pf_tok[k][j] : 0;
  }
  in.pf_reserve = std::max(0, b.pf_reserve);
  in.rbudget = b.budget > 0 ? std::min(b.budget, spec_row_cap()) : 0;
  static const float wsmin = getenv("DSGB10_WIDE_SMIN") ? (float)atof(getenv("DSGB10_WIDE_SMIN")) : 0.f;
  in.wsmin = wsmin;
  static const std::array<float, 4> wc = [] {
    std::array<float, 4> c{18.f, 1.35f, 44.f, 0.52f};
    if (const char* e = getenv("DSGB10_WIDE_COST")) std::sscanf(e, "%f,%f,%f,%f", &c[0], &c[1], &c[2], &c[3]);
    return c;
  }();
  for (int i = 0; i < 4; ++i) in.wcost[i] = wc[i];
  // copy drafts: the host's windows, for a verify step of a graph captured with them.
  // Phase 4A: when DSGB10_COPY_SHARED > 0 && !has_oea (100% lossless), S >= 2 keeps in.copy_on enabled (running
  // bgraphs with copyt), while EXACT_SOLO stays strictly on S == 1 (bits 8..15 -> cgraphs).
  in.copy_on = spec->copy && mode == ops::kSpecVerify && b.copy_on ? ops::kCopyBitOn : 0;
  if (in.copy_on) {  // copy drafts: a one-entry step's rows fit a body that is exact (spec_batch.h copy_fit)
    int S = 0;
    for (int k = 0; k < ops::kMaxSess; ++k) S += in.sess_on[k] ? 1 : 0;
    if (S == 1) in.copy_on |= exact_solo() << 8;
    else if (exact_solo() && !spec_copy_shared_unlock()) in.copy_on = 0;
    if (in.copy_on && spec_copy_tailfill_env()) in.copy_on |= ops::kCopyBitTailFill;
  }
  in.copy_cap = std::max(1, std::min(b.copy_cap, spec_row_cap()));
  if (in.copy_on) {
    std::copy(b.copy, b.copy + ops::kCopyWin, in.copy);
    std::copy(b.copy_tok, b.copy_tok + ops::kCopyTok, in.copy_tok);
  }
  in.batch_global_r16 = b.global_r16;
  in.batch_lambda_q = b.lambda_q;
  uint32_t gvm = 0;
  if (mode == ops::kSpecGiven) {
    for (int k = 0; k < b.n && k < ops::kMaxSess; ++k)
      if (b.on[k] && b.pf_rows[k] <= 0 && b.init_rows[k] > 1) gvm |= (1u << k);
  }
  in.given_verify_mask = gvm;
  if (b.global_r16 > 0 && active_s >= 2 && model::batch_runtime_env_active()) {
    const uint32_t max_us = (b.global_r16 >= 2) ? model::batch_runtime_max_step_us(active_s) : 0u;
    const int eff_cap = budget_cap > 0 ? budget_cap : spec_row_cap();
    in.batch_allowed_mask = model::batch_runtime_allowed_mask(active_s, eff_cap, max_us);
    model::batch_fill_runtime_cost_us(active_s, in.batch_cost_us);
  } else {
    in.batch_allowed_mask = b.allowed_mask;
    std::memcpy(in.batch_cost_us, b.cost_us, sizeof(in.batch_cost_us));
  }
}

// The checks a batch spec step needs (every rank passes the same): the entries on, each in a slot of its
// own, and their next rows (1 + cap each) within kMaxRows and a session's rows. Returns the entries on.
int Model::Impl::spec_batch_check(const SpecBatch& b, bool given) {
  if (!spec) die("model: batch spec step without bind_spec");
  if (spec->bents < 2) die("model: batch spec steps need Options::slots > 1");
  if (b.n < 1 || b.n > spec->bents) die("model: a batch spec step of %d entries (at most %d)", b.n, spec->bents);
  int S = 0, rows = 0, min_rows = 0;
  for (int k = 0; k < b.n; ++k) {
    if (!b.on[k]) continue;
    ++S;
    if (b.slot[k] < 0 || b.slot[k] >= nslots) die("model: batch spec entry %d in slot %d", k, b.slot[k]);
    for (int q = 0; q < k; ++q)
      if (b.on[q] && b.slot[q] == b.slot[k]) die("model: batch spec entries %d and %d share slot %d", q, k, b.slot[k]);
    const bool wide_pld_chk = spec_pld_batch_on() && spec_wide_rows() > kDecodeRows;
    const bool wide_jacobi_chk = spec_wide_rows() > kDecodeRows || dspark::draft_rows_batch() > kMaxSessRows - 1;
    const int max_d_chk = wide_pld_chk ? (ops::kSessTok - 1) : ops::kDrafts;
    const int max_r_chk = (wide_pld_chk || wide_jacobi_chk) ? ops::kSessTok : kMaxSessRows;
    if (b.cap[k] < 0 || b.cap[k] > max_d_chk || 1 + b.cap[k] > max_r_chk)
      die("model: batch spec entry %d with %d drafts", k, b.cap[k]);
    if (b.pf_rows[k] > 0) {
      if (b.pf_rows[k] > ops::kPfChunkTok || b.pf_pos0[k] < 0 || b.pf_pos0[k] + b.pf_rows[k] > slot_ctx_[b.slot[k]])
        die("model: batch spec entry %d bad pf_rows=%d pf_pos0=%d", k, b.pf_rows[k], b.pf_pos0[k]);
      for (int j = 0; j < b.pf_rows[k]; ++j)
        if (b.pf_tok[k][j] < 0) die("model: batch spec entry %d negative pf_tok[%d]=%d", k, j, b.pf_tok[k][j]);
      min_rows += b.pf_rows[k];
      rows += std::max<int>(b.pf_rows[k], 1 + b.cap[k]);
    } else {
      const int ir = (given && b.init_rows[k] > 1) ? b.init_rows[k] : 1;
      if (given && ir > 1) {
        if (ir > ops::kPfChunkTok || b.pos0[k] < 0 || b.pos0[k] + ir > slot_ctx_[b.slot[k]] || b.init_tok[k][0] != b.token[k])
          die("model: batch spec entry %d bad init_rows=%d pos0=%d", k, ir, b.pos0[k]);
        for (int j = 0; j < ir; ++j)
          if (b.init_tok[k][j] < 0) die("model: batch spec entry %d negative init_tok[%d]=%d", k, j, b.init_tok[k][j]);
      }
      min_rows += ir;
      rows += std::max<int>(ir, 1 + b.cap[k]);
      if (given && (b.token[k] < 0 || b.pos0[k] < 0 || b.pos0[k] >= slot_ctx_[b.slot[k]]))
        die("model: batch spec entry %d: token %d at %d", k, b.token[k], b.pos0[k]);
    }
  }
  if (S < 1) die("model: a batch spec step with no entry on");
  if (min_rows > spec_row_cap() || (b.budget > 0 ? S + std::max(0, b.pf_reserve) > std::min(b.budget, spec_row_cap())
                                                 : rows > spec_row_cap()))
    die("model: a batch spec step of %d entries whose next rows could reach %d (min %d, cap %d, budget %d)", S, rows,
        min_rows, spec_row_cap(), b.budget);
  return S;
}

uint64_t Model::Impl::launch_spec_batch(const SpecBatch& b) {
  dsk::l2pf_tune_tick();  // DSGB10_L2PF=@FILE
  spec_batch_check(b, true);
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  ops::StepIn& in = in_h[n % ops::kInSlots];
  int R = 0, pos_last = 0;
  for (int k = 0; k < b.n; ++k) {  // one row per decode entry on, or pf_rows[k] rows for prefill entry on
    if (!b.on[k]) continue;
    if (b.pf_rows[k] > 0) {
      const int nk = std::min<int>(b.pf_rows[k], ops::kPfChunkTok);
      for (int j = 0; j < nk && R < kMaxRows; ++j, ++R) {
        in.tokens[R] = b.pf_tok[k][j], in.pos[R] = b.pf_pos0[k] + j;
        in.slot[R] = unit_of[b.slot[k]], in.sess[R] = k;
      }
      pos_last = std::max(pos_last, b.pf_pos0[k] + nk - 1);
    } else if (b.init_rows[k] > 1) {
      const int nk = std::min<int>(b.init_rows[k], ops::kPfChunkTok);
      for (int j = 0; j < nk && R < kMaxRows; ++j, ++R) {
        in.tokens[R] = b.init_tok[k][j], in.pos[R] = b.pos0[k] + j;
        in.slot[R] = unit_of[b.slot[k]], in.sess[R] = k;
      }
      pos_last = std::max(pos_last, b.pos0[k] + nk - 1);
    } else {
      in.tokens[R] = b.token[k], in.pos[R] = b.pos0[k], in.slot[R] = unit_of[b.slot[k]], in.sess[R] = k;
      pos_last = std::max(pos_last, b.pos0[k]);
      ++R;
    }
  }
  for (int r = R; r < kMaxRows; ++r) {  // the entries past R repeat the last row's (matches padded Engram rows)
    in.tokens[r] = in.tokens[R - 1];
    in.pos[r] = in.pos[R - 1], in.slot[r] = in.slot[R - 1], in.sess[r] = in.sess[R - 1];
  }
  select_glp(in, b.sp, b.n);
  for (int k = 0; k < ops::kMaxSess; ++k) in.samp[k] = samp_of(b.sp[std::min(k, b.n - 1)]);
  in.rows = R;
  in.nsess = b.n;
  in.step = (uint32_t)n;
  in.tree = {};
  out_h[n % ops::kOutSlots].was_tree = 0;
  out_h[n % ops::kOutSlots].tree_on = 0;
  spec_fill_batch(in, ops::kSpecGiven, b);
  if (store) {
    if (late.on) die("model: a step waits for its tokens");
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    if (n) wait_done(n - 1);  // the previous step has read the Engram buffers
    engram_rows(R, in.tokens, in.pos, in.slot, seq, ops::spec_body_rows(R));  // wide64: match captured body engram_seg(B)
  }
  if (spec_pld_batch_on() && spec->pld_hist) {
    if (n && !store) wait_done(n - 1);  // ensure prior step finished reading pinned staging
    for (int k = 0; k < b.n; ++k) {
      if (!b.on[k]) continue;
      const int sl = b.slot[k];
      const int p0 = b.pf_rows[k] > 0 ? b.pf_pos0[k] : b.pos0[k];
      const auto& hs = hist_of(unit_of[sl]);
      seed_pld_slot(*spec, sl, p0, hs, true, st, b.pf_rows[k] > 0 ? (int)hs.size() : -1);
    }
  }
  const cudaGraphExec_t e = spec_batch_graph(scan_ctx(pos_last));
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaGraphLaunch(e, st));
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  n_steps = n + 1;
  return n;
}

uint64_t Model::Impl::launch_verify_batch(const SpecBatch& b) {
  dsk::l2pf_tune_tick();  // DSGB10_L2PF=@FILE
  spec_batch_check(b, false);
  if (b.pos_bound < 0) die("model: launch_verify_batch(%d)", b.pos_bound);
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  ops::StepIn& in = in_h[n % ops::kInSlots];
  int slot0 = 0;
  for (int k = 0; k < b.n; ++k)
    if (b.on[k]) {
      slot0 = unit_of[b.slot[k]];
      break;
    }
  for (int r = 0; r < kMaxRows; ++r) in.tokens[r] = 0, in.pos[r] = 0, in.slot[r] = slot0, in.sess[r] = 0;  // the device's
  select_glp(in, b.sp, b.n);
  for (int k = 0; k < ops::kMaxSess; ++k) in.samp[k] = samp_of(b.sp[std::min(k, b.n - 1)]);
  in.rows = 1;  // the device's
  in.nsess = b.n;
  in.step = (uint32_t)n;
  in.tree = {};
  out_h[n % ops::kOutSlots].was_tree = 0;
  out_h[n % ops::kOutSlots].tree_on = 0;
  spec_fill_batch(in, ops::kSpecVerify, b);
  if (store) {
    if (late.on) die("model: two steps wait for their tokens");
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    late.on = true, late.any = true, late.batch = true;
    late.pos0 = -1, late.R = 0, late.seq[0] = seq[0], late.seq[1] = seq[1];
  }
  // copy drafts: one-entry steps with a copy window & EXACT_SOLO run cgraphs (bits 8..15 non-zero); shared steps
  // (S >= 2 with DSGB10_COPY_SHARED > 0 && !has_oea) and non-copy steps run bgraphs.
  const bool use_cg = (in.copy_on != 0) && ((in.copy_on >> 8) != 0);
  const cudaGraphExec_t e = spec_batch_graph(scan_ctx(std::min(b.pos_bound, opt.max_ctx - 1)), use_cg);
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaGraphLaunch(e, st));
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  if (store && n > 0) {
    static thread_local const void* tl_bimpl = nullptr;
    static thread_local uint64_t tl_bpf_step = ~0ull;
    uint64_t ready_m = ~0ull;
    for (uint64_t off = 1; off <= 2 && off <= n; ++off) {
      const uint64_t m = n - off;
      const ops::SampleOut& po = out_h[m % ops::kOutSlots];
      if (__atomic_load_n(&po.seq, __ATOMIC_ACQUIRE) == (uint32_t)(m + 1)) {
        ready_m = m;
        break;
      }
    }
    if (ready_m != ~0ull && (tl_bimpl != this || tl_bpf_step != ready_m)) {
      tl_bimpl = this;
      tl_bpf_step = ready_m;
      const ops::SampleOut& po = out_h[ready_m % ops::kOutSlots];
      const int ndb_max = dspark::draft_rows_batch();
      for (int k = 0; k < b.n; ++k) {
        if (!b.on[k]) continue;
        const int p0 = po.next_spos0[k];
        const int nr = po.next_srows[k];
        const int s_lim = std::min(b.pos_end[k], slot_ctx_[b.slot[k]]);
        if (p0 < 0 || nr < 1 || p0 >= s_lim || po.next_stok[k][0] < 0 || po.next_stok[k][0] >= kVocab) continue;
        const int max_look = std::min<int>(ops::kSessTok,
                                           std::min(1 + std::min(ops::kSessTok - 1, b.cap[k]), s_lim - p0));
        int32_t pf_tok[ops::kSessTok];
        int look_n = 0;
        for (int j = 0; j < max_look; ++j) {
          const int32_t t = po.next_stok[k][j];
          if (t < 0 || t >= kVocab || (j >= nr && t == 0)) break;
          pf_tok[look_n++] = t;
        }
        if (look_n >= 2) engram_prefetch_tokens(b.slot[k], p0, pf_tok, look_n);
      }
    }
  }
  n_steps = n + 1;
  return n;
}

// ---- Model ------------------------------------------------------------------------------------------
const uint16_t* Model::mh_dump(uint64_t n) const {
  return d_->spec && d_->spec->mhd ? d_->spec->mhd + (size_t)(n % ops::kOutSlots) * kMaxSessRows * dspark::kMainK : nullptr;
}

void Model::bind_spec(dsw::WeightFile& wf, const dsw::WeightFile* draft) { d_->bind_spec(wf, draft); }
int Model::spec_batch_entries() const { return d_->spec ? d_->spec->bents : 0; }
int Model::spec_batch_rows() const { return detail::spec_row_cap(); }
bool Model::spec_copy() const { return d_->spec && d_->spec->copy; }
int Model::spec_layout(uint64_t n, const ops::SpecState* ss, ops::StepIn* d, int* ncopy) const {
  if (n >= d_->n_steps || n + ops::kInSlots < d_->n_steps) die("model: spec_layout of step %llu", (unsigned long long)n);
  std::memcpy(d, &d_->in_h[n % ops::kInSlots], sizeof(ops::StepIn));
  if (!d->sbatch || d->spec != ops::kSpecVerify) die("model: spec_layout of a step that is no batch verify step");
  int row0[ops::kMaxSess];
  return ops::spec_batch_layout(*d, ss, row0, ncopy);
}
const std::vector<int32_t>& Model::history(int slot) const {
  if (slot < 0 || slot >= d_->nslots) die("model: history of slot %d", slot);
  return d_->hist_of(d_->unit_of[slot]);
}
unsigned Model::spec_batch_mismatches() const {
  if (!d_->spec || !d_->spec->mism) return 0;
  unsigned n = 0;
  CUDA_CHECK(cudaMemcpy(&n, d_->spec->mism, sizeof n, cudaMemcpyDeviceToHost));
  return n;
}
uint64_t Model::launch_spec_batch(const SpecBatch& b) { return d_->launch_spec_batch(b); }
uint64_t Model::launch_verify_batch(const SpecBatch& b) { return d_->launch_verify_batch(b); }
void Model::spec_graphs() {
  d_->glp_active = false;
  d_->spec_graphs();
  if (d_->glp.loaded) {
    d_->glp_active = true;
    d_->spec_graphs();
    d_->glp_active = false;
  }
}
float Model::gpu_ms(uint64_t n) const {
  if (n >= d_->n_steps || n + ops::kOutSlots < d_->n_steps) die("model: gpu_ms of step %llu", (unsigned long long)n);
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventSynchronize(d_->ev_end[slot]));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, d_->ev_beg[slot], d_->ev_end[slot]));
  return ms;
}
bool Model::spec() const { return d_->spec != nullptr; }
uint64_t Model::launch_spec(int R, int pos0, const int32_t* tokens, const Sampling& sp, const SpecCfg& c) {
  return d_->launch_spec(R, pos0, tokens, sp, c);
}
uint64_t Model::launch_verify(const Sampling& sp, const SpecCfg& c, int pos_bound) {
  return d_->launch_verify(sp, c, pos_bound);
}

void Model::prefill_batch_init(const int* slots, int n_slots) {
  d_->drain();
  const int saved_slot = d_->cur_slot;
  for (int i = 0; i < n_slots; ++i) {
    const int s = slots[i];
    if (s < 0 || s >= d_->nslots) continue;
    const int u = d_->unit_of[s];
    d_->use_slot(s);
    d_->reset_cur_slot_max_ksc();
    for (int y = 0; y < kKvSlots; ++y) {
      CUDA_CHECK(cudaMemsetAsync(d_->kvs[y].carry_kv, 0, detail::KvSrc::kCarryStride * sizeof(float), d_->st));
      CUDA_CHECK(cudaMemsetAsync(d_->kvs[y].carry_sc, 0, detail::KvSrc::kCarryStride * sizeof(float), d_->st));
    }
    if (d_->tetris_on && d_->tetris_states)
      CUDA_CHECK(cudaMemsetAsync(d_->tetris_states + u, 0, sizeof(tetris::TetrisSlotState), d_->st));
    if (d_->spec && d_->spec->pld_prefix && s < d_->spec->pld_slots &&
        (detail::spec_pld_mode() >= 13 || detail::spec_pld_batch_on()) && !d_->hist.empty()) {
      detail::seed_pld_prefix_prefill(*d_->spec, s, (int)d_->hist.size(), d_->hist, d_->st);
    }
  }
  d_->use_slot(saved_slot);
}

const SampleOut& Model::prefill_batch_step(const Batch& b) {
  const bool prev_mh = d_->mh_on;
  d_->mh_on = (d_->spec != nullptr);
  const uint64_t id = d_->launch_batch(b);
  d_->mh_on = prev_mh;
  const SampleOut& out = d_->wait(id);
  if (d_->spec && d_->spec->draft && b.R > 0) {
    detail::Spec& sp = *d_->spec;
    int h_src[kMaxRows], h_pos[kMaxRows], h_slot[kMaxRows];
    for (int r = 0; r < kMaxRows; ++r) {
      if (r < b.R) {
        h_src[r] = r;
        h_pos[r] = b.pos[r];
        h_slot[r] = d_->unit_of[b.slot[r]];
      } else {
        h_src[r] = 0;
        h_pos[r] = -1;
        h_slot[r] = 0;
      }
    }
    if (sp.ab_src && sp.ab_pos && sp.ab_slot && sp.ab_csrc) {
      const int chunk_mr = b.R <= 8 ? 8 : (b.R <= 16 ? 16 : (b.R <= 64 ? 64 : 128));
      int h_cnt[8] = {};
      int nch = 0;
      for (int off = 0; off < b.R && nch < 8; off += chunk_mr, ++nch) h_cnt[nch] = std::min(chunk_mr, b.R - off);
      const int copy_r = std::min(kMaxRows, nch * chunk_mr);
      CUDA_CHECK(cudaMemcpyAsync(sp.ab_src, h_src, (size_t)copy_r * sizeof(int), cudaMemcpyHostToDevice, d_->st));
      CUDA_CHECK(cudaMemcpyAsync(sp.ab_pos, h_pos, (size_t)copy_r * sizeof(int), cudaMemcpyHostToDevice, d_->st));
      CUDA_CHECK(cudaMemcpyAsync(sp.ab_slot, h_slot, (size_t)copy_r * sizeof(int), cudaMemcpyHostToDevice, d_->st));
      CUDA_CHECK(cudaMemcpyAsync(sp.ab_csrc, h_cnt, (size_t)nch * sizeof(int), cudaMemcpyHostToDevice, d_->st));
      for (int ci = 0; ci < nch; ++ci) {
        const int off = ci * chunk_mr;
        sp.draft->accept_batch(sp.mh, sp.ab_src + off, sp.ab_pos + off, sp.ab_slot + off, sp.ab_csrc + ci, chunk_mr,
                               d_->st);
      }
    } else if (sp.acc1_cnt && sp.acc1_pos) {
      for (int r0 = 0, r1; r0 < b.R; r0 = r1) {
        for (r1 = r0 + 1; r1 < b.R && h_slot[r1] == h_slot[r0] && h_pos[r1] == h_pos[r1 - 1] + 1 && r1 - r0 < dspark::kMaxAcc;)
          ++r1;
        const int cnt = r1 - r0, p0 = h_pos[r0];
        CUDA_CHECK(cudaMemcpyAsync(sp.acc1_cnt, &cnt, sizeof(int), cudaMemcpyHostToDevice, d_->st));
        CUDA_CHECK(cudaMemcpyAsync(sp.acc1_pos, &p0, sizeof(int), cudaMemcpyHostToDevice, d_->st));
        sp.draft->use_slot(h_slot[r0]);
        sp.draft->accept(sp.mh + (size_t)r0 * dspark::kMainK, sp.acc1_cnt, sp.acc1_pos, d_->st);
      }
      sp.draft->use_slot(d_->cur_unit);
    }
  }
  return out;
}

int verified_publish() {
  static const int v = [] {
    const char* e = std::getenv("DSGB10_VERIFIED_PUBLISH");
    return (e && *e) ? std::atoi(e) : 0;  // default 0 for A/B
  }();
  return v;
}

bool Model::try_verified(uint64_t n, const SampleOut** out) const {
  if (!d_->spec || !d_->spec->ver_seq_h) return false;
  const uint32_t want = (uint32_t)(n + 1);
  const uint32_t s = __atomic_load_n(&d_->spec->ver_seq_h[n % ops::kOutSlots].v, __ATOMIC_ACQUIRE);
  if (s != want) return false;
  if (out) *out = &d_->out_h[n % ops::kOutSlots];
  return true;
}

bool Model::final_ready(uint64_t n) const {
  const uint32_t want = (uint32_t)(n + 1);
  return __atomic_load_n(&d_->out_h[n % ops::kOutSlots].seq, __ATOMIC_ACQUIRE) == want;
}

namespace detail {
void test_pld_record(const ops::StepIn* in_d, const ops::SpecState* ss_d, int* pld_hist_d, int* pld_lo_d,
                     const int* unit_to_slot_d, int nslots, int pld_mode, cudaStream_t s) {
  k_pld_record<<<1, 32, 0, s>>>(in_d, ss_d, pld_hist_d, pld_lo_d, unit_to_slot_d, nslots, pld_mode);
  CUDA_CHECK(cudaGetLastError());
}
void test_pld_ext(const ops::StepIn* in_d, const ops::SpecState* ss_d, const int* drafts_d, const float* surv_d,
                  int draft_rows, int dynL, int* ctok_d, float* csurv_d, int cap, const int* pld_hist_d,
                  const int* pld_lo_d, const int* pld_prefix_d, const int* pld_prefix_len_d,
                  const int* unit_to_slot_d, int nslots, int pld_mode, float pld_thresh, int allow_samp,
                  cudaStream_t s) {
  k_spec_pld_ext<<<1, 256, 0, s>>>(in_d, ss_d, drafts_d, surv_d, draft_rows, dynL, ctok_d, csurv_d, cap, pld_hist_d,
                                   pld_lo_d, pld_prefix_d, pld_prefix_len_d, unit_to_slot_d, nslots, pld_mode,
                                   pld_thresh, allow_samp);
  CUDA_CHECK(cudaGetLastError());
}
void test_pld_next(const ops::StepIn* in_d, ops::SpecState* ss_d, const int* drafts_d, const float* surv_d,
                   ops::SampleOut* outs_d, int ext_cap, float ext_thresh, int draft_rows, int dynL, int allow_samp,
                   int pld_v13, cudaStream_t s) {
  StepMs16 ms16{};
  k_spec_next<<<1, 32, 0, s>>>(in_d, ss_d, drafts_d, surv_d, outs_d, nullptr, ext_cap, ext_thresh, ms16, draft_rows,
                               dynL, allow_samp, pld_v13);
  CUDA_CHECK(cudaGetLastError());
}
void test_pld_record_batch(const ops::StepIn* in_d, const ops::SpecState* ss_d, const int* row0_d, int* pld_hist_d,
                           int* pld_lo_d, const int* unit_to_slot_d, int nslots, int nbents, cudaStream_t s) {
  k_pld_record_batch<<<nbents, 32, 0, s>>>(in_d, ss_d, row0_d, pld_hist_d, pld_lo_d, unit_to_slot_d, nslots);
  CUDA_CHECK(cudaGetLastError());
}
void test_pld_ext_batch(const ops::StepIn* in_d, const ops::SpecState* ss_d, const int* tok0_d, int tok_stride,
                        const float* surv0_d, int surv_stride, int draft_rows_b, int* btok_d, float* bsurv_d,
                        const int* pld_hist_d, const int* pld_lo_d, const int* pld_prefix_d,
                        const int* pld_prefix_len_d, const int* unit_to_slot_d, int nslots, int nbents, int pld_mode,
                        float pld_thresh, int allow_samp, cudaStream_t s) {
  k_spec_pld_ext_batch<<<nbents, 256, 0, s>>>(in_d, ss_d, tok0_d, tok_stride, surv0_d, surv_stride, draft_rows_b,
                                              btok_d, bsurv_d, pld_hist_d, pld_lo_d, pld_prefix_d, pld_prefix_len_d,
                                              unit_to_slot_d, nslots, pld_mode, pld_thresh, allow_samp);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace detail

namespace ops {
void test_spec_next_gate(const StepIn* in_d, SpecState* ss_d, const int* drafts_d, const float* surv_d,
                         SampleOut* outs_d, cudaStream_t s) {
  detail::StepMs16 ms16{};
  detail::k_spec_next<<<1, 32, 0, s>>>(in_d, ss_d, drafts_d, surv_d, outs_d, nullptr, 0, -1.f, ms16, kDrafts, 0, 0, 0);
  CUDA_CHECK(cudaGetLastError());
}
void test_spec_gate_batch_all(const StepIn* in_d, SpecState* ss_d, const int* tok0_d, int tok_stride,
                              const float* surv0_d, int surv_stride, SampleOut* outs_d, cudaStream_t s) {
  detail::k_spec_gate_batch_all<<<1, 32, 0, s>>>(in_d, ss_d, tok0_d, tok_stride, surv0_d, surv_stride, outs_d);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace ops

}  // namespace model
