#include <string>
namespace lr1214 {bool load(const std::string&,std::string*);}
#include "lr.h"
// The TP=4 forward (model.h). Layer structure follows ref/inference/model.py (Block.forward with the
// single-pass mHC, Attention, Indexer, Compressor, MoE, Engram, ParallelHead); docs/engine.md has the
// per-step sequence and where each collective sits.
#include "model/model.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <string>
#include <vector>

#include "attn/launch.h"
#include "kernels/common.cuh"
#include "model/ddtree.cuh"
#include "model/impl.h"
#include "model/prefill.h"
#include "model/spec.h"
#include "model/state.h"
#include "model/spec_batch.h"

namespace model {

using namespace detail;

namespace {

// Bench only (Model::set_route_shift): row blockIdx.x's router logits [kExperts] rotated by
// shift * (row / group).
// DIAGNOSTICS (DSGB10_ROUTE_DUMP=FILE, rank 0): layer L's routed experts of every row into a ring by step,
// with the step's rows, slots and positions; the host appends each finished step to FILE (wait()).
__global__ void k_route_copy(const int* ridx, const ops::StepIn* in, int L, RouteRec* ring) {
  RouteRec& rr = ring[in->step % kRouteRing];
  const int R = in->rows < kMaxRows ? in->rows : kMaxRows;
  for (int i = threadIdx.x; i < R * kTopK; i += blockDim.x) rr.e[L][i / kTopK][i % kTopK] = (int16_t)ridx[i];
  if (L == 0 && threadIdx.x < kMaxRows) {
    rr.slot[threadIdx.x] = in->slot[threadIdx.x], rr.pos[threadIdx.x] = in->pos[threadIdx.x];
    if (threadIdx.x == 0) rr.R = R, rr.step = in->step;
  }
}

// DSGB10_GATE_SEP=1: a kernel that does nothing, launched without PDL between the router gate's GEMV and
// the MoE (model.cu ffn). At 2-4 rows the gate's 48 CTAs and moe_up's grid otherwise share the SMs while the gate
// streams its rows; with the gate ended first a tool step is 0.28 / 0.62 / 0.78 ms shorter at 2 / 3 / 4 rows.
__global__ void k_gate_sep(const float* gl, int* sink) {
  if (sink && gl[blockIdx.x * kExperts + threadIdx.x] > 3.0e38f) *sink = 1;
}

__global__ void route_rotate(float* gl, int shift, int group) {
  __shared__ float s[kExperts];
  float* g = gl + (size_t)blockIdx.x * kExperts;
  for (int i = threadIdx.x; i < kExperts; i += blockDim.x) s[i] = g[i];
  __syncthreads();
  for (int i = threadIdx.x; i < kExperts; i += blockDim.x) g[(i + shift * (blockIdx.x / group)) % kExperts] = s[i];
}

}  // namespace
// copy drafts (docs/copy.md): DSGB10_EXACT_SOLO=mask (bit i: the wide bucket ops::wide_bucket_rows(i)): the batch step graph
// gets a second body for each of those buckets, captured with DSGB10_NORM_EXACT / DSGB10_WIDE_EXACT in force
// (g_xbody), and a step takes it when all its rows are ONE entry's and it is wide (17+ rows): a copy step of a request
// that decodes alone (without copy drafts one entry never has more than kSessTok rows). Every other step (1..16
// rows, or two or more entries) runs the bodies and kernels of before, bit for bit; DSGB10_NORM_EXACT and
// DSGB10_WIDE_EXACT then act in the solo bodies only. 0 / unset: no extra body, the two variables act as before.
namespace detail {
bool g_xbody = false;
bool g_ctail = false;
int exact_solo() {
  static const int v = [] {
    const char* e = getenv("DSGB10_EXACT_SOLO");
    const int m = e && *e ? atoi(e) & ((1 << ops::kNumWideBuckets) - 1) : 0;
    return m;
  }();
  return v;
}
}  // namespace detail
int gsample_mode() {
  static const int v = [] {
    const char* e = getenv("DSGB10_GSAMPLE");
    const int m = e && *e ? atoi(e) : 0;
    if (m < 0 || m > 2) die("DSGB10_GSAMPLE=%s: 0, 1 or 2", e);
    if (m) std::fprintf(stderr, "sample: DSGB10_GSAMPLE=%d: %s on the Gumbel path (top-p / top-k rows: Gumbel-max among the kept tokens)\n", m,
                        m == 1 ? "sampled requests without a client seed" : "every sampled request");
    return m;
  }();
  return v;
}
namespace {
ops::StepSamp samp_of(const Sampling& s) { return ops::StepSamp{s.seed, s.temperature, s.top_p, s.top_k, s.n_top}; }

// night (technique 5): at 9..16 rows the normed GEMVs' prologue (every CTA normalising all rows) made wq_b,
// wq_a+wkv and the gate run at 50-150 GB/s; one rmsnorm launch, then the plain r16 GEMVs, gives the same bits
// (test_kernels rows16 checks fused == unfused). DSGB10_FUSED16=1 restores the fused prologues.
// DSGB10_WIDE_SH=1: the wide step's shared expert (moe_prefill phase 2: its w1 + w3 SwiGLU GEMM and its
// w2 GEMM, 8.9 MB a layer) on the side stream sb from ffn_norm on, beside the gate GEMM (3 CTAs), router_topk (1 CTA) and
// the bucketing, which today run one after another with the shared expert (9 CTAs) between the router and the routed
// experts: ~225 us a layer before the routed experts start, with most SMs idle. It needs only the normed, quantised
// input, not the routes. The same kernels on the same inputs, so every output has the same bits.
bool wide_sh() {
  static const bool u = getenv("DSGB10_WIDE_SH") && atoi(getenv("DSGB10_WIDE_SH"));
  return u;
}

// DSGB10_WIDE_AR=1: a wide step's all-reduces move 1.31 MB (FFN, fp32) and 0.66 MB (attention, bf16) a
// rank; k_allreduce_hc_wide has every rank receive the other three's partials whole (3x the payload through its one
// 200G port: 250 and 150 us a call, 14 % of a 64-row step). comm::allreduce_bulk_* reduces each quarter on one rank and
// all-gathers the sums (1.5x the payload), then the separate kernels finish: the same sums in the same order and the
// same hc_post / hc_pre arithmetic (ops.h: allreduce_hc is bit-identical to this chain).
bool wide_ar() {
  static const bool u = getenv("DSGB10_WIDE_AR") && atoi(getenv("DSGB10_WIDE_AR"));
  return u;
}

// DSGB10_WIDE_AR=2: as 1, and the FFN's bulk all-reduce rounds each reduced quarter to bf16 on the rank
// that sums it, before the all-gather (comm::allreduce_bulk_f32_bf16): the all-gather carries half the bytes and the
// separate f32_to_bf16 kernel goes. The fp32 sums and the one rounding (__float2bfloat16_rn) are the same.
bool wide_ar2() {
  static const bool u = getenv("DSGB10_WIDE_AR") && atoi(getenv("DSGB10_WIDE_AR")) >= 2;
  return u;
}
bool wide_ar3() {
  static const bool u = getenv("DSGB10_WIDE_AR") && atoi(getenv("DSGB10_WIDE_AR")) >= 3;
  return u;
}
int bulk_n_colls(uint32_t cap, size_t nbytes, bool f32) {
  static const uint32_t env_c = [] {
    const char* e = std::getenv("DSGB10_BULK_CHUNK");
    return e ? (uint32_t)std::atol(e) : 0u;
  }();
  const uint32_t mask = f32 ? 127u : 63u;
  uint32_t chunk = (env_c && env_c < cap) ? env_c : cap;
  chunk &= ~mask;
  if (!chunk) chunk = cap & ~mask;
  return (int)(2 * ((nbytes + chunk - 1) / chunk));
}

// DSGB10_AR_BULK=F[,A] (needs DSGB10_WIDE_AR): rows from which the FFN (F) and the attention (A)
// all-reduce run as the bulk chain; unset: kDecodeRows + 1 for both (wide steps only, as before).
int ar_bulk_min(int attn) {
  static int m[3] = {0, kDecodeRows + 1, kDecodeRows + 1};
  if (!m[0]) {
    if (const char* e = getenv("DSGB10_AR_BULK")) {
      sscanf(e, "%d,%d", &m[1], &m[2]);
      for (int i = 1; i < 3; ++i) m[i] = m[i] < 2 ? 2 : m[i];
      fprintf(stderr, "wide_ar: bulk all-reduce chain from %d rows (FFN), %d rows (attention)\n", m[1], m[2]);
    }
    m[0] = 1;
  }
  return m[1 + attn];
}
// exact: DSGB10_WIDE_EXACT=bits runs parts of a wide step's body (17..64 rows) through the decode kernels in groups of
// kDecodeRows rows, each row computing what it computes in a 16-row step (the weights are read once per group):
// 1 wq_a + wkv and wq_b, 2 wo_a + wo_b, 4 the router gate, 8 the MoE, 16 the Engram's GEMV. 0 (default): the wide body.
// exact wide steps (docs/copy.md): bit 64 runs the families selected by bits 1..16 through the row-group kernels instead
// (dsk::gemv_fp8_rows, gemv_woa_rows, gemv_bf16_rows, moe_rows): the same bits, the weights read once for all the rows.
// 95 = the whole exact wide body, fast. DSGB10_WIDE_EXACT_GQ (0, 2, 4): moe_rows' groups a pass.
// copy drafts: with DSGB10_EXACT_SOLO (exact_solo(), below) only inside the solo bodies (g_xbody): every other step keeps
// the kernels of before.
int wide_exact(int R = 0) {
  static const int v = getenv("DSGB10_WIDE_EXACT") ? atoi(getenv("DSGB10_WIDE_EXACT")) : 0;
  static const int wd_lo = getenv("DSGB10_WIDE_DENSE_RG") ? atoi(getenv("DSGB10_WIDE_DENSE_RG")) : 0;
  static const int wd_hi = getenv("DSGB10_WIDE_DENSE_RG_HI") ? atoi(getenv("DSGB10_WIDE_DENSE_RG_HI")) : 0;
  if (R > 64) return 0;  // wide128: R=65..128 always runs Tensor Core gemm_fp8_p / moe_prefill
  if (exact_solo() && !g_xbody) return (R > 32) ? wd_hi : wd_lo;
  return v;
}
int wide_gq() {
  static const int v = getenv("DSGB10_WIDE_EXACT_GQ") ? atoi(getenv("DSGB10_WIDE_EXACT_GQ")) : 0;
  return v;
}
// exact wide: DSGB10_WIDE_EXACT_MT (1, 2): wo_b's row-group kernel's tiles of 8 weight rows per warp (the same bits; 2
// halves the activation reads per output: 64 rows of wo_b's input no longer fit L1)
int wide_mt() {
  static const int v = getenv("DSGB10_WIDE_EXACT_MT") ? atoi(getenv("DSGB10_WIDE_EXACT_MT")) : 1;
  return v == 2 ? 2 : 1;
}
// DSGB10_TARGET_MT2=bits (default 0; mask 227): geometry-specific mt=2 in Model::Impl::attention (all STACK:0, R<=32):
//   bit 1:   wo_b (R=1..8, local copy of c8 with wk=16)
//   bit 2:   fused q_norm + wq_b (R=2..8, local copy of c8k with wk=8; leave 0 for 225 to keep Stage 3A k_gemv_fp8_norm_p)
//   bit 32:  unfused wq_b (R=9..16, gemv_fp8_r16_mt2, G=1 MT=2 wk=8)
//   bit 64:  wo_b (R=9..16, gemv_fp8_r16_mt2, G=1 MT=2 wk=16)
//   bit 128: exact wide wq_b (R=17..32, G=2 MT=2 wk=8)
int target_mt2() {
  static const int v = getenv("DSGB10_TARGET_MT2") ? (atoi(getenv("DSGB10_TARGET_MT2")) & 227) : 0;
  return v;
}
// DSGB10_ATTN_ELIDE=mask (default 0; bits 4/8/16: sparse_attn empty-split skip; bit 32: skip_seg1 ix_wqb GEMV;
// bit 64: skip ix_wqb L2 prefetch).
int attn_elide() {
  static const int v = getenv("DSGB10_ATTN_ELIDE") ? (atoi(getenv("DSGB10_ATTN_ELIDE")) & 127) : 0;
  return v;
}
// DSGB10_AR_FUSE_RS=0|2 (default 0): bit 2 enables single-chunk FP32 RS -> BF16 AG fused hc_post/hc_pre on R=17..28.
int ar_fuse_rs() {
  static const int v = getenv("DSGB10_AR_FUSE_RS") ? (atoi(getenv("DSGB10_AR_FUSE_RS")) & 2) : 0;
  return v;
}
// DSGB10_CERT_REUSE_HFIN=0|1 (default 0): reuse 512-thread pre-normed hfin via gemv_bf16x_masked (NORM=false).
bool cert_reuse_hfin() {
  static const bool u = getenv("DSGB10_CERT_REUSE_HFIN") && atoi(getenv("DSGB10_CERT_REUSE_HFIN")) != 0;
  return u;
}
// exact: DSGB10_NORM_EXACT=1: the separate RMSNorm launches of a 9..64-row step (attn_norm, q_norm, ffn_norm) add each
// row's squares in the order of the fused kernels a step of at most 8 rows runs (their thread count), so a row's normed
// input has the same bits in a step of any size. 0 / unset: D / 8 threads, as before (the 1/rms may differ in its last
// bit, which flips a bf16 rounding now and then: rows of a 9..16-row step are then not those of a 1..8-row step).
// Steps of 9..16 rows only, and wide steps when DSGB10_WIDE_EXACT is set: a plain wide step is not bit-equal whatever
// its norm, and the fused order costs it about 2 % (64 CTAs of 256 threads instead of 640).
int norm_nt(const dsk::GemvCfg& c, int R) {
  static const bool on = getenv("DSGB10_NORM_EXACT") && atoi(getenv("DSGB10_NORM_EXACT"));
  if (exact_solo() && !g_xbody) return 0;  // copy drafts: the solo bodies only
  return on && (R <= kDecodeRows || wide_exact(R)) ? 32 * c.wn * c.wk : 0;
}
// exact: DSGB10_R16_EXACT=bits runs parts of a 9..16-row step through the kernels of a step of at most 8 rows, in two
// groups (the weights are read once per group): 1 wq_a + wkv and wq_b, 2 wo_a + wo_b, 4 the router gate, 8 the MoE,
// 16 the Engram's GEMV, 32 the head. 0 (default): the 16-row kernels.
int r16_exact() {
  static const int v = getenv("DSGB10_R16_EXACT") ? atoi(getenv("DSGB10_R16_EXACT")) : 0;
  return v;
}
// exact: DSGB10_OEA's re-routing never touches a step of one session's rows (copy steps); DSGB10_OEA_SOLO=1: it does,
// as before (any step of MINROWS rows).
bool oea_solo() {
  static const bool v = getenv("DSGB10_OEA_SOLO") && atoi(getenv("DSGB10_OEA_SOLO"));
  return v;
}

bool unfused16() {
  static const bool u = !(getenv("DSGB10_FUSED16") && atoi(getenv("DSGB10_FUSED16")));
  return u;
}

}  // namespace

Model::Impl::Impl(int r, const Options& op) : rank(r), opt(op) {
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  // the side streams' few small kernels go ahead of the main stream's queued GEMV CTAs, or they wait
  // for whole GEMVs to drain (and their results, e.g. the mixes, end up on the critical path)
  int pri_lo = 0, pri_hi = 0;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&pri_lo, &pri_hi));
  CUDA_CHECK(cudaStreamCreateWithPriority(&sa, cudaStreamNonBlocking, pri_hi));
  CUDA_CHECK(cudaStreamCreateWithPriority(&sb, cudaStreamNonBlocking, pri_hi));
  if (opt.l2pf) {
    CUDA_CHECK(cudaStreamCreateWithPriority(&sc, cudaStreamNonBlocking, pri_hi));
    l2s = dalloc<dsk::L2pfState>(1);
    dsk::l2pf_tune_env(rank);  // DSGB10_L2PF
  }
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
  for (auto& e : ev_join) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  c8k.tiled = c8.tiled = true;
  const int R = kMaxRows;
  if (opt.slots < 1 || opt.slots > kMaxSlots) die("model: %d session slots (1..%d)", opt.slots, kMaxSlots);
  nslots = opt.slots;
  // big slots (Options::big_slots): kUnitMul units each, the small ones one unit of max_ctx / kUnitMul
  const int nbig = opt.big_slots > 0 && opt.big_slots < nslots ? opt.big_slots : nslots;
  const int mul = nbig < nslots ? kUnitMul : 1;
  if (mul > 1 && opt.max_ctx % (2 * kUnitMul)) die("model: --max-ctx %d with big slots: a multiple of %d", opt.max_ctx, 2 * kUnitMul);
  const int unit_ctx = opt.max_ctx / mul;
  nunits = 0;
  for (int s = 0; s < nslots; ++s) {
    unit_of[s] = nunits;
    slot_ctx_[s] = s < nbig ? opt.max_ctx : unit_ctx;
    nunits += s < nbig ? mul : 1;
  }
  if (nunits > kMaxUnits) die("model: %d session units (at most %d)", nunits, kMaxUnits);
  // per-layer window rings, and the kv sources' caches, keys and carries: one of each per unit
  for (int L = 0; L < kLayers; ++L) {
    ring_kv0[L] = dalloc<uint8_t>(nunits * kRingKvBytes);
    ring_sc0[L] = dalloc<uint8_t>(nunits * kRingScBytes);
  }
  for (int L : {2, 8, 14, 20}) {
    KvSrc& k = kvs0[kv_slot(L)];
    // Round up to a multiple of 64 so big-slot unit boundaries align exactly with 64-key CSA2 max_ksc pages.
    k.cap = ((unit_ctx / ratio_of(L) + 64) + 63) & ~63;  // a big slot: kUnitMul of these end to end (>= max_ctx / ratio + 64)
    // Reserve +8 DDTree scratch entries at the tail [nunits*cap .. nunits*cap+7] (disjoint from all big slots).
    const size_t total_entries = (size_t)nunits * (size_t)k.cap + 8;
    k.ckv = dalloc<uint8_t>(total_entries * 256);
    k.csc = dalloc<uint8_t>(total_entries * 32);
    k.ik = dalloc<uint8_t>(total_entries * 64);
    k.iksc = dalloc<uint8_t>(total_entries * 4);
    k.max_ksc = dalloc<uint8_t>(nunits * k.max_ksc_stride());
    CUDA_CHECK(cudaMemset(k.max_ksc, 0xFF, nunits * k.max_ksc_stride()));  // 255 = uncertified sentinel
    CUDA_CHECK(cudaStreamSynchronize(0));
    k.carry_kv = dalloc<float>(nunits * KvSrc::kCarryStride);
    k.carry_sc = dalloc<float>(nunits * KvSrc::kCarryStride);
    if (ratio_of(L) > 1) {
      k.tree_carry_kv = dalloc<float>(8 * kHead);
      k.tree_carry_sc = dalloc<float>(8 * kHead);
    }
  }
  tetris_on = getenv("DSGB10_TETRIS") && atoi(getenv("DSGB10_TETRIS")) != 0;
  if (tetris_on) {
    tetris_states = dalloc<tetris::TetrisSlotState>(kMaxUnits);
    tetris_masks = dalloc<tetris::TetrisStepMasks>(1);
    if (rank == 0)
      std::printf("model: MoE-TETRIS on (DSGB10_TETRIS=1, taps={8,16,24,36}, states=%d)\n", kMaxUnits);
  }
  if (rank == 0 && nunits != nslots)
    std::printf("model: %d session slots, %d of %d positions and %d of %d (%d units)\n", nslots, nbig, opt.max_ctx,
                nslots - nbig, unit_ctx, nunits);
  use_slot(0);
  dsk::moe_init();
  if (const char* e = getenv("DSGB10_GATE_SEP")) {
    if (std::sscanf(e, "%d,%d,%d", &gate_sep, &gate_sep_lo, &gate_sep_hi) < 1 || gate_sep < 0 || gate_sep > 1)
      die("model: DSGB10_GATE_SEP=%s (MODE[,LO,HI], MODE 0 or 1)", e);
    if (rank == 0 && gate_sep) std::printf("model: DSGB10_GATE_SEP=%d in steps of %d..%d rows\n", gate_sep, gate_sep_lo, gate_sep_hi);
  }
  if (const char* e = getenv("DSGB10_EXT_ROUTE")) {
    int lo = 0, hi = 0, pdl = 0;
    const int n = std::sscanf(e, "%d,%d,%d", &lo, &hi, &pdl);
    if (n == 1 && lo == 0) {
      ext_route_lo = 1 << 30, ext_route_hi = 0, ext_route_pdl = 0;
    } else if (n >= 2) {
      ext_route_lo = lo, ext_route_hi = hi, ext_route_pdl = n >= 3 ? pdl : 0;
    } else {
      die("model: DSGB10_EXT_ROUTE=%s (0 or LO,HI[,PDL])", e);
    }
    if (rank == 0)
      std::printf("model: DSGB10_EXT_ROUTE=%d..%d (pdl=%d)\n", ext_route_lo, ext_route_hi, ext_route_pdl);
  } else {
    const dsk::DownGeomCfg dg = dsk::moe_down_geom();
    const bool cmp = getenv("DSGB10_MOE_COMPACT") && atoi(getenv("DSGB10_MOE_COMPACT")) > 0;
    if (dg.small > 0 || dg.r16 > 0 || cmp) {
      ext_route_lo = (dg.small >= 2 || cmp) ? 2 : (dg.small == 1 ? 5 : 9);
      ext_route_hi = (dg.r16 > 0 || cmp) ? dsk::kMaxRows : dsk::kLowRows;
      if (rank == 0)
        std::printf("model: auto EXT_ROUTE=%d..%d (down_geom=%d,%d,%d compact=%d)\n", ext_route_lo, ext_route_hi,
                    dg.small, dg.r16, dg.wide, cmp ? 1 : 0);
    }
  }
  if (const char* rd = getenv("DSGB10_ROUTE_DUMP"); rd && rank == 0) {
    route_ring = dalloc<RouteRec>(kRouteRing);
    route_f = fopen(rd, "wb");
    if (!route_f) die("model: DSGB10_ROUTE_DUMP %s", rd);
  }
  rope_plain = dalloc<float2>((size_t)(opt.max_ctx + 8) * 32);
  rope_yarn = dalloc<float2>((size_t)opt.max_ctx * 32);
  attn::rope_table_build(rope_plain, opt.max_ctx + 8, false, st);
  attn::rope_table_build(rope_yarn, opt.max_ctx, true, st);
  kstride = std::max(opt.max_ctx, kPoolBlocks * 8);
  kstride = (kstride + attn::kScoreAlign - 1) / attn::kScoreAlign * attn::kScoreAlign;

  x = dalloc<bf16>((size_t)R * kHcDim);
  mid = dalloc<bf16>((size_t)R * kHcDim);
  y = dalloc<bf16>((size_t)R * kDim);
  yraw = dalloc<bf16>((size_t)R * kDim);
  sub = dalloc<bf16>((size_t)R * kDim);
  part = dalloc<bf16>((size_t)R * kDim);
  qa = dalloc<bf16>((size_t)R * kQLora);
  kvx = dalloc<bf16>((size_t)R * kHead);
  q = dalloc<bf16>((size_t)R * kQ);
  iqpre = dalloc<bf16>((size_t)R * kIdxQ);
  o = dalloc<bf16>((size_t)R * kQ);
  hfin = dalloc<bf16>((size_t)R * kDim);
  for (auto& p : pm) p = dalloc<float>((size_t)R * kHc);
  a_pre = dalloc<float>((size_t)R * kHc);
  a_post = dalloc<float>((size_t)R * kHc);
  a_comb = dalloc<float>((size_t)R * kHc * kHc);
  f_post = dalloc<float>((size_t)R * kHc);
  f_comb = dalloc<float>((size_t)R * kHc * kHc);
  hc_chunks = dalloc<float>((size_t)attn::hc_chunks(0, kDim) * R * 25);
  amix = dalloc<float>((size_t)kRanks * R * ops::kMixStride);
  ckvf = dalloc<float>((size_t)R * kHead);
  cscf = dalloc<float>((size_t)R * kHead);
  wproj = dalloc<float>((size_t)R * kIdxHeads);
  dense_scratch = dalloc<uint32_t>(attn::index_dense_scratch() / sizeof(uint32_t));
  gl = dalloc<float>((size_t)R * kExperts);
  ridx = dalloc<int>((size_t)R * kTopK);
  rwts = dalloc<float>((size_t)R * kTopK);
  ymoe = dalloc<float>((size_t)R * kDim);
  logits = dalloc<float>((size_t)R * kVocabPart);
  lgath = dalloc<float>((size_t)kRanks * R * kVocabPart);
  po = dalloc<float>((size_t)R * kMaxSplits * kHeads * kHead);
  pml = dalloc<float>((size_t)R * kMaxSplits * kHeads * 2);
  yq = dalloc<uint8_t>((size_t)R * kDim);
  ys = dalloc<uint8_t>((size_t)R * kDim / 32);
  oq = dalloc<uint8_t>((size_t)R * kOPart);
  os = dalloc<uint8_t>((size_t)R * kOPart / 32);
  o8q = dalloc<uint8_t>((size_t)R * kQ);
  o8s = dalloc<uint8_t>((size_t)R * kQ / 32);
  pack = dalloc<uint8_t>(ops::attn_pack_bytes(R, 2));
  skip_ix_d = dalloc<uint8_t>(2);
  // the index scans' key buffers: one group of kDecodeRows rows (wide64 steps run the indexer in groups)
  keys = dalloc<uint16_t>((size_t)kDecodeRows * kstride);
  bkeys = dalloc<uint16_t>((size_t)kDecodeRows * kstride / 8);
  for (int i = 0; i < kIdxSlots; ++i) {
    topk[i] = dalloc<int>((size_t)R * kIdxTopk);
    topkey[i] = dalloc<uint16_t>((size_t)R * kIdxTopk);
  }
  pool = dalloc<int>((size_t)R * kPoolBlocks);
  poolkey = dalloc<uint16_t>((size_t)R * kPoolBlocks);
  moe_ws = dalloc<uint8_t>(dsk::moe_workspace_bytes());
  moe_pws = dalloc<uint8_t>(std::max(dsk::moe_prefill_workspace_bytes(kMaxRows, kExperts), dsk::moe_rows_workspace_bytes()));  // wide64: moe_prefill's (exact wide: moe_rows')
  in_h = halloc<ops::StepIn>(ops::kInSlots);
  in_d = dalloc<ops::StepIn>(1);
  tok_d = in_d->tokens;
  pos_d = in_d->pos;
  in_ctr = dalloc<uint32_t>(1);
  fb = dalloc<int32_t>(kMaxRows);
  out_h = halloc<ops::SampleOut>(ops::kOutSlots);
  ctl_h = halloc<uint32_t>(1);
  samp_ctr = dalloc<uint32_t>(1);
  for (auto& e : ev_beg) CUDA_CHECK(cudaEventCreate(&e));
  for (auto& e : ev_end) CUDA_CHECK(cudaEventCreate(&e));
  for (auto& e : ev_pf) CUDA_CHECK(cudaEventCreate(&e));
  for (auto& e : ev_mark) CUDA_CHECK(cudaEventCreate(&e));

  for (int e = 0; e < 2; ++e) {
    e_send[e] = halloc<uint8_t>(kEngramSegMax);
    e_off[e] = halloc<uint32_t>((size_t)R * kEngramCols);
  }
  e_done = halloc<uint64_t>(2);
  e_gath = dalloc<uint8_t>(kRanks * kEngramSegMax);
  e_xq = dalloc<uint8_t>((size_t)R * kEngramK);
  e_xs = dalloc<uint8_t>((size_t)R * kEngramK / 32);
  e_kv = dalloc<bf16>((size_t)R * kEngramN);
  e_part = dalloc<uint8_t>((size_t)R * kEngramPartBytes);
  e_pgath = dalloc<uint8_t>((size_t)kRanks * R * kEngramPartBytes);
  ids.resize((size_t)R * 2 * kEngramCols);

  inj_h = halloc<uint8_t>((size_t)R * (kHcDim * 2 + kHc * 4));
  inj_g = dalloc<uint8_t>((size_t)kRanks * R * (kHcDim * 2 + kHc * 4));
  CUDA_CHECK(cudaStreamSynchronize(st));
}

Model::Impl::~Impl() {
  for (auto& g : graphs) cudaGraphExecDestroy(g.second);
  cudaStreamDestroy(sa);
  cudaStreamDestroy(sb);
}

void Model::Impl::dump(Sink* sink, int L, const char* name, int pos0, int R, const void* dev, size_t row_bytes) {
  sync();
  dump_buf.resize(R * row_bytes);
  CUDA_CHECK(cudaMemcpy(dump_buf.data(), dev, R * row_bytes, cudaMemcpyDeviceToHost));
  sink->tensor(L, name, pos0, R, dump_buf.data(), row_bytes);
}

// golden injection: rank 0's Sink::fill, all-gathered so every rank takes the same rows
void Model::Impl::inject(Sink* sink, int L, const char* name, int pos0, int R, void* dev, size_t row_bytes) {
  sync();
  if (rank == 0) sink->fill(L, name, pos0, R, inj_h, row_bytes);
  comm::allgather(ch, inj_h, inj_g, (size_t)R * row_bytes, st);
  CUDA_CHECK(cudaMemcpyAsync(dev, inj_g, (size_t)R * row_bytes, cudaMemcpyDeviceToDevice, st));
}

// ---- weights ----------------------------------------------------------------------------------

void Model::Impl::bind(dsw::WeightFile& wf, comm::Ring& ring) {
  ch = ring.dev();
  auto need = [&](const std::string& n, dsw::DType t, std::initializer_list<int64_t> shape) -> uint8_t* {
    const dsw::DeviceTensor& d = wf[n];
    if (d.dtype != t || d.ndim != (int)shape.size())
      die("weights: %s has dtype %s ndim %d", n.c_str(), dsw::dtype_name(d.dtype), d.ndim);
    int i = 0;
    for (int64_t s : shape) {
      if (s >= 0 && d.shape[i] != s)
        die("weights: %s dim %d is %lld, expected %lld", n.c_str(), i, (long long)d.shape[i], (long long)s);
      ++i;
    }
    return static_cast<uint8_t*>(d.data);
  };
  using dsw::DType;
  using dsw::Layout;
  // The kernels read tiled layouts (engine/kernels/README.md); a file from before version 2 (or a tensor
  // the converter leaves natural, e.g. Engram's wkv) is re-laid here.
  auto grow = [&](size_t bytes) {
    if (bytes <= scratch_bytes) return;
    sync();
    if (scratch) CUDA_CHECK(cudaFree(scratch));
    scratch = dalloc<uint8_t>(bytes);
    scratch_bytes = bytes;
  };
  auto layout = [&](const std::string& n) { return wf[n].layout; };
  auto tile8 = [&](const std::string& n, uint8_t* p, int N, int Kb, Layout want) {
    const Layout l = layout(n);
    if (l == want) return;
    if (l != Layout::Natural) die("weights: %s is %s, expected %s", n.c_str(), dsw::layout_name(l), dsw::layout_name(want));
    grow((size_t)N * Kb);
    dsk::tile_fp8(p, scratch, N, Kb, st);
    CUDA_CHECK(cudaMemcpyAsync(p, scratch, (size_t)N * Kb, cudaMemcpyDeviceToDevice, st));
  };
  auto tile4 = [&](const std::string& n, uint8_t* w, uint8_t* s, int N, int K) {
    const Layout l = layout(n + ".weight");
    if (l != layout(n + ".scale")) die("weights: %s values and scales differ in layout", n.c_str());
    if (l == Layout::L3) return;
    if (l != Layout::Natural) die("weights: %s is %s, expected L3", n.c_str(), dsw::layout_name(l));
    const size_t wb = (size_t)N * K / 2, sb = (size_t)N * K / 32;
    grow(wb + sb);
    dsk::tile_fp4(w, s, scratch, scratch + wb, N, K, st);
    CUDA_CHECK(cudaMemcpyAsync(w, scratch, wb, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(s, scratch + wb, sb, cudaMemcpyDeviceToDevice, st));
  };

  embed = reinterpret_cast<const bf16*>(need("embed.weight", DType::BF16, {kVocab, kDim}));
  norm_w = reinterpret_cast<const bf16*>(need("norm.weight", DType::BF16, {kDim}));
  {
    uint8_t* h = need("head.weight", DType::BF16, {kVocabPart, kDim});
    tile8("head.weight", h, kVocabPart, kDim * 2, Layout::L2);
    head = h;
  }
  float* hc_local = nullptr;
  double code_share = 0;  // the experts' scale codes: the share of 32-scale groups coded, summed over layers
  size_t code_bytes = 0;
  for (int L = opt.first_layer; L < opt.n_layers; ++L) {
    LayerW& w = lw[L];
    const std::string p = "layers." + std::to_string(L) + ".";
    auto f8 = [&](const std::string& n, int N, int K, const uint8_t** W, const uint8_t** S) {
      uint8_t* wp = need(p + n + ".weight", DType::F8_E4M3, {N, K});
      *S = need(p + n + ".scale", DType::F8_E8M0, {(N + 31) / 32, K / 32});
      tile8(p + n + ".weight", wp, N, K, Layout::L1);
      *W = wp;
    };
    f8("attn.wq_a", kQaPart, kDim, &w.wqa, &w.sqa);
    f8("attn.wkv", kKvPart, kDim, &w.wkv, &w.skv);
    f8("attn.wq_b", kQ, kQLora, &w.wqb, &w.sqb);
    f8("attn.wo_a", kOPart, kWoaK, &w.woa, &w.soa);
    f8("attn.wo_b", kDim, kOPart, &w.wob, &w.sob);
    lr1214::bind(w.wob,L,rank,kOPart);
    w.q_norm = reinterpret_cast<const bf16*>(need(p + "attn.q_norm.weight", DType::BF16, {kQLora}));
    w.kv_norm = reinterpret_cast<const bf16*>(need(p + "attn.kv_norm.weight", DType::BF16, {kHead}));
    w.attn_norm = reinterpret_cast<const bf16*>(need(p + "attn_norm.weight", DType::BF16, {kDim}));
    w.ffn_norm = reinterpret_cast<const bf16*>(need(p + "ffn_norm.weight", DType::BF16, {kDim}));
    w.sink = reinterpret_cast<const float*>(need(p + "attn.attn_sink", DType::F32, {kHeads}));
    if (kv_src(L)) {
      // version 1 holds the whole compressor on every rank; this rank projects rows [128r, +128)
      const std::string c = p + "attn.compressor.";
      const dsw::DeviceTensor& t = wf[c + "wkv.weight"];
      const int64_t rows = t.shape[0];
      if (rows != kHead && rows != kCompPart) die("weights: %swkv.weight has %lld rows", c.c_str(), (long long)rows);
      const size_t off = rows == kHead ? (size_t)kCompPart * rank * kDim : 0;
      w.c_wkv = reinterpret_cast<const bf16*>(need(c + "wkv.weight", DType::BF16, {rows, kDim})) + off;
      if (ratio_of(L) > 1)
        w.c_wgate = reinterpret_cast<const bf16*>(need(c + "wgate.weight", DType::BF16, {rows, kDim})) + off;
      w.c_norm = reinterpret_cast<const bf16*>(need(c + "norm.weight", DType::BF16, {kHead}));
      w.c_wk = reinterpret_cast<const bf16*>(need(p + "attn.indexer.wk.weight", DType::BF16, {kIdxDim, kHead}));
      w.c_knorm = reinterpret_cast<const bf16*>(need(p + "attn.indexer.k_norm.weight", DType::BF16, {kIdxDim}));
    }
    if (idx_src(L)) {
      f8("attn.indexer.wq_b", kIdxQ, kQLora, &w.ix_wqb, &w.ix_sqb);
      w.ix_wproj = reinterpret_cast<const bf16*>(need(p + "attn.indexer.weights_proj.weight", DType::BF16, {kIdxHeads, kDim}));
    }
    {
      // replicated: all 384 router logits on every rank cost 2.9 MB more reads per layer than this
      // rank's 96 rows, less than their all-gather on the critical path (the tiles of 8 rows concatenate)
      uint8_t* g = need(p + "ffn.gate.weight", DType::BF16, {kGatePart, kDim});
      tile8(p + "ffn.gate.weight", g, kGatePart, kDim * 2, Layout::L2);
      w.gate = dalloc<uint8_t>((size_t)kExperts * kDim * 2);
      comm::allgather(ch, g, w.gate, (size_t)kGatePart * kDim * 2, st);
      w.gate_bias = reinterpret_cast<const float*>(need(p + "ffn.gate.bias", DType::F32, {kExperts}));
      if (const dsw::DeviceTensor* vl = wf.find(p + "ffn.gate.bias_vl"))  // vision (prefill of image spans only)
        if (vl->dtype == DType::F32 && vl->ndim == 1 && vl->shape[0] == kExperts)
          w.gate_bias_vl = reinterpret_cast<const float*>(vl->data);
    }
    {
      dsk::MoeWeights& m = w.moe;
      const std::string e = p + "ffn.experts.";
      uint8_t* w1 = need(e + "w1.weight", DType::E2M1X2, {kExperts, kInterPart, kDim / 2});
      uint8_t* s1 = need(e + "w1.scale", DType::F8_E8M0, {kExperts, kInterPart, kDim / 32});
      uint8_t* w3 = need(e + "w3.weight", DType::E2M1X2, {kExperts, kInterPart, kDim / 2});
      uint8_t* s3 = need(e + "w3.scale", DType::F8_E8M0, {kExperts, kInterPart, kDim / 32});
      uint8_t* w2 = need(e + "w2.weight", DType::E2M1X2, {kExperts, kDim, kInterPart / 2});
      uint8_t* s2 = need(e + "w2.scale", DType::F8_E8M0, {kExperts, kDim, kInterPart / 32});
      tile4(e + "w1", w1, s1, kExperts * kInterPart, kDim);
      tile4(e + "w3", w3, s3, kExperts * kInterPart, kDim);
      tile4(e + "w2", w2, s2, kExperts * kDim, kInterPart);
      m.w1 = w1, m.s1 = s1, m.w3 = w3, m.s3 = s3, m.w2 = w2, m.s2 = s2;
      // the scales' 1-bit codes (dsk::scale_code), which the decode and prefill MoE kernels read; the codes'
      // raw groups read the scales themselves, which stay
      const size_t n13 = dsk::scale_code_words(kExperts, kInterPart, kDim / 32);
      const size_t n2 = dsk::scale_code_words(kExperts, kDim, kInterPart / 32);
      uint32_t* code = dalloc<uint32_t>(2 * n13 + n2);
      int b1, b3, b2;
      code_share += dsk::scale_code(s1, kExperts, kInterPart, kDim / 32, code, &b1, st) / 3;  // as many groups each
      code_share += dsk::scale_code(s3, kExperts, kInterPart, kDim / 32, code + n13, &b3, st) / 3;
      code_share += dsk::scale_code(s2, kExperts, kDim, kInterPart / 32, code + 2 * n13, &b2, st) / 3;
      m.c1 = {code, (uint32_t)b1 * 0x01010101u};
      m.c3 = {code + n13, (uint32_t)b3 * 0x01010101u};
      m.c2 = {code + 2 * n13, (uint32_t)b2 * 0x01010101u};
      code_bytes += (2 * n13 + n2) * 4;
      f8("ffn.shared_experts.w1", kInterPart, kDim, &m.sh_w1, &m.sh_s1);
      f8("ffn.shared_experts.w3", kInterPart, kDim, &m.sh_w3, &m.sh_s3);
      f8("ffn.shared_experts.w2", kDim, kInterPart, &m.sh_w2, &m.sh_s2);
    lr1214::bind(m.sh_w2,L,rank,kInterPart);
    }
    // mHC: version 1 splits hc_fn by rows (6 of 24), version 2 by columns (rank r: [5120r, +5120));
    // either way every rank gets the whole projection.
    for (int h = 0; h < 2; ++h) {
      const std::string n = p + (h ? "hc_ffn_" : "hc_attn_");
      const dsw::DeviceTensor& t = wf[n + "fn"];
      const bool by_rows = t.shape[0] == kMix / kRanks;
      const float* local = reinterpret_cast<const float*>(
          need(n + "fn", DType::F32, {by_rows ? kMix / kRanks : kMix, by_rows ? kHcDim : kDim}));
      w.hc_fn[h] = dalloc<float>((size_t)kMix * kHcDim);
      const size_t bytes = (size_t)kMix * kHcDim * 4 / kRanks;
      if (by_rows) {
        comm::allgather(ch, local, w.hc_fn[h], bytes, st);
      } else {
        if (!hc_local) hc_local = dalloc<float>((size_t)kMix * kHcDim);
        comm::allgather(ch, local, hc_local, bytes, st);
        for (int r = 0; r < kRanks; ++r)
          CUDA_CHECK(cudaMemcpy2DAsync(w.hc_fn[h] + (size_t)kDim * r, (size_t)kHcDim * 4, hc_local + (size_t)kMix * kDim * r,
                                       (size_t)kDim * 4, (size_t)kDim * 4, kMix, cudaMemcpyDeviceToDevice, st));
      }
      w.hc_base[h] = reinterpret_cast<const float*>(need(n + "base", DType::F32, {kMix}));
      w.hc_scale[h] = reinterpret_cast<const float*>(need(n + "scale", DType::F32, {3}));
    }
    if (engram_layer(L)) {
      uint8_t* ew = need(p + "engram.wkv.weight", DType::F8_E4M3, {kEngramN, kEngramK});
      w.e_skv = need(p + "engram.wkv.scale", DType::F8_E8M0, {kEngramN / 32, kEngramK / 32});
      tile8(p + "engram.wkv.weight", ew, kEngramN, kEngramK, Layout::L1);
      w.e_wkv = ew;
      const bf16* qw = reinterpret_cast<const bf16*>(need(p + "engram.q_weight", DType::BF16, {kHc, kDim}));
      const bf16* kw = reinterpret_cast<const bf16*>(need(p + "engram.k_weight", DType::BF16, {kHc, kDim}));
      w.e_w = dalloc<float>((size_t)kHc * kDim);
      ops::mul_bf16(qw, kw, w.e_w, kHc * kDim, st);
    }
  }
  sync();
  if (scratch) CUDA_CHECK(cudaFree(scratch));
  scratch = nullptr;
  scratch_bytes = 0;
  if (hc_local) CUDA_CHECK(cudaFree(hc_local));
  if (opt.n_layers > opt.first_layer)
    std::printf("moe: the experts' scale codes, %.1f MiB: %.2f %% of their 32-scale groups coded\n", code_bytes / 1048576.0,
                100 * code_share / (opt.n_layers - opt.first_layer));
  bound = true;
}

// The head's coding: made beside the head, decoded and compared with it in full, then copied over it (the
// weight file's arena cannot give back the rest of the slot). Every reader moves at once: the head GEMVs
// here and in prefill.cu by head_coded, DSpark's bf16 head by spec_head_coded (its FP8 copy, made in bind_spec, is
// not touched). No step graph may hold the raw head's GEMV yet.
size_t Model::Impl::code_head(int* raw_tiles) {
  if (!bound || head_coded) die("model: code_head before bind, or twice");
  if (!graphs.empty()) die("model: code_head after a step was captured");
  sync();
  if (!cert.on && getenv("DSGB10_CERT") && atoi(getenv("DSGB10_CERT")) != 0) {
    uint8_t* q = dalloc<uint8_t>((size_t)kVocabPart * kDim);
    uint8_t* s = dalloc<uint8_t>((size_t)kVocabPart * kDim / 1024);
    dspark::head_fp8(head, q, s, st);
    cert_setup(head, q, s);
  }
  size_t bytes = 0;
  int raw = 0;
  uint8_t* x = dsk::bf16x_encode(head, kVocabPart, kDim, &bytes, &raw, st);
  if (const uint64_t bad = dsk::bf16x_check(x, head, kVocabPart, kDim, st))
    die("model: the coded head decodes wrong in %llu places", (unsigned long long)bad);
  if (raw_tiles) *raw_tiles = raw;
  if (bytes < (size_t)kVocabPart * kDim * 2) {
    CUDA_CHECK(cudaMemcpyAsync(const_cast<uint8_t*>(head), x, bytes, cudaMemcpyDeviceToDevice, st));
    head_coded = true;
  }
  sync();
  CUDA_CHECK(cudaFree(x));
  if (head_coded && spec) spec_head_coded();
  return head_coded ? bytes : 0;
}

// ---- session slots ----------------------------------------------------------------------------

void Model::Impl::use_slot(int s) {
  if (s < 0 || s >= nslots) die("model: slot %d of %d", s, nslots);
  const int u = unit_of[s];
  if (u != cur_unit) hist.swap(hists[cur_unit]), hist.swap(hists[u]);  // Engram's history: slot s's
  cur_slot = s, cur_unit = u;
  for (int L = 0; L < kLayers; ++L) ring_kv[L] = ring_kv0[L] + u * kRingKvBytes, ring_sc[L] = ring_sc0[L] + u * kRingScBytes;
  for (int k = 0; k < kKvSlots; ++k) kvs[k] = kvs0[k].at(u);
  spec_use_slot(u);  // the draft module's windows, once bound
}

attn::Window Model::Impl::step_win(int L) const {
  attn::Window w{ring_kv0[L], ring_sc0[L]};
  if (nunits > 1) w.slot = in_d->slot, w.kv_stride = kRingKvBytes, w.sc_stride = kRingScBytes;
  return w;
}

attn::Compressed Model::Impl::step_ckv(int k) const {
  attn::Compressed c = kvs0[k].compressed();
  if (nunits > 1) c.slot = in_d->slot, c.kv_stride = kvs0[k].ckv_stride(), c.sc_stride = kvs0[k].csc_stride();
  c.scratch_base = nunits * kvs0[k].cap;
  return c;
}

attn::IndexKeys Model::Impl::step_keys(int k) const {
  attn::IndexKeys ik = kvs0[k].keys();
  if (nunits > 1) {
    ik.slot = in_d->slot;
    ik.k_stride = kvs0[k].ik_stride();
    ik.sc_stride = kvs0[k].iksc_stride();
    ik.max_ksc_stride = kvs0[k].max_ksc_stride();
  }
  ik.scratch_base = nunits * kvs0[k].cap;
  return ik;
}

void Model::Impl::reset_cur_slot_max_ksc() {
  const int su = slot_units(cur_slot);
  for (int k = 0; k < kKvSlots; ++k) {
    if (kvs[k].max_ksc)
      CUDA_CHECK(cudaMemsetAsync(kvs[k].max_ksc, 0xFF, (size_t)su * kvs[k].max_ksc_stride(), st));
  }
}

attn::CompressorCarry Model::Impl::step_carry(int k) const {
  attn::CompressorCarry c{kvs0[k].carry_kv, kvs0[k].carry_sc};
  if (nunits > 1) c.slot = in_d->slot, c.stride = KvSrc::kCarryStride;
  c.tree_kv = kvs0[k].tree_carry_kv;
  c.tree_score = kvs0[k].tree_carry_sc;
  return c;
}

// ---- Engram -----------------------------------------------------------------------------------

// Host side, once a step's tokens are known: hash the rows' n-grams and ask the store for this rank's
// records of both Engram layers (completion seqs seq[0], seq[1]); the GPU waits for them only when it
// reaches layer 1 / 14.
void Model::Impl::engram_prepare(int pos0, int R, const uint64_t seq[2]) {
  engram::hash_positions(*emap, hist.data(), nullptr, pos0, R, ids.data());
  engram_submit(R, seq);
}

void put_hist_tok(std::vector<int32_t>& h, int pos, int32_t tok) {
  if (pos < (int)h.size()) {
    if (h[pos] != tok) {
      h.resize((size_t)pos);
      h.push_back(tok);
    }
  } else {
    h.push_back(tok);
  }
}

void Model::Impl::engram_rows(int R, const int32_t* tok, const int32_t* pos, const int32_t* slot, const uint64_t seq[2],
                              int pad_to) {
  for (int r = 0; r < R; ++r) {
    std::vector<int32_t>& h = hist_of(slot[r]);
    if ((int)h.size() < pos[r]) die("model: slot %d's history ends at %zu, a row at %d", slot[r], h.size(), pos[r]);
    put_hist_tok(h, pos[r], tok[r]);
  }
  for (int r0 = 0, r1; r0 < R; r0 = r1) {  // a session's rows: consecutive positions of one slot
    for (r1 = r0 + 1; r1 < R && slot[r1] == slot[r0] && pos[r1] == pos[r1 - 1] + 1;) ++r1;
    engram::hash_positions(*emap, hist_of(slot[r0]).data(), nullptr, pos[r0], r1 - r0,
                           ids.data() + (size_t)r0 * 2 * kEngramCols);
  }
  // wide64: a wide bucket's pad rows look up row R - 1's n-grams again, so that the gathered segments and offsets
  // are the bucket's (the captured body's engram_seg) and the pad rows compute row R - 1's values
  for (int r = R; r < pad_to; ++r)
    std::copy(ids.begin() + (size_t)(R - 1) * 2 * kEngramCols, ids.begin() + (size_t)R * 2 * kEngramCols,
              ids.begin() + (size_t)r * 2 * kEngramCols);
  engram_submit(std::max(R, pad_to), seq);
}

void Model::Impl::engram_submit(int R, const uint64_t seq[2]) {
  for (int e = 0; e < 2; ++e) {
    engram::CellMap cm;
    cm.build(store->split(), e, ids.data(), R);
    for (int i = 0; i < R * kEngramCols; ++i)
      e_off[e][i] = (uint32_t)(cm.owner[i] * engram_seg(R) + (size_t)cm.index[i] * kEngramRow);
    engram::Request rq;
    rq.layer = e;
    rq.ids = ids.data();
    rq.n_pos = R;
    rq.out = e_send[e];
    rq.done = reinterpret_cast<std::atomic<uint64_t>*>(&e_done[e]);
    rq.seq = seq[e];
    store->submit(rq);
  }
}

void Model::Impl::engram_apply(int L, int R) {
  const int e = engram_index(L);
  const LayerW& w = lw[L];
  ops::wait_seq(&e_done[e], &in_d->e_wait[e], st);
  comm::allgather(ch, e_send[e], e_gath, engram_seg(R), st);
  ops::engram_pack(e_gath, e_off[e], R, e_xq, e_xs, st);
  const int eg = R > kDecodeRows ? ((wide_exact(R) & 16) ? kDecodeRows : 0) : R > dsk::kLowRows && (r16_exact() & 16) ? dsk::kLowRows : 0;
  if (eg && R > kDecodeRows && (wide_exact(R) & 64)) {  // exact wide: the decode GEMV's sums, one read of the weights
    const dsk::Fp8Seg es{w.e_wkv, w.e_skv, e_kv, kEngramN};
    dsk::gemv_fp8_rows(e_xq, e_xs, R, &es, 1, kEngramK, c8k, st);
  } else if (eg) {  // exact: the decode GEMV in groups
    for (int r0 = 0; r0 < R; r0 += eg)
      dsk::gemv_fp8(e_xq + (size_t)r0 * kEngramK, e_xs + (size_t)r0 * (kEngramK / 32), std::min(eg, R - r0),
                    w.e_wkv, w.e_skv, kEngramN, kEngramK, e_kv + (size_t)r0 * kEngramN, c8k, st);
  } else if (R > kDecodeRows) {  // wide64
    const dsk::Fp8Seg es{w.e_wkv, w.e_skv, e_kv, kEngramN};
    dsk::gemm_fp8_p(e_xq, e_xs, R, &es, 1, kEngramK, st);
  } else {
    dsk::gemv_fp8(e_xq, e_xs, R, w.e_wkv, w.e_skv, kEngramN, kEngramK, e_kv, c8k, st);
  }
  ops::engram_partial(x, e_kv, w.e_w, rank, R, e_part, st);
  comm::allgather(ch, e_part, e_pgath, (size_t)R * kEngramPartBytes, st);
  ops::engram_combine(x, e_pgath, R, x, st);
}

// ---- attention --------------------------------------------------------------------------------

// The index scores and top-k (layer 20: also the candidate pool) in one launch, from the indexer's
// wq_b output iqpre and head weights wproj (both made by attention()). Every rank scans everything: the
// dense scans with index_dense, the Reindex layers' (layer 20's pool) with index_dense_blocks.
// wide64: a step of more than kDecodeRows rows scans in groups of kDecodeRows rows, in row order (each row's
// selection is what it is in any call: attn.h).
void Model::Impl::indexer(int L, int R, int ctx) {
  const int ratio = ratio_of(L), slot = idx_slot(L);
  const attn::IndexKeys ik = step_keys(kv_slot(kv_source(L)));
  const attn::IndexSel top{kIdxTopk, topk[slot], nullptr, kIdxTopk};
  const bool idx_pdl = (R <= kDecodeRows);
  const attn::TreeMeta* const tm = (ddtree::enabled() && R <= kDecodeRows) ? &in_d->tree : nullptr;
  if (reindex(L)) {
    attn::index_dense_blocks(U(iqpre), wproj, pos_d, rope_yarn, R, ratio, ik, pool, kPoolBlocks,
                             keys, kstride, top, dense_scratch, idx_pdl, st, -1, tm);
    return;
  }
  const attn::IndexSel ps = L == 20 ? attn::IndexSel{kPoolBlocks, pool, nullptr, kPoolBlocks}
                                    : attn::IndexSel{};
  attn::index_dense(U(iqpre), wproj, pos_d, rope_yarn, R, ratio, ik, ctx / ratio, keys, kstride, bkeys, kstride / 8, top, ps,
                    dense_scratch, idx_pdl, st, -1, tm);
}

// A sublayer's mixes, sinkhorn(hc_fn . stream), are needed only by its own hc_post (post, comb) and
// the next sublayer's collapse (pre), both in the all-reduce ending it: each rank projects its copy of
// the stream (columns [5120 rank, +5120)) on the side stream, and the partial sums are summed across
// the ranks there too, off the critical path: riding the attention's all-gather (ops::mix_ranks then
// makes the mixes), or by a small collective of their own during the FFN (ops::mix_allreduce: the FFN
// has no collective before its all-reduce).
void Model::Impl::project(const bf16* stream, int L, int h, int R) {
  fork(sa);
  attn::hc_project(U(stream), R, lw[L].hc_fn[h], kDim * rank, kDim * (rank + 1), hc_chunks, false, sa);
}

// On entry yraw holds hc_pre(x, pre_mix) before attn_norm (the previous FFN's allreduce_hc made it).
// The attention's mix partials ride its all-gather instead (allgather_attn_mix), which comes early enough
// for the mixes to be worked out on the side stream (ops::mix_ranks) before its all-reduce needs them.
void Model::Impl::attention(int L, int R, int ctx, bool dumps, bool sub_in, Sink* sink, int pos0) {
  const LayerW& w = lw[L];
  project(x, L, 0, R);
  // attn_norm + wq_a + wkv of this rank in one launch (CTA 0 also writes the normed input y);
  // the compressor's slice, then all into the full rows by one fused all-gather
  const int ncomp = kv_src(L) ? (ratio_of(L) > 1 ? 2 : 1) : 0;
  bf16* pqa = reinterpret_cast<bf16*>(pack);
  bf16* pkv = pqa + (size_t)R * kQaPart;
  float* pck = reinterpret_cast<float*>(pkv + (size_t)R * kKvPart);
  float* pcs = pck + (size_t)R * kCompPart;
  const dsk::Fp8Seg seg[2] = {{w.wqa, w.sqa, pqa, kQaPart}, {w.wkv, w.skv, pkv, kKvPart}};
  const bool wide = R > kDecodeRows;  // wide64 (docs/wide64.md): the prefill GEMMs
  const int wx = wide ? wide_exact(R) : 0;
  const int lx = R > dsk::kLowRows && !wide ? r16_exact() : 0;
  // y (BF16 normed attention input) is only read by dumps, compressor (ncomp), or indexer (idx_src).
  // Skipping the dead BF16 store on the other 32/40 layers is 0-bit identical and saves L2/DRAM traffic.
  bf16* const ay = (dumps || ncomp || idx_src(L)) ? y : nullptr;
  if (lx & 1) {  // exact: the fused kernels of a step of at most 8 rows, in two groups
    for (int r0 = 0; r0 < R; r0 += dsk::kLowRows) {
      const dsk::Fp8Seg g[2] = {{w.wqa, w.sqa, pqa + (size_t)r0 * kQaPart, kQaPart}, {w.wkv, w.skv, pkv + (size_t)r0 * kKvPart, kKvPart}};
      dsk::gemv_fp8_norm(yraw + (size_t)r0 * kDim, w.attn_norm, kNormEps, std::min<int>(dsk::kLowRows, R - r0), g, 2, kDim, c8k, st,
                         ay ? ay + (size_t)r0 * kDim : nullptr);
    }
  } else if ((wx & 65) == 65) {  // exact wide: the 16-row GEMV's sums, one read of the weights
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, ay, yq, ys, st, norm_nt(c8k, R));
    dsk::gemv_fp8_rows(yq, ys, R, seg, 2, kDim, c8k, st);
  } else if (wx & 1) {  // exact: the 16-row GEMV in groups
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, ay, yq, ys, st, norm_nt(c8k, R));
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const dsk::Fp8Seg g[2] = {{w.wqa, w.sqa, pqa + (size_t)r0 * kQaPart, kQaPart}, {w.wkv, w.skv, pkv + (size_t)r0 * kKvPart, kKvPart}};
      dsk::gemv_fp8_multi(yq + (size_t)r0 * kDim, ys + (size_t)r0 * (kDim / 32), std::min(kDecodeRows, R - r0), g, 2, kDim, c8k, st);
    }
  } else if (wide) {
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, ay, yq, ys, st, norm_nt(c8k, R));
    dsk::gemm_fp8_p(yq, ys, R, seg, 2, kDim, st);
  } else if (R > dsk::kLowRows && unfused16()) {  // night: 9..16 rows: norm once, then the plain r16 GEMV (same bits)
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, ay, yq, ys, st, norm_nt(c8k, R));
    dsk::gemv_fp8_multi(yq, ys, R, seg, 2, kDim, c8k, st);  // c8k: the fused call's split-K, same bits
  } else {
    dsk::gemv_fp8_norm(yraw, w.attn_norm, kNormEps, R, seg, 2, kDim, c8k, st, ay);
  }
  if (dumps) dump(sink, L, "attn_in", pos0, R, y, kDim * 2);
  if (ncomp) {  // this rank's 128 rows of the compressor's wkv (and wgate)
    if (wide && !(wx & 16)) {
      dsk::gemm_bf16_rows_p(y, R, kDim, U(w.c_wkv), ncomp == 2 ? U(w.c_wgate) : nullptr, kCompPart,
                            ncomp * kCompPart, pck, ncomp == 2 ? pcs : nullptr, ratio_of(L) == 1, st);
    } else {
      const attn::CompressorWeights cw{ratio_of(L), U(w.c_wkv), U(w.c_wgate), nullptr, nullptr, nullptr};
      for (int r0 = 0; r0 < R; r0 += kDecodeRows)  // attn's rows per call (wide64: groups)
        attn::compressor_project_rows(U(y) + (size_t)r0 * kDim, cw, 0, kCompPart, pck + (size_t)r0 * kCompPart,
                                      pcs + (size_t)r0 * kCompPart, std::min(kDecodeRows, R - r0), true, st);
    }
  }
  if (idx_src(L)) {  // the indexer's head weights need only y
    fork(sb);
    attn::gemv_bf16(U(y), R, kDim, U(w.ix_wproj), nullptr, kIdxHeads, kIdxHeads, wproj, nullptr, true, sb);
  }
  l2pf(2, L, R);
  join(sa);  // the mix partials
  ops::allgather_attn_mix(ch, pack, R, ncomp, hc_chunks, attn::hc_chunks(0, kDim), qa, kvx, ckvf, cscf, amix, st);
  fork(sa);
  ops::mix_ranks(amix, R, w.hc_scale[0], w.hc_base[0], a_pre, a_post, a_comb, sa);
  // window KV and compressed KV on the side; q_norm + wq_b (+ the indexer's wq_b) in one launch
  const float2* tab = L < 2 ? rope_plain : rope_yarn;
  const attn::Window win = step_win(L);
  const attn::TreeMeta* const tm = (ddtree::enabled() && R <= kDecodeRows) ? &in_d->tree : nullptr;
  fork(sb);
  attn::kv_write(U(kvx), U(w.kv_norm), pos_d, tab, win, nullptr, R, sb, R > kDecodeRows ? &in_d->rows : nullptr, tm);
  if (ncomp) {
    const int k = kv_slot(L);
    const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
    // the carry keeps a call's last 16 rows: wide64 steps emit in groups of kDecodeRows rows, in row order (a
    // session split between two groups is two calls, as two steps)
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      attn::CompressorCarry ca = step_carry(k);
      attn::Compressed cc = step_ckv(k);
      attn::IndexKeys ck = step_keys(k);
      if (ca.slot) ca.slot += r0;
      if (cc.slot) cc.slot += r0;
      if (ck.slot) ck.slot += r0;
      attn::compressor_emit(ckvf + (size_t)r0 * kHead, cscf + (size_t)r0 * kHead, pos_d + r0, std::min(kDecodeRows, R - r0),
                            cw, ca, rope_yarn, cc, ck, nullptr, 0, sb, R > kDecodeRows ? &in_d->rows : nullptr, r0, tm);
    }
    if (mh_on && ncomp == 2 && R > kDecodeRows) spec_copy_save(k, R, sb);  // copy drafts (spec.h): for the carries
  }
  const uint8_t* const sk_ix = (idx_src(L) && (attn_elide() & 32)) ? skip_ix_ptr(ratio_of(L)) : nullptr;
  const dsk::Fp8Seg qseg[2] = {{w.wqb, w.sqb, q, kQ}, {w.ix_wqb, w.ix_sqb, iqpre, kIdxQ}};
  if (lx & 1) {
    for (int r0 = 0; r0 < R; r0 += dsk::kLowRows) {
      const dsk::Fp8Seg g[2] = {{w.wqb, w.sqb, q + (size_t)r0 * kQ, kQ}, {w.ix_wqb, w.ix_sqb, iqpre + (size_t)r0 * kIdxQ, kIdxQ}};
      dsk::gemv_fp8_norm(qa + (size_t)r0 * kQLora, w.q_norm, kNormEps, std::min<int>(dsk::kLowRows, R - r0), g, idx_src(L) ? 2 : 1,
                         kQLora, c8k, st, nullptr, nullptr, nullptr, sk_ix);
    }
  } else if ((wx & 97) == 65) {  // exact wide (bit 32 = skip wq_b on R > 32 where prefill TC GEMM wins)
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));
    dsk::GemvCfg cw = c8k;
    if ((target_mt2() & 128) && R > kDecodeRows && R <= 2 * kDecodeRows) cw.mt = 2;
    dsk::gemv_fp8_rows(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, cw, st, sk_ix);
  } else if ((wx & 33) == 1) {
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const dsk::Fp8Seg g[2] = {{w.wqb, w.sqb, q + (size_t)r0 * kQ, kQ}, {w.ix_wqb, w.ix_sqb, iqpre + (size_t)r0 * kIdxQ, kIdxQ}};
      dsk::gemv_fp8_multi(oq + (size_t)r0 * kQLora, os + (size_t)r0 * (kQLora / 32), std::min(kDecodeRows, R - r0), g,
                          idx_src(L) ? 2 : 1, kQLora, c8k, st, sk_ix);
    }
  } else if (wide) {
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));
    dsk::gemm_fp8_p(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, st);
  } else if (R > dsk::kLowRows && unfused16()) {  // night: wq_b's input normed once (oq/os are free until wo_a)
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));  // o: scratch for the bf16 copy
    if ((target_mt2() & 32) && R > dsk::kLowRows && R <= kDecodeRows)
      dsk::gemv_fp8_r16_mt2(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, c8k, st, sk_ix);
    else
      dsk::gemv_fp8_multi(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, c8k, st, sk_ix);
  } else {
    dsk::GemvCfg cq = c8k;
    // Stage 3A safeguard: cq.mt stays 1 (preserving k_gemv_fp8_norm_p) unless DSGB10_TARGET_MT2 bit 2 is explicitly set.
    if ((target_mt2() & 2) && R >= 2 && R <= dsk::kLowRows) cq.mt = 2;
    dsk::gemv_fp8_norm(qa, w.q_norm, kNormEps, R, qseg, idx_src(L) ? 2 : 1, kQLora, cq, st, nullptr, nullptr, nullptr,
                       sk_ix);
  }
  l2pf(3, L, R);
  join(sb);
  if (idx_src(L)) {
    indexer(L, R, ctx);
    if (dumps) dump(sink, L, "index_topk", pos0, R, topk[idx_slot(L)], kIdxTopk * 4);
    if (dumps && L == 20) dump(sink, L, "pool", pos0, R, pool, kPoolBlocks * 4);
  }
  // sparse attention over the window and the selected compressed entries
  const int kmax = L < 2 ? 0 : kIdxTopk;
  const int* tk = L < 2 ? nullptr : topk[idx_slot(index_source(L))];
  const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : step_ckv(kv_slot(kv_source(L)));
  static const int attn_splits_auto = getenv("DSGB10_ATTN_SPLITS_AUTO") ? atoi(getenv("DSGB10_ATTN_SPLITS_AUTO")) : 0;
  static const int wide_sp = getenv("DSGB10_WIDE_ATTN_SPLITS") ? atoi(getenv("DSGB10_WIDE_ATTN_SPLITS")) : 0;
  static const bool wide_woa_fp8 = getenv("DSGB10_WIDE_WOA_FP8") && atoi(getenv("DSGB10_WIDE_WOA_FP8")) != 0;
  int attn_splits = 2 + kmax / 64;
  if (R > kDecodeRows && wide_sp > 0)
    attn_splits = 1;  // 8-warp attn_wide_kernel (splits=1), eliminates attn_combine
  else if (attn_splits_auto > 0 && kmax > 0 && R <= kDecodeRows)
    attn_splits = R <= 2 ? attn_splits : (R <= 4 ? std::min(attn_splits, 5) : (R <= 8 ? std::min(attn_splits, 3) : std::min(attn_splits, 2)));
  const bool fuse_o8 = wide && !(wx & 2) && wide_woa_fp8;
  attn::sparse_attn(U(q), pos_d, attn::WinBounds{}, R, tab, win, ckv, tk, kmax, w.sink,
                    fuse_o8 ? nullptr : U(o), attn_splits, attn::AttnScratch{po, pml, kMaxSplits}, st, true,
                    fuse_o8 ? o8q : nullptr, fuse_o8 ? o8s : nullptr, ratio_of(L), attn_elide(), tm);
  // output projections; wo_b is row-parallel: partial sums, all-reduced in fp32 in rank order, then
  // hc_post into mid and the FFN's collapse (by attn_pre) in the same kernel
  if ((wx & 66) == 66) {  // exact wide: wo_a and wo_b with the 16-row kernels' sums, one read of the weights
    dsk::gemv_woa_rows(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, cwoa, st, oq, os);
    const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};
    dsk::GemvCfg cb = c8;
    cb.mt = wide_mt();
    dsk::gemv_fp8_rows(oq, os, R, &bseg, 1, kOPart, cb, st);
  } else if ((wx | lx) & 2) {  // exact: wo_a and wo_b as the 16-row (wide) or 8-row (9..16 rows) step runs them, in groups
    const size_t ostride = (size_t)(kOPart / kOGroupRows) * kWoaK;
    const int kDecodeRows = wide ? model::kDecodeRows : dsk::kLowRows;  // the group
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const int m = std::min(kDecodeRows, R - r0);
      dsk::gemv_woa(o + r0 * ostride, m, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, cwoa, false, st,
                    oq + (size_t)r0 * kOPart, os + (size_t)r0 * (kOPart / 32));
    }
    for (int r0 = 0; r0 < R; r0 += kDecodeRows)
      dsk::gemv_fp8(oq + (size_t)r0 * kOPart, os + (size_t)r0 * (kOPart / 32), std::min(kDecodeRows, R - r0), w.wob, w.sob,
                    kDim, kOPart, part + (size_t)r0 * kDim, c8, st);
  } else if (wide) {
    if (fuse_o8)
      dsk::gemm_woa_fp8_p(o8q, o8s, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, oq, os, st);
    else
      dsk::gemm_woa_p(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, oq, os, st);
    const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};
    dsk::gemm_fp8_p(oq, os, R, &bseg, 1, kOPart, st);
  } else {
    dsk::gemv_woa(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, cwoa, false, st, oq, os);
    if ((target_mt2() & 64) && R > dsk::kLowRows && R <= kDecodeRows) {
      const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};
      dsk::gemv_fp8_r16_mt2(oq, os, R, &bseg, 1, kOPart, c8, st);
    } else {
      dsk::GemvCfg cb = c8;
      if ((target_mt2() & 1) && R >= 1 && R <= dsk::kLowRows) cb.mt = 2;
      dsk::gemv_fp8(oq, os, R, w.wob, w.sob, kDim, kOPart, part, cb, st);
    }
  }
  join(sa);
  lr1214::add(w.wob,oq,os,R,kOPart,part,false,st);
  // Site A, as in the reference non-pipelined writer. Project rank partials before summation.
  if (glp_active && glp.has_layer(L)) glp_project_1copy(part, R, glp.dir(L), glp.alpha, in_d, st);
  if (wide_ar() && R >= ar_bulk_min(1)) {  // bulk all-reduce (+ fused hc when WIDE_AR>=3; same bits)
    l2pf(4, L, R, bulk_n_colls(ch.cap, (size_t)R * kDim * 2, false));
    if (wide_ar3()) {
      ops::allreduce_bulk_hc(ch, part, false, R, x, a_post, a_comb, a_pre, mid, yraw, dumps ? sub : nullptr, st);
    } else {
      comm::allreduce_bulk_bf16(ch, part, sub, (size_t)R * kDim, st);
      attn::hc_post_pre(U(sub), U(x), a_post, a_comb, a_pre, R, U(mid), U(yraw), st);
    }
  } else {
    l2pf(4, L, R, 1);
    ops::allreduce_hc(ch, part, false, R, x, a_post, a_comb, a_pre, mid, yraw, dumps ? sub : nullptr, st);
  }
  if (dumps) {
    dump(sink, L, "attn_out", pos0, R, sub, kDim * 2);
    dump(sink, L, "mid", pos0, R, mid, kHcDim * 2);
    dump(sink, L, "hc_attn_pre", pos0, R, a_pre, kHc * 4);
    dump(sink, L, "hc_attn_post", pos0, R, a_post, kHc * 4);
    dump(sink, L, "hc_attn_comb", pos0, R, a_comb, kHc * kHc * 4);
  }
  if (sub_in) {  // the golden FFN input stream, collapsed again
    inject(sink, L, "mid", pos0, R, mid, kHcDim * 2);
    attn::hc_pre(U(mid), a_pre, R, nullptr, U(yraw), nullptr, st);
  }
}

// Options::l2pf (kernels/l2pf.cu): while the window's collective (1, 2, 4) or the attention (3) leaves DRAM idle, a
// paced prefetch into L2 of the weights layer L's step reads next, on sc. It writes nothing the model reads.
void Model::Impl::l2pf(int win, int L, int R, int n_colls) {
  if (!sc || L >= opt.n_layers) return;
  const LayerW& w = lw[L];
  auto s8 = [](int N, int K) { return (size_t)((N + 31) / 32) * (K / 32); };  // an f8 tensor's scales
  const size_t ix = idx_src(L) ? (size_t)kIdxQ * kQLora : 0;
  const dsk::L2pfTarget t[dsk::kL2pfTargets] = {
      {{w.wqa, w.sqa, w.wkv, w.skv},
       {(size_t)kQaPart * kDim, s8(kQaPart, kDim), (size_t)kKvPart * kDim, s8(kKvPart, kDim)}},
      {{w.wqb, w.sqb, w.ix_wqb, w.ix_sqb}, {(size_t)kQ * kQLora, s8(kQ, kQLora), ix, ix ? s8(kIdxQ, kQLora) : 0}},
      {{w.woa, w.soa}, {(size_t)kOPart * kWoaK, s8(kOPart, kWoaK)}},
      {{w.wob, w.sob}, {(size_t)kDim * kOPart, s8(kDim, kOPart)}},
      {{w.gate}, {(size_t)kExperts * kDim * 2}},
      // the shared expert (FP8, this rank's 576 intermediate columns); only a DSGB10_L2PF plan uses them
      {{w.moe.sh_w1, w.moe.sh_s1, w.moe.sh_w3, w.moe.sh_s3},
       {(size_t)kInterPart * kDim, s8(kInterPart, kDim), (size_t)kInterPart * kDim, s8(kInterPart, kDim)}},
      {{w.moe.sh_w2, w.moe.sh_s2}, {(size_t)kDim * kInterPart, s8(kDim, kInterPart)}}};
  fork(sc);
  const bool coll = win != 3;  // the attention's window has no collective to stop it
  const uint8_t* const sk_ix = (idx_src(L) && (attn_elide() & 64)) ? skip_ix_ptr(ratio_of(L)) : nullptr;
  dsk::l2pf_window(t, L, win, R, coll ? ch.ready : nullptr, coll ? ch.seq : nullptr, l2s, sc, n_colls, sk_ix);
}

// ---- FFN ----------------------------------------------------------------------------------------

// On entry yraw holds hc_pre(mid, attn_pre) before ffn_norm.
void Model::Impl::ffn(int L, int R, bool dumps, Sink* sink, int pos0) {
  const LayerW& w = lw[L];
  float* next_pm = pm[(L + 1) & 1];
  static const bool fuse_mix_ar = getenv("DSGB10_FUSE_MIX_AR") && atoi(getenv("DSGB10_FUSE_MIX_AR")) != 0;
  const bool use_fuse_rs = (ar_fuse_rs() & 2) != 0 && wide_ar2() && R > kDecodeRows && R <= kMaxRows &&
                           (size_t)R * kDim * 4 <= (size_t)(ch.cap & ~127u);
  const bool use_bulk_ar = wide_ar() && R >= ar_bulk_min(0);
  const bool use_fuse_mix =
      fuse_mix_ar && !use_fuse_rs && !use_bulk_ar && ((size_t)R * kDim * 4 + (size_t)R * ops::kMixStride * 4 <= ch.cap);
  project(mid, L, 1, R);
  if (!use_fuse_mix)
    ops::mix_allreduce(ch, hc_chunks, attn::hc_chunks(0, kDim), R, w.hc_scale[1], w.hc_base[1], next_pm, f_post, f_comb,
                       sa);
  if (dumps) {
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, nullptr, nullptr, st);
    dump(sink, L, "ffn_in", pos0, R, y, kDim * 2);
  }
  // ffn_norm + the router's 384 logits in one launch (CTA 0 also quantises the normed input for the
  // experts); the MoE runs the top-6 selection itself
  const bool wide = R > kDecodeRows;
  const int wx = wide ? wide_exact(R) : 0;
  const int* osess = oea_solo() ? nullptr : in_d->sess;  // exact: no re-routing of one session's rows
  const int lx = R > dsk::kLowRows && !wide ? r16_exact() : 0;
  // the wide step's shared expert beside the gate and the router (side stream sb), whenever the wide
  // MoE (moe_prefill) runs; not with DSGB10_WIDE_EXACT's decode MoE (bit 8), which computes the shared expert itself
  const bool wsh = wide && !(wx & 8) && wide_sh();
  auto shared_side = [&] {
    fork(sb);
    dsk::MoePCfg sh;
    sh.phases = 2;
    dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, sb, sh);
  };
  if (lx & 4) {  // exact: the fused gate of a step of at most 8 rows, in two groups
    for (int r0 = 0; r0 < R; r0 += dsk::kLowRows)
      dsk::gemv_bf16_norm(yraw + (size_t)r0 * kDim, w.ffn_norm, kNormEps, std::min<int>(dsk::kLowRows, R - r0), w.gate, kExperts, kDim,
                          gl + (size_t)r0 * kExperts, nullptr, cgate, st, yq + (size_t)r0 * kDim, ys + (size_t)r0 * (kDim / 32));
  } else if (wx & 4) {  // exact: the gate's 16-row GEMV in groups
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
    if (wsh) shared_side();
    if (wx & 64) {  // exact wide: one read of the gate
      dsk::gemv_bf16_rows(y, R, w.gate, kExperts, kDim, gl, cgate, st);
    } else {
      for (int r0 = 0; r0 < R; r0 += kDecodeRows)
        dsk::gemv_bf16(y + (size_t)r0 * kDim, std::min(kDecodeRows, R - r0), w.gate, kExperts, kDim, gl + (size_t)r0 * kExperts,
                       nullptr, cgate, false, st);
    }
  } else if (wide) {  // wide64: the gate as a GEMM, then router_topk and the grouped prefill MoE (one read of the union)
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
    if (wsh) shared_side();
    dsk::gemm_bf16_p(y, R, w.gate, kExperts, kDim, gl, st);
  } else if (R > dsk::kLowRows && unfused16()) {  // night: the gate on the normed rows (y is free after the attention)
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
    dsk::gemv_bf16(y, R, w.gate, kExperts, kDim, gl, nullptr, cgate, false, st);
  } else {
    dsk::gemv_bf16_norm(yraw, w.ffn_norm, kNormEps, R, w.gate, kExperts, kDim, gl, nullptr, cgate, st, yq, ys);
  }
  static const bool has_oea = getenv("DSGB10_OEA") && *getenv("DSGB10_OEA");
  const bool use_ext_route = !wide && !((wx | lx) & 8) && !((wx & 72) == 72) && !has_oea && !route_shift &&
                             R >= ext_route_lo && R <= ext_route_hi;
  if (!wide && !use_ext_route && gate_sep == 1 && R >= gate_sep_lo && R <= gate_sep_hi)
    k_gate_sep<<<R, 128, 0, st>>>(gl, nullptr);  // WOA
  if (route_shift) route_rotate<<<R, 128, 0, st>>>(gl, route_shift, route_group);  // bench only
  if ((wx & 72) == 72) {  // exact wide: the decode MoE's sums over the whole step's union, every expert read once
    static const std::pair<int, int> oea = [] {  // the wide step's re-routing (lossy), as the plain wide body below
      int k0 = 0, kp = 0, mr = 0;
      if (const char* e = getenv("DSGB10_WIDE_OEA")) std::sscanf(e, "%d,%d", &k0, &kp);
      else if (const char* e2 = getenv("DSGB10_OEA")) std::sscanf(e2, "%d,%d,%d", &k0, &kp, &mr);
      return std::make_pair(k0, kp);
    }();
    if (oea.first > 0)
      dsk::router_topk_oea(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, oea.first, oea.second, st, osess,
                           &in_d->rows);
    else
      dsk::router_topk(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, st);
    dsk::moe_rows(yq, ys, R, ridx, rwts, w.moe, moe_pws, ymoe, st, wide_gq());
  } else if ((wx | lx) & 8) {  // exact: the decode MoE (its own top-6) in groups of 16 (wide) or 8 rows: each group reads its experts
    const int kDecodeRows = wide ? model::kDecodeRows : dsk::kLowRows;  // the group
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const int m = std::min(kDecodeRows, R - r0);
      dsk::MoeCfg mc{};
      mc.down = m == 1 ? 2 : 4;
      dsk::moe_routed(yq + (size_t)r0 * kDim, ys + (size_t)r0 * (kDim / 32), m, gl + (size_t)r0 * kExperts, w.gate_bias, kExperts,
                      kRouteScale, w.moe, moe_ws, ymoe + (size_t)r0 * kDim, mc, st, ridx + (size_t)r0 * kTopK,
                      rwts + (size_t)r0 * kTopK, osess, &in_d->rows, r0);
    }
  } else if (wide) {
    // wide64: DSGB10_WIDE_OEA=K0,KP (default: DSGB10_OEA's K0,KP when that is set) re-routes the wide step's rows
    // toward the batch's core experts (lossy, as DSGB10_OEA in moe_routed)
    static const std::pair<int, int> oea = [] {
      int k0 = 0, kp = 0, mr = 0;
      if (const char* e = getenv("DSGB10_WIDE_OEA")) std::sscanf(e, "%d,%d", &k0, &kp);
      else if (const char* e2 = getenv("DSGB10_OEA")) std::sscanf(e2, "%d,%d,%d", &k0, &kp, &mr);
      return std::make_pair(k0, kp);
    }();
    if (oea.first > 0)
      dsk::router_topk_oea(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, oea.first, oea.second, st, osess,
                           &in_d->rows);
    else
      dsk::router_topk(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, st);
    if (wide_sh()) {  // bucketing + routed up, the shared expert's join, then down (+ combine)
      dsk::MoePCfg mc;
      mc.decode_wide = (R <= kMaxRows);
      mc.phases = 1 | 4;
      dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
      join(sb);
      mc.phases = 8 | 16;
      dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
    } else {
      dsk::MoePCfg mc;
      mc.decode_wide = (R <= kMaxRows);
      dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
    }
  } else {
    static const bool use_compact = !getenv("DSGB10_MOE_COMPACT") || atoi(getenv("DSGB10_MOE_COMPACT")) != 0;
    static const int down16_env = getenv("DSGB10_DOWN16") ? atoi(getenv("DSGB10_DOWN16")) : 2;
    dsk::MoeCfg mc{};
    mc.down = R == 1 ? 2 : 4;
    mc.down16 = down16_env;
    if (use_ext_route) {
      mc.compact = use_compact;
      dsk::router_topk(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, st);
      dsk::moe(yq, ys, R, ridx, rwts, w.moe, moe_ws, ymoe, mc, st);
    } else {
      dsk::moe_routed(yq, ys, R, gl, w.gate_bias, kExperts, kRouteScale, w.moe, moe_ws, ymoe, mc, st, ridx, rwts, osess,
                      &in_d->rows);
    }
  }
  if (route_ring) k_route_copy<<<1, 128, 0, st>>>(ridx, in_d, L, route_ring);
  if (tetris_on) {
    if (const int tidx = tetris::tap_index(L); tidx >= 0) {
      tetris::k_tetris_tap<<<1, 64, 0, st>>>(ridx, R, tidx, tetris_masks->masks, &tetris_masks->valid_taps,
                                             R > kDecodeRows ? &in_d->rows : nullptr);
      CUDA_CHECK(cudaGetLastError());
    }
  }
  join(sa);  // the mixes (or hc_project chunks when use_fuse_mix)
  // the experts' partial sums all-reduced, hc_post into the next block's input, and its collapse
  if (use_fuse_rs) {
    l2pf(1, L + 1, R, 2);
    ops::allreduce_hc_rs(ch, ymoe, R, mid, f_post, f_comb, next_pm, x, yraw, dumps ? sub : nullptr, st);
  } else if (use_bulk_ar) {  // bulk all-reduce (+ fused hc when WIDE_AR>=3; same bits)
    l2pf(1, L + 1, R, bulk_n_colls(ch.cap, (size_t)R * kDim * 4, true));
    if (wide_ar3()) {
      ops::allreduce_bulk_hc(ch, ymoe, true, R, mid, f_post, f_comb, next_pm, x, yraw, dumps ? sub : nullptr, st);
    } else {
      if (wide_ar2()) {
        comm::allreduce_bulk_f32_bf16(ch, ymoe, sub, (size_t)R * kDim, st);
      } else {
        comm::allreduce_bulk_f32(ch, ymoe, ymoe, (size_t)R * kDim, st);
        ops::f32_to_bf16(ymoe, sub, R * kDim, st);
      }
      attn::hc_post_pre(U(sub), U(mid), f_post, f_comb, next_pm, R, U(x), U(yraw), st);
    }
  } else if (use_fuse_mix) {
    l2pf(1, L + 1, R, 1);
    ops::allreduce_hc_mix(ch, ymoe, true, R, hc_chunks, attn::hc_chunks(0, kDim), w.hc_scale[1], w.hc_base[1], mid,
                          next_pm, f_post, f_comb, x, yraw, dumps ? sub : nullptr, st);
  } else {
    l2pf(1, L + 1, R, 1);
    ops::allreduce_hc(ch, ymoe, true, R, mid, f_post, f_comb, next_pm, x, yraw, dumps ? sub : nullptr, st);
  }
  if (dumps) {
    dump(sink, L, "ffn_out", pos0, R, sub, kDim * 2);
    dump(sink, L, "route_idx", pos0, R, ridx, kTopK * 4);
    dump(sink, L, "route_w", pos0, R, rwts, kTopK * 4);
    dump(sink, L, "hc_ffn_pre", pos0, R, next_pm, kHc * 4);
    dump(sink, L, "hc_ffn_post", pos0, R, f_post, kHc * 4);
    dump(sink, L, "hc_ffn_comb", pos0, R, f_comb, kHc * kHc * 4);
    dump(sink, L, "out", pos0, R, x, kHcDim * 2);
    dump(sink, L, "pre_mix", pos0, R, next_pm, kHc * 4);
  }
}

// ---- the step -----------------------------------------------------------------------------------

bool Model::load_lora(const std::string& path, std::string* err) {
  return lr1214::load(path,err);
}

void Model::Impl::select_glp(ops::StepIn& in, const Sampling* sp, int n) {
  static_assert(ops::kMaxSess <= 32);
  in.glp_mask = 0;
  for (int k = 0; k < n; ++k)
    if (sp[k].flags & kSampGlp) in.glp_mask |= 1u << k;
  glp_active = false;
  if (glp_active && !glp.loaded) die("GLP requested but not armed");
}

ops::StepIn& Model::Impl::next_in(uint64_t n, int R, int pos0, const int32_t* tokens, const Sampling& sp) {
  if (R > kMaxSessRows)
    die("model: a step of %d rows of one session (at most %d: config.h kMaxSessRows; more rows need a batch of "
        "several sessions)", R, kMaxSessRows);
  ops::StepIn& in = in_h[n % ops::kInSlots];
  for (int r = 0; r < kMaxRows; ++r) {
    in.tokens[r] = r < R ? tokens[r] : 0;
    const int d = R - 1 - std::min(r, R - 1);  // rows after this one (bench: set_pos_stride)
    in.pos[r] = pos0 + R - 1 - d / pos_group * pos_stride - d % pos_group;
    in.slot[r] = cur_unit;
    in.sess[r] = 0;
  }
  select_glp(in, &sp, 1);
  for (ops::StepSamp& s : in.samp) s = samp_of(sp);
  in.rows = R;
  in.nsess = 1;
  in.step = (uint32_t)n;
  in.sbatch = 0;
  in.tree = {};
  out_h[n % ops::kOutSlots].was_tree = 0;
  out_h[n % ops::kOutSlots].tree_on = 0;
  return in;
}

uint64_t Model::Impl::launch(int R, int pos0, const int32_t* tokens, const Sampling& sp, uint32_t flags, Sink* sink) {
  if (!bound) die("model: step before bind");
  const int pos_last = pos0 + R - 1;
  if (R < 1 || R > kMaxRows || pos0 < 0 || pos_last >= slot_ctx_[cur_slot] ||
      pos_last - (R - 1) / pos_group * pos_stride - (R - 1) % pos_group < 0)
    die("model: bad step R=%d pos0=%d", R, pos0);
  if (opt.first_layer > 0 && !(flags & kFlagInject) && (flags & (kFlagDump | kFlagLogits)))
    die("model: starting at layer %d needs golden injection", opt.first_layer);
  bool device_tokens = false;
  for (int r = 0; r < R; ++r) device_tokens |= tokens[r] < 0;
  if (device_tokens && (flags & ~kFlagProfile)) die("model: golden checks need the step's tokens");
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);  // its StepIn slot has been read
  ops::StepIn& in = next_in(n, R, pos0, tokens, sp);
  if (store) {
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    if (device_tokens) {
      if (late.on) die("model: two steps wait for their tokens");
      late.on = true, late.any = false, late.batch = false;
      late.pos0 = pos0, late.R = R, late.seq[0] = seq[0], late.seq[1] = seq[1];
    } else {
      if (late.on) die("model: a step waits for its tokens");
      if (n) wait_done(n - 1);  // the previous step has read the Engram buffers
      if ((int)hist.size() < pos0) die("model: history ends at %zu, step at %d", hist.size(), pos0);
      for (int r = 0; r < R; ++r) put_hist_tok(hist, pos0 + r, tokens[r]);
      engram_prepare(pos0, R, seq);
    }
  }
  return run_step(n, R, scan_ctx(pos_last), flags, sink, pos0);
}

uint64_t Model::Impl::launch_batch(const Batch& b) {
  if (!bound) die("model: step before bind");
  const int R = b.R;
  if (R < 1 || R > kMaxRows || b.nsess < 1 || b.nsess > ops::kMaxSess || b.sess[0] != 0 || b.sess[R - 1] != b.nsess - 1)
    die("model: a batch step of %d rows, %d sessions", R, b.nsess);
  if (opt.first_layer > 0 && !(b.flags & kFlagInject) && (b.flags & (kFlagDump | kFlagLogits)))
    die("model: starting at layer %d needs golden injection", opt.first_layer);
  bool device_tokens = false;
  int pos_last = 0;
  for (int r = 0; r < R; ++r) {
    const bool same = r > 0 && b.sess[r] == b.sess[r - 1];  // the session of the row before
    bool ok = b.slot[r] >= 0 && b.slot[r] < nslots && b.pos[r] >= 0 && b.pos[r] < slot_ctx_[b.slot[r]];
    if (r > 0 && !same) ok &= b.sess[r] == b.sess[r - 1] + 1;
    if (same) ok &= b.slot[r] == b.slot[r - 1] && b.pos[r] == b.pos[r - 1] + 1;
    int run = 1;  // the session's rows so far: at most kMaxSessRows (config.h: attn's race past it)
    while (run <= r && b.sess[r - run] == b.sess[r]) ++run;
    static const bool tf_sessrows = getenv("DSGB10_TF_SESSROWS") != nullptr;  // exact: batch-tf tests of long runs
    if (run > kMaxSessRows && !tf_sessrows && !b.prefill_wave)
      die("model: a batch step with %d rows of one session (at most %d: config.h kMaxSessRows)", run, kMaxSessRows);
    for (int q = 0; q < r; ++q) ok &= b.sess[q] == b.sess[r] || b.slot[q] != b.slot[r];  // a slot each
    if (!ok) die("model: batch row %d: position %d, slot %d, session %d", r, b.pos[r], b.slot[r], b.sess[r]);
    device_tokens |= b.tokens[r] < 0;
    pos_last = std::max(pos_last, b.pos[r]);
  }
  if (device_tokens && (b.flags & ~kFlagProfile)) die("model: golden checks need the batch step's tokens");
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);  // its StepIn slot has been read
  ops::StepIn& in = in_h[n % ops::kInSlots];
  for (int r = 0; r < kMaxRows; ++r) {  // the entries past R repeat the last row's
    const int q = std::min(r, R - 1);
    in.tokens[r] = r < R ? b.tokens[r] : 0;
    in.pos[r] = b.pos[q], in.slot[r] = unit_of[b.slot[q]], in.sess[r] = b.sess[q];
  }
  select_glp(in, b.sp, b.nsess);
  for (int k = 0; k < ops::kMaxSess; ++k) in.samp[k] = samp_of(b.sp[std::min(k, b.nsess - 1)]);
  in.rows = R;
  in.nsess = b.nsess;
  in.step = (uint32_t)n;
  in.sbatch = 0;
  in.tree = {};
  out_h[n % ops::kOutSlots].was_tree = 0;
  out_h[n % ops::kOutSlots].tree_on = 0;
  if (store) {
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    if (late.on) die("model: a step waits for its tokens");
    if (device_tokens) {
      late.on = true, late.any = false, late.batch = true;
      late.pos0 = b.pos[0], late.R = R, late.seq[0] = seq[0], late.seq[1] = seq[1];
      std::copy(b.pos, b.pos + kMaxRows, late.pos);
      std::copy(in.slot, in.slot + kMaxRows, late.slot);  // units
    } else {
      if (n) wait_done(n - 1);  // the previous step has read the Engram buffers
      engram_rows(R, b.tokens, b.pos, in.slot, seq);
    }
  }
  const bool prev_wave = pf_wave_eager;
  if (b.prefill_wave) pf_wave_eager = true;
  const uint64_t ret = run_step(n, R, scan_ctx(pos_last), b.flags, b.sink, b.pos[0]);
  pf_wave_eager = prev_wave;
  return ret;
}

uint64_t Model::Impl::run_step(uint64_t n, int R, int ctx, uint32_t flags, Sink* sink, int pos0) {
  // Golden checks run eagerly. Rank 0's dumps add no collectives, so the other ranks may still replay.
  uint32_t eager = (flags & (kFlagInject | kFlagInjectSub | kFlagLogits)) | (pf_wave_eager ? 1u : 0u);
  if (rank == 0 && sink) eager |= flags & kFlagDump;
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  if (opt.graphs && !eager && warm[R]) {
    CUDA_CHECK(cudaGraphLaunch(graph(R, ctx), st));
  } else {
    forward(R, ctx, flags, sink, pos0);
    warm[R] = true;  // the kernels' one-time setup (smem attributes) has run outside a capture
  }
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  n_steps = n + 1;
  return n;
}

void Model::Impl::engram_late(int pos0, int R, const int32_t* tokens) {
  if (!store) return;
  if (!late.on || late.batch || (!late.any && (late.pos0 != pos0 || late.R != R)))
    die("model: engram_late(%d, %d) for a step at %d, %d rows", pos0, R, late.on ? late.pos0 : -1, late.R);
  if (R < 1 || R > kMaxRows) die("model: engram_late(%d, %d)", pos0, R);
  if (n_steps >= 2) wait_done(n_steps - 2);  // the step before it has read the Engram buffers
  const bool use_tree = late.any && n_done > 0 && out_h[last_n % ops::kOutSlots].tree_on &&
                        out_h[last_n % ops::kOutSlots].next_pos0 == pos0 &&
                        out_h[last_n % ops::kOutSlots].next_rows == R;
  if (use_tree) {
    ddtree::hash_tree_positions(*emap, hist.data(), (int)hist.size(), pos0, R, tokens,
                                out_h[last_n % ops::kOutSlots].tree_parent, ids.data());
    put_hist_tok(hist, pos0, tokens[0]);
    engram_submit(R, late.seq);
  } else {
    for (int r = 0; r < R; ++r) put_hist_tok(hist, pos0 + r, tokens[r]);
    engram_prepare(pos0, R, late.seq);
  }
  late.on = false;
}

void Model::Impl::engram_late_batch(const int32_t* tokens) {
  if (!store) return;
  if (!late.on || !late.batch || late.any) die("model: engram_late_batch with no batch step waiting for its tokens");
  if (n_steps >= 2) wait_done(n_steps - 2);  // the step before it has read the Engram buffers
  engram_rows(late.R, tokens, late.pos, late.slot, late.seq);
  late.on = false;
}

// B3: a batch verify step's rows, as the device lays them out (spec.cu k_spec_in_batch), from the host's
// copy of the step before's choices
void Model::Impl::engram_late_rows(int R, const int32_t* tok, const int32_t* pos, const int32_t* slot) {
  if (!store) return;
  if (!late.on || !late.batch || !late.any) die("model: engram_late_rows with no batch verify step waiting for its tokens");
  if (R < 1 || R > kMaxRows) die("model: engram_late_rows(%d)", R);
  if (n_steps >= 2) wait_done(n_steps - 2);  // the step before it has read the Engram buffers
  int32_t u[kMaxRows];  // the server's slots -> units
  for (int r = 0; r < R; ++r) u[r] = unit_of[slot[r]];
  engram_rows(R, tok, pos, u, late.seq, ops::spec_body_rows(R));  // wide64: the bucket's rows
  late.on = false;
}

void Model::Impl::engram_prefetch_tokens(int slot, int pos0, const int32_t* tok, int n) {
  static const bool pf_on = getenv("DSGB10_ENGRAM_PREFETCH") && atoi(getenv("DSGB10_ENGRAM_PREFETCH")) != 0;
  if (!pf_on || !store || !emap || slot < 0 || slot >= nslots || !tok || n <= 0 || pos0 < 0) return;
  const std::vector<int32_t>& h = hist_of(unit_of[slot]);
  const int n_cap = std::min(n, 4096);
  const int ctx = (pos0 <= (int)h.size()) ? std::min(3, pos0) : 0;
  static thread_local std::vector<int32_t> tmp;
  static thread_local std::vector<uint32_t> pf_ids;
  const int64_t nt_max = emap->n_tokens;
  tmp.resize((size_t)(ctx + n_cap));
  for (int i = 0; i < ctx; ++i) {
    const int32_t v = h[pos0 - ctx + i];
    tmp[i] = (v >= 0 && v < nt_max) ? v : -1;
  }
  for (int i = 0; i < n_cap; ++i) {
    const int32_t v = tok[i];
    if (v < 0 || v >= nt_max) return;  // Bug #15 guard: never index emap->token_map OOB from stale SampleOut
    tmp[ctx + i] = v;
  }
  pf_ids.resize((size_t)n_cap * 2 * kEngramCols);
  engram::hash_positions(*emap, tmp.data(), nullptr, ctx, n_cap, pf_ids.data());
  store->prefetch(0, pf_ids.data(), n_cap);
  store->prefetch(1, pf_ids.data(), n_cap);
}

const ops::SampleOut& Model::Impl::wait(uint64_t n) {
  if (n >= n_steps) die("model: wait for step %llu, %llu launched", (unsigned long long)n, (unsigned long long)n_steps);
  const ops::SampleOut& o = out_h[n % ops::kOutSlots];
  const uint32_t want = (uint32_t)n + 1;
  for (;;) {
    const uint32_t s = __atomic_load_n(&o.seq, __ATOMIC_ACQUIRE);
    if (s == want) break;
    if ((int32_t)(s - want) > 0) die("model: the sample of step %llu was overwritten", (unsigned long long)n);
  }
  n_done = std::max(n_done, n + 1);
  last_n = n;
  if (o.was_tree && store && o.pos0 >= 0 && (int)hist.size() >= o.pos0 + 1) {
    // Reconstruct exact committed winning branch tokens into Engram history (root at pos0, accepted drafts at pos0+1..).
    hist.resize((size_t)o.pos0 + 1);
    for (int j = 1; j < o.rows; ++j) hist.push_back(o.row[j - 1].token);
  }
  if (route_f) {
    RouteRec r;
    CUDA_CHECK(cudaMemcpy(&r, route_ring + n % kRouteRing, sizeof r, cudaMemcpyDeviceToHost));
    if (r.step == (uint32_t)n) fwrite(&r, sizeof r, 1, route_f), fflush(route_f);
  }
  return o;
}

cudaGraphExec_t Model::Impl::graph(int R, int ctx) {
  const auto key = std::make_pair(R, graph_key(ctx));
  const auto it = graphs.find(key);
  if (it != graphs.end()) return it->second;
  cudaGraph_t g;
  CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  // copy drafts, test only (DSGB10_TF_SOLO=1 with DSGB10_EXACT_SOLO; the tool's teacher-forced runs of ONE session, --batch-tf with
  // DSGB10_TF_SESSROWS): a wide given step runs what the batch step graph's solo bodies run. Never set in serve.
  static const bool tf_solo = getenv("DSGB10_TF_SOLO") && atoi(getenv("DSGB10_TF_SOLO")) > 0;
  g_xbody = tf_solo && exact_solo() && R > kDecodeRows;
  forward(R, ctx, 0, nullptr, 0);
  g_xbody = false;
  CUDA_CHECK(cudaStreamEndCapture(st, &g));
  cudaGraphExec_t e;
  CUDA_CHECK(cudaGraphInstantiate(&e, g, cudaGraphInstantiateFlagUseNodePriority));
  CUDA_CHECK(cudaGraphDestroy(g));
  graphs.emplace(key, e);
  return e;
}

void Model::Impl::forward(int R, int ctx, uint32_t flags, Sink* sink, int pos0) {
  ops::step_in(in_h, in_ctr, fb, in_d, st, skip_ix_d);
  forward_rows(R, ctx, flags, sink, pos0);
  // the sampler's grid by the row budget: a step of at most 8 rows launches what it did before B4
  ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, nullptr, ops::row_budget(R));
}

// ---- stack4: the certified head ------------------------------------------------------------------------------------
namespace {
constexpr int kCertRowsCta = 16;                       // the head GEMV's output rows per CTA (chead: mt 2, wn 1)
constexpr int kCertCtas = kVocabPart / kCertRowsCta;
constexpr int kCertRows = kDecodeRows;                   // step rows of a certified body, at most (16; argmax_rows: even)
static_assert(kVocabPart % kCertRowsCta == 0 && kDecodeRows <= kCertRows && (kCertRows % 2 == 0), "cert");

// Row b = blockIdx.x: xn[b] = an upper bound of ||x_b||_2 (x the normed final hidden); cand[b] = this rank's largest
// lower bound of a logit (Mode 0 greedy & Mode 2 top-p) or Gumbel-perturbed logit/T (Mode 1 untruncated Gumbel).
// Block 0 clears the CTA mask and counts the step.
__global__ void __launch_bounds__(1024) k_cert_lo(const float* C, const bf16* x, const float* B, int R, int vocab0,
                                                  float* xn, comm::ArgMax* cand, uint8_t* mask, uint32_t* stats,
                                                  float bscale, const ops::StepIn* in_d, bool sampled, int K) {
  __shared__ float sv[32];
  __shared__ int si[32];
  const int b = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
  if (b == 0) {
    for (int i = t; i < kCertCtas; i += 1024) mask[i] = 0;
    if (t == 0 && stats) stats[0] += 1;
  }
  if (b >= R) {
    if (t == 0) cand[b] = comm::ArgMax{-INFINITY, INT_MAX};
    return;
  }
  float s = 0.f;
  for (int i = t; i < K; i += 1024) {
    const float v = __bfloat162float(x[(size_t)b * K + i]);
    s = fmaf(v, v, s);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) sv[warp] = s;
  __syncthreads();
  if (warp == 0) {
    float a = sv[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0) {
      const float nv = sqrtf(a) * 1.001f * bscale;
      sv[0] = nv;
      xn[b] = nv;
    }
  }
  __syncthreads();
  const float n = sv[0];
  __syncthreads();
  const float* c = C + (size_t)b * kVocabPart;
  bool mode1 = false;
  float invT = 1.f;
  uint64_t base = 0;
  if (sampled && in_d) {
    const ops::StepSamp& sp = in_d->samp[min(max(in_d->sess[b], 0), ops::kMaxSess - 1)];
    const int raw_tk = sp.top_k > 0 ? (sp.top_k & (ops::kSampGumbel - 1)) : 0;
    const int top_k = raw_tk >= kVocab ? 0 : raw_tk;
    if (sp.temperature > 0.f && top_k == 0 && sp.top_p >= 1.f && sp.n_top == 0) {
      mode1 = true;
      invT = 1.f / sp.temperature;
      base = ops::mix64(sp.seed) ^ ((uint64_t)(uint32_t)in_d->pos[b] * 0x9E3779B97F4A7C15ull);
    }
  }
  const float nscale = mode1 ? (n * invT * 1.0001f) : n;
  const float eps = mode1 ? fmaxf(2e-3f, 2e-3f * invT) : 1e-3f;
  float m = -INFINITY;
  int mi = INT_MAX;
  if (mode1) {
    for (int i = t; i < kVocabPart; i += 1024) {
      const int id = vocab0 + i;
      const float score = c[i] * invT + ops::gumbel_noise(ops::mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull));
      const float lo = score - nscale * B[i];
      if (lo > m) m = lo, mi = id;
    }
  } else {
    for (int i = t; i < kVocabPart; i += 1024) {
      const float lo = c[i] - n * B[i];
      if (lo > m) m = lo, mi = vocab0 + i;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float om = __shfl_xor_sync(0xffffffffu, m, o);
    const int omi = __shfl_xor_sync(0xffffffffu, mi, o);
    if (om > m || (om == m && omi < mi)) m = om, mi = omi;
  }
  if (lane == 0) sv[warp] = m, si[warp] = mi;
  __syncthreads();
  if (warp == 0) {
    m = sv[lane], mi = si[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float om = __shfl_xor_sync(0xffffffffu, m, o);
      const int omi = __shfl_xor_sync(0xffffffffu, mi, o);
      if (om > m || (om == m && omi < mi)) m = om, mi = omi;
    }
    if (lane == 0) cand[b] = comm::ArgMax{m - eps, mi};
  }
}
// Row b: marks every 16-row CTA that may contribute to the certified exact winner (Mode 0 greedy, Mode 1 untruncated
// Gumbel-max, or Mode 2 top-p nucleus above T - max(7.5, delta_scale * temp)). Sets logits to -INFINITY for pruned CTAs.
__global__ void __launch_bounds__(1024) k_cert_mask(const float* C, const float* B, const float* xn,
                                                    const comm::ArgMax* g, int R, float* logits, uint8_t* mask,
                                                    uint32_t* stats, int force, const ops::StepIn* in_d, int vocab0,
                                                    bool sampled, float delta_scale) {
  const int b = blockIdx.x, t = threadIdx.x;
  if (b >= R) return;
  const float T = g[b].v, n = xn[b];
  const bool forced = force > 0 && stats && stats[0] % (uint32_t)force == 0;
  if (b == 0 && t == 0 && forced && stats) stats[6] += 1;
  bool mode1 = false, mode2 = false, unsup = false;
  float temp = 0.f, invT = 1.f;
  uint64_t base = 0;
  if (in_d) {
    const ops::StepSamp& sp = in_d->samp[min(max(in_d->sess[b], 0), ops::kMaxSess - 1)];
    temp = sp.temperature;
    const bool greedy = !(temp > 0.f);
    const int raw_tk = sp.top_k > 0 ? (sp.top_k & (ops::kSampGumbel - 1)) : 0;
    const int top_k = raw_tk >= kVocab ? 0 : raw_tk;
    const bool gum = !greedy && sp.top_k > 0 && (sp.top_k & ops::kSampGumbel) != 0;
    if (sp.n_top > 0) {
      unsup = true;
    } else if (!greedy) {
      if (sampled && top_k == 0 && sp.top_p >= 1.f) {
        mode1 = true;
        invT = 1.f / temp;
        base = ops::mix64(sp.seed) ^ ((uint64_t)(uint32_t)in_d->pos[b] * 0x9E3779B97F4A7C15ull);
      } else if (sampled && top_k == 0 && sp.top_p < 1.f && gum && delta_scale > 0.f) {
        mode2 = true;
      } else {
        unsup = true;
      }
    }
  }
  const float nscale = mode1 ? (n * invT * 1.0001f) : n;
  const float eps = mode1 ? fmaxf(2e-3f, 2e-3f * invT) : 1e-3f;
  const bool all = forced || unsup || !(fabsf(T) < INFINITY) || !(n < INFINITY) || !(nscale < INFINITY);
  const float* c = C + (size_t)b * kVocabPart;
  float* l = logits + (size_t)b * kVocabPart;
  if (mode1) {
    for (int i = t; i < kVocabPart; i += 1024) {
      l[i] = -INFINITY;
      if (all) {
        mask[i / kCertRowsCta] = 1;
      } else {
        const float score = c[i] * invT + ops::gumbel_noise(ops::mix64(base + (uint64_t)(vocab0 + i) * 0xD1B54A32D192ED03ull));
        if (!(score + nscale * B[i] + eps < T)) mask[i / kCertRowsCta] = 1;
      }
    }
  } else {
    const float thresh = mode2 ? (T - fmaxf(7.5f, delta_scale * temp)) : T;
    for (int i = t; i < kVocabPart; i += 1024) {
      l[i] = -INFINITY;
      if (all || !(c[i] + n * B[i] + 1e-3f < thresh)) mask[i / kCertRowsCta] = 1;
    }
  }
}
// DSGB10_CERT_CHECK: row b's argmax (or Gumbel-max when sampled) in the certified logits against the full head's (l2).
__global__ void __launch_bounds__(1024) k_cert_check(const float* logits, const float* l2, const float* C, const float* B,
                                                     const float* xn, int R, const uint8_t* mask, uint32_t* stats,
                                                     const comm::ArgMax* g, const ops::StepIn* in_d, int vocab0,
                                                     bool sampled) {
  __shared__ float sv[1024], sw[1024], sr[1024];
  __shared__ int si[1024], sj[1024];
  const int b = blockIdx.x, t = threadIdx.x;
  if (b == 0) {
    int cnt = 0;
    for (int i = t; i < kCertCtas; i += 1024) cnt += mask[i] != 0;
    si[t] = cnt;
    __syncthreads();
    if (t == 0) {
      int tot = 0;
      for (int i = 0; i < 1024; ++i) tot += si[i];
      stats[3] += (uint32_t)tot;
      if ((uint32_t)tot > stats[5]) stats[5] = (uint32_t)tot;
    }
    __syncthreads();
  }
  if (b >= R) return;
  bool use_gum = false;
  float invT = 1.f;
  uint64_t base = 0;
  if (sampled && in_d) {
    const ops::StepSamp& sp = in_d->samp[min(max(in_d->sess[b], 0), ops::kMaxSess - 1)];
    const int raw_tk = sp.top_k > 0 ? (sp.top_k & (ops::kSampGumbel - 1)) : 0;
    const int top_k = raw_tk >= kVocab ? 0 : raw_tk;
    if (sp.temperature > 0.f && top_k == 0 && sp.top_p >= 1.f && sp.n_top == 0) {
      use_gum = true;
      invT = 1.f / sp.temperature;
      base = ops::mix64(sp.seed) ^ ((uint64_t)(uint32_t)in_d->pos[b] * 0x9E3779B97F4A7C15ull);
    }
  }
  const float* a = logits + (size_t)b * kVocabPart;
  const float* e = l2 + (size_t)b * kVocabPart;
  const float* c = C + (size_t)b * kVocabPart;
  const float n = xn[b];
  float m1 = -INFINITY, m2 = -INFINITY, rt = 0.f;
  int i1 = INT_MAX, i2 = INT_MAX;
  for (int i = t; i < kVocabPart; i += 1024) {
    const float gn =
        use_gum ? ops::gumbel_noise(ops::mix64(base + (uint64_t)(vocab0 + i) * 0xD1B54A32D192ED03ull)) : 0.f;
    const float v1 = use_gum ? (a[i] > -INFINITY ? a[i] * invT + gn : -INFINITY) : a[i];
    const float v2 = use_gum ? (e[i] * invT + gn) : e[i];
    if (v1 > m1) m1 = v1, i1 = i;
    if (v2 > m2) m2 = v2, i2 = i;
    rt = fmaxf(rt, fabsf(c[i] - e[i]) / (n * B[i]));
  }
  sv[t] = m1, si[t] = i1, sw[t] = m2, sj[t] = i2, sr[t] = rt;
  __syncthreads();
  if (t == 0) {
    for (int i = 1; i < 1024; ++i) {
      if (sv[i] > m1 || (sv[i] == m1 && si[i] < i1)) m1 = sv[i], i1 = si[i];
      if (sw[i] > m2 || (sw[i] == m2 && sj[i] < i2)) m2 = sw[i], i2 = sj[i];
      rt = fmaxf(rt, sr[i]);
    }
    atomicAdd(stats + 1, 1u);
    const bool same = __float_as_uint(m1) == __float_as_uint(m2) && i1 == i2;
    if (same) atomicAdd(stats + 7, 1u);
    else if (!(m2 < g[b].v)) atomicAdd(stats + 2, 1u);
    atomicMax(stats + 4, __float_as_uint(rt));
  }
}

constexpr int kCertWideTiles = kVocabPart / 8;        // 4040 tiles of 8 vocab rows
constexpr int kCertWideTiles64 = kCertWideTiles / 8;  // 505 64-vocab super-tiles

struct CertWorkMeta {
  uint32_t n_active;
  uint32_t tot_tg;
  uint32_t dense_mode;
  uint32_t skip_coarse;
};

__device__ __forceinline__ uint64_t cert_pack_neg_inf() {
  return ((uint64_t)0x007FFFFFu << 32) | (uint32_t)(~((uint32_t)INT_MAX));
}
__device__ __forceinline__ uint64_t cert_pack_argmax_w(float v, int idx) {
  if (v == 0.f) v = 0.f;
  const uint32_t u = __float_as_uint(v);
  const uint32_t ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return ((uint64_t)ord << 32) | (uint32_t)(~((uint32_t)idx));
}
__device__ __forceinline__ comm::ArgMax cert_unpack_argmax(uint64_t key) {
  const uint32_t ord = (uint32_t)(key >> 32);
  const uint32_t u = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
  return comm::ArgMax{__uint_as_float(u), (int)(~(uint32_t)key)};
}
__device__ __forceinline__ float cert_bf16_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float cert_bf16_hi(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t cert_pack_bf16x2(float a, float b) {
  const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t cert_act_scale_byte(float amax) {
  const float s = fmaxf(amax, 1e-30f) * (1.f / 448.f);
  const uint32_t bits = __float_as_uint(s);
  uint32_t e = (bits >> 23) & 0xFFu;
  if (bits & 0x7FFFFFu) ++e;
  return min(max(e, 1u), 254u);
}
__device__ __forceinline__ uint32_t cert_e4m3x4_hw(float a, float b, float c, float d, float inv) {
  return dsk::e4m3x4_hw(a, b, c, d, inv);
}
__device__ __forceinline__ uint64_t cert_l2_policy_ef() { return dsk::l2_policy_ef(); }
template <int BID>
__device__ __forceinline__ void cert_mma_e4m3_b(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  dsk::mma_e4m3_e4m3_b<BID>(d, a0, a1, a2, a3, b0, b1, sfa, sfb);
}
__device__ __forceinline__ void cert_cp_async16_pred(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cert_ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__host__ __device__ constexpr size_t cert_bf16x_raw_off(size_t T) { return (T * 388 + 255) & ~(size_t)255; }
template <uint32_t M>
__device__ __forceinline__ uint32_t cert_mad_imm(uint32_t a, uint32_t c) {
  uint32_t d;
  asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "n"(M), "r"(c));
  return d;
}
__device__ __forceinline__ uint4 cert_bf16x_dec(uint32_t s0, uint32_t s1, uint32_t e, uint32_t hb) {
  const uint32_t e2 = e >> 8;
  uint4 o;
  o.x = (__byte_perm(s0, 0, 0x1100) & 0x807F807Fu) | cert_mad_imm<128>(e & 0x000F000Fu, hb);
  o.y = (__byte_perm(s0, 0, 0x3322) & 0x807F807Fu) | cert_mad_imm<8>(e & 0x00F000F0u, hb);
  o.z = (__byte_perm(s1, 0, 0x1100) & 0x807F807Fu) | cert_mad_imm<128>(e2 & 0x000F000Fu, hb);
  o.w = (__byte_perm(s1, 0, 0x3322) & 0x807F807Fu) | cert_mad_imm<8>(e2 & 0x00F000F0u, hb);
  return o;
}
__device__ __forceinline__ uint4 cert_ldg_bf16x(uint32_t h, const uint8_t* r, const uint8_t* s, const uint8_t* e,
                                                uint64_t pol) {
  uint4 v;
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.lt.s32 p, %4, 0;\n\t"
      "@p ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%5], %8;\n\t"
      "@!p ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%6], %8;\n\t"
      "@!p ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %2, [%7], %8;\n\t}"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "r"(h), "l"(r), "l"(s), "l"(e), "l"(pol));
  return v;
}
__device__ __forceinline__ uint4 cert_ldg_bf16x_norm(uint32_t h, const uint8_t* r, const uint8_t* s, const uint8_t* e) {
  uint4 v;
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.lt.s32 p, %4, 0;\n\t"
      "@p ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%5];\n\t"
      "@!p ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%6];\n\t"
      "@!p ld.global.nc.L1::no_allocate.u32 %2, [%7];\n\t}"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "r"(h), "l"(r), "l"(s), "l"(e));
  return v;
}

// Fused 2-term RMSNorm + FP8 x8_0 + residual FP8 x8_1 + exact ||x||_2 and ||x - x8_0 - x8_1||_2.
__global__ void __launch_bounds__(320, 4)
    k_rmsnorm_5120_cert_fp8_2t(const bf16* __restrict__ x, const bf16* __restrict__ w, int M, float eps, float bscale,
                               bf16* __restrict__ yb, uint8_t* __restrict__ q0_out, uint8_t* __restrict__ qs0_out,
                               uint8_t* __restrict__ q1_out, uint8_t* __restrict__ qs1_out, float* __restrict__ xn,
                               float* __restrict__ xd2) {
  const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (row >= M) return;
  __shared__ float ws[10], wn[10], wd[10];
  const uint4 v0 = *reinterpret_cast<const uint4*>(x + (size_t)row * 5120 + 8 * tid);
  const uint4 v1 = *reinterpret_cast<const uint4*>(x + (size_t)row * 5120 + 8 * (tid + 320));
  const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(w + 8 * tid));
  const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(w + 8 * (tid + 320)));

  auto sq8 = [](const uint4& v) {
    const uint32_t* p = &v.x;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = cert_bf16_lo(p[j]), b = cert_bf16_hi(p[j]);
      s = fmaf(a, a, fmaf(b, b, s));
    }
    return s;
  };
  float s = sq8(v0) + sq8(v1);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) ws[warp] = s;
  __syncthreads();
  if (tid == 0) {
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) t += ws[i];
    ws[0] = rsqrtf(t * (1.f / 5120.f) + eps);
  }
  __syncthreads();
  const float r = ws[0];

  float sn2 = 0.f, sd2 = 0.f;
  auto emit_2t = [&](const uint4& v, const uint4& wv, int c) {
    const uint32_t* vv = &v.x;
    const uint32_t* wp = &wv.x;
    uint32_t p[4];
    float y[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      p[j] = cert_pack_bf16x2(cert_bf16_lo(wp[j]) * (cert_bf16_lo(vv[j]) * r),
                              cert_bf16_hi(wp[j]) * (cert_bf16_hi(vv[j]) * r));
      y[2 * j] = cert_bf16_lo(p[j]);
      y[2 * j + 1] = cert_bf16_hi(p[j]);
    }
    *reinterpret_cast<uint4*>(yb + (size_t)row * 5120 + 8 * c) = make_uint4(p[0], p[1], p[2], p[3]);

    float amax0 = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                        fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
    const uint32_t e0 = cert_act_scale_byte(amax0);
    const float inv0 = __uint_as_float((254u - e0) << 23);
    const uint32_t q00 = cert_e4m3x4_hw(y[0], y[1], y[2], y[3], inv0);
    const uint32_t q01 = cert_e4m3x4_hw(y[4], y[5], y[6], y[7], inv0);
    *reinterpret_cast<uint2*>(q0_out + (size_t)row * 5120 + 8 * c) = make_uint2(q00, q01);
    if ((tid & 3) == 0) qs0_out[(size_t)row * 160 + (c >> 2)] = (uint8_t)e0;

    const float sc0 = dsk::ue8m0_to_f32(e0);
    const uint32_t qw0[2] = {q00, q01};
    float d[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint16_t pair = (uint16_t)(qw0[j >> 1] >> (16 * (j & 1)));
      uint32_t h2;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
      const float2 dq = __half22float2(*reinterpret_cast<const __half2*>(&h2));
      const float a = y[2 * j], b = y[2 * j + 1];
      sn2 = fmaf(a, a, fmaf(b, b, sn2));
      d[2 * j] = a - dq.x * sc0;
      d[2 * j + 1] = b - dq.y * sc0;
    }

    float amax1 = fmaxf(fmaxf(fmaxf(fabsf(d[0]), fabsf(d[1])), fmaxf(fabsf(d[2]), fabsf(d[3]))),
                        fmaxf(fmaxf(fabsf(d[4]), fabsf(d[5])), fmaxf(fabsf(d[6]), fabsf(d[7]))));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
    const uint32_t e1 = cert_act_scale_byte(amax1);
    const float inv1 = __uint_as_float((254u - e1) << 23);
    const uint32_t q10 = cert_e4m3x4_hw(d[0], d[1], d[2], d[3], inv1);
    const uint32_t q11 = cert_e4m3x4_hw(d[4], d[5], d[6], d[7], inv1);
    *reinterpret_cast<uint2*>(q1_out + (size_t)row * 5120 + 8 * c) = make_uint2(q10, q11);
    if ((tid & 3) == 0) qs1_out[(size_t)row * 160 + (c >> 2)] = (uint8_t)e1;

    const float sc1 = dsk::ue8m0_to_f32(e1);
    const uint32_t qw1[2] = {q10, q11};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint16_t pair = (uint16_t)(qw1[j >> 1] >> (16 * (j & 1)));
      uint32_t h2;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
      const float2 dq = __half22float2(*reinterpret_cast<const __half2*>(&h2));
      const float ra = d[2 * j] - dq.x * sc1;
      const float rb = d[2 * j + 1] - dq.y * sc1;
      sd2 = fmaf(ra, ra, fmaf(rb, rb, sd2));
    }
  };
  emit_2t(v0, w0, tid);
  emit_2t(v1, w1, tid + 320);

#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    sn2 += __shfl_xor_sync(0xffffffffu, sn2, o);
    sd2 += __shfl_xor_sync(0xffffffffu, sd2, o);
  }
  if (lane == 0) wn[warp] = sn2, wd[warp] = sd2;
  __syncthreads();
  if (tid == 0) {
    float tn = 0.f, td = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) tn += wn[i], td += wd[i];
    const float rn = sqrtf(tn) * 1.001f * bscale;
    const float rd = sqrtf(td) * 1.001f * bscale;
    xn[row] = isfinite(rn) ? nextafterf(rn, INFINITY) : INFINITY;
    xd2[row] = isfinite(rd) ? nextafterf(rd, INFINITY) : INFINITY;
  }
}

__global__ void __launch_bounds__(512) k_cert_wide_init(const float* __restrict__ xn, const float* __restrict__ xd,
                                                        int R, int R_even, const ops::StepIn* __restrict__ in_d,
                                                        bool sampled, int force, bool allow_skip,
                                                        dsk::CertWideRow* __restrict__ wrow,
                                                        uint64_t* __restrict__ cand64,
                                                        uint64_t* __restrict__ mask2d,
                                                        uint64_t* __restrict__ g64_mask,
                                                        CertWorkMeta* __restrict__ meta, uint32_t* __restrict__ stats) {
  const int t = threadIdx.x;
  __shared__ uint32_t s_forced, s_fb_cnt, s_gum_cnt, s_live_cnt;
  if (t == 0) {
    const uint32_t step = stats[0] + 1u;
    stats[0] = step;
    const bool f = (force > 0) && (step % (uint32_t)force == 0u);
    s_forced = f ? 1u : 0u;
    if (f) stats[6] += 1u;
    s_fb_cnt = 0u;
    s_gum_cnt = 0u;
    s_live_cnt = 0u;
  }
  __syncthreads();
  const bool forced = s_forced != 0u;
  const uint64_t neg_inf = cert_pack_neg_inf();
  for (int b = t; b < R_even; b += blockDim.x) cand64[b] = neg_inf;
  uint32_t my_fb = 0u, my_gum = 0u, my_live = 0u;
  for (int b = t; b < R; b += blockDim.x) {
    bool use_gum = false;
    bool fb = forced;
    bool is_live = true;
    float invT = 1.f;
    uint64_t base = 0ull;
    if (in_d) {
      const int live_R = in_d->rows;
      if (b < live_R) {
        const ops::StepSamp sp = in_d->samp[min(max(in_d->sess[b], 0), ops::kMaxSess - 1)];
        const float T = sp.temperature;
        const bool greedy = !(T > 0.f);
        const int top_k = sp.top_k > 0 ? (sp.top_k & (ops::kSampGumbel - 1)) : 0;
        const bool trunc = !greedy && (top_k > 0 || sp.top_p < 1.f);
        const int n_top = min(max(sp.n_top, 0), ops::kTopLogprobs);
        if (trunc || n_top > 0 || (!greedy && !sampled)) {
          fb = true;
        } else if (!greedy) {
          use_gum = true;
          invT = 1.f / T;
          base = ops::mix64(sp.seed) ^ ((uint64_t)(uint32_t)in_d->pos[b] * 0x9E3779B97F4A7C15ull);
        }
      } else {
        is_live = false;
      }
    }
    const float xn_s = xn[b] * invT * 1.0005f;
    const float xd_s = xd[b] * invT * 1.0005f;
    const float eps = use_gum ? fmaxf(2e-3f, 2e-3f * invT) : 1e-3f;
    if (!(xn_s < INFINITY) || !(xd_s < INFINITY) || !(invT < INFINITY) || !(eps < INFINITY)) fb = true;
    dsk::CertWideRow rm;
    rm.xn = xn_s;
    rm.xd = xd_s;
    rm.invT = invT;
    rm.eps = eps;
    rm.base = base;
    rm.flags = (use_gum ? 1u : 0u) | (fb ? 2u : 0u);
    rm.pad = 0u;
    wrow[b] = rm;
    if (is_live) {
      ++my_live;
      if (fb) ++my_fb;
      if (use_gum) ++my_gum;
    }
  }
  if (my_live) atomicAdd(&s_live_cnt, my_live);
  if (my_fb) atomicAdd(&s_fb_cnt, my_fb);
  if (my_gum) atomicAdd(&s_gum_cnt, my_gum);
  __syncthreads();

  const bool all_fb = (s_live_cnt > 0u && s_fb_cnt == s_live_cnt) || forced;
  const bool skip_coarse = allow_skip && (all_fb || R >= 256 || (R > 64 && (s_fb_cnt > 0u || s_gum_cnt >= 16u)));
  const uint64_t fill_val = skip_coarse ? ~0ull : 0ull;
  for (int i = t; i < kCertWideTiles; i += blockDim.x) mask2d[i] = fill_val;
  if (skip_coarse) {
    for (int i = t; i < kCertWideTiles64; i += blockDim.x) g64_mask[i] = ~0ull;
  }
  if (t == 0) {
    meta->n_active = skip_coarse ? (uint32_t)kCertWideTiles : 0u;
    meta->tot_tg = 0u;
    meta->dense_mode = skip_coarse ? 1u : 0u;
    meta->skip_coarse = skip_coarse ? 1u : 0u;
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, bool TWO_TERM>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32, 2)
    k_gemm_fp8_cert_coarse_w4b(const uint8_t* __restrict__ xq0, const uint8_t* __restrict__ xs0,
                               const uint8_t* __restrict__ xq1, const uint8_t* __restrict__ xs1, int M,
                               const uint8_t* __restrict__ W8, const uint8_t* __restrict__ S8, int N, int K, int vocab0,
                               const float* __restrict__ Bw, const float* __restrict__ Bw8,
                               const dsk::CertWideRow* __restrict__ row_meta, const CertWorkMeta* __restrict__ meta,
                               uint64_t* __restrict__ cand64, float* __restrict__ htile, float* __restrict__ clog_out) {
  if (meta->skip_coarse != 0u) return;
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 64, SB = BN * 64, STG = (TWO_TERM ? 2 * SA : SA) + SB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
  extern __shared__ __align__(128) uint8_t smem_c4[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int KT = K / 64, KB = K / 32;
  const int m0 = (int)blockIdx.x * BM;
  const int n_base = (int)blockIdx.y * BN;

  const uint8_t *a0src[ACH], *a1src[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, row = m0 + r;
    aok[j] = row < M;
    const size_t off = (size_t)(aok[j] ? row : 0) * K + 16 * c;
    a0src[j] = xq0 + off;
    if constexpr (TWO_TERM) a1src[j] = xq1 + off;
    adst[j] = r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, n = n_base + r;
    bsrc[j] = W8 + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
    bdst[j] = (TWO_TERM ? 2 * SA : SA) + r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint16_t *sfa0_p[MI], *sfa1_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa0_p[mi] = reinterpret_cast<const uint16_t*>(xs0 + (size_t)row * KB);
    if constexpr (TWO_TERM) sfa1_p[mi] = reinterpret_cast<const uint16_t*>(xs1 + (size_t)row * KB);
  }
  constexpr int NSFB = (NI + 3) / 4;
  const uint16_t* sfb_p[NSFB];
#pragma unroll
  for (int s = 0; s < NSFB; ++s) {
    const int n = n_base + wn * WN + s * 32;
    sfb_p[s] = reinterpret_cast<const uint16_t*>(S8 + (size_t)(n >> 5) * KB);
  }
  uint32_t sfa0_n[MI], sfa1_n[MI], sfb_n[NSFB];
  auto load_sf = [&](int kt) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      sfa0_n[mi] = __ldg(sfa0_p[mi] + kt);
      if constexpr (TWO_TERM) sfa1_n[mi] = __ldg(sfa1_p[mi] + kt);
    }
#pragma unroll
    for (int s = 0; s < NSFB; ++s) sfb_n[s] = __ldg(sfb_p[s] + kt);
  };
  const uint32_t s_base = (uint32_t)__cvta_generic_to_shared(smem_c4);
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) {
      cert_cp_async16_pred(s0 + adst[j], a0src[j] + kt * 64, aok[j]);
      if constexpr (TWO_TERM) cert_cp_async16_pred(s0 + SA + adst[j], a1src[j] + kt * 64, aok[j]);
    }
#pragma unroll
    for (int j = 0; j < BCH; ++j) cert_cp_async16_pred(s0 + bdst[j], bsrc[j] + (size_t)kt * 512, true);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s);
    dsk::cp_async_commit();
  }
  load_sf(0);
  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sfa0[MI], sfa1[MI], sfb[NSFB];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      sfa0[mi] = sfa0_n[mi];
      if constexpr (TWO_TERM) sfa1[mi] = sfa1_n[mi];
    }
#pragma unroll
    for (int s = 0; s < NSFB; ++s) sfb[s] = sfb_n[s];
    if (kt + 1 < KT) load_sf(kt + 1);
    dsk::cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk, nk % STAGES);
      dsk::cp_async_commit();
    }
    const uint32_t sa0 = s_base + (kt % STAGES) * STG;
    const uint32_t sa1 = sa0 + SA;
    const uint32_t sb0 = TWO_TERM ? (sa1 + SA) : (sa0 + SA);
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t bfr[NI][2];
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        const int r = wn * WN + nj * 16 + (lane & 7) + 8 * (lane >> 4), c = 2 * kb + ((lane >> 3) & 1);
        cert_ldsm4(sb0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0],
                   bfr[2 * nj + 1][1]);
      }
      uint32_t af[MI][4];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
        cert_ldsm4(sa0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          if (kb == 0)
            cert_mma_e4m3_b<0>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1],
                               sfa0[mi], sfb[ni >> 2]);
          else
            cert_mma_e4m3_b<1>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1],
                               sfa0[mi], sfb[ni >> 2]);
        }
      if constexpr (TWO_TERM) {
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
          cert_ldsm4(sa1 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
        }
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            if (kb == 0)
              cert_mma_e4m3_b<0>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1],
                                 sfa1[mi], sfb[ni >> 2]);
            else
              cert_mma_e4m3_b<1>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1],
                                 sfa1[mi], sfb[ni >> 2]);
          }
      }
    }
  }
  dsk::cp_async_wait<0>();

  const int n_tiles_tot = N >> 3;
  const int nt_base = (n_base + wn * WN) >> 3;
  const uint32_t qmask = 0xFu << (4 * g);
  float2 bw_v[NI], b8_v[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) {
    const int v0 = n_base + wn * WN + ni * 8 + 2 * t;
    bw_v[ni] = __ldg(reinterpret_cast<const float2*>(Bw + v0));
    b8_v[ni] = __ldg(reinterpret_cast<const float2*>(Bw8 + v0));
  }
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = m0 + wm * WM + mi * 16 + g + 8 * h;
      if (r < M) {
        const dsk::CertWideRow rm = row_meta[r];
        const bool skip_fb = (rm.flags & 2u) != 0u;
        const bool use_gum = (rm.flags & 1u) != 0u;
        if (clog_out) {
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            const float c0 = (h == 0) ? acc[mi][ni][0] : acc[mi][ni][2];
            const float c1 = (h == 0) ? acc[mi][ni][1] : acc[mi][ni][3];
            const int v0 = n_base + wn * WN + ni * 8 + 2 * t;
            *reinterpret_cast<float2*>(clog_out + (size_t)r * N + v0) = make_float2(c0, c1);
          }
        }
        if (!skip_fb) {
          float best_lo = -INFINITY;
          int best_id = 0x7fffffff;
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            const float c0 = (h == 0) ? acc[mi][ni][0] : acc[mi][ni][2];
            const float c1 = (h == 0) ? acc[mi][ni][1] : acc[mi][ni][3];
            const int v0 = n_base + wn * WN + ni * 8 + 2 * t;
            float s0 = c0, s1 = c1;
            if (use_gum) {
              s0 = c0 * rm.invT + ops::gumbel_noise(ops::mix64(rm.base + (uint64_t)(vocab0 + v0) * 0xD1B54A32D192ED03ull));
              s1 = c1 * rm.invT + ops::gumbel_noise(ops::mix64(rm.base + (uint64_t)(vocab0 + v0 + 1) * 0xD1B54A32D192ED03ull));
            }
            const float e0 = fmaf(rm.xn, bw_v[ni].x, rm.xd * b8_v[ni].x);
            const float e1 = fmaf(rm.xn, bw_v[ni].y, rm.xd * b8_v[ni].y);
            const float lo0 = s0 - e0, lo1 = s1 - e1;
            if (lo0 > best_lo || (lo0 == best_lo && vocab0 + v0 < best_id)) best_lo = lo0, best_id = vocab0 + v0;
            if (lo1 > best_lo || (lo1 == best_lo && vocab0 + v0 + 1 < best_id)) best_lo = lo1, best_id = vocab0 + v0 + 1;
            float hi_t = fmaxf(s0 + e0 + rm.eps, s1 + e1 + rm.eps);
            hi_t = fmaxf(hi_t, __shfl_xor_sync(qmask, hi_t, 1));
            hi_t = fmaxf(hi_t, __shfl_xor_sync(qmask, hi_t, 2));
            if (t == 0) htile[(size_t)r * n_tiles_tot + nt_base + ni] = hi_t;
          }
#pragma unroll
          for (int o = 1; o <= 2; o <<= 1) {
            const float ov = __shfl_xor_sync(qmask, best_lo, o);
            const int oi = __shfl_xor_sync(qmask, best_id, o);
            if (ov > best_lo || (ov == best_lo && oi < best_id)) best_lo = ov, best_id = oi;
          }
          if (t == 0) {
            const float vc = best_lo - rm.eps;
            if (vc > -INFINITY && !isnan(vc)) {
              const uint64_t key = cert_pack_argmax_w(vc, best_id);
              if (key > *reinterpret_cast<const volatile uint64_t*>(cand64 + r))
                atomicMax(reinterpret_cast<unsigned long long*>(cand64 + r), (unsigned long long)key);
            }
          }
        }
      }
    }
  }
}

__global__ void __launch_bounds__(512) k_cert_wide_unpack(const uint64_t* __restrict__ cand64,
                                                          comm::ArgMax* __restrict__ cand, int R_even) {
  for (int b = threadIdx.x; b < R_even; b += blockDim.x) cand[b] = cert_unpack_argmax(cand64[b]);
}

__global__ void __launch_bounds__(256) k_cert_mask_wide(const float* __restrict__ htile,
                                                        const comm::ArgMax* __restrict__ gcand,
                                                        const dsk::CertWideRow* __restrict__ wrow,
                                                        const CertWorkMeta* __restrict__ meta, int R,
                                                        float* __restrict__ logits, uint64_t* __restrict__ mask2d) {
  if (meta->skip_coarse != 0u) return;
  const int q = blockIdx.x >> 2;
  const int sub = blockIdx.x & 3;
  const int r0 = q * 16;
  if (r0 >= R) return;
  const int nr = min(16, R - r0);
  __shared__ float s_T[16];
  __shared__ uint32_t s_group_fb;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) s_group_fb = 0u;
  __syncthreads();
  if (tid < nr) {
    const float Tv = gcand[r0 + tid].v;
    s_T[tid] = Tv;
    const bool fb = ((wrow[r0 + tid].flags & 2u) != 0u) || !(fabsf(Tv) < INFINITY);
    if (fb) atomicOr(&s_group_fb, 1u);
  }
  __syncthreads();

  const bool group_fb = s_group_fb != 0u;
  const uint64_t qbit = 1ull << q;
  const int t_start = (kCertWideTiles * sub) / 4;
  const int t_end = (kCertWideTiles * (sub + 1)) / 4;
  const float4 neg_inf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);

  for (int tb = t_start + warp * 16; tb < t_end; tb += 8 * 16) {
    const int n_rem = min(16, t_end - tb);
    bool alive = false;
    if (lane < n_rem) {
      const int ti = tb + lane;
      if (group_fb) {
        alive = true;
      } else {
        for (int dr = 0; dr < nr; ++dr) {
          if (!(htile[(size_t)(r0 + dr) * kCertWideTiles + ti] < s_T[dr])) {
            alive = true;
            break;
          }
        }
      }
      if (alive) atomicOr(reinterpret_cast<unsigned long long*>(mask2d + ti), (unsigned long long)qbit);
    }
    const uint32_t amask = __ballot_sync(0xffffffffu, alive);
    if (amask != 0xFFFFu) {
      const int t_off = lane >> 1;
      if (t_off < n_rem && ((amask >> t_off) & 1u) == 0u) {
        const int col = 8 * tb + 4 * lane;
        for (int dr = 0; dr < nr; ++dr) {
          *reinterpret_cast<float4*>(logits + (size_t)(r0 + dr) * kVocabPart + col) = neg_inf4;
        }
      }
    }
  }
}

__global__ void __launch_bounds__(512) k_cert_compact_wide(const uint64_t* __restrict__ mask2d, int M,
                                                           int* __restrict__ active_tiles,
                                                           uint64_t* __restrict__ g64_mask,
                                                           CertWorkMeta* __restrict__ meta) {
  if (meta->skip_coarse != 0u) return;
  const int tid = threadIdx.x;
  __shared__ uint32_t s_cnt, s_tg;
  if (tid == 0) { s_cnt = 0u; s_tg = 0u; }
  __syncthreads();
  uint32_t my_tg = 0u;
  for (int b = tid; b < kCertWideTiles64; b += 512) {
    uint64_t om = 0ull;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ti = b * 8 + j;
      const uint64_t m = mask2d[ti];
      if (m != 0ull) {
        om |= m;
        my_tg += (uint32_t)__popcll(m);
        const uint32_t idx = atomicAdd(&s_cnt, 1u);
        active_tiles[idx] = ti;
      }
    }
    g64_mask[b] = om;
  }
  if (my_tg) atomicAdd(&s_tg, my_tg);
  __syncthreads();
  if (tid == 0) {
    meta->n_active = s_cnt;
    meta->tot_tg = s_tg;
    const uint32_t dense_thresh = 5000u + 25u * (uint32_t)M;
    meta->dense_mode = (M >= 64 && s_tg > dense_thresh) ? 1u : 0u;
  }
}

__global__ void __launch_bounds__(256, 2)
    k_cert_bf16x_sparse(const bf16* __restrict__ x, int M, const uint8_t* __restrict__ W, int N, int K,
                        const uint64_t* __restrict__ mask2d, const int* __restrict__ active_tiles,
                        const CertWorkMeta* __restrict__ meta, float* __restrict__ yf) {
  if (meta->dense_mode != 0u) return;
  const uint32_t n_active = meta->n_active;
  if (blockIdx.x >= n_active) return;

  constexpr int BG = 8;
  __shared__ float red[8][4][16][8];
  __shared__ int s_qg[BG];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int P = K / 32;
  const size_t T = (size_t)(N / 8) * P;
  const int p0 = (warp * P) >> 3, p1 = ((warp + 1) * P) >> 3;
  const uint64_t rawq = reinterpret_cast<uint64_t>(W + cert_bf16x_raw_off(T) + 16 * lane) - (1ull << 40);
  const uint64_t pol_ef = cert_l2_policy_ef();
  uint64_t pol_norm;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_norm));

  for (uint32_t idx = blockIdx.x; idx < n_active; idx += gridDim.x) {
    const int ti = active_tiles[idx];
    uint64_t m = mask2d[ti];
    const int n0 = ti * 8;
    const uint8_t* wrow = W + (size_t)ti * P * 256 + 8 * lane;
    const uint8_t* srow = W + T * 256 + (size_t)ti * P * 128 + 4 * lane;
    const uint32_t* hrow = reinterpret_cast<const uint32_t*>(W + T * 384) + (size_t)ti * P;

    auto load_w = [&](int p, uint32_t& h_out, uint64_t pol) -> uint4 {
      const uint32_t h = __ldg(hrow + p);
      h_out = h;
      return cert_ldg_bf16x(h, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)h * 512),
                            wrow + (size_t)p * 256, srow + (size_t)p * 128, pol);
    };

    while (m != 0ull) {
      int qg[BG];
      int nb = 0;
#pragma unroll
      for (int bi = 0; bi < BG; ++bi) {
        if (m != 0ull) {
          const int q = __ffsll((long long)m) - 1;
          m &= m - 1ull;
          qg[bi] = q;
          if (tid == 0) s_qg[bi] = q;
          ++nb;
        } else {
          qg[bi] = 0;
        }
      }
      const uint64_t pol = (m == 0ull) ? pol_ef : pol_norm;
      float c[BG][4];
#pragma unroll
      for (int bi = 0; bi < BG; ++bi) c[bi][0] = c[bi][1] = c[bi][2] = c[bi][3] = 0.f;

      uint32_t h_cur = 0;
      uint4 b_cur = load_w(p0, h_cur, pol);
      if (nb == 1) {
        const int gr0 = qg[0] * 16 + g, gr1 = gr0 + 8;
        const bool ok0 = gr0 < M, ok1 = gr1 < M;
        const bf16* x0 = x + (size_t)(ok0 ? gr0 : 0) * K + 8 * t;
        const bf16* x1 = x + (size_t)(ok1 ? gr1 : 0) * K + 8 * t;
        for (int p = p0; p < p1; ++p) {
          uint32_t h_nxt = 0;
          uint4 b_nxt = (p + 1 < p1) ? load_w(p + 1, h_nxt, pol) : make_uint4(0, 0, 0, 0);
          const uint4 wv = ((int)h_cur >= 0) ? cert_bf16x_dec(b_cur.x, b_cur.y, b_cur.z, h_cur) : b_cur;
          b_cur = b_nxt; h_cur = h_nxt;
          const uint4 a = ok0 ? __ldg(reinterpret_cast<const uint4*>(x0 + p * 32)) : make_uint4(0, 0, 0, 0);
          const uint4 a2 = ok1 ? __ldg(reinterpret_cast<const uint4*>(x1 + p * 32)) : make_uint4(0, 0, 0, 0);
          dsk::mma_bf16(c[0], a.x, a2.x, a.y, a2.y, wv.x, wv.y);
          dsk::mma_bf16(c[0], a.z, a2.z, a.w, a2.w, wv.z, wv.w);
        }
      } else if (nb <= 4) {
        for (int p = p0; p < p1; ++p) {
          uint32_t h_nxt = 0;
          uint4 b_nxt = (p + 1 < p1) ? load_w(p + 1, h_nxt, pol) : make_uint4(0, 0, 0, 0);
          const uint4 wv = ((int)h_cur >= 0) ? cert_bf16x_dec(b_cur.x, b_cur.y, b_cur.z, h_cur) : b_cur;
          b_cur = b_nxt; h_cur = h_nxt;
#pragma unroll
          for (int bi = 0; bi < 4; ++bi) {
            if (bi < nb) {
              const int gr0 = qg[bi] * 16 + g, gr1 = gr0 + 8;
              const uint4 a = gr0 < M ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)gr0 * K + p * 32 + 8 * t))
                                      : make_uint4(0, 0, 0, 0);
              const uint4 a2 = gr1 < M ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)gr1 * K + p * 32 + 8 * t))
                                       : make_uint4(0, 0, 0, 0);
              dsk::mma_bf16(c[bi], a.x, a2.x, a.y, a2.y, wv.x, wv.y);
              dsk::mma_bf16(c[bi], a.z, a2.z, a.w, a2.w, wv.z, wv.w);
            }
          }
        }
      } else {
        for (int p = p0; p < p1; ++p) {
          uint32_t h_nxt = 0;
          uint4 b_nxt = (p + 1 < p1) ? load_w(p + 1, h_nxt, pol) : make_uint4(0, 0, 0, 0);
          const uint4 wv = ((int)h_cur >= 0) ? cert_bf16x_dec(b_cur.x, b_cur.y, b_cur.z, h_cur) : b_cur;
          b_cur = b_nxt; h_cur = h_nxt;
#pragma unroll
          for (int bi = 0; bi < BG; ++bi) {
            if (bi < nb) {
              const int gr0 = qg[bi] * 16 + g, gr1 = gr0 + 8;
              const uint4 a = gr0 < M ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)gr0 * K + p * 32 + 8 * t))
                                      : make_uint4(0, 0, 0, 0);
              const uint4 a2 = gr1 < M ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)gr1 * K + p * 32 + 8 * t))
                                       : make_uint4(0, 0, 0, 0);
              dsk::mma_bf16(c[bi], a.x, a2.x, a.y, a2.y, wv.x, wv.y);
              dsk::mma_bf16(c[bi], a.z, a2.z, a.w, a2.w, wv.z, wv.w);
            }
          }
        }
      }
      for (int base = 0; base < nb; base += 4) {
        const int cnt = (nb - base < 4) ? (nb - base) : 4;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          const int bi = base + sub;
          if (bi < nb) {
            float c0, c1, c2, c3;
            switch (bi) {
              case 0:  c0 = c[0][0];  c1 = c[0][1];  c2 = c[0][2];  c3 = c[0][3];  break;
              case 1:  c0 = c[1][0];  c1 = c[1][1];  c2 = c[1][2];  c3 = c[1][3];  break;
              case 2:  c0 = c[2][0];  c1 = c[2][1];  c2 = c[2][2];  c3 = c[2][3];  break;
              case 3:  c0 = c[3][0];  c1 = c[3][1];  c2 = c[3][2];  c3 = c[3][3];  break;
              case 4:  c0 = c[4][0];  c1 = c[4][1];  c2 = c[4][2];  c3 = c[4][3];  break;
              case 5:  c0 = c[5][0];  c1 = c[5][1];  c2 = c[5][2];  c3 = c[5][3];  break;
              case 6:  c0 = c[6][0];  c1 = c[6][1];  c2 = c[6][2];  c3 = c[6][3];  break;
              default: c0 = c[7][0];  c1 = c[7][1];  c2 = c[7][2];  c3 = c[7][3];  break;
            }
            red[warp][sub][g][2 * t] = c0;
            red[warp][sub][g][2 * t + 1] = c1;
            red[warp][sub][g + 8][2 * t] = c2;
            red[warp][sub][g + 8][2 * t + 1] = c3;
          }
        }
        __syncthreads();
        for (int j = tid; j < cnt * 128; j += 256) {
          const int sub = j >> 7, r = (j >> 3) & 15, col = j & 7;
          const int gr = s_qg[base + sub] * 16 + r;
          if (gr < M) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += red[w][sub][r][col];
            yf[(size_t)gr * N + n0 + col] = sum;
          }
        }
        __syncthreads();
      }
    }
  }
}

__global__ void __launch_bounds__(256, 2)
    k_cert_bf16x_dense64(const bf16* __restrict__ x, int M, const uint8_t* __restrict__ W, int N, int K,
                         const uint64_t* __restrict__ mask2d, const uint64_t* __restrict__ g64_mask,
                         const CertWorkMeta* __restrict__ meta, float* __restrict__ yf) {
  if (meta && meta->dense_mode == 0u) return;
  const int mb = (int)blockIdx.x, nb = (int)blockIdx.y;
  const int m0 = mb * 128, n_base = nb * 64;
  if (g64_mask) {
    const uint64_t om = (g64_mask[nb] >> (mb * 8)) & 0xFFull;
    if (om == 0ull) return;
  }

  __shared__ __align__(16) bf16 sA[4][128][32];
  __shared__ __align__(16) uint4 sB[2][64][4];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp & 3, wn = warp >> 2;
  const int P = K / 32;
  const size_t T = (size_t)(N / 8) * P;
  const int ti_load = nb * 8 + warp;
  const uint8_t* wrow = W + (size_t)ti_load * P * 256 + 8 * lane;
  const uint8_t* srow = W + T * 256 + (size_t)ti_load * P * 128 + 4 * lane;
  const uint32_t* hrow = reinterpret_cast<const uint32_t*>(W + T * 384) + (size_t)ti_load * P;
  const uint64_t rawq = reinterpret_cast<uint64_t>(W + cert_bf16x_raw_off(T) + 16 * lane) - (1ull << 40);
  const bool last_mb = (mb + 1 == (int)gridDim.x);
  const uint64_t pol_ef = cert_l2_policy_ef();

  auto load_w = [&](int p, uint32_t& h_out) -> uint4 {
    const uint32_t h = __ldg(hrow + p);
    h_out = h;
    const uint8_t* rp = reinterpret_cast<const uint8_t*>(rawq + (uint64_t)h * 512);
    const uint8_t* sp = wrow + (size_t)p * 256;
    const uint8_t* ep = srow + (size_t)p * 128;
    return last_mb ? cert_ldg_bf16x(h, rp, sp, ep, pol_ef) : cert_ldg_bf16x_norm(h, rp, sp, ep);
  };

  auto stage_a = [&](int sl, int p) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int i = tid + j * 256, sr = i >> 2, sc = (i & 3) * 8, gr = m0 + sr;
      const uint32_t dst = (uint32_t)__cvta_generic_to_shared(&sA[sl][sr][sc]);
      cert_cp_async16_pred(dst, x + (size_t)(gr < M ? gr : 0) * K + p * 32 + sc, gr < M);
    }
    dsk::cp_async_commit();
  };

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  stage_a(0, 0);
  if (P > 1) stage_a(1, 1);
  uint32_t h_cur = 0;
  uint4 b_cur = load_w(0, h_cur);

  int aslot = 0, bslot = 0;
  for (int p = 0; p < P; ++p) {
    uint32_t h_nxt = 0;
    uint4 b_nxt = (p + 1 < P) ? load_w(p + 1, h_nxt) : make_uint4(0, 0, 0, 0);
    const uint4 wv = ((int)h_cur >= 0) ? cert_bf16x_dec(b_cur.x, b_cur.y, b_cur.z, h_cur) : b_cur;
    b_cur = b_nxt; h_cur = h_nxt;
    sB[bslot][warp * 8 + g][t] = wv;

    if (p + 2 < P) {
      stage_a((aslot + 2) & 3, p + 2);
      dsk::cp_async_wait<2>();
    } else if (p + 1 < P) {
      dsk::cp_async_wait<1>();
    } else {
      dsk::cp_async_wait<0>();
    }
    __syncthreads();

    uint4 bv[4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) bv[ni] = sB[bslot][wn * 32 + ni * 8 + g][t];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const uint4 a0 = *reinterpret_cast<const uint4*>(&sA[aslot][wm * 32 + mi * 16 + g][8 * t]);
      const uint4 a1 = *reinterpret_cast<const uint4*>(&sA[aslot][wm * 32 + mi * 16 + g + 8][8 * t]);
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        dsk::mma_bf16(acc[mi][ni], a0.x, a1.x, a0.y, a1.y, bv[ni].x, bv[ni].y);
        dsk::mma_bf16(acc[mi][ni], a0.z, a1.z, a0.w, a1.w, bv[ni].z, bv[ni].w);
      }
    }
    aslot = (aslot + 1) & 3;
    bslot ^= 1;
  }

#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int ti = nb * 8 + wn * 4 + ni;
    const uint64_t tm = mask2d ? mask2d[ti] : ~0ull;
    const int col = n_base + wn * 32 + ni * 8 + 2 * t;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int q = mb * 8 + wm * 2 + mi;
      if ((tm >> q) & 1ull) {
        const int r0 = m0 + wm * 32 + mi * 16 + g;
        if (r0 < M) *reinterpret_cast<float2*>(yf + (size_t)r0 * N + col) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        const int r1 = r0 + 8;
        if (r1 < M) *reinterpret_cast<float2*>(yf + (size_t)r1 * N + col) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }
}

__global__ void __launch_bounds__(1024) k_cert_check_wide(const float* logits, const float* l2, int R,
                                                          const uint64_t* mask2d, uint32_t* stats,
                                                          const comm::ArgMax* g, const ops::StepIn* in_d,
                                                          int vocab0, bool sampled) {
  __shared__ float sv[1024], sw[1024];
  __shared__ int si[1024], sj[1024];
  const int b = blockIdx.x, t = threadIdx.x;
  if (b == 0) {
    int cnt = 0;
    for (int i = t; i < kCertWideTiles; i += 1024) cnt += (mask2d[i] != 0ull);
    si[t] = cnt;
    __syncthreads();
    if (t == 0) {
      int tot = 0;
      for (int i = 0; i < 1024; ++i) tot += si[i];
      stats[3] += (uint32_t)tot;
      if ((uint32_t)tot > stats[5]) stats[5] = (uint32_t)tot;
    }
    __syncthreads();
  }
  if (b >= R) return;
  bool use_gum = false;
  float invT = 1.f;
  uint64_t base = 0;
  if (sampled && in_d && b < in_d->rows) {
    const ops::StepSamp sp = in_d->samp[min(max(in_d->sess[b], 0), ops::kMaxSess - 1)];
    if (sp.temperature > 0.f) {
      use_gum = true;
      invT = 1.f / sp.temperature;
      base = ops::mix64(sp.seed) ^ ((uint64_t)(uint32_t)in_d->pos[b] * 0x9E3779B97F4A7C15ull);
    }
  }
  const float* a = logits + (size_t)b * kVocabPart;
  const float* e = l2 + (size_t)b * kVocabPart;
  float m1 = -INFINITY, m2 = -INFINITY;
  int i1 = INT_MAX, i2 = INT_MAX;
  for (int i = t; i < kVocabPart; i += 1024) {
    const float gn =
        use_gum ? ops::gumbel_noise(ops::mix64(base + (uint64_t)(vocab0 + i) * 0xD1B54A32D192ED03ull)) : 0.f;
    const float v1 = use_gum ? (a[i] > -INFINITY ? a[i] * invT + gn : -INFINITY) : a[i];
    const float v2 = use_gum ? (e[i] * invT + gn) : e[i];
    if (v1 > m1) m1 = v1, i1 = i;
    if (v2 > m2) m2 = v2, i2 = i;
  }
  sv[t] = m1, si[t] = i1, sw[t] = m2, sj[t] = i2;
  __syncthreads();
  if (t == 0) {
    for (int i = 1; i < 1024; ++i) {
      if (sv[i] > m1 || (sv[i] == m1 && si[i] < i1)) m1 = sv[i], i1 = si[i];
      if (sw[i] > m2 || (sw[i] == m2 && sj[i] < i2)) m2 = sw[i], i2 = sj[i];
    }
    atomicAdd(stats + 1, 1u);
    const bool same = (i1 == i2) && (fabsf(m1 - m2) <= 1e-2f);
    if (same) atomicAdd(stats + 7, 1u);
    else if (!(m2 < g[b].v)) atomicAdd(stats + 2, 1u);
  }
}
}  // namespace

namespace ops {

void cert_lo(const float* C, const bf16* x, const float* B, const StepIn* in, int R, int ncand, int vocab0, float* xn,
             comm::ArgMax* cand, uint8_t* mask, uint32_t* stats, float bscale, bool sampled, cudaStream_t s, int K) {
  attn::launch(k_cert_lo, dim3(ncand), dim3(1024), 0, s, false, C, x, B, R, vocab0, xn, cand, mask, stats, bscale, in,
               sampled, K);
}

void cert_mask(const float* C, const float* B, const float* xn, const comm::ArgMax* g, const StepIn* in, int R, int ncand,
               int vocab0, float* logits, uint8_t* mask, uint32_t* stats, int force, bool sampled, float delta_scale,
               cudaStream_t s) {
  attn::launch(k_cert_mask, dim3(ncand), dim3(1024), 0, s, false, C, B, xn, g, R, logits, mask, stats, force, in, vocab0,
               sampled, delta_scale);
}

}  // namespace ops

ops::CertSample Model::Impl::cert_sample_ctx(cudaGraphConditionalHandle h_fb, bool has_hfb, bool fb_switch) const {
  ops::CertSample cs{};
  if (!cert.on) return cs;
  cs.active = cert.active;
  cs.clog = cert.clog;
  cs.B = cert.B;
  cs.xn = cert.xn;
  cs.mask = cert.mask;
  cs.gcand = cert.gcand;
  cs.fb_flag = cert.fb_flag;
  cs.stats = cert.stats;
  cs.h_fb = h_fb;
  cs.has_hfb = has_hfb;
  cs.fb_switch = fb_switch;
  return cs;
}

void Model::Impl::cert_head_fallback(int max_r, bool force_r16) {
  if (cert_reuse_hfin())
    dsk::gemv_bf16x_masked(hfin, max_r, head, kVocabPart, kDim, logits, chead, cert.mask, st, 1, &in_d->rows, force_r16);
  else
    dsk::gemv_bf16x_norm_masked(yraw, norm_w, kNormEps, max_r, head, kVocabPart, kDim, logits, chead, cert.mask, st, 1,
                                &in_d->rows, force_r16);
}

void Model::Impl::cert_head(int R) {
  if (R > kCertRows) die("model: a certified body of %d rows", R);
  const int cr = R <= dsk::kLowRows ? dsk::kLowRows : kCertRows;
  dsk::rmsnorm(yraw, norm_w, R, kDim, kNormEps, hfin, nullptr, nullptr, st, 32 * chead.wn * chead.wk);
  dsk::gemv_fp8w_f32(hfin, R, cert.h8, cert.h8s, kVocabPart, kDim, cert.clog, dsk::GemvCfg{2, 1, 8}, st);
  ops::cert_lo(cert.clog, hfin, cert.B, in_d, R, cr, kVocabPart * rank, cert.xn, cert.cand, cert.mask, cert.stats,
               cert.bscale, cert.sampled, st);
  comm::argmax_rows(ch, cert.cand, cert.gcand, cr, st);  // COLLECTIVE: each row's threshold over the ranks
  ops::cert_mask(cert.clog, cert.B, cert.xn, cert.gcand, in_d, R, cr, kVocabPart * rank, logits, cert.mask, cert.stats,
                 cert.force, cert.sampled, cert.delta_scale, st);
  if (cert_reuse_hfin())
    dsk::gemv_bf16x_masked(hfin, R, head, kVocabPart, kDim, logits, chead, cert.mask, st);
  else
    dsk::gemv_bf16x_norm_masked(yraw, norm_w, kNormEps, R, head, kVocabPart, kDim, logits, chead, cert.mask, st);
  if (cert.check) {
    dsk::gemv_bf16x_norm(yraw, norm_w, kNormEps, R, head, kVocabPart, kDim, cert.logits2, nullptr, chead, st);
    attn::launch(k_cert_check, dim3(cr), dim3(1024), 0, st, false, (const float*)logits, (const float*)cert.logits2,
                 (const float*)cert.clog, (const float*)cert.B, (const float*)cert.xn, R, (const uint8_t*)cert.mask,
                 cert.stats, (const comm::ArgMax*)cert.gcand, (const ops::StepIn*)in_d, kVocabPart * rank, cert.sampled);
  }
}

void Model::Impl::cert_head_wide(int R) {
  if (R < 1 || R > kMaxRows) die("model: wide certified head of %d rows", R);
  const int R_even = (R + 1) & ~1;
  const int G = (R + 15) / 16;
  // Reuse dead post-layer-39 scratch buffer q (kMaxRows * kQ * 2 = 1 MiB >= 359 KB for R <= 64).
  uint8_t* sc_base = reinterpret_cast<uint8_t*>(q);
  CertWorkMeta* meta = reinterpret_cast<CertWorkMeta*>(sc_base);
  uint64_t* g64_mask = reinterpret_cast<uint64_t*>(sc_base + 256);
  int* active_tiles = reinterpret_cast<int*>(sc_base + 4352);
  uint8_t* yq1 = sc_base + 20736;
  uint8_t* ys1 = yq1 + (((size_t)R * kDim + 255) & ~(size_t)255);
  const bool use_2t = (R <= 64);
  const bool allow_skip = !cert.check;

  if (use_2t) {
    k_rmsnorm_5120_cert_fp8_2t<<<R, 320, 0, st>>>(yraw, norm_w, R, kNormEps, cert.bscale, hfin, yq, ys, yq1, ys1,
                                                  cert.xn, cert.xd);
    CUDA_CHECK(cudaGetLastError());
  } else {
    dsk::rmsnorm_5120_cert_fp8(yraw, norm_w, R, kNormEps, cert.bscale, hfin, yq, ys, cert.xn, cert.xd, st);
  }
  attn::launch(k_cert_wide_init, dim3(1), dim3(512), 0, st, false, (const float*)cert.xn, (const float*)cert.xd, R,
               R_even, (const ops::StepIn*)in_d, cert.sampled, cert.force, allow_skip, cert.wrow,
               cert.cand64, cert.mask2d, g64_mask, meta, cert.stats);
  float* clog_p = cert.check ? cert.clog : nullptr;
  if (use_2t) {
    constexpr int BM = 64, BN = 64, WM = 32, WN = 32, STG = 3;
    k_gemm_fp8_cert_coarse_w4b<BM, BN, WM, WN, STG, true>
        <<<dim3((R + BM - 1) / BM, kVocabPart / BN), (BM / WM) * (BN / WN) * 32, STG * (2 * BM + BN) * 64, st>>>(
            yq, ys, yq1, ys1, R, cert.h8, cert.h8s, kVocabPart, kDim, kVocabPart * rank, cert.B, cert.Bw8, cert.wrow,
            meta, cert.cand64, cert.htile, clog_p);
  } else {
    constexpr int BM = 128, BN = 64, WM = 32, WN = 32, STG = 3;
    k_gemm_fp8_cert_coarse_w4b<BM, BN, WM, WN, STG, false>
        <<<dim3((R + BM - 1) / BM, kVocabPart / BN), (BM / WM) * (BN / WN) * 32, STG * (BM + BN) * 64, st>>>(
            yq, ys, nullptr, nullptr, R, cert.h8, cert.h8s, kVocabPart, kDim, kVocabPart * rank, cert.B, cert.Bw8,
            cert.wrow, meta, cert.cand64, cert.htile, clog_p);
  }
  CUDA_CHECK(cudaGetLastError());
  attn::launch(k_cert_wide_unpack, dim3(1), dim3(512), 0, st, false, (const uint64_t*)cert.cand64, cert.cand, R_even);
  comm::argmax_rows(ch, cert.cand, cert.gcand, R_even, st);
  attn::launch(k_cert_mask_wide, dim3(G * 4), dim3(256), 0, st, false, (const float*)cert.htile,
               (const comm::ArgMax*)cert.gcand, (const dsk::CertWideRow*)cert.wrow, (const CertWorkMeta*)meta, R,
               logits, cert.mask2d);
  k_cert_compact_wide<<<1, 512, 0, st>>>(cert.mask2d, R, active_tiles, g64_mask, meta);
  k_cert_bf16x_sparse<<<192, 256, 0, st>>>(hfin, R, head, kVocabPart, kDim, cert.mask2d, active_tiles, meta, logits);
  k_cert_bf16x_dense64<<<dim3((R + 127) / 128, kVocabPart / 64), 256, 0, st>>>(
      hfin, R, head, kVocabPart, kDim, cert.mask2d, g64_mask, meta, logits);
  CUDA_CHECK(cudaGetLastError());
  if (cert.check) {
    for (int r0 = 0; r0 < R; r0 += 64) {
      const int m = std::min(64, R - r0);
      dsk::gemv_bf16_norm_rows(yraw + (size_t)r0 * kDim, norm_w, kNormEps, m, head, head_coded, kVocabPart, kDim,
                               cert.logits2 + (size_t)r0 * kVocabPart, chead, st, nullptr);
    }
    attn::launch(k_cert_check_wide, dim3(R), dim3(1024), 0, st, false, (const float*)logits, (const float*)cert.logits2,
                 R, (const uint64_t*)cert.mask2d, cert.stats, (const comm::ArgMax*)cert.gcand, (const ops::StepIn*)in_d,
                 kVocabPart * rank, cert.sampled);
  }
}

// The bound of every vocabulary row of this rank's slice, from the raw bf16 head and its FP8 copy (bind_spec, before the
// head is coded): B[v] = 1.001 (||w_v - w8_v|| + K 2^-21 (||w_v|| + ||w8_v||)). Then |exact kernel's logit - FP8 kernel's|
// <= ||x|| B[v]: Cauchy-Schwarz on the residual, and each kernel's fp32 sums within K 2^-21 sum |w x| of the true dot.
void Model::Impl::cert_setup(const uint8_t* head_raw, const uint8_t* q, const uint8_t* s) {
  const char* e = getenv("DSGB10_CERT");
  const int cert_mode = e ? atoi(e) : 0;
  if (cert_mode == 0) return;
  if (getenv("DSGB10_RELAX") || getenv("DSGB10_RELAX_P")) die("model: DSGB10_CERT with a relaxed accept");
  const char* we = getenv("DSGB10_WIDE_CERT");
  cert.wide = we ? (atoi(we) != 0) : false;  // opt-in until A/B proven
  double* acc = dalloc<double>((size_t)3 * kVocabPart);
  CUDA_CHECK(cudaMemsetAsync(acc, 0, (size_t)3 * kVocabPart * 8, st));
  dspark::head_fp8_bound(head_raw, q, s, acc, st);
  sync();
  std::vector<double> h((size_t)3 * kVocabPart);
  CUDA_CHECK(cudaMemcpy(h.data(), acc, h.size() * 8, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(acc));
  std::vector<float> B(kVocabPart), Bw8(kVocabPart);
  double sum = 0, mx = 0;
  for (int v = 0; v < kVocabPart; ++v) {
    const double b = 1.001 * (std::sqrt(h[3 * v]) + kDim * 0x1p-21 * (std::sqrt(h[3 * v + 1]) + std::sqrt(h[3 * v + 2])));
    const double b8 = 1.001 * (1.0 + kDim * 0x1p-21) * std::sqrt(h[3 * v + 2]);
    B[v] = std::nextafter((float)b, INFINITY);
    Bw8[v] = std::nextafter((float)b8, INFINITY);
    sum += b, mx = std::max(mx, b);
  }
  cert.B = dalloc<float>(kVocabPart);
  CUDA_CHECK(cudaMemcpy(cert.B, B.data(), (size_t)kVocabPart * 4, cudaMemcpyHostToDevice));
  cert.h8 = q, cert.h8s = s;
  const int cap_rows = cert.wide ? kMaxRows : kCertRows;
  cert.check = getenv("DSGB10_CERT_CHECK") && atoi(getenv("DSGB10_CERT_CHECK")) != 0;
  cert.clog = dalloc<float>((size_t)(cert.wide && cert.check ? kMaxRows : kCertRows) * kVocabPart);
  cert.xn = dalloc<float>(cap_rows);
  cert.cand = dalloc<comm::ArgMax>(cap_rows);
  cert.gcand = dalloc<comm::ArgMax>(cap_rows);
  cert.mask = dalloc<uint8_t>(kCertCtas);
  cert.stats = dalloc<uint32_t>(8);
  cert.active = dalloc<uint32_t>(1);
  cert.fb_flag = dalloc<uint32_t>(1);
  CUDA_CHECK(cudaMemset(cert.stats, 0, 32));
  CUDA_CHECK(cudaMemset(cert.active, 0, 4));
  CUDA_CHECK(cudaMemset(cert.fb_flag, 0, 4));
  CUDA_CHECK(cudaMemset(cert.mask, 0, kCertCtas));
  if (cert.wide) {
    cert.Bw8 = dalloc<float>(kVocabPart);
    CUDA_CHECK(cudaMemcpy(cert.Bw8, Bw8.data(), (size_t)kVocabPart * 4, cudaMemcpyHostToDevice));
    cert.xd = dalloc<float>(kMaxRows);
    cert.wrow = dalloc<dsk::CertWideRow>(kMaxRows);
    cert.cand64 = dalloc<uint64_t>(kMaxRows);
    cert.htile = dalloc<float>((size_t)kMaxRows * kCertWideTiles);
    cert.mask2d = dalloc<uint64_t>(kCertWideTiles);
  }
  if (cert.check) cert.logits2 = dalloc<float>((size_t)cap_rows * kVocabPart);
  cert.force = getenv("DSGB10_CERT_FORCE") ? atoi(getenv("DSGB10_CERT_FORCE")) : 0;
  cert.bscale = getenv("DSGB10_CERT_BSCALE") ? (float)atof(getenv("DSGB10_CERT_BSCALE")) : 1.f;
  if (!(cert.bscale >= 1.f)) die("model: DSGB10_CERT_BSCALE below 1");
  cert.delta_scale = getenv("DSGB10_CERT_DELTA") ? (float)atof(getenv("DSGB10_CERT_DELTA")) : 0.f;
  if (cert.delta_scale < 0.f) die("model: DSGB10_CERT_DELTA below 0");
  cert.on = true;
  cert.sampled = cert_mode >= 2;
  std::fprintf(stderr, "cert: rank %d: certified head on (mode %d, FP8 coarse read; wide %d; delta %.1f; reuse_hfin %d; bound mean %.4f max %.4f; check %d force %d bscale %g)\n",
               rank, cert_mode, (int)cert.wide, cert.delta_scale, (int)cert_reuse_hfin(), sum / kVocabPart, mx,
               (int)cert.check, cert.force, cert.bscale);
}

void Model::Impl::forward_body(int R, int ctx, uint32_t flags, Sink* sink, int pos0) {
  const bool lead = rank == 0 && sink;
  const bool inj = flags & kFlagInject, sub_in = flags & kFlagInjectSub, dumps = (flags & kFlagDump) && lead;
  ops::embed(embed, tok_d, R, x, pm[0], st);
  // Each sublayer starts from yraw, its input collapsed by the pre mix but not yet normed: the
  // all-reduce kernel ending the previous sublayer makes it; here only where the stream changed since.
  for (int L = opt.first_layer; L < opt.n_layers; ++L) {
    bool fresh = L == opt.first_layer;
    if (inj && L > 0) {  // golden block inputs
      inject(sink, L, "x", pos0, R, x, kHcDim * 2);
      inject(sink, L, "pre_mix", pos0, R, pm[L & 1], kHc * 4);
      fresh = true;
    }
    if (engram_layer(L) && store) {
      engram_apply(L, R);
      if (dumps) dump(sink, L, "engram_out", pos0, R, x, kHcDim * 2);
      fresh = true;
    }
    if (mh_on && L >= kSpecLayer0) spec_hidden(L, R);  // DSpark's main_hidden: the layer's input stream
    if (fresh) attn::hc_pre(U(x), pm[L & 1], R, nullptr, U(yraw), nullptr, st);
    attention(L, R, ctx, dumps, sub_in, sink, pos0);
    ffn(L, R, dumps, sink, pos0);
    if (glp_active && glp.has_layer(L)) {
      const bool engr = L + 1 < kLayers && engram_layer(L + 1) && store;
      glp_project_4copy(x, engr ? nullptr : yraw, engr ? nullptr : pm[(L+1)&1], R,
                        glp.dir(L), glp.alpha, in_d, st);
    }
  }
  if (sc) join(sc);
}

void Model::Impl::forward_head(int R, bool use_cert, uint32_t flags, Sink* sink, int pos0) {
  const bool lead = rank == 0 && sink;
  const bool dumps = (flags & kFlagDump) && lead;
  // final norm (fused into the vocab-split head; yraw is the final collapse) and the sampling
  if (dumps) {
    dsk::rmsnorm(yraw, norm_w, R, kDim, kNormEps, hfin, nullptr, nullptr, st);
    dump(sink, -1, "final_pre_norm", pos0, R, yraw, kDim * 2);
    dump(sink, -1, "final_hidden", pos0, R, hfin, kDim * 2);
  }
  // wide64: DSGB10_HEADG (default on; 0: off) runs a wide step's head in one read of the weights (the coded-head
  // GEMM, dsk::gemv_bf16_norm_rows: the same bits as the 16-row groups below)
  static const bool headg = !getenv("DSGB10_HEADG") || atoi(getenv("DSGB10_HEADG")) != 0;
  static const bool wide_dense64 = getenv("DSGB10_WIDE_HEAD_DENSE64") && atoi(getenv("DSGB10_WIDE_HEAD_DENSE64")) != 0;
  if (use_cert) cert_head(R);  // stack4: certified head (greedy, untruncated Gumbel, Mode-2 top-p; R <= 16)
  else if (R > kDecodeRows && R <= 128 && cert.on && cert.wide && head_coded && !dumps && !(flags & kFlagLogits) && !detail::g_xbody)
    cert_head_wide(R);  // Wide CERT=2 exact 2D-masked LM-head pruning (R=17..128)
  else if (R > kDecodeRows && (R > 128 || wide_dense64) && head_coded && !dumps && !(flags & kFlagLogits) && !detail::g_xbody) {
    dsk::rmsnorm(yraw, norm_w, R, kDim, kNormEps, hfin, nullptr, nullptr, st, 0);
    k_cert_bf16x_dense64<<<dim3((R + 127) / 128, kVocabPart / 64), 256, 0, st>>>(
        hfin, R, head, kVocabPart, kDim, nullptr, nullptr, nullptr, logits);
    CUDA_CHECK(cudaGetLastError());
  } else if (R > kDecodeRows && headg) {
    static const bool headpre = getenv("DSGB10_HEADG") && atoi(getenv("DSGB10_HEADG")) >= 2;
    // hfin [rows][kDim] is otherwise only the dumps' final_hidden
    for (int r0 = 0; r0 < R; r0 += 64) {
      const int m = std::min(64, R - r0);
      dsk::gemv_bf16_norm_rows(yraw + (size_t)r0 * kDim, norm_w, kNormEps, m, head, head_coded, kVocabPart, kDim,
                               logits + (size_t)r0 * kVocabPart, chead, st,
                               headpre && !dumps ? hfin + (size_t)r0 * kDim : nullptr);
    }
  } else
  for (int r0 = 0, hg = R > dsk::kLowRows && R <= kDecodeRows && (r16_exact() & 32) ? dsk::kLowRows : kDecodeRows; r0 < R; r0 += hg) {  // wide64: the head GEMVs in groups of kDecodeRows rows (exact: of 8)
    const int m = std::min(hg, R - r0);
    const bf16* hin = yraw + (size_t)r0 * kDim;
    float* lo = logits + (size_t)r0 * kVocabPart;
    if (head_coded) dsk::gemv_bf16x_norm(hin, norm_w, kNormEps, m, head, kVocabPart, kDim, lo, nullptr, chead, st);
    else dsk::gemv_bf16_norm(hin, norm_w, kNormEps, m, head, kVocabPart, kDim, lo, nullptr, chead, st);
  }
  if (flags & kFlagLogits) {
    comm::allgather(ch, logits, lgath, (size_t)R * kVocabPart * 4, st);
    if (lead) {
      sync();
      std::vector<float> g((size_t)kRanks * R * kVocabPart), full((size_t)R * kVocab);
      CUDA_CHECK(cudaMemcpy(g.data(), lgath, g.size() * 4, cudaMemcpyDeviceToHost));
      for (int r = 0; r < kRanks; ++r)
        for (int p = 0; p < R; ++p)
          std::memcpy(&full[(size_t)p * kVocab + (size_t)r * kVocabPart], &g[((size_t)r * R + p) * kVocabPart],
                      kVocabPart * 4);
      sink->logits(pos0, R, full.data());
    }
  }
}

void Model::Impl::forward_rows(int R, int ctx, uint32_t flags, Sink* sink, int pos0) {
  const bool lead = rank == 0 && sink;
  const bool dumps = (flags & kFlagDump) && lead;
  const bool use_cert = cert_cap || (R <= kCertRows && cert.on && head_coded && !dumps &&
                                     !(flags & kFlagLogits) && !detail::g_xbody);
  const float saved_delta = cert.delta_scale;
  if (!cert_cap) cert.delta_scale = 0.f;  // Mode 0/1 self-certified; top_p<1 auto-runs all CTAs without needing h_fb
  forward_body(R, ctx, flags, sink, pos0);
  forward_head(R, use_cert, flags, sink, pos0);
  cert.delta_scale = saved_delta;
}

// ---- Model ----------------------------------------------------------------------------------------

Model::Model(int rank, const Options& opt) : d_(std::make_unique<Impl>(rank, opt)) {}
Model::~Model() = default;
void Model::bind(dsw::WeightFile& wf, comm::Ring& ring) { d_->bind(wf, ring); }
void Model::bind_ring2(comm::Ring& ring) { d_->ch2 = ring.dev(), d_->has_ch2 = true; }
size_t Model::code_head(int* raw_tiles) { return d_->code_head(raw_tiles); }
void Model::use_slot(int s) { d_->use_slot(s); }
int Model::slot() const { return d_->cur_slot; }
int Model::slots() const { return d_->nslots; }
int Model::slot_ctx(int s) const { return d_->slot_ctx_[s]; }
void Model::set_engram(const engram::HashMap* map, engram::Store* store) {
  d_->emap = map;
  d_->store = store;
}
uint64_t Model::launch(int R, int pos0, const int32_t* tokens, const Sampling& sp, uint32_t flags, Sink* sink) {
  return d_->launch(R, pos0, tokens, sp, flags, sink);
}
void Model::engram_late(int pos0, int R, const int32_t* tokens) { d_->engram_late(pos0, R, tokens); }
uint64_t Model::launch_batch(const Batch& b) { return d_->launch_batch(b); }
void Model::engram_late_batch(const int32_t* tokens) { d_->engram_late_batch(tokens); }
void Model::engram_late_rows(int R, const int32_t* tokens, const int32_t* pos, const int32_t* slot) {
  d_->engram_late_rows(R, tokens, pos, slot);
}
void Model::engram_prefetch_tokens(int slot, int pos0, const int32_t* tokens, int n) {
  d_->engram_prefetch_tokens(slot, pos0, tokens, n);
}
const SampleOut& Model::wait(uint64_t n) { return d_->wait(n); }
void Model::set_ctl(uint32_t v) { __atomic_store_n(d_->ctl_h, v, __ATOMIC_RELEASE); }
void Model::step(const Ctl& c, int32_t* sampled, Sink* sink) {
  Sampling sp;
  sp.temperature = c.temperature;
  sp.seed = c.seed;
  const SampleOut& o = d_->wait(d_->launch(c.rows, c.pos0, c.tokens, sp, c.flags, sink));
  for (int r = 0; r < c.rows; ++r) sampled[r] = o.row[r].token;
}
void Model::reset() {
  d_->hist.clear();
  d_->reset_cur_slot_max_ksc();
  if (d_->tetris_on && d_->tetris_states)
    CUDA_CHECK(cudaMemsetAsync(d_->tetris_states + d_->cur_unit, 0, sizeof(tetris::TetrisSlotState), d_->st));
}
void Model::set_images(int n, const int32_t* lo, const int32_t* hi, const uint16_t* rows) {
  Impl& I = *d_;
  I.img_span.clear(), I.img_row0.clear();
  size_t total = 0;
  for (int i = 0; i < n; ++i) {
    if (hi[i] <= lo[i] || lo[i] < 0 || (i && lo[i] < hi[i - 1])) die("model: image span %d [%d, %d)", i, lo[i], hi[i]);
    I.img_span.emplace_back(lo[i], hi[i]), I.img_row0.push_back(total), total += hi[i] - lo[i];
  }
  if (!n) return;
  if (total > I.img_cap) {
    I.drain();  // a chunk in flight may still read the old buffer
    if (I.img_rows) CUDA_CHECK(cudaFreeHost(I.img_rows));
    I.img_cap = std::max(total, (size_t)2048);
    I.img_rows = detail::halloc<uint16_t>(I.img_cap * kDim);
  }
  I.drain();
  std::memcpy(I.img_rows, rows, total * kDim * 2);
}
void Model::set_pos_stride(int stride, int group) {
  d_->pos_stride = std::max(1, stride);
  d_->pos_group = std::max(1, group);
}

void Model::set_route_shift(int shift, int group) {
  group = std::max(1, group);
  if (shift == d_->route_shift && group == d_->route_group) return;
  CUDA_CHECK(cudaDeviceSynchronize());
  for (auto& g : d_->graphs) CUDA_CHECK(cudaGraphExecDestroy(g.second));
  d_->graphs.clear();
  d_->route_shift = shift;
  d_->route_group = group;
}
float Model::last_gpu_ms() const {
  const int slot = (int)(d_->last_n % ops::kOutSlots);
  CUDA_CHECK(cudaEventSynchronize(d_->ev_end[slot]));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, d_->ev_beg[slot], d_->ev_end[slot]));
  return ms;
}
void Model::prefill_split(float ms[4]) const {
  CUDA_CHECK(cudaEventSynchronize(d_->ev_pf[4]));
  for (int i = 0; i < 4; ++i) CUDA_CHECK(cudaEventElapsedTime(&ms[i], d_->ev_pf[i], d_->ev_pf[i + 1]));
}
void Model::mark(int i) { CUDA_CHECK(cudaEventRecord(d_->ev_mark[i], d_->st)); }
float Model::mark_ms(int i, int j) const {
  CUDA_CHECK(cudaEventSynchronize(d_->ev_mark[j]));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, d_->ev_mark[i], d_->ev_mark[j]));
  return ms;
}
float Model::last_logit(int r) const { return d_->out_h[d_->last_n % ops::kOutSlots].row[r].value; }
int Model::graph_count() const { return (int)d_->graphs.size(); }
bool Model::cert_stats(uint32_t out[8]) const {
  if (!d_->cert.on) return false;
  CUDA_CHECK(cudaMemcpy(out, d_->cert.stats, 32, cudaMemcpyDeviceToHost));
  return true;
}
int Model::rank() const { return d_->rank; }
cudaStream_t Model::stream() const { return d_->st; }

}  // namespace model
