// Rank 0's commands and what every rank runs alike (cmd.h).
#include <cstdlib>
#include "dspark/dspark.h"
#include "server/cmd.h"

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include "common/check.h"
#include "model/batch_cost.h"
#include "model/nvtx.h"
#include "model/spec_batch.h"
#include "server/copy.h"

namespace srv {

std::vector<double> g_t_wait, g_t_late, g_t_launch;

// ---- copy drafts (server/copy.h) --------------------------------------------------------------------
namespace {
CopyCorpus g_corpus[model::kMaxSlots];         // each slot's prompt, kept between requests
std::vector<int32_t> g_pred[model::kMaxSlots];  // each slot's prediction
// slot's copy state for a run from `token` at pos0: the sequence before it is the model's history of the slot
// (every rank holds it whole with DSGB10_COPY: serve sends the prompt from position 0)
bool copy_init(model::Model& m, int slot, int pos0, int32_t token, CopySrc& s) {
  const std::vector<int32_t>& h = m.history(slot);
  if (slot < 0 || slot >= model::kMaxSlots || pos0 < 1 || (int)h.size() < pos0) return false;
  g_corpus[slot].set(h.data(), pos0);
  s.init(&g_corpus[slot], h.data(), pos0, token, g_pred[slot]);
  return true;
}
bool engram_pf_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("DSGB10_ENGRAM_PREFETCH");
    return v && *v && std::atoi(v) != 0;
  }();
  return on;
}
bool sched_pd_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("DSGB10_SCHED_PD");
    return !v || !*v || std::atoi(v) != 0;
  }();
  return on;
}
}  // namespace

void set_prediction(int slot, const int32_t* t, int n) {
  if (slot < 0 || slot >= model::kMaxSlots) return;
  g_pred[slot].assign(t, t + std::max(0, n));
}

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void pin_self(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  pthread_setaffinity_np(pthread_self(), sizeof set, &set);
}

Watchdog::Watchdog(int timeout_s, comm::Ring& ring) {
  th = std::thread([this, timeout_s, &ring] {
    while (!stop) {
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
      const double t = started;
      if (t > 0 && now_s() - t > timeout_s) {
        std::fprintf(stderr, "watchdog: step running for %d s, aborting\n%s\n", timeout_s, ring.describe().c_str());
        std::fflush(stderr);
        _exit(3);
      }
    }
  });
}

Watchdog::~Watchdog() {
  stop = true;
  th.join();
}

void apply_state(model::Model& m, const StateOp& o) {
  switch (o.op) {
    case kStSave: m.state_save(o.h, o.a, o.b); break;
    case kStSnapEnd: m.state_snap_end(o.h, o.a); break;
    case kStLoad: m.state_load(o.h, o.a); break;
    case kStRestore: m.state_restore(o.h, o.a); break;
    case kStRestoreEnd: m.state_restore_end(o.h); break;
    case kStDrop: m.state_drop(o.h, o.a); break;
    case kStFree: m.state_free(o.h); break;
    case kStCopySnaps: m.state_copy_snaps(o.h, o.a, o.b); break;
    case kStDropSnap: m.state_drop_snap(o.h, o.a); break;
    case kStSnap: m.state_snap(o.h, o.a); break;
    case kStSpill: m.state_spill(o.h); break;
    case kStUnspill: m.state_unspill(o.h); break;
    case kStKeep: m.state_keep((uint64_t)(uint32_t)o.a | (uint64_t)(uint32_t)o.b << 32); break;
    default: die("state: unknown operation %d", o.op);
  }
}

void apply_ops(model::Model& m, const Cmd& c) {
  if (c.slot >= 0) m.use_slot(c.slot);
  std::vector<int> pin;
  for (int i = 0; i < c.n_ops; ++i) {
    pin.push_back(c.ops[i].h);
    if (c.ops[i].op == kStCopySnaps) pin.push_back(c.ops[i].a);
  }
  if (c.handle >= 0) pin.push_back(c.handle);
  for (const int32_t h : c.live)
    if (h > 0) pin.push_back(h);
  m.state_pin(pin);
  for (int i = 0; i < c.n_ops; ++i) apply_state(m, c.ops[i]);
}

// 2-hop pipelined broadcast from rank 0 (0 -> {1->2, 3}): zero copies, 3x less wire traffic than allgather_host.
Cmd bcast(comm::Ring& ring, const Cmd& mine) {
  Cmd out = mine;
  ring.bcast_host(&out, sizeof(Cmd));
  return out;
}

void bcast_payload(comm::Ring& ring, void* data, size_t nbytes, int /*rank*/) {
  ring.bcast_host(data, nbytes);
}

model::Ctl to_ctl(const Cmd& c) {
  model::Ctl t{};
  t.op = model::kOpStep;
  t.rows = c.rows;
  t.pos0 = c.pos0;
  t.flags = c.flags;
  std::memcpy(t.tokens, c.tokens, sizeof t.tokens);
  t.temperature = c.sp.temperature;
  t.seed = (uint32_t)c.sp.seed;
  return t;
}

uint64_t run_prefill(model::Model& m, const Cmd& c) {
  const std::vector<int> snaps(c.snaps, c.snaps + c.n_snaps);
  const uint64_t n =
      m.prefill(c.pos0, c.rows, (c.flags & kPfSample) ? &c.sp : nullptr, c.handle, snaps, (c.flags & kPfCed) != 0, c.next,
                (c.sp.flags & model::kSampGlp) != 0);
  return n;
}

uint64_t run_rows(model::Model& m, const Cmd& c) {
  uint64_t n;
  if (m.spec()) {  // the rows go into the draft module's windows too
    model::SpecCfg sc;
    if (c.spec && c.spec_drafts > 0 && sched_pd_enabled()) {
      // Prime sp.ss[0] during the final kCmdRows step so a solo decode_one can start immediately with launch_verify.
      SpecRate rate{c.spec_tok, c.spec_ms};
      static const int solo_net = std::getenv("DSGB10_SOLO_NET") ? std::atoi(std::getenv("DSGB10_SOLO_NET")) : 0;
      static const float solo_lam_scale =
          std::getenv("DSGB10_SOLO_LAMBDA_SCALE") ? (float)std::atof(std::getenv("DSGB10_SOLO_LAMBDA_SCALE")) : 0.95f;
      static const float relax_thresh = [] {
        const char* v = std::getenv("DSGB10_RELAX_THRESH");
        return v ? (float)std::atof(v) : -1.f;
      }();
      static const float cf_alpha = std::getenv("DSGB10_CF_ALPHA") ? (float)std::atof(std::getenv("DSGB10_CF_ALPHA")) : 1.f;
      const bool rgate = relax_thresh >= 0.f && !(c.sp.temperature > 0.f);
      Cmd c_eff = c;
      if (!rgate && solo_net > 0 && c_eff.spec_gate == model::ops::kGateThresh && c_eff.spec_thresh < 0) {
        c_eff.spec_gate = solo_net == 1 ? model::ops::kGateNet
                          : solo_net == 2 ? model::ops::kGateRatio
                                          : model::ops::kGateMarginal;
      }
      sc.max_drafts = c_eff.spec_drafts;
      sc.pos_end = c_eff.limit > c.pos0 + c.rows ? c_eff.limit : c.pos0 + c.rows + 1;
      sc.gate = c_eff.spec_gate;
      std::copy(c_eff.spec_row_ms, c_eff.spec_row_ms + model::ops::kDrafts + 1, sc.step_ms);
      if (rgate) sc.thresh = relax_thresh;
      else sc.thresh = rate.thresh(c_eff) * (c_eff.spec_gate == model::ops::kGateNet ? solo_lam_scale : cf_alpha);
    } else {
      sc.max_drafts = 0;
      sc.pos_end = c.pos0 + c.rows + 1;
    }
    sc.force = c.spec_force;
    std::copy(c.spec_probe, c.spec_probe + model::ops::kDrafts, sc.probe);
    n = m.launch_spec(c.rows, c.pos0, c.tokens, c.sp, sc);
  } else {
    n = m.launch(c.rows, c.pos0, c.tokens, c.sp);
  }
  for (int i = 0; i < c.n_snaps; ++i) m.state_snap(c.handle, c.snaps[i]);
  return n;
}

void SpecRate::add(const Cmd& c, int emitted, int rows) {
  constexpr double a = 1.0 / 16;
  if (c.spec_gate != model::ops::kGateThresh) {
    if (ms == 0) ms = c.spec_row_ms[0];
    tok += a * (emitted - tok);
    ms += a * (c.spec_row_ms[std::clamp(rows - 1, 0, model::ops::kDrafts)] - ms);
    return;
  }
  if (ms == 0) ms = c.spec_cost[0] + c.spec_cost[2];
  tok += a * (emitted - tok);
  ms += a * (c.spec_cost[0] + (rows - 1) * c.spec_cost[1] + c.spec_cost[2] - ms);
}

float SpecRate::thresh(const Cmd& c) const {
  if (c.spec_gate != model::ops::kGateThresh) return (float)(tok / (ms > 0 ? ms : c.spec_row_ms[0]));
  if (c.spec_thresh >= 0) return c.spec_thresh;
  const double m = ms > 0 ? ms : c.spec_cost[0] + c.spec_cost[2];
  return (float)(tok / m * c.spec_cost[1]);
}

namespace {

// decode_loop with DSpark (cmd.h)
// cs (copy drafts, decode_loop): the request's copy state, fed every token; once `enter` tokens in a row repeat a
// source the loop ends with kEndSwitch, as a stop does (the request goes on in copy steps)
DecodeEnd spec_loop(model::Model& m, const Cmd& c, Watchdog& wd, const OnSample& on, CopySrc* cs = nullptr,
                    int enter = 0, int enter_after = 0) {
  constexpr int kD = model::ops::kDrafts;
  DecodeEnd e;
  e.written = c.pos0;
  // verify rows stay below pos_end: the tokens they emit stay within max_new and the context. As in
  // plain decode, the step after the last token still runs (up to `feed`), so the KV of every emitted
  // token is there for the session's next request.
  const int pos_end = (int)std::min<int64_t>(c.limit, (int64_t)c.pos0 + c.max_new);
  const int feed = std::min(pos_end, c.limit - 1);  // the last position a step may start at
  e.spec_tok = c.spec_tok, e.spec_ms = c.spec_ms;
  if (c.max_new < 1 || c.pos0 >= c.limit) {
    e.why = c.max_new < 1 ? kEndLength : kEndContext;
    return e;
  }
  SpecRate rate{c.spec_tok, c.spec_ms};
  static const int solo_net = std::getenv("DSGB10_SOLO_NET") ? std::atoi(std::getenv("DSGB10_SOLO_NET")) : 0;
  static const float solo_lam_scale =
      std::getenv("DSGB10_SOLO_LAMBDA_SCALE") ? (float)std::atof(std::getenv("DSGB10_SOLO_LAMBDA_SCALE")) : 0.95f;
  static const float relax_thresh_early = [] {
    const char* v = getenv("DSGB10_RELAX_THRESH");
    return v ? (float)atof(v) : -1.f;
  }();
  const bool rgate_early = relax_thresh_early >= 0.f && !(c.sp.temperature > 0.f);
  Cmd c_eff = c;
  if (!rgate_early && solo_net > 0 && c_eff.spec_gate == model::ops::kGateThresh && c_eff.spec_thresh < 0) {
    c_eff.spec_gate = solo_net == 1 ? model::ops::kGateNet
                      : solo_net == 2 ? model::ops::kGateRatio
                                      : model::ops::kGateMarginal;
  }
  model::SpecCfg cfg;
  cfg.max_drafts = c_eff.spec_drafts;
  cfg.pos_end = pos_end;
  cfg.gate = c_eff.spec_gate;
  std::copy(c_eff.spec_row_ms, c_eff.spec_row_ms + model::ops::kDrafts + 1, cfg.step_ms);
  // c1fast: DSGB10_RELAX_THRESH=T: a greedy one-session decode verifies drafts while survival >= T (fixed), the gate
  // that pairs with DSGB10_RELAX's relaxed accept (sample.cu); sampled requests and batch steps keep the default gate
  static const float relax_thresh = [] {
    const char* v = getenv("DSGB10_RELAX_THRESH");
    return v ? (float)atof(v) : -1.f;
  }();
  const bool rgate = relax_thresh >= 0.f && !(c.sp.temperature > 0.f);
  // stack4: DSGB10_CF_ALPHA=A scales the one-session gate's threshold (the confidence MLP's calibration differs from the
  // shipped head's; a threshold only decides which drafts are verified, never a token)
  static const float cf_alpha = getenv("DSGB10_CF_ALPHA") ? (float)atof(getenv("DSGB10_CF_ALPHA")) : 1.f;
  auto gate_of = [&] {
    if (rgate) return relax_thresh;
    const float sc = c_eff.spec_gate == model::ops::kGateNet ? solo_lam_scale : cf_alpha;
    return rate.thresh(c_eff) * sc;
  };
  auto verify = [&](int bound) {
    cfg.thresh = gate_of();
    e.gate(cfg.thresh);
    return m.launch_verify(c.sp, cfg, std::min(bound, c.limit - 1));
  };
  std::vector<int32_t> toks{c.tokens[0]};  // tok_0, tok_1, ...: positions pos0, pos0 + 1, ...
  int next_snap = c.snap_every > 0 ? (c.pos0 / c.snap_every + 1) * c.snap_every : INT32_MAX;
  cfg.thresh = gate_of();
  e.gate(cfg.thresh);
  static FILE* const slog = [] {
    const char* v = getenv("DSGB10_STEP_LOG");
    return v && *v ? std::fopen(v, "a") : (FILE*)nullptr;
  }();
  static FILE* const mhf = [&] {  // stack4 (DSGB10_MH_DUMP=DIR on the rank that holds the pinned ring): DIR/mh.bin
    const char* v = getenv("DSGB10_MH_DUMP");
    if (!v || !*v || !m.mh_dump(0)) return (FILE*)nullptr;
    std::string p = v;
    if (p.rfind("~/", 0) == 0 && getenv("HOME")) p = std::string(getenv("HOME")) + p.substr(1);
    return std::fopen((p + "/mh.bin").c_str(), "ab");
  }();
  if (mhf) {
    const int32_t hd[4] = {-1, c.pos0, c.max_new, 0};
    std::fwrite(hd, 4, 4, mhf);
  }
  const bool verify_first =
      sched_pd_enabled() && (c.flags & kDecVerifyFirst) != 0 && c.rows >= 1 && c.rows <= model::kDecodeRows;
  std::vector<int32_t> slog_in{c.tokens[0]};
  if (verify_first) slog_in.assign(c.tokens, c.tokens + c.rows);
  if (slog) std::fprintf(slog, "{\"req\":1,\"pos0\":%d,\"max_new\":%d,\"temp\":%.3f,\"n_top\":%d}\n", c.pos0, c.max_new, c.sp.temperature, c.sp.n_top);
  uint64_t first = 0;
  int launched = 1, prev_rows = 1;
  if (verify_first) {
    prev_rows = c.rows;
    first = verify(c.pos0 + c.rows - 1);
    m.engram_late(c.pos0, c.rows, c.tokens);
  } else {
    first = m.launch_spec(1, c.pos0, c.tokens, c.sp, cfg);
  }
  const bool sw_on = cs && CopyKnobs::get().sw;  // copy drafts
  bool sw_wait = false;
  // Note on early verified publish: solo S=1 (spec_loop) executes spec_graph (model/spec.cu), which publishes
  // SampleOut::seq directly in k_spec_next with no separate ver_seq_h signal; early verified streaming runs in
  // spec_batch_loop (spec_batch_graph) below.
  auto prefetch_draft_tail = [&](const model::SampleOut& o) {
    if (!engram_pf_enabled()) return;
    // Non-blocking Engram RowCache warm for DSpark predicted draft tail beyond gated next_rows.
    // Runs immediately after engram_late() updated hist[.. next_pos0 + next_rows - 1], with zero duplicate keys.
    const int cap = std::min(kD, dspark::draft_rows());
    if (o.next_rows < 1 || o.next_rows > cap || o.next_pos0 < 0 || o.next_pos0 + o.next_rows >= c.limit) return;
    int32_t pf_tok[kD];
    int pn = 0;
    for (int j = o.next_rows - 1; j < cap && o.next_pos0 + o.next_rows + pn < c.limit; ++j) {
      const int32_t dt = o.drafts[j];
      if (dt < 0 || dt >= model::kVocab) break;
      pf_tok[pn++] = dt;
    }
    if (pn > 0) m.engram_prefetch_tokens(m.slot(), o.next_pos0 + o.next_rows, pf_tok, pn);
  };
  const int step0_rows = verify_first ? c.rows : 1;
  if (c.ahead && c.pos0 + step0_rows <= feed) verify(c.pos0 + step0_rows + (model::kDecodeRows - 1)), ++launched;
  for (int i = 0;; ++i) {
    wd.started = now_s();
    const model::SampleOut& o = m.wait(first + i);
    wd.started = 0;
    g_t_wait.push_back(now_s());
    if (i + 1 < launched) {
      m.engram_late(o.next_pos0, o.next_rows, o.next_tok);  // step i + 1's rows
      prefetch_draft_tail(o);
    }
    if (mhf) {  // stack4: the step's rows of main_hidden
      const int32_t hd[4] = {i, o.pos0, o.step_rows, o.rows};
      std::fwrite(hd, 4, 4, mhf);
      std::fwrite(m.mh_dump(first + i), 2 * 15360, (size_t)std::max(0, std::min(o.step_rows, 8)), mhf);
    }
    if (slog) {  // stack4 (DSGB10_STEP_LOG, measurement only): every row's sample, the rejected rows' too
      std::fprintf(slog, "{\"i\":%d,\"p\":%d,\"R\":%d,\"n\":%d,\"in\":[", i, o.pos0, o.step_rows, o.rows);
      for (size_t j = 0; j < slog_in.size(); ++j) std::fprintf(slog, "%s%d", j ? "," : "", slog_in[j]);
      std::fprintf(slog, "],\"out\":[");
      for (int j = 0; j < o.step_rows; ++j) std::fprintf(slog, "%s%d", j ? "," : "", o.row[j].token);
      std::fprintf(slog, "],\"lp\":[");
      for (int j = 0; j < o.step_rows; ++j) std::fprintf(slog, "%s%.4f", j ? "," : "", o.row[j].logprob);
      std::fprintf(slog, "],\"np\":%d,\"nt\":[", o.next_pos0);
      for (int j = 0; j < o.next_rows; ++j) std::fprintf(slog, "%s%d", j ? "," : "", o.next_tok[j]);
      std::fprintf(slog, "],\"d\":[");
      for (int j = 0; j < kD; ++j) std::fprintf(slog, "%s%d", j ? "," : "", o.drafts[j]);
      std::fprintf(slog, "],\"s\":[");
      for (int j = 0; j < kD; ++j) std::fprintf(slog, "%s%.5f", j ? "," : "", o.survival[j]);
      std::fprintf(slog, "]");
      static const bool slog_cf = getenv("DSGB10_CF_MLP") != nullptr;
      if (slog_cf) {
        std::fprintf(slog, ",\"cf\":[");
        for (int j = 0; j < 15; ++j) std::fprintf(slog, "%s%.4f", j ? "," : "", o.cf[j]);
        std::fprintf(slog, "]");
      }
      if (c.sp.n_top > 0) {
        std::fprintf(slog, ",\"ti\":[");
        for (int j = 0; j < o.step_rows; ++j) {
          std::fprintf(slog, "%s[", j ? "," : "");
          for (int k = 0; k < c.sp.n_top; ++k) std::fprintf(slog, "%s%d", k ? "," : "", o.top_id[j][k]);
          std::fprintf(slog, "]");
        }
        std::fprintf(slog, "],\"tl\":[");
        for (int j = 0; j < o.step_rows; ++j) {
          std::fprintf(slog, "%s[", j ? "," : "");
          for (int k = 0; k < c.sp.n_top; ++k) std::fprintf(slog, "%s%.3f", k ? "," : "", o.top_lp[j][k] > -1e30f ? o.top_lp[j][k] : -99.f);
          std::fprintf(slog, "]");
        }
        std::fprintf(slog, "]");
      }
      std::fprintf(slog, "}\n");
      slog_in.assign(o.next_tok, o.next_tok + std::max(0, std::min<int>(o.next_rows, model::kMaxRows)));
    }
    g_t_late.push_back(now_s());
    e.written = std::max(e.written, o.pos0 + std::max(o.step_rows, o.rows + dspark::draft_rows()));  // blk7: the block's rows
    if (i > 0 || verify_first) {
      ++e.vsteps, e.verified += o.step_rows - 1, e.accepted += o.rows - 1;
      ++e.rows_hist[std::clamp(o.step_rows - 1, 0, model::kDecodeRows - 1)];
    }
    if (i > 4)  // the step before (done; past the graphs' captures): its GPU time by its rows
      e.gpu_ms[prev_rows] += m.gpu_ms(first + i - 1), ++e.gpu_n[prev_rows];
    prev_rows = o.step_rows;
    rate.add(c_eff, o.rows, o.step_rows);
    e.spec_tok = rate.tok, e.spec_ms = rate.ms;
    // the tokens it emits, until a stop
    const uint32_t cancel_mask = sched_pd_enabled() ? ~kCtlPause : ~0u;
    bool stop = false;
    int u = 0;
    for (int j = 0; j < o.rows && !stop; ++j) {
      const int32_t t = o.row[j].token;
      if (on) on(e.sampled, o, j);
      ++e.sampled, ++u;
      toks.push_back(t);
      if (cs) cs->feed(t);
      if (o.ctl & cancel_mask) stop = true, e.why = kEndCancel;
      for (int k = 0; !stop && k < c.n_stop; ++k)
        if (t == c.stop[k]) stop = true, e.why = kEndStop;
      if (!stop && e.sampled >= c.max_new) stop = true, e.why = kEndLength;
    }
    if (!stop && sched_pd_enabled() && (o.ctl & kCtlPause)) stop = true, e.why = kEndPause;
    if (!stop && o.next_pos0 >= pos_end) stop = true, e.why = kEndContext;
    if (!stop && cs && e.sampled >= enter_after && cs->ready(enter)) {
      // copy drafts (DSGB10_COPY_SW): the step queued behind this one runs and its tokens count; the change comes after it
      // (if the source still matches then), with nothing queued
      if (sw_on && i + 1 < launched) sw_wait = true;
      else stop = true, e.why = kEndSwitch;
    } else {
      sw_wait = false;
    }
    // positions o.pos0 .. F hold their final KV; the history now ends at H (F + 1: the token after them,
    // whose KV the next step's first row makes)
    const int F = o.pos0 + o.rows - 1, H = o.pos0 + u;
    bool next_ran = false;
    // (copy drafts: not at a change of step kind: the other loop's first row is that token)
    if (stop && i + 1 == launched && H > F && H <= feed && e.why != kEndPause && !(sw_on && e.why == kEndSwitch)) {  // the step that feeds the last token
      verify(H), ++launched;
      m.engram_late(o.next_pos0, o.next_rows, o.next_tok);
    }
    if (stop && i + 1 < launched) {  // the queued step still runs
      wd.started = now_s();
      const model::SampleOut& q = m.wait(first + i + 1);
      wd.started = 0;
      e.written = std::max(e.written, q.pos0 + std::max(q.step_rows, q.rows + dspark::draft_rows()));
      next_ran = true;
      if (sched_pd_enabled() && e.why == kEndPause && q.pos0 == H && e.sampled < c.max_new) {
        ++e.vsteps, e.verified += q.step_rows - 1, e.accepted += q.rows - 1;
        ++e.rows_hist[std::clamp(q.step_rows - 1, 0, model::kDecodeRows - 1)];
        rate.add(c_eff, q.rows, q.step_rows);
        e.spec_tok = rate.tok, e.spec_ms = rate.ms;
        bool qstop = false;
        int qu = 0;
        for (int j = 0; j < q.rows && !qstop; ++j) {
          const int32_t qt = q.row[j].token;
          if (on) on(e.sampled, q, j);
          ++e.sampled, ++qu;
          toks.push_back(qt);
          if (cs) cs->feed(qt);
          if (q.ctl & cancel_mask) qstop = true, e.why = kEndCancel;
          for (int k = 0; !qstop && k < c.n_stop; ++k)
            if (qt == c.stop[k]) qstop = true, e.why = kEndStop;
          if (!qstop && e.sampled >= c.max_new) qstop = true, e.why = kEndLength;
        }
        if (!qstop && q.next_pos0 >= pos_end) e.why = kEndContext;
        const int qF = q.pos0 + q.rows - 1, qH = q.pos0 + qu;
        const int q_kv_end = qH <= qF ? qH + 1 : qF + 1;
        for (; next_snap <= q_kv_end; next_snap += c.snap_every)
          if (c.handle >= 0 && next_snap > c.pos0 && next_snap >= 128) m.state_snap(c.handle, next_snap);
        if (slog) std::fflush(slog);
        if (mhf) std::fflush(mhf);
        e.fed = q_kv_end - c.pos0;
        e.last = toks[e.fed - 1];
        return e;
      }
    }
    const int kv_end = H <= F || next_ran ? H + 1 : F + 1;  // positions [pos0, kv_end) hold the history's KV
    for (; next_snap <= kv_end; next_snap += c.snap_every)  // window snapshots (the ring holds s - 128 .. s - 1)
      if (c.handle >= 0 && next_snap > c.pos0 && next_snap >= 128) m.state_snap(c.handle, next_snap);
    if (stop) {
      if (slog) std::fflush(slog);
      if (mhf) std::fflush(mhf);
      static const bool cert_log = getenv("DSGB10_CERT_CHECK") || getenv("DSGB10_CERT_LOG");
      if (uint32_t cs[8]; cert_log && m.cert_stats(cs)) {
        float ratio;
        std::memcpy(&ratio, &cs[4], 4);
        std::fprintf(stderr, "cert: steps %u, rows checked %u, mismatches %u, rows whose winner is on this rank or equal %u, "
                             "surviving CTAs %u (most in a step %u), largest |coarse - exact| / bound %.4f, forced steps %u\n",
                     cs[0], cs[1], cs[2], cs[7], cs[3], cs[5], ratio, cs[6]);
      }
      e.fed = kv_end - c.pos0;
      e.last = toks[e.fed - 1];
      return e;
    }
    if (i + 1 == launched) {  // not queued ahead: the rows are known now
      verify(o.next_pos0 + o.next_rows - 1), ++launched;
      m.engram_late(o.next_pos0, o.next_rows, o.next_tok);
      prefetch_draft_tail(o);
    }
    // the step after it starts at most at next_pos0 + next_rows (every draft accepted)
    if (c.ahead && !sw_wait && launched == i + 2 && o.next_pos0 + o.next_rows <= feed)
      verify(o.next_pos0 + o.next_rows + (model::kDecodeRows - 1)), ++launched;
    g_t_launch.push_back(now_s());
  }
}

// decode_loop with DSpark and copy drafts (server/copy.h): the speculative loop while the reply is new text; once it
// repeats a source for CopyKnobs::enter tokens, batch spec steps of this one request (spec_batch_loop, solo), whose
// rows may be copy windows; back after CopyKnobs::exit steps without a copy. Each change ends one loop as a stop
// does and starts the other from the last token, as a request's slices do. One DecodeEnd for the whole run.
int g_bits_mode = 0;  // exact (DSGB10_BITS_LOG): 0 the speculative loop, 1 batch spec steps of one request (copy steps)
DecodeEnd copy_loop(model::Model& m, const Cmd& c, Watchdog& wd, const OnSample& on) {
  const CopyKnobs& kn = CopyKnobs::get();
  CopySrc cs;
  if (c.max_new < 1 || c.pos0 >= c.limit || !copy_init(m, m.slot(), c.pos0, c.tokens[0], cs)) return spec_loop(m, c, wd, on);
  DecodeEnd tot;
  tot.written = c.pos0;
  tot.spec_tok = c.spec_tok, tot.spec_ms = c.spec_ms;
  Cmd cc = c;
  int32_t last = c.tokens[0];
  bool copy = kn.mintok <= 0 && cs.ready(kn.enter);
  int switches = 0, bsteps = 0, at0 = copy ? 0 : -1, src0 = cs.src, mlen0 = cs.mlen;
  int unprod = 0;  // copy drafts (DSGB10_COPY_SW): visits to copy steps in a row that ended with under kn.enter copied tokens
  for (bool first = true;; first = false) {
    const int base = tot.sampled;
    DecodeEnd e;
    if (!copy) {
      e = spec_loop(m, cc, wd, [&](int i, const model::SampleOut& o, int row) {
        last = o.row[row].token;
        if (on) on(base + i, o, row);
      }, &cs, kn.sw ? kn.enter << std::min(unprod, 3) : kn.enter, kn.mintok - base);
    } else {
      g_bits_mode = 1;
      cs.visit0 = cs.acc;
      BatchEntry x;
      x.slot = m.slot(), x.handle = cc.handle, x.pos0 = cc.pos0, x.token = cc.tokens[0];
      x.max_new = cc.max_new, x.limit = cc.limit, x.snap_every = cc.snap_every;
      x.n_stop = cc.n_stop;
      std::copy(cc.stop, cc.stop + kMaxStop, x.stop);
      x.sp = cc.sp;
      x.spec_tok = cc.spec_tok, x.spec_ms = cc.spec_ms;
      Cmd cb = cc;
      cb.n = 1, cb.flags = 0;
      int i = 0;
      SpecBatchStats st;
      e = spec_batch_loop(m, cb, std::vector<BatchEntry>{x}, wd, [&](int, const model::SampleOut& o, int row) {
        last = o.row[row].token;
        if (on) on(base + i, o, row);
        ++i;
      }, &st, &cs, kn.exit)[0];
      for (int r = 0; r <= model::kMaxRows; ++r) e.gpu_ms[r] = st.gpu_ms[r], e.gpu_n[r] = st.gpu_n[r];
    }
    g_bits_mode = 0;
    if (copy) bsteps += e.vsteps;
    if (copy) unprod = cs.acc - cs.visit0 >= kn.enter ? 0 : unprod + 1;
    tot.sampled += e.sampled;
    tot.fed = cc.pos0 - c.pos0 + e.fed, tot.last = e.last, tot.why = e.why;
    tot.written = std::max(tot.written, e.written);
    tot.vsteps += e.vsteps, tot.verified += e.verified, tot.accepted += e.accepted;
    for (int r = 0; r < model::kDecodeRows; ++r) tot.rows_hist[r] += e.rows_hist[r];
    for (int r = 0; r <= model::kMaxRows; ++r) tot.gpu_ms[r] += e.gpu_ms[r], tot.gpu_n[r] += e.gpu_n[r];
    if (e.gate_n) {
      tot.gate_min = tot.gate_n ? std::min(tot.gate_min, e.gate_min) : e.gate_min;
      tot.gate_max = tot.gate_n ? std::max(tot.gate_max, e.gate_max) : e.gate_max;
      tot.gate_sum += e.gate_sum, tot.gate_n += e.gate_n;
    }
    tot.spec_tok = e.spec_tok, tot.spec_ms = e.spec_ms;
    (void)first;
    if (e.why != kEndSwitch) break;
    if (tot.sampled >= c.max_new) {  // never: a loop ends with kEndLength first
      tot.why = kEndLength;
      break;
    }
    // the other kind of step, from the last token sampled (it goes in again when a step fed it already)
    cc.flags &= ~kDecVerifyFirst;
    cc.pos0 = c.pos0 + tot.sampled, cc.tokens[0] = last, cc.max_new = c.max_new - tot.sampled;
    cc.spec_tok = e.spec_tok, cc.spec_ms = e.spec_ms;
    copy = !copy, ++switches;
    if (copy && at0 < 0) at0 = tot.sampled, src0 = cs.src, mlen0 = cs.mlen;
    cs.idle = 0;
  }
  tot.copy_steps = cs.steps, tot.copy_rows = cs.rows, tot.copy_acc = cs.acc;
  if (kn.log && on)
    std::fprintf(stderr, "copy: one request: %d tokens, %d copy steps (%d whole), %d drafts, %d accepted, %d switches, %d "
                         "batch steps; first copy mode at token %d (source %d, %d matched), prompt %d\n",
                 tot.sampled, cs.steps, cs.whole, cs.rows, cs.acc, switches, bsteps, at0, src0, mlen0, c.pos0);
  return tot;
}

}  // namespace

DecodeEnd decode_loop(model::Model& m, const Cmd& c, Watchdog& wd, const OnSample& on0) {
  g_t_wait.clear(), g_t_late.clear(), g_t_launch.clear();
  // exact (DSGB10_BITS_LOG=FILE, measurement only, rank 0): every emitted token with the bits of its logit and of its
  // log-probability, and the step that computed it (mode, the step's rows, the row)
  static FILE* const blog = [] {
    const char* v = getenv("DSGB10_BITS_LOG");
    return v && *v ? std::fopen(v, "a") : (FILE*)nullptr;
  }();
  OnSample onb;
  if (blog && on0) {
    std::fprintf(blog, "# req pos0 %d max_new %d temp %.3f seed %llu\n", c.pos0, c.max_new, c.sp.temperature,
                 (unsigned long long)c.sp.seed);
    onb = [&](int i, const model::SampleOut& o, int row) {
      uint32_t vb, lb;
      std::memcpy(&vb, &o.row[row].value, 4), std::memcpy(&lb, &o.row[row].logprob, 4);
      std::fprintf(blog, "%d %d %08x %08x %d %d %d\n", i, o.row[row].token, vb, lb, g_bits_mode, o.step_rows, row);
      on0(i, o, row);
    };
  }
  const OnSample& on = blog && on0 ? onb : on0;
  struct BlogFlush {
    ~BlogFlush() { if (blog) std::fflush(blog); }
  } blog_flush;
  if (c.spec && CopyKnobs::get().on && m.spec_copy()) return copy_loop(m, c, wd, on);
  if (c.spec) return spec_loop(m, c, wd, on);
  auto may_run = [&](int i) { return i <= c.max_new && c.pos0 + i < c.limit; };
  // a step at position pos; the window snapshot at pos first (the ring then holds pos - 128 .. pos - 1)
  auto launch = [&](int pos, const int32_t* tok) {
    if (c.snap_every > 0 && c.handle >= 0 && pos > c.pos0 && pos >= 128 && pos % c.snap_every == 0)
      m.state_snap(c.handle, pos);
    return m.launch(1, pos, tok, c.sp);
  };
  DecodeEnd e;
  if (c.max_new < 1 || !may_run(0)) {
    e.why = c.max_new < 1 ? kEndLength : kEndContext;
    e.written = c.pos0;
    return e;
  }
  const int32_t from_device = -1;
  const uint64_t first = launch(c.pos0, c.tokens);
  int launched = 1;
  if (c.ahead && may_run(1)) launch(c.pos0 + 1, &from_device), ++launched;
  int32_t fed = c.tokens[0];
  for (int i = 0;; ++i) {
    wd.started = now_s();
    const model::SampleOut& o = m.wait(first + i);
    wd.started = 0;
    g_t_wait.push_back(now_s());
    const int32_t t = o.row[0].token;
    if (on) on(i, o, 0);
    e.sampled = i + 1;
    if (!c.ahead && i + 1 <= c.max_new && may_run(i + 1)) {  // diagnostics: launch only now
      bool stop = o.ctl != 0 || i + 1 >= c.max_new;
      for (int k = 0; k < c.n_stop; ++k) stop |= t == c.stop[k];
      if (!stop) launch(c.pos0 + i + 1, &t), ++launched;
    }
    if (c.ahead && i + 1 < launched) m.engram_late(c.pos0 + i + 1, 1, &t);  // step i + 1 feeds t
    g_t_late.push_back(now_s());
    bool stop = false;
    if (o.ctl) stop = true, e.why = kEndCancel;
    for (int k = 0; !stop && k < c.n_stop; ++k)
      if (t == c.stop[k]) stop = true, e.why = kEndStop;
    if (!stop && i + 1 >= c.max_new) stop = true, e.why = kEndLength;
    if (!stop && i + 1 >= launched) stop = true, e.why = kEndContext;
    if (stop) {
      if (i + 1 < launched) {  // the queued step: its KV counts, its sample does not
        wd.started = now_s();
        m.wait(first + i + 1);
        wd.started = 0;
        e.fed = i + 2, e.last = t;
      } else {
        e.fed = i + 1, e.last = fed;
      }
      e.written = c.pos0 + e.fed;
      return e;
    }
    fed = t;
    if (c.ahead && may_run(i + 2)) launch(c.pos0 + i + 2, &from_device), ++launched;
    g_t_launch.push_back(now_s());
  }
}

std::vector<BatchEnd> batch_loop(model::Model& m, const Cmd& c, const std::vector<BatchEntry>& e, Watchdog& wd,
                                 const OnBatch& on) {
  g_t_wait.clear(), g_t_late.clear(), g_t_launch.clear();
  const int n = (int)e.size(), slot0 = m.slot();
  std::vector<BatchEnd> end(n);
  // per entry: its steps launched, its row in the last step launched, sampling (live) or with its last
  // row still queued (ending)
  std::vector<int> launched(n, 0), last_row(n, -1);
  std::vector<char> live(n, 1), ending(n, 0);
  auto may_run = [&](int k, int j) { return j <= e[k].max_new && e[k].pos0 + j < e[k].limit; };
  std::vector<int> pin;
  for (const int32_t h : c.live)
    if (h > 0) pin.push_back(h);
  for (int k = 0; k < n; ++k) {
    if (e[k].handle >= 0) pin.push_back(e[k].handle);
    if (!may_run(k, 0)) live[k] = 0, end[k].why = e[k].max_new < 1 ? kEndLength : kEndContext;
  }
  m.state_pin(pin);  // the sessions' stored state, while snapshots make room
  struct Step {
    uint64_t id = 0;
    int R = 0;
    int ent[model::kMaxRows] = {};  // row r's entry
  };
  std::deque<Step> q;  // launched, not yet waited for
  // the next step of every session still decoding, a row each; its window snapshot first (the ring then
  // holds pos - 128 .. pos - 1)
  auto launch = [&] {
    model::Batch b;
    Step s;
    for (int k = 0; k < n; ++k) {
      const int j = launched[k];
      if (!live[k] || ending[k] || !may_run(k, j)) {
        last_row[k] = -1;
        continue;
      }
      const int r = b.R++, pos = e[k].pos0 + j;
      if (e[k].snap_every > 0 && e[k].handle >= 0 && j > 0 && pos >= 128 && pos % e[k].snap_every == 0) {
        m.use_slot(e[k].slot);
        m.state_snap(e[k].handle, pos);
      }
      b.tokens[r] = j == 0 ? e[k].token : -1 - last_row[k];  // the step before holds its row
      b.pos[r] = pos, b.slot[r] = e[k].slot, b.sess[r] = r, b.sp[r] = e[k].sp;
      s.ent[r] = k;
      last_row[k] = r;
      ++launched[k];
    }
    if (!b.R) return;
    b.nsess = s.R = b.R;
    s.id = m.launch_batch(b);
    q.push_back(s);
  };
  // entry k ends with why after its sample tok_{sampled}: its row in the step queued, if any, still runs
  auto stop = [&](int k, uint32_t why) {
    end[k].why = why;
    if (launched[k] > end[k].sampled) ending[k] = 1;
    else live[k] = 0, end[k].fed = launched[k];
  };
  launch();
  launch();  // queued behind the first, its tokens from the device
  while (!q.empty()) {
    const Step s = q.front();
    q.pop_front();
    wd.started = now_s();
    const model::SampleOut& o = m.wait(s.id);
    wd.started = 0;
    g_t_wait.push_back(now_s());
    std::vector<int> row_of(n, -1);  // entry -> its row in this step
    for (int r = 0; r < s.R; ++r) row_of[s.ent[r]] = r;
    if (!q.empty()) {  // the step queued behind this one feeds its samples: their Engram lookups
      const Step& nx = q.front();
      int32_t t[model::kMaxRows];
      for (int r = 0; r < nx.R; ++r) t[r] = o.row[row_of[nx.ent[r]]].token;
      m.engram_late_batch(t);
    }
    g_t_late.push_back(now_s());
    for (int r = 0; r < s.R; ++r) {
      const int k = s.ent[r];
      BatchEnd& x = end[k];
      if (ending[k]) {  // its row behind its end: the KV counts; the sample too on a pause, within max_new
        if (x.why == kEndPause && x.sampled < e[k].max_new) {
          if (on) on(k, o, r);
          ++x.sampled;
        }
        live[k] = 0, ending[k] = 0, x.fed = launched[k];
        continue;
      }
      const int32_t t = o.row[r].token;
      if (on) on(k, o, r);
      ++x.sampled;
      if (o.ctl & (1u << e[k].slot)) stop(k, kEndCancel);
      else if (std::find(e[k].stop, e[k].stop + e[k].n_stop, t) != e[k].stop + e[k].n_stop) stop(k, kEndStop);
      else if (x.sampled >= e[k].max_new) stop(k, kEndLength);
      else if (o.ctl & kCtlPause) stop(k, kEndPause);           // one that ends here ends, not pauses
      else if (launched[k] <= x.sampled) stop(k, kEndContext);  // no room for its next step
    }
    if ((c.flags & kBatchSolo) && n > 1) {  // one session left decoding: it pauses, for the drafts
      int left = 0, k1 = -1;
      for (int k = 0; k < n; ++k)
        if (live[k] && !ending[k]) ++left, k1 = k;
      if (left == 1) stop(k1, kEndPause);
    }
    launch();
    g_t_launch.push_back(now_s());
  }
  m.use_slot(slot0);
  return end;
}

void bcast_tf(comm::Ring& ring, const Cmd& c, std::vector<BatchEntry>& e, std::vector<std::vector<int32_t>>& tokens,
              int rank) {
  if (rank != 0) e.assign(c.n, BatchEntry{}), tokens.assign(c.n, {});
  if (c.n < 1 || (int)e.size() != c.n || (int)tokens.size() != c.n) die("batch_tf: %d entries", c.n);
  bcast_payload(ring, e.data(), e.size() * sizeof(BatchEntry), rank);
  size_t total = 0;
  for (int k = 0; k < c.n; ++k) total += (size_t)std::max(0, e[k].max_new);
  std::vector<int32_t> all;
  if (rank == 0)
    for (const std::vector<int32_t>& t : tokens) all.insert(all.end(), t.begin(), t.end());
  else
    all.resize(total);
  if (all.size() != total) die("batch_tf: %zu tokens for %zu", all.size(), total);
  if (total) bcast_payload(ring, all.data(), total * 4, rank);
  if (rank != 0)
    for (int k = 0, off = 0; k < c.n; off += e[k].max_new, ++k)
      tokens[k].assign(all.begin() + off, all.begin() + off + std::max(0, e[k].max_new));
}

std::vector<float> batch_tf_loop(model::Model& m, const Cmd& c, const std::vector<BatchEntry>& e,
                                 const std::vector<std::vector<int32_t>>& tokens, Watchdog& wd, const OnBatch& on,
                                 model::Sink* sink) {
  const int n = (int)e.size(), G = c.rows;
  const int gmax = getenv("DSGB10_TF_SESSROWS") ? model::kMaxRows : model::kMaxSessRows;  // exact: a test of long runs
  if (n < 1 || n > model::ops::kMaxSess || G < 1 || G > gmax || (int)tokens.size() != n)
    die("batch_tf: %d entries, %d rows of each per step (1..%d)", n, G, gmax);
  for (int k = 0; k < n; ++k)
    if (e[k].max_new < 0 || (int)tokens[k].size() != e[k].max_new || e[k].pos0 < 0 ||
        e[k].pos0 + e[k].max_new > e[k].limit)
      die("batch_tf: entry %d: %d tokens at %d, limit %d", k, e[k].max_new, e[k].pos0, e[k].limit);
  std::vector<int> fed(n, 0);
  std::vector<float> ms;
  for (;;) {
    model::Batch b;
    int ent[model::kMaxRows] = {};  // row r's entry
    for (int k = 0; k < n; ++k) {
      const int rows = std::min(G, e[k].max_new - fed[k]);
      if (rows <= 0) continue;
      if (b.R + rows > model::kMaxRows) die("batch_tf: a step of more than %d rows", model::kMaxRows);
      const int s = b.nsess++;
      b.sp[s] = e[k].sp;
      for (int i = 0; i < rows; ++i) {
        const int r = b.R++;
        b.tokens[r] = tokens[k][fed[k] + i];
        b.pos[r] = e[k].pos0 + fed[k] + i;
        b.slot[r] = e[k].slot;
        b.sess[r] = s;
        ent[r] = k;
      }
      fed[k] += rows;
    }
    if (!b.R) break;
    b.flags = c.flags;
    b.sink = sink;
    wd.started = now_s();
    const model::SampleOut& o = m.wait(m.launch_batch(b));
    ms.push_back(m.last_gpu_ms());
    wd.started = 0;
    if (on)
      for (int r = 0; r < b.R; ++r) on(ent[r], o, r);
  }
  return ms;
}

// B3 (cmd.h): spec_loop's accounting per entry, over batch spec steps
std::vector<DecodeEnd> spec_batch_loop(model::Model& m, const Cmd& c, const std::vector<BatchEntry>& e, Watchdog& wd,
                                       const OnBatch& on, SpecBatchStats* st, CopySrc* ext, int solo,
                                       const OnBatchEarly& on_early) {
  constexpr int kD = model::ops::kDrafts;
  g_t_wait.clear(), g_t_late.clear(), g_t_launch.clear();
  const int n = (int)e.size(), slot0 = m.slot();
  if (n < 1 || n > model::ops::kMaxSess || n > m.spec_batch_entries())
    die("spec batch: %d entries (the model takes %d)", n, m.spec_batch_entries());
  std::vector<DecodeEnd> end(n);
  SpecBatchStats stats;
  // per entry: the rows' bounds (spec_loop's pos_end and feed), live (not finished), ending (stopped, its
  // rows of one more step still to run: queued already (pend), or in the next step launched), the rows
  // of its next step as the last result chose them (nx), the drafts' rate, its history and snapshots
  std::vector<int> pos_end(n), feed(n), next_snap(n), F(n, 0), H(n, 0);
  std::vector<int> pf_launch(n, 0), pf_done_pos(n, 0), planned_pf(n, 0);
  bool has_planned_pf = false;
  std::vector<char> live(n, 1), ending(n, 0), pend(n, 0);
  std::vector<SpecRate> rate(n);
  std::vector<std::vector<int32_t>> toks(n);  // tok_0, tok_1, ..: positions pos0, pos0 + 1, ..
  struct Next {
    int rows = 1, pos0 = 0;
    int32_t tok[model::ops::kSessTok] = {};
  };
  std::vector<Next> nx(n);
  {
    int cold_slots[model::ops::kMaxSess];
    int n_cold = 0;
    for (int k = 0; k < n; ++k)
      if (e[k].pf_end > e[k].pos0 && e[k].pos0 == 0 && e[k].max_new >= 1 && e[k].pf_end <= e[k].limit)
        cold_slots[n_cold++] = e[k].slot;
    if (n_cold > 0) m.prefill_batch_init(cold_slots, n_cold);
  }
  // copy drafts (server/copy.h): each entry's copy state (src[k], off: none), its rows in the newest step laid out
  // (run_rows: the one running), the steps launched (the windows' turn when more entries copy than a step has windows)
  const CopyKnobs& kn = CopyKnobs::get();
  const bool copy = kn.on && m.spec_copy();
  std::vector<CopySrc> own;
  std::vector<CopySrc*> src(n, nullptr);
  std::vector<int> run_rows(n, 1);
  int n_launch = 0;
  if (copy && ext) {
    src[0] = ext;
  } else if (copy) {
    own.resize(n);
    for (int k = 0; k < n; ++k)
      if (e[k].pf_end <= e[k].pos0 && e[k].max_new >= 1 && e[k].pos0 < e[k].limit &&
          copy_init(m, e[k].slot, e[k].pos0, e[k].token, own[k]))
        src[k] = &own[k];
  }
  std::vector<int> pin;
  std::vector<std::vector<int32_t>> pf_prompt(n);
  for (const int32_t h : c.live)
    if (h > 0) pin.push_back(h);
  for (int k = 0; k < n; ++k) {
    const BatchEntry& x = e[k];
    const bool has_pf = x.pf_end > x.pos0;
    DecodeEnd& d = end[k];
    d.written = x.pos0;
    d.spec_tok = x.spec_tok, d.spec_ms = x.spec_ms;
    rate[k] = SpecRate{x.spec_tok, x.spec_ms};
    pf_launch[k] = has_pf ? x.pos0 : x.pf_end;
    pf_done_pos[k] = has_pf ? x.pos0 : x.pf_end;
    pos_end[k] = has_pf ? std::max(x.pf_end, (int)std::min<int64_t>(x.limit, (int64_t)x.pf_end + x.max_new - 1))
                        : (int)std::min<int64_t>(x.limit, (int64_t)x.pos0 + x.max_new);
    feed[k] = std::min(pos_end[k], x.limit - 1);
    if (has_pf) {
      const std::vector<int32_t>& hh = m.history(x.slot);
      if ((int)hh.size() < x.pf_end)
        die("spec batch: entry %d slot %d history %zu < pf_end %d", k, x.slot, hh.size(), x.pf_end);
      pf_prompt[k].assign(hh.begin() + x.pos0, hh.begin() + x.pf_end);
      nx[k].pos0 = x.pos0, nx[k].tok[0] = pf_prompt[k][0];
    } else {
      toks[k].push_back(x.token);
      nx[k].pos0 = x.pos0, nx[k].tok[0] = x.token;
    }
    next_snap[k] = x.snap_every > 0 ? (x.pos0 / x.snap_every + 1) * x.snap_every : INT32_MAX;
    if (x.handle >= 0) pin.push_back(x.handle);
    if (x.max_new < 1 || (has_pf ? x.pf_end > x.limit : x.pos0 >= x.limit))
      live[k] = 0, d.why = x.max_new < 1 ? kEndLength : kEndContext;
  }
  m.state_pin(pin);  // the sessions' stored state, while snapshots make room
  // entry k's window snapshots up to kv_end (positions below it hold its history's KV; the ring holds
  // s - 128 .. s - 1), in its slot
  auto snaps = [&](int k, int kv_end) {
    for (; next_snap[k] <= kv_end; next_snap[k] += e[k].snap_every)
      if (e[k].handle >= 0 && next_snap[k] > e[k].pos0 && next_snap[k] >= 128) {
        m.use_slot(e[k].slot);
        m.state_snap(e[k].handle, next_snap[k]);
      }
  };
  // entry k is done: positions [pos0, kv_end) hold its history's KV
  auto finish = [&](int k, int kv_end) {
    live[k] = 0, ending[k] = 0, pend[k] = 0;
    end[k].fed = std::max(0, kv_end - e[k].pos0);
    end[k].last = end[k].fed > 0 && end[k].fed <= (int)toks[k].size() ? toks[k][end[k].fed - 1] : e[k].token;
  };
  struct Step {
    uint64_t id = 0;
    bool late = false;  // a verify step whose Engram lookups wait for its rows (engram_late_rows)
    char on[model::ops::kMaxSess] = {};
    bool copy = false;                     // copy drafts: it carries windows
    int rows[model::ops::kMaxSess] = {};   // each entry's rows as the host laid them out (0: not laid out)
    int ncopy[model::ops::kMaxSess] = {};  // of them, drafts from a copy window
    int pf_rows[model::ops::kMaxSess] = {};
    int pf_pos0[model::ops::kMaxSess] = {};
    char pf_last[model::ops::kMaxSess] = {};
    char init_verify[model::ops::kMaxSess] = {};
    int32_t pf_tok[model::ops::kMaxSess][model::ops::kPfChunkTok] = {};
    int launch_S = 0;                      // active session count at launch (for BATCH_ALLOC_V7 EMA)
    bool ema_eligible = false;
  };
  std::deque<Step> q;  // launched, not yet waited for: the one running, then the one queued behind it
  auto on_now = [&](int k) { return live[k] && !(ending[k] && pend[k]); };
  // Dynamic elastic prefill chunk packer: distributes pf_budget rows across all active prefilling entries (1..16 rows each).
  auto pack_pf_chunks = [&](const std::vector<int>& pos_in, int pf_budget, int* out_chunk) -> int {
    int rem_list[model::ops::kMaxSess] = {};
    int cnt_pf = 0;
    for (int k = 0; k < n; ++k) {
      out_chunk[k] = 0;
      if (!on_now(k)) continue;
      const int rem = e[k].pf_end - pos_in[k];
      if (rem > 0) {
        rem_list[k] = rem;
        out_chunk[k] = 1;
        ++cnt_pf;
      }
    }
    if (cnt_pf == 0) return 0;
    int left = std::max(0, pf_budget - cnt_pf);
    while (left > 0) {
      bool grew = false;
      for (int k = 0; k < n && left > 0; ++k) {
        if (out_chunk[k] > 0 && out_chunk[k] < model::ops::kPfChunkTok && out_chunk[k] < rem_list[k]) {
          ++out_chunk[k];
          --left;
          grew = true;
        }
      }
      if (!grew) break;
    }
    int tot = 0;
    for (int k = 0; k < n; ++k) tot += out_chunk[k];
    return tot;
  };
  // a verify step's rows, as the device lays them out (the entries on in order, each its nx), for its
  // Engram lookups: once the step before it has reported (nx), and before it is waited for
  auto late_rows = [&](Step& s) {
    int32_t t[model::kMaxRows], p[model::kMaxRows], sl[model::kMaxRows];
    int R = 0;
    if (s.copy) {  // the device's layout with the windows (spec_batch.h), by the same function
      static thread_local model::ops::SpecState ss[model::ops::kMaxSess];
      static thread_local model::ops::StepIn d;
      for (int k = 0; k < n; ++k) {
        ss[k].next_rows = nx[k].rows, ss[k].next_pos0 = nx[k].pos0;
        std::copy(nx[k].tok, nx[k].tok + model::ops::kSessTok, ss[k].next_tok);
      }
      R = m.spec_layout(s.id, ss, &d, s.ncopy);
      s.rows[0] = 0;
      for (int k = 0; k < n; ++k) s.rows[k] = 0;
      for (int r = 0; r < R; ++r) {
        const int k = d.sess[r];
        if (k < 0 || k >= n || !s.on[k]) die("spec batch: a copy step's row %d is entry %d's", r, k);
        t[r] = d.tokens[r], p[r] = d.pos[r], sl[r] = e[k].slot;
        ++s.rows[k];
      }
      for (int k = 0; k < n; ++k)
        if (s.on[k]) run_rows[k] = s.rows[k];
      m.engram_late_rows(R, t, p, sl);
      s.late = false;
      return;
    }
    for (int k = 0; k < n; ++k)
      if (s.on[k]) run_rows[k] = s.rows[k] = (s.pf_rows[k] > 0 ? s.pf_rows[k] : nx[k].rows);
    for (int k = 0; k < n; ++k) {
      if (!s.on[k]) continue;
      if (s.pf_rows[k] > 0) {
        const int nk = s.pf_rows[k];
        if (nk < 1 || nk > model::ops::kPfChunkTok || R + nk > model::kMaxRows)
          die("spec batch: prefill entry %d brings %d rows to a step of %d", k, nk, R);
        for (int j = 0; j < nk; ++j, ++R) t[R] = s.pf_tok[k][j], p[R] = s.pf_pos0[k] + j, sl[R] = e[k].slot;
        continue;
      }
      if (nx[k].rows < 1 || nx[k].rows > model::ops::kSessTok || R + nx[k].rows > model::kMaxRows)
        die("spec batch: entry %d brings %d rows to a step of %d", k, nx[k].rows, R);
      for (int j = 0; j < nx[k].rows; ++j, ++R) t[R] = nx[k].tok[j], p[R] = nx[k].pos0 + j, sl[R] = e[k].slot;
    }
    m.engram_late_rows(R, t, p, sl);
    s.late = false;
  };
  // A launch: the entries on (live, or ending with their rows still to run), each with the drafts' cap
  // by their count; the first step given (one row per entry), the others verify steps (the rows the step
  // before chose), bound by their rows' last position at most: queued ahead, every draft of the step
  // before accepted and kD more rows after them.
  // Persist deterministic aggregate rate estimates across resumes (keyed by active session count S).
  // Updated identically on all 4 ranks from deterministic step counts and model::kBatchCostUsV7.
  static double g_btok[model::ops::kMaxSess + 1] = {};
  static double g_bms[model::ops::kMaxSess + 1] = {};
  auto launch = [&](bool given, bool ahead) {
    model::SpecBatch b;
    Step s;
    int S = 0, act_live = 0, n_pf_now = 0, bound = 0, lim = INT32_MAX;
    for (int k = 0; k < n; ++k) {
      if (on_now(k)) {
        ++S;
        if (!ending[k]) ++act_live;
        if (pf_launch[k] < e[k].pf_end) ++n_pf_now;
      }
    }
    // BATCH_ALLOC_V7/V8 (DSGB10_BATCH_ALLOC=7|8, default 0 / legacy for A/B): unified nonlinear S=2..16 & Wide128 allocator.
    static const bool alloc_v7 = [] {
      if (const char* v = getenv("DSGB10_BATCH_ALLOC"); v && *v) return atoi(v) >= 7;
      if (const char* v = getenv("DSGB10_BATCH_ALLOC_V7"); v && *v) return atoi(v) != 0;
      return false;
    }();
    // night T2/T4 (DSGB10_BUDGET=1): every entry may draft up to the rows left after one per entry, and the
    // device's gate keeps the step within kMaxRows by survival across the entries (lossless)
    static const bool budget = [] {
      if (const char* v = getenv("DSGB10_BUDGET"); v && *v) return atoi(v) > 0;
      return alloc_v7;
    }();
    static const int wide_s = getenv("DSGB10_WIDE_S") ? atoi(getenv("DSGB10_WIDE_S")) : 6;
    static const bool pld_batch_env = getenv("DSGB10_PLD_BATCH") && atoi(getenv("DSGB10_PLD_BATCH")) > 0;
    const int S_idx = std::clamp(S, 1, (int)model::ops::kMaxSess);
    const bool wide_pd = (n_pf_now > 0) && m.spec_batch_rows() > model::kDecodeRows;
    const int rows_cap = (wide_pd || S >= wide_s) ? m.spec_batch_rows() : model::kDecodeRows;
    const uint32_t max_us = alloc_v7 ? model::batch_runtime_max_step_us(S_idx) : 0u;
    const int eff_rows_cap =
        wide_pd ? rows_cap : ((alloc_v7 && S > 0) ? model::batch_runtime_resume_row_cap(S_idx, rows_cap, max_us) : rows_cap);

    // 1) Decide THIS step's prefill chunks cur_pf[0..n-1] and Step-0 hot-resumed draft rows init_r[0..n-1]
    //    so even Step 0 (kSpecGiven) saturates the wide Tensor Core budget with zero pause penalty!
    int cur_pf[model::ops::kMaxSess] = {};
    int init_r[model::ops::kMaxSess] = {};
    static const bool batch_acc_env = std::getenv("DSGB10_BATCH_ACC") && std::atoi(std::getenv("DSGB10_BATCH_ACC")) != 0;
    if (given) {
      int init_cap[model::ops::kMaxSess] = {};
      int pf_cap_k[model::ops::kMaxSess] = {};
      int used = 0;
      const int max_acc_r = (m.spec_copy() || batch_acc_env) ? (int)model::ops::kPfChunkTok : dspark::kMaxAcc;
      for (int k = 0; k < n; ++k) {
        if (!on_now(k)) continue;
        if (pf_launch[k] < e[k].pf_end) {
          pf_cap_k[k] = std::min<int>(model::ops::kPfChunkTok, e[k].pf_end - pf_launch[k]);
          cur_pf[k] = 1;
          ++used;
        } else {
          init_r[k] = 1;
          init_cap[k] = 1;
          if (e[k].init_rows > 1 && e[k].init_tok[0] == nx[k].tok[0]) {
            const int odd_guard = (nx[k].pos0 & 1) != 0 ? 15 : 16;
            const int max_pos_r = std::min(pos_end[k], e[k].limit) - nx[k].pos0;
            init_cap[k] = std::clamp((int)e[k].init_rows, 1, std::min({max_acc_r, odd_guard, std::max(1, max_pos_r)}));
          }
          ++used;
        }
      }
      const int step0_cap = eff_rows_cap;
      while (used < step0_cap) {
        bool grew = false;
        for (int k = 0; k < n && used < step0_cap; ++k) {
          if (cur_pf[k] > 0 && cur_pf[k] < pf_cap_k[k]) {
            ++cur_pf[k], ++used, grew = true;
          } else if (init_r[k] > 0 && init_r[k] < init_cap[k]) {
            ++init_r[k], ++used, grew = true;
          }
        }
        if (!grew) break;
      }
    } else if (n_pf_now > 0) {
      if (ahead && has_planned_pf) {
        for (int k = 0; k < n; ++k)
          cur_pf[k] = (on_now(k) && pf_launch[k] < e[k].pf_end)
                          ? std::clamp(planned_pf[k], 1, std::min<int>(model::ops::kPfChunkTok, e[k].pf_end - pf_launch[k]))
                          : 0;
      } else {
        int r_dec_now = 0;
        for (int k = 0; k < n; ++k) {
          if (!on_now(k) || pf_launch[k] < e[k].pf_end) continue;
          r_dec_now += std::max(1, nx[k].rows);
        }
        pack_pf_chunks(pf_launch, std::max(n_pf_now, eff_rows_cap - r_dec_now), cur_pf);
      }
    }

    // 2) Advance pf_launch_after and pre-plan NEXT step's prefill chunks next_pf[0..n-1] so the GPU gate
    //    reserves exact room (b.pf_reserve) and saturates the remaining wide bucket with Decode drafts!
    std::vector<int> pf_after = pf_launch;
    for (int k = 0; k < n; ++k) pf_after[k] += cur_pf[k];
    int n_pf_next = 0;
    for (int k = 0; k < n; ++k)
      if (on_now(k) && pf_after[k] < e[k].pf_end) ++n_pf_next;
    int next_pf[model::ops::kMaxSess] = {};
    int extra_pf_next = 0;
    if (n_pf_next > 0) {
      const int next_cap = m.spec_batch_rows() > model::kDecodeRows ? m.spec_batch_rows() : eff_rows_cap;
      const int s_dec_next = std::max(0, S - n_pf_next);
      const int dec_target = s_dec_next * (s_dec_next <= 12 ? 5 : 4);
      pack_pf_chunks(pf_after, std::max(n_pf_next, next_cap - dec_target), next_pf);
      for (int k = 0; k < n; ++k) {
        planned_pf[k] = next_pf[k];
        if (next_pf[k] > 0) extra_pf_next += (next_pf[k] - 1);
      }
      has_planned_pf = true;
    } else {
      std::fill(planned_pf.begin(), planned_pf.end(), 0);
      has_planned_pf = false;
    }

    const bool next_wide_pd = (n_pf_next > 0) && m.spec_batch_rows() > model::kDecodeRows;
    const int gate_rows_cap = next_wide_pd ? m.spec_batch_rows() : eff_rows_cap;
    const int kDb = dspark::draft_rows_batch();  // blk7: the batch passes' rows
    const int max_sess_d = model::ops::kSessTok - 1;
    const int base_bcap = std::min(max_sess_d, std::max(kDb, c.spec_drafts));
    const int pld_bcap = (pld_batch_env && (next_wide_pd || S >= wide_s) && gate_rows_cap > model::kDecodeRows)
                             ? max_sess_d
                             : base_bcap;
    const int avail_for_drafts = std::max(0, gate_rows_cap - S - extra_pf_next);
    const int cap = !S ? 0 : (budget || next_wide_pd)
                                 ? std::min(pld_bcap, avail_for_drafts)
                                 : std::min({base_bcap, S > n_pf_next ? avail_for_drafts / std::max(1, S - n_pf_next) : 0});
    b.budget = (budget || next_wide_pd) ? gate_rows_cap : 0;
    b.pf_reserve = (budget || next_wide_pd) ? extra_pf_next : 0;
    b.n = n;
    b.cfg.max_drafts = std::max(0, std::min(kD, c.spec_drafts));
    b.cfg.gate = c.spec_gate;
    std::copy(c.spec_row_ms, c.spec_row_ms + kD + 1, b.cfg.step_ms);
    static const int batch_global = [] {
      if (const char* v = getenv("DSGB10_BATCH_GLOBAL"); v && *v) return atoi(v);
      return alloc_v7 ? 2 : 0;  // gmode=2 (net etok - lambda*us) when V7/V8 active, 0 (legacy) otherwise
    }();
    static const double batch_lam_scale = getenv("DSGB10_BATCH_LAM_SCALE") ? atof(getenv("DSGB10_BATCH_LAM_SCALE")) : 1.0;
    static const bool batch_gate = [] {
      if (const char* v = getenv("DSGB10_BATCH_GATE"); v && *v) return atoi(v) != 0;
      return alloc_v7;
    }();
    static const double batch_dc = getenv("DSGB10_BATCH_DC") ? atof(getenv("DSGB10_BATCH_DC")) : 2.5;
    const double btok_s = g_btok[S_idx];
    const double bms_s = g_bms[S_idx];
    const int r_seed = std::min(gate_rows_cap, std::max(S_idx, (int)(S_idx * 2)));
    const int b_seed = model::ops::spec_body(r_seed) + 1;
    const double init_ms = (double)model::batch_runtime_cost_us(S_idx, b_seed) / 1000.0;
    const double cur_lam = bms_s > 0.0 ? (btok_s / bms_s) : ((S_idx * 1.6) / std::max(1.0, init_ms));
    const float agg_thresh =
        (batch_gate && S >= 2) ? std::clamp((float)(cur_lam * batch_dc), 0.18f, 0.72f) : 0.f;
    const bool use_global =
        batch_global > 0 && (budget || next_wide_pd) && S >= 2 && !(c.spec_thresh >= 0.f) &&
        (alloc_v7 || next_wide_pd || (S <= 5 && gate_rows_cap <= model::kDecodeRows));
    if (use_global) {
      b.global_r16 = batch_global;
      const double hi_lam = (S <= 2) ? 0.35 : 1.50;
      const double lam_eff = std::clamp(cur_lam * batch_lam_scale, 0.02, hi_lam);
      b.lambda_q = (uint32_t)(lam_eff * 1000000.0 + 0.5);
      b.allowed_mask = model::batch_runtime_allowed_mask(S_idx, gate_rows_cap, next_wide_pd ? 0u : max_us);
      model::batch_fill_runtime_cost_us(S_idx, b.cost_us);
    }
    bool any_step_pf = false;
    for (int k = 0; k < n; ++k) {
      b.on[k] = s.on[k] = on_now(k) ? 1 : 0;
      b.slot[k] = e[k].slot, b.sp[k] = e[k].sp, b.pos_end[k] = pos_end[k];
      b.token[k] = nx[k].tok[0], b.pos0[k] = nx[k].pos0;
      b.cfg.pos_end = std::max(b.cfg.pos_end, pos_end[k]);
      if (!b.on[k]) {
        b.cap[k] = 0;
        continue;
      }
      static const float batch_thresh_env = [] {
        const char* v = getenv("DSGB10_BATCH_THRESH");
        return (v && *v) ? (float)atof(v) : -1.f;
      }();
      static const float batch_thresh_cap = [] {
        const char* v = getenv("DSGB10_BATCH_THRESH_CAP");
        return (v && *v) ? (float)atof(v) : -1.f;
      }();
      float th = (S >= 2 && batch_thresh_env >= 0.f && !(c.spec_thresh >= 0.f))
                     ? batch_thresh_env
                     : ((batch_gate && S >= 2 && !(c.spec_thresh >= 0.f)) ? agg_thresh : rate[k].thresh(c));
      if (S >= 2 && batch_thresh_cap >= 0.f && !(c.spec_thresh >= 0.f) && th > batch_thresh_cap) th = batch_thresh_cap;
      b.thresh[k] = th;
      if (cur_pf[k] > 0) {
        any_step_pf = true;
        const int nk = cur_pf[k];
        const int p0 = pf_launch[k];
        const int off0 = p0 - e[k].pos0;
        const bool is_last = (p0 + nk >= e[k].pf_end);
        const std::vector<int32_t>& pfp = pf_prompt[k];
        b.pf_rows[k] = s.pf_rows[k] = nk;
        b.pf_pos0[k] = s.pf_pos0[k] = p0;
        b.pf_last[k] = is_last ? 1 : 0;
        s.pf_last[k] = is_last ? 1 : 0;
        b.pf_next[k] = is_last ? 0 : pfp[off0 + nk];
        for (int j = 0; j < nk; ++j) b.pf_tok[k][j] = s.pf_tok[k][j] = pfp[off0 + j];
        b.token[k] = pfp[off0], b.pos0[k] = p0;
        // Skip DSpark draft pass on non-final prefill chunks (0 ms); on final chunk, draft immediately from tok_0!
        // When pe_snap is odd, cap first decode step to <=14 drafts (15 rows) so carry_kv[(pe_snap-1)&15] is untouched under ahead=1.
        int pf_cap = is_last ? cap : 0;
        if (is_last && e[k].pe_snap > 0 && (e[k].pe_snap & 1) != 0) pf_cap = std::min(pf_cap, 14);
        b.cap[k] = pf_cap;
        if (is_last) end[k].gate(b.thresh[k]);
        pf_launch[k] = p0 + nk;
        if (given) run_rows[k] = s.rows[k] = nk;
        bound = std::max(bound, p0 + nk - 1);
      } else {
        b.cap[k] = cap;
        end[k].gate(b.thresh[k]);
        if (given && init_r[k] > 1) {
          b.init_rows[k] = init_r[k];
          for (int j = 0; j < init_r[k]; ++j) b.init_tok[k][j] = e[k].init_tok[j];
          s.init_verify[k] = 1;
          run_rows[k] = s.rows[k] = init_r[k];
          bound = std::max(bound, nx[k].pos0 + init_r[k] - 1);
        } else {
          if (given) run_rows[k] = s.rows[k] = 1;
          const int p_run = (!q.empty() && q.back().pf_rows[k] > 0)
                                ? (q.back().pf_pos0[k] + q.back().pf_rows[k])
                                : (nx[k].pos0 + run_rows[k]);
          bound = std::max(bound, ahead ? p_run + std::max(kD, cap) : nx[k].pos0 + nx[k].rows - 1);
        }
      }
      lim = std::min(lim, e[k].limit);
      if (ending[k]) pend[k] = 1;
    }
    // copy drafts: a window for each entry whose reply repeats a source (at most kCopyWin a step, in turns). Its
    // first token is the entry's last real one (nx's, at nx.pos0); then what the source predicts after it: the rows
    // of the step running (run_rows: all may be accepted) and this step's drafts.
    if (copy && !given && (S == 1 || kn.shared > 0)) {  // DSGB10_COPY_SHARED=0 keeps shared steps as they are
      int cand[model::ops::kMaxSess], nc = 0;
      for (int j = 0; j < n; ++j) {
        const int k = (j + n_launch) % n;
        if (b.on[k] && !ending[k] && b.pf_rows[k] == 0 &&
            !(ahead && !q.empty() && (q.back().pf_rows[k] > 0 || q.back().init_verify[k] != 0)) &&
            src[k] && src[k]->ready(kn.match) && (ext || end[k].sampled >= kn.mintok))
          cand[nc++] = k;
      }
      nc = std::min(nc, (int)model::ops::kCopyWin);
      const int rows_all = std::min(S == 1 ? kn.rows : kn.shared, m.spec_batch_rows());
      b.copy_cap = rows_all;
      int off = 0, nw = 0;
      for (int j = 0; j < nc; ++j) {
        const int k = cand[j];
        const int width = std::min(src[k]->width, std::max(1, (rows_all - S) / nc));
        const int a = ahead ? run_rows[k] : 0;
        const int room = model::ops::kCopyTok / nc;
        const int want = std::min(1 + a + width, room);
        b.copy_tok[off] = nx[k].tok[0];
        const int got = 1 + src[k]->window(b.copy_tok + off + 1, want - 1);
        if (got < 2 + a) continue;  // nothing past the step running
        b.copy[nw++] = model::ops::CopyWin{k, nx[k].pos0, off, got, width, kn.mode};
        off += got;
        bound = std::max(bound, nx[k].pos0 + a + width);
      }
      for (int w = nw; w < model::ops::kCopyWin; ++w) b.copy[w].ent = -1, b.copy[w].n = 0;
      b.copy_on = s.copy = nw > 0;
      // Lookahead Engram pre-warm for upcoming copy windows (env-gated: DSGB10_ENGRAM_PREFETCH=1)
      for (int w = 0; w < nw; ++w)
        m.engram_prefetch_tokens(e[b.copy[w].ent].slot, b.copy[w].pos0, b.copy_tok + b.copy[w].off, b.copy[w].n);
    }
    if (copy && !given && !b.copy_on) {
      int32_t pf_tok[33];
      for (int k = 0; k < n; ++k) {
        if (!b.on[k] || ending[k] || b.pf_rows[k] > 0 || !src[k] || src[k]->sp < 0) continue;
        pf_tok[0] = nx[k].tok[0];
        const int got = 1 + src[k]->window(pf_tok + 1, 32);
        if (got >= 2) m.engram_prefetch_tokens(e[k].slot, nx[k].pos0, pf_tok, got);
      }
    }
    ++n_launch;
    b.pos_bound = std::min(bound, lim - 1);
    s.id = given ? m.launch_spec_batch(b) : m.launch_verify_batch(b);
    s.launch_S = S;
    s.ema_eligible = !given && !s.copy && !any_step_pf && (act_live == S) && S >= 2;
    s.late = !given;  // a given step's rows are the host's: launch_spec_batch looked them up
    q.push_back(s);
  };
  // the next step may be queued before the one running ends when every entry decoding fits it: its
  // rows start at most where the running step's end (every draft accepted), at or below feed
  auto fits = [&] {
    int any = 0;
    for (int k = 0; k < n; ++k) {
      if (!live[k] || ending[k]) continue;
      if (pf_launch[k] < e[k].pf_end) {
        if (pf_launch[k] > feed[k]) return false;
      } else {
        const int p_run = (!q.empty() && q.back().pf_rows[k] > 0)
                              ? (q.back().pf_pos0[k] + q.back().pf_rows[k])
                              : (nx[k].pos0 + run_rows[k]);
        if (p_run > feed[k]) return false;
      }
      ++any;
    }
    return any > 0;
  };
  bool any_live = false;
  for (int k = 0; k < n; ++k) any_live |= live[k] != 0;
  if (any_live) {
    launch(true, false);
    if (c.ahead && fits()) launch(false, true);
  }
  uint64_t prev_id = 0;
  int prev_R = 0;
  bool sw_exit = false;  // copy drafts: the entry leaves for the speculative loop after the step queued
  const int vpub_raw = model::verified_publish();
  const int vpub_mode = (m.rank() == 0) ? vpub_raw : 0;
  // Minimum active sessions for DSGB10_VERIFIED_PUBLISH=2 early streaming (default 13 preserves legacy behavior;
  // settable down to 1 for small batches S=1..12: all stop/max_tokens/cancel/pause/ordering guards apply identically).
  static const int vpub_min_s = [] {
    const char* v = std::getenv("DSGB10_VERIFIED_PUBLISH_MIN");
    if (!v || !*v) return 13;
    return std::clamp(std::atoi(v), 1, (int)model::ops::kMaxSess);
  }();
  // Explicit pacing target in ms (0..200 ms; 0 = immediate publish on try_verified). When unset: 97 ms for S >= 13
  // (legacy ITL pacing) and 0 ms (immediate) for S < 13 when DSGB10_VERIFIED_PUBLISH_MIN < 13.
  static const double vpub_target_s_env = [] {
    const char* v = std::getenv("DSGB10_VERIFIED_PUBLISH_T_MS");
    if (!v || !*v) return -1.0;
    const double ms = std::atof(v);
    return (ms >= 0.0 && ms <= 200.0) ? ms * 1e-3 : 0.097;
  }();
  const bool vp_pf_on = engram_pf_enabled() && vpub_raw > 0;
  double vpub_prev_s = 0.0;
  for (int i = 0; !q.empty(); ++i) {
    const Step s = q.front();
    q.pop_front();
    wd.started = now_s();
    int live_s = 0;
    for (int k = 0; k < n; ++k)
      if (s.on[k] && !ending[k]) ++live_s;
    const double eff_target_s =
        vpub_target_s_env >= 0.0 ? vpub_target_s_env : (sched_pd_enabled() ? 0.0 : (live_s >= 13 ? 0.097 : 0.0));
    const bool do_early_stream = vpub_mode == 2 && on_early && !solo && !s.copy &&
                                 live_s >= vpub_min_s && (eff_target_s <= 0.0 || vpub_prev_s > 0.0);
    const bool do_early_pf = vp_pf_on && !solo && !s.copy && live_s > 0;
    const bool do_poll = (vpub_mode == 1) || do_early_stream || do_early_pf;
    bool vp_saw_ver = false;
    bool vp_did_early = !do_early_stream;
    bool vp_did_pf = !do_early_pf;
    double vp_pub_s = 0.0;
    if (do_poll) {
      const double deadline = eff_target_s > 0.0 ? (vpub_prev_s + eff_target_s) : 0.0;
      const model::SampleOut* vo = nullptr;
      while (!m.final_ready(s.id)) {
        if (!vp_saw_ver && m.try_verified(s.id, &vo)) vp_saw_ver = true;
        if (vp_saw_ver && vo && !vp_did_pf) {
          // Overlap NVMe Engram RowCache warm for every active session's next bonus token with DSpark accept+draft
          // (4-15 ms head start on ALL 4 ranks; hist already holds [0..p0+er-1] from step s's engram_late_rows).
          vp_did_pf = true;
          for (int k = 0; k < n; ++k) {
            if (!s.on[k] || ending[k]) continue;
            if (s.pf_rows[k] > 0 && !s.pf_last[k]) continue;
            const int r0 = vo->sess_row0[k], sr = vo->sess_step_rows[k], er = vo->sess_rows[k], p0 = vo->sess_pos0[k];
            if (sr < 1 || er < 1 || er > sr || r0 < 0 || r0 + sr > vo->step_rows) continue;
            const int next_p = p0 + er;
            if (next_p < 0 || next_p >= e[k].limit) continue;
            const int32_t bonus = vo->row[r0 + er - 1].token;
            if (bonus >= 0 && bonus < model::kVocab)
              m.engram_prefetch_tokens(e[k].slot, next_p, &bonus, 1);
          }
        }
        if (vp_saw_ver && vo && !vp_did_early && (eff_target_s <= 0.0 || now_s() >= deadline)) {
          vp_did_early = true;
          if (sched_pd_enabled() || (vo->ctl & kCtlPause) == 0) {
            bool any_sent = false;
            for (int k = 0; k < n; ++k) {
              if (!s.on[k] || ending[k] || s.pf_rows[k] > 0 || e[k].sp.n_top != 0) continue;
              if ((vo->ctl & (1u << e[k].slot)) != 0) continue;
              const int r0 = vo->sess_row0[k], sr = vo->sess_step_rows[k], er = vo->sess_rows[k], p0 = vo->sess_pos0[k];
              if (sr < 1 || er < 1 || er > sr || r0 < 0 || r0 + sr > vo->step_rows) continue;
              if (p0 + er >= pos_end[k] || end[k].sampled + er >= e[k].max_new) continue;
              bool ok = true;
              for (int j = 0; j < er && ok; ++j) {
                const auto& rr = vo->row[r0 + j];
                if (rr.flags & model::ops::kSampApprox) ok = false;
                for (int q2 = 0; ok && q2 < e[k].n_stop; ++q2)
                  if (rr.token == e[k].stop[q2]) ok = false;
              }
              if (ok && on_early(s.id, k, *vo, r0, er)) any_sent = true;
            }
            if (any_sent) vp_pub_s = now_s();
          }
        }
        if (vpub_mode != 1 && vp_did_early && vp_did_pf) break;  // fall through to ordinary wait()
      }
    }
    const model::SampleOut& o = m.wait(s.id);
    wd.started = 0;
    const double t_after_wait = now_s();
    if (vpub_mode == 2) vpub_prev_s = vp_pub_s > 0.0 ? vp_pub_s : t_after_wait;
    g_t_wait.push_back(t_after_wait);
    for (int k = 0; k < n; ++k) {  // each entry's next rows, the device's choice
      if (!s.on[k]) continue;
      nx[k].rows = o.next_srows[k], nx[k].pos0 = o.next_spos0[k];
      std::copy(o.next_stok[k], o.next_stok[k] + model::ops::kSessTok, nx[k].tok);
    }
    if (!q.empty() && q.front().late) {
      late_rows(q.front());  // the step queued ahead: its rows are known now
    } else if (q.empty() && engram_pf_enabled()) {
      // Not queued ahead: pre-warm next step's rows before gpu_ms sync / snapshots / launch.
      for (int k = 0; k < n; ++k) {
        if (!s.on[k] || ending[k] || (s.pf_rows[k] > 0 && !s.pf_last[k]) ||
            nx[k].rows < 1 || nx[k].pos0 < 0 || nx[k].pos0 >= e[k].limit)
          continue;
        const int nr = std::min(nx[k].rows, std::min<int>(model::ops::kSessTok, e[k].limit - nx[k].pos0));
        if (nr > 0) m.engram_prefetch_tokens(e[k].slot, nx[k].pos0, nx[k].tok, nr);
      }
    }
    g_t_late.push_back(now_s());
    if (i > 4)  // the step before (done; past the graphs' captures): its GPU time by its rows
      stats.gpu_ms[std::min(prev_R, model::kMaxRows)] += m.gpu_ms(prev_id), ++stats.gpu_n[std::min(prev_R, model::kMaxRows)];
    prev_id = s.id, prev_R = o.step_rows;
    ++stats.steps, stats.rows += o.step_rows;
    if (s.ema_eligible && s.launch_S >= 2) {
      int act_s = 0, step_emit = 0;
      for (int k = 0; k < n; ++k)
        if (s.on[k] && !ending[k]) ++act_s, step_emit += o.sess_rows[k];
      if (act_s == s.launch_S && o.step_rows >= 1 && o.step_rows <= model::kMaxRows) {
        const int S_idx = std::clamp(act_s, 1, (int)model::ops::kMaxSess);
        const int b_idx = model::ops::spec_body(o.step_rows) + 1;
        const double est_ms = (double)model::batch_runtime_cost_us(S_idx, b_idx) / 1000.0;
        double& btok_s = g_btok[S_idx];
        double& bms_s = g_bms[S_idx];
        if (bms_s == 0.0) {
          btok_s = (double)step_emit;
          bms_s = est_ms;
        } else {
          constexpr double a = 1.0 / 16.0;
          btok_s += a * ((double)step_emit - btok_s);
          bms_s += a * (est_ms - bms_s);
        }
      }
    }
    for (int k = 0; k < n; ++k) {
      if (!s.on[k]) continue;
      DecodeEnd& d = end[k];
      const int p0 = o.sess_pos0[k], sr = o.sess_step_rows[k], er = o.sess_rows[k], r0 = o.sess_row0[k];
      if (sr < 1 || er < 1 || er > sr || r0 < 0 || r0 + sr > o.step_rows)
        die("spec batch: entry %d: rows %d (%d emitted) from row %d of %d", k, sr, er, r0, o.step_rows);
      if (s.copy && s.rows[k] && s.rows[k] != sr)  // the host's layout is the device's (the Engram lookups were the rows')
        die("spec batch: entry %d: %d rows on the device, %d laid out here (%d from a copy window)", k, sr, s.rows[k],
            s.ncopy[k]);
      if (s.pf_rows[k] > 0) {
        if (sr != s.pf_rows[k] || er != sr || p0 != s.pf_pos0[k])
          die("spec batch: prefill entry %d: got p0=%d sr=%d er=%d, expected p0=%d rows=%d", k, p0, sr, er,
              s.pf_pos0[k], s.pf_rows[k]);
        toks[k].insert(toks[k].end(), s.pf_tok[k], s.pf_tok[k] + sr);
        pf_done_pos[k] = p0 + sr;
        d.written = std::max(d.written, p0 + sr + (s.pf_last[k] ? dspark::draft_rows_batch() : 0));
        const uint32_t pf_cancel_mask = sched_pd_enabled() ? ~kCtlPause : ~0u;
        if (ending[k]) {
          if (sched_pd_enabled() && d.why == kEndPause && s.pf_last[k] && d.sampled < e[k].max_new) {
            snaps(k, e[k].pf_end);
            if (e[k].pe_snap == e[k].pf_end && e[k].handle >= 0) {
              m.use_slot(e[k].slot);
              m.state_snap(e[k].handle, e[k].pe_snap);
              d.pe_snapped = true;
            }
            const int r = r0 + sr - 1;
            const int32_t t = o.row[r].token;
            if (on) on(k, o, r);
            ++d.sampled, ++stats.emitted;
            toks[k].push_back(t);
            if (solo ? (o.ctl & ~kCtlPause) != 0 : (o.ctl & (1u << e[k].slot)) != 0) d.why = kEndCancel;
            else {
              for (int q2 = 0; q2 < e[k].n_stop; ++q2)
                if (t == e[k].stop[q2]) { d.why = kEndStop; break; }
              if (d.why == kEndPause && d.sampled >= e[k].max_new) d.why = kEndLength;
              if (d.why == kEndPause && nx[k].pos0 >= pos_end[k]) d.why = kEndContext;
            }
          } else {
            snaps(k, p0 + sr);
          }
          finish(k, p0 + sr);
          continue;
        }
        snaps(k, p0 + sr);
        if (!s.pf_last[k]) {
          F[k] = p0 + sr - 1, H[k] = p0 + sr;
          bool pstop = false;
          if (solo ? (o.ctl & pf_cancel_mask) != 0 : (o.ctl & (1u << e[k].slot)) != 0) pstop = true, d.why = kEndCancel;
          else if (o.ctl & kCtlPause) pstop = true, d.why = kEndPause;
          if (!pstop) continue;
          ending[k] = 1;
          if (!q.empty() && q.front().on[k]) pend[k] = 1;
          else finish(k, p0 + sr);
          continue;
        }
        // Final prefill chunk (s.pf_last[k]): prompt [pos0, pf_end) committed! Snap pe_snap, emit tok_0, and
        // seamlessly continue into speculative decode on the very next step with 0 teardown!
        if (e[k].pe_snap == e[k].pf_end && e[k].handle >= 0) {
          m.use_slot(e[k].slot);
          m.state_snap(e[k].handle, e[k].pe_snap);
          d.pe_snapped = true;
        }
        const int r = r0 + sr - 1;
        const int32_t t = o.row[r].token;
        if (on) on(k, o, r);
        ++d.sampled, ++stats.emitted;
        toks[k].push_back(t);
        if (copy && !ext && !src[k] && e[k].pf_end < e[k].limit &&
            copy_init(m, e[k].slot, e[k].pf_end, t, own[k]))
          src[k] = &own[k];
        bool pstop = false;
        if (solo ? (o.ctl & pf_cancel_mask) != 0 : (o.ctl & (1u << e[k].slot)) != 0) pstop = true, d.why = kEndCancel;
        for (int q2 = 0; !pstop && q2 < e[k].n_stop; ++q2)
          if (t == e[k].stop[q2]) pstop = true, d.why = kEndStop;
        if (!pstop && d.sampled >= e[k].max_new) pstop = true, d.why = kEndLength;
        if (!pstop && (o.ctl & kCtlPause)) pstop = true, d.why = kEndPause;
        if (!pstop && nx[k].pos0 >= pos_end[k]) pstop = true, d.why = kEndContext;
        F[k] = e[k].pf_end - 1, H[k] = e[k].pf_end;
        if (!pstop) continue;
        ending[k] = 1;
        if (!q.empty() && q.front().on[k]) {
          pend[k] = 1;
        } else if (H[k] > F[k] && H[k] <= feed[k] && d.why != kEndPause) {
          pend[k] = 0;
        } else {
          finish(k, e[k].pf_end);
        }
        continue;
      }
      d.written = std::max(d.written, p0 + std::max(sr, er + dspark::draft_rows_batch()));  // blk7
      if (ending[k]) {
        // On a pause (kCtlPause / kBatchSolo), the queued-ahead verify step already ran on all 4 ranks and verified
        // er tokens starting at p0 == H[k]: harvest and stream them instead of discarding a full wide verify step.
        if (sched_pd_enabled() && d.why == kEndPause && p0 == H[k] && d.sampled < e[k].max_new) {
          if (i > 0 || s.init_verify[k]) {
            ++d.vsteps, d.verified += sr - 1, d.accepted += er - 1;
            ++d.rows_hist[std::clamp(sr - 1, 0, model::kDecodeRows - 1)];
          }
          if (s.ncopy[k] > 0) {
            src[k]->copied(sr - 1, er - 1, std::max(1, std::min(kn.rows, m.spec_batch_rows()) - 1));
            ++d.copy_steps, d.copy_rows += sr - 1, d.copy_acc += er - 1;
          } else {
            rate[k].add(c, er, sr);
            if (src[k]) ++src[k]->idle;
          }
          d.spec_tok = rate[k].tok, d.spec_ms = rate[k].ms;
          const uint32_t solo_cancel_mask = ~kCtlPause;
          bool qstop = false;
          int qu = 0;
          for (int j = 0; j < er && !qstop; ++j) {
            const int r = r0 + j;
            const int32_t t = o.row[r].token;
            if (on) on(k, o, r);
            ++d.sampled, ++qu, ++stats.emitted;
            toks[k].push_back(t);
            if (src[k]) src[k]->feed(t);
            if (solo ? (o.ctl & solo_cancel_mask) != 0 : (o.ctl & (1u << e[k].slot)) != 0) qstop = true, d.why = kEndCancel;
            for (int q2 = 0; !qstop && q2 < e[k].n_stop; ++q2)
              if (t == e[k].stop[q2]) qstop = true, d.why = kEndStop;
            if (!qstop && d.sampled >= e[k].max_new) qstop = true, d.why = kEndLength;
          }
          if (!qstop && nx[k].pos0 >= pos_end[k]) d.why = kEndContext;
          const int F2 = p0 + er - 1, H2 = p0 + qu;
          const int kv_end = H2 <= F2 ? H2 + 1 : F2 + 1;
          snaps(k, kv_end);
          finish(k, kv_end);
          continue;
        }
        // Other ends (stop / length / cancel / context / switch): its rows behind its end commit KV only.
        snaps(k, H[k] + 1);
        finish(k, H[k] + 1);
        continue;
      }
      if (i > 0 || s.init_verify[k]) {
        ++d.vsteps, d.verified += sr - 1, d.accepted += er - 1;
        ++d.rows_hist[std::clamp(sr - 1, 0, model::kDecodeRows - 1)];
      }
      if (s.ncopy[k] > 0) {  // a copy step: its width from here on; the drafts' rate is the draft module's alone
        src[k]->copied(sr - 1, er - 1, std::max(1, std::min(kn.rows, m.spec_batch_rows()) - 1));
        ++d.copy_steps, d.copy_rows += sr - 1, d.copy_acc += er - 1;
      } else {
        rate[k].add(c, er, sr);
        if (src[k]) ++src[k]->idle;
      }
      d.spec_tok = rate[k].tok, d.spec_ms = rate[k].ms;
      // the tokens it emits, until a stop
      const uint32_t solo_cancel_mask = sched_pd_enabled() ? ~kCtlPause : ~0u;
      bool stop = false;
      int u = 0;
      for (int j = 0; j < er && !stop; ++j) {
        const int r = r0 + j;
        const int32_t t = o.row[r].token;
        if (on) on(k, o, r);
        ++d.sampled, ++u, ++stats.emitted;
        toks[k].push_back(t);
        if (src[k]) src[k]->feed(t);
        if (solo ? (o.ctl & solo_cancel_mask) != 0 : (o.ctl & (1u << e[k].slot)) != 0) stop = true, d.why = kEndCancel;
        for (int q2 = 0; !stop && q2 < e[k].n_stop; ++q2)
          if (t == e[k].stop[q2]) stop = true, d.why = kEndStop;
        if (!stop && d.sampled >= e[k].max_new) stop = true, d.why = kEndLength;
      }
      if (!stop && (o.ctl & kCtlPause)) stop = true, d.why = kEndPause;
      if (!stop && nx[k].pos0 >= pos_end[k]) stop = true, d.why = kEndContext;
      // positions p0 .. F hold their final KV; the history now ends at H
      F[k] = p0 + er - 1, H[k] = p0 + u;
      if (!stop) {
        snaps(k, H[k]);
        continue;
      }
      ending[k] = 1;
      if (!q.empty() && q.front().on[k]) {  // its rows in the step queued still run: the KV of its last token too
        pend[k] = 1;
      } else if (H[k] > F[k] && H[k] <= feed[k] && d.why != kEndPause) {  // the next step launched feeds its last token
        pend[k] = 0;
      } else {
        const int kv_end = H[k] <= F[k] ? H[k] + 1 : F[k] + 1;
        snaps(k, kv_end);
        finish(k, kv_end);
      }
    }
    // copy drafts, one request alone (decode_loop): `solo` steps without a copy, and no source in sight: it goes on
    // in the speculative loop
    // copy drafts (DSGB10_COPY_SW): a visit that has not had kn.enter copied tokens accepted leaves at its first step without
    // a copy; and the change waits for the step queued (its tokens count), then ends with nothing queued
    bool sw_now = solo > 0 && n == 1 && live[0] && !ending[0] && src[0] && !src[0]->ready(kn.match) &&
                  src[0]->idle >= (kn.sw && src[0]->acc - src[0]->visit0 < kn.enter ? 1 : solo);
    sw_exit = false;
    if (sw_now && kn.sw && !q.empty() && q.front().on[0]) sw_exit = true, sw_now = false;
    if (sw_now) {
      end[0].why = kEndSwitch;
      ending[0] = 1;
      if (!q.empty() && q.front().on[0]) {
        pend[0] = 1;
      } else {
        const int kv_end = H[0] <= F[0] ? H[0] + 1 : F[0] + 1;
        snaps(0, kv_end);
        finish(0, kv_end);
      }
    }
    if ((c.flags & kBatchSolo) && n > 1) {  // one entry left decoding: it pauses, to go on alone
      int left = 0, k1 = -1;
      for (int k = 0; k < n; ++k)
        if (live[k] && !ending[k]) ++left, k1 = k;
      if (left == 1) {
        end[k1].why = kEndPause;
        ending[k1] = 1;
        if (!q.empty() && q.front().on[k1]) {
          pend[k1] = 1;
        } else {
          const int kv_end = H[k1] <= F[k1] ? H[k1] + 1 : F[k1] + 1;
          snaps(k1, kv_end);
          finish(k1, kv_end);
        }
      }
    }
    bool any = false;
    for (int k = 0; k < n; ++k) any |= on_now(k);
    if (q.empty() && any) {  // not queued ahead: the rows are known now, its lookups go at once
      launch(false, false);
      late_rows(q.back());
    }
    if (c.ahead && !sw_exit && q.size() == 1 && fits()) launch(false, true);
    g_t_launch.push_back(now_s());
  }
  m.use_slot(slot0);
  for (int k = 0; k < n; ++k) {
    if (end[k].why == kEndPause && pf_done_pos[k] >= e[k].pf_end && nx[k].rows > 1 && nx[k].pos0 > 0) {
      const int nr = std::min<int>(nx[k].rows, model::ops::kPfChunkTok);
      end[k].next_pos0 = nx[k].pos0;
      end[k].next_rows = nr;
      std::copy(nx[k].tok, nx[k].tok + nr, end[k].next_tok);
    }
  }
  if (st) *st = stats;
  if (copy && kn.log && on && !solo)
    for (int k = 0; k < n; ++k)
      if (src[k] && src[k]->steps)
        std::fprintf(stderr, "copy: entry %d of %d (slot %d): %d tokens, %d copy steps (%d whole), %d drafts, %d accepted\n",
                     k, n, e[k].slot, end[k].sampled, src[k]->steps, src[k]->whole, src[k]->rows, src[k]->acc);
  return end;
}

void run_batch_prefill(model::Model& m, const Cmd& c, const std::vector<BatchPrefillEntry>& e, Watchdog& wd,
                       const OnBatch& on_first) {
  const int n = (int)e.size(), slot0 = m.slot();
  if (n < 1 || n > model::ops::kMaxSess) die("batch prefill: %d entries", n);
  for (int k = 1; k < n; ++k)
    if ((e[k].sp.flags ^ e[0].sp.flags) & model::kSampGlp) die("mixed GLP batch prefill");
  static const int wave_rows_cap = [] {
    const char* v = std::getenv("DSGB10_BATCH_PREFILL_ROWS");
    return (v && *v) ? std::clamp(std::atoi(v), (int)model::kDecodeRows, (int)model::kMaxRows) : 128;
  }();
  std::vector<int> pin;
  for (const int32_t h : c.live)
    if (h > 0) pin.push_back(h);
  std::vector<std::vector<int32_t>> prompts(n);
  int cold_slots[model::ops::kMaxSess];
  int n_cold = 0;
  int pos[model::ops::kMaxSess] = {};
  for (int k = 0; k < n; ++k) {
    if (e[k].handle >= 0) pin.push_back(e[k].handle);
    const int p0 = std::max(0, (int)e[k].pos0);
    pos[k] = p0;
    if (p0 == 0) cold_slots[n_cold++] = e[k].slot;
    const std::vector<int32_t>& h = m.history(e[k].slot);
    if ((int)h.size() < e[k].n || e[k].n <= p0)
      die("batch prefill: entry %d (slot %d) history %zu < range [%d, %d)", k, e[k].slot, h.size(), p0, e[k].n);
    prompts[k].assign(h.begin() + p0, h.begin() + e[k].n);
  }
  m.state_pin(pin);
  if (n_cold > 0) m.prefill_batch_init(cold_slots, n_cold);
  for (;;) {
    int act = 0;
    for (int k = 0; k < n; ++k)
      if (pos[k] < e[k].n) ++act;
    if (act == 0) break;
    // attn kv_write + compressor_emit carry ring has 16 slots (pos & 15): up to 16 rows/session/wave is 100% race-free,
    // and wave_rows_cap (default 128) keeps R inside the 255 GB/s wide16 MoE & 128-row accept_batch fast path.
    const int row_lim = sched_pd_enabled() ? wave_rows_cap : model::kMaxRows;
    const int per = std::clamp(row_lim / act, 1, 16);
    model::Batch b{};
    b.prefill_wave = true;
    int R = 0, si = 0;
    int entry_of_sess[model::ops::kMaxSess];
    int last_row[model::ops::kMaxSess];
    for (int k = 0; k < n; ++k) last_row[k] = -1;
    for (int k = 0; k < n; ++k) {
      if (pos[k] >= e[k].n) continue;
      const int take = std::min(per, e[k].n - pos[k]);
      const int base0 = pos[k] - std::max(0, (int)e[k].pos0);
      entry_of_sess[si] = k;
      b.sp[si] = e[k].sp;
      for (int j = 0; j < take; ++j) {
        b.tokens[R] = prompts[k][base0 + j];
        b.pos[R] = pos[k] + j;
        b.slot[R] = e[k].slot;
        b.sess[R] = si;
        ++R;
      }
      if (pos[k] + take == e[k].n) last_row[k] = R - 1;
      ++si;
    }
    b.R = R;
    b.nsess = si;
    wd.started = now_s();
    const model::SampleOut& o = m.prefill_batch_step(b);
    wd.started = 0;
    for (int s = 0; s < si; ++s) {
      const int k = entry_of_sess[s];
      const int p0 = pos[k];
      const int take = std::min(per, e[k].n - p0);
      const int p1 = p0 + take;
      const int se = e[k].snap_every > 0 ? e[k].snap_every : c.snap_every;
      if (se > 0 && e[k].handle > 0) {
        for (int sn = (p0 / se + 1) * se; sn <= p1; sn += se) {
          if (sn >= 128) {
            m.use_slot(e[k].slot);
            m.state_snap(e[k].handle, sn);
          }
        }
      }
      pos[k] = p1;
      if (last_row[k] >= 0) {
        if (e[k].pe_snap > 0 && e[k].handle > 0) {
          m.use_slot(e[k].slot);
          m.state_snap(e[k].handle, e[k].pe_snap);
        }
        if (on_first) on_first(k, o, last_row[k]);
        if (engram_pf_enabled()) {
          const int next_p = e[k].n;
          const int32_t tok0 = o.row[last_row[k]].token;
          if (next_p >= 0 && next_p < m.slot_ctx(e[k].slot) && tok0 >= 0 && tok0 < model::kVocab)
            m.engram_prefetch_tokens(e[k].slot, next_p, &tok0, 1);
        }
      }
    }
  }
  m.use_slot(slot0);
  wd.started = now_s();
  m.drain();
  wd.started = 0;
}

void follow(model::Model& m, comm::Ring& ring, Watchdog& wd, int rank) {
  bool prof = false;
  int32_t sampled[model::kMaxRows];
  for (;;) {
    const Cmd c = bcast(ring, Cmd{});
    if (c.op == kCmdStop) break;
    NVTX_RANGE("cmd %d pos0 %d rows %d n %d", c.op, c.pos0, c.rows, c.n);
    if ((c.flags & model::kFlagProfile) && !prof) {
      CUDA_CHECK(cudaProfilerStart());
      prof = true;
    }
    apply_ops(m, c);         // first, whatever the command
    (void)m.state_evicted();  // rank 0's server keeps track of the sessions
    if (c.op == kCmdStep) {
      wd.started = now_s();
      m.step(to_ctl(c), sampled, nullptr);
      wd.started = 0;
    } else if (c.op == kCmdDecode) {
      decode_loop(m, c, wd, nullptr);
    } else if (c.op == kCmdBatch || c.op == kCmdSpecBatch) {
      std::vector<BatchEntry> e(c.n);
      bcast_payload(ring, e.data(), e.size() * sizeof(BatchEntry), rank);
      if (c.op == kCmdSpecBatch) spec_batch_loop(m, c, e, wd, nullptr);
      else batch_loop(m, c, e, wd, nullptr);
    } else if (c.op == kCmdBatchTf) {
      std::vector<BatchEntry> e;
      std::vector<std::vector<int32_t>> t;
      bcast_tf(ring, c, e, t, rank);
      batch_tf_loop(m, c, e, t, wd, nullptr);
    } else if (c.op == kCmdTokens) {
      std::vector<int32_t> t(c.n);
      bcast_payload(ring, t.data(), t.size() * 4, rank);
      if (c.delta) {  // copy drafts (DSGB10_COPY_DELTA): this rank's history below pos0 is rank 0's, or the matchers part
        const std::vector<int32_t>& hh = m.history(c.slot);
        if ((int)hh.size() < c.pos0 || copy_hist_hash(hh.data(), c.pos0) != c.hist_hash)
          die("copy delta: rank %d's history of slot %d (%zu tokens) is not rank 0's below %d", rank, c.slot, hh.size(),
              c.pos0);
      }
      m.set_tokens(c.pos0, c.n, t.data());
      if (c.n > 0) m.engram_prefetch_tokens(m.slot(), c.pos0, t.data(), std::min(c.n, 16384));
      std::vector<int32_t> pr(std::max(0, c.n_pred));  // copy drafts: the request's prediction
      if (c.n_pred > 0) bcast_payload(ring, pr.data(), pr.size() * 4, rank);
      set_prediction(m.slot(), pr.data(), (int)pr.size());
    } else if (c.op == kCmdImages) {
      if (c.n <= 0) {
        m.set_images(0, nullptr, nullptr, nullptr);
      } else {
        std::vector<int32_t> lh(2 * c.n);
        bcast_payload(ring, lh.data(), lh.size() * 4, rank);
        size_t rows = 0;
        for (int i = 0; i < c.n; ++i) rows += lh[c.n + i] - lh[i];
        std::vector<uint16_t> img(rows * 5120);
        bcast_payload(ring, img.data(), img.size() * 2, rank);
        m.set_images(c.n, lh.data(), lh.data() + c.n, img.data());
      }
    } else if (c.op == kCmdPrefill) {
      wd.started = now_s();
      const uint64_t n = run_prefill(m, c);
      if (n != ~0ull) {
        const model::SampleOut& o = m.wait(n);
        if (engram_pf_enabled()) {
          const int next_p = c.pos0 + c.rows;
          const int32_t tok0 = o.row[0].token;
          if (next_p >= 0 && next_p < m.slot_ctx(m.slot()) && tok0 >= 0 && tok0 < model::kVocab)
            m.engram_prefetch_tokens(m.slot(), next_p, &tok0, 1);
        }
      }
      m.drain();
      wd.started = 0;
    } else if (c.op == kCmdRows) {
      wd.started = now_s();
      const model::SampleOut& o = m.wait(run_rows(m, c));
      if (engram_pf_enabled() && c.rows >= 1 && c.rows <= model::kMaxRows) {
        const int next_p = c.pos0 + c.rows;
        const int lim = m.slot_ctx(m.slot());
        const int32_t tok0 = o.row[c.rows - 1].token;
        if (next_p >= 0 && next_p < lim && tok0 >= 0 && tok0 < model::kVocab) {
          int32_t pf_tok[1 + model::ops::kDrafts];
          pf_tok[0] = tok0;
          int pn = 1;
          if (m.spec()) {
            const int cap = std::min(model::ops::kDrafts, dspark::draft_rows());
            for (int j = 0; j < cap && next_p + pn < lim; ++j) {
              if (o.drafts[j] < 0 || o.drafts[j] >= model::kVocab) break;
              pf_tok[pn++] = o.drafts[j];
            }
          }
          m.engram_prefetch_tokens(m.slot(), next_p, pf_tok, pn);
        }
      }
      wd.started = 0;
    } else if (c.op == kCmdBatchPrefill) {
      std::vector<BatchPrefillEntry> e(c.n);
      bcast_payload(ring, e.data(), e.size() * sizeof(BatchPrefillEntry), rank);
      run_batch_prefill(m, c, e, wd, nullptr);
    } else if (c.op != kCmdState) {
      die("rank %d: unknown command %d", rank, c.op);
    }
  }
  if (prof) CUDA_CHECK(cudaProfilerStop());
}

}  // namespace srv
