// Rank 0 as a server (serve.h, docs/protocol.md).
//
// Threads: the reader takes the front-end's frames (a new connection replaces the old one, whose
// requests then count as cancelled); the writer sends HELLO / TOKENS / DONE, so the engine never
// blocks on the socket; the engine (the caller's thread) runs the requests, every model call mirrored on
// the other ranks by a command (cmd.h).
//
// Scheduling (docs/batching.md, B1 and B2). A request's first run prefills its prompt into a session slot
// and sends its first token; then it decodes with the others, as many as there are slots, a row each
// per step (batch_loop), or alone through the speculative loop (with drafts). A request that comes while
// others decode pauses them (prefill first), if it can have a slot: a free one, one whose session no
// request uses, or, with time-slicing (--slice), the slot of the paused request whose turn comes last.
// While more requests decode than there are slots, they take turns of --slice tokens. One slot is B1:
// one request decodes at a time, and a new one pauses it.
//
// Sessions. Each slot's working state (window rings, compressor carries, compressed caches) belongs to
// one session, live there. Every other kept session lives in the store (state.cu): its compressed
// caches by pages, an end snapshot (the whole ring and the carries at its last position) and window
// snapshots (the ring's last 128 positions) at the end of its last prompt and every snap_every positions,
// thinned further back (keep_snap). A request continues from the longest common prefix p of the session's history and its prompt
// (at most n - 1: the last prompt position runs again for its logits), restarting at the largest
// position q <= p from which the state can be rebuilt exactly:
//   - live: the working ring still holds q - 127 .. q - 1 when q >= E - 128 (E: the history's end),
//     and a ratio-2 entry completing at an odd q finds q - 1's projection in the carry when q - 1 >= E - 16;
//   - the end snapshot: the same about its position;
//   - a window snapshot at s: q = s (s even) or s - 1 (no carry is kept with it, so q is even);
//   - otherwise q = 0.
// The compressed caches are per position and append-only: entries below q are kept as they are (in the
// working buffers, or loaded from the store's pages); entries from q on are rewritten as the prefill
// passes them, and no row reads an entry beyond its own position.
// The ring's entries are exact for positions [max(lo, w - 256), end) and the carries' for [max(clo,
// w - 16), end): lo is where the state's lineage begins (a restored snapshot's first position), w past
// the last position anything wrote (a queued step, rejected drafts, the draft module's block keys).
// The draft module's windows (DSpark) follow the ring: every snapshot and restart carries them.
//
// CED (ServeOptions::ced, docs/ced.md): a turn of at least 128 new positions (n - q >= 128) runs the
// encoder over them and replays the decoder over [n - 128, n) from fresh rings, so it needs only the
// encoder's state at q; a shorter one runs every layer (an exact continuation) and needs the decoder
// layers' rings too. Those are not valid everywhere: window snapshots taken inside a CED prefill hold
// the encoder's rings only (Session::enc_snaps), and the live rings are valid from dec_lo on (from the
// replay's first position after a CED turn; nowhere after a cancelled one). The draft module's windows
// are the decoder's: the replay seeds them, and the encoder's snapshots hold none.
//
// Kept sessions (docs/engine.md): a planned stop moves the sessions to the disk tier and every rank
// indexes its file (state.cu); this server writes their histories beside it (keep). The next start
// whose store reused those files reads them back in (load_kept), and the front-end's session ids find
// their sessions as before the stop.
#include "dspark/dspark.h"
#include "server/serve.h"
#include "server/copy.h"

#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <vector>

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include "common/check.h"
#include "model/nvtx.h"
#include "common/frontend_protocol.h"
#include "common/keepfile.h"
#include "webui/telemetry_hub.hpp"
#include "webui/webui_server.hpp"

namespace srv {
namespace {

// Image rows plus room for a 1M-token prompt and framing; matches frontend/src/protocol.rs.
constexpr uint32_t kMaxFrame = fe::kMaxImages * fe::kMaxImageRows * fe::kImageDim * 2u + (8u << 20);
constexpr int kIoCpu = 12;

std::atomic<bool> g_stop{false};
bool g_prof = false;  // rank 0 opened nsys's capture range (--profile-from-req)
void on_signal(int) { g_stop = true; }

bool read_all(int fd, void* p, size_t n) {
  auto* b = static_cast<char*>(p);
  while (n > 0) {
    const ssize_t r = read(fd, b, n);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    b += r;
    n -= size_t(r);
  }
  return true;
}

bool write_all(int fd, const void* p, size_t n) {
  auto* b = static_cast<const char*>(p);
  while (n > 0) {
    const ssize_t r = write(fd, b, n);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    b += r;
    n -= size_t(r);
  }
  return true;
}

uint64_t us(double s) { return s > 0 ? uint64_t(s * 1e6) : 0; }

double unix_now() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

// One front-end connection. Once it is closed or replaced its requests count as cancelled and frames
// for it are dropped; the descriptor closes with the last reference.
struct Conn {
  const int fd;
  std::atomic<bool> dead{false};
  std::mutex mu;
  std::set<uint64_t> cancel;  // CANCELs received (ids are per connection)
  explicit Conn(int f) : fd(f) {}
  ~Conn() { close(fd); }
  void kill() {
    if (!dead.exchange(true)) shutdown(fd, SHUT_RDWR);
  }
};
using ConnP = std::shared_ptr<Conn>;

struct Request {
  ConnP conn;
  fe::SubmitHeader h{};
  std::vector<int32_t> stop, prompt;
  double t_recv = 0;
  // vision (fe::kFlagImages): the image spans and their rows, bf16 [sum rows][kImageDim]; empty for text
  std::vector<fe::ImageSpan> spans;
  std::vector<uint16_t> img;
  std::vector<int32_t> pred;  // copy drafts (fe::kFlagPrediction): the client's prediction as token ids
};

struct Event {
  bool release = false;
  uint64_t session = 0;  // release
  Request rq;            // submit
};

// A frame: header, fixed struct, then arrays.
struct Frame {
  std::vector<char> buf;
  explicit Frame(uint16_t type) : buf(sizeof(fe::FrameHeader)) {
    const fe::FrameHeader h{0, type, 0};
    std::memcpy(buf.data(), &h, sizeof h);
  }
  template <class T>
  Frame& add(const T* p, size_t n = 1) {
    const char* c = reinterpret_cast<const char*>(p);
    buf.insert(buf.end(), c, c + n * sizeof(T));
    return *this;
  }
  std::vector<char> take() {
    const uint32_t size = uint32_t(buf.size() - sizeof(fe::FrameHeader));
    std::memcpy(buf.data(), &size, sizeof size);
    return std::move(buf);
  }
};

class Io {
 public:
  const bool glp_enabled;
  Io(const std::string& path, std::vector<char> hello, bool enabled) : glp_enabled(enabled), path_(path), hello_(std::move(hello)) {
    lfd_ = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (lfd_ < 0 || path.size() >= sizeof addr.sun_path) die("serve: cannot make the socket %s", path.c_str());
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
    struct stat st{};
    if (lstat(path.c_str(), &st) == 0) {
      if (!S_ISSOCK(st.st_mode)) die("serve: refusing to unlink non-socket file at %s", path.c_str());
      unlink(path.c_str());
    }
    const mode_t old = umask(0177);  // the socket is created 0600
    const int rc = bind(lfd_, reinterpret_cast<sockaddr*>(&addr), sizeof addr);
    umask(old);
    if (rc != 0 || listen(lfd_, 4) != 0) die("serve: cannot listen on %s: %s", path.c_str(), std::strerror(errno));
    chmod(path.c_str(), 0600);
    rd_ = std::thread([this] {
      pin_self(kIoCpu);
      reader();
    });
    wr_ = std::thread([this] {
      pin_self(kIoCpu);
      writer();
    });
  }
  ~Io() {
    stop_ = true;
    wcv_.notify_all();
    rd_.join();
    wr_.join();
    close(lfd_);
    unlink(path_.c_str());
  }
  bool pop(Event& e, int timeout_ms) {
    std::unique_lock<std::mutex> l(mu_);
    if (!cv_.wait_for(l, std::chrono::milliseconds(timeout_ms), [&] { return !ev_.empty(); })) return false;
    e = std::move(ev_.front());
    ev_.pop_front();
    return true;
  }
  // a SUBMIT waits to be taken (time-slicing pauses the decode in flight for it)
  bool submit_waiting() {
    std::lock_guard<std::mutex> l(mu_);
    for (const Event& e : ev_)
      if (!e.release && !e.rq.conn->dead) return true;
    return false;
  }
  void send(const ConnP& c, std::vector<char> f) {
    if (c->dead) return;
    {
      std::lock_guard<std::mutex> l(wmu_);
      out_.emplace_back(c, std::move(f));
    }
    wcv_.notify_one();
  }
  static bool cancelled(const Request& r) {
    if (r.conn->dead || g_stop) return true;  // a stopping server ends the request in flight
    std::lock_guard<std::mutex> l(r.conn->mu);
    return r.conn->cancel.count(r.h.req_id) > 0;
  }
  // the server's stop ends r, not its client or its front-end going away
  static bool stopping(const Request& r) {
    if (!g_stop || r.conn->dead) return false;
    std::lock_guard<std::mutex> l(r.conn->mu);
    return r.conn->cancel.count(r.h.req_id) == 0;
  }
  static void forget(const Request& r) {
    std::lock_guard<std::mutex> l(r.conn->mu);
    r.conn->cancel.erase(r.h.req_id);
  }

 private:
  void push(Event&& e) {
    {
      std::lock_guard<std::mutex> l(mu_);
      ev_.push_back(std::move(e));
    }
    cv_.notify_one();
  }

  // One frame from c: false when the connection is to be closed.
  bool frame(const ConnP& c) {
    fe::FrameHeader h;
    if (!read_all(c->fd, &h, sizeof h) || h.size > kMaxFrame) return false;
    std::vector<char> p(h.size);
    if (!p.empty() && !read_all(c->fd, p.data(), p.size())) return false;
    if (h.type == fe::kHello) {
      fe::HelloFe hi;
      if (p.size() < sizeof hi) return false;
      std::memcpy(&hi, p.data(), sizeof hi);
      if (hi.version != fe::kVersion) {
        std::fprintf(stderr, "serve: front-end speaks version %u, not %u\n", hi.version, fe::kVersion);
        return false;
      }
    } else if (h.type == fe::kSubmit) {
      Event e;
      Request& r = e.rq;
      if (p.size() < sizeof r.h) return false;
      std::memcpy(&r.h, p.data(), sizeof r.h);
      const bool tag = (r.h.flags & fe::kFlagGlp) != 0;
      if ((tag && !glp_enabled) || tag != bool(r.h.session_id & fe::kGlpSession) ||
          (r.h.base_session_id && ((r.h.base_session_id ^ r.h.session_id) & fe::kGlpSession)))
        return false;
      const size_t npred = (r.h.flags & fe::kFlagPrediction) ? r.h.reserved : 0;  // copy drafts: the prediction
      const size_t base = sizeof r.h + 4 * (size_t(r.h.n_stop_ids) + r.h.n_prompt + npred);
      if (!(r.h.flags & fe::kFlagImages) ? p.size() != base : p.size() < base + 4) return false;
      r.stop.resize(r.h.n_stop_ids);
      r.prompt.resize(r.h.n_prompt);
      const char* a = p.data() + sizeof r.h;
      if (!r.stop.empty()) std::memcpy(r.stop.data(), a, r.stop.size() * 4);
      if (!r.prompt.empty()) std::memcpy(r.prompt.data(), a + r.stop.size() * 4, r.prompt.size() * 4);
      if (npred) {
        r.pred.resize(std::min<size_t>(npred, 1u << 18));
        std::memcpy(r.pred.data(), a + (r.stop.size() + r.prompt.size()) * 4, r.pred.size() * 4);
        for (int32_t& t : r.pred)
          if (t < 0 || t >= model::kVocab) t = -1;  // never a draft
      }
      if (r.h.flags & fe::kFlagImages) {  // vision: n, the spans, their rows
        uint32_t ni = 0;
        std::memcpy(&ni, p.data() + base, 4);
        if (ni < 1 || ni > fe::kMaxImages || p.size() < base + 4 + ni * sizeof(fe::ImageSpan)) return false;
        r.spans.resize(ni);
        std::memcpy(r.spans.data(), p.data() + base + 4, ni * sizeof(fe::ImageSpan));
        size_t rows = 0;
        for (const auto& s : r.spans) {
          if (s.rows < 3 || s.rows > fe::kMaxImageRows) return false;
          rows += s.rows;
        }
        const size_t off = base + 4 + ni * sizeof(fe::ImageSpan);
        if (p.size() != off + rows * fe::kImageDim * 2) return false;
        r.img.resize(rows * fe::kImageDim);
        std::memcpy(r.img.data(), p.data() + off, r.img.size() * 2);
      }
      r.conn = c;
      r.t_recv = now_s();
      push(std::move(e));
    } else if (h.type == fe::kCancel) {
      fe::Cancel x;
      if (p.size() < sizeof x) return false;
      std::memcpy(&x, p.data(), sizeof x);
      std::lock_guard<std::mutex> l(c->mu);
      if (c->cancel.size() > 4096) c->cancel.clear();  // ids of requests long gone
      c->cancel.insert(x.req_id);
    } else if (h.type == fe::kRelease) {
      fe::Release x;
      if (p.size() < sizeof x) return false;
      std::memcpy(&x, p.data(), sizeof x);
      Event e;
      e.release = true;
      e.session = x.session_id;
      push(std::move(e));
    }  // other types are skipped
    return true;
  }

  void reader() {
    ConnP cur;
    while (!stop_) {
      pollfd fds[2] = {{lfd_, POLLIN, 0}, {cur ? cur->fd : -1, POLLIN, 0}};
      if (poll(fds, 2, 200) <= 0) continue;
      if (fds[0].revents & POLLIN) {
        const int fd = accept4(lfd_, nullptr, nullptr, SOCK_CLOEXEC);
        if (fd >= 0) {
          if (cur) cur->kill();  // the new front-end replaces the old one
          cur = std::make_shared<Conn>(fd);
          send(cur, hello_);
          std::printf("serve: front-end connected\n");
        }
        continue;
      }
      if (cur && fds[1].revents && !frame(cur)) {
        cur->kill();
        cur.reset();
        std::printf("serve: front-end disconnected\n");
      }
    }
    if (cur) cur->kill();
  }

  void writer() {
    for (;;) {
      std::pair<ConnP, std::vector<char>> f;
      {
        std::unique_lock<std::mutex> l(wmu_);
        wcv_.wait(l, [&] { return stop_ || !out_.empty(); });
        if (stop_) return;
        f = std::move(out_.front());
        out_.pop_front();
      }
      if (!f.first->dead && !write_all(f.first->fd, f.second.data(), f.second.size())) f.first->kill();
    }
  }

  std::string path_;
  std::vector<char> hello_;
  int lfd_ = -1;
  std::atomic<bool> stop_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Event> ev_;
  std::mutex wmu_;
  std::condition_variable wcv_;
  std::deque<std::pair<ConnP, std::vector<char>>> out_;
  std::thread rd_, wr_;
};

struct Session {
  int h = 0;                   // the store's handle, the same on every rank
  int slot = -1;               // the slot whose working state is this session's (-1: none, the store's only)
  std::vector<int32_t> hist;   // the tokens whose state the session holds: positions [0, size)
  uint64_t used = 0;           // LRU clock
  int pe_snap = -1;            // the snapshot at its last prompt's end (when not a multiple of snap_every)
  int lo = 0, clo = 0, w = 0;  // the live state's exact ranges (the comment at the top)
  int end_lo = 0, end_clo = 0, end_w = 0;  // the end snapshot's
  // CED: the decoder layers' rings hold valid positions from dec_lo on (kNever: none), the end
  // snapshot's from end_dec_lo on; window snapshots holding the encoder layers' rings only
  int dec_lo = 0, end_dec_lo = 0;
  std::vector<int> enc_snaps;
  double t_used = 0;  // unix time of its last request (kept sessions age out by it)
  // WARM (DSGB10_REUSE_EXACT): positions [0, pf) of the history hold what the prefill path computed (a cold
  // prefill's bits); from pf on they are the decode step's (generated tokens, a step of prompt rows)
  int pf = 0;
};

// WARM: DSGB10_REUSE_EXACT=L (default 0: as before).
//   1: a prompt's short remainder (at most --small-rows positions after the restart point) runs through the prefill
//      path, not as a decode step. The step and the prefill sum in different orders, so the step's rerun of a
//      prefilled position left a state that is not the cold prefill's: the same request again (its whole prompt
//      reused but the last position) gave a different greedy text at close calls. With 1 it gives the cold text.
//   2: also, a request restarts only where every earlier position came from the prefill path (never inside or after
//      generated tokens, which the decode step computed), and where the turn runs as a cold prefill would (CED: at
//      least 128 positions before the prompt's end, when the prompt has 128). Then every reply is the cold reply of
//      its prompt, whatever the engine holds; a follow-up turn prefills the previous answer again.
// A time-sliced request's resume keeps the step (it reruns a position the step computed).
int reuse_exact() {
  static const int v = [] {
    const char* e = getenv("DSGB10_REUSE_EXACT");
    const int x = e ? atoi(e) : 0;
    if (x) std::printf("serve: DSGB10_REUSE_EXACT=%d\n", x);
    return x;
  }();
  return v;
}

// Multi-turn short tool-response fast path (DSGB10_REUSE_ROWS=<max_rem>, default 0: untouched).
//   0: off (preserves DSGB10_REUSE_EXACT and --small-rows behavior bit-for-bit).
//   1: enable CUDA-graphed kCmdRows for reused-prefix (q > 0) remainders <= --small-rows (default 8),
//      overriding DSGB10_REUSE_EXACT=1 while respecting DSGB10_REUSE_EXACT=2.
//  >1: enable chunked kCmdRows (<= kMaxSessRows = 8 per launch) for reused-prefix remainders <= min(val, 127).
int reuse_rows() {
  static const int v = [] {
    const char* e = getenv("DSGB10_REUSE_ROWS");
    const int x = e ? atoi(e) : 0;
    if (x > 0) std::printf("serve: DSGB10_REUSE_ROWS=%d\n", x);
    return x > 0 ? x : 0;
  }();
  return v;
}

bool engram_pf_enabled() {
  static const bool on = [] {
    const char* e = getenv("DSGB10_ENGRAM_PREFETCH");
    return e && *e && atoi(e) != 0;
  }();
  return on;
}

// DSGB10_END_EARLY=1 (default 0: as before). A request that ends while others of its run go on (its stop id, its
// max_new_tokens, or its cancel seen) gets its DONE at that token, not when the run returns: its client's stream closes
// at once. Its session stays in flight until the run returns (finish() does the rest, unchanged), and from then on the
// next request that arrives pauses the run as an arrival does when a slot is free: the run returns, the ended requests'
// sessions are kept and their slots can be taken. No step's rows or arithmetic change; without an arrival nothing but
// the time of the DONE does.
bool end_early() {
  static const bool v = [] {
    const char* e = getenv("DSGB10_END_EARLY");
    const bool x = e && atoi(e) > 0;
    if (x) std::printf("serve: DSGB10_END_EARLY=1: a request's DONE goes out at the step where it ends\n");
    return x;
  }();
  return v;
}

// Non-PD-disaggregated interleaved P/D scheduler (DSGB10_SCHED_PD=1, default on; 0 restores legacy A/B behavior):
//   1. Coalesces concurrent warm incremental turns (delta < 128) + short cold prompts into unified multi-session waves.
//   2. Harvests verified tokens from queued-ahead drain steps on kCtlPause instead of discarding wide verify steps.
//   3. Primes sp.ss[0] during kCmdRows so solo decode_one enters launch_verify directly (skipping 20 ms 0-draft step 0).
//   4. Fuses prompt-end window snapshots (pe_snap) into kCmdRows / kCmdPrefill / kCmdBatchPrefill (0 extra TCP bcasts).
//   5. Streams early verified bursts even when arrivals are queued, and bounds continuous long-prefill pauses.
bool sched_pd_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("DSGB10_SCHED_PD");
    const bool x = !e || !*e || std::atoi(e) != 0;
    if (x) std::printf("serve: DSGB10_SCHED_PD=1: interleaved P/D scheduler active\n");
    return x;
  }();
  return v;
}

// The server's index of a planned stop's kept sessions (keep(); keepfile.h: 0600 in a 0700 directory,
// whole or not at all): a header, then each session: id, handle, restart ranges, LRU clock and time,
// history, encoder-only snapshots.
constexpr char kSrvMagic[8] = {'D', 'S', 'G', 'B', '1', '0', 'S', '1'};
struct SrvHeader {
  char magic[8];
  uint64_t gen;  // the store's (state.cu): both indexes come from the same stop
  int64_t written;
  int32_t n_sess, next_h;
  uint64_t clock;
  uint64_t body_bytes, body_hash;
};

constexpr int kReplay = 128;          // CED's decoder replay
constexpr int kEarlySnap = 192;       // early shared-prefix snapshot anchor (<= 228-tok system prompt, %64 == 0)
constexpr int kSysPromptSnapMult = 16; // permanently retain dense snapshots across [0 .. 16*snap_every] (0..16K Claude Code system+tools prefix)
constexpr int kNever = 1 << 30;       // Session::dec_lo of rings that are valid nowhere
std::atomic<bool> g_pd_agent_snaps{false}; // enabled in auto/prefill/custom modes; disabled in normal max-speed (decode) mode

// The window snapshots a session keeps, by their distance d from its history's end E: every one (each
// `every` positions) while d < 8 * every (and across [0 .. 16 * every] when sched_pd_enabled() in agent
// modes so Claude Code subagent forks & /compact resumes in 100K-1M sessions always hit the 8K-16K
// system+tools prefix snapshot); further back those at multiples of every * 2^k, k = 1, 2, ... as d passes 8, 16, 32...
bool keep_snap(int s, int E, int every) {
  if (sched_pd_enabled() && g_pd_agent_snaps.load(std::memory_order_relaxed) &&
      (int64_t)s <= (int64_t)kSysPromptSnapMult * every)
    return true;
  const int64_t d = (int64_t)E - s, dense = 8ll * every;
  if (d < dense) return true;
  int64_t g = 2ll * every;
  for (int64_t lim = 2 * dense; d >= lim; lim *= 2) g *= 2;
  return s % g == 0;
}

enum { kCold, kLive, kEnd, kSnap };
const char* const kHow[] = {"cold", "live", "end", "snapshot"};
struct Plan {
  int q = 0, how = kCold, snap = -1;
};

int lcp(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  const size_t n = std::min(a.size(), b.size());
  size_t i = 0;
  while (i < n && a[i] == b[i]) ++i;
  return (int)i;
}

// A run's time split for the log: host ms from its start to the prompt's tokens and state operations
// issued (and their GPU time), the chunks' GPU time (Model::prefill_split; rows: steps of run_rows), host
// ms from the first token to the decode command, and from it to the first sample.
struct Turn {
  double ops_ms = 0, ops_gpu_ms = 0, rows_ms = 0, tail_ms = 0, dec1_ms = -1;
  float pf[4] = {};
  int chunks = 0;
  bool pending = false;  // the last chunk's split, read once the first token is out
  void add_split(const model::Model& m) {
    float f[4];
    m.prefill_split(f);
    for (int i = 0; i < 4; ++i) pf[i] += f[i];
  }
};

// A request from its start to its DONE. Between its runs (decode with the others, or alone) it waits in
// the turns; its next token to feed is out.back(), at position prompt + out - 1 (fed again if its KV is
// there already: the same values). A request whose session lost its slot resumes from the store: the
// prompt and the tokens sent so far, one row.
struct Flight {
  Request rq;
  model::Sampling sp;        // the seed fixed at the start: each run samples what one run would
  std::vector<int32_t> out;  // the tokens sent
  int q = 0;                 // the first run's restart point (DONE's cached tokens), its plan and split
  Plan pl;
  Turn tu;
  double t_start = 0, t_first = 0, t_paused = 0;
  double paused_s = 0, resume_s = 0, dec_s = 0;  // waiting in turn, resuming (to each first token), decoding
  int slices = 0, decoded = 0, batched = 0;  // runs; tokens decoded, of them in batches
  DecodeEnd de;                      // the slices' drafts, summed
  double spec_tok = 1, spec_ms = 0;  // the drafts' rate (SpecRate) from slice to slice
  double t_done = 0;                 // DSGB10_END_EARLY: when its DONE went out inside its run (0: not yet), and its reason
  uint32_t why_done = 0;
  int pe_snap_want = 0;              // piggybacked prefill: prompt-end window snapshot position to fuse on pf_last
  int hot_slot = -1;                 // hot draft continuation across batch pauses when slot epoch matches
  uint64_t hot_epoch = 0;
  int hot_pos0 = 0, hot_rows = 0;
  int32_t hot_tok[model::ops::kPfChunkTok] = {};
};

// b's drafts and steps added to a's (a request's decode slices)
void add(DecodeEnd& a, const DecodeEnd& b) {
  a.vsteps += b.vsteps, a.verified += b.verified, a.accepted += b.accepted;
  for (int r = 0; r < model::kDecodeRows; ++r) a.rows_hist[r] += b.rows_hist[r];
  for (int r = 0; r <= model::kMaxRows; ++r) a.gpu_ms[r] += b.gpu_ms[r], a.gpu_n[r] += b.gpu_n[r];
  if (b.gate_n) {
    a.gate_min = a.gate_n ? std::min(a.gate_min, b.gate_min) : b.gate_min;
    a.gate_max = a.gate_n ? std::max(a.gate_max, b.gate_max) : b.gate_max;
    a.gate_sum += b.gate_sum, a.gate_n += b.gate_n;
  }
}

enum PdMode : int { kPdPrefill = 0, kPdAuto = 1, kPdDecode = 2, kPdCustom = 3 };

struct PdPolicy {
  PdMode mode = kPdDecode;
  int piggy_max = 48;
  int min_steps = 3;
  int max_pause_ms = 260;
  int burst_steps = 4;
  bool operator==(const PdPolicy& o) const {
    return mode == o.mode && piggy_max == o.piggy_max && min_steps == o.min_steps &&
           max_pause_ms == o.max_pause_ms && burst_steps == o.burst_steps;
  }
};

const char* pd_mode_str(PdMode m) {
  switch (m) {
    case kPdPrefill: return "prefill";
    case kPdAuto: return "auto";
    case kPdDecode: return "decode";
    case kPdCustom: return "custom";
  }
  return "prefill";
}

bool parse_pd_mode_str(const std::string& raw, PdMode& out) {
  std::string s;
  s.reserve(raw.size());
  for (unsigned char c : raw) {
    if (c > ' ') s.push_back((c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : char(c));
  }
  if (s == "prefill" || s == "prefill-first" || s == "prefill_first" || s == "ttft") {
    out = kPdPrefill;
    return true;
  }
  if (s == "auto" || s == "dynamic" || s == "balanced") {
    out = kPdAuto;
    return true;
  }
  if (s == "decode" || s == "normal" || s == "standard" || s == "max" ||
      s == "decode-first" || s == "decode_first" || s == "itl") {
    out = kPdDecode;
    return true;
  }
  if (s == "custom") {
    out = kPdCustom;
    return true;
  }
  return false;
}

PdPolicy pd_preset_for(PdMode m) {
  PdPolicy p;
  p.mode = m;
  switch (m) {
    case kPdPrefill:
      p.piggy_max = 64;
      p.min_steps = 1;
      p.max_pause_ms = 800;
      p.burst_steps = 2;
      break;
    case kPdAuto:
      p.piggy_max = 64;
      p.min_steps = 1;
      p.max_pause_ms = 650;
      p.burst_steps = 2;
      break;
    case kPdDecode:
      p.piggy_max = 48;
      p.min_steps = 3;
      p.max_pause_ms = 260;
      p.burst_steps = 4;
      break;
    case kPdCustom:
      p.piggy_max = 64;
      p.min_steps = 1;
      p.max_pause_ms = 650;
      p.burst_steps = 2;
      break;
  }
  return p;
}

std::string resolve_pd_policy_path() {
  if (const char* e = std::getenv("DSGB10_PD_POLICY_FILE"); e && *e) return e;
  if (const char* h = std::getenv("HOME"); h && *h) return std::string(h) + "/dsgb10/pd-policy.conf";
  return {};
}

class Server {
 public:
  Server(model::Model& m, comm::Ring& ring, Watchdog& wd, const ServeOptions& o, Io& io, size_t budget,
         dswebui::TelemetryHub* web = nullptr)
      : m_(m), ring_(ring), wd_(wd), o_(o), io_(io), budget_(budget), web_(web), slot_(m.slots(), 0),
        slot_epoch_(m.slots(), 1) {
    init_pd_policy();
  }

  void init_pd_policy() {
    pd_policy_path_ = resolve_pd_policy_path();
    const char* pol_e = std::getenv("DSGB10_PD_POLICY");
    const char* piggy_e = std::getenv("DSGB10_PD_PIGGY_MAX");
    const char* min_e = std::getenv("DSGB10_PD_MIN_STEPS");
    const char* pause_e = std::getenv("DSGB10_PD_MAX_PAUSE_MS");
    const char* burst_e = std::getenv("DSGB10_PD_BURST_STEPS");
    const bool has_fine_env =
        (piggy_e && *piggy_e) || (min_e && *min_e) || (pause_e && *pause_e) || (burst_e && *burst_e);
    PdMode m = kPdDecode;
    if (pol_e && *pol_e) {
      if (!parse_pd_mode_str(pol_e, m)) m = kPdDecode;
    } else if (has_fine_env) {
      m = kPdCustom;
    }
    pd_ = pd_preset_for(m);
    if (piggy_e && *piggy_e) pd_.piggy_max = std::clamp(std::atoi(piggy_e), 0, 512);
    if (min_e && *min_e) pd_.min_steps = std::clamp(std::atoi(min_e), 1, 16);
    if (pause_e && *pause_e) pd_.max_pause_ms = std::clamp(std::atoi(pause_e), 0, 5000);
    if (burst_e && *burst_e) pd_.burst_steps = std::clamp(std::atoi(burst_e), 1, 16);
    g_pd_agent_snaps.store(pd_.mode != kPdDecode, std::memory_order_relaxed);
    maybe_reload_pd_policy(true);
    std::printf("serve: P/D policy: mode=%s piggy_max=%d min_steps=%d max_pause_ms=%d burst_steps=%d (file=%s)\n",
                pd_mode_str(pd_.mode), pd_.piggy_max, pd_.min_steps, pd_.max_pause_ms, pd_.burst_steps,
                pd_policy_path_.empty() ? "<none>" : pd_policy_path_.c_str());
  }

  void maybe_reload_pd_policy(bool force = false) {
    const double t = now_s();
    if (!force && t - pd_last_check_s_ < 0.20) return;
    pd_last_check_s_ = t;
    if (pd_policy_path_.empty()) return;
    std::error_code ec;
    const auto st = std::filesystem::symlink_status(pd_policy_path_, ec);
    if (ec || std::filesystem::is_symlink(st) || !std::filesystem::is_regular_file(st)) return;
    const auto fsz = std::filesystem::file_size(pd_policy_path_, ec);
    if (ec || fsz == 0 || fsz > 4096) return;
    const auto mt = std::filesystem::last_write_time(pd_policy_path_, ec);
    if (ec) return;
    if (!force && pd_has_mtime_ && mt == pd_mtime_ && fsz == pd_fsize_) return;
    std::ifstream in(pd_policy_path_);
    if (!in.is_open()) return;
    std::vector<std::pair<std::string, std::string>> kv;
    std::string line;
    while (std::getline(in, line)) {
      const auto hash = line.find('#');
      if (hash != std::string::npos) line.erase(hash);
      const auto eq = line.find('=');
      if (eq == std::string::npos) continue;
      auto trim = [](std::string s) {
        size_t a = 0, b = s.size();
        while (a < b && (unsigned char)s[a] <= ' ') ++a;
        while (b > a && (unsigned char)s[b - 1] <= ' ') --b;
        return s.substr(a, b - a);
      };
      std::string k = trim(line.substr(0, eq));
      std::string v = trim(line.substr(eq + 1));
      if (!k.empty() && !v.empty()) kv.emplace_back(std::move(k), std::move(v));
    }
    if (kv.empty()) return;
    PdMode m = pd_.mode;
    for (const auto& [k, v] : kv) {
      if (k == "mode") parse_pd_mode_str(v, m);
    }
    PdPolicy next = pd_preset_for(m);
    if (m != kPdAuto) {
      for (const auto& [k, v] : kv) {
        if (k == "piggy_max") next.piggy_max = std::clamp(std::atoi(v.c_str()), 0, 512);
        else if (k == "min_steps") next.min_steps = std::clamp(std::atoi(v.c_str()), 1, 16);
        else if (k == "max_pause_ms") next.max_pause_ms = std::clamp(std::atoi(v.c_str()), 0, 5000);
        else if (k == "burst_steps") next.burst_steps = std::clamp(std::atoi(v.c_str()), 1, 16);
      }
    }
    pd_mtime_ = mt;
    pd_fsize_ = fsz;
    pd_has_mtime_ = true;
    if (!(next == pd_)) {
      pd_ = next;
      g_pd_agent_snaps.store(pd_.mode != kPdDecode, std::memory_order_relaxed);
      char msg[192];
      std::snprintf(msg, sizeof msg,
                    "P/D policy hot-reloaded -> mode=%s piggy_max=%d min_steps=%d max_pause_ms=%d burst_steps=%d",
                    pd_mode_str(pd_.mode), pd_.piggy_max, pd_.min_steps, pd_.max_pause_ms, pd_.burst_steps);
      std::printf("serve: %s\n", msg);
      std::fflush(stdout);
      if (web_) web_->log("eng", "info", msg, false);
    }
  }

  // True when the head of ready_ is an interactive / multi-turn Coding Agent request (e.g. Claude Code
  // tool_result continuation, Task/Explore subagent fork, or <=16K prompt) rather than a >16K cold paste.
  bool front_is_agent_turn() const {
    if (ready_.empty()) return true;
    const Request& rq = ready_.front();
    if (rq.prompt.size() <= 16384) return true;
    if (rq.h.prefix_hint >= 128) return true;
    const auto it = sess_.find(rq.h.session_id);
    if (it != sess_.end() && it->second.hist.size() >= 128) return true;
    if (rq.h.base_session_id && sess_.count(rq.h.base_session_id)) return true;
    return false;
  }

  // Requests let go after their session's last one ended first, then those that waited for a slot (when
  // one is there), then the front-end's frames, then a run of the requests decoding (run).
  void loop() {
    static const bool batch_pf_on = [] {
      const char* e = std::getenv("DSGB10_BATCH_PREFILL");
      return !e || !*e || std::atoi(e) != 0;
    }();
    static const int batch_pf_max_tok = [] {
      const char* e = std::getenv("DSGB10_BATCH_PREFILL_MAX");
      return (e && *e) ? std::clamp(std::atoi(e), 1, 4096) : (sched_pd_enabled() ? 768 : 384);
    }();
    static const int batch_pf_warm_max = [this] {
      const char* e = std::getenv("DSGB10_BATCH_PREFILL_WARM_MAX");
      const int hi = o_.ced ? (kReplay - 1) : 2048;
      return (e && *e) ? std::clamp(std::atoi(e), 0, hi) : 0;
    }();
    static const int batch_pf_wait_ms = [] {
      const char* e = std::getenv("DSGB10_BATCH_PREFILL_WAIT_MS");
      return (e && *e) ? std::clamp(std::atoi(e), 0, 20) : 1;
    }();
    auto ingest_event = [&](Event& ev) {
      if (ev.release) {
        if (flying_.count(ev.session)) later_.insert(ev.session);
        else release(ev.session);
      } else if (!ev.rq.conn->dead) {
        ready_.push_back(std::move(ev.rq));
      }
    };
    auto wave_candidate = [&](const Request& rq) -> bool {
      if (!rq.spans.empty()) return false;
      const int n = (int)rq.prompt.size();
      if (n < 1 || n >= o_.max_ctx) return false;
      if (n <= batch_pf_max_tok) return true;
      if (!sched_pd_enabled() || batch_pf_warm_max <= 0) return false;
      const Session* S = find(rq.h.session_id);
      if (!S || m_.state_info(S->h).on_disk) return false;
      const int p = std::min(lcp(S->hist, rq.prompt), n - 1);
      const Plan pl = choose(*S, S->slot >= 0, p, n);
      return pl.q > 0 && (n - pl.q) <= batch_pf_warm_max && !(o_.ced && (n - pl.q) >= kReplay);
    };
    auto has_mid_decode = [&]() -> bool {
      for (const Flight& f : rot_)
        if (f.decoded > 0 || f.out.empty()) return true;
      return false;
    };
    double pf_pause_s = 0.0;
    while (!g_stop) {
      maybe_reload_pd_policy();
      sweep();
      Event e;
      while (io_.pop(e, 0)) ingest_event(e);
      // Bounded micro-coalesce ONLY when no decode streams are waiting in rot_ (0 ms stall when !rot_.empty()).
      if (batch_pf_on && rot_.empty() && !ready_.empty() && ready_.size() < slot_.size() &&
          wave_candidate(ready_.front()) && batch_pf_wait_ms > 0) {
        if (sched_pd_enabled()) {
          const double deadline = now_s() + 1e-3 * batch_pf_wait_ms;
          while (ready_.size() < slot_.size()) {
            const double rem_s = deadline - now_s();
            if (rem_s <= 0.0) break;
            const int wait_slice = std::max(1, (int)(rem_s * 1e3 + 0.999));
            if (!io_.pop(e, wait_slice)) break;
            ingest_event(e);
            while (io_.pop(e, 0)) ingest_event(e);
          }
        } else {
          while (ready_.size() < slot_.size() && io_.pop(e, batch_pf_wait_ms)) {
            ingest_event(e);
            while (io_.pop(e, 0)) ingest_event(e);
          }
        }
      }
      if (!ready_.empty()) {
        const bool agent_turn = front_is_agent_turn();
        const int eff_piggy_max =
            (pd_.mode == kPdAuto) ? (agent_turn ? 64 : 48) : pd_.piggy_max;
        if (sched_pd_enabled() && eff_piggy_max > 0) {
          const double t_pf0 = now_s();
          if (try_admit_piggybacks(eff_piggy_max)) {
            pf_pause_s += now_s() - t_pf0;
            if (ready_.empty()) continue;
          }
        }
        if (batch_pf_on && rot_.empty() && ready_.size() >= 4) {
          const double t_pf0 = now_s();
          if (try_admit_batch_wave(batch_pf_max_tok, batch_pf_warm_max)) {
            pf_pause_s += now_s() - t_pf0;
            continue;
          }
        }
        // P/D allocation policy (live hot-tunable via DSGB10_PD_POLICY / pd-policy.conf / :8000 Web UI):
        //  - auto   : Claude-Code Agent-optimal default — 1-step instant preemption + 650 ms drain on all
        //             warm tool_result/subagent/<=16K turns, with 280 ms/3-step guard on >16K cold pastes.
        //  - prefill: unconditional 1-step preemption + 800 ms Prefill drain quota.
        //  - decode : wide-batch decode throughput priority (min_steps=3, 260 ms cap, 4-step burst).
        //  - custom : exact user-configured max_pause_ms (0 = drain all Prefills unlimited) & burst_steps.
        const int eff_pause_ms =
            (pd_.mode == kPdAuto) ? (agent_turn ? 650 : 280) : pd_.max_pause_ms;
        const int eff_burst_steps =
            (pd_.mode == kPdAuto) ? (agent_turn ? 2 : 3) : pd_.burst_steps;
        if (sched_pd_enabled() && eff_pause_ms > 0 && pf_pause_s * 1e3 >= (double)eff_pause_ms && has_mid_decode()) {
          pf_pause_s = 0.0;
          run(eff_burst_steps);
          continue;
        }
        const double t_pf0 = now_s();
        Request rq = std::move(ready_.front());
        ready_.pop_front();
        admit(std::move(rq));
        pf_pause_s += now_s() - t_pf0;
      } else if (!wait_.empty() && pick_slot({}, need_clamped(wait_.front())) >= 0) {
        const double t_pf0 = now_s();
        Request rq = std::move(wait_.front());
        wait_.pop_front();
        admit(std::move(rq));
        pf_pause_s += now_s() - t_pf0;
      } else if (io_.pop(e, rot_.empty() ? 250 : 0)) {
        ingest_event(e);
      } else if (!rot_.empty()) {
        pf_pause_s = 0.0;
        run(pd_.mode == kPdAuto ? 1 : pd_.min_steps);
      } else {
        pf_pause_s = 0.0;
      }
    }
    // the stop ends what is paused or held with an error (Io::stopping): "the server is stopping"
    sweep();
    for (std::deque<Request>* d : {&ready_, &held_, &wait_}) {
      for (const Request& rq : *d) done(rq, fe::kCancelled, 0, 0, now_s(), 0), Io::forget(rq);
      d->clear();
    }
    keep();
    bcast(ring_, Cmd{});  // stop the other ranks
  }

  // The sessions an earlier run kept at its planned stop (keep), when the store reused that stop's
  // files (Model::state_kept: the same generation): their histories and ranges from o_.keep_index, which
  // goes once read, so that a crash from now on starts clean. Sessions it names that the store does not
  // hold on disk, or unused for keep_age_s, are dropped, and so are the store's sessions it does not name.
  void load_kept() {
    if (o_.keep_index.empty()) return;
    const double t0 = now_s();
    std::vector<uint8_t> f;
    std::string why;
    const bool got = keepfile::read_private(o_.keep_index, 16ull << 30, &f, &why);
    unlink(o_.keep_index.c_str());
    unlink((o_.keep_index + ".new").c_str());
    const uint64_t gen = m_.state_kept();
    std::map<uint64_t, Session> kept;
    SrvHeader hd{};
    if (got && f.size() >= sizeof hd) std::memcpy(&hd, f.data(), sizeof hd);
    if (!got) {
      // why: "" when there is none
    } else if (!gen) {
      why = "the store did not reuse its files";
    } else if (f.size() < sizeof hd || std::memcmp(hd.magic, kSrvMagic, sizeof kSrvMagic) != 0 || hd.gen != gen ||
               hd.body_bytes != f.size() - sizeof hd ||
               keepfile::fnv(f.data() + sizeof hd, hd.body_bytes) != hd.body_hash || hd.n_sess < 0) {
      why = "the index is not of the stop whose files the store reused";
    } else {
      keepfile::Reader r{f.data() + sizeof hd, (size_t)hd.body_bytes};
      const double wall = unix_now();
      for (int i = 0; i < hd.n_sess && r.ok; ++i) {
        const uint64_t id = r.get<uint64_t>();
        Session s;
        s.h = r.get<int32_t>(), s.pe_snap = r.get<int32_t>();
        s.end_lo = r.get<int32_t>(), s.end_clo = r.get<int32_t>(), s.end_w = r.get<int32_t>(), s.end_dec_lo = r.get<int32_t>();
        s.pf = r.get<int32_t>();
        s.used = r.get<uint64_t>();
        s.t_used = r.get<double>();
        const int nh = r.get<int32_t>(), ne = r.get<int32_t>();
        if (!r.ok || nh < 0 || nh > o_.max_ctx || ne < 0 || ne > 4096) {
          r.ok = false;
          break;
        }
        s.hist.resize(nh);
        for (int32_t& t : s.hist) t = r.get<int32_t>();
        s.enc_snaps.resize(ne);
        for (int& e : s.enc_snaps) e = r.get<int32_t>();
        bool ok = r.ok && id && !kept.count(id) && s.h > 0 && wall - s.t_used <= o_.keep_age_s;
        for (const int32_t t : s.hist) ok = ok && t >= 0 && t < model::kVocab;
        const model::Model::StateInfo si = m_.state_info(s.h);
        ok = ok && si.on_disk && si.saved <= nh && si.end_pos <= nh;
        for (const auto& [k, x] : kept) ok = ok && x.h != s.h;
        s.lo = s.clo = s.w = s.dec_lo = 0;  // nothing is live
        if (ok) kept.emplace(id, std::move(s));
      }
      if (!r.ok || r.at != r.n) {
        kept.clear();
        why = "the index is damaged";
      }
    }
    // the store's sessions that no kept session names go
    std::vector<StateOp> v;
    std::set<int> named;
    for (const auto& [id, s] : kept) named.insert(s.h);
    int top = 0;
    for (const int h : m_.state_sessions()) {
      top = std::max(top, h);
      if (!named.count(h)) v.push_back({kStFree, h, 0, 0});
    }
    if (!v.empty()) state(v);
    next_h_ = std::max({next_h_, top + 1, kept.empty() ? 0 : hd.next_h});
    for (auto& [id, s] : kept) clock_ = std::max(clock_, s.used);
    size_t positions = 0;
    for (const auto& [id, s] : kept) positions += s.hist.size();
    if (!kept.empty()) clock_ = std::max<uint64_t>(clock_, hd.clock);
    sess_.insert(std::make_move_iterator(kept.begin()), std::make_move_iterator(kept.end()));
    if (!why.empty() || !sess_.empty() || !v.empty())
      std::printf("serve: kept sessions: %zu back (%zu positions, %.2f GiB on disk), %zu of the store's dropped, in %.1f ms%s%s\n",
                  sess_.size(), positions, m_.state_disk_bytes() / 1073741824.0, v.size(), 1e3 * (now_s() - t0),
                  why.empty() ? "" : "; ", why.c_str());
  }

 private:
  // Every rank: c's state operations, then c (rank 0's part of c.op is the caller's). c carries the
  // sessions live in the slots, which the store keeps (pinned).
  void bump_slot(int s) {
    if (s >= 0 && s < (int)slot_epoch_.size()) ++slot_epoch_[s];
  }
  void issue(Cmd& c) {
    if (c.op != kCmdState) ss0_.valid = false;
    if (c.slot >= 0 && (c.op == kCmdTokens || c.op == kCmdPrefill || c.op == kCmdRows || c.op == kCmdDecode)) {
      bump_slot(c.slot);
    } else if (c.slot >= 0 && c.op == kCmdState) {
      for (int i = 0; i < c.n_ops; ++i)
        if (c.ops[i].op == kStLoad || c.ops[i].op == kStRestore || c.ops[i].op == kStRestoreEnd) {
          bump_slot(c.slot);
          break;
        }
    }
    for (size_t s = 0; s < slot_.size(); ++s) {
      const auto it = slot_[s] ? sess_.find(slot_[s]) : sess_.end();
      c.live[s] = it == sess_.end() ? 0 : it->second.h;
    }
    bcast(ring_, c);
    apply_ops(m_, c);
  }
  // State operations on every rank, in commands of kMaxOps.
  void state(const std::vector<StateOp>& v) {
    for (size_t i = 0; i < v.size(); i += kMaxOps) {
      Cmd c{};
      c.op = kCmdState;
      c.n_ops = (int)std::min<size_t>(kMaxOps, v.size() - i);
      std::copy(v.begin() + i, v.begin() + i + c.n_ops, c.ops);
      issue(c);
    }
  }
  // A planned stop (SIGTERM): the sessions kept for the next start (load_kept; docs/engine.md). The slots'
  // sessions' states go to the store; sessions unused for keep_age_s are freed; those in device memory
  // are spilled to the disk tier, the most recently used first, as far as keep_bytes goes (the rest
  // freed); then every rank syncs its file and writes its index (kStKeep), and this server the kept
  // sessions' histories with the same generation. Spilling may drop the file's least recently used
  // sessions to make room (forget_evicted).
  void keep() {
    if (!o_.keep_bytes || o_.keep_index.empty()) return;
    const double t0 = now_s(), wall = unix_now();
    for (int s = 0; s < (int)slot_.size(); ++s) persist_slot(s, true);
    std::vector<StateOp> v;
    std::vector<std::pair<uint64_t, uint64_t>> ram;  // (used, id): the sessions in device memory
    int old = 0, before = 0;
    for (auto it = sess_.begin(); it != sess_.end();) {
      if (wall - it->second.t_used > o_.keep_age_s) {
        v.push_back({kStFree, it->second.h, 0, 0});
        it = sess_.erase(it);
        ++old;
        continue;
      }
      if (m_.state_info(it->second.h).on_disk) ++before;
      else ram.emplace_back(it->second.used, it->first);
      ++it;
    }
    std::sort(ram.rbegin(), ram.rend());
    size_t bytes = 0;
    int spilled = 0, freed = 0;
    for (const auto& [used, id] : ram) {
      const Session& s = sess_.at(id);
      const size_t b = m_.state_info(s.h).bytes;
      if (bytes + b <= o_.keep_bytes) {
        v.push_back({kStSpill, s.h, 0, 0});
        bytes += b, ++spilled;
      } else {
        v.push_back({kStFree, s.h, 0, 0});
        sess_.erase(id);
        ++freed;
      }
    }
    state(v);
    forget_evicted();  // dropped from the file to make room
    uint64_t gen = rng_();
    gen += !gen;
    state({{kStKeep, -1, (int32_t)(uint32_t)gen, (int32_t)(uint32_t)(gen >> 32)}});
    const double t1 = now_s();
    std::vector<uint8_t> f(sizeof(SrvHeader));
    using keepfile::put;
    int n = 0;
    for (const auto& [id, s] : sess_) {
      if (!m_.state_info(s.h).on_disk) continue;
      ++n;
      put<uint64_t>(f, id), put<int32_t>(f, s.h), put<int32_t>(f, s.pe_snap);
      put<int32_t>(f, s.end_lo), put<int32_t>(f, s.end_clo), put<int32_t>(f, s.end_w), put<int32_t>(f, s.end_dec_lo);
      put<int32_t>(f, s.pf);
      put<uint64_t>(f, s.used), put<double>(f, s.t_used);
      put<int32_t>(f, (int32_t)s.hist.size()), put<int32_t>(f, (int32_t)s.enc_snaps.size());
      for (const int32_t t : s.hist) put<int32_t>(f, t);
      for (const int e : s.enc_snaps) put<int32_t>(f, e);
    }
    SrvHeader hd{};
    std::memcpy(hd.magic, kSrvMagic, sizeof kSrvMagic);
    hd.gen = gen, hd.written = (int64_t)unix_now(), hd.n_sess = n, hd.next_h = next_h_, hd.clock = clock_;
    hd.body_bytes = f.size() - sizeof hd;
    hd.body_hash = keepfile::fnv(f.data() + sizeof hd, hd.body_bytes);
    std::memcpy(f.data(), &hd, sizeof hd);
    std::string why;
    const bool ok = keepfile::write_atomic(o_.keep_index, f.data(), f.size(), &why);
    std::printf("serve: kept sessions: %d for the next start (%d on disk before, %d spilled now: %.2f GiB; %d freed past "
                "%.1f GiB, %d unused for %.0f days), the ranks' files synced and indexed in %.2f s; histories %.1f KiB "
                "in %.1f ms%s%s\n",
                ok ? n : 0, before, spilled, bytes / 1073741824.0, freed, o_.keep_bytes / 1073741824.0, old,
                o_.keep_age_s / 86400, t1 - t0, f.size() / 1024.0, 1e3 * (now_s() - t1), ok ? "" : ": NOT WRITTEN, ",
                why.c_str());
  }

  // Operations that move session x's working state (its slot's) into the store: its compressed caches as
  // far as its history goes, and its end snapshot. They act on its slot (the command's).
  void persist_ops(Session& x, std::vector<StateOp>& v) {
    const int E = (int)x.hist.size();
    const model::Model::StateInfo info = m_.state_info(x.h);
    if (info.saved < E) v.push_back({kStSave, x.h, info.saved, E});
    if (info.end_pos != E) {
      v.push_back({kStSnapEnd, x.h, E, 0});
      x.end_lo = x.lo, x.end_clo = x.clo, x.end_w = x.w, x.end_dec_lo = x.dec_lo;
    }
  }
  // Slot s's session's state into the store, in a command of its own acting on s; `free`: the slot is let
  // go (its session then lives in the store only).
  void persist_slot(int s, bool free) {
    Session* x = slot_[s] ? find(slot_[s]) : nullptr;
    if (free) {
      slot_[s] = 0;
      bump_slot(s);
      if (x) x->slot = -1;
    }
    if (!x) return;
    std::vector<StateOp> v;
    persist_ops(*x, v);
    if (v.empty()) return;
    Cmd c{};
    c.op = kCmdState;
    c.slot = s;
    c.n_ops = (int)v.size();
    std::copy(v.begin(), v.end(), c.ops);
    issue(c);
  }
  void release(uint64_t id) {
    const auto it = sess_.find(id);
    if (it == sess_.end()) return;
    state({{kStFree, it->second.h, 0, 0}});
    if (it->second.slot >= 0) bump_slot(it->second.slot), slot_[it->second.slot] = 0;
    sess_.erase(it);
  }
  // Session s's window snapshots that keep_snap no longer keeps at its history's end, dropped (not the
  // one at its last prompt's end).
  void thin(Session& s) {
    if (!o_.snap_thin) return;
    const int E = (int)s.hist.size();
    auto gone = [&](int sn) { return sn != s.pe_snap && sn != kEarlySnap && !keep_snap(sn, E, o_.snap_every); };
    std::vector<StateOp> v;
    for (const int sn : m_.state_info(s.h).snaps)
      if (gone(sn)) v.push_back({kStDropSnap, s.h, sn, 0});
    s.enc_snaps.erase(std::remove_if(s.enc_snaps.begin(), s.enc_snaps.end(), gone), s.enc_snaps.end());
    if (!v.empty()) state(v);
  }
  // Sessions the store evicted to make room (an operation found its pool full) are gone here too.
  void forget_evicted() {
    for (const int h : m_.state_evicted())
      for (auto it = sess_.begin(); it != sess_.end(); ++it)
        if (it->second.h == h) {
          std::printf("serve: session %016llx evicted to make room\n", (unsigned long long)it->first);
          if (it->second.slot >= 0) bump_slot(it->second.slot), slot_[it->second.slot] = 0;
          sess_.erase(it);
          break;
        }
  }
  // Least recently used sessions out until the store fits the budget: spilled to the disk tier (one live
  // in a slot saved first, and the slot let go), or freed without one. Sessions in flight stay.
  void evict(uint64_t keep) {
    const bool disk = m_.state_disk_capacity() > 0;
    std::vector<StateOp> v;
    std::vector<uint64_t> out;
    size_t bytes = m_.state_bytes();
    while (bytes > budget_) {
      auto victim = sess_.end();
      for (auto it = sess_.begin(); it != sess_.end(); ++it)
        if (it->first != keep && !flying_.count(it->first) && std::find(out.begin(), out.end(), it->first) == out.end() &&
            (victim == sess_.end() || it->second.used < victim->second.used) &&
            !(disk && m_.state_info(it->second.h).on_disk))
          victim = it;
      if (victim == sess_.end()) break;
      const size_t b = m_.state_info(victim->second.h).bytes;
      std::printf("serve: %s session %016llx (%.1f MiB, %zu positions)\n", disk ? "spill" : "evict",
                  (unsigned long long)victim->first, b / 1048576.0, victim->second.hist.size());
      bytes -= std::min(bytes, b);
      if (disk) {
        if (victim->second.slot >= 0) persist_slot(victim->second.slot, true);  // what it holds live goes with it
        v.push_back({kStSpill, victim->second.h, 0, 0});
        out.push_back(victim->first);
        continue;
      }
      v.push_back({kStFree, victim->second.h, 0, 0});
      if (victim->second.slot >= 0) bump_slot(victim->second.slot), slot_[victim->second.slot] = 0;
      sess_.erase(victim);
    }
    if (!v.empty()) state(v);
    forget_evicted();  // dropped from the disk tier to make room
  }
  // A request's session (or a fork's base) that was spilled comes back to the store before its plan
  // sees it. Range-selective partial unspill (DSGB10_PARTIAL_UNSPILL=1, default): inspect the common
  // prefix before touching SSD — skip disk reads completely on cold starts, and trim discarded tail pages
  // on disk before reading when continuing an own session from an earlier snapshot.
  void unspill(const fe::SubmitHeader& h, const std::vector<int32_t>& prompt) {
    Session* S = find(h.session_id);
    Session* x = S;
    uint64_t id = h.session_id;
    if (!x && h.base_session_id) x = find(h.base_session_id), id = h.base_session_id;
    if (!x) return;
    const model::Model::StateInfo si = m_.state_info(x->h);
    if (!si.on_disk) return;
    static const bool partial_on = [] {
      const char* e = std::getenv("DSGB10_PARTIAL_UNSPILL");
      return !e || !*e || std::atoi(e) != 0;
    }();
    size_t read_bytes = si.disk_bytes;
    if (partial_on) {
      const int n = (int)prompt.size();
      const int p = std::min(lcp(x->hist, prompt), std::max(0, n - 1));
      const Plan pre_pl = choose(*x, false, p, n);
      if (pre_pl.how == kCold) {
        if (x == S) {
          state({{kStDrop, x->h, 0, 0}});
          x->pe_snap = -1;
          x->enc_snaps.clear();
        }
        std::printf("serve: session %016llx cold-skip disk unspill (%.1f MiB skipped, common prefix %d)\n",
                    (unsigned long long)id, si.disk_bytes / 1048576.0, p);
        return;
      }
      if (x == S && pre_pl.how == kSnap) {
        const int drop_at = std::max(pre_pl.q, pre_pl.snap);
        if (drop_at < si.saved || si.end_pos > drop_at) {
          state({{kStDrop, x->h, drop_at, 0}});
          const model::Model::StateInfo si2 = m_.state_info(x->h);
          read_bytes = si2.disk_bytes;
          std::printf("serve: session %016llx partial unspill <= %d of %zu positions (%.1f -> %.1f MiB)\n",
                      (unsigned long long)id, drop_at, x->hist.size(), si.disk_bytes / 1048576.0,
                      read_bytes / 1048576.0);
        }
      }
    }
    const double t0 = now_s();
    state({{kStUnspill, x->h, 0, 0}});
    m_.drain();
    std::printf("serve: session %016llx back from disk: %.1f MiB, %zu positions, in %.1f ms\n", (unsigned long long)id,
                read_bytes / 1048576.0, x->hist.size(), 1e3 * (now_s() - t0));
    forget_evicted();
  }

  // The earliest position a restart of s could start from (its snapshots, its end), for the log; -1:
  // none
  int first_restart(const Session& s) const {
    const model::Model::StateInfo info = m_.state_info(s.h);
    int r = info.end_pos;
    for (const int sn : info.snaps) {
      const int q = sn & 1 ? sn - 1 : sn;
      if (r < 0 || q < r) r = q;
    }
    return r;
  }

  // The restart point for continuing session s (its state live or stored) after a common prefix of p,
  // for a prompt of n positions.
  Plan choose(const Session& s, bool live, int p, int n) const {
    Plan best;
    const model::Model::StateInfo info = m_.state_info(s.h);
    p = live ? p : std::min(p, info.saved);  // a stored session's compressed caches go as far as its pages
    const int lvl = reuse_exact();
    if (lvl >= 2) p = std::min(p, s.pf);  // WARM: never from positions the decode step computed
    auto consider = [&](int q, int how, int snap) {
      if (q > best.q) best = Plan{q, how, snap};
    };
    // CED: a restart at q leaving fewer than 128 positions needs the decoder's rings valid at q
    // (WARM level 2: and a prompt of 128 or more always runs CED, as its cold prefill does)
    auto usable = [&](int q, bool dec_ok) {
      if (!o_.ced) return true;
      if (lvl >= 2) return n - q >= kReplay || (dec_ok && n < kReplay);
      return n - q >= kReplay || dec_ok;
    };
    // with the ring and the carries as they were at position `end` (exact for [max(lo, w - 256), end)
    // and [max(clo, w - 16), end)), at most at `cap`
    auto from_ring = [](int end, int cap, int lo, int clo, int w) {
      int q = std::min(cap, end);
      if ((q & 1) && q - 1 < std::max(clo, w - 16)) --q;
      return q >= 0 && std::max(0, q - 128) >= std::max(lo, w - 256) ? q : -1;
    };
    // CED: else the latest restart that replays the decoder
    auto ring = [&](int end, int lo, int clo, int w, int dec_lo) {
      const int q = from_ring(end, p, lo, clo, w);
      return q < 0 || usable(q, std::max(0, q - 127) >= dec_lo) ? q
                                                                 : from_ring(end, std::min(p, n - kReplay), lo, clo, w);
    };
    if (live) consider(ring((int)s.hist.size(), s.lo, s.clo, s.w, s.dec_lo), kLive, -1);
    if (info.end_pos >= 0) consider(ring(info.end_pos, s.end_lo, s.end_clo, s.end_w, s.end_dec_lo), kEnd, -1);
    for (const int sn : info.snaps) {
      const int q = sn & 1 ? sn - 1 : sn;
      if (q <= p && usable(q, std::find(s.enc_snaps.begin(), s.enc_snaps.end(), sn) == s.enc_snaps.end()))
        consider(q, kSnap, sn);
    }
    return best;
  }

  void tokens_burst(const Request& rq, const int32_t* ids, int count) {
    if (count <= 0) return;
    const fe::TokensHeader t{rq.h.req_id, (uint32_t)count, 0u};
    Frame f(fe::kTokens);
    f.add(&t);
    for (int j = 0; j < count; ++j) {
      const uint32_t id = (uint32_t)ids[j];
      f.add(&id);
    }
    io_.send(rq.conn, f.take());
  }

  void tokens(const Request& rq, const model::SampleOut& o, int row) {
    const bool lp = rq.h.flags & fe::kFlagLogprobs;
    const int nt = lp ? std::min<int>({(int)rq.h.n_top_logprobs, model::ops::kTopLogprobs, o.n_top}) : 0;
    const fe::TokensHeader t{rq.h.req_id, 1, (lp ? fe::kTokLogprobs : 0u) | (nt ? fe::kTokTop : 0u)};
    const uint32_t id = (uint32_t)o.row[row].token;
    Frame f(fe::kTokens);
    f.add(&t).add(&id);
    if (lp) f.add(&o.row[row].logprob);
    for (int k = 0; k < nt; ++k) {
      const fe::TopLogprob x{(uint32_t)o.top_id[row][k], o.top_lp[row][k]};
      f.add(&x);
    }
    io_.send(rq.conn, f.take());
  }

  void done(const Request& rq, uint32_t reason, uint32_t cached, uint32_t sent, double t_start, double t_first,
            std::string err = "") {
    // cut short by the server's stop, an answer is an error to its client, not a finished one
    if (reason == fe::kCancelled && Io::stopping(rq)) reason = fe::kError, err = "the server is stopping";
    const double t_end = now_s();
    if (t_first <= 0) t_first = t_end;
    fe::DoneHeader d{};
    d.req_id = rq.h.req_id;
    d.reason = reason;
    d.prompt_tokens = rq.h.n_prompt;
    d.cached_tokens = cached;
    d.completion_tokens = sent;
    d.queue_us = us(t_start - rq.t_recv);
    d.prefill_us = us(t_first - t_start);
    d.decode_us = us(t_end - t_first);
    d.error_len = (uint32_t)err.size();
    io_.send(rq.conn, Frame(fe::kDone).add(&d).add(err.data(), err.size()).take());
    if (!err.empty()) std::printf("serve: request %llu: %s\n", (unsigned long long)rq.h.req_id, err.c_str());
  }

  // A submit: held while its session is in flight (a session's requests run one at a time); waiting while
  // no slot can be had (every slot's session in flight, and no time-slicing); else started.
  void admit(Request&& rq) {
    const auto push_q = [&]() {
      if (!web_) return;
      const double tnow = now_s();
      std::vector<dswebui::QueuePreviewItem> qv;
      auto add_q = [&](const std::deque<Request>& dq) {
        for (const Request& x : dq) {
          if (qv.size() >= dswebui::kMaxQueueItems) break;
          dswebui::QueuePreviewItem item;
          item.req_id = x.h.req_id;
          item.prompt_tokens = (int32_t)x.prompt.size();
          item.waited_s = std::max(0.0, tnow - x.t_recv);
          qv.push_back(std::move(item));
        }
      };
      add_q(ready_);
      add_q(wait_);
      add_q(held_);
      web_->on_queue_update((int32_t)(ready_.size() + wait_.size() + held_.size()), qv);
    };
    if (flying_.count(rq.h.session_id)) {
      held_.push_back(std::move(rq));
      push_q();
      return;
    }
    const auto it = sess_.find(rq.h.session_id);
    const int need = need_clamped(rq);
    if ((it == sess_.end() || it->second.slot < 0 || !fits(it->second.slot, need)) && pick_slot({}, need) < 0) {
      wait_.push_back(std::move(rq));
      push_q();
      return;
    }
    start(std::move(rq));
    push_q();
  }

  // A request checked, then its flight's first run.
  void start(Request&& rq) {
    Flight f;
    f.rq = std::move(rq);
    const fe::SubmitHeader& h = f.rq.h;
    f.t_start = now_s();
    const int n = (int)f.rq.prompt.size();
    std::string err;
    if (n < 1) err = "empty prompt";
    else if (n >= o_.max_ctx) err = "a prompt of " + std::to_string(n) + " tokens does not fit the context of " + std::to_string(o_.max_ctx);
    else if (h.session_id == 0) err = "session id 0";
    else if (h.max_new_tokens < 1) err = "max_new_tokens 0";
    else if (f.rq.stop.size() > (size_t)kMaxStop) err = "more than " + std::to_string(kMaxStop) + " stop ids";
    else if (!(h.temperature >= 0.f) || !(h.top_p > 0.f && h.top_p <= 1.f)) err = "bad sampling parameters";
    for (const int32_t t : f.rq.prompt)
      if (err.empty() && (t < 0 || t >= model::kVocab)) err = "token id out of range";
    for (size_t i = 0, end = 0; err.empty() && i < f.rq.spans.size(); ++i) {  // vision: spans in order, all image ids
      const fe::ImageSpan& s = f.rq.spans[i];
      if (s.rows < 3 || s.start < end || (size_t)s.start + s.rows >= (size_t)n) err = "bad image span";
      for (uint32_t k = 0; err.empty() && k < s.rows; ++k)
        if ((uint32_t)f.rq.prompt[s.start + k] != fe::kImageTokenId) err = "image span over a text token";
      end = (size_t)s.start + s.rows;
    }
    if (!err.empty() || Io::cancelled(f.rq)) {
      done(f.rq, err.empty() ? fe::kCancelled : fe::kError, 0, 0, f.t_start, 0, err);
      return Io::forget(f.rq);
    }
    f.sp.temperature = h.temperature;
    f.sp.top_p = h.top_p;
    // couple (DSGB10_GSAMPLE): the Gumbel-path bit rides in top_k (model.h); without the variable this is the old value
    // (a top-k of 2^30 or more keeps every token either way)
    f.sp.top_k = model::gsample_top_k((int32_t)std::min<uint32_t>(h.top_k, (1u << 30) - 1), h.temperature, h.top_p,
                                      (h.flags & fe::kFlagSeed) != 0);
    f.sp.n_top = (h.flags & fe::kFlagLogprobs) ? (int32_t)std::min<uint32_t>(h.n_top_logprobs, model::ops::kTopLogprobs) : 0;
    // stack4: a request that wants logprobs keeps the full head (the certified head gives the argmax, not the partition sum)
    if ((h.flags & fe::kFlagLogprobs) && f.sp.n_top < 1) f.sp.n_top = 1;
    {  // stack4 (DSGB10_FORCE_NTOP, measurement only): every request's rows carry their top logprobs in SampleOut (the step log)
      static const int force_ntop = getenv("DSGB10_FORCE_NTOP") ? atoi(getenv("DSGB10_FORCE_NTOP")) : 0;
      if (force_ntop > 0) f.sp.n_top = std::min(force_ntop, (int)model::ops::kTopLogprobs);
    }
    f.sp.flags = (h.flags & fe::kFlagGlp) ? model::kSampGlp : 0;
    f.sp.seed = (h.flags & fe::kFlagSeed) ? h.seed : rng_();
    flying_.insert(h.session_id);
    if (go(f, false)) {  // it decodes in the next run, first
      f.t_paused = now_s();
      rot_.push_front(std::move(f));
    }
  }

  // Hot-admit incremental warm continuations (and multi-request short cold prompts) directly into rot_ as
  // piggybacked mixed P+D flights inside CUDA-graphed spec_batch_loop (WIDE=128..256), eliminating blocking
  // kCmdPrefill / kCmdBatchPrefill pauses and 0-draft restart steps.
  bool try_admit_piggybacks(int max_piggy_tok) {
    const int max_bents = std::min<int>((int)slot_.size(), std::min<int>(model::ops::kMaxSess, m_.spec_batch_entries()));
    if (!sched_pd_enabled() || max_piggy_tok <= 0 || !o_.spec || !m_.spec() || max_bents < 2 || ready_.empty())
      return false;
    const int lvl = reuse_exact();
    if (lvl >= 2) return false;
    const int active_rot = (int)rot_.size();
    if (active_rot >= max_bents) return false;
    if (active_rot == 0 && (int)ready_.size() < 2) return false;  // solo x1 request uses fast solo go() + decode_one()
    forget_evicted();

    const int eff_max = active_rot >= 4 ? max_piggy_tok : std::min(max_piggy_tok, 128);
    const int max_take = max_bents - active_rot;

    std::set<uint64_t> rot_keep;
    std::set<int> used_slots;
    for (const Flight& rf : rot_) {
      rot_keep.insert(rf.rq.h.session_id);
      if (const Session* rs = find(rf.rq.h.session_id); rs && rs->slot >= 0) used_slots.insert(rs->slot);
    }

    auto pick_slot_excl = [&](const std::set<uint64_t>& keep_sess, const std::set<int>& excl_slots, int need) -> int {
      const int ns = (int)slot_.size();
      const int big = m_.slot_ctx(0);
      for (int pass = 0; pass < 2; ++pass)
        for (int s = 0; s < ns; ++s)
          if (!excl_slots.count(s) && !slot_[s] && fits(s, need) && (pass == 1 || m_.slot_ctx(s) < big)) return s;
      int best = -1;
      uint64_t used = UINT64_MAX;
      for (int s = 0; s < ns; ++s) {
        if (excl_slots.count(s) || !fits(s, need) || flying_.count(slot_[s]) || keep_sess.count(slot_[s])) continue;
        const auto it = sess_.find(slot_[s]);
        const uint64_t u = it == sess_.end() ? 0 : it->second.used;
        if (u < used) best = s, used = u;
      }
      return best;
    };

    struct Cand {
      size_t idx = 0;
      int slot = -1;
      Plan pl{};
      bool src_live = false;
    };
    std::vector<Cand> cands;
    std::set<uint64_t> wave_sess = rot_keep;

    for (size_t idx = 0; idx < ready_.size() && (int)cands.size() < max_take; ++idx) {
      const Request& rq = ready_[idx];
      const fe::SubmitHeader& h = rq.h;
      if (std::any_of(rot_.begin(), rot_.end(), [&](const Flight& f) {
            return ((f.rq.h.flags ^ h.flags) & fe::kFlagGlp) != 0;
          })) continue;
      if (!cands.empty() && ((ready_[cands.front().idx].h.flags ^ h.flags) & fe::kFlagGlp)) continue;
      const int n = (int)rq.prompt.size();
      if (n < 1 || n >= o_.max_ctx) continue;
      if (h.session_id == 0 || h.max_new_tokens < 1 || rq.stop.size() > (size_t)kMaxStop) continue;
      if (!(h.temperature >= 0.f) || !(h.top_p > 0.f && h.top_p <= 1.f)) continue;
      if (!rq.spans.empty() || Io::cancelled(rq)) continue;
      if (o_.profile_from_req && h.req_id == o_.profile_from_req) continue;
      if (flying_.count(h.session_id) || wave_sess.count(h.session_id)) continue;
      bool tok_ok = true;
      for (const int32_t t : rq.prompt)
        if (t < 0 || t >= model::kVocab) { tok_ok = false; break; }
      if (!tok_ok) continue;

      Session* S = find(h.session_id);
      Session* src = S;
      uint64_t src_id = h.session_id;
      if (!S && h.base_session_id) src = find(h.base_session_id), src_id = h.base_session_id;
      if (src && m_.state_info(src->h).on_disk) continue;  // let go() partial-unspill disk sessions

      const int need = need_clamped(rq);
      int s = (S && S->slot >= 0 && fits(S->slot, need) && !used_slots.count(S->slot)) ? S->slot : -1;
      if (s < 0 && !S && src && src->slot >= 0 && !flying_.count(src_id) && !wave_sess.count(src_id) &&
          fits(src->slot, need) && !used_slots.count(src->slot))
        s = src->slot;
      if (s < 0) s = pick_slot_excl(wave_sess, used_slots, need);
      if (s < 0) continue;

      const bool src_live = src && src->slot == s;
      const int p = src ? std::min(lcp(src->hist, rq.prompt), n - 1) : 0;
      const Plan pl = src ? choose(*src, src_live, p, n) : Plan{};
      const int q = pl.q;
      const int rem = n - q;
      if (rem < 1 || rem > eff_max) continue;
      if (lvl == 1 && q == 0 && rem > o_.small_rows) continue;

      // spec_batch_graph runs all 40 layers -> decoder layers 20..39 must be valid at restart point q.
      bool dec_ok = (q == 0) || !o_.ced;
      if (!dec_ok && src) {
        if (pl.how == kLive) dec_ok = std::max(0, q - 127) >= src->dec_lo;
        else if (pl.how == kEnd) dec_ok = std::max(0, q - 127) >= src->end_dec_lo;
        else if (pl.how == kSnap)
          dec_ok = std::find(src->enc_snaps.begin(), src->enc_snaps.end(), pl.snap) == src->enc_snaps.end();
      }
      if (!dec_ok) continue;

      cands.push_back(Cand{idx, s, pl, src_live});
      wave_sess.insert(h.session_id);
      if (src) wave_sess.insert(src_id);
      if (slot_[s]) wave_sess.insert(slot_[s]);
      used_slots.insert(s);
    }

    const int K = (int)cands.size();
    if (K == 0 || (active_rot == 0 && K < 2)) return false;

    std::vector<Request> reqs(K);
    {
      std::deque<Request> rem_q;
      size_t ci = 0;
      for (size_t idx = 0; idx < ready_.size(); ++idx) {
        if (ci < cands.size() && idx == cands[ci].idx) {
          reqs[ci] = std::move(ready_[idx]);
          ++ci;
        } else {
          rem_q.push_back(std::move(ready_[idx]));
        }
      }
      ready_ = std::move(rem_q);
    }

    static const bool copy_on = CopyKnobs::get().on && m_.spec_copy();
    static const bool delta_on = copy_on && CopyKnobs::get().delta;
    static const int force_ntop = std::getenv("DSGB10_FORCE_NTOP") ? std::atoi(std::getenv("DSGB10_FORCE_NTOP")) : 0;
    const double t_adm = now_s();
    std::vector<Flight> admitted;
    admitted.reserve(K);

    for (int k = 0; k < K; ++k) {
      Flight f;
      f.rq = std::move(reqs[k]);
      f.t_start = t_adm;
      const fe::SubmitHeader& h = f.rq.h;
      const int n = (int)f.rq.prompt.size();
      const int s = cands[k].slot;
      const Plan pl = cands[k].pl;
      const int q = pl.q;
      const bool src_live = cands[k].src_live;

      f.sp.temperature = h.temperature;
      f.sp.top_p = h.top_p;
      f.sp.top_k = model::gsample_top_k((int32_t)std::min<uint32_t>(h.top_k, (1u << 30) - 1), h.temperature, h.top_p,
                                        (h.flags & fe::kFlagSeed) != 0);
      f.sp.n_top = (h.flags & fe::kFlagLogprobs) ? (int32_t)std::min<uint32_t>(h.n_top_logprobs, model::ops::kTopLogprobs) : 0;
      if ((h.flags & fe::kFlagLogprobs) && f.sp.n_top < 1) f.sp.n_top = 1;
      if (force_ntop > 0) f.sp.n_top = std::min(force_ntop, (int)model::ops::kTopLogprobs);
      f.sp.flags = (h.flags & fe::kFlagGlp) ? model::kSampGlp : 0;
      f.sp.seed = (h.flags & fe::kFlagSeed) ? h.seed : rng_();
      f.q = q;
      f.pl = pl;
      flying_.insert(h.session_id);

      Session* S = find(h.session_id);
      Session* src = S;
      if (!S && h.base_session_id) src = find(h.base_session_id);
      const int src_pf = src ? src->pf : 0;
      const int p_lcp = src ? std::min(lcp(src->hist, f.rq.prompt), n - 1) : 0;
      std::printf("serve: req %llu restart: %s common prefix %d ids; reused %d (%s) [mixed-PD +%d rows]\n",
                  (unsigned long long)h.req_id, S ? "its own history:" : (src ? "a fork:" : "cold:"), p_lcp, q,
                  kHow[pl.how], n - q);

      if (S && S->slot >= 0 && S->slot != s) persist_slot(S->slot, true);
      if (!S && src && src->slot >= 0 && src->slot != s) persist_slot(src->slot, false);

      std::vector<StateOp> v;
      if (slot_[s] && slot_[s] != h.session_id) {
        if (Session* y = find(slot_[s])) {
          persist_ops(*y, v);
          y->slot = -1;
        }
        slot_[s] = 0;
      }
      if (!S) {
        Session ns;
        ns.h = next_h_++;
        S = &sess_.emplace(h.session_id, std::move(ns)).first->second;
      }
      if (src) {
        if (!src_live && q > 0) v.push_back({kStLoad, src->h, q, 0});
        if (pl.how == kSnap) v.push_back({kStRestore, src->h, pl.snap, 0});
        if (pl.how == kEnd) v.push_back({kStRestoreEnd, src->h, 0, 0});
        if (src != S) v.push_back({kStCopySnaps, src->h, S->h, q});
        else v.push_back({kStDrop, S->h, q, 0});
      }
      if (pl.how == kCold) S->lo = S->clo = S->w = 0;
      else if (pl.how == kSnap) S->lo = pl.snap - 128, S->clo = q, S->w = q;
      else if (pl.how == kEnd) S->lo = src->end_lo, S->clo = src->end_clo, S->w = src->end_w;
      else S->lo = src->lo, S->clo = src->clo, S->w = src->w;
      if (src && src != S) S->enc_snaps = src->enc_snaps;
      S->enc_snaps.erase(std::remove_if(S->enc_snaps.begin(), S->enc_snaps.end(), [q](int x) { return x > q; }),
                         S->enc_snaps.end());
      S->dec_lo = !src || pl.how == kCold ? 0
                  : pl.how == kSnap       ? std::max(0, q - 127)
                  : pl.how == kEnd        ? src->end_dec_lo
                                          : src->dec_lo;
      S->pf = std::min(src_pf, q);
      slot_[s] = h.session_id;
      bump_slot(s);
      S->slot = s;
      S->used = ++clock_;
      S->t_used = unix_now();
      S->hist.assign(f.rq.prompt.begin(), f.rq.prompt.begin() + q);
      if (S->pe_snap > q) S->pe_snap = -1;
      const bool want_pe_snap = n >= 128 && (o_.snap_every <= 0 || n % o_.snap_every != 0) && n != S->pe_snap;
      if (want_pe_snap && S->pe_snap >= 0 && v.size() < (size_t)kMaxOps) {
        v.push_back({kStDropSnap, S->h, S->pe_snap, 0});
        S->pe_snap = -1;
      }
      f.pe_snap_want = want_pe_snap ? n : 0;

      Cmd ct{};
      ct.op = kCmdTokens;
      ct.slot = s;
      ct.pos0 = copy_on ? 0 : std::max(0, q - 3);
      if (delta_on && q > 0) {
        const std::vector<int32_t>& hh = m_.history(s);
        const int lim = std::min<int>((int)hh.size(), std::max(0, q - 3));
        int L = 0;
        while (L < lim && hh[L] == f.rq.prompt[L]) ++L;
        ct.pos0 = L;
        ct.delta = 1;
        ct.hist_hash = copy_hist_hash(hh.data(), L);
      }
      ct.n = n - ct.pos0;
      ct.n_pred = copy_on ? (int)f.rq.pred.size() : 0;
      if (v.size() > (size_t)kMaxOps) die("serve: %zu state operations in mixed-PD admit", v.size());
      ct.n_ops = (int)v.size();
      std::copy(v.begin(), v.end(), ct.ops);
      issue(ct);
      bcast_payload(ring_, const_cast<int32_t*>(f.rq.prompt.data() + ct.pos0), (size_t)ct.n * 4, 0);
      m_.set_tokens(ct.pos0, ct.n, f.rq.prompt.data() + ct.pos0);
      if (ct.n > 0) m_.engram_prefetch_tokens(s, ct.pos0, f.rq.prompt.data() + ct.pos0, std::min(ct.n, 16384));
      if (copy_on) {
        if (ct.n_pred > 0) bcast_payload(ring_, f.rq.pred.data(), f.rq.pred.size() * 4, 0);
        set_prediction(s, f.rq.pred.data(), ct.n_pred);
      }
      if (web_) web_->on_slot_prefill_start(s, h.req_id, h.session_id, n, q, (int32_t)h.max_new_tokens, m_.slot_ctx(s));
      f.tu.ops_ms = 1e3 * (now_s() - f.t_start);
      f.t_paused = now_s();
      admitted.push_back(std::move(f));
    }

    for (auto it = admitted.rbegin(); it != admitted.rend(); ++it) rot_.push_front(std::move(*it));
    return true;
  }

  // Coalesced multi-request wave prefill for concurrent short cold text prompts AND warm incremental continuations
  // (2..min(slots, kMaxSess)). Eliminates serialized 1-by-1 prefill stalls so all K requests enter wide decode together.
  bool try_admit_batch_wave(int max_prompt_tok, int max_warm_tok = 0) {
    const int max_k = std::min<int>((int)slot_.size(), model::ops::kMaxSess);
    if (max_k < 2 || (int)ready_.size() < 2) return false;
    forget_evicted();

    const int lvl = reuse_exact();
    const bool warm_allowed =
        sched_pd_enabled() && max_warm_tok > 0 && lvl < 2 && (lvl == 0 || reuse_rows() > 0);

    auto pick_slot_excl = [&](const std::set<uint64_t>& keep_sess, const std::set<int>& used_slots, int need) -> int {
      const int ns = (int)slot_.size();
      const int big = m_.slot_ctx(0);
      for (int pass = 0; pass < 2; ++pass)
        for (int s = 0; s < ns; ++s)
          if (!used_slots.count(s) && !slot_[s] && fits(s, need) && (pass == 1 || m_.slot_ctx(s) < big)) return s;
      int best = -1;
      uint64_t used = UINT64_MAX;
      for (int s = 0; s < ns; ++s) {
        if (used_slots.count(s) || !fits(s, need) || flying_.count(slot_[s]) || keep_sess.count(slot_[s])) continue;
        const auto it = sess_.find(slot_[s]);
        const uint64_t u = it == sess_.end() ? 0 : it->second.used;
        if (u < used) best = s, used = u;
      }
      return best;
    };

    struct Picked {
      size_t idx = 0;
      int slot = -1;
      Plan pl{};
      bool src_live = false;
    };
    std::vector<Picked> picked;
    std::set<uint64_t> wave_sess;
    std::set<int> used_slots;

    for (size_t idx = 0; idx < ready_.size() && (int)picked.size() < max_k; ++idx) {
      const Request& rq = ready_[idx];
      const fe::SubmitHeader& h = rq.h;
      if (!picked.empty() && ((ready_[picked.front().idx].h.flags ^ h.flags) & fe::kFlagGlp)) continue;
      const int n = (int)rq.prompt.size();
      if (n < 1 || n >= o_.max_ctx) continue;
      if (h.session_id == 0 || h.max_new_tokens < 1 || rq.stop.size() > (size_t)kMaxStop) continue;
      if (!(h.temperature >= 0.f) || !(h.top_p > 0.f && h.top_p <= 1.f)) continue;
      if (!rq.spans.empty() || Io::cancelled(rq)) continue;
      if (o_.profile_from_req && h.req_id == o_.profile_from_req) continue;
      bool tok_ok = true;
      for (const int32_t t : rq.prompt)
        if (t < 0 || t >= model::kVocab) { tok_ok = false; break; }
      if (!tok_ok) continue;
      if (flying_.count(h.session_id) || wave_sess.count(h.session_id)) continue;

      Session* S = find(h.session_id);
      if (!S && h.base_session_id && find(h.base_session_id)) continue;  // let go() handle session forks
      if (S && m_.state_info(S->h).on_disk) continue;                    // let go() partial-unspill disk sessions

      const int need = need_clamped(rq);
      int s = (S && S->slot >= 0 && fits(S->slot, need) && !used_slots.count(S->slot)) ? S->slot : -1;
      if (s < 0) s = pick_slot_excl(wave_sess, used_slots, need);
      if (s < 0) continue;

      const bool src_live = S && S->slot == s;
      const int p = S ? std::min(lcp(S->hist, rq.prompt), n - 1) : 0;
      const Plan pl = S ? choose(*S, src_live, p, n) : Plan{};
      const int q = pl.q;
      const int rem = n - q;
      if (q == 0) {
        if (rem > max_prompt_tok) continue;
      } else {
        if (!warm_allowed || rem > max_warm_tok || (o_.ced && rem >= kReplay)) continue;
      }

      picked.push_back(Picked{idx, s, pl, src_live});
      wave_sess.insert(h.session_id);
      if (slot_[s]) wave_sess.insert(slot_[s]);
      used_slots.insert(s);
    }

    const int K = (int)picked.size();
    if (K < 2) return false;

    std::vector<Request> reqs(K);
    {
      std::deque<Request> rem;
      size_t pi = 0;
      for (size_t idx = 0; idx < ready_.size(); ++idx) {
        if (pi < picked.size() && idx == picked[pi].idx) {
          reqs[pi] = std::move(ready_[idx]);
          ++pi;
        } else {
          rem.push_back(std::move(ready_[idx]));
        }
      }
      ready_ = std::move(rem);
    }

    static const bool copy_on = CopyKnobs::get().on && m_.spec_copy();
    static const bool delta_on = copy_on && CopyKnobs::get().delta;
    static const int force_ntop = std::getenv("DSGB10_FORCE_NTOP") ? std::atoi(std::getenv("DSGB10_FORCE_NTOP")) : 0;
    const double t_wave0 = now_s();
    std::vector<Flight> fl(K);
    std::vector<Session*> sess_ptrs(K, nullptr);
    std::vector<BatchPrefillEntry> entries(K);
    int n_cold = 0, n_warm = 0, total_rows = 0;

    for (int k = 0; k < K; ++k) {
      Flight& f = fl[k];
      f.rq = std::move(reqs[k]);
      f.t_start = t_wave0;
      const fe::SubmitHeader& h = f.rq.h;
      const int n = (int)f.rq.prompt.size();
      const int s = picked[k].slot;
      const Plan pl = picked[k].pl;
      const int q = pl.q;
      const bool src_live = picked[k].src_live;
      if (q > 0) ++n_warm;
      else ++n_cold;
      total_rows += (n - q);

      f.sp.temperature = h.temperature;
      f.sp.top_p = h.top_p;
      f.sp.top_k = model::gsample_top_k((int32_t)std::min<uint32_t>(h.top_k, (1u << 30) - 1), h.temperature, h.top_p,
                                        (h.flags & fe::kFlagSeed) != 0);
      f.sp.n_top = (h.flags & fe::kFlagLogprobs) ? (int32_t)std::min<uint32_t>(h.n_top_logprobs, model::ops::kTopLogprobs) : 0;
      if ((h.flags & fe::kFlagLogprobs) && f.sp.n_top < 1) f.sp.n_top = 1;
      if (force_ntop > 0) f.sp.n_top = std::min(force_ntop, (int)model::ops::kTopLogprobs);
      f.sp.flags = (h.flags & fe::kFlagGlp) ? model::kSampGlp : 0;
      f.sp.seed = (h.flags & fe::kFlagSeed) ? h.seed : rng_();
      f.q = q;
      f.pl = pl;
      flying_.insert(h.session_id);

      Session* S = find(h.session_id);
      const int src_pf = S ? S->pf : 0;
      if (S && S->slot >= 0 && S->slot != s) {
        persist_slot(S->slot, true);
      }
      std::vector<StateOp> v;
      if (slot_[s] && slot_[s] != h.session_id) {
        if (Session* y = find(slot_[s])) {
          persist_ops(*y, v);
          y->slot = -1;
        }
        slot_[s] = 0;
      }
      if (!S) {
        Session ns;
        ns.h = next_h_++;
        S = &sess_.emplace(h.session_id, std::move(ns)).first->second;
      } else {
        if (!src_live && q > 0) v.push_back({kStLoad, S->h, q, 0});
        if (pl.how == kSnap) v.push_back({kStRestore, S->h, pl.snap, 0});
        if (pl.how == kEnd) v.push_back({kStRestoreEnd, S->h, 0, 0});
        v.push_back({kStDrop, S->h, q, 0});
      }
      if (pl.how == kCold) S->lo = S->clo = S->w = 0;
      else if (pl.how == kSnap) S->lo = pl.snap - 128, S->clo = q, S->w = q;
      else if (pl.how == kEnd) S->lo = S->end_lo, S->clo = S->end_clo, S->w = S->end_w;
      S->dec_lo = pl.how == kCold ? 0
                  : pl.how == kSnap ? std::max(0, q - 127)
                  : pl.how == kEnd  ? S->end_dec_lo
                                    : S->dec_lo;
      S->pf = std::min(src_pf, q);
      slot_[s] = h.session_id;
      bump_slot(s);
      S->slot = s;
      S->used = ++clock_;
      S->t_used = unix_now();
      S->hist.assign(f.rq.prompt.begin(), f.rq.prompt.begin() + q);
      if (S->pe_snap > q) S->pe_snap = -1;
      S->enc_snaps.erase(std::remove_if(S->enc_snaps.begin(), S->enc_snaps.end(), [q](int x) { return x > q; }),
                         S->enc_snaps.end());
      const bool want_pe_snap =
          sched_pd_enabled() && pd_.mode != kPdDecode && n >= 128 &&
          (o_.snap_every <= 0 || n % o_.snap_every != 0) && n != S->pe_snap;
      int32_t fused_pe = 0;
      if (want_pe_snap && v.size() < (size_t)kMaxOps) {
        if (S->pe_snap >= 0) {
          v.push_back({kStDropSnap, S->h, S->pe_snap, 0});
          S->pe_snap = -1;
        }
        fused_pe = n;
      }
      sess_ptrs[k] = S;

      Cmd ct{};
      ct.op = kCmdTokens;
      ct.slot = s;
      ct.pos0 = copy_on ? 0 : std::max(0, q - 3);
      if (delta_on && q > 0) {
        const std::vector<int32_t>& hh = m_.history(s);
        const int lim = std::min<int>((int)hh.size(), std::max(0, q - 3));
        int L = 0;
        while (L < lim && hh[L] == f.rq.prompt[L]) ++L;
        ct.pos0 = L;
        ct.delta = 1;
        ct.hist_hash = copy_hist_hash(hh.data(), L);
      }
      ct.n = n - ct.pos0;
      ct.n_pred = copy_on ? (int)f.rq.pred.size() : 0;
      if (v.size() > (size_t)kMaxOps) die("serve: %zu state operations in batch wave", v.size());
      ct.n_ops = (int)v.size();
      std::copy(v.begin(), v.end(), ct.ops);
      issue(ct);
      bcast_payload(ring_, const_cast<int32_t*>(f.rq.prompt.data() + ct.pos0), (size_t)ct.n * 4, 0);
      m_.set_tokens(ct.pos0, ct.n, f.rq.prompt.data() + ct.pos0);
      if (ct.n > 0) m_.engram_prefetch_tokens(s, ct.pos0, f.rq.prompt.data() + ct.pos0, std::min(ct.n, 16384));
      if (copy_on) {
        if (ct.n_pred > 0) bcast_payload(ring_, f.rq.pred.data(), f.rq.pred.size() * 4, 0);
        set_prediction(s, f.rq.pred.data(), ct.n_pred);
      }
      if (web_) web_->on_slot_prefill_start(s, h.req_id, h.session_id, n, q, (int32_t)h.max_new_tokens, m_.slot_ctx(s));

      entries[k].slot = s;
      entries[k].handle = S->h;
      entries[k].pos0 = q;
      entries[k].n = n;
      entries[k].snap_every = o_.snap_every;
      entries[k].pe_snap = fused_pe;
      entries[k].sp = f.sp;
    }

    const double t_after_ops = now_s();
    for (int k = 0; k < K; ++k) fl[k].tu.ops_ms = 1e3 * (t_after_ops - fl[k].t_start);

    Cmd cpf{};
    cpf.op = kCmdBatchPrefill;
    cpf.n = K;
    cpf.snap_every = o_.snap_every;
    issue(cpf);
    bcast_payload(ring_, entries.data(), entries.size() * sizeof(BatchPrefillEntry), 0);

    run_batch_prefill(m_, cpf, entries, wd_, [&](int k, const model::SampleOut& o, int row) {
      Flight& f = fl[k];
      f.t_first = now_s();
      if (!Io::cancelled(f.rq)) {
        const int32_t tok0 = o.row[row].token;
        tokens(f.rq, o, row);
        f.out.push_back(tok0);
      }
    });

    const double t_wave_end = now_s();
    const int dmax = m_.spec() ? std::max(dspark::draft_rows(), dspark::draft_rows_batch()) : 0;
    for (int k = 0; k < K; ++k) {
      Flight& f = fl[k];
      Session* S = sess_ptrs[k];
      const int n = (int)f.rq.prompt.size();
      S->hist.assign(f.rq.prompt.begin(), f.rq.prompt.end());
      S->w = std::max(S->w, n + dmax);
      if (entries[k].pe_snap > 0) S->pe_snap = entries[k].pe_snap;
      if (f.t_first <= 0) f.t_first = t_wave_end;
      f.tu.rows_ms = 1e3 * (f.t_first - t_after_ops);
      f.tu.tail_ms = 1e3 * (t_wave_end - f.t_first);
      if (web_) web_->on_slot_prefill_progress(S->slot, n, n, f.q, f.t_first - f.t_start);
      if (!Io::cancelled(f.rq) && n >= 128 && (o_.snap_every <= 0 || n % o_.snap_every != 0) && n != S->pe_snap) {
        Cmd cs{};
        cs.op = kCmdState;
        cs.slot = S->slot;
        if (S->pe_snap >= 0) cs.ops[cs.n_ops++] = {kStDropSnap, S->h, S->pe_snap, 0};
        cs.ops[cs.n_ops++] = {kStSnap, S->h, n, 0};
        S->pe_snap = n;
        issue(cs);
      }
    }

    if (n_warm == 0) {
      std::printf("serve: batch prefill wave of %d cold prompts in %.1f ms\n", K, 1e3 * (t_wave_end - t_wave0));
    } else {
      std::printf("serve: batch prefill wave of %d prompts (%d cold, %d warm, %d rows) in %.1f ms\n", K, n_cold,
                  n_warm, total_rows, 1e3 * (t_wave_end - t_wave0));
    }

    for (int k = 0; k < K; ++k) {
      Flight& f = fl[k];
      if (Io::cancelled(f.rq) || f.out.empty()) {
        finish(f, fe::kCancelled);
      } else if (stop_id(f, f.out.back())) {
        finish(f, fe::kStop);
      } else if ((int)f.out.size() >= (int)f.rq.h.max_new_tokens) {
        finish(f, fe::kLength);
      } else {
        f.t_paused = now_s();
        rot_.push_back(std::move(f));
      }
    }
    return true;
  }

  // Flight f's prompt run in a slot: the request's first (resume false), or the resume of a request whose
  // session lost its slot, which runs the prompt and the tokens sent so far (the session holds them: it
  // restarts at their last position, exact continuation, one row; `keep`: the sessions whose slots it may
  // not take). Either way it sends a token, the flight's next to feed, and leaves its session live in the
  // slot; false when that token (or a cancel) ended the request. The sampler's noise is a function of the
  // seed and the position, so a request run in pieces samples what a single run would.
  bool go(Flight& f, bool resume, const std::set<uint64_t>& keep = {}) {
    const fe::SubmitHeader& h = f.rq.h;
    const double t0 = now_s();
    std::vector<int32_t> cont;
    if (resume) {
      if (Io::cancelled(f.rq)) return ended(f, fe::kCancelled);
      cont.reserve(f.rq.prompt.size() + f.out.size());
      cont.assign(f.rq.prompt.begin(), f.rq.prompt.end());
      cont.insert(cont.end(), f.out.begin(), f.out.end());
      if ((int)cont.size() >= o_.max_ctx) return ended(f, fe::kContext);
    }
    const std::vector<int32_t>& prompt = resume ? cont : f.rq.prompt;
    const int n = (int)prompt.size();
    Turn resumed;
    Turn& tu = resume ? resumed : f.tu;  // the log splits a request's first run
    forget_evicted();
    unspill(h, prompt);

    // ---- the slot, where the state comes from, and from which position on it is computed
    Session* S = find(h.session_id);
    Session* src = S;
    uint64_t src_id = h.session_id;
    if (!S && h.base_session_id) src = find(h.base_session_id), src_id = h.base_session_id;
    // the session's own slot. A fork takes its base's when no request of the base is in flight: the base's
    // state goes to the store, and the fork goes on from it in place. A base in flight keeps its slot; its
    // state goes to the store, and the fork starts from there in a slot of its own.
    const int need = need_clamped(f.rq);
    int s = S ? S->slot : -1;
    if (s >= 0 && !fits(s, need)) persist_slot(s, true), s = -1;  // a small slot: the session moves to a big one
    if (!S && src && src->slot >= 0) {
      if (!flying_.count(src_id) && fits(src->slot, need)) s = src->slot;
      else persist_slot(src->slot, false);
    }
    if (s < 0) s = pick_slot(keep, need);
    if (s < 0) die("serve: no slot for request %llu", (unsigned long long)h.req_id);  // admit() saw one
    const bool src_live = src && src->slot == s;
    const int p = src ? std::min(lcp(src->hist, prompt), n - 1) : 0;
    const Plan pl = src ? choose(*src, src_live, p, n) : Plan{};
    const int q = pl.q;
    const int lvl = reuse_exact();
    const int src_pf = src ? src->pf : 0;  // WARM: the source's prefill frontier (S may be src: read it now)
    bool all_pf = true;                    // every row of this run went through the prefill path
    NVTX_RANGE("req %llu new %d ctx %d %s", (unsigned long long)h.req_id, n - q, n, kHow[pl.how]);
    if (!resume) {
      f.q = q, f.pl = pl;
      // where the state came from, for the log (counts only), and why a start is cold: no base named
      // (the front-end found no session to continue), a session or base this engine does not hold (lost
      // at a restart, or evicted), or a common prefix short of every restart point of the one it holds.
      // A request's first run only: a resume continues from the session's own end.
      char from[192];
      if (!src) {
        if (h.base_session_id)
          std::snprintf(from, sizeof from, "a fork of %016llx, which this engine does not hold",
                        (unsigned long long)h.base_session_id);
        else
          std::snprintf(from, sizeof from, "no base named, and this engine does not hold the session");
      } else {
        const int k = S ? std::snprintf(from, sizeof from, "its own history: common prefix %d ids", p)
                        : std::snprintf(from, sizeof from, "a fork of %016llx: common prefix %d ids",
                                        (unsigned long long)h.base_session_id, p);
        if (pl.how == kCold && k > 0 && k < (int)sizeof from) {
          const int r = first_restart(*src);
          if (r < 0) std::snprintf(from + k, sizeof from - k, ", and it has no restart point");
          else if (p < r) std::snprintf(from + k, sizeof from - k, ", under its first restart point %d", r);
          else std::snprintf(from + k, sizeof from - k, ", and no restart point up to it is usable");
        }
      }
      std::printf("serve: req %llu restart: %s; reused %d (%s)\n", (unsigned long long)h.req_id, from, q, kHow[pl.how]);
    }
    std::vector<StateOp> v;
    if (slot_[s] && slot_[s] != h.session_id) {  // the slot's session (a fork's base too) keeps its state in the store
      if (Session* y = find(slot_[s])) {
        persist_ops(*y, v);
        y->slot = -1;
      }
      slot_[s] = 0;
    }
    if (!S) {
      Session ns;
      ns.h = next_h_++;
      S = &sess_.emplace(h.session_id, std::move(ns)).first->second;
    }
    if (src) {
      if (!src_live && q > 0) v.push_back({kStLoad, src->h, q, 0});
      if (pl.how == kSnap) v.push_back({kStRestore, src->h, pl.snap, 0});
      if (pl.how == kEnd) v.push_back({kStRestoreEnd, src->h, 0, 0});
      if (src != S) v.push_back({kStCopySnaps, src->h, S->h, q});  // a fork: src's snapshots are S's too
      else v.push_back({kStDrop, S->h, q, 0});                     // S forgets what follows q
    }
    // the new live state's exact ranges
    if (pl.how == kCold) S->lo = S->clo = S->w = 0;
    else if (pl.how == kSnap) S->lo = pl.snap - 128, S->clo = q, S->w = q;
    else if (pl.how == kEnd) S->lo = src->end_lo, S->clo = src->end_clo, S->w = src->end_w;
    else S->lo = src->lo, S->clo = src->clo, S->w = src->w;
    slot_[s] = h.session_id;
    S->slot = s;
    S->used = ++clock_;
    S->t_used = unix_now();
    S->hist.assign(prompt.begin(), prompt.begin() + q);
    if (S->pe_snap > q) S->pe_snap = -1;  // dropped
    const bool want_pe_snap =
        sched_pd_enabled() && pd_.mode != kPdDecode && !resume && n >= 128 &&
        (o_.snap_every <= 0 || n % o_.snap_every != 0) && n != S->pe_snap;
    if (want_pe_snap && S->pe_snap >= 0 && v.size() < (size_t)kMaxOps) {
      v.push_back({kStDropSnap, S->h, S->pe_snap, 0});
      S->pe_snap = -1;
    }
    // CED: S's encoder-only snapshots up to q (a fork's are src's), where its decoder rings are valid
    if (src && src != S) S->enc_snaps = src->enc_snaps;
    S->enc_snaps.erase(std::remove_if(S->enc_snaps.begin(), S->enc_snaps.end(), [q](int x) { return x > q; }),
                       S->enc_snaps.end());
    S->dec_lo = !src || pl.how == kCold ? 0
                : pl.how == kSnap       ? std::max(0, q - 127)
                : pl.how == kEnd        ? src->end_dec_lo
                                        : src->dec_lo;
    const bool ced = o_.ced && n - q >= kReplay;  // else an exact continuation
    if (ced) S->dec_lo = kNever;                  // until the replay has run

    // ---- the prompt's tokens (Engram hashes 3 positions back), with the state operations, in the slot
    {
      Cmd c{};
      c.op = kCmdTokens;
      c.slot = s;
      // copy drafts (server/copy.h): every rank's matcher reads the whole prompt, so it goes from position 0
      static const bool copy_on = CopyKnobs::get().on && m_.spec_copy();
      c.pos0 = copy_on ? 0 : std::max(0, q - 3);
      // copy drafts (DSGB10_COPY_DELTA): every rank's history of the slot is this rank's (the same commands and steps); what
      // it holds of the prompt already is not sent again: from the first token that differs, at most q - 3 (the start
      // without copy drafts). A slot that held another sequence gets the whole prompt.
      static const bool delta_on = copy_on && CopyKnobs::get().delta;
      if (delta_on) {
        const std::vector<int32_t>& hh = m_.history(s);
        const int lim = std::min<int>((int)hh.size(), std::max(0, q - 3));
        int L = 0;
        if (f.rq.spans.empty()) {
          while (L < lim && hh[L] == prompt[L]) ++L;
        } else {  // vision: the history holds -1 at image positions
          std::vector<int32_t> w(prompt.begin(), prompt.begin() + lim);
          for (const fe::ImageSpan& sp : f.rq.spans)
            for (int k = sp.start; k < (int)(sp.start + sp.rows) && k < lim; ++k) w[k] = -1;
          while (L < lim && hh[L] == w[L]) ++L;
        }
        c.pos0 = L;
        c.delta = 1;
        c.hist_hash = copy_hist_hash(hh.data(), L);
      }
      c.n = n - c.pos0;
      c.n_pred = copy_on ? (int)f.rq.pred.size() : 0;
      if (v.size() > (size_t)kMaxOps) die("serve: %zu state operations for one command", v.size());
      c.n_ops = (int)v.size();
      std::copy(v.begin(), v.end(), c.ops);
      tu = Turn{};
      if (!resume && o_.profile_from_req && h.req_id == o_.profile_from_req && !g_prof) {
        c.flags |= model::kFlagProfile;  // the other ranks open it too (cmd.cpp follow)
        CUDA_CHECK(cudaProfilerStart());
        g_prof = true;
      }
      m_.mark(0);
      issue(c);
      m_.mark(1);
      if (f.rq.spans.empty()) {
        // Zero-copy text path (avoids up to 4 MiB prompt vector copy on 1M-token prompts).
        bcast_payload(ring_, const_cast<int32_t*>(prompt.data() + c.pos0), (size_t)c.n * 4, 0);
        m_.set_tokens(c.pos0, c.n, prompt.data() + c.pos0);
        if (c.n > 0) m_.engram_prefetch_tokens(s, c.pos0, prompt.data() + c.pos0, std::min(c.n, 16384));
      } else {
        std::vector<int32_t> t(prompt.begin() + c.pos0, prompt.end());
        for (const fe::ImageSpan& sp : f.rq.spans)  // vision: image positions are dead to Engram (-1)
          for (int k = std::max<int>(sp.start, c.pos0); k < (int)(sp.start + sp.rows); ++k) t[k - c.pos0] = -1;
        bcast_payload(ring_, t.data(), t.size() * 4, 0);
        m_.set_tokens(c.pos0, c.n, t.data());
        if (c.n > 0) m_.engram_prefetch_tokens(s, c.pos0, t.data(), std::min(c.n, 16384));
      }
      if (copy_on) {  // the request's prediction, to every rank (none: the slot's earlier one is dropped)
        if (c.n_pred > 0) bcast_payload(ring_, f.rq.pred.data(), f.rq.pred.size() * 4, 0);
        set_prediction(s, f.rq.pred.data(), c.n_pred);
      }
      if (!f.rq.spans.empty()) images(f.rq);
      tu.ops_ms = 1e3 * (now_s() - (resume ? t0 : f.t_start));
    }
    // ---- prefill [q, n): chunks of prefill_rows; a short remainder as one step
    if (web_) web_->on_slot_prefill_start(s, h.req_id, h.session_id, n, q, (int32_t)h.max_new_tokens, m_.slot_ctx(s));
    const int rr_raw = reuse_rows();
    const int rr_max = rr_raw == 0 ? 0
                                   : (rr_raw == 1 ? (o_.small_rows > 0 ? o_.small_rows : model::kMaxSessRows)
                                                  : std::min(rr_raw, kReplay - 1));
    // Only an initial, non-strict Auto prefill can lend the GPU to existing
    // decoders. A resume may already be constructing a batch in run().
    // Keep this plan fixed: c.next can start lookup for the following chunk.
    const bool mix = !resume && ced && sched_pd_enabled() && pd_.mode == kPdAuto &&
                     !rot_.empty() && has_resident_decode(s);
    int pos = q;
    model::SampleOut first{};
    int first_row = 0;
    bool cancelled = false;
    // The standalone dashboard tails rank 0. Send only completed work, never prompt content.
    double pf_sample_start = now_s();
    bool pf_sample_open = false;
    while (pos < n) {
      if (Io::cancelled(f.rq)) {
        cancelled = true;
        break;
      }
      const int rem = n - pos;
      bool img = false;  // vision: rows of an image span take the chunk path (the step path has no injection)
      for (const fe::ImageSpan& sp : f.rq.spans) img = img || (int)(sp.start + sp.rows) > pos;
      // WARM: a prompt's remainder keeps the prefill path. INTEG: except a prompt of at most --small-rows positions, which a
      // cold run computes as one decode step (so with the level on, a cold short prompt still gives today's reply).
      // DSGB10_REUSE_ROWS=<max_rem> (default 0): route short reused-prefix remainders (q > 0, lvl < 2, !ced, !img, rem <= rr_max)
      // through CUDA-graphed kCmdRows chunks (<= kMaxSessRows = 8 each) instead of ungraphed kCmdPrefill.
      // Preserves all invariants: ring_kv/ring_sc, carry (choose() ensures valid carry or even q), ckv/ik + CSA2 max_ksc
      // (compressor_emit sets 255 + auto-finalizes 64-key pages), DSpark windows (launch_spec accept+draft), snapshots
      // (R<=8 + draft<=7 -> 143<256 ring slots), tetris_states, pld_hist, and S->pf.
      auto pf_chunk_len = [&](int left) {
        if (mix) return mixed_rows(left, o_.prefill_rows);
        const int step =
            (sched_pd_enabled() && pd_.mode != kPdDecode && !rot_.empty() &&
             o_.prefill_rows > 16384 && o_.prefill_rows <= 18432)
                ? 16384
                : o_.prefill_rows;
        return left <= o_.prefill_rows ? left : step;
      };
      const bool reuse_fast = rr_max > 0 && q > 0 && lvl < 2 && !ced && !img && rem <= rr_max;
      const int R = reuse_fast ? std::min(model::kMaxSessRows, rem) : pf_chunk_len(rem);
      const bool last = pos + R == n;
      Cmd c{};
      c.slot = s;
      c.pos0 = pos;
      c.rows = R;
      c.sp = f.sp;
      c.handle = S->h;
      if (sched_pd_enabled() && g_pd_agent_snaps.load(std::memory_order_relaxed) && pos == 0 &&
          pos + R >= kEarlySnap && n >= 256 &&
          (o_.snap_every <= 0 || kEarlySnap < o_.snap_every) && c.n_snaps < kMaxSnaps) {
        c.snaps[c.n_snaps++] = kEarlySnap;
      }
      for (int sn = (pos / o_.snap_every + 1) * o_.snap_every; sn <= pos + R; sn += o_.snap_every)
        if (sn >= 128 && c.n_snaps < kMaxSnaps && (!o_.snap_thin || keep_snap(sn, n, o_.snap_every)))
          c.snaps[c.n_snaps++] = sn;  // none that the prompt's end would thin at once
      bool fused_pe_snap = false;
      if (last && want_pe_snap && c.n_snaps < kMaxSnaps) {
        c.snaps[c.n_snaps++] = n;
        fused_pe_snap = true;
      }
      wd_.started = now_s();
      const bool step_ok = resume || lvl < 1 || n <= o_.small_rows;
      if ((reuse_fast || (R <= o_.small_rows && step_ok)) && !ced && !img) {
        all_pf = false;
        c.op = kCmdRows;
        std::copy(prompt.begin() + pos, prompt.begin() + pos + R, c.tokens);
        const bool prime_ss0 =
            sched_pd_enabled() && last && !resume && o_.spec && m_.spec() && (int)h.max_new_tokens > 1;
        if (prime_ss0) {
          c.spec = 1;
          c.spec_drafts = o_.spec_drafts;
          c.spec_thresh = o_.spec_thresh;
          std::copy(o_.spec_cost, o_.spec_cost + 3, c.spec_cost);
          c.spec_gate = o_.spec_gate;
          std::copy(o_.spec_row_ms, o_.spec_row_ms + model::ops::kDrafts + 1, c.spec_row_ms);
          c.spec_tok = f.spec_tok, c.spec_ms = f.spec_ms;
          c.limit = (int)std::min<int64_t>(m_.slot_ctx(s), (int64_t)n + (int64_t)h.max_new_tokens - 1);
        }
        issue(c);
        const uint64_t k = run_rows(m_, c);
        first = m_.wait(k);
        if (fused_pe_snap) S->pe_snap = n;
        tu.rows_ms += m_.last_gpu_ms();
        first_row = R - 1;
        if (prime_ss0 && !first.tree_on && first.next_pos0 == n && first.next_rows >= 1 &&
            first.next_rows <= model::kDecodeRows && first.next_tok[0] == first.row[first_row].token) {
          ss0_.valid = true;
          ss0_.req_id = h.req_id;
          ss0_.session_id = h.session_id;
          ss0_.slot = s;
          ss0_.pos0 = first.next_pos0;
          ss0_.rows = first.next_rows;
          std::copy(first.next_tok, first.next_tok + first.next_rows, ss0_.tok);
          if (first.next_rows > 1) {
            f.hot_slot = s;
            f.hot_epoch = slot_epoch_[s];
            f.hot_pos0 = first.next_pos0;
            f.hot_rows = std::min<int>(first.next_rows, model::ops::kPfChunkTok);
            std::copy(first.next_tok, first.next_tok + f.hot_rows, f.hot_tok);
          }
        }
        S->w = std::max(S->w, pos + R + (m_.spec() ? std::max(dspark::draft_rows(), dspark::draft_rows_batch()) : 0));  // its draft's block keys
        if (last && engram_pf_enabled()) {
          const int next_p = pos + R;
          const int lim = m_.slot_ctx(s);
          const int32_t tok0 = first.row[first_row].token;
          if (next_p >= 0 && next_p < lim && tok0 >= 0 && tok0 < model::kVocab) {
            int32_t pf_tok[1 + model::ops::kDrafts];
            pf_tok[0] = tok0;
            int pn = 1;
            if (m_.spec()) {
              const int cap = std::min(model::ops::kDrafts, dspark::draft_rows());
              for (int j = 0; j < cap && next_p + pn < lim; ++j) {
                if (first.drafts[j] < 0 || first.drafts[j] >= model::kVocab) break;
                pf_tok[pn++] = first.drafts[j];
              }
            }
            m_.engram_prefetch_tokens(s, next_p, pf_tok, pn);
          }
        }
      } else {
        c.op = kCmdPrefill;
        c.flags = (last ? kPfSample : 0) | (ced ? kPfCed : 0);
        const int rest = n - pos - R;
        bool img_rest = false;
        for (const fe::ImageSpan& sp : f.rq.spans) img_rest = img_rest || (int)(sp.start + sp.rows) > pos + R;
        const bool rest_reuse_fast = rr_max > 0 && q > 0 && lvl < 2 && !ced && !img_rest && rest > 0 && rest <= rr_max;
        c.next = (!rest_reuse_fast && (rest > o_.small_rows || ((ced || !step_ok) && rest > 0)))
                     ? pf_chunk_len(rest)
                     : 0;
        // Do not leave a pending lookup or prefill L2 policy across a decode.
        if (mix) c.next = 0;
        for (int i = 0; i < c.n_snaps; ++i)
          if (ced && c.snaps[i] < n) S->enc_snaps.push_back(c.snaps[i]);  // the replay covers only one at n
        issue(c);
        const uint64_t k = run_prefill(m_, c);
        if (fused_pe_snap) S->pe_snap = n;
        if (k != ~0ull) {
          first = m_.wait(k), first_row = 0;
          if (engram_pf_enabled()) {
            const int next_p = pos + R;
            const int32_t tok0 = first.row[0].token;
            if (next_p >= 0 && next_p < m_.slot_ctx(s) && tok0 >= 0 && tok0 < model::kVocab)
              m_.engram_prefetch_tokens(s, next_p, &tok0, 1);
          }
        }
        if (!last) m_.drain();  // the last chunk's tail (the draft windows' seeding) drains after tok0 is out
        if (!last) tu.add_split(m_);
        else tu.pending = true;
        ++tu.chunks;
        S->w = std::max(S->w, pos + R);
      }
      wd_.started = 0;
      S->hist.insert(S->hist.end(), prompt.begin() + pos, prompt.begin() + pos + R);
      pos += R;
      if (web_) {
        web_->on_slot_prefill_progress(s, pos, n, q, now_s() - t0);
      } else if (!last && !reuse_fast) {
        const double end = now_s();
        std::fprintf(stderr, "serve: pfchunk %d %d %d %d %.9f %.6f\n",
                     pos, n, q, R, end - pf_sample_start, dswebui::now_epoch_sec());
        pf_sample_start = end;
        pf_sample_open = true;
      }
      if (mix && !last && !g_stop && !Io::cancelled(f.rq)) {
        // Non-final prefill drained above. Only decode commands are allowed:
        // another prefill could overwrite CED replay rows and image state.
        if (lend_decode(s)) pf_sample_start = now_s();
      }
    }
    if (pf_sample_open) std::fputs("serve: pfchunk end\n", stderr);
    if (!f.rq.spans.empty()) {  // vision: the spans are for this prompt's chunks only
      Cmd c{};
      c.op = kCmdImages;
      c.n = 0;
      issue(c);
      m_.set_images(0, nullptr, nullptr, nullptr);
    }
    // WARM: [0, pos) is the prefill path's when this run was, from a restart at or below the source's frontier
    S->pf = all_pf && q <= src_pf ? pos : std::min(src_pf, q);
    const double t_first = now_s();
    if (resume) f.resume_s += t_first - t0;
    else f.t_first = t_first;
    if (ced && !cancelled) S->dec_lo = n - kReplay;
    auto drain = [&] {
      wd_.started = now_s();
      m_.drain();
      wd_.started = 0;
    };
    if (cancelled || Io::cancelled(f.rq)) {
      drain();
      return ended(f, fe::kCancelled);
    }

    // ---- the token, the next to feed; then the last chunk's tail drains
    const int32_t tok0 = first.row[first_row].token;
    tokens(f.rq, first, first_row);
    f.out.push_back(tok0);
    drain();
    tu.ops_gpu_ms = m_.mark_ms(0, 1);
    if (tu.pending) tu.add_split(m_);  // the last chunk's
    tu.tail_ms = 1e3 * (now_s() - t_first);
    // the window snapshot at the prompt's end (a first run's): a later request that keeps the prompt but
    // not what was generated after it (an agent dropping the reasoning, say) restarts there
    if (!resume && n >= 128 && n % o_.snap_every != 0 && n != S->pe_snap) {
      Cmd c{};
      c.op = kCmdState;
      c.slot = s;
      if (S->pe_snap >= 0) c.ops[c.n_ops++] = {kStDropSnap, S->h, S->pe_snap, 0};
      c.ops[c.n_ops++] = {kStSnap, S->h, n, 0};
      S->pe_snap = n;
      issue(c);
    }
    if (stop_id(f, tok0)) return ended(f, fe::kStop);
    if ((int)f.out.size() >= (int)h.max_new_tokens) return ended(f, fe::kLength);
    return true;
  }

  // Vision: rq's spans and rows to every rank (kCmdImages), for the prefill chunks that follow.
  void images(const Request& rq) {
    const double t0 = now_s();
    Cmd c{};
    c.op = kCmdImages;
    c.n = (int)rq.spans.size();
    issue(c);
    std::vector<int32_t> lh(2 * rq.spans.size());
    for (size_t i = 0; i < rq.spans.size(); ++i)
      lh[i] = (int32_t)rq.spans[i].start, lh[rq.spans.size() + i] = (int32_t)(rq.spans[i].start + rq.spans[i].rows);
    bcast_payload(ring_, lh.data(), lh.size() * 4, 0);
    std::vector<uint16_t> rows(rq.img);
    bcast_payload(ring_, rows.data(), rows.size() * 2, 0);
    m_.set_images(c.n, lh.data(), lh.data() + c.n, rows.data());
    std::printf("serve: req %llu images: %d spans, %zu rows, sent to every rank in %.1f ms\n",
                (unsigned long long)rq.h.req_id, c.n, rows.size() / fe::kImageDim, 1e3 * (now_s() - t0));
  }

  bool ended(Flight& f, uint32_t why) {
    finish(f, why);
    return false;
  }
  static bool stop_id(const Flight& f, int32_t t) { return std::count(f.rq.stop.begin(), f.rq.stop.end(), t) > 0; }

  // Positions a request may reach: its prompt and every token it may generate (the slot must hold them).
  static int need_of(const Request& rq) {
    return (int)std::min<int64_t>((int64_t)rq.prompt.size() + rq.h.max_new_tokens, INT32_MAX / 2);
  }
  int need_of(const Flight& f) const { return std::min(need_of(f.rq), o_.max_ctx); }
  int need_clamped(const Request& rq) const { return std::min(need_of(rq), o_.max_ctx);
  }
  bool fits(int s, int need) const { return need <= m_.slot_ctx(s); }
  // A slot for a session that holds none, among those that hold `need` positions (with big slots, the small
  // ones first): a free one; else the least recently used one whose session no request uses (its state goes
  // to the store); else, with time-slicing, the slot of the paused request whose turn comes last. Never the
  // slot of a session in `keep`. -1: none.
  int pick_slot(const std::set<uint64_t>& keep, int need = 0) const {
    const int ns = (int)slot_.size();
    const int big = m_.slot_ctx(0);
    for (int pass = 0; pass < 2; ++pass)  // small slots first (big_slots), so that the big ones stay for long requests
      for (int s = 0; s < ns; ++s)
        if (!slot_[s] && fits(s, need) && (pass == 1 || m_.slot_ctx(s) < big)) return s;
    int best = -1;
    uint64_t used = UINT64_MAX;
    for (int s = 0; s < ns; ++s) {
      if (!fits(s, need) || flying_.count(slot_[s]) || keep.count(slot_[s])) continue;
      const auto it = sess_.find(slot_[s]);
      const uint64_t u = it == sess_.end() ? 0 : it->second.used;
      if (u < used) best = s, used = u;
    }
    if (best >= 0 || o_.slice <= 0) return best;
    for (auto it = rot_.rbegin(); it != rot_.rend(); ++it) {
      const auto x = sess_.find(it->rq.h.session_id);
      if (x != sess_.end() && x->second.slot >= 0 && !keep.count(x->first) && fits(x->second.slot, need))
        return x->second.slot;
    }
    return -1;
  }
  // whether a submit that waits may pause the requests decoding: it can have a slot
  bool admissible() const { return o_.slice > 0 || pick_slot({}) >= 0; }

  static constexpr uint32_t kPaused = ~0u, kTurn = ~0u - 1;  // a run's ends that are not the request's

  // A run: the requests at the front of the turns, as many as there are slots, each with its session live
  // in its slot (one that lost its slot resumes first, in a slot taken from a request further back), decode
  // together (batch_loop, a row of each per step) or one alone (the speculative loop, with drafts). Each runs
  // to its end, or until a new request that can have a slot pauses them all (prefill first), or, while
  // requests wait for a slot, for a turn of o_.slice tokens. Then they wait again: the paused ones first, in
  // their order, those whose turn is over last.
  void run(int min_steps = 1) {
    std::vector<Flight> fl;
    std::set<uint64_t> keep;
    std::deque<Flight> later;  // big_slots: flights that need a big slot while every one is in this run
    while (fl.size() < slot_.size() && !rot_.empty()) {
      Flight f = std::move(rot_.front());
      rot_.pop_front();
      const auto it = sess_.find(f.rq.h.session_id);
      const int need = need_clamped(f.rq);
      const bool live = it != sess_.end() && it->second.slot >= 0 && fits(it->second.slot, need);
      if (!live && pick_slot(keep, need) < 0) {
        later.push_back(std::move(f));
        continue;
      }
      f.paused_s += now_s() - f.t_paused;
      if (!live && !go(f, !f.out.empty(), keep)) continue;
      keep.insert(f.rq.h.session_id);
      fl.push_back(std::move(f));
    }
    for (auto it = later.rbegin(); it != later.rend(); ++it) rot_.push_front(std::move(*it));
    if (fl.empty()) return;
    const bool turns = o_.slice > 0 && !rot_.empty();  // requests wait for a slot: a turn each
    std::vector<uint32_t> why(fl.size());
    if (fl.size() == 1 && !fl[0].out.empty()) why[0] = decode_one(fl[0], turns, min_steps);
    else decode_batch(fl, turns, why, min_steps);
    std::vector<Flight> paused;
    for (size_t k = 0; k < fl.size(); ++k) {
      fl[k].t_paused = now_s();
      if (why[k] == kPaused) paused.push_back(std::move(fl[k]));
      else if (why[k] == kTurn) rot_.push_back(std::move(fl[k]));
      else finish(fl[k], why[k]);
    }
    for (auto it = paused.rbegin(); it != paused.rend(); ++it) rot_.push_front(std::move(*it));
  }

  // Session S's history for a run that feeds the flight's next token at pos: the positions before it (one
  // more, the token's own, when a run before fed it: it goes in again, with the same KV).
  void rejoin(Session& S, int pos, uint64_t req) {
    if ((int)S.hist.size() < pos)
      die("serve: req %llu: its session holds %zu positions, its next token goes at %d", (unsigned long long)req,
          S.hist.size(), pos);
    S.hist.resize(pos);
  }

  // Flight f's run alone, in its slot: the decode loop (speculative with drafts, unless --no-spec) from its
  // next token on. Its end (fe::k*), or kPaused / kTurn.
  uint32_t decode_one(Flight& f, bool turns, int min_steps = 1) {
    const fe::SubmitHeader& h = f.rq.h;
    Session* S = find(h.session_id);
    const int pos = (int)(f.rq.prompt.size() + f.out.size()) - 1, max_new = (int)h.max_new_tokens;
    const int left = max_new - (int)f.out.size();
    rejoin(*S, pos, h.req_id);
    Cmd c{};
    c.op = kCmdDecode;
    c.slot = S->slot;
    c.pos0 = pos;
    c.tokens[0] = f.out.back();
    c.sp = f.sp;
    c.max_new = turns ? std::min(left, o_.slice) : left;  // a turn while others wait for a slot
    c.limit = m_.slot_ctx(S->slot);
    c.n_stop = (int)f.rq.stop.size();
    std::copy(f.rq.stop.begin(), f.rq.stop.end(), c.stop);
    c.ahead = 1;
    c.handle = S->h;
    c.snap_every = o_.snap_every;
    c.spec = o_.spec;
    c.spec_drafts = o_.spec_drafts;
    c.spec_thresh = o_.spec_thresh;
    std::copy(o_.spec_cost, o_.spec_cost + 3, c.spec_cost);
    c.spec_gate = o_.spec_gate;
    std::copy(o_.spec_row_ms, o_.spec_row_ms + model::ops::kDrafts + 1, c.spec_row_ms);
    c.spec_tok = f.spec_tok, c.spec_ms = f.spec_ms;  // the drafts' rate goes on from the last run
    if (sched_pd_enabled() && c.spec && !turns && ss0_.valid && ss0_.req_id == h.req_id &&
        ss0_.session_id == h.session_id && ss0_.slot == S->slot && ss0_.pos0 == pos && ss0_.rows >= 1 &&
        ss0_.rows <= model::kDecodeRows && ss0_.rows <= c.max_new && ss0_.tok[0] == c.tokens[0]) {
      c.flags |= kDecVerifyFirst;
      c.rows = ss0_.rows;
      std::copy(ss0_.tok, ss0_.tok + ss0_.rows, c.tokens);
    }
    const double t_dec = now_s();
    if (web_)
      web_->on_slot_decode_start(S->slot, h.req_id, pos, (int32_t)f.out.size(), max_new,
                                 f.t_first > 0 ? f.t_first - f.t_start : -1.0);
    issue(c);
    std::vector<int32_t> samples;
    bool ctl = false, cancel = false, pause = false;
    const int eff_min_steps = std::max(1, min_steps);
    const DecodeEnd e = decode_loop(m_, c, wd_, [&](int, const model::SampleOut& o, int row) {
      samples.push_back(o.row[row].token);
      if (f.tu.dec1_ms < 0) f.tu.dec1_ms = 1e3 * (now_s() - t_dec);
      if (cancel) return;
      if (Io::cancelled(f.rq)) {
        if (!ctl || pause) m_.set_ctl(1);  // every rank stops after the step that reads it
        ctl = cancel = true;
        return;
      }
      tokens(f.rq, o, row);  // a paused request's last tokens too: the session holds them
      f.out.push_back(o.row[row].token);
      if (web_) web_->on_slot_decode_token(S->slot);
      maybe_reload_pd_policy();
      const int cur_min_steps =
          (sched_pd_enabled() && pd_.mode != kPdAuto) ? std::max(1, pd_.min_steps) : eff_min_steps;
      if (!ctl && (int)g_t_wait.size() >= cur_min_steps && (!ready_.empty() || io_.submit_waiting()) && admissible()) {
        m_.set_ctl(sched_pd_enabled() && c.spec ? kCtlPause : 1u);
        ctl = pause = true;
      }
    });
    if (ctl) m_.set_ctl(0);
    f.dec_s += now_s() - t_dec;
    f.decoded += e.sampled;
    f.spec_tok = e.spec_tok, f.spec_ms = e.spec_ms;
    add(f.de, e);
    ++f.slices;
    S->w = std::max(S->w, e.written);
    if (e.fed > 0) {  // the history: the token it started from, and the samples fed after it
      S->hist.push_back(c.tokens[0]);
      S->hist.insert(S->hist.end(), samples.begin(), samples.begin() + std::max(0, e.fed - 1));
    }
    const uint32_t ret_why = cancel || (e.why == kEndCancel && !pause) ? fe::kCancelled
                             : e.why == kEndStop || stop_id(f, f.out.back()) ? fe::kStop
                             : e.why == kEndContext                          ? fe::kContext
                             : (int)f.out.size() >= max_new                  ? fe::kLength
                             : (pause || e.why == kEndPause)                 ? kPaused
                                                                             : kTurn;
    if (web_)
      web_->on_slot_decode_slice_end(S->slot, (int32_t)S->hist.size(), (int32_t)f.out.size(),
                                     f.de.vsteps, f.de.verified, f.de.accepted,
                                     ret_why == kPaused || ret_why == kTurn);
    return ret_why;
  }

  // Short tails fit in the last chunk when the device supports it.
  static int mixed_rows(int left, int cap) {
    const int step = std::min(cap, 8192);
    return left <= std::min(cap, step + 512) ? left : step;
  }

  bool resident_decode(const Flight& f, int pf_slot) {
    if (f.out.empty() || f.t_done > 0 || Io::cancelled(f.rq)) return false;
    const auto* session = find(f.rq.h.session_id);
    if (!session || session->slot < 0 || session->slot == pf_slot) return false;
    return slot_[session->slot] == f.rq.h.session_id && fits(session->slot, need_clamped(f.rq));
  }

  bool has_resident_decode(int pf_slot) {
    for (const auto& f : rot_) if (resident_decode(f, pf_slot)) return true;
    return false;
  }

  bool lend_decode(int pf_slot) {
    std::vector<Flight> batch;
    std::vector<size_t> idx;
    const double start = now_s();
    for (size_t i = 0; i < rot_.size(); ++i) {
      auto& f = rot_[i];
      if (!resident_decode(f, pf_slot)) continue;
      f.paused_s += start - f.t_paused;
      idx.push_back(i);
      batch.push_back(std::move(f));
    }
    if (batch.empty()) return false;
    std::vector<uint32_t> why(batch.size());
    decode_batch(batch, false, why, 1, 2);
    // No slot allocation or recursive admission. Restore the FIFO positions
    // before finish() can release a session and make a held turn ready.
    const double end = now_s();
    for (size_t k = batch.size(); k-- > 0;) {
      if (why[k] == kPaused || why[k] == kTurn) {
        batch[k].t_paused = end;
        rot_[idx[k]] = std::move(batch[k]);
      } else {
        rot_.erase(rot_.begin() + (std::ptrdiff_t)idx[k]);
      }
    }
    for (size_t k = 0; k < batch.size(); ++k)
      if (why[k] != kPaused && why[k] != kTurn) finish(batch[k], why[k]);
    return true;
  }

  // The flights' run together, each in its own slot: a row of each per step (batch_loop), or with drafts
  // (spec_batch_loop, B3) when the server has them and the batch is small enough for a draft each; with
  // drafts the last one left pauses, to go on alone. Each one's end (fe::k*), or kPaused / kTurn, in why.
  void decode_batch(std::vector<Flight>& fl, bool turns, std::vector<uint32_t>& why,
                    int min_steps = 1, int yield_steps = 0) {
    const int n = (int)fl.size();
    const bool drafts = o_.spec && m_.spec() && n <= m_.spec_batch_rows() / 2 && n <= m_.spec_batch_entries();
    std::vector<BatchEntry> e(n);
    std::vector<Session*> S(n);
    std::vector<char> was_piggy(n, 0);
    for (int k = 0; k < n; ++k) {
      Flight& f = fl[k];
      S[k] = find(f.rq.h.session_id);
      BatchEntry& x = e[k];
      if (f.out.empty()) {
        if (!drafts) die("serve: piggybacked prefill req %llu without spec_batch", (unsigned long long)f.rq.h.req_id);
        was_piggy[k] = 1;
        const int cur_pf = (int)S[k]->hist.size();
        const int n_prompt = (int)f.rq.prompt.size();
        x.slot = S[k]->slot, x.handle = S[k]->h;
        x.pos0 = cur_pf, x.pf_end = n_prompt;
        x.token = f.rq.prompt[std::min(cur_pf, std::max(0, n_prompt - 1))];
        x.pe_snap = f.pe_snap_want;
        const int max_new = (int)f.rq.h.max_new_tokens;
        x.max_new = turns ? std::min(max_new, o_.slice) : max_new;
      } else {
        const int pos = (int)(f.rq.prompt.size() + f.out.size()) - 1;
        rejoin(*S[k], pos, f.rq.h.req_id);
        x.slot = S[k]->slot, x.handle = S[k]->h, x.pos0 = pos, x.token = f.out.back();
        const int left = (int)f.rq.h.max_new_tokens - (int)f.out.size();
        x.max_new = turns ? std::min(left, o_.slice) : left;  // a turn while others wait for a slot
        if (drafts && sched_pd_enabled() && f.hot_rows > 1 && f.hot_slot == x.slot &&
            slot_epoch_[x.slot] == f.hot_epoch && f.hot_pos0 == pos && f.hot_tok[0] == x.token) {
          x.init_rows = std::min<int>(f.hot_rows, model::ops::kPfChunkTok);
          std::copy(f.hot_tok, f.hot_tok + x.init_rows, x.init_tok);
        }
        f.hot_rows = 0;
      }
      x.limit = m_.slot_ctx(S[k]->slot), x.snap_every = o_.snap_every;
      x.n_stop = (int)f.rq.stop.size();
      std::copy(f.rq.stop.begin(), f.rq.stop.end(), x.stop);
      x.sp = f.sp;
      x.spec_tok = f.spec_tok, x.spec_ms = f.spec_ms;  // the drafts' rate goes on from the last run
    }
    Cmd c{};
    c.op = drafts ? kCmdSpecBatch : kCmdBatch;
    c.n = n;
    c.slot = e[0].slot;
    c.flags = (o_.spec && n > 1) ? kBatchSolo : 0;
    if (drafts) {
      c.spec = 1;
      c.spec_drafts = o_.spec_drafts;
      c.spec_thresh = o_.spec_thresh;
      std::copy(o_.spec_cost, o_.spec_cost + 3, c.spec_cost);
      c.spec_gate = o_.spec_gate;
      std::copy(o_.spec_row_ms, o_.spec_row_ms + model::ops::kDrafts + 1, c.spec_row_ms);
    }
    const double t_dec = now_s();
    std::vector<double> t_dec_k(n, t_dec);
    if (web_) {
      for (int k = 0; k < n; ++k) {
        if (!was_piggy[k])
          web_->on_slot_decode_start(S[k]->slot, fl[k].rq.h.req_id, e[k].pos0, (int32_t)fl[k].out.size(),
                                     (int32_t)fl[k].rq.h.max_new_tokens,
                                     fl[k].t_first > 0 ? fl[k].t_first - fl[k].t_start : -1.0);
      }
    }
    issue(c);
    for (int k = 0; k < n; ++k) bump_slot(e[k].slot);
    bcast_payload(ring_, e.data(), e.size() * sizeof(BatchEntry), 0);
    uint32_t ctl = 0;
    std::vector<std::vector<int32_t>> samples(n);
    std::vector<char> cancel(n, 0);
    // DSGB10_END_EARLY: the requests of this run whose DONE went out already (ended or cancelled). Their sessions stay
    // in flight until the run returns, so a request that arrives pauses the run for them as it does for a free slot.
    const bool early = end_early();
    struct EarlyEm {
      bool active = false;
      int row0 = 0;
      int count = 0;
      int rem = 0;
    };
    std::vector<EarlyEm> early_em(n);
    int gone = 0;
    const int eff_min_steps = std::max(1, min_steps);
    auto check_pause = [&](bool ends, int steps_now) {
      if ((ctl & kCtlPause) != 0) return;
      // The unfinished prefill is not in ready_. Stop via the regular
      // cross-rank pause protocol, retaining queued verified tokens.
      if (yield_steps > 0 && steps_now >= yield_steps) {
        m_.set_ctl(ctl |= kCtlPause);
        return;
      }
      if (!ready_.empty() || io_.submit_waiting() || !wait_.empty()) {
        maybe_reload_pd_policy();
        int dyn_min = eff_min_steps;
        if (sched_pd_enabled()) {
          if (pd_.mode == kPdAuto) {
            dyn_min = (!ready_.empty() && !front_is_agent_turn()) ? 2 : 1;
          } else {
            dyn_min = std::max(1, pd_.min_steps);
          }
        }
        if (steps_now < dyn_min) return;
        if (ends || gone > 0 || admissible()) m_.set_ctl(ctl |= kCtlPause);
      }
    };
    const OnBatchEarly on_early = [&](uint64_t, int k, const model::SampleOut& o, int row0, int count) -> bool {
      if (!drafts || cancel[k] || early_em[k].active) return false;
      Flight& f = fl[k];
      if (f.t_done > 0 || Io::cancelled(f.rq) || (f.rq.h.flags & fe::kFlagLogprobs)) return false;
      if (!sched_pd_enabled() && ((ctl & kCtlPause) != 0 || io_.submit_waiting() || !wait_.empty())) return false;
      if ((int)f.out.size() + count >= (int)f.rq.h.max_new_tokens) return false;
      if (count < 1 || count > model::kMaxRows) return false;
      int32_t tmp[model::kMaxRows];
      for (int j = 0; j < count; ++j) {
        const int32_t t = o.row[row0 + j].token;
        if (stop_id(f, t)) return false;
        tmp[j] = t;
      }
      tokens_burst(f.rq, tmp, count);
      if (f.tu.dec1_ms < 0) f.tu.dec1_ms = 1e3 * (now_s() - t_dec);
      early_em[k] = {true, row0, count, count};
      if (sched_pd_enabled()) check_pause(false, (int)g_t_wait.size() + 1);
      return true;
    };
    auto end_now = [&](Flight& f, uint32_t reason) {
      done(f.rq, reason, (uint32_t)f.q, (uint32_t)f.out.size(), f.t_start, f.t_first);
      f.t_done = now_s(), f.why_done = reason;
      ++gone;
    };
    const OnBatch cb = [&](int k, const model::SampleOut& o, int row) {
      Flight& f = fl[k];
      samples[k].push_back(o.row[row].token);
      if (f.tu.dec1_ms < 0) f.tu.dec1_ms = 1e3 * (now_s() - t_dec);
      const bool was_early = early_em[k].active && row >= early_em[k].row0 && row < early_em[k].row0 + early_em[k].count;
      if (was_early) {
        f.out.push_back(o.row[row].token);
        if (web_) web_->on_slot_decode_token(e[k].slot);
        if (--early_em[k].rem <= 0) early_em[k].active = false;
        if (sched_pd_enabled()) check_pause(false, (int)g_t_wait.size());
        return;
      }
      if (cancel[k]) return;
      if (Io::cancelled(f.rq)) {  // its slot's bit: it ends after the step that reads it
        cancel[k] = 1;
        m_.set_ctl(ctl |= 1u << e[k].slot);
        if (early && f.t_done <= 0) end_now(f, fe::kCancelled);  // its tokens stop here; the run's end says cancelled too
        check_pause(true, (int)g_t_wait.size());
        return;
      }
      if (f.t_done > 0) return;  // never: an ended request has no further token
      const bool first_piggy_tok = was_piggy[k] && f.out.empty();
      if (first_piggy_tok) {
        const double tnow = now_s();
        if (f.t_first <= 0) f.t_first = tnow;
        t_dec_k[k] = tnow;
        f.tu.rows_ms = 1e3 * std::max(0.0, tnow - f.t_start) - f.tu.ops_ms;
        if (web_) {
          web_->on_slot_prefill_progress(e[k].slot, e[k].pf_end, e[k].pf_end, f.q, tnow - f.t_start);
          web_->on_slot_decode_start(e[k].slot, f.rq.h.req_id, e[k].pf_end, 1, (int32_t)f.rq.h.max_new_tokens,
                                     tnow - f.t_start);
        }
      }
      const int32_t t = o.row[row].token;
      tokens(f.rq, o, row);  // a paused request's last tokens too: the session holds them
      f.out.push_back(t);
      if (!first_piggy_tok && web_) web_->on_slot_decode_token(e[k].slot);
      // a new request pauses the batch when it can have a slot; one waiting for a slot does when this one
      // ends, which frees one (its session no longer in flight)
      const bool ends = stop_id(f, t) || (int)f.out.size() >= (int)f.rq.h.max_new_tokens;
      if (early && ends) end_now(f, stop_id(f, t) ? fe::kStop : fe::kLength);  // the reasons the run's end gives it
      check_pause(ends, (int)g_t_wait.size());
    };
    std::vector<BatchEnd> end(n);
    std::vector<DecodeEnd> dend;
    SpecBatchStats st;
    if (drafts) {
      dend = spec_batch_loop(m_, c, e, wd_, cb, &st, nullptr, 0,
                             model::verified_publish() == 2 ? on_early : OnBatchEarly());
      for (int k = 0; k < n; ++k) end[k].sampled = dend[k].sampled, end[k].fed = dend[k].fed, end[k].why = dend[k].why;
    } else {
      end = batch_loop(m_, c, e, wd_, cb);
    }
    if (ctl) m_.set_ctl(0);
    const double t_end_batch = now_s();
    const double dt = t_end_batch - t_dec;
    std::string ends;
    for (int k = 0; k < n; ++k) {
      Flight& f = fl[k];
      const BatchEnd& x = end[k];
      if (was_piggy[k]) {
        if (!f.out.empty()) {
          f.dec_s += std::max(0.0, t_end_batch - t_dec_k[k]);
          const int dec_toks = std::max(0, x.sampled - 1);
          f.decoded += dec_toks, f.batched += dec_toks;
        }
        if (drafts && dend[k].pe_snapped) {
          S[k]->pe_snap = e[k].pe_snap;
          f.pe_snap_want = 0;
        }
      } else {
        f.dec_s += dt;
        f.decoded += x.sampled, f.batched += x.sampled;
      }
      ++f.slices;
      if (drafts) {
        f.spec_tok = dend[k].spec_tok, f.spec_ms = dend[k].spec_ms;
        add(f.de, dend[k]);
        S[k]->w = std::max(S[k]->w, dend[k].written);
        if (dend[k].why == kEndPause && dend[k].next_rows > 1 && S[k]->slot == e[k].slot) {
          f.hot_slot = e[k].slot;
          f.hot_epoch = slot_epoch_[e[k].slot];
          f.hot_pos0 = dend[k].next_pos0;
          f.hot_rows = std::min<int>(dend[k].next_rows, model::ops::kPfChunkTok);
          std::copy(dend[k].next_tok, dend[k].next_tok + f.hot_rows, f.hot_tok);
        }
      } else {
        S[k]->w = std::max(S[k]->w, e[k].pos0 + x.fed);
      }
      if (x.fed > 0) {
        if (was_piggy[k]) {
          const int pf_rem = std::max(0, e[k].pf_end - e[k].pos0);
          const int pf_fed = std::min(x.fed, pf_rem);
          if (pf_fed > 0)
            S[k]->hist.insert(S[k]->hist.end(), f.rq.prompt.begin() + e[k].pos0,
                              f.rq.prompt.begin() + e[k].pos0 + pf_fed);
          const int gen_fed = x.fed - pf_fed;
          if (gen_fed > 0)
            S[k]->hist.insert(S[k]->hist.end(), samples[k].begin(),
                              samples[k].begin() + std::min<int>(gen_fed, (int)samples[k].size()));
        } else {
          // the history: the token it started from, and the samples fed after it
          S[k]->hist.push_back(e[k].token);
          S[k]->hist.insert(S[k]->hist.end(), samples[k].begin(), samples[k].begin() + std::max(0, x.fed - 1));
        }
      }
      const int max_new = (int)f.rq.h.max_new_tokens;
      why[k] = cancel[k] || x.why == kEndCancel                                ? fe::kCancelled
               : x.why == kEndStop || (!f.out.empty() && stop_id(f, f.out.back())) ? fe::kStop
               : x.why == kEndContext                                          ? fe::kContext
               : (int)f.out.size() >= max_new                                  ? fe::kLength
               : x.why == kEndPause                                            ? kPaused
                                                                               : kTurn;
      if (f.t_done > 0 && why[k] != f.why_done) {  // never: its DONE went out with the reason the run's end gives
        std::printf("serve: req %llu: DONE went out early with reason %u, the run ended it with %u\n",
                    (unsigned long long)f.rq.h.req_id, f.why_done, why[k]);
        why[k] = f.why_done;
      }
      char b[64];
      std::snprintf(b, sizeof b, "%s%llu %d %s", k ? ", " : "", (unsigned long long)f.rq.h.req_id, x.sampled,
                    why[k] == kPaused ? "paused" : why[k] == kTurn ? "turn" : why[k] == fe::kStop ? "stop"
                    : why[k] == fe::kLength ? "length" : why[k] == fe::kCancelled ? "cancelled" : "context");
      ends += b;
      if (web_)
        web_->on_slot_decode_slice_end(S[k]->slot, (int32_t)S[k]->hist.size(), (int32_t)f.out.size(),
                                       f.de.vsteps, f.de.verified, f.de.accepted,
                                       why[k] == kPaused || why[k] == kTurn);
    }
    // the run for the log: its steps' median (g_t_wait: when each step's samples came); with drafts, the
    // tokens and rows per step, the drafts accepted of those verified, and the steps' GPU ms by rows
    std::vector<double> d;
    for (size_t i = 1; i < g_t_wait.size(); ++i) d.push_back(1e3 * (g_t_wait[i] - g_t_wait[i - 1]));
    std::sort(d.begin(), d.end());
    std::string dr;
    if (drafts) {
      int ver = 0, acc = 0;
      for (int k = 0; k < n; ++k) ver += dend[k].verified, acc += dend[k].accepted;
      char b[160];
      std::snprintf(b, sizeof b, "; drafts: %.2f tokens and %.2f rows per step, %d of %d drafts accepted; GPU ms by rows:",
                    st.steps ? (double)st.emitted / st.steps : 0.0, st.steps ? (double)st.rows / st.steps : 0.0, acc, ver);
      dr = b;
      for (int r = 1; r <= model::kMaxRows; ++r)
        if (st.gpu_n[r]) {
          std::snprintf(b, sizeof b, " %d: %.2f (%d)", r, st.gpu_ms[r] / st.gpu_n[r], st.gpu_n[r]);
          dr += b;
        }
    }
    std::printf("serve: batch of %d: %zu steps in %.1f ms, %.2f ms a step (median); req, tokens, end: %s%s\n", n,
                g_t_wait.size(), 1e3 * dt, d.empty() ? 0.0 : d[d.size() / 2], ends.c_str(), dr.c_str());
  }

  // Paused requests that their client cancelled, or that the server's stop ends, end now, not at their
  // turn; so do requests waiting for a slot.
  void sweep() {
    for (auto it = wait_.begin(); it != wait_.end();) {
      if (!Io::cancelled(*it)) {
        ++it;
        continue;
      }
      done(*it, fe::kCancelled, 0, 0, now_s(), 0);
      Io::forget(*it);
      it = wait_.erase(it);
    }
    for (size_t i = 0; i < rot_.size();) {
      if (!Io::cancelled(rot_[i].rq)) {
        ++i;
        continue;
      }
      Flight f = std::move(rot_[i]);
      rot_.erase(rot_.begin() + (std::ptrdiff_t)i);
      f.paused_s += now_s() - f.t_paused;
      finish(f, fe::kCancelled);
    }
  }

  // DONE, then the session kept (its snapshots thinned) or freed, and the store held to its budget; the
  // requests held for the session go on.
  void finish(Flight& f, uint32_t why) {
    const fe::SubmitHeader& h = f.rq.h;
    if (f.t_done <= 0) done(f.rq, why, (uint32_t)f.q, (uint32_t)f.out.size(), f.t_start, f.t_first);
    Io::forget(f.rq);
    const double t_end = f.t_done > 0 ? f.t_done : now_s();  // DSGB10_END_EARLY: its DONE went out inside its run
    flying_.erase(h.session_id);
    const bool released = later_.erase(h.session_id) > 0;  // the front-end let it go meanwhile
    forget_evicted();
    Session* S = (h.flags & fe::kFlagKeep) && !released ? find(h.session_id) : nullptr;
    if (S) thin(*S);
    const model::Model::StateInfo si = S ? m_.state_info(S->h) : model::Model::StateInfo{};
    const DecodeEnd* de = &f.de;
    if (de->vsteps) {
      char h67[128] = "";  // blk7 + PLD: extra bins only when present
      int pld_sum = 0;
      for (int r = 8; r < model::kDecodeRows; ++r) pld_sum += de->rows_hist[r];
      if (pld_sum > 0)
        std::snprintf(h67, sizeof h67, " 6..7: %d %d; 8..15: %d %d %d %d %d %d %d %d;",
                      de->rows_hist[6], de->rows_hist[7], de->rows_hist[8], de->rows_hist[9], de->rows_hist[10],
                      de->rows_hist[11], de->rows_hist[12], de->rows_hist[13], de->rows_hist[14], de->rows_hist[15]);
      else if (dspark::draft_rows() > dspark::kDraftModel || dspark::draft_rows_batch() > dspark::kDraftModel)
        std::snprintf(h67, sizeof h67, " 6..7: %d %d;", de->rows_hist[6], de->rows_hist[7]);
      std::printf("serve: req %llu drafts: %d verify steps, %.2f drafts verified and %.2f accepted per step, "
                  "steps verifying 0..5: %d %d %d %d %d %d;%s gate %.3f (%.3f-%.3f); GPU ms by rows:",
                  (unsigned long long)h.req_id, de->vsteps, (double)de->verified / de->vsteps,
                  (double)de->accepted / de->vsteps, de->rows_hist[0], de->rows_hist[1], de->rows_hist[2],
                  de->rows_hist[3], de->rows_hist[4], de->rows_hist[5], h67,
                  de->gate_sum / std::max(1, de->gate_n),
                  de->gate_min, de->gate_max);
      for (int r = 1; r <= model::kDecodeRows; ++r)
        if (de->gpu_n[r]) std::printf(" %d: %.2f (%d)", r, de->gpu_ms[r] / de->gpu_n[r], de->gpu_n[r]);
      std::printf("\n");
    }
    // the decode's time: from the first token to the end, less the time paused and resuming
    const double t_dec = f.t_first > 0 ? std::max(0.0, t_end - f.t_first - f.paused_s - f.resume_s) : 0;
    char sl[224] = "";  // (a request waits a moment in the turns between its first token and its decode)
    if (f.slices > 1 || f.paused_s >= 0.005 || f.batched)
      std::snprintf(sl, sizeof sl, "; %d slices, paused %.2f s, resumes %.1f ms, %d tokens in batches", f.slices,
                    f.paused_s, 1e3 * f.resume_s, f.batched);
    if (f.t_done > 0) {
      const size_t at = std::strlen(sl);
      std::snprintf(sl + at, sizeof sl - at, "; done sent %.1f ms before its run returned", 1e3 * (now_s() - f.t_done));
    }
    const char* fin_str = why == fe::kStop ? "stop" : why == fe::kLength ? "length"
                          : why == fe::kCancelled ? "cancelled" : "context";
    std::printf("serve: req %llu session %016llx: prompt %u, reused %d (%s), prefill %.1f ms (%.0f tok/s), %zu tokens "
                "in %.1f ms (%.1f tok/s), %s; store %.1f MiB; session %d positions, %.1f MiB, %zu window snapshots%s\n",
                (unsigned long long)h.req_id, (unsigned long long)h.session_id, h.n_prompt, f.q, kHow[f.pl.how],
                1e3 * (f.t_first > 0 ? f.t_first - f.t_start : 0.0),
                (h.n_prompt - f.q) / std::max(1e-9, f.t_first - f.t_start), f.out.size(), 1e3 * t_dec,
                f.decoded / std::max(1e-9, t_dec), fin_str,
                m_.state_bytes() / 1048576.0, S ? (int)S->hist.size() : 0, si.bytes / 1048576.0, si.snaps.size(), sl);
    const Turn& u = f.tu;
    std::printf("serve: req %llu turn: state ops %.1f ms (GPU %.1f), %d chunks: layers 0-19 %.1f ms, replay %.1f ms, "
                "head %.1f ms, draft windows %.1f ms, rows %.1f ms; first token to decode %.1f ms, first decode step "
                "%.1f ms\n",
                (unsigned long long)h.req_id, u.ops_ms, u.ops_gpu_ms, u.chunks, u.pf[0], u.pf[1], u.pf[2], u.pf[3],
                u.rows_ms, u.tail_ms, u.dec1_ms);
    if (web_) {
      int fin_slot = S ? S->slot : -1;
      if (fin_slot < 0) {
        for (int idx = 0; idx < (int)slot_.size(); ++idx) {
          if (slot_[idx] == h.session_id) { fin_slot = idx; break; }
        }
      }
      if (fin_slot >= 0) web_->on_slot_idle(fin_slot, S ? (int32_t)S->hist.size() : 0);
      dswebui::CompletedRequestInfo ci;
      ci.req_id = h.req_id;
      ci.session_id = h.session_id;
      ci.id_str = "req-" + std::to_string((unsigned long long)h.req_id);
      ci.slot = fin_slot >= 0 ? fin_slot : 0;
      ci.prompt_tokens = (int32_t)h.n_prompt;
      ci.reused_tokens = f.q;
      ci.output_tokens = (int32_t)f.out.size();
      ci.decoded_tokens = f.decoded > 0 ? f.decoded : (int32_t)f.out.size();
      ci.prompt_ms = 1e3 * (f.t_first > 0 ? std::max(0.0, f.t_first - f.t_start) : 0.0);
      ci.decode_ms = 1e3 * t_dec;
      ci.duration_s = std::max(0.0, t_end - f.t_start);
      ci.ttft_s = f.t_first > 0 ? std::max(0.0, f.t_first - f.t_start) : ci.duration_s;
      ci.verify_steps = de->vsteps;
      ci.drafts_verified = de->verified;
      ci.drafts_accepted = de->accepted;
      ci.finish_reason = fin_str;
      web_->on_request_complete(ci);

      char lbuf[256];
      const double dec_rate = (t_dec > 1e-6 && f.decoded > 0) ? (f.decoded / t_dec) : 0.0;
      std::snprintf(lbuf, sizeof lbuf, "req %llu prompt=%u reused=%d pf=%.0fms out=%zu dec=%.1f tok/s (%s)",
                    (unsigned long long)h.req_id, h.n_prompt, f.q, ci.prompt_ms, f.out.size(),
                    dec_rate, fin_str);
      web_->log("eng", "info", lbuf, false);
    }
    if (!S) release(h.session_id);
    for (auto it = held_.begin(); it != held_.end();)  // the session's held requests go on, in order
      if (it->h.session_id == h.session_id) ready_.push_back(std::move(*it)), it = held_.erase(it);
      else ++it;
    evict(h.session_id);
    if (web_) {
      dswebui::StoreStats st{};
      st.ram_used_bytes = m_.state_bytes();
      st.ram_cap_bytes = m_.state_capacity();
      st.disk_used_bytes = m_.state_disk_bytes();
      st.disk_cap_bytes = m_.state_disk_capacity();
      st.sessions_cached = (int32_t)sess_.size();
      web_->on_store_update(st);
      const double tnow = now_s();
      std::vector<dswebui::QueuePreviewItem> qv;
      for (const Request& x : ready_) {
        if (qv.size() >= dswebui::kMaxQueueItems) break;
        qv.push_back({x.h.req_id, "openai", "/v1/chat/completions", (int32_t)x.prompt.size(), std::max(0.0, tnow - x.t_recv)});
      }
      for (const Request& x : wait_) {
        if (qv.size() >= dswebui::kMaxQueueItems) break;
        qv.push_back({x.h.req_id, "openai", "/v1/chat/completions", (int32_t)x.prompt.size(), std::max(0.0, tnow - x.t_recv)});
      }
      web_->on_queue_update((int32_t)(ready_.size() + wait_.size() + held_.size()), qv);
    }
  }

  Session* find(uint64_t id) {
    const auto it = sess_.find(id);
    return it == sess_.end() ? nullptr : &it->second;
  }

  model::Model& m_;
  comm::Ring& ring_;
  Watchdog& wd_;
  const ServeOptions& o_;
  Io& io_;
  const size_t budget_;  // the store's bytes kept between requests (the rest: room for the next one)
  dswebui::TelemetryHub* web_ = nullptr;
  std::map<uint64_t, Session> sess_;
  std::vector<uint64_t> slot_;  // the session whose working state each slot holds (0: none)
  std::vector<uint64_t> slot_epoch_;  // monotonic mutation counter per slot (guards hot draft continuation)
  std::deque<Flight> rot_;      // requests between their first token and their end, in turn
  std::deque<Request> held_, ready_, wait_;  // submits for a session in flight; those let go when it ended;
                                             // those waiting for a slot
  std::set<uint64_t> flying_, later_;  // the sessions in flight; RELEASEs of them, applied at their end
  int next_h_ = 1;
  uint64_t clock_ = 0;
  std::mt19937_64 rng_{std::random_device{}()};
  struct Ss0Prime {
    bool valid = false;
    uint64_t req_id = 0;
    uint64_t session_id = 0;
    int slot = -1;
    int pos0 = 0;
    int rows = 0;
    int32_t tok[model::kMaxRows] = {};
  } ss0_;
  PdPolicy pd_;
  std::string pd_policy_path_;
  double pd_last_check_s_ = 0.0;
  std::filesystem::file_time_type pd_mtime_{};
  uintmax_t pd_fsize_ = 0;
  bool pd_has_mtime_ = false;
};

}  // namespace

int serve(model::Model& m, comm::Ring& ring, Watchdog& wd, const ServeOptions& o) {
  if (o.prefill_rows / o.snap_every > kMaxSnaps) die("serve: more than %d snapshots per prefill chunk", kMaxSnaps);
  signal(SIGPIPE, SIG_IGN);
  signal(SIGINT, on_signal);
  signal(SIGTERM, on_signal);
  fe::HelloEngine hi{};
  hi.version = fe::kVersion;
  hi.max_context = (uint32_t)o.max_ctx;
  hi.vocab_size = model::kVocab;
  hi.eos_id = 1;
  // between requests the store keeps at most its pool less room for one long request (a 64k-position
  // one holds ~0.25 GiB); a request that needs more evicts in the store (model.h state_reserve)
  const size_t cap = std::min(o.budget, m.state_capacity()), room = std::max<size_t>(256ull << 20, cap / 16);
  const size_t budget = cap > room ? cap - room : 0;
  hi.max_sessions = (uint32_t)std::max<size_t>(1, budget / (64ull << 20));
  hi.name_len = (uint32_t)o.name.size();
  Io io(o.socket, Frame(fe::kHelloEngine).add(&hi).add(o.name.data(), o.name.size()).take(), o.glp);
  std::printf("serve: listening on %s (context %d, session store %.2f GiB, kept between requests %.2f GiB)\n",
              o.socket.c_str(), o.max_ctx, m.state_capacity() / 1073741824.0, budget / 1073741824.0);
  end_early();        // its line in the start log
  sched_pd_enabled(); // its line in the start log
  std::unique_ptr<dswebui::TelemetryHub> web_hub;
  std::unique_ptr<dswebui::WebUiServer> web_srv;
  if (o.web_port > 0 && o.web_port <= 65535) {
    dswebui::ClusterInfo ci;
    ci.model_name = o.name;
    ci.max_slots = m.slots();
    ci.max_context = o.max_ctx;
    ci.enable_spec = o.spec && m.spec();
    ci.enable_ced = o.ced;
    dswebui::WebUiConfig wcfg;
    wcfg.host = o.web_addr.empty() ? "127.0.0.1" : o.web_addr;
    wcfg.port = o.web_port;
    wcfg.web_dir = o.web_dir;
    wcfg.upstream_url = o.web_upstream;
    wcfg.pd_policy_file = resolve_pd_policy_path();
    std::string kerr;
    if (!o.web_key_file.empty() && !dswebui::load_key_file(o.web_key_file, wcfg.api_key, kerr, true)) {
      std::printf("serve: webui key file error (%s); starting webui disabled\n", kerr.c_str());
    } else {
      if (!o.web_upstream_key_file.empty()) {
        std::string uerr;
        if (!dswebui::load_key_file(o.web_upstream_key_file, wcfg.upstream_api_key, uerr, false)) {
          std::printf("serve: webui upstream key warning: %s\n", uerr.c_str());
        }
      }
      ci.api_key_enabled = !wcfg.api_key.empty();
      web_hub = std::make_unique<dswebui::TelemetryHub>(ci);
      for (int idx = 0; idx < m.slots(); ++idx) web_hub->set_slot_capacity(idx, m.slot_ctx(idx));
      // Background probe calls only thread-safe cudaMemGetInfo; store bytes come from main thread via on_store_update().
      web_hub->set_gpu_probe([]() {
        dswebui::GpuMemSample gs;
        size_t df = 0, dt = 0;
        if (cudaMemGetInfo(&df, &dt) == cudaSuccess && dt >= df) {
          gs.mem_total = dt;
          gs.mem_used = dt - df;
        }
        return gs;
      });
      web_srv = std::make_unique<dswebui::WebUiServer>(*web_hub, wcfg);
      if (web_srv->start_async() <= 0) {
        std::printf("serve: webui failed to bind %s:%d (continuing inference without webui)\n",
                    wcfg.host.c_str(), wcfg.port);
        web_srv.reset();
        web_hub.reset();
      }
    }
  }
  Server s(m, ring, wd, o, io, budget, web_hub.get());
  s.load_kept();
  s.loop();
  if (web_srv) web_srv->stop();
  if (g_prof) CUDA_CHECK(cudaProfilerStop());
  std::printf("serve: stopped\n");
  return 0;
}

}  // namespace srv
