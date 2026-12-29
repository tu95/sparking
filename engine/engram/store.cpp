// The Engram row store: one worker thread per store owns an io_uring, a hot-row cache and the
// bookkeeping of reads in flight. The control thread hands it Requests through a ring; the worker
// resolves each owned cell from the cache, by joining a read already in flight, or by a new
// O_DIRECT read of the smallest 512-byte-aligned window around the record.
#include <fcntl.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "common/check.h"
#include "engram/cache.h"
#include "engram/engram.h"
#include "engram/uring.h"
#include "weights/safetensors.h"

namespace engram {

namespace {

constexpr uint32_t kNone = kNoSlot;
constexpr unsigned kWin = 1024;  // the largest aligned window around a record of <= 264 bytes
constexpr uint64_t kShardMagic = 0x31344E4531565344ull;
constexpr uint64_t kDiscard = uint64_t(1) << 63;  // user_data of reads whose data is not wanted:
constexpr uint64_t kKeepAlive = kDiscard | 1;       //   keeping the SSD awake
constexpr uint64_t kPad = kDiscard | 2;             //   rounding a batch up to read_batch

inline uint64_t key_of(int layer, uint32_t row) { return (uint64_t(layer) << 32) | row; }
inline uint64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

size_t read_mem_available_bytes() {
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char line[256];
  size_t avail = 0;
  while (std::fgets(line, sizeof(line), f)) {
    unsigned long long kb = 0;
    if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
      avail = (size_t)kb * 1024ull;
      break;
    }
  }
  std::fclose(f);
  return avail;
}

// The hot-row cache: Zipfian 2-queue S3-FIFO (Small 10% + Main 90% + Ghost + top-5% hot-RAM pinning)
// by default, or legacy CLOCK when DSGB10_ENGRAM_S3FIFO=0.
struct RowCache {
  bool use_s3 = true;
  S3FifoIndex s3;
  ClockIndex clk;
  uint8_t* data = nullptr;
  size_t nslots = 0;

  void init(size_t bytes, bool s3_mode = true) {
    if (data) {
      munmap(data, nslots * kRowBytes);
      data = nullptr;
      nslots = 0;
    }
    use_s3 = s3_mode;
    const size_t slots = bytes / kRowBytes;
    if (!slots) return;
    nslots = slots;
    data = static_cast<uint8_t*>(big_alloc(slots * kRowBytes));
    if (use_s3) s3.init(slots);
    else clk.init(slots);
  }
  ~RowCache() {
    if (data) munmap(data, nslots * kRowBytes);
  }
  void clear() {
    if (use_s3) s3.clear();
    else clk.clear();
    if (data && nslots > 0) madvise(data, nslots * kRowBytes, MADV_DONTNEED);
  }
  const uint8_t* find(uint64_t key) {
    const uint32_t s = use_s3 ? s3.find(key) : clk.find(key);
    return s == kNoSlot ? nullptr : data + size_t(s) * kRowBytes;
  }
  // Returns true if a row was evicted.
  bool insert(uint64_t key, const uint8_t* rec) {
    bool evicted = false;
    const uint32_t s = use_s3 ? s3.insert(key, &evicted) : clk.insert(key, &evicted);
    if (s != kNoSlot) std::memcpy(data + size_t(s) * kRowBytes, rec, kRowBytes);
    return evicted;
  }
  size_t slots() const { return nslots; }
  uint64_t promotions() const { return use_s3 ? s3.promotions() : 0; }
  uint64_t ghost_hits() const { return use_s3 ? s3.ghost_hits() : 0; }
  uint64_t pinned_slots() const { return use_s3 ? s3.pinned_count() : 0; }
};

}  // namespace

struct Store::Impl {
  StoreConfig cfg;
  Split sp;
  int64_t table_rows[kLayers];

  // where a layer's rows are read from
  struct Src {
    int file = -1, sfile = -1;  // registered file indices (sfile: the scale's file, Checkpoint only)
    uint64_t base = 0, sbase = 0;
    uint64_t lo = 0, hi = 0;  // rows this source holds
  } src[kLayers];
  std::vector<int> fds;
  bool two_part = false;

  std::unique_ptr<Uring> ring;
  int qd = 0;
  bool stream_scan = true;
  uint8_t* bounce = nullptr;  // qd slots x 2 parts x kWin, then one kWin for keep-alive reads
  size_t bounce_bytes = 0;
  uint64_t last_io = 0;       // when the last read was issued
  bool ka_inflight = false;
  uint32_t unseen = 0;        // reads submitted whose completions have not been reaped
  uint64_t ka_rnd = 0x9E3779B97F4A7C15ull;

  struct Slot {
    uint32_t miss = kNone;
    uint8_t parts_left = 0;
    uint16_t rec_off[2] = {0, 0};
    uint16_t need[2] = {0, 0};  // bytes the read must return (a window may run past the end of the file)
  };
  std::vector<Slot> slots;
  std::vector<uint32_t> free_slots;

  struct Miss {
    uint64_t key = kNoKey;
    uint32_t waiters = kNone;  // head of the waiter list
    uint32_t next = kNone;     // pending FIFO link (pend or pf_pend)
    uint32_t prev = kNone;     // doubly-linked back pointer while in pf_pend (O(1) demand promotion)
    uint8_t in_pf_pend = 0;    // 1 while queued in pf_pend (not yet issued)
    uint8_t is_demand = 0;     // 1 once owned or joined by a demand request
  };
  std::vector<Miss> misses;
  std::vector<uint32_t> free_misses;
  uint32_t pend_head = kNone, pend_tail = kNone;
  uint32_t pf_pend_head = kNone, pf_pend_tail = kNone;
  uint32_t pf_pend_cnt = 0, pf_promoted = 0;
  SlotTable inflight;  // key -> miss
  uint32_t n_inflight_reads = 0;
  uint32_t n_demand_inflight = 0;
  uint32_t pend_cnt = 0;

  // Wave 6 Phase N4e-A/N4f: lock-free N-helper io_uring prefill readers (DSGB10_ENGRAM_IO_WORKERS, default 4).
  // Worker 0 remains sole owner of cache/inflight/misses/waiters; c=1 decode keeps all helpers asleep.
  static constexpr int kMaxHelpers = 3;
  static constexpr uint32_t kHelperQ = 4096;
  struct HelperSub {
    uint32_t hslot;
    int file[2];
    uint64_t off[2];
    unsigned len[2];
    uint8_t nparts;
    uint16_t need[2];
  };
  struct Helper {
    std::unique_ptr<Uring> ring;
    uint8_t* bounce = nullptr;
    size_t bounce_bytes = 0;
    std::vector<Slot> hslots;
    std::vector<uint32_t> free_hslots;
    std::vector<HelperSub> sub_q;
    std::atomic<uint32_t> sub_tail{0}, sub_head{0};
    std::vector<uint32_t> done_q;
    std::atomic<uint32_t> done_tail{0}, done_head{0};
    std::atomic<uint32_t> futex{0};
    std::atomic<bool> sleeping{false};
    std::thread thread;
  };
  int io_workers = 1;
  int n_helpers = 0;
  int h_rr = 0;
  std::unique_ptr<Helper> helpers[kMaxHelpers];

  void push_pend(uint32_t mi) {
    Miss& m = misses[mi];
    m.next = kNone;
    m.prev = kNone;
    if (pend_tail == kNone) pend_head = mi;
    else misses[pend_tail].next = mi;
    pend_tail = mi;
    ++pend_cnt;
  }
  void unlink_pf_pend(uint32_t mi) {
    Miss& m = misses[mi];
    const uint32_t pr = m.prev, nx = m.next;
    if (pr != kNone) misses[pr].next = nx;
    else pf_pend_head = nx;
    if (nx != kNone) misses[nx].prev = pr;
    else pf_pend_tail = pr;
    m.prev = m.next = kNone;
    m.in_pf_pend = 0;
    --pf_pend_cnt;
  }

  // Lock-free SPSC lookahead prefetch ring of (layer << 32) | row keys (control thread -> worker).
  static constexpr uint32_t kPfQ = 65536;
  std::vector<uint64_t> pf_q;
  std::atomic<uint32_t> pf_tail{0}, pf_head{0};

  struct Waiter {
    uint8_t* dest;
    uint32_t req;
    uint32_t next;
  };
  std::vector<Waiter> waiters;
  std::vector<uint32_t> free_waiters;

  RowCache cache;

  // requests: a single-producer ring; the worker scans them in order and they complete in any order
  static constexpr uint32_t kQ = 256;
  struct Active {
    Request r;
    int p = 0, c = 0;
    uint32_t k = 0, pending = 0;
    bool scanned = false, complete = false;
  };
  Active q[kQ];
  std::atomic<uint32_t> q_tail{0}, q_head{0};
  uint32_t q_scan = 0;  // worker: next request to scan

  std::atomic<uint32_t> futex_word{0};
  std::atomic<bool> sleeping{false}, stop{false};
  std::atomic<int> clear_state{0};
  std::thread worker;

  std::atomic<uint64_t> st_requests{0}, st_lookups{0}, st_hits{0}, st_joined{0}, st_reads{0}, st_bytes{0},
      st_evictions{0}, st_pads{0}, st_pf_sub{0}, st_pf_hits{0}, st_pf_dedup{0}, st_pf_issued{0},
      st_s3_prom{0}, st_s3_ghost{0}, st_s3_pin{0};

  Impl(const StoreConfig& c, const HashMap& m) : cfg(c), sp(Split::of(m)) {
    for (int l = 0; l < kLayers; l++) table_rows[l] = m.num_embeddings[l];
    if (cfg.rank < -1 || cfg.rank >= kWorld) die("engram: bad rank %d", cfg.rank);
    open_sources(m);
    qd = cfg.queue_depth < 1 ? 1 : cfg.queue_depth;
    const char* e_ss = std::getenv("DSGB10_ENGRAM_STREAM_SCAN");
    stream_scan = !e_ss || !*e_ss || std::atoi(e_ss) != 0;
    ring = std::make_unique<Uring>(unsigned(2 * qd));
    ring->register_files(fds.data(), unsigned(fds.size()));
    bounce_bytes = (size_t(qd) * 2 + 1) * kWin;
    bounce = static_cast<uint8_t*>(big_alloc(bounce_bytes));
    std::memset(bounce, 0, bounce_bytes);
    iovec iov{bounce, bounce_bytes};
    ring->register_buffers(&iov, 1);
    slots.resize(qd);
    for (int i = qd - 1; i >= 0; i--) free_slots.push_back(uint32_t(i));
    const size_t max_miss = size_t(1) << 17, max_wait = size_t(1) << 19;
    misses.resize(max_miss);
    for (size_t i = max_miss; i-- > 0;) free_misses.push_back(uint32_t(i));
    inflight.init(max_miss * 2);
    waiters.resize(max_wait);
    for (size_t i = max_wait; i-- > 0;) free_waiters.push_back(uint32_t(i));
    pf_q.resize(kPfQ);
    const char* e_s3 = std::getenv("DSGB10_ENGRAM_S3FIFO");
    const bool use_s3 = !e_s3 || !*e_s3 || std::atoi(e_s3) != 0;
    HotCacheBudget hb{};
    if (cfg.cache_bytes) {
      size_t req = cfg.cache_bytes;
      if (const char* e = std::getenv("DSGB10_ENGRAM_HOT_MIB"); e && *e) {
        const long mib = std::atol(e);
        req = mib > 0 ? (size_t(mib) << 20) : 0;
      }
      size_t min_avail = size_t(6656) << 20;  // 6.5 GiB default floor (+0.00 MiB swap guarantee)
      if (const char* m = std::getenv("DSGB10_ENGRAM_MIN_AVAIL_MIB"); m && *m) {
        const long mib = std::atol(m);
        min_avail = mib > 0 ? (size_t(mib) << 20) : 0;
      }
      if (const char* k = std::getenv("DSGB10_KEEP_GIB"); k && *k) {
        const double gib = std::atof(k);
        if (gib > 0.0) {
          const size_t keep = (size_t)(gib * 1073741824.0);
          if (keep > min_avail) min_avail = keep;
        }
      }
      hb = clamp_engram_hot_cache_bytes(req, read_mem_available_bytes(), min_avail);
    }
    const size_t eff_bytes = hb.clamped_bytes;
    cache.init(eff_bytes, use_s3);
    const char* e_iw = std::getenv("DSGB10_ENGRAM_IO_WORKERS");
    io_workers = (e_iw && *e_iw) ? std::atoi(e_iw) : 4;
    if (io_workers < 1) io_workers = 1;
    if (io_workers > 1 + kMaxHelpers) io_workers = 1 + kMaxHelpers;
    n_helpers = io_workers - 1;
    for (int hi = 0; hi < n_helpers; ++hi) {
      auto h = std::make_unique<Helper>();
      h->ring = std::make_unique<Uring>(unsigned(2 * qd));
      h->ring->register_files(fds.data(), unsigned(fds.size()));
      h->bounce_bytes = size_t(qd) * 2 * kWin;
      h->bounce = static_cast<uint8_t*>(big_alloc(h->bounce_bytes));
      std::memset(h->bounce, 0, h->bounce_bytes);
      iovec iovh{h->bounce, h->bounce_bytes};
      h->ring->register_buffers(&iovh, 1);
      h->hslots.resize(qd);
      for (int i = qd - 1; i >= 0; i--) h->free_hslots.push_back(uint32_t(i));
      h->sub_q.resize(kHelperQ);
      h->done_q.resize(kHelperQ);
      helpers[hi] = std::move(h);
    }
    if (cfg.rank <= 0)
      std::fprintf(stderr, "engram: rank %d: io_uring queue_depth=%d read_batch=%d stream_scan=%d io_workers=%d\n", cfg.rank, qd, cfg.read_batch, (int)stream_scan, io_workers);
    if (cfg.rank <= 0 && (hb.requested_bytes > 0 || cache.slots() > 0)) {
      if (use_s3) {
        std::fprintf(stderr,
                     "engram: rank %d: S3-FIFO hot-RAM cache requested %.1f MiB -> clamped %.1f MiB "
                     "(MemAvailable %.1f MiB, min_avail %.1f MiB, %zu slots: small %zu, main %zu, ghost %zu, pin_cap %zu)\n",
                     cfg.rank, hb.requested_bytes / 1048576.0, eff_bytes / 1048576.0,
                     hb.avail_bytes / 1048576.0, hb.min_avail_bytes / 1048576.0,
                     cache.slots(), cache.s3.small_cap(), cache.s3.main_cap(),
                     cache.s3.ghost_cap(), cache.s3.pin_cap());
      } else {
        std::fprintf(stderr,
                     "engram: rank %d: CLOCK cache requested %.1f MiB -> clamped %.1f MiB "
                     "(MemAvailable %.1f MiB, min_avail %.1f MiB, %zu slots)\n",
                     cfg.rank, hb.requested_bytes / 1048576.0, eff_bytes / 1048576.0,
                     hb.avail_bytes / 1048576.0, hb.min_avail_bytes / 1048576.0, cache.slots());
      }
    }
    for (int hi = 0; hi < n_helpers; ++hi)
      helpers[hi]->thread = std::thread([this, hi] { run_helper(*helpers[hi]); });
    worker = std::thread([this] { run(); });
  }

  ~Impl() {
    stop.store(true, std::memory_order_seq_cst);
    wake();
    for (int hi = 0; hi < n_helpers; ++hi) wake_helper(*helpers[hi]);
    for (int hi = 0; hi < n_helpers; ++hi) helpers[hi]->thread.join();
    worker.join();
    for (int hi = 0; hi < n_helpers; ++hi)
      if (helpers[hi]->bounce) munmap(helpers[hi]->bounce, helpers[hi]->bounce_bytes);
    if (bounce) munmap(bounce, bounce_bytes);
    for (int fd : fds) close(fd);
  }

  static void wake_helper(Helper& h) {
    h.futex.fetch_add(1, std::memory_order_seq_cst);
    syscall(SYS_futex, &h.futex, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
  }

  void run_helper(Helper& h) {
    std::vector<uint8_t> parts_left(qd, 0);
    std::vector<uint16_t> need0(qd, 0), need1(qd, 0);
    uint32_t h_inflight = 0;
    uint64_t last = now_ns();
    constexpr uint64_t kHelperSpinNs = 2000000ull;
    for (;;) {
      bool did = false;
      const uint32_t stail = h.sub_tail.load(std::memory_order_acquire);
      uint32_t shead = h.sub_head.load(std::memory_order_relaxed);
      int submitted = 0;
      while (shead != stail) {
        const HelperSub& s = h.sub_q[shead & (kHelperQ - 1)];
        uint8_t* buf = h.bounce + size_t(s.hslot) * 2 * kWin;
        io_uring_sqe* q0 = h.ring->sqe();
        if (!q0) break;
        h.ring->prep_read_fixed(q0, s.file[0], buf, s.len[0], s.off[0], 0, (uint64_t(s.hslot) << 1) | 0u);
        if (s.nparts == 2) {
          io_uring_sqe* q1 = h.ring->sqe();
          if (!q1) die("engram helper: submission ring full");
          h.ring->prep_read_fixed(q1, s.file[1], buf + kWin, s.len[1], s.off[1], 0, (uint64_t(s.hslot) << 1) | 1u);
        }
        parts_left[s.hslot] = s.nparts;
        need0[s.hslot] = s.need[0];
        need1[s.hslot] = s.need[1];
        h_inflight += s.nparts;
        submitted += s.nparts;
        ++shead;
        did = true;
      }
      if (submitted) {
        h.sub_head.store(shead, std::memory_order_release);
        h.ring->submit(0);
      }
      const unsigned n = h.ring->cq_ready();
      if (n) {
        uint32_t dt = h.done_tail.load(std::memory_order_relaxed);
        for (unsigned i = 0; i < n; i++) {
          const io_uring_cqe& c = h.ring->cqe(i);
          const uint32_t hs = uint32_t(c.user_data >> 1);
          const unsigned idx = unsigned(c.user_data & 1);
          const uint16_t nd = idx ? need1[hs] : need0[hs];
          if (c.res < int(nd)) die("engram helper: read returned %d, needed %u", c.res, unsigned(nd));
          --h_inflight;
          if (--parts_left[hs] == 0) {
            h.done_q[dt & (kHelperQ - 1)] = hs;
            ++dt;
          }
        }
        h.ring->cq_advance(n);
        h.done_tail.store(dt, std::memory_order_release);
        did = true;
      }
      if (did) { last = now_ns(); continue; }
      if (stop.load(std::memory_order_relaxed) && h_inflight == 0 &&
          h.sub_head.load(std::memory_order_relaxed) == h.sub_tail.load(std::memory_order_acquire))
        break;
      const uint64_t t = now_ns();
      if (t - last < kHelperSpinNs) continue;
      if (h_inflight) { h.ring->submit(1); continue; }
      const uint32_t v = h.futex.load(std::memory_order_seq_cst);
      h.sleeping.store(true, std::memory_order_seq_cst);
      if (h.sub_tail.load(std::memory_order_seq_cst) == h.sub_head.load(std::memory_order_relaxed) &&
          !stop.load(std::memory_order_seq_cst))
        syscall(SYS_futex, &h.futex, FUTEX_WAIT_PRIVATE, v, nullptr, nullptr, 0);
      h.sleeping.store(false, std::memory_order_seq_cst);
    }
  }

  void open_sources(const HashMap& m) {
    if (cfg.source == Source::KitShard) {
      if (cfg.rank < 0) die("engram: the kit shards hold one rank each; single-box mode reads the checkpoint");
      for (int l = 0; l < kLayers; l++) {
        const int fd = open(cfg.shard[l].c_str(), O_RDONLY | O_DIRECT);
        if (fd < 0) die("engram: open %s: %s", cfg.shard[l].c_str(), strerror(errno));
        uint64_t h[6];
        if (pread(fd, h, sizeof(h), 0) != sizeof(h)) {
          // O_DIRECT may refuse a small unaligned read; fall back to a buffered descriptor
          const int bfd = open(cfg.shard[l].c_str(), O_RDONLY);
          if (bfd < 0 || pread(bfd, h, sizeof(h), 0) != sizeof(h)) die("engram: %s: header", cfg.shard[l].c_str());
          close(bfd);
        }
        if (h[0] != kShardMagic || h[5] != uint64_t(kRowBytes) || int64_t(h[1]) != m.layer_ids[l] ||
            int64_t(h[4]) != m.num_embeddings[l])
          die("engram: %s is not the layer-%lld shard of this model", cfg.shard[l].c_str(), (long long)m.layer_ids[l]);
        if (int64_t(h[2]) != sp.lo[l][cfg.rank] || int64_t(h[3]) != sp.lo[l][cfg.rank + 1])
          die("engram: %s holds rows [%llu, %llu), rank %d owns [%lld, %lld)", cfg.shard[l].c_str(),
              (unsigned long long)h[2], (unsigned long long)h[3], cfg.rank, (long long)sp.lo[l][cfg.rank],
              (long long)sp.lo[l][cfg.rank + 1]);
        src[l] = {int(fds.size()), -1, 4096, 0, h[2], h[3]};
        fds.push_back(fd);
      }
    } else {
      const dsw::Checkpoint ck = dsw::Checkpoint::open(cfg.checkpoint);
      two_part = true;
      std::vector<int> shard_file(ck.shards.size(), -1);
      auto file_of = [&](int shard) {
        if (shard_file[shard] < 0) {
          const int fd = open(ck.shards[shard].c_str(), O_RDONLY | O_DIRECT);
          if (fd < 0) die("engram: open %s: %s", ck.shards[shard].c_str(), strerror(errno));
          shard_file[shard] = int(fds.size());
          fds.push_back(fd);
        }
        return shard_file[shard];
      };
      for (int l = 0; l < kLayers; l++) {
        const std::string pre = "layers." + std::to_string(m.layer_ids[l]) + ".engram.embed.";
        const dsw::SrcTensor& w = ck.at(pre + "weight");
        const dsw::SrcTensor& s = ck.at(pre + "scale");
        if (int64_t(w.shape[0]) != m.num_embeddings[l] || w.shape[1] != uint64_t(kWeightBytes) ||
            s.shape[1] != uint64_t(kRowBytes - kWeightBytes))
          die("engram: checkpoint table shapes do not match");
        src[l] = {file_of(w.shard), file_of(s.shard), w.offset, s.offset, 0, uint64_t(m.num_embeddings[l])};
      }
    }
  }

  // ---- control thread side ----
  void submit(const Request& r) {
    const uint32_t t = q_tail.load(std::memory_order_relaxed);
    while (t - q_head.load(std::memory_order_acquire) >= kQ) {
    }
    Active& a = q[t % kQ];
    a.r = r;
    a.p = a.c = 0;
    a.k = a.pending = 0;
    a.scanned = a.complete = false;
    q_tail.store(t + 1, std::memory_order_seq_cst);
    if (sleeping.load(std::memory_order_seq_cst)) wake();
  }
  void prefetch(int layer, const uint32_t* ids, int n_pos) {
    if (layer < 0 || layer >= kLayers || !ids || n_pos <= 0 || !cfg.cache_bytes) return;
    uint32_t t = pf_tail.load(std::memory_order_relaxed);
    const uint32_t h = pf_head.load(std::memory_order_acquire);
    uint64_t pushed = 0;
    for (int p = 0; p < n_pos; ++p) {
      const uint32_t* row_ids = ids + (size_t(p) * kLayers + layer) * kCols;
      for (int c = 0; c < kCols; ++c) {
        const uint32_t row = row_ids[c];
        if (cfg.rank >= 0 && sp.owner(layer, row) != cfg.rank) continue;
        if (t - h >= kPfQ) goto pf_done;
        pf_q[t & (kPfQ - 1)] = key_of(layer, row);
        ++t;
        ++pushed;
      }
    }
  pf_done:
    if (pushed) {
      st_pf_sub.fetch_add(pushed, std::memory_order_relaxed);
      pf_tail.store(t, std::memory_order_seq_cst);
      if (sleeping.load(std::memory_order_seq_cst)) wake();
    }
  }
  void wake() {
    futex_word.fetch_add(1, std::memory_order_seq_cst);
    syscall(SYS_futex, &futex_word, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
  }

  // ---- worker ----
  void complete(Active& a) {
    a.complete = true;
    st_requests.fetch_add(1, std::memory_order_relaxed);
    a.r.done->store(a.r.seq, std::memory_order_release);
  }

  // Resolves the cells of requests in order until resources run out. Returns true on progress.
  bool scan() {
    bool did = false;
    const uint32_t tail = q_tail.load(std::memory_order_acquire);
    uint64_t lookups = 0, hits = 0, joined = 0;
    while (q_scan != tail) {
      Active& a = q[q_scan % kQ];
      const Request& r = a.r;
      bool blocked = false;
      for (; a.p < r.n_pos && !blocked; a.p++, a.c = 0) {
        const uint32_t* ids = r.ids + (size_t(a.p) * kLayers + r.layer) * kCols;
        for (; a.c < kCols; a.c++) {
          const uint32_t row = ids[a.c];
          uint8_t* dest;
          if (cfg.rank >= 0) {
            if (sp.owner(r.layer, row) != cfg.rank) continue;
            dest = r.out + size_t(a.k) * kRowBytes;
          } else {
            dest = r.out + (size_t(a.p) * kCols + a.c) * kRowBytes;
          }
          const uint64_t key = key_of(r.layer, row);
          if (const uint8_t* hit = cache.find(key)) {
            std::memcpy(dest, hit, kRowBytes);
            hits++;
          } else {
            if (free_waiters.empty()) {
              blocked = true;
              break;
            }
            uint32_t mi = inflight.find(key, [this](uint32_t i) { return misses[i].key; });
            if (mi == kNone) {
              if (free_misses.empty()) {
                blocked = true;
                break;
              }
              mi = free_misses.back();
              free_misses.pop_back();
              Miss& m = misses[mi];
              m.key = key;
              m.waiters = kNone;
              m.next = kNone;
              m.prev = kNone;
              m.in_pf_pend = 0;
              m.is_demand = 1;
              inflight.insert(key, mi);
              push_pend(mi);
            } else {
              if (misses[mi].in_pf_pend) {
                // O(1) demand promotion: unlink from pf_pend immediately so earlier prefetches cannot head-of-line block
                unlink_pf_pend(mi);
                ++pf_promoted;
                misses[mi].is_demand = 1;
                push_pend(mi);
              } else if (!misses[mi].is_demand) {
                misses[mi].is_demand = 1;
                ++n_demand_inflight;
              }
              joined++;
            }
            const uint32_t wi = free_waiters.back();
            free_waiters.pop_back();
            waiters[wi] = {dest, q_scan, misses[mi].waiters};
            misses[mi].waiters = wi;
            a.pending++;
          }
          lookups++;
          a.k++;
          did = true;
        }
        if (blocked) break;
        if (stream_scan && ((a.p & 63) == 63)) {
          if (!free_slots.empty() && pend_head != kNone && issue()) ring->submit();
          reap();
        }
      }
      if (blocked) break;
      a.scanned = true;
      did = true;
      if (a.pending == 0) complete(a);
      q_scan++;
      if (stream_scan) {
        if (!free_slots.empty() && pend_head != kNone && issue()) ring->submit();
        reap();
        break;
      }
    }
    st_lookups.fetch_add(lookups, std::memory_order_relaxed);
    st_hits.fetch_add(hits, std::memory_order_relaxed);
    st_joined.fetch_add(joined, std::memory_order_relaxed);
    retire();
    return did;
  }

  void retire() {
    uint32_t h = q_head.load(std::memory_order_relaxed);
    while (h != q_scan && q[h % kQ].complete) h++;
    q_head.store(h, std::memory_order_release);
  }

  // Drains lookahead prefetch keys into pf_pend ONLY when no unscanned demand requests wait.
  bool scan_prefetch() {
    if (q_scan != q_tail.load(std::memory_order_acquire)) return false;
    const uint32_t tail = pf_tail.load(std::memory_order_acquire);
    uint32_t h = pf_head.load(std::memory_order_relaxed);
    if (h == tail) return false;
    const uint32_t max_pf_pend = uint32_t(qd) * 2;
    if (pf_pend_cnt >= max_pf_pend || free_misses.size() <= 256) return false;
    bool did = false;
    uint64_t hits = 0, dedup = 0;
    for (int step = 0; step < 256 && h != tail && pf_pend_cnt < max_pf_pend && free_misses.size() > 256; ++step) {
      const uint64_t key = pf_q[h & (kPfQ - 1)];
      ++h;
      did = true;
      if (cache.find(key)) { ++hits; continue; }
      if (inflight.find(key, [this](uint32_t i) { return misses[i].key; }) != kNone) { ++dedup; continue; }
      const uint32_t mi = free_misses.back();
      free_misses.pop_back();
      Miss& m = misses[mi];
      m.key = key;
      m.waiters = kNone;
      m.next = kNone;
      m.prev = pf_pend_tail;
      m.in_pf_pend = 1;
      m.is_demand = 0;
      inflight.insert(key, mi);
      if (pf_pend_tail == kNone) pf_pend_head = mi;
      else misses[pf_pend_tail].next = mi;
      pf_pend_tail = mi;
      ++pf_pend_cnt;
    }
    pf_head.store(h, std::memory_order_release);
    if (hits) st_pf_hits.fetch_add(hits, std::memory_order_relaxed);
    if (dedup) st_pf_dedup.fetch_add(dedup, std::memory_order_relaxed);
    return did;
  }

  bool issue() {
    bool did_r0 = false;
    uint32_t h_pushed[kMaxHelpers] = {};
    uint32_t h_st[kMaxHelpers] = {};
    uint32_t h_sh[kMaxHelpers] = {};
    for (int hi = 0; hi < n_helpers; ++hi) {
      h_st[hi] = helpers[hi]->sub_tail.load(std::memory_order_relaxed);
      h_sh[hi] = helpers[hi]->sub_head.load(std::memory_order_acquire);
    }
    const size_t reserve = std::min<size_t>(16, std::max<size_t>(1, size_t(qd) / 4));
    for (;;) {
      const bool burst = (n_helpers > 0) && (pend_cnt >= 16 || n_demand_inflight >= 32);
      int pick_h = -1;
      size_t best_free = free_slots.size();
      if (burst && pend_head != kNone) {
        for (int k = 0; k < n_helpers; ++k) {
          const int hi = (h_rr + k) % n_helpers;
          const size_t hf = helpers[hi]->free_hslots.size();
          if (hf > 0 && (h_st[hi] - h_sh[hi] < kHelperQ) && hf > best_free) {
            best_free = hf;
            pick_h = hi;
          }
        }
        if (pick_h >= 0) h_rr = (pick_h + 1) % n_helpers;
      }
      if (pick_h < 0 && free_slots.empty()) break;
      uint32_t mi = kNone;
      if (pend_head != kNone) {
        mi = pend_head;
        pend_head = misses[mi].next;
        if (pend_head == kNone) pend_tail = kNone;
        misses[mi].next = kNone;
        --pend_cnt;
        if (misses[mi].is_demand) ++n_demand_inflight;
      } else if (pick_h < 0 && pf_pend_head != kNone && free_slots.size() > reserve) {
        mi = pf_pend_head;
        unlink_pf_pend(mi);
        st_pf_issued.fetch_add(1, std::memory_order_relaxed);
      } else {
        break;
      }
      const int layer = int(misses[mi].key >> 32);
      const uint64_t row = misses[mi].key & 0xffffffffu;
      const Src& sr = src[layer];
      if (pick_h >= 0) {
        Helper& h = *helpers[pick_h];
        const uint32_t hs = h.free_hslots.back();
        h.free_hslots.pop_back();
        Slot& s = h.hslots[hs];
        s.miss = mi;
        HelperSub hs_req{};
        hs_req.hslot = hs;
        auto hpart = [&](int idx, int file, uint64_t off, unsigned len) {
          const uint64_t a = off & ~uint64_t(511), e = (off + len + 511) & ~uint64_t(511);
          hs_req.file[idx] = file;
          hs_req.off[idx] = a;
          hs_req.len[idx] = unsigned(e - a);
          hs_req.need[idx] = uint16_t(off - a + len);
          s.rec_off[idx] = uint16_t(off - a);
          s.need[idx] = uint16_t(off - a + len);
          st_bytes.fetch_add(e - a, std::memory_order_relaxed);
        };
        if (!two_part) {
          hpart(0, sr.file, sr.base + (row - sr.lo) * kRowBytes, kRowBytes);
          hs_req.nparts = 1;
        } else {
          hpart(0, sr.file, sr.base + row * kWeightBytes, kWeightBytes);
          hpart(1, sr.sfile, sr.sbase + row * (kRowBytes - kWeightBytes), kRowBytes - kWeightBytes);
          hs_req.nparts = 2;
        }
        s.parts_left = 0;
        h.sub_q[h_st[pick_h] & (kHelperQ - 1)] = hs_req;
        ++h_st[pick_h];
        ++h_pushed[pick_h];
        n_inflight_reads++;
        st_reads.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      const uint32_t si = free_slots.back();
      free_slots.pop_back();
      Slot& s = slots[si];
      s.miss = mi;
      uint8_t* buf = bounce + size_t(si) * 2 * kWin;
      auto part = [&](int idx, int file, uint64_t off, unsigned len) {
        const uint64_t a = off & ~uint64_t(511), e = (off + len + 511) & ~uint64_t(511);
        io_uring_sqe* q = ring->sqe();
        if (!q) die("engram: submission ring full");
        ring->prep_read_fixed(q, file, buf + idx * kWin, unsigned(e - a), a, 0, (uint64_t(si) << 1) | unsigned(idx));
        unseen++;
        s.rec_off[idx] = uint16_t(off - a);
        s.need[idx] = uint16_t(off - a + len);
        st_bytes.fetch_add(e - a, std::memory_order_relaxed);
      };
      if (!two_part) {
        part(0, sr.file, sr.base + (row - sr.lo) * kRowBytes, kRowBytes);
        s.parts_left = 1;
      } else {
        part(0, sr.file, sr.base + row * kWeightBytes, kWeightBytes);
        part(1, sr.sfile, sr.sbase + row * (kRowBytes - kWeightBytes), kRowBytes - kWeightBytes);
        s.parts_left = 2;
      }
      n_inflight_reads++;
      st_reads.fetch_add(1, std::memory_order_relaxed);
      did_r0 = true;
    }
    for (int hi = 0; hi < n_helpers; ++hi) {
      if (h_pushed[hi]) {
        helpers[hi]->sub_tail.store(h_st[hi], std::memory_order_release);
        if (helpers[hi]->sleeping.load(std::memory_order_seq_cst)) wake_helper(*helpers[hi]);
      }
    }
    if (!did_r0) return false;
    // With nothing more to issue, round the reads outstanding up to a multiple of read_batch, so the
    // last completion trips the SSD's interrupt threshold instead of its timer. While misses are
    // still pending (deep prefill queues) completions keep coming and no padding is needed.
    if (cfg.read_batch > 1 && n_demand_inflight > 0 && pend_head == kNone)
      while (unseen % unsigned(cfg.read_batch) && discard_read(kPad)) st_pads.fetch_add(1, std::memory_order_relaxed);
    last_io = now_ns();
    return true;
  }

  // One 512-byte read of a random record window of layer 1's source, into a scratch window and
  // discarded on completion. Returns false if the submission ring is full.
  bool discard_read(uint64_t tag) {
    ka_rnd ^= ka_rnd << 13;
    ka_rnd ^= ka_rnd >> 7;
    ka_rnd ^= ka_rnd << 17;
    const Src& sr = src[0];
    const uint64_t rows = (sr.hi - sr.lo) - 2;  // keep the window inside the table
    const uint64_t off = two_part ? sr.base + (ka_rnd % rows) * kWeightBytes : sr.base + (ka_rnd % rows) * kRowBytes;
    io_uring_sqe* q = ring->sqe();
    if (!q) return false;
    ring->prep_read_fixed(q, sr.file, bounce + size_t(qd) * 2 * kWin, 512, off & ~uint64_t(511), 0, tag);
    unseen++;
    return true;
  }
  void keepalive() {
    if (!discard_read(kKeepAlive)) return;
    ka_inflight = true;
    last_io = now_ns();
  }

  bool reap() {
    bool did = false;
    for (int hi = 0; hi < n_helpers; ++hi) {
      Helper& h = *helpers[hi];
      const uint32_t dt = h.done_tail.load(std::memory_order_acquire);
      uint32_t dh = h.done_head.load(std::memory_order_relaxed);
      if (dh != dt) {
        did = true;
        while (dh != dt) {
          const uint32_t hs = h.done_q[dh & (kHelperQ - 1)];
          finish_slot(h.hslots[hs], h.bounce + size_t(hs) * 2 * kWin);
          h.free_hslots.push_back(hs);
          ++dh;
        }
        h.done_head.store(dh, std::memory_order_release);
      }
    }
    const unsigned n = ring->cq_ready();
    if (!n) return did;
    for (unsigned i = 0; i < n; i++) {
      const io_uring_cqe& c = ring->cqe(i);
      if (c.user_data & kDiscard) {
        if (c.user_data == kKeepAlive) ka_inflight = false;
        continue;
      }
      did = true;
      const uint32_t si = uint32_t(c.user_data >> 1);
      const unsigned idx = unsigned(c.user_data & 1);
      Slot& s = slots[si];
      if (c.res < int(s.need[idx])) die("engram: read returned %d, needed %u", c.res, unsigned(s.need[idx]));
      if (--s.parts_left == 0) {
        finish_slot(s, bounce + size_t(si) * 2 * kWin);
        free_slots.push_back(si);
      }
    }
    ring->cq_advance(n);
    unseen -= n;
    return did;
  }

  void finish_slot(Slot& s, const uint8_t* buf) {
    uint8_t tmp[kRowBytes];
    const uint8_t* rec = buf + s.rec_off[0];
    if (two_part) {
      std::memcpy(tmp, buf + s.rec_off[0], kWeightBytes);
      std::memcpy(tmp + kWeightBytes, buf + kWin + s.rec_off[1], kRowBytes - kWeightBytes);
      rec = tmp;
    }
    Miss& m = misses[s.miss];
    if (cache.insert(m.key, rec)) st_evictions.fetch_add(1, std::memory_order_relaxed);
    if (cache.use_s3) {
      st_s3_prom.store(cache.promotions(), std::memory_order_relaxed);
      st_s3_ghost.store(cache.ghost_hits(), std::memory_order_relaxed);
      st_s3_pin.store(cache.pinned_slots(), std::memory_order_relaxed);
    }
    for (uint32_t wi = m.waiters; wi != kNone;) {
      const Waiter w = waiters[wi];
      std::memcpy(w.dest, rec, kRowBytes);
      Active& a = q[w.req % kQ];
      if (--a.pending == 0 && a.scanned) complete(a);
      free_waiters.push_back(wi);
      wi = w.next;
    }
    if (m.is_demand) {
      m.is_demand = 0;
      --n_demand_inflight;
    }
    inflight.erase(m.key, [this](uint32_t i) { return misses[i].key; });
    m.key = kNoKey;
    free_misses.push_back(s.miss);
    s.miss = kNone;
    n_inflight_reads--;
    retire();
  }

  void run() {
    if (cfg.cpu >= 0) {
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(cfg.cpu, &set);
      pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    const uint64_t spin_ns = resolve_engram_spin_ns(cfg.spin_us, std::getenv("DSGB10_ENGRAM_SPIN_US"));
    const int idle_ka_ms = cfg.idle_keepalive_ms >= 0
                               ? cfg.idle_keepalive_ms
                               : [] {
                                   const char* e = std::getenv("DSGB10_ENGRAM_IDLE_KA_MS");
                                   return (e && *e) ? std::atoi(e) : 50;
                                 }();
    uint64_t last = now_ns();
    last_io = last;
    for (;;) {
      bool did = reap();
      did |= scan();
      if (!did) did = scan_prefetch();
      if (issue()) {
        ring->submit();
        did = true;
      }
      did |= reap();
      if (did) {
        last = now_ns();
        continue;
      }
      if (stop.load(std::memory_order_relaxed)) break;
      if (clear_state.load(std::memory_order_acquire) == 1 && n_inflight_reads == 0 && pf_pend_head == kNone &&
          q_head.load(std::memory_order_relaxed) == q_tail.load(std::memory_order_acquire)) {
        pf_head.store(pf_tail.load(std::memory_order_acquire), std::memory_order_release);
        cache.clear();
        st_s3_prom.store(0, std::memory_order_relaxed);
        st_s3_ghost.store(0, std::memory_order_relaxed);
        st_s3_pin.store(0, std::memory_order_relaxed);
        clear_state.store(2, std::memory_order_release);
        continue;
      }
      const uint64_t t = now_ns();
      const uint64_t idle_ns = t > last ? (t - last) : 0;
      const uint64_t ka_ns = engram_keepalive_ns(idle_ns, cfg.keepalive_ms, idle_ka_ms);
      if (ka_ns && !ka_inflight && !n_inflight_reads && t - last_io >= ka_ns) {
        keepalive();
        ring->submit();
        continue;
      }
      if (t - last < spin_ns) continue;  // spin: lowest latency for the next request or completion
      if (n_inflight_reads) {
        if (unseen > 0) ring->submit(1);
        else std::this_thread::yield();
        continue;
      }
      // idle: sleep until submit() wakes us or the next keep-alive read is due
      timespec to, *top = nullptr;
      if (ka_ns) {
        const uint64_t due = last_io + ka_ns;
        const uint64_t rem = ka_inflight || due <= t ? 1000000 : due - t;
        to = {time_t(rem / 1000000000), long(rem % 1000000000)};
        top = &to;
      }
      const uint32_t v = futex_word.load(std::memory_order_seq_cst);
      sleeping.store(true, std::memory_order_seq_cst);
      if (q_tail.load(std::memory_order_seq_cst) == q_scan &&
          pf_tail.load(std::memory_order_seq_cst) == pf_head.load(std::memory_order_relaxed) &&
          !stop.load(std::memory_order_seq_cst) && clear_state.load(std::memory_order_seq_cst) != 1)
        syscall(SYS_futex, &futex_word, FUTEX_WAIT_PRIVATE, v, top, nullptr, 0);
      sleeping.store(false, std::memory_order_seq_cst);
      // `last` stays: a request that woke us counts as work on the next pass, a timeout does not
    }
  }
};

Store::Store(const StoreConfig& cfg, const HashMap& map) : impl_(std::make_unique<Impl>(cfg, map)) {}
Store::~Store() = default;
void Store::submit(const Request& r) { impl_->submit(r); }
void Store::prefetch(int layer, const uint32_t* ids, int n_pos) { impl_->prefetch(layer, ids, n_pos); }
const Split& Store::split() const { return impl_->sp; }


std::string Store::debug_str() const {
  char buf[384];
  std::snprintf(buf, sizeof(buf),
                "engram: q=%u/%u/%u pf_q=%u/%u inflight=%u pend=%d pf_pend=%u pf_prom=%u free_slots=%zu free_miss=%zu sleep=%d",
                impl_->q_head.load(std::memory_order_relaxed), impl_->q_scan,
                impl_->q_tail.load(std::memory_order_relaxed),
                impl_->pf_head.load(std::memory_order_relaxed), impl_->pf_tail.load(std::memory_order_relaxed),
                impl_->n_inflight_reads, impl_->pend_head != kNone ? 1 : 0, impl_->pf_pend_cnt, impl_->pf_promoted,
                impl_->free_slots.size(), impl_->free_misses.size(), impl_->sleeping.load(std::memory_order_relaxed) ? 1 : 0);
  return std::string(buf);
}

StoreStats Store::stats() const {
  StoreStats s;
  s.requests = impl_->st_requests.load(std::memory_order_relaxed);
  s.lookups = impl_->st_lookups.load(std::memory_order_relaxed);
  s.hits = impl_->st_hits.load(std::memory_order_relaxed);
  s.joined = impl_->st_joined.load(std::memory_order_relaxed);
  s.reads = impl_->st_reads.load(std::memory_order_relaxed);
  s.read_bytes = impl_->st_bytes.load(std::memory_order_relaxed);
  s.evictions = impl_->st_evictions.load(std::memory_order_relaxed);
  s.pad_reads = impl_->st_pads.load(std::memory_order_relaxed);
  s.pf_submitted = impl_->st_pf_sub.load(std::memory_order_relaxed);
  s.pf_hits = impl_->st_pf_hits.load(std::memory_order_relaxed);
  s.pf_dedup = impl_->st_pf_dedup.load(std::memory_order_relaxed);
  s.pf_issued = impl_->st_pf_issued.load(std::memory_order_relaxed);
  s.s3_promotions = impl_->st_s3_prom.load(std::memory_order_relaxed);
  s.s3_ghost_hits = impl_->st_s3_ghost.load(std::memory_order_relaxed);
  s.s3_pinned_slots = impl_->st_s3_pin.load(std::memory_order_relaxed);
  return s;
}

HotCacheBudget clamp_engram_hot_cache_bytes(size_t requested_bytes, size_t mem_avail_bytes, size_t min_avail_bytes) {
  HotCacheBudget b{};
  b.requested_bytes = requested_bytes;
  b.avail_bytes = mem_avail_bytes;
  b.min_avail_bytes = min_avail_bytes;
  if (!requested_bytes) return b;
  size_t bytes = requested_bytes;
  if (mem_avail_bytes > 0) {
    if (mem_avail_bytes <= min_avail_bytes) {
      b.clamped_bytes = 0;
      return b;
    }
    // Worst-case S3-FIFO footprint per 264 B row: data (264 B) + keys/freq/queue/pinned/rings/ghost/
    // hash tables (worst-case pow2 doubling: ~56.6 B -> bounded conservatively by 60 B/slot -> 324 B total).
    const size_t headroom = mem_avail_bytes - min_avail_bytes;
    const size_t max_data = (headroom * (size_t)kRowBytes) / (size_t)(kRowBytes + 60);
    if (bytes > max_data) bytes = max_data;
  }
  b.clamped_bytes = bytes;
  return b;
}

size_t engram_hot_cache_bytes(size_t requested_bytes) {
  constexpr size_t kDefaultHotBytes = size_t(1536) << 20;  // 1536 MiB/rank default when auto
  size_t bytes = (requested_bytes == ~size_t(0)) ? kDefaultHotBytes : requested_bytes;
  if (const char* e = std::getenv("DSGB10_ENGRAM_HOT_MIB"); e && *e) {
    const long mib = std::atol(e);
    bytes = mib > 0 ? (size_t(mib) << 20) : 0;
  }
  size_t min_avail = size_t(6656) << 20;  // 6.5 GiB floor (+0.00 MiB swap guarantee)
  if (const char* m = std::getenv("DSGB10_ENGRAM_MIN_AVAIL_MIB"); m && *m) {
    const long mib = std::atol(m);
    min_avail = mib > 0 ? (size_t(mib) << 20) : 0;
  }
  if (const char* k = std::getenv("DSGB10_KEEP_GIB"); k && *k) {
    const double gib = std::atof(k);
    if (gib > 0.0) {
      const size_t keep = (size_t)(gib * 1073741824.0);
      if (keep > min_avail) min_avail = keep;
    }
  }
  return clamp_engram_hot_cache_bytes(bytes, read_mem_available_bytes(), min_avail).clamped_bytes;
}

void Store::clear_cache() {
  impl_->clear_state.store(1, std::memory_order_seq_cst);
  impl_->wake();
  while (impl_->clear_state.load(std::memory_order_acquire) != 2) {
  }
  impl_->clear_state.store(0, std::memory_order_release);
}

size_t Store::reserved_bytes() const {
  const size_t slots = impl_->cache.slots();
  if (!slots) return 0;
  // Conservative footprint matching clamp_engram_hot_cache_bytes: 264 B row data + up to 60 B S3-FIFO metadata.
  return slots * (size_t(kRowBytes) + 60);
}

}  // namespace engram
