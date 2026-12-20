// The store's disk tier (spill.h): O_DIRECT + multi-queue io_uring READ_FIXED / WRITE_FIXED over
// 2 MiB THP + cudaHostRegister staging & read pools, with immediate per-page D2H -> NVMe write overlap,
// LBA-sorted deep-buffered read_batch -> H2D overlap, and automatic fallback to pread/pwrite.
#include "model/spill.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include "common/check.h"

#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif

namespace model::detail {

namespace {

constexpr size_t kReadBuf = 8ull << 20;       // max block (~6.1 MiB end snapshot + drafter) fits in 8 MiB
constexpr size_t kIovSlice = 512ull << 20;    // <= 1 GiB kernel per-iovec limit for IORING_REGISTER_BUFFERS
constexpr size_t kHugeAlign = 2ull << 20;     // 2 MiB THP alignment
constexpr uint64_t kIdleSpinNs = 300000ull;   // 300 us hot spin before futex sleep (0% idle CPU)

inline void cpu_relax() {
#if defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
  asm volatile("pause" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline uint64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

inline double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int env_int(const char* name, int def, int lo, int hi) {
  const char* e = std::getenv(name);
  if (!e || !*e) return def;
  return std::max(lo, std::min(hi, std::atoi(e)));
}

std::vector<int> parse_cpu_list(const char* name) {
  std::vector<int> out;
  const char* e = std::getenv(name);
  if (!e || !*e) {
    // Default idle 3.9 GHz Cortex-X925 cores on DGX Spark GB10, each mapped to a distinct NVMe mq queue
    // (18->mq/13, 17->mq/12, 16->mq/11, 7->mq/3, 8->mq/4), avoiding main(15), proxy(19/5/6), engram(9), io(12).
    return {18, 17, 16, 7, 8, 19};
  }
  const char* p = e;
  while (*p) {
    while (*p == ',' || *p == ' ') ++p;
    if (!*p) break;
    char* end = nullptr;
    const long v = std::strtol(p, &end, 10);
    if (end == p) break;
    if (v >= 0 && v < CPU_SETSIZE) out.push_back((int)v);
    p = end;
  }
  return out;
}

void mkdirs(const std::string& dir) {
  for (size_t i = 1; i <= dir.size(); ++i)
    if (i == dir.size() || dir[i] == '/') {
      const std::string d = dir.substr(0, i);
      if (mkdir(d.c_str(), 0700) != 0 && errno != EEXIST) die("spill: mkdir %s: %s", d.c_str(), std::strerror(errno));
    }
}

void io_all(bool wr, int fd, uint8_t* buf, size_t n, size_t off, const std::string& path) {
  while (n) {
    const ssize_t r = wr ? pwrite(fd, buf, n, (off_t)off) : pread(fd, buf, n, (off_t)off);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) die("spill: %s %zu bytes at %zu of %s: %s", wr ? "write" : "read", n, off, path.c_str(),
                    r < 0 ? std::strerror(errno) : "end of file");
    buf += r, off += (size_t)r, n -= (size_t)r;
  }
}

struct PinnedBuf {
  uint8_t* ptr = nullptr;
  size_t bytes = 0;
  bool mmap_backed = false;
  bool host_reg = false;
};

// Allocates 2 MiB-aligned anonymous THP-backed memory and registers it with CUDA for full-speed async DMA
// while keeping normal struct-page anonymous backing so io_uring_register_buffers succeeds with 2 MiB folios.
PinnedBuf alloc_pinned_huge(size_t req_bytes) {
  PinnedBuf b;
  const size_t bytes = (req_bytes + kHugeAlign - 1) / kHugeAlign * kHugeAlign;
  void* raw = mmap(nullptr, bytes + kHugeAlign, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (raw != MAP_FAILED) {
    const uintptr_t raw_u = reinterpret_cast<uintptr_t>(raw);
    const uintptr_t aligned_u = (raw_u + kHugeAlign - 1) & ~(kHugeAlign - 1);
    const size_t lead = aligned_u - raw_u;
    const size_t trail = kHugeAlign - lead;
    if (lead) munmap(raw, lead);
    if (trail) munmap(reinterpret_cast<void*>(aligned_u + bytes), trail);
    uint8_t* p = reinterpret_cast<uint8_t*>(aligned_u);
    madvise(p, bytes, MADV_HUGEPAGE);
    if (madvise(p, bytes, MADV_POPULATE_WRITE) != 0) {
      for (size_t off = 0; off < bytes; off += 4096) *reinterpret_cast<volatile uint8_t*>(p + off) = 0;
    }
    if (cudaHostRegister(p, bytes, cudaHostRegisterDefault) == cudaSuccess) {
      b.ptr = p;
      b.bytes = bytes;
      b.mmap_backed = true;
      b.host_reg = true;
      return b;
    }
    // Clear any leftover CUDA error from cudaHostRegister before falling back to cudaHostAlloc.
    (void)cudaGetLastError();
    munmap(p, bytes);
  }
  CUDA_CHECK(cudaHostAlloc(&b.ptr, req_bytes, cudaHostAllocDefault));
  b.bytes = req_bytes;
  b.mmap_backed = false;
  b.host_reg = false;
  return b;
}

void free_pinned_huge(PinnedBuf& b) {
  if (!b.ptr) return;
  if (b.mmap_backed) {
    if (b.host_reg) (void)cudaHostUnregister(b.ptr);
    munmap(b.ptr, b.bytes);
  } else {
    cudaFreeHost(b.ptr);
  }
  b = PinnedBuf{};
}

unsigned make_uring_flags(int mode) {
  unsigned f = 0;
  if (mode >= 1) {
#ifdef IORING_SETUP_SINGLE_ISSUER
    f |= IORING_SETUP_SINGLE_ISSUER;
#endif
  }
  if (mode == 1 || mode == 2) {
#ifdef IORING_SETUP_COOP_TASKRUN
    f |= IORING_SETUP_COOP_TASKRUN;
#endif
  }
  if (mode == 2) {
#ifdef IORING_SETUP_DEFER_TASKRUN
    f |= IORING_SETUP_DEFER_TASKRUN;
#endif
  }
  return f;
}

struct IoStripe {
  bool is_write = false;
  uint32_t owner = 0;    // WriteJob ring index, or ReadSlot index
  size_t buf_off = 0;    // offset in stage_ (write) or rbuf_pool_ (read)
  size_t file_off = 0;   // offset in spill file
  uint32_t bytes = 0;
};

class StripeQueue {
 public:
  static constexpr size_t kCap = 65536;
  static constexpr size_t kMask = kCap - 1;

  StripeQueue() : ring_(kCap) {}

  bool empty() const { return count_.load(std::memory_order_acquire) == 0; }

  void push_batch(const IoStripe* items, size_t n) {
    if (!n) return;
    lock();
    if (tail_ - head_ + n > kCap) {
      unlock();
      die("spill: stripe queue overflow (%zu)", n);
    }
    for (size_t i = 0; i < n; ++i) ring_[tail_++ & kMask] = items[i];
    count_.fetch_add((uint32_t)n, std::memory_order_release);
    unlock();
  }

  bool pop(IoStripe* out) {
    if (count_.load(std::memory_order_acquire) == 0) return false;
    lock();
    if (head_ == tail_) {
      unlock();
      return false;
    }
    *out = ring_[head_++ & kMask];
    count_.fetch_sub(1, std::memory_order_relaxed);
    unlock();
    return true;
  }

 private:
  void lock() {
    while (flag_.test_and_set(std::memory_order_acquire)) cpu_relax();
  }
  void unlock() { flag_.clear(std::memory_order_release); }

  alignas(64) std::atomic_flag flag_ = ATOMIC_FLAG_INIT;
  alignas(64) std::atomic<uint32_t> count_{0};
  size_t head_ = 0;
  size_t tail_ = 0;
  std::vector<IoStripe> ring_;
};

struct UringTok {
  bool active = false;
  bool is_write = false;
  uint32_t owner = 0;
  uint8_t* ptr = nullptr;
  unsigned buf_idx = 0;
  size_t file_off = 0;
  unsigned len = 0;
};

struct FlushTimer {
  cudaEvent_t pre = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t end = nullptr;
  bool has_pre = false;
  double t0 = 0.0;
  size_t batch_bytes = 0;
};

struct FlushLogReq {
  uint64_t seq = 0;
  FlushTimer* timer = nullptr;
};

enum ReadSlotState : uint8_t {
  kRFree = 0,
  kRReading = 1,
  kRReadDone = 2,
  kRCopying = 3,
};

struct alignas(64) ReadSlot {
  uint8_t* ptr = nullptr;
  size_t pool_off = 0;
  cudaEvent_t rev = nullptr;
  bool rev_pending = false;
  size_t req_idx = 0;
  size_t total_n = 0;
  std::atomic<size_t> rem{0};
  std::atomic<uint8_t> state{kRFree};
};

struct alignas(64) WriteJobSlot {
  uint64_t seq = 0;
  size_t stage_at = 0;
  size_t file_off = 0;
  size_t bytes = 0;
  cudaEvent_t ev = nullptr;
  cudaStream_t st = nullptr;
  std::atomic<size_t> rem{0};
  bool done = false;
};

}  // namespace

struct SpillFile::Impl {
  static constexpr size_t kJobCap = 65536;
  static constexpr size_t kJobMask = kJobCap - 1;
  static constexpr int kRingEntries = 256;
  static constexpr int kInitWriteEvents = 512;
  static constexpr int kInitTimers = 16;

  std::string path;
  int fd = -1;
  bool direct = true;
  bool uring_on = false;
  int cuda_dev = 0;

  int num_lanes = 1;
  int write_qd = 32;
  int read_qd = 32;
  int uring_flag_mode = 0;
  bool sort_reads = true;
  bool quiet = false;
  size_t chunk_bytes = 512ull << 10;
  size_t stripe_bytes = 4096ull << 10;
  size_t first_split_bytes = 512ull << 10;

  PinnedBuf stage;
  Pool stage_pool;
  PinnedBuf rbuf_pool;
  std::vector<iovec> iovs;
  unsigned n_stage_iov = 0;

  ReadSlot rslots[SpillFile::kReadBufs];
  int rnext = 0;

  // Caller-only write batching state
  bool has_unflushed = false;
  uint64_t first_unflushed_seq = 0;
  FlushTimer* cur_timer = nullptr;

  // Shared write job ring & synchronization
  std::vector<WriteJobSlot> jobs;
  alignas(64) std::atomic<uint64_t> w_push_idx{0};   // written by caller, read by Lane 0
  alignas(64) uint64_t w_poll_idx = 0;               // owned by Lane 0
  uint64_t w_retire_idx = 0;                         // protected by mu

  std::mutex mu;
  std::condition_variable cv;
  std::vector<cudaEvent_t> wev_free;
  std::vector<FlushTimer*> timer_free;
  std::vector<FlushTimer> timer_storage;
  std::deque<FlushLogReq> flush_logs;
  uint64_t seq = 0;
  uint64_t done = 0;

  StripeQueue stripe_q;
  alignas(64) std::atomic<uint32_t> wake_seq{0};
  alignas(64) std::atomic<int> sleeping_lanes{0};
  alignas(64) std::atomic<bool> stop{false};

  struct Lane {
    std::unique_ptr<engram::Uring> ring;
    bool fixed_file = false;
    bool fixed_bufs = false;
    bool init_ok = false;
    int cpu = -1;
    std::thread th;
  };
  std::vector<Lane> lanes;
  int want_uring_init = 1;
  int lanes_init_done = 0;

  Impl() : jobs(kJobCap) {}

  void wake_lanes() {
    wake_seq.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_lanes.load(std::memory_order_seq_cst) > 0) {
      syscall(SYS_futex, &wake_seq, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
    }
  }

  cudaEvent_t take_wev_locked() {
    if (!wev_free.empty()) {
      cudaEvent_t e = wev_free.back();
      wev_free.pop_back();
      return e;
    }
    cudaEvent_t e = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    return e;
  }

  FlushTimer* take_timer_locked() {
    if (!timer_free.empty()) {
      FlushTimer* t = timer_free.back();
      timer_free.pop_back();
      t->has_pre = false;
      t->t0 = 0.0;
      t->batch_bytes = 0;
      return t;
    }
    return nullptr;
  }

  void drain_flush_logs_locked() {
    while (!flush_logs.empty() && done >= flush_logs.front().seq) {
      const FlushLogReq req = flush_logs.front();
      flush_logs.pop_front();
      FlushTimer* tm = req.timer;
      if (!tm) continue;
      if (!quiet) {
        CUDA_CHECK(cudaEventSynchronize(tm->end));
        float sum_ms = 0.0f, copy_ms = 0.0f;
        if (tm->has_pre) CUDA_CHECK(cudaEventElapsedTime(&sum_ms, tm->pre, tm->start));
        CUDA_CHECK(cudaEventElapsedTime(&copy_ms, tm->start, tm->end));
        const double w = std::max(1e-9, now_s() - tm->t0);
        if (uring_on) {
          std::printf("spill: %.1f MiB to staging in %.2f ms on the stream (%.1f GB/s; checksums before it %.2f ms), "
                      "then to the file in %.1f ms (%.2f GB/s, io_uring %dxqd=%d)\n",
                      tm->batch_bytes / 1048576.0, copy_ms, tm->batch_bytes / std::max(1e-6, (double)copy_ms) / 1e6,
                      sum_ms, 1e3 * w, tm->batch_bytes / w / 1e9, num_lanes, write_qd);
        } else {
          std::printf("spill: %.1f MiB to staging in %.2f ms on the stream (%.1f GB/s; checksums before it %.2f ms), "
                      "then to the file in %.1f ms (%.2f GB/s)\n",
                      tm->batch_bytes / 1048576.0, copy_ms, tm->batch_bytes / std::max(1e-6, (double)copy_ms) / 1e6,
                      sum_ms, 1e3 * w, tm->batch_bytes / w / 1e9);
        }
      }
      timer_free.push_back(tm);
    }
  }

  void complete_write_job(uint32_t jidx) {
    WriteJobSlot& j = jobs[jidx];
    if (!direct) {
      fdatasync(fd);
      posix_fadvise(fd, (off_t)j.file_off, (off_t)j.bytes, POSIX_FADV_DONTNEED);
    }
    {
      std::lock_guard<std::mutex> l(mu);
      stage_pool.give_off(j.stage_at, j.bytes);
      if (j.ev) {
        wev_free.push_back(j.ev);
        j.ev = nullptr;
      }
      j.done = true;
      while (w_retire_idx < w_push_idx.load(std::memory_order_acquire)) {
        WriteJobSlot& head = jobs[w_retire_idx & kJobMask];
        if (!head.done) break;
        if (head.seq > done) done = head.seq;
        head.done = false;
        ++w_retire_idx;
      }
      drain_flush_logs_locked();
    }
    cv.notify_all();
  }

  void push_job_stripes(uint32_t jidx, const WriteJobSlot& j) {
    std::vector<IoStripe> batch;
    batch.reserve((j.bytes + stripe_bytes - 1) / stripe_bytes + 1);
    size_t off = 0;
    while (off < j.bytes) {
      const size_t s_off = j.stage_at + off;
      const size_t slice_rem = kIovSlice - (s_off % kIovSlice);
      const size_t slen = std::min({stripe_bytes, j.bytes - off, slice_rem});
      batch.push_back(IoStripe{true, jidx, s_off, j.file_off + off, (uint32_t)slen});
      off += slen;
    }
    stripe_q.push_batch(batch.data(), batch.size());
    if (num_lanes > 1) wake_lanes();
  }

  // Lane 0 only: checks pending D2H CUDA events without contending heavily on CUDA context locks.
  bool poll_write_events(uint64_t* last_query_ns, int inflight) {
    const uint64_t pushed = w_push_idx.load(std::memory_order_acquire);
    if (w_poll_idx >= pushed) return false;
    const uint64_t t = now_ns();
    const uint64_t min_gap = inflight > 0 ? 4000ull : 800ull;
    if (t - *last_query_ns < min_gap) return false;
    *last_query_ns = t;

    WriteJobSlot& head = jobs[w_poll_idx & kJobMask];
    const cudaError_t st_err = cudaEventQuery(head.ev);
    if (st_err == cudaErrorNotReady) return false;
    CUDA_CHECK(st_err);

    // Same-stream jump-ahead: check how many subsequent jobs on the same stream are already ready too.
    uint64_t ready_end = w_poll_idx + 1;
    const cudaStream_t ref_st = head.st;
    const uint64_t max_probe = std::min(pushed, w_poll_idx + 16);
    while (ready_end < max_probe) {
      WriteJobSlot& cand = jobs[ready_end & kJobMask];
      if (cand.st != ref_st) break;
      const cudaError_t ce = cudaEventQuery(cand.ev);
      if (ce == cudaErrorNotReady) break;
      CUDA_CHECK(ce);
      ++ready_end;
    }

    for (uint64_t idx = w_poll_idx; idx < ready_end; ++idx) {
      const uint32_t slot = (uint32_t)(idx & kJobMask);
      WriteJobSlot& j = jobs[slot];
      if (uring_on) {
        push_job_stripes(slot, j);
      } else {
        io_all(true, fd, stage.ptr + j.stage_at, j.bytes, j.file_off, path);
        complete_write_job(slot);
      }
    }
    w_poll_idx = ready_end;
    return true;
  }

  void run_lane(int lane_id) {
    CUDA_CHECK(cudaSetDevice(cuda_dev));
    Lane& ln = lanes[lane_id];
    if (ln.cpu >= 0) {
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(ln.cpu, &set);
      (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }

    // Create io_uring on the owning worker thread itself so IORING_SETUP_SINGLE_ISSUER / DEFER_TASKRUN
    // bind to this thread's task_struct instead of the constructor thread.
    if (want_uring_init) {
      const unsigned uflags = make_uring_flags(uring_flag_mode);
      auto r = engram::Uring::create_optional(kRingEntries, uflags);
      if (!r && uflags != 0) r = engram::Uring::create_optional(kRingEntries, 0);
      if (r) {
        ln.fixed_file = r->try_register_files(&fd, 1);
        ln.fixed_bufs = r->try_register_buffers(iovs.data(), (unsigned)iovs.size());
        ln.ring = std::move(r);
        ln.init_ok = true;
      }
    }
    {
      std::lock_guard<std::mutex> l(mu);
      ++lanes_init_done;
      cv.notify_all();
      // Wait for constructor to finalize uring_on decision across all lanes.
    }
    {
      std::unique_lock<std::mutex> l(mu);
      cv.wait(l, [&] { return lanes_init_done < 0; });
    }
    if (!uring_on && lane_id > 0) return;

    engram::Uring* ring = uring_on ? ln.ring.get() : nullptr;
    if (!ring) {
      // pwrite fallback mode: only lane 0 runs.
      uint64_t last_q_ns = 0;
      uint64_t last_act_ns = now_ns();
      for (;;) {
        if (poll_write_events(&last_q_ns, 0)) {
          last_act_ns = now_ns();
          continue;
        }
        if (w_poll_idx < w_push_idx.load(std::memory_order_acquire)) {
          cpu_relax();
          continue;
        }
        if (stop.load(std::memory_order_acquire)) break;
        if (now_ns() - last_act_ns < kIdleSpinNs) {
          cpu_relax();
          continue;
        }
        const uint32_t v = wake_seq.load(std::memory_order_seq_cst);
        sleeping_lanes.fetch_add(1, std::memory_order_seq_cst);
        if (!stop.load(std::memory_order_seq_cst) && w_poll_idx == w_push_idx.load(std::memory_order_seq_cst)) {
          syscall(SYS_futex, &wake_seq, FUTEX_WAIT_PRIVATE, v, nullptr, nullptr, 0);
        }
        sleeping_lanes.fetch_sub(1, std::memory_order_seq_cst);
      }
      return;
    }

    std::vector<UringTok> toks(kRingEntries);
    std::vector<int> free_toks;
    free_toks.reserve(kRingEntries);
    for (int i = kRingEntries - 1; i >= 0; --i) free_toks.push_back(i);
    std::vector<int> retry_q;
    retry_q.reserve(kRingEntries);

    const int max_w_qd = std::min(write_qd, (int)ring->sq_entries());
    const int max_r_qd = std::min(read_qd, (int)ring->sq_entries());
    const uint8_t sqe_flags = ln.fixed_file ? IOSQE_FIXED_FILE : 0;
    const int target_fd = ln.fixed_file ? 0 : fd;

    IoStripe cur{};
    int inflight = 0;
    uint64_t last_q_ns = 0;
    uint64_t last_act_ns = now_ns();

    auto prep_tok = [&](io_uring_sqe* sqe, int tid) {
      const UringTok& tk = toks[tid];
      if (tk.is_write) {
        if (ln.fixed_bufs)
          ring->prep_write_fixed(sqe, target_fd, tk.ptr, tk.len, tk.file_off, tk.buf_idx, (uint64_t)tid, sqe_flags);
        else
          ring->prep_write(sqe, target_fd, tk.ptr, tk.len, tk.file_off, (uint64_t)tid, sqe_flags);
      } else {
        if (ln.fixed_bufs)
          ring->prep_read_fixed(sqe, target_fd, tk.ptr, tk.len, tk.file_off, tk.buf_idx, (uint64_t)tid, sqe_flags);
        else
          ring->prep_read(sqe, target_fd, tk.ptr, tk.len, tk.file_off, (uint64_t)tid, sqe_flags);
      }
    };

    for (;;) {
      bool did = false;

      // 1. Lane 0 polls pending GPU D2H events and converts ready WriteJobs into stripes.
      if (lane_id == 0 && poll_write_events(&last_q_ns, inflight)) did = true;

      // 2. Reap any ready CQEs from shared memory before prepping new SQEs.
      const unsigned ready = ring->cq_ready();
      if (ready > 0) {
        did = true;
        for (unsigned i = 0; i < ready; ++i) {
          const io_uring_cqe& cqe = ring->cqe(i);
          const int tid = (int)cqe.user_data;
          UringTok& tk = toks[tid];
          --inflight;
          if (cqe.res < 0) {
            const int err = -cqe.res;
            if (err == EINTR || err == EAGAIN) {
              retry_q.push_back(tid);
              continue;
            }
            die("spill: io_uring %s %u bytes at %zu of %s: %s", tk.is_write ? "write" : "read", tk.len, tk.file_off,
                path.c_str(), std::strerror(err));
          }
          if (cqe.res == 0) {
            die("spill: io_uring %s %u bytes at %zu of %s: %s", tk.is_write ? "write" : "read", tk.len, tk.file_off,
                path.c_str(), tk.is_write ? "zero bytes written" : "end of file");
          }
          const unsigned got = (unsigned)cqe.res;
          if (tk.is_write) {
            WriteJobSlot& j = jobs[tk.owner];
            const size_t prev = j.rem.fetch_sub(got, std::memory_order_acq_rel);
            if (got < tk.len) {
              tk.ptr += got;
              tk.file_off += got;
              tk.len -= got;
              retry_q.push_back(tid);
              continue;
            }
            tk.active = false;
            free_toks.push_back(tid);
            if (prev == got) complete_write_job(tk.owner);
          } else {
            ReadSlot& rs = rslots[tk.owner];
            const size_t prev = rs.rem.fetch_sub(got, std::memory_order_acq_rel);
            if (got < tk.len) {
              tk.ptr += got;
              tk.file_off += got;
              tk.len -= got;
              retry_q.push_back(tid);
              continue;
            }
            tk.active = false;
            free_toks.push_back(tid);
            if (prev == got) rs.state.store(kRReadDone, std::memory_order_release);
          }
        }
        ring->cq_advance(ready);
      }

      // 3. Re-submit retries and fill SQEs from cur / stripe_q up to queue depth.
      while (!retry_q.empty()) {
        const int tid = retry_q.back();
        const int cap = toks[tid].is_write ? max_w_qd : max_r_qd;
        if (inflight >= cap) break;
        io_uring_sqe* sqe = ring->sqe();
        if (!sqe) break;
        retry_q.pop_back();
        prep_tok(sqe, tid);
        ++inflight;
        did = true;
      }

      for (;;) {
        if (cur.bytes == 0) {
          const int max_any = std::max(max_w_qd, max_r_qd);
          if (inflight >= max_any || free_toks.empty()) break;
          if (!stripe_q.pop(&cur)) break;
        }
        const int cap = cur.is_write ? max_w_qd : max_r_qd;
        if (inflight >= cap || free_toks.empty()) break;
        io_uring_sqe* sqe = ring->sqe();
        if (!sqe) break;

        const size_t slice_rem = kIovSlice - (cur.buf_off % kIovSlice);
        const unsigned clen = (unsigned)std::min({chunk_bytes, (size_t)cur.bytes, slice_rem});
        const int tid = free_toks.back();
        free_toks.pop_back();

        uint8_t* ptr = cur.is_write ? (stage.ptr + cur.buf_off) : (rbuf_pool.ptr + cur.buf_off);
        const unsigned bidx = cur.is_write ? (unsigned)(cur.buf_off / kIovSlice)
                                           : (n_stage_iov + (unsigned)(cur.buf_off / kIovSlice));
        toks[tid] = UringTok{true, cur.is_write, cur.owner, ptr, bidx, cur.file_off, clen};
        prep_tok(sqe, tid);

        cur.buf_off += clen;
        cur.file_off += clen;
        cur.bytes -= clen;
        ++inflight;
        did = true;
      }

      // 4. Submit queued SQEs and decide whether to block for CQEs, poll GPU events, spin, or futex-sleep.
      const bool gpu_pending = (lane_id == 0 && w_poll_idx < w_push_idx.load(std::memory_order_acquire));
      const unsigned q_sqes = ring->sq_queued();
      if (q_sqes > 0) {
        if (gpu_pending || cur.bytes > 0 || !stripe_q.empty() || ring->cq_ready() > 0) {
          ring->submit(0);
        } else {
          ring->submit(1);
        }
        last_act_ns = now_ns();
        continue;
      }

      if (did) {
        last_act_ns = now_ns();
        continue;
      }

      if (inflight > 0) {
        if (ring->cq_ready() > 0) continue;
        if (gpu_pending) {
          if (uring_flag_mode != 0) ring->poll();
          cpu_relax();
          continue;
        }
        ring->submit(1);
        last_act_ns = now_ns();
        continue;
      }

      if (gpu_pending) {
        cpu_relax();
        continue;
      }

      if (cur.bytes > 0 || !stripe_q.empty()) continue;

      if (stop.load(std::memory_order_acquire) &&
          (lane_id != 0 || w_poll_idx == w_push_idx.load(std::memory_order_acquire))) {
        break;
      }

      if (now_ns() - last_act_ns < kIdleSpinNs) {
        cpu_relax();
        continue;
      }

      const uint32_t v = wake_seq.load(std::memory_order_seq_cst);
      sleeping_lanes.fetch_add(1, std::memory_order_seq_cst);
      const bool no_gpu = (lane_id != 0 || w_poll_idx == w_push_idx.load(std::memory_order_seq_cst));
      if (!stop.load(std::memory_order_seq_cst) && stripe_q.empty() && no_gpu) {
        syscall(SYS_futex, &wake_seq, FUTEX_WAIT_PRIVATE, v, nullptr, nullptr, 0);
      }
      sleeping_lanes.fetch_sub(1, std::memory_order_seq_cst);
    }
  }
};

SpillFile::SpillFile(const std::string& base, size_t bytes, size_t staging, bool reuse)
    : impl_(std::make_unique<Impl>()) {
  CUDA_CHECK(cudaGetDevice(&impl_->cuda_dev));
  const size_t cut = base.rfind('/');
  const std::string dir = cut == std::string::npos ? "." : base.substr(0, cut);
  mkdirs(dir);
  struct stat ds;
  if (stat(dir.c_str(), &ds) == 0 && ds.st_uid == getuid() && (ds.st_mode & 077)) chmod(dir.c_str(), 0700);
  path_ = base + ".spill";
  impl_->path = path_;
  size_ = bytes / kPoolGrain * kPoolGrain;
  if (reuse) {
    impl_->fd = open(path_.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_DIRECT);
    if (impl_->fd < 0 && errno == EINVAL) direct_ = false, impl_->fd = open(path_.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    struct stat fs;
    if (impl_->fd < 0 || fstat(impl_->fd, &fs) != 0 || !S_ISREG(fs.st_mode) || fs.st_uid != getuid() ||
        (fs.st_mode & 0777) != 0600 || (size_t)fs.st_size != size_) {
      unlink((base + ".index").c_str());
      die("spill: cannot reuse %s, which changed since it was checked", path_.c_str());
    }
  } else {
    unlink(path_.c_str());
    impl_->fd = open(path_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_DIRECT, 0600);
    if (impl_->fd < 0 && errno == EINVAL) {
      direct_ = false;
      impl_->fd = open(path_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    }
    if (impl_->fd < 0) die("spill: open %s: %s", path_.c_str(), std::strerror(errno));
    const int e = posix_fallocate(impl_->fd, 0, (off_t)size_);
    if (e) die("spill: reserving %.1f GiB for %s: %s", size_ / 1073741824.0, path_.c_str(), std::strerror(e));
  }
  impl_->direct = direct_;

  const int want_uring = env_int("DSGB10_SPILL_URING", 1, 0, 1);
  impl_->want_uring_init = want_uring;
  impl_->num_lanes = want_uring ? env_int("DSGB10_SPILL_THREADS", 1, 1, 8) : 1;
  impl_->write_qd = env_int("DSGB10_SPILL_QD", 32, 1, 128);
  impl_->read_qd = env_int("DSGB10_SPILL_READ_QD", 32, 1, 128);
  impl_->uring_flag_mode = env_int("DSGB10_SPILL_URING_FLAGS", 0, 0, 3);
  impl_->sort_reads = env_int("DSGB10_SPILL_SORT_READ", 1, 0, 1) != 0;
  impl_->quiet = env_int("DSGB10_SPILL_QUIET", 0, 0, 1) != 0;

  const int chunk_kb = env_int("DSGB10_SPILL_CHUNK_KB", 512, 64, 4096);
  impl_->chunk_bytes = ((size_t)chunk_kb * 1024u + kPoolGrain - 1) / kPoolGrain * kPoolGrain;
  const int stripe_kb = env_int("DSGB10_SPILL_STRIPE_KB", 4096, 64, 16384);
  impl_->stripe_bytes = std::max(impl_->chunk_bytes,
                                 ((size_t)stripe_kb * 1024u + impl_->chunk_bytes - 1) / impl_->chunk_bytes *
                                     impl_->chunk_bytes);
  impl_->first_split_bytes = std::max<size_t>(512ull << 10, impl_->chunk_bytes);

  if (const int smib = env_int("DSGB10_SPILL_STAGING_MIB", 0, 0, 4096); smib > 0) staging = (size_t)smib << 20;
  staging = std::max<size_t>(staging / kPoolGrain * kPoolGrain, 2 * kReadBuf);

  impl_->stage = alloc_pinned_huge(staging);
  impl_->stage_pool.size = staging;
  impl_->stage_pool.free.emplace(0, staging);

  const size_t rpool_bytes = (size_t)kReadBufs * kReadBuf;
  impl_->rbuf_pool = alloc_pinned_huge(rpool_bytes);
  for (int i = 0; i < kReadBufs; ++i) {
    impl_->rslots[i].ptr = impl_->rbuf_pool.ptr + (size_t)i * kReadBuf;
    impl_->rslots[i].pool_off = (size_t)i * kReadBuf;
    CUDA_CHECK(cudaEventCreateWithFlags(&impl_->rslots[i].rev, cudaEventDisableTiming));
  }

  for (size_t off = 0; off < impl_->stage.bytes; off += kIovSlice) {
    impl_->iovs.push_back(iovec{impl_->stage.ptr + off, std::min(kIovSlice, impl_->stage.bytes - off)});
  }
  impl_->n_stage_iov = (unsigned)impl_->iovs.size();
  for (size_t off = 0; off < impl_->rbuf_pool.bytes; off += kIovSlice) {
    impl_->iovs.push_back(iovec{impl_->rbuf_pool.ptr + off, std::min(kIovSlice, impl_->rbuf_pool.bytes - off)});
  }

  impl_->wev_free.reserve(Impl::kInitWriteEvents);
  for (int i = 0; i < Impl::kInitWriteEvents; ++i) {
    cudaEvent_t e = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    impl_->wev_free.push_back(e);
  }

  impl_->timer_storage.resize(Impl::kInitTimers);
  impl_->timer_free.reserve(Impl::kInitTimers);
  for (int i = 0; i < Impl::kInitTimers; ++i) {
    CUDA_CHECK(cudaEventCreate(&impl_->timer_storage[i].pre));
    CUDA_CHECK(cudaEventCreate(&impl_->timer_storage[i].start));
    CUDA_CHECK(cudaEventCreate(&impl_->timer_storage[i].end));
    impl_->timer_free.push_back(&impl_->timer_storage[i]);
  }

  slots_ = size_ / kPoolGrain;
  CUDA_CHECK(cudaHostAlloc(&sums_, 2 * slots_ * sizeof(uint64_t), cudaHostAllocDefault));

  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  const bool have_aff = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
  const std::vector<int> pref_cpus = parse_cpu_list("DSGB10_SPILL_CPUS");
  std::vector<int> valid_cpus;
  for (int c : pref_cpus) {
    if (!have_aff || CPU_ISSET(c, &allowed)) valid_cpus.push_back(c);
  }

  impl_->lanes.resize(impl_->num_lanes);
  for (int i = 0; i < impl_->num_lanes; ++i) {
    if (!valid_cpus.empty()) impl_->lanes[i].cpu = valid_cpus[(size_t)i % valid_cpus.size()];
    impl_->lanes[i].th = std::thread([p = impl_.get(), i] { p->run_lane(i); });
  }
  {
    std::unique_lock<std::mutex> l(impl_->mu);
    impl_->cv.wait(l, [&] { return impl_->lanes_init_done == impl_->num_lanes; });
    bool all_ok = want_uring != 0;
    for (int i = 0; i < impl_->num_lanes; ++i) {
      if (!impl_->lanes[i].init_ok) all_ok = false;
    }
    if (all_ok) {
      uring_on_ = true;
      impl_->uring_on = true;
    } else {
      for (int i = 0; i < impl_->num_lanes; ++i) impl_->lanes[i].ring.reset();
      impl_->num_lanes = 1;
    }
    impl_->lanes_init_done = -1;
  }
  impl_->cv.notify_all();
}

SpillFile::~SpillFile() {
  impl_->stop.store(true, std::memory_order_seq_cst);
  impl_->wake_lanes();
  for (auto& ln : impl_->lanes) {
    if (ln.th.joinable()) ln.th.join();
  }
  // Destroy io_uring instances before unregistering/unmapping pinned buffers.
  for (auto& ln : impl_->lanes) ln.ring.reset();

  for (int i = 0; i < kReadBufs; ++i) {
    if (impl_->rslots[i].rev) {
      if (impl_->rslots[i].rev_pending) cudaEventSynchronize(impl_->rslots[i].rev);
      cudaEventDestroy(impl_->rslots[i].rev);
    }
  }
  for (cudaEvent_t e : impl_->wev_free) {
    if (e) cudaEventDestroy(e);
  }
  for (FlushTimer& tm : impl_->timer_storage) {
    if (tm.pre) cudaEventDestroy(tm.pre);
    if (tm.start) cudaEventDestroy(tm.start);
    if (tm.end) cudaEventDestroy(tm.end);
  }

  free_pinned_huge(impl_->rbuf_pool);
  free_pinned_huge(impl_->stage);
  if (sums_) cudaFreeHost(sums_);
  if (impl_->fd >= 0) close(impl_->fd);
  if (!keep_) unlink(path_.c_str());
}

void SpillFile::begin(cudaStream_t st) {
  if (impl_->cur_timer && impl_->cur_timer->has_pre) return;
  if (!impl_->cur_timer) {
    std::lock_guard<std::mutex> l(impl_->mu);
    impl_->cur_timer = impl_->take_timer_locked();
  }
  if (impl_->cur_timer) {
    impl_->cur_timer->has_pre = true;
    CUDA_CHECK(cudaEventRecord(impl_->cur_timer->pre, st));
  }
}

uint64_t SpillFile::write(const void* src, size_t bytes, size_t off, cudaStream_t st) {
  const size_t n = Pool::round(bytes);
  if (off + n > size_) die("spill: a write of %zu bytes at %zu past the file's %zu", n, off, size_);

  const bool first_of_batch = !impl_->has_unflushed;
  const bool do_split = first_of_batch && impl_->uring_on && n > impl_->first_split_bytes * 2;
  const uint64_t need_slots = do_split ? 2 : 1;

  size_t at = Pool::kNone;
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  for (;;) {
    {
      std::lock_guard<std::mutex> l(impl_->mu);
      const uint64_t live_jobs = impl_->w_push_idx.load(std::memory_order_relaxed) - impl_->w_retire_idx;
      if (live_jobs + need_slots < Impl::kJobCap) at = impl_->stage_pool.take_off(n);
      if (at != Pool::kNone) {
        ev0 = impl_->take_wev_locked();
        if (do_split) ev1 = impl_->take_wev_locked();
        if (first_of_batch && !impl_->cur_timer) impl_->cur_timer = impl_->take_timer_locked();
        break;
      }
    }
    flush(st);
    std::unique_lock<std::mutex> l(impl_->mu);
    impl_->cv.wait(l, [&] {
      const uint64_t live_jobs = impl_->w_push_idx.load(std::memory_order_relaxed) - impl_->w_retire_idx;
      return (live_jobs + need_slots < Impl::kJobCap) &&
             (impl_->w_retire_idx == impl_->w_push_idx.load(std::memory_order_relaxed) ||
              impl_->stage_pool.largest() >= n);
    });
    if (impl_->w_retire_idx == impl_->w_push_idx.load(std::memory_order_relaxed) && impl_->stage_pool.largest() < n)
      die("spill: %zu bytes do not fit the staging buffer", n);
  }

  const uint64_t this_seq = ++impl_->seq;
  if (first_of_batch) {
    impl_->has_unflushed = true;
    impl_->first_unflushed_seq = this_seq;
    if (impl_->cur_timer) {
      impl_->cur_timer->t0 = now_s();
      impl_->cur_timer->batch_bytes = 0;
      CUDA_CHECK(cudaEventRecord(impl_->cur_timer->start, st));
    }
  }
  if (impl_->cur_timer) impl_->cur_timer->batch_bytes += n;

  uint64_t pidx = impl_->w_push_idx.load(std::memory_order_relaxed);
  if (do_split) {
    // Split the first page's D2H copy so NVMe starts DMA after the first 512 KiB (~8 us) instead of 3.5 MiB (~60 us).
    const size_t n0 = impl_->first_split_bytes;
    const size_t n1 = n - n0;
    const uint8_t* s8 = static_cast<const uint8_t*>(src);

    CUDA_CHECK(cudaMemcpyAsync(impl_->stage.ptr + at, s8, n0, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaEventRecord(ev0, st));
    WriteJobSlot& j0 = impl_->jobs[pidx & Impl::kJobMask];
    j0.seq = 0;
    j0.stage_at = at;
    j0.file_off = off;
    j0.bytes = n0;
    j0.ev = ev0;
    j0.st = st;
    j0.done = false;
    j0.rem.store(n0, std::memory_order_relaxed);

    CUDA_CHECK(cudaMemcpyAsync(impl_->stage.ptr + at + n0, s8 + n0, n1, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaEventRecord(ev1, st));
    WriteJobSlot& j1 = impl_->jobs[(pidx + 1) & Impl::kJobMask];
    j1.seq = this_seq;
    j1.stage_at = at + n0;
    j1.file_off = off + n0;
    j1.bytes = n1;
    j1.ev = ev1;
    j1.st = st;
    j1.done = false;
    j1.rem.store(n1, std::memory_order_relaxed);

    impl_->w_push_idx.store(pidx + 2, std::memory_order_release);
  } else {
    CUDA_CHECK(cudaMemcpyAsync(impl_->stage.ptr + at, src, n, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaEventRecord(ev0, st));
    WriteJobSlot& j = impl_->jobs[pidx & Impl::kJobMask];
    j.seq = this_seq;
    j.stage_at = at;
    j.file_off = off;
    j.bytes = n;
    j.ev = ev0;
    j.st = st;
    j.done = false;
    j.rem.store(n, std::memory_order_relaxed);

    impl_->w_push_idx.store(pidx + 1, std::memory_order_release);
  }

  if (first_of_batch || impl_->sleeping_lanes.load(std::memory_order_relaxed) > 0) impl_->wake_lanes();
  return this_seq;
}

void SpillFile::flush(cudaStream_t st) {
  if (!impl_->has_unflushed) return;
  impl_->has_unflushed = false;
  FlushTimer* tm = impl_->cur_timer;
  impl_->cur_timer = nullptr;
  if (tm) {
    CUDA_CHECK(cudaEventRecord(tm->end, st));
    std::lock_guard<std::mutex> l(impl_->mu);
    impl_->flush_logs.push_back(FlushLogReq{impl_->seq, tm});
    impl_->drain_flush_logs_locked();
  }
  impl_->wake_lanes();
}

void SpillFile::wait(uint64_t seq) {
  if (impl_->has_unflushed && seq >= impl_->first_unflushed_seq)
    die("spill: waiting for write %llu before its flush", (unsigned long long)seq);
  std::unique_lock<std::mutex> l(impl_->mu);
  impl_->cv.wait(l, [&] { return impl_->done >= seq; });
}

void SpillFile::sync() {
  if (impl_->has_unflushed) die("spill: a sync with writes not yet flushed");
  wait(impl_->seq);
  if (fdatasync(impl_->fd) != 0) die("spill: fdatasync %s: %s", path_.c_str(), std::strerror(errno));
}

void SpillFile::read(void* dst, size_t bytes, size_t off, cudaStream_t st) {
  if (uring_on_) {
    const ReadReq req{dst, bytes, off};
    read_batch(&req, 1, st);
    return;
  }
  const size_t n = Pool::round(bytes);
  if (n > kReadBuf || off + n > size_) die("spill: a read of %zu bytes at %zu", n, off);
  const int b = impl_->rnext;
  impl_->rnext = (impl_->rnext + 1) % kReadBufs;
  ReadSlot& rs = impl_->rslots[b];
  if (rs.rev_pending) {
    CUDA_CHECK(cudaEventSynchronize(rs.rev));
    rs.rev_pending = false;
  }
  io_all(false, impl_->fd, rs.ptr, n, off, path_);
  CUDA_CHECK(cudaMemcpyAsync(dst, rs.ptr, n, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaEventRecord(rs.rev, st));
  rs.rev_pending = true;
  rs.state.store(kRFree, std::memory_order_relaxed);
  if (!direct_) posix_fadvise(impl_->fd, (off_t)off, (off_t)n, POSIX_FADV_DONTNEED);
}

void SpillFile::read_batch(const ReadReq* reqs, size_t n, cudaStream_t st,
                           void (*on_copied)(void* ctx, size_t idx), void* ctx) {
  if (n == 0) return;
  if (!uring_on_) {
    for (size_t i = 0; i < n; ++i) {
      read(reqs[i].dst, reqs[i].bytes, reqs[i].off, st);
      if (on_copied) on_copied(ctx, i);
    }
    return;
  }

  std::vector<size_t> order(n);
  for (size_t i = 0; i < n; ++i) order[i] = i;
  if (impl_->sort_reads && n > 1) {
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return reqs[a].off < reqs[b].off; });
  }

  std::vector<IoStripe> stripe_batch;
  stripe_batch.reserve(64);
  size_t next_ord = 0;
  int active_reading = 0;

  while (next_ord < n || active_reading > 0) {
    bool did = false;

    // 1. Immediately enqueue H2D cudaMemcpyAsync for any slots whose NVMe reads finished.
    for (int i = 0; i < kReadBufs; ++i) {
      ReadSlot& rs = impl_->rslots[i];
      if (rs.state.load(std::memory_order_acquire) == kRReadDone) {
        const size_t ridx = rs.req_idx;
        const size_t tn = rs.total_n;
        CUDA_CHECK(cudaMemcpyAsync(reqs[ridx].dst, rs.ptr, tn, cudaMemcpyHostToDevice, st));
        if (on_copied) on_copied(ctx, ridx);
        CUDA_CHECK(cudaEventRecord(rs.rev, st));
        rs.rev_pending = true;
        if (!direct_) posix_fadvise(impl_->fd, (off_t)reqs[ridx].off, (off_t)tn, POSIX_FADV_DONTNEED);
        rs.state.store(kRCopying, std::memory_order_relaxed);
        --active_reading;
        did = true;
      }
    }
    if (next_ord == n && active_reading == 0) break;

    // 2. Assign pending requests to free or H2D-completed slots without blocking while NVMe is active.
    stripe_batch.clear();
    while (next_ord < n) {
      int b = -1;
      for (int i = 0; i < kReadBufs; ++i) {
        const int cand = (impl_->rnext + i) % kReadBufs;
        ReadSlot& rs = impl_->rslots[cand];
        const uint8_t st_val = rs.state.load(std::memory_order_relaxed);
        if (st_val == kRFree) {
          if (rs.rev_pending) {
            const cudaError_t ce = cudaEventQuery(rs.rev);
            if (ce == cudaErrorNotReady) {
              rs.state.store(kRCopying, std::memory_order_relaxed);
              continue;
            }
            CUDA_CHECK(ce);
            rs.rev_pending = false;
          }
          b = cand;
          impl_->rnext = (cand + 1) % kReadBufs;
          break;
        }
        if (st_val == kRCopying) {
          if (!rs.rev_pending) {
            rs.state.store(kRFree, std::memory_order_relaxed);
            b = cand;
            impl_->rnext = (cand + 1) % kReadBufs;
            break;
          }
          const cudaError_t ce = cudaEventQuery(rs.rev);
          if (ce == cudaSuccess) {
            rs.rev_pending = false;
            rs.state.store(kRFree, std::memory_order_relaxed);
            b = cand;
            impl_->rnext = (cand + 1) % kReadBufs;
            break;
          }
          if (ce != cudaErrorNotReady) CUDA_CHECK(ce);
        }
      }

      if (b < 0) {
        if (active_reading == 0) {
          // All slots are still in H2D copy and no NVMe read is active: wait for rnext slot's H2D copy.
          ReadSlot& rs = impl_->rslots[impl_->rnext];
          if (rs.rev_pending) {
            CUDA_CHECK(cudaEventSynchronize(rs.rev));
            rs.rev_pending = false;
          }
          rs.state.store(kRFree, std::memory_order_relaxed);
          continue;
        }
        break;
      }

      const size_t ridx = order[next_ord++];
      const size_t rn = Pool::round(reqs[ridx].bytes);
      if (rn == 0) {
        if (on_copied) on_copied(ctx, ridx);
        did = true;
        continue;
      }
      if (rn > kReadBuf || reqs[ridx].off + rn > size_)
        die("spill: a batch read of %zu bytes at %zu", rn, reqs[ridx].off);

      ReadSlot& rs = impl_->rslots[b];
      rs.req_idx = ridx;
      rs.total_n = rn;
      rs.rem.store(rn, std::memory_order_relaxed);
      rs.state.store(kRReading, std::memory_order_release);
      ++active_reading;
      did = true;

      size_t off = 0;
      while (off < rn) {
        const size_t p_off = rs.pool_off + off;
        const size_t slice_rem = kIovSlice - (p_off % kIovSlice);
        const size_t slen = std::min({impl_->stripe_bytes, rn - off, slice_rem});
        stripe_batch.push_back(IoStripe{false, (uint32_t)b, p_off, reqs[ridx].off + off, (uint32_t)slen});
        off += slen;
      }
    }

    if (!stripe_batch.empty()) {
      impl_->stripe_q.push_batch(stripe_batch.data(), stripe_batch.size());
      impl_->wake_lanes();
    }

    if (!did) cpu_relax();
  }

  // Mark remaining kRCopying slots as kRFree (with rev_pending=true still guarding reuse until H2D finishes).
  for (int i = 0; i < kReadBufs; ++i) {
    if (impl_->rslots[i].state.load(std::memory_order_relaxed) == kRCopying) {
      impl_->rslots[i].state.store(kRFree, std::memory_order_relaxed);
    }
  }
}

}  // namespace model::detail
