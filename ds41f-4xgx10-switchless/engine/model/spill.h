// The session store's disk tier (state.cu): one file per rank, preallocated, that evicted sessions'
// blocks are written to and read back from. Writes leave the model's stream through pinned staging: each
// copy to staging is queued on the stream with a lightweight event and handed at once to persistent
// io_uring worker lanes, overlapping NVMe DMA writes with the remaining GPU D2H copies. Batch reads sort
// requests by LBA offset and stream fixed-buffer io_uring reads across multiple NVMe hardware queues
// while overlapping H2D copies on the caller's stream. Offsets and sizes are multiples of 64 KiB (the
// store's grain), so the file is opened O_DIRECT and the page cache stays out of it. Each block's
// checksum, taken on the device before it goes out and after it comes back (state.cu), lives in pinned
// memory by its offset. A planned stop keeps the file for the next start (state.cu, "kept sessions"):
// its sessions' blocks stay where they are, and the next run opens it as it is.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include <cuda_runtime.h>

#include "engram/uring.h"
#include "model/state.h"

namespace model::detail {

class SpillFile {
 public:
  static constexpr int kReadBufs = 24;
  struct ReadReq {
    void* dst;
    size_t bytes;
    size_t off;
  };
  // <base>.spill of `bytes`, with `staging` bytes of pinned memory for writes in flight; its directory
  // made (mode 0700: kept sessions are conversations). An earlier run's file is removed first, unless
  // `reuse`: then it is opened as it is (checked before: state.cu kept_check). Dies when the directory or
  // the file cannot be made.
  SpillFile(const std::string& base, size_t bytes, size_t staging, bool reuse);
  // Waits for the writes in flight, then removes the file (unless keep()).
  ~SpillFile();
  SpillFile(const SpillFile&) = delete;
  SpillFile& operator=(const SpillFile&) = delete;

  // `bytes` of device memory at src to the file at `off`, after the work queued on st so far. Waits
  // while staging is full. Returns the write's number (wait() for it).
  uint64_t write(const void* src, size_t bytes, size_t off, cudaStream_t st);
  // Marks st before the work that precedes the next writes (their checksums), to time it apart.
  void begin(cudaStream_t st);
  // Finalizes the batch of writes queued since the last flush for timing/wait accounting.
  void flush(cudaStream_t st);
  // Until write `seq` is in the file.
  void wait(uint64_t seq);
  // Every write so far in the file and on the disk (fdatasync): before a planned stop's index.
  void sync();
  // The file stays when this is destroyed: a planned stop kept sessions in it.
  void keep() { keep_ = true; }
  // `bytes` of the file at `off` to device memory at dst, queued on st (the read itself is done when
  // this returns; its buffer is read again only after the copy).
  void read(void* dst, size_t bytes, size_t off, cudaStream_t st);
  // Pipelined batch read (multi-queue io_uring READ_FIXED when available, overlapping NVMe reads with
  // H2D copies and optional per-block on_copied callbacks on st; graceful fallback to pread otherwise).
  void read_batch(const ReadReq* reqs, size_t n, cudaStream_t st,
                  void (*on_copied)(void* ctx, size_t idx) = nullptr, void* ctx = nullptr);

  // The checksum slot of the block at file offset `off`: as it went out, or as it came back.
  uint64_t* sum(size_t off, bool back) { return sums_ + (back ? slots_ : 0) + off / kPoolGrain; }

  const std::string& path() const { return path_; }
  size_t size() const { return size_; }
  bool direct() const { return direct_; }
  bool using_uring() const { return uring_on_; }

 private:
  struct Impl;
  std::string path_;
  size_t size_ = 0;
  bool direct_ = true;
  bool keep_ = false;
  bool uring_on_ = false;
  uint64_t* sums_ = nullptr;  // pinned: 2 x slots_, out then back
  size_t slots_ = 0;
  std::unique_ptr<Impl> impl_;
};

}  // namespace model::detail
