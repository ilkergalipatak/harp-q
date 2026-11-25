// Link only into the explicit research build. Observe the actual read
// SQE, not the scheduler's predictions. No paths, payloads or addresses logged.
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <liburing.h>
#include <sys/stat.h>

extern "C" int __real_io_uring_submit(io_uring*);
extern "C" int __wrap_io_uring_submit(io_uring* ring) {
  auto& sq = ring->sq;
  if (ring->flags != 0 || sq.sqe_tail - sq.sqe_head != 1) std::abort();
  const auto& entry = sq.sqes[sq.sqe_head & sq.ring_mask];
  struct stat st {};
  const int flags = fcntl(entry.fd, F_GETFL);
  const bool vectored = entry.opcode == IORING_OP_READV;
  if ((!vectored && entry.opcode != IORING_OP_READ) || flags < 0 || !(flags & O_DIRECT) ||
      fstat(entry.fd, &st) || !S_ISREG(st.st_mode)) std::abort();
  const auto offset = static_cast<uint64_t>(entry.off);
  uint64_t size = entry.len;
  if (vectored) {
    if (!entry.len || entry.len > 4) std::abort();
    const auto* vectors = reinterpret_cast<const iovec*>(entry.addr);
    size = 0;
    for (unsigned i = 0; i < entry.len; ++i) size += vectors[i].iov_len;
    if (!size || size > (1u << 20)) std::abort();
  }
  const int submitted = __real_io_uring_submit(ring);
  if (submitted == 1 && std::fprintf(stderr, "%s %" PRIuMAX " %" PRIuMAX " %" PRIu64 " %" PRIu64 "\n",
                                     vectored ? "harpq_readv" : "harpq_extent",
                                     static_cast<uintmax_t>(st.st_dev), static_cast<uintmax_t>(st.st_ino),
                                     offset, size) < 0) std::abort();
  return submitted;
}
