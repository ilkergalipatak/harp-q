// Link only into the explicit research build. Observe the actual single-read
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
  if (entry.opcode != IORING_OP_READ || flags < 0 || !(flags & O_DIRECT) ||
      fstat(entry.fd, &st) || !S_ISREG(st.st_mode)) std::abort();
  const auto offset = static_cast<uint64_t>(entry.off);
  const auto size = entry.len;
  const int submitted = __real_io_uring_submit(ring);
  if (submitted == 1 && std::fprintf(stderr, "harpq_extent %" PRIuMAX " %" PRIuMAX " %" PRIu64 " %u\n",
                                     static_cast<uintmax_t>(st.st_dev), static_cast<uintmax_t>(st.st_ino),
                                     offset, size) < 0) std::abort();
  return submitted;
}
