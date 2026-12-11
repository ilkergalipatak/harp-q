#ifndef HARPQ_PLATFORM_IO_HPP_
#define HARPQ_PLATFORM_IO_HPP_

// Cross-platform unbuffered/direct file I/O (Linux O_DIRECT <-> Windows FILE_FLAG_NO_BUFFERING),
// 4096-byte aligned host memory allocation, process RSS reporting, and SSE4.2 CPUID detection.

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#include <malloc.h>
#if defined(_M_X64) || defined(_M_IX86)
#include <intrin.h>
#include <nmmintrin.h>
#endif
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/resource.h>
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <nmmintrin.h>
#endif
#endif

namespace harpq::platform {

#if defined(_WIN32)
using DirectFile = HANDLE;
inline DirectFile InvalidDirectFile() noexcept { return INVALID_HANDLE_VALUE; }
inline bool IsValidDirectFile(DirectFile f) noexcept {
  return f != INVALID_HANDLE_VALUE && f != nullptr;
}
#else
using DirectFile = int;
inline constexpr DirectFile InvalidDirectFile() noexcept { return -1; }
inline bool IsValidDirectFile(DirectFile f) noexcept { return f >= 0; }
#endif

inline int LastIoErrorCode() noexcept {
#if defined(_WIN32)
  return static_cast<int>(::GetLastError());
#else
  return errno;
#endif
}

inline DirectFile OpenDirectReadOnly(const std::string& path) noexcept {
#if defined(_WIN32)
  HANDLE h = ::CreateFileA(
      path.c_str(),
      GENERIC_READ,
      FILE_SHARE_READ,
      nullptr,
      OPEN_EXISTING,
      FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
      nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    // Fallback for filesystems that do not allow FILE_FLAG_NO_BUFFERING.
    h = ::CreateFileA(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED,
        nullptr);
  }
  return h;
#elif defined(__linux__)
  int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
  if (fd < 0 && errno == EINVAL) {
    fd = ::open(path.c_str(), O_RDONLY);
  }
  return fd;
#else
  int fd = ::open(path.c_str(), O_RDONLY);
#if defined(F_NOCACHE)
  if (fd >= 0) {
    ::fcntl(fd, F_NOCACHE, 1);
  }
#endif
  return fd;
#endif
}

inline void CloseDirectFile(DirectFile& f) noexcept {
  if (!IsValidDirectFile(f)) return;
#if defined(_WIN32)
  ::CloseHandle(f);
#else
  ::close(f);
#endif
  f = InvalidDirectFile();
}

inline std::uint64_t FileSizeBytes(const std::string& path) {
  std::error_code ec;
  const auto sz = std::filesystem::file_size(std::filesystem::path(path), ec);
  if (ec) {
    throw std::runtime_error("missing or unreadable file: " + path);
  }
  return static_cast<std::uint64_t>(sz);
}

inline void* AlignedAlloc(std::size_t alignment, std::size_t size) noexcept {
  if (size == 0) size = alignment;
#if defined(_WIN32)
  return ::_aligned_malloc(size, alignment);
#else
  void* ptr = nullptr;
  if (::posix_memalign(&ptr, alignment, size) != 0) {
    return nullptr;
  }
  return ptr;
#endif
}

inline void AlignedFree(void* ptr) noexcept {
  if (ptr == nullptr) return;
#if defined(_WIN32)
  ::_aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

#if defined(_WIN32)
namespace detail {
struct ThreadOverlappedEvent {
  HANDLE ev = nullptr;
  ThreadOverlappedEvent() noexcept { ev = ::CreateEventA(nullptr, TRUE, FALSE, nullptr); }
  ~ThreadOverlappedEvent() noexcept {
    if (ev != nullptr) ::CloseHandle(ev);
  }
  ThreadOverlappedEvent(const ThreadOverlappedEvent&) = delete;
  ThreadOverlappedEvent& operator=(const ThreadOverlappedEvent&) = delete;
};

inline HANDLE GetThreadEvent() noexcept {
  thread_local ThreadOverlappedEvent holder;
  return holder.ev;
}
}  // namespace detail
#endif

inline bool PreadExactAligned(DirectFile f, void* dst, std::size_t nbytes, std::uint64_t offset) noexcept {
  auto* out = static_cast<std::uint8_t*>(dst);
  std::size_t done = 0;
#if defined(_WIN32)
  HANDLE ev = detail::GetThreadEvent();
  if (ev == nullptr) return false;
  // Cap per-ReadFile chunk to 64 MiB (4096-byte aligned, safely within DWORD range).
  constexpr std::size_t kMaxChunk = 64ULL * 1024ULL * 1024ULL;
  while (done < nbytes) {
    const std::size_t rem = nbytes - done;
    const DWORD to_read = static_cast<DWORD>(rem < kMaxChunk ? rem : kMaxChunk);
    const std::uint64_t cur_off = offset + done;
    ::ResetEvent(ev);
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFULL);
    ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
    ov.hEvent = ev;
    DWORD got = 0;
    BOOL ok = ::ReadFile(f, out + done, to_read, &got, &ov);
    if (!ok) {
      if (::GetLastError() != ERROR_IO_PENDING) {
        return false;
      }
      if (!::GetOverlappedResult(f, &ov, &got, TRUE)) {
        return false;
      }
    }
    if (got == 0) return false;
    done += static_cast<std::size_t>(got);
  }
  return true;
#else
  while (done < nbytes) {
    const ssize_t r = ::pread(
        f,
        out + done,
        nbytes - done,
        static_cast<off_t>(offset + done));
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    done += static_cast<std::size_t>(r);
  }
  return true;
#endif
}

inline void PreadExactOrThrow(DirectFile f, void* dst, std::size_t nbytes, std::uint64_t offset) {
  if (!PreadExactAligned(f, dst, nbytes, offset)) {
    throw std::runtime_error(
        "Direct pread failed (offset=" + std::to_string(offset) +
        ", nbytes=" + std::to_string(nbytes) +
        ", err=" + std::to_string(LastIoErrorCode()) + ")");
  }
}

inline void PreadExactOrExit(DirectFile f, void* dst, std::size_t nbytes, std::uint64_t offset) {
  if (!PreadExactAligned(f, dst, nbytes, offset)) {
    std::fprintf(
        stderr,
        "Direct pread failed (off=%llu, nbytes=%zu, err=%d)\n",
        static_cast<unsigned long long>(offset),
        nbytes,
        LastIoErrorCode());
    std::exit(1);
  }
}

inline double ReadPeakRssGb() noexcept {
#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS pmc{};
  if (::GetProcessMemoryInfo(::GetCurrentProcess(), &pmc, sizeof(pmc))) {
    return static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0 * 1024.0);
  }
  return 0.0;
#elif defined(__linux__)
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("VmHWM:", 0) == 0) {
      std::istringstream iss(line.substr(6));
      double kb = 0.0;
      iss >> kb;
      return kb / (1024.0 * 1024.0);
    }
  }
  return 0.0;
#elif defined(__APPLE__)
  struct rusage ru {};
  if (::getrusage(RUSAGE_SELF, &ru) == 0) {
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0 * 1024.0);
  }
  return 0.0;
#else
  return 0.0;
#endif
}

inline double ReadCurrentRssGb() noexcept {
#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS pmc{};
  if (::GetProcessMemoryInfo(::GetCurrentProcess(), &pmc, sizeof(pmc))) {
    return static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0 * 1024.0);
  }
  return 0.0;
#elif defined(__linux__)
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("VmRSS:", 0) == 0) {
      std::istringstream iss(line.substr(6));
      double kb = 0.0;
      iss >> kb;
      return kb / (1024.0 * 1024.0);
    }
  }
  return 0.0;
#else
  return ReadPeakRssGb();
#endif
}

inline bool CpuSupportsSse42() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  int regs[4] = {0, 0, 0, 0};
  __cpuid(regs, 1);
  return (regs[2] & (1 << 20)) != 0;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
  return __builtin_cpu_supports("sse4.2") != 0;
#else
  return false;
#endif
}

}  // namespace harpq::platform

#endif  // HARPQ_PLATFORM_IO_HPP_
