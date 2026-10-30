#pragma once
// Private immutable-file/JSON safety shared by the v1 and v2 readers.
#include "harpq/native/container_reader.hpp"
#include "nlohmann/json.hpp"
#include "picosha2/picosha2.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <utility>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>


namespace harpq::native_runtime::container_internal {
using Json = nlohmann::json;
constexpr std::uint64_t kMaxInteger = std::numeric_limits<std::int64_t>::max();
inline void Require(bool value, const char* message) {
  if (!value) { throw ContainerError(message); }
}
inline std::uint64_t UInt(const Json& value) {
  Require(value.is_number_integer(), "expected an integer");
  Require(value.is_number_unsigned() || value.get<std::int64_t>() >= 0, "negative integer");
  const auto result = value.get<std::uint64_t>();
  Require(result <= kMaxInteger, "integer exceeds supported extent range");
  return result;
}
inline std::string Text(const Json& value) {
  Require(value.is_string(), "expected a string");
  auto result = value.get<std::string>();
  Require(!result.empty() && result.find('\0') == std::string::npos, "empty or NUL-containing identifier");
  return result;
}
inline std::uint64_t Multiply(std::uint64_t a, std::uint64_t b) {
  Require(b == 0 || a <= kMaxInteger / b, "geometry overflow");
  return a * b;
}
inline std::uint64_t Add(std::uint64_t a, std::uint64_t b) {
  Require(a <= kMaxInteger - b, "extent overflow");
  return a + b;
}
inline std::string Digest(const Json& value) {
  auto digest = Text(value);
  Require(digest.size() == 64, "invalid SHA-256 length");
  for (auto& c : digest) {
    if (c >= 'A' && c <= 'F') { c += 'a' - 'A'; }
    Require((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'), "invalid SHA-256 hex");
  }
  return digest;
}
inline void CheckIntegerPrecision(const std::string& encoded) {
  // The JSON library otherwise converts overflowing integer tokens to double.
  // Reject that conversion rather than silently changing preserved metadata.
  bool quoted = false, escaped = false;
  for (std::size_t i = 0; i < encoded.size(); ++i) {
    const char c = encoded[i];
    if (quoted) {
      if (escaped) { escaped = false; }
      else if (c == '\\') { escaped = true; }
      else if (c == '"') { quoted = false; }
      continue;
    }
    if (c == '"') { quoted = true; continue; }
    if (c != '-' && (c < '0' || c > '9')) { continue; }
    const auto start = i;
    while (i + 1 < encoded.size() && std::string("0123456789+-.eE").find(encoded[i + 1]) != std::string::npos) { ++i; }
    const auto token = encoded.substr(start, i - start + 1);
    if (token.find_first_of(".eE") != std::string::npos) { continue; }
    std::from_chars_result parsed;
    if (token.front() == '-') {
      std::int64_t value = 0;
      parsed = std::from_chars(token.data(), token.data() + token.size(), value);
    } else {
      std::uint64_t value = 0;
      parsed = std::from_chars(token.data(), token.data() + token.size(), value);
    }
    Require(parsed.ec == std::errc{} && parsed.ptr == token.data() + token.size(), "unsupported JSON integer precision");
  }
}
inline Json Parse(const std::string& encoded) {
  CheckIntegerPrecision(encoded);
  std::vector<std::set<std::string>> keys;
  return Json::parse(encoded, [&](int depth, Json::parse_event_t event, Json& value) {
    Require(depth <= 64, "JSON nesting limit exceeded");
    if (event == Json::parse_event_t::object_start) { keys.emplace_back(); }
    if (event == Json::parse_event_t::key) {
      Require(keys.back().insert(value.get<std::string>()).second, "duplicate JSON key");
    }
    if (event == Json::parse_event_t::object_end) { keys.pop_back(); }
    if (value.is_number_float()) { Require(std::isfinite(value.get<double>()), "nonfinite JSON number"); }
    return true;
  });
}
inline void Object(const Json& value) { Require(value.is_object(), "expected a JSON object"); }
inline bool Stable(const struct stat& a, const struct stat& b) {
  if (a.st_dev != b.st_dev || a.st_ino != b.st_ino || a.st_size != b.st_size) { return false; }
#ifdef __APPLE__
  return a.st_mtimespec.tv_sec == b.st_mtimespec.tv_sec && a.st_mtimespec.tv_nsec == b.st_mtimespec.tv_nsec &&
         a.st_ctimespec.tv_sec == b.st_ctimespec.tv_sec && a.st_ctimespec.tv_nsec == b.st_ctimespec.tv_nsec;
#else
  return a.st_mtim.tv_sec == b.st_mtim.tv_sec && a.st_mtim.tv_nsec == b.st_mtim.tv_nsec &&
         a.st_ctim.tv_sec == b.st_ctim.tv_sec && a.st_ctim.tv_nsec == b.st_ctim.tv_nsec;
#endif
}
struct File final {
  int fd = -1;
  struct stat identity{};
  File() = default;
  explicit File(int descriptor) : fd(descriptor) {}
  ~File() { if (fd >= 0) { close(fd); } }
  File(const File&) = delete;
  File& operator=(const File&) = delete;
  File(File&& other) noexcept : fd(std::exchange(other.fd, -1)), identity(other.identity) {}
  void Unchanged() const {
    struct stat current{};
    Require(fd >= 0 && fstat(fd, &current) == 0 && Stable(identity, current), "file changed after validation");
  }
  std::uint64_t size() const { return static_cast<std::uint64_t>(identity.st_size); }
};
inline File OpenChild(int directory, const std::string& name, bool missing_ok = false) {
  Require(name.find('/') == std::string::npos && name != "." && name != "..", "unsafe child filename");
  File file(openat(directory, name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
  if (file.fd < 0 && errno == ENOENT && missing_ok) { return file; }
  Require(file.fd >= 0, "cannot open container file (missing, symlink or access error)");
  Require(fstat(file.fd, &file.identity) == 0 && S_ISREG(file.identity.st_mode) && file.identity.st_size >= 0,
          "container child is not a regular file");
  return file;
}
inline void Read(const File& file, std::uint64_t offset, std::uint8_t* data, std::size_t size) {
  Require(offset <= file.size() && size <= file.size() - offset, "read outside file extent");
  std::size_t done = 0;
  while (done < size) {
    const auto count = pread(file.fd, data + done, size - done, static_cast<off_t>(offset + done));
    if (count < 0 && errno == EINTR) { continue; }
    Require(count > 0, "short or failed container read");
    done += static_cast<std::size_t>(count);
  }
}
inline std::string ReadMetadata(const File& file, std::size_t limit) {
  Require(file.size() <= limit, "metadata size limit exceeded");
  std::string bytes(file.size(), '\0');
  Read(file, 0, reinterpret_cast<std::uint8_t*>(bytes.data()), bytes.size());
  file.Unchanged();
  return bytes;
}
inline void VerifyHash(const File& file, const std::string& expected) {
  picosha2::hash256_one_by_one hasher;
  std::array<std::uint8_t, 65536> buffer{};
  for (std::uint64_t offset = 0; offset < file.size();) {
    const auto count = static_cast<std::size_t>(std::min<std::uint64_t>(buffer.size(), file.size() - offset));
    Read(file, offset, buffer.data(), count);
    hasher.process(buffer.begin(), buffer.begin() + count);
    offset += count;
  }
  hasher.finish();
  Require(picosha2::get_hash_hex_string(hasher) == expected, "SHA-256 mismatch");
  file.Unchanged();
}
inline std::uint32_t Le(const std::string& bytes, std::size_t offset, std::size_t width) {
  Require(offset <= bytes.size() && width <= bytes.size() - offset, "truncated index header");
  std::uint32_t result = 0;
  for (std::size_t i = 0; i < width; ++i) { result |= std::uint32_t(static_cast<unsigned char>(bytes[offset + i])) << (8 * i); }
  return result;
}
template <std::size_t N>
std::array<std::size_t, N> Shape(const Json& value) {
  Require(value.is_array() && value.size() == N, "invalid shape rank");
  std::array<std::size_t, N> shape{};
  for (std::size_t i = 0; i < N; ++i) {
    shape[i] = UInt(value[i]);
    Require(shape[i] > 0, "zero shape dimension");
  }
  return shape;
}
inline std::string PackName(int stage) {
  return stage == -1 ? "boot.pack" : stage == 0 ? "base.pack" : "refine-" + std::to_string(stage) + ".pack";
}
}  // namespace harpq::native_runtime::container_internal
