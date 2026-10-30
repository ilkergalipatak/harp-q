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

namespace harpq::native_runtime {
namespace {
using Json = nlohmann::json;
constexpr std::uint64_t kMaxInteger = std::numeric_limits<std::int64_t>::max();
void Require(bool value, const char* message) {
  if (!value) { throw ContainerError(message); }
}
std::uint64_t UInt(const Json& value) {
  Require(value.is_number_integer(), "expected an integer");
  Require(value.is_number_unsigned() || value.get<std::int64_t>() >= 0, "negative integer");
  const auto result = value.get<std::uint64_t>();
  Require(result <= kMaxInteger, "integer exceeds supported extent range");
  return result;
}
std::string Text(const Json& value) {
  Require(value.is_string(), "expected a string");
  auto result = value.get<std::string>();
  Require(!result.empty() && result.find('\0') == std::string::npos, "empty or NUL-containing identifier");
  return result;
}
std::uint64_t Multiply(std::uint64_t a, std::uint64_t b) {
  Require(b == 0 || a <= kMaxInteger / b, "geometry overflow");
  return a * b;
}
std::uint64_t Add(std::uint64_t a, std::uint64_t b) {
  Require(a <= kMaxInteger - b, "extent overflow");
  return a + b;
}
std::string Digest(const Json& value) {
  auto digest = Text(value);
  Require(digest.size() == 64, "invalid SHA-256 length");
  for (auto& c : digest) {
    if (c >= 'A' && c <= 'F') { c += 'a' - 'A'; }
    Require((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'), "invalid SHA-256 hex");
  }
  return digest;
}
void CheckIntegerPrecision(const std::string& encoded) {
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
Json Parse(const std::string& encoded) {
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
void Object(const Json& value) { Require(value.is_object(), "expected a JSON object"); }
bool Stable(const struct stat& a, const struct stat& b) {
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
File OpenChild(int directory, const std::string& name, bool missing_ok = false) {
  Require(name.find('/') == std::string::npos && name != "." && name != "..", "unsafe child filename");
  File file(openat(directory, name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
  if (file.fd < 0 && errno == ENOENT && missing_ok) { return file; }
  Require(file.fd >= 0, "cannot open container file (missing, symlink or access error)");
  Require(fstat(file.fd, &file.identity) == 0 && S_ISREG(file.identity.st_mode) && file.identity.st_size >= 0,
          "container child is not a regular file");
  return file;
}
void Read(const File& file, std::uint64_t offset, std::uint8_t* data, std::size_t size) {
  Require(offset <= file.size() && size <= file.size() - offset, "read outside file extent");
  std::size_t done = 0;
  while (done < size) {
    const auto count = pread(file.fd, data + done, size - done, static_cast<off_t>(offset + done));
    if (count < 0 && errno == EINTR) { continue; }
    Require(count > 0, "short or failed container read");
    done += static_cast<std::size_t>(count);
  }
}
std::string ReadMetadata(const File& file, std::size_t limit) {
  Require(file.size() <= limit, "metadata size limit exceeded");
  std::string bytes(file.size(), '\0');
  Read(file, 0, reinterpret_cast<std::uint8_t*>(bytes.data()), bytes.size());
  file.Unchanged();
  return bytes;
}
void VerifyHash(const File& file, const std::string& expected) {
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
std::uint32_t Le(const std::string& bytes, std::size_t offset, std::size_t width) {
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
std::string PackName(int stage) {
  return stage == -1 ? "boot.pack" : stage == 0 ? "base.pack" : "refine-" + std::to_string(stage) + ".pack";
}
struct Record { Json value; int stage; std::string id, pack; std::uint64_t offset, length; };
}  // namespace

struct ContainerReader::Impl {
  std::string manifest;
  std::vector<std::string> records;
  std::vector<ContainerPack> packs;
  std::vector<File> files;
  std::vector<ContainerMatrix> matrices;
};

ContainerReader::ContainerReader(const std::string& directory, ContainerLimits limits)
    : impl_(std::make_unique<Impl>()) {
  try {
    Require(directory.find('\0') == std::string::npos, "NUL-containing directory");
    File root(open(directory.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW));
    Require(root.fd >= 0, "cannot open container directory");
    auto manifest_file = OpenChild(root.fd, "manifest.json");
    impl_->manifest = ReadMetadata(manifest_file, limits.manifest_bytes);
    const auto manifest = Parse(impl_->manifest);
    Object(manifest);
    Require(Text(manifest.at("format")) == "harpq-container" && UInt(manifest.at("format_version")) == 1,
            "unsupported container format/version");
    Require(UInt(manifest.at("alignment")) == 4096, "unsupported packet alignment");
    Object(manifest.at("metadata"));
    const auto& index_info = manifest.at("index");
    Require(Text(index_info.at("name")) == "index.bin", "noncanonical index name");
    auto index_file = OpenChild(root.fd, "index.bin");
    Require(index_file.size() == UInt(index_info.at("size")) && index_file.size() <= limits.index_bytes,
            "index size mismatch or limit exceeded");
    VerifyHash(index_file, Digest(index_info.at("sha256")));
    const auto bytes = ReadMetadata(index_file, limits.index_bytes);
    Require(bytes.size() >= 16 && bytes.compare(0, 8, "HARPQIDX") == 0 &&
            Le(bytes, 8, 2) == 1 && Le(bytes, 10, 2) == 0, "invalid index header");
    const auto count = Le(bytes, 12, 4);
    Require(count <= limits.records && count == UInt(manifest.at("packet_count")), "invalid packet count");
    std::vector<Record> records;
    std::set<std::string> ids, pack_names{"boot.pack"};
    std::map<std::string, std::vector<std::size_t>> groups;
    std::size_t cursor = 16;
    const std::set<std::string> fields{"crc32c", "dependencies", "id", "length", "metadata", "offset", "optional", "pack", "stage"};
    for (std::size_t i = 0; i < count; ++i) {
      const auto length = Le(bytes, cursor, 4);
      cursor += 4;
      Require(length <= 16 * 1024 * 1024 && length <= bytes.size() - cursor, "invalid index record length");
      impl_->records.push_back(bytes.substr(cursor, length));
      cursor += length;
      auto record = Parse(impl_->records.back());
      Object(record);
      std::set<std::string> actual_fields;
      for (const auto& item : record.items()) { actual_fields.insert(item.key()); }
      Require(actual_fields == fields, "invalid index fields");
      const auto id = Text(record.at("id"));
      Require(ids.insert(id).second, "duplicate packet ID");
      const auto& raw_stage = record.at("stage");
      const int stage = raw_stage.is_number_integer() && !raw_stage.is_number_unsigned() &&
                        raw_stage.get<std::int64_t>() == -1 ? -1 : static_cast<int>(std::min<std::uint64_t>(UInt(raw_stage), 4));
      Require(stage <= 3, "native reader supports boot and progressive stages 0..3 only");
      const auto pack = Text(record.at("pack"));
      Require(pack == PackName(stage), "noncanonical pack name");
      pack_names.insert(pack);
      const auto offset = UInt(record.at("offset"));
      const auto payload = UInt(record.at("length"));
      Require(offset % 4096 == 0 && payload > 0 && payload <= limits.packet_bytes, "invalid packet extent or limit");
      static_cast<void>(Add(offset, payload));
      Require(UInt(record.at("crc32c")) <= 0xffffffffULL, "invalid CRC32C");
      Require(record.at("optional").is_boolean(), "invalid optional flag");
      Require(record.at("dependencies").is_array(), "invalid dependencies");
      Object(record.at("metadata"));
      if (stage == -1) { Require(record.at("dependencies").empty(), "boot dependency forbidden"); }
      else { groups[Text(record.at("metadata").at("matrix_id"))].push_back(i); }
      records.push_back({std::move(record), stage, id, pack, offset, payload});
    }
    Require(cursor == bytes.size(), "trailing index bytes");
    const auto& packs = manifest.at("packs");
    Require(packs.is_array() && packs.size() <= limits.packs, "invalid pack array or limit");
    std::map<std::string, std::size_t> pack_indices;
    std::vector<std::string> pack_digests;
    for (const auto& pack : packs) {
      const auto name = Text(pack.at("name"));
      Require(pack_names.count(name) && !pack_indices.count(name), "invalid or duplicate manifest pack");
      const auto size = UInt(pack.at("size"));
      const auto digest = Digest(pack.at("sha256"));
      bool optional = name != "boot.pack";
      std::vector<const Record*> extents;
      for (const auto& record : records) {
        if (record.pack == name) { optional = optional && record.value.at("optional").get<bool>(); extents.push_back(&record); }
      }
      std::sort(extents.begin(), extents.end(), [](auto* a, auto* b) { return a->offset < b->offset; });
      std::uint64_t end = 0;
      for (const auto* record : extents) {
        Require(record->offset >= end && Add(record->offset, record->length) <= size, "overlapping or out-of-bounds extent");
        end = record->offset + record->length;
      }
      auto file = OpenChild(root.fd, name, optional);
      if (file.fd >= 0) {
        Require(file.size() == size, "pack size mismatch");
      }
      pack_indices[name] = impl_->packs.size();
      impl_->packs.push_back({name, size, file.fd >= 0});
      impl_->files.push_back(std::move(file));
      pack_digests.push_back(digest);
    }
    Require(pack_indices.size() == pack_names.size(), "manifest pack set mismatch");
    for (auto& [id, group] : groups) {
      std::sort(group.begin(), group.end(), [&](auto a, auto b) { return records[a].stage < records[b].stage; });
      const auto& base = records[group.front()].value.at("metadata");
      Require(Text(base.at("codec")) == "harpq-progressive-stage" && UInt(base.at("codec_version")) == 1 &&
              Text(base.at("scale_dtype")) == "float16-le", "unsupported matrix codec");
      const auto original = Shape<2>(base.at("original_shape"));
      const auto padded = Shape<2>(base.at("padded_shape"));
      const auto tile = Shape<2>(base.at("tile_shape"));
      const auto group_size = UInt(base.at("group_size"));
      Require(group_size > 0 && tile[1] % group_size == 0 && padded[0] >= original[0] && padded[1] >= original[1] &&
              padded[0] % tile[0] == 0 && padded[1] % tile[1] == 0, "invalid matrix geometry");
      ContainerMatrix matrix;
      matrix.id = id;
      matrix.geometry = {original[0], original[1], padded[0], padded[1], tile[0], tile[1], group_size};
      matrix.scale_shape = {padded[0] / tile[0], padded[1] / tile[1], tile[0], tile[1] / group_size};
      matrix.code_bytes = Add(Multiply(padded[0], padded[1]), 3) / 4;
      matrix.total_stage_count = UInt(base.at("total_stage_count"));
      Require(matrix.total_stage_count >= group.size() && matrix.total_stage_count <= 4, "invalid stage count");
      std::uint64_t scales = 1;
      for (auto dimension : matrix.scale_shape) { scales = Multiply(scales, dimension); }
      Require(matrix.code_bytes <= 0xffffffffULL && scales <= 0xffffffffULL, "stage codec count overflow");
      const auto logical = Add(Add(20, matrix.code_bytes), Multiply(2, scales));
      const auto physical = Add(logical, 4095) / 4096 * 4096;
      bool available = true;
      for (std::size_t stage = 0; stage < group.size(); ++stage) {
        const auto& record = records[group[stage]];
        const auto& metadata = record.value.at("metadata");
        Require(record.stage == static_cast<int>(stage) && record.id == id + ":stage:" + std::to_string(stage) &&
                UInt(metadata.at("stage_index")) == stage, "invalid stage identity or noncontiguous chain");
        Require(record.value.at("optional").get<bool>() == (stage > 0), "invalid stage optionality");
        Json dependencies = Json::array();
        if (stage > 0) { dependencies.push_back(id + ":stage:" + std::to_string(stage - 1)); }
        Require(record.value.at("dependencies") == dependencies, "invalid matrix dependency chain");
        for (const auto* key : {"codec", "codec_version", "matrix_id", "total_stage_count", "original_shape",
                               "padded_shape", "tile_shape", "group_size", "scale_dtype", "code_bytes", "user"}) {
          Require(metadata.at(key) == base.at(key), "matrix stage metadata disagreement");
        }
        Require(Shape<4>(metadata.at("scale_shape")) == matrix.scale_shape &&
                UInt(metadata.at("code_bytes")) == matrix.code_bytes && record.length == logical,
                "matrix payload size/scale shape mismatch");
        const auto pack_index = pack_indices.at(record.pack);
        const auto& pack = impl_->packs[pack_index];
        available = available && pack.available;
        Require(stage != 0 || available, "required base missing");
        matrix.stages.push_back({pack_index,
            {record.id, record.offset, static_cast<std::size_t>(logical), static_cast<std::size_t>(physical),
             static_cast<std::uint32_t>(UInt(record.value.at("crc32c"))),
             stage == 0 ? PacketRequirement::kRequired : PacketRequirement::kOptional},
            available, physical <= pack.size - record.offset});
      }
      impl_->matrices.push_back(std::move(matrix));
    }
    // Do not scan weight files until the complete metadata graph is valid.
    for (std::size_t i = 0; i < impl_->files.size(); ++i) {
      if (impl_->files[i].fd >= 0) { VerifyHash(impl_->files[i], pack_digests[i]); }
    }
  } catch (const Json::exception& error) {
    // Parser diagnostics can contain raw invalid UTF-8 or attacker-controlled text.
    throw ContainerError("invalid container JSON (error " + std::to_string(error.id) + ")");
  }
}
ContainerReader::~ContainerReader() = default;
ContainerReader::ContainerReader(ContainerReader&&) noexcept = default;
ContainerReader& ContainerReader::operator=(ContainerReader&&) noexcept = default;
const std::vector<ContainerMatrix>& ContainerReader::matrices() const { return impl_->matrices; }
const std::vector<ContainerPack>& ContainerReader::packs() const { return impl_->packs; }
const std::string& ContainerReader::manifest_json() const { return impl_->manifest; }
const std::vector<std::string>& ContainerReader::record_json() const { return impl_->records; }
const ContainerMatrix& ContainerReader::matrix(const std::string& id) const {
  const auto found = std::find_if(impl_->matrices.begin(), impl_->matrices.end(), [&](const auto& matrix) { return matrix.id == id; });
  Require(found != impl_->matrices.end(), "unknown matrix ID");
  return *found;
}
std::vector<std::uint8_t> ContainerReader::ReadStage(const std::string& id, std::size_t stage) const {
  const auto& selected = matrix(id);
  Require(stage < selected.stages.size() && selected.stages[stage].available, "unavailable matrix stage");
  const auto& descriptor = selected.stages[stage];
  const auto& file = impl_->files[descriptor.pack_index];
  file.Unchanged();
  std::vector<std::uint8_t> bytes(descriptor.request.logical_bytes);
  Read(file, descriptor.request.file_offset, bytes.data(), bytes.size());
  file.Unchanged();
  Require(Crc32c(bytes) == descriptor.request.expected_crc32c, "packet CRC32C mismatch");
  return bytes;
}
std::string ContainerReader::DirectPackPath(std::size_t index) const {
  Require(index < impl_->files.size(), "invalid pack index");
  impl_->files[index].Unchanged();
#ifdef __linux__
  return "/proc/self/fd/" + std::to_string(impl_->files[index].fd);
#else
  throw ContainerError("direct pack descriptor reopening requires Linux /proc/self/fd");
#endif
}
}  // namespace harpq::native_runtime
