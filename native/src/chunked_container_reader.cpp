#include "harpq/native/chunked_container_reader.hpp"
#include "container_file_internal.hpp"

namespace harpq::native_runtime {
using namespace container_internal;
#if defined(HARPQ_FAST_EAGER_SHA)
namespace container_internal { void VerifyFastPack(const File& file,const std::string& expected); }
#endif
const char* ChunkedContainerReader::EagerPackHashBackend() noexcept {
#if defined(HARPQ_FAST_EAGER_SHA)
  return "openssl";
#else
  return "portable";
#endif
}
namespace {
void Fields(const Json& value, std::initializer_list<const char*> names) {
  Object(value);
  Require(value.size() == names.size(), "invalid v2 fields");
  for (const auto* name : names) { Require(value.contains(name), "missing v2 field"); }
}
std::string PacketId(const std::string& id, std::size_t chunk, std::size_t stage) {
  return id + ":chunk:" + std::to_string(chunk) + ":stage:" + std::to_string(stage);
}
}
struct ChunkedContainerReader::Impl {
  std::string manifest;
  std::vector<std::string> records;
  std::vector<ChunkedMatrix> matrices;
  std::map<std::string, std::size_t> indices;
  std::vector<ContainerPack> packs;
  std::vector<File> files;
};

ChunkedContainerReader::ChunkedContainerReader(const std::string& directory, ContainerLimits limits,
                                             std::optional<std::string> pin)
    : impl_(std::make_unique<Impl>()) {
  static_assert(sizeof(std::size_t) >= 8, "v2 native reader requires a 64-bit host");
  try {
    Require(directory.find('\0') == std::string::npos, "NUL-containing directory");
    File root(open(directory.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW));
    Require(root.fd >= 0, "cannot open container directory");
    auto manifest_file = OpenChild(root.fd, "manifest.json");
    impl_->manifest = ReadMetadata(manifest_file, limits.manifest_bytes);
    const auto manifest = Parse(impl_->manifest);
    Fields(manifest, {"format", "format_version", "alignment", "index", "packet_count", "packs", "matrices", "metadata"});
    Require(Text(manifest.at("format")) == "harpq-container" && UInt(manifest.at("format_version")) == 2 &&
            UInt(manifest.at("alignment")) == 4096, "unsupported v2 format/version/alignment");
    Object(manifest.at("metadata"));
    const auto count = UInt(manifest.at("packet_count"));
    Require(count > 0 && count <= limits.records, "invalid packet count");
    std::string table;
    if (pin) {
      const auto size = Add(44, Multiply(32, count));
      auto file = OpenChild(root.fd, "demand.sha256");
      Require(file.size() == size, "invalid demand table size");
      table = ReadMetadata(file, size);
      Require(picosha2::hash256_hex_string(table) == *pin, "demand table SHA-256 mismatch");
      const auto* raw = reinterpret_cast<const std::uint8_t*>(table.data());
      const auto embedded = picosha2::bytes_to_hex_string(raw+8, raw+40);
      Require(table.compare(0,8,"HQSHA001") == 0 && Le(table,40,4) == count &&
              embedded == picosha2::hash256_hex_string(impl_->manifest), "invalid demand table binding");
    }
    const auto& catalog = manifest.at("matrices");
    Require(catalog.is_array() && !catalog.empty() && catalog.size() <= count, "invalid matrix catalog");
    std::uint64_t base_count = 0;
    for (const auto& entry : catalog) {
      Fields(entry, {"id", "original_shape", "padded_shape", "tile_shape", "group_size",
                     "total_stage_count", "chunk_tile_columns", "user"});
      ChunkedMatrix matrix;
      matrix.id = Text(entry.at("id"));
      Require(impl_->indices.emplace(matrix.id, impl_->matrices.size()).second, "duplicate matrix ID");
      const auto original = Shape<2>(entry.at("original_shape"));
      const auto padded = Shape<2>(entry.at("padded_shape"));
      Require(Shape<2>(entry.at("tile_shape")) == std::array<std::size_t, 2>{128, 128}, "v2 tile must be 128x128");
      Require(padded[0] == Add(original[0], 127) / 128 * 128 &&
              padded[1] == Add(original[1], 127) / 128 * 128, "invalid minimal padding");
      static_cast<void>(Multiply(padded[0], padded[1]));
      const auto group = UInt(entry.at("group_size"));
      Require(group > 0 && group <= 128 && 128 % group == 0, "invalid group size");
      matrix.total_stage_count = UInt(entry.at("total_stage_count"));
      Require(matrix.total_stage_count > 0 && matrix.total_stage_count <= 4, "invalid stage count");
      matrix.chunk_tile_columns = UInt(entry.at("chunk_tile_columns"));
      const auto columns = padded[1] / 128;
      const auto width = matrix.chunk_tile_columns;
      Require(width > 0 && width <= columns, "invalid chunk width");
      const auto per_row = Add(columns, width - 1) / width;
      const auto chunks = Multiply(padded[0] / 128, per_row);
      base_count = Add(base_count, chunks);
      Require(base_count <= count, "catalog coverage exceeds packet count");
      Object(entry.at("user"));
      matrix.geometry = {original[0], original[1], padded[0], padded[1], 128, 128, group};
      for (std::size_t i = 0; i < chunks; ++i) {
        ContainerChunk chunk;
        chunk.index = i;
        chunk.row_offset = i / per_row * 128;
        const auto col = i % per_row * width;
        const auto tiles = std::min<std::uint64_t>(width, columns - col);
        chunk.column_offset = col * 128;
        chunk.geometry = {std::min<std::size_t>(128, original[0] - chunk.row_offset),
                          std::min<std::size_t>(tiles * 128, original[1] - chunk.column_offset),
                          128, tiles * 128, 128, 128, group};
        chunk.scale_shape = {1, tiles, 128, 128 / group};
        chunk.code_bytes = Multiply(4096, tiles);
        const auto scales = Multiply(Multiply(tiles, 128), 128 / group);
        Require(chunk.code_bytes <= 0xffffffffULL && scales <= 0xffffffffULL, "chunk codec count overflow");
        const auto logical = Add(Add(20, chunk.code_bytes), Multiply(2, scales));
        Require(Add(logical, 4095) / 4096 * 4096 <= limits.packet_bytes, "chunk packet resource limit");
        matrix.chunks.push_back(std::move(chunk));
      }
      impl_->matrices.push_back(std::move(matrix));
    }
    const auto& info = manifest.at("index");
    Fields(info, {"name", "size", "sha256"});
    Require(Text(info.at("name")) == "index.bin", "noncanonical index name");
    auto index_file = OpenChild(root.fd, "index.bin");
    Require(index_file.size() == UInt(info.at("size")) && index_file.size() <= limits.index_bytes, "index size/limit");
    VerifyHash(index_file, Digest(info.at("sha256")));
    const auto bytes = ReadMetadata(index_file, limits.index_bytes);
    Require(bytes.size() >= 16 && bytes.compare(0, 8, "HARPQIDX") == 0 && Le(bytes, 8, 2) == 2 &&
            Le(bytes, 10, 2) == 0 && Le(bytes, 12, 4) == count, "invalid v2 index header");
    const auto& packs = manifest.at("packs");
    Require(packs.is_array() && packs.size() <= limits.packs, "invalid pack list/limit");
    std::map<std::string, std::size_t> pack_indices;
    std::vector<std::string> digests;
    for (const auto& pack : packs) {
      Fields(pack, {"name", "size", "sha256"});
      const auto name = Text(pack.at("name"));
      Require(name == "boot.pack" || name == "base.pack" || name == "refine-1.pack" ||
              name == "refine-2.pack" || name == "refine-3.pack", "noncanonical pack name");
      Require(pack_indices.emplace(name, impl_->packs.size()).second, "duplicate pack name");
      const auto size = UInt(pack.at("size"));
      Require(size % 4096 == 0 && (name != "boot.pack" || size == 0), "v2 padded pack/empty boot required");
      impl_->packs.push_back({name, size, false});
      digests.push_back(Digest(pack.at("sha256")));
    }
    std::size_t cursor = 16;
    std::set<std::string> used_packs{"boot.pack"};
    std::vector<std::vector<std::pair<std::uint64_t, std::uint64_t>>> extents(packs.size());
    for (std::size_t i = 0; i < count; ++i) {
      const auto length = Le(bytes, cursor, 4);
      cursor += 4;
      Require(length <= 16 * 1024 * 1024 && length <= bytes.size() - cursor, "invalid index record length");
      impl_->records.push_back(bytes.substr(cursor, length));
      cursor += length;
      const auto record = Parse(impl_->records.back());
      Fields(record, {"id", "stage", "pack", "offset", "length", "crc32c", "dependencies", "optional", "metadata"});
      const auto& meta = record.at("metadata");
      Fields(meta, {"codec", "codec_version", "matrix_id", "stage_index", "chunk_index", "tile_row",
                    "tile_column", "tile_count", "scale_dtype", "scale_shape", "code_bytes", "user"});
      const auto name = Text(meta.at("matrix_id"));
      const auto found = impl_->indices.find(name);
      Require(found != impl_->indices.end(), "unknown matrix ID");
      auto& matrix = impl_->matrices[found->second];
      const auto stage = UInt(record.at("stage")), index = UInt(meta.at("chunk_index"));
      Require(stage < matrix.total_stage_count && index < matrix.chunks.size(), "invalid stage/chunk index");
      auto& chunk = matrix.chunks[index];
      Require(!chunk.stages[stage], "duplicate chunk coverage");
      Require(Text(record.at("id")) == PacketId(name, index, stage) && UInt(meta.at("stage_index")) == stage,
              "invalid chunk identity");
      Require(Text(meta.at("codec")) == "harpq-progressive-chunk" && UInt(meta.at("codec_version")) == 1 &&
              Text(meta.at("scale_dtype")) == "float16-le", "invalid chunk codec");
      Require(UInt(meta.at("tile_row")) == chunk.row_offset / 128 && UInt(meta.at("tile_column")) == chunk.column_offset / 128 &&
              UInt(meta.at("tile_count")) == chunk.scale_shape[1] && Shape<4>(meta.at("scale_shape")) == chunk.scale_shape &&
              UInt(meta.at("code_bytes")) == chunk.code_bytes, "chunk geometry mismatch");
      Object(meta.at("user"));
      Require(record.at("optional").is_boolean() && record.at("optional").get<bool>() == (stage > 0), "invalid optional flag");
      Json dependencies = Json::array();
      if (stage > 0) { dependencies.push_back(PacketId(name, index, stage - 1)); }
      Require(record.at("dependencies") == dependencies, "invalid chunk dependency");
      const auto pack = Text(record.at("pack"));
      Require(pack == PackName(stage) && pack_indices.count(pack), "invalid stage pack");
      used_packs.insert(pack);
      const auto pack_index = pack_indices.at(pack);
      const auto logical = Add(Add(20, chunk.code_bytes), Multiply(2, Multiply(chunk.scale_shape[1], 128 * (128 / chunk.geometry.group_size))));
      const auto physical = Add(logical, 4095) / 4096 * 4096;
      const auto offset = UInt(record.at("offset")), crc = UInt(record.at("crc32c"));
      Require(offset % 4096 == 0 && UInt(record.at("length")) == logical && crc <= 0xffffffffULL, "invalid chunk extent/CRC");
      Require(Add(offset, physical) <= impl_->packs[pack_index].size, "chunk outside physical pack extent");
      extents[pack_index].emplace_back(offset, offset + physical);
      chunk.stages[stage] = ContainerStage{pack_index, {PacketId(name, index, stage), offset, logical, physical,
          static_cast<std::uint32_t>(crc), stage == 0 ? PacketRequirement::kRequired : PacketRequirement::kOptional}, false, true};
      if (pin) {
        auto& digest = chunk.stages[stage]->request.physical_sha256.emplace();
        std::copy_n(table.data()+44+32*i, digest.size(), digest.begin());
      }
    }
    Require(cursor == bytes.size() && used_packs.size() == pack_indices.size() && pack_indices.count("boot.pack"),
            "trailing index or invalid pack set");
    for (std::size_t i=0; i<extents.size(); ++i) {
      auto& ranges = extents[i];
      std::sort(ranges.begin(), ranges.end());
      std::uint64_t end = 0;
      for (const auto& range : ranges) {
        Require(pin ? range.first == end : range.first >= end, "invalid chunk coverage");
        end = range.second;
      }
      if (pin) Require(end == impl_->packs[i].size, "incomplete authenticated pack coverage");
    }
    // Graph admission precedes any scan of weight packs.
    for (const auto& matrix : impl_->matrices) {
      for (const auto& chunk : matrix.chunks) {
        Require(chunk.stages[0].has_value(), "missing required base coverage");
        for (std::size_t stage = 1; stage < matrix.total_stage_count; ++stage) {
          Require(!chunk.stages[stage] || chunk.stages[stage - 1], "orphan residual chunk");
        }
      }
    }
    for (std::size_t i = 0; i < impl_->packs.size(); ++i) {
      auto& pack = impl_->packs[i];
      auto file = OpenChild(root.fd, pack.name, pack.name != "boot.pack" && pack.name != "base.pack");
      pack.available = file.fd >= 0;
      if (pack.available) {
        Require(file.size() == pack.size, "pack size mismatch");
        if (!pin) {
#if defined(HARPQ_FAST_EAGER_SHA)
          VerifyFastPack(file,digests[i]);
#else
          VerifyHash(file,digests[i]);
#endif
        }
      }
      impl_->files.push_back(std::move(file));
    }
    for (auto& matrix : impl_->matrices) {
      for (auto& chunk : matrix.chunks) {
        bool available = true;
        for (auto& stage : chunk.stages) {
          available = available && stage && impl_->packs[stage->pack_index].available;
          if (stage) { stage->available = available; }
        }
      }
    }
    manifest_file.Unchanged();
    index_file.Unchanged();
    for (const auto& file : impl_->files) { if (file.fd >= 0) { file.Unchanged(); } }
  } catch (const Json::exception& error) {
    throw ContainerError("invalid v2 JSON (error " + std::to_string(error.id) + ")");
  }
}
ChunkedContainerReader::~ChunkedContainerReader() = default;
ChunkedContainerReader::ChunkedContainerReader(ChunkedContainerReader&&) noexcept = default;
ChunkedContainerReader& ChunkedContainerReader::operator=(ChunkedContainerReader&&) noexcept = default;
const std::vector<ChunkedMatrix>& ChunkedContainerReader::matrices() const { return impl_->matrices; }
const std::vector<ContainerPack>& ChunkedContainerReader::packs() const { return impl_->packs; }
const std::string& ChunkedContainerReader::manifest_json() const { return impl_->manifest; }
const std::vector<std::string>& ChunkedContainerReader::record_json() const { return impl_->records; }
const ChunkedMatrix& ChunkedContainerReader::matrix(const std::string& id) const {
  const auto found = impl_->indices.find(id);
  Require(found != impl_->indices.end(), "unknown matrix ID");
  return impl_->matrices[found->second];
}
std::vector<std::uint8_t> ChunkedContainerReader::ReadChunk(const std::string& id, std::size_t stage, std::size_t index) const {
  const auto& selected = matrix(id);
  Require(stage < selected.total_stage_count && index < selected.chunks.size(), "invalid chunk selection");
  const auto& descriptor = selected.chunks[index].stages[stage];
  Require(descriptor && descriptor->available, "unavailable chunk");
  CheckPackUnchanged(descriptor->pack_index);
  const auto& file = impl_->files[descriptor->pack_index];
  const auto& req = descriptor->request;
  std::vector<std::uint8_t> payload(req.physical_sha256 ? req.physical_bytes : req.logical_bytes);
  Read(file, descriptor->request.file_offset, payload.data(), payload.size());
  file.Unchanged();
  Require(PhysicalHashMatches(req, payload.data(), payload.size()), "physical packet SHA-256 mismatch");
  payload.resize(req.logical_bytes);
  Require(Crc32c(payload) == descriptor->request.expected_crc32c, "packet CRC32C mismatch");
  return payload;
}
void ChunkedContainerReader::CheckPackUnchanged(std::size_t index) const {
  Require(index < impl_->files.size(), "invalid pack index");
  impl_->files[index].Unchanged();
}
std::string ChunkedContainerReader::DirectPackPath(std::size_t index) const {
  CheckPackUnchanged(index);
#ifdef __linux__
  return "/proc/self/fd/" + std::to_string(impl_->files[index].fd);
#else
  throw ContainerError("direct pack reopening requires Linux /proc/self/fd");
#endif
}
}  // namespace harpq::native_runtime
