#pragma once
#include "harpq/native/container_reader.hpp"
#include <optional>

namespace harpq::native_runtime {
struct ContainerChunk {
  std::size_t index = 0, row_offset = 0, column_offset = 0;
  MatrixGeometry geometry{};  // Local valid/padded dimensions, always 128-row tiles.
  ScaleShape scale_shape{};
  std::size_t code_bytes = 0;
  std::array<std::optional<ContainerStage>, 4> stages;
};
struct ChunkedMatrix {
  std::string id;
  MatrixGeometry geometry{};
  std::size_t total_stage_count = 0, chunk_tile_columns = 0;
  std::vector<ContainerChunk> chunks;  // Canonical numeric tile-row-major order.
};

// Opt-in v2 only; same immutable, owner-thread-confined POSIX contract as v1.
// Metadata limits are resident-resource ceilings, not a whole-model memory bound.
// Default: hash all present packs at open. An external sidecar pin instead enables
// SHA verification of complete physical packets at read. Optional packs may be absent.
class ChunkedContainerReader final {
 public:
  explicit ChunkedContainerReader(const std::string& directory, ContainerLimits limits = {},
                                  std::optional<std::string> trusted_demand_sha256 = {});
  ~ChunkedContainerReader();
  ChunkedContainerReader(const ChunkedContainerReader&) = delete;
  ChunkedContainerReader& operator=(const ChunkedContainerReader&) = delete;
  ChunkedContainerReader(ChunkedContainerReader&&) noexcept;
  ChunkedContainerReader& operator=(ChunkedContainerReader&&) noexcept;
  const std::vector<ChunkedMatrix>& matrices() const;
  const ChunkedMatrix& matrix(const std::string& id) const;
  const std::vector<ContainerPack>& packs() const;
  const std::string& manifest_json() const;
  static const char* EagerPackHashBackend() noexcept;
  const std::vector<std::string>& record_json() const;
  // No hidden precision fallback; CRC/codec failures are handled by execution.
  std::vector<std::uint8_t> ReadChunk(const std::string& id, std::size_t stage, std::size_t chunk) const;
  void CheckPackUnchanged(std::size_t pack) const;
  std::string DirectPackPath(std::size_t pack) const;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace harpq::native_runtime
