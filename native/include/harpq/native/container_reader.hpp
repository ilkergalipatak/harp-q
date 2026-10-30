#pragma once

#include <memory>
#include <string>
#include <vector>

#include "harpq/native/packet_io.hpp"
#include "harpq/native/stage_codec.hpp"

namespace harpq::native_runtime {

class ContainerError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Resource ceilings are reader policy, not a new version of the wire format.
struct ContainerLimits {
  std::size_t manifest_bytes = 16 * 1024 * 1024;
  std::size_t index_bytes = 64 * 1024 * 1024;
  std::size_t packet_bytes = 256 * 1024 * 1024;
  std::size_t records = 100000;
  std::size_t packs = 1024;
};
struct ContainerStage {
  std::size_t pack_index = 0;
  PacketReadRequest request;
  bool available = false;
  bool direct_extent = false;
};
struct ContainerMatrix {
  std::string id;
  MatrixGeometry geometry{};
  ScaleShape scale_shape{};
  std::size_t code_bytes = 0;
  std::size_t total_stage_count = 0;
  std::vector<ContainerStage> stages;
};
struct ContainerPack {
  std::string name;
  std::uint64_t size = 0;
  bool available = false;
};

// POSIX, read-only, owner-thread confined; the directory/files must stay immutable.
// SHA-256 is mandatory. Missing optional packs degrade availability; existing
// corrupt packs fail opening. Symlinks/nonregular children are rejected. JSON
// metadata is preserved verbatim; duplicate keys, >64 nesting, nonfinite numbers
// and integer tokens outside int64/uint64 are rejected rather than rounded.
// These are explicit native-reader limits; the v1 wire format is unchanged.
class ContainerReader final {
 public:
  explicit ContainerReader(const std::string& directory, ContainerLimits limits = {});
  ~ContainerReader();
  ContainerReader(const ContainerReader&) = delete;
  ContainerReader& operator=(const ContainerReader&) = delete;
  ContainerReader(ContainerReader&&) noexcept;
  ContainerReader& operator=(ContainerReader&&) noexcept;
  const std::vector<ContainerMatrix>& matrices() const;
  const std::vector<ContainerPack>& packs() const;
  const std::string& manifest_json() const;
  const std::vector<std::string>& record_json() const;
  const ContainerMatrix& matrix(const std::string& id) const;
  // One logical packet, CRC-checked; no precision fallback hidden in this API.
  std::vector<std::uint8_t> ReadStage(const std::string& matrix_id, std::size_t stage) const;
  // Linux /proc/self/fd path to the retained, verified inode for O_DIRECT reopen.
  // Keep this reader alive until the source constructor has opened that path.
  // Other platforms throw explicitly; use ReadStage for the portable CPU path.
  std::string DirectPackPath(std::size_t pack_index) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace harpq::native_runtime
