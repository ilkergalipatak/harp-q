#pragma once
// Private activation boundary. Weight policy, I/O and stage transactions stay in
// the session executor; implementations own only per-call activation workspace.
#include "harpq/cached_chunk_session.hpp"
#include "harpq/progressive_gemv.hpp"

namespace harpq::native_runtime::detail {
// Only the device preflight can report a user value error from inside Initialize.
class NonfiniteProjectionInput final : public std::invalid_argument {
 public:
  NonfiniteProjectionInput() : std::invalid_argument("nonfinite projection input or bias") {}
};
class SessionProjectionIo {
 public:
  virtual ~SessionProjectionIo() = default;
  virtual void ValidateInput(const MatrixGeometry& geometry) const = 0;
  // Called inside the poisoning boundary, after counter headroom is checked.
  virtual void Initialize(std::size_t rows, std::size_t columns,
                          WeightCacheMemory& memory, ChunkedGemvResult& result) = 0;
  virtual void SeedStage() = 0;
  // The executor retains the packet lease through this call and its completion.
  virtual void ComputeChunk(const ContainerChunk& chunk,
                            const ProgressiveGemvDeviceView& weights, cudaStream_t stream) = 0;
  virtual void CommitStage() noexcept = 0;
  // Host output keeps its historical readback-before-pack-check order. Borrowed
  // device output is published only after those final identity checks succeed.
  virtual void ReadHostResult(ChunkedGemvResult& result) = 0;
  virtual void PublishDeviceResult() {}
  // Executor scope ends after local packet leases drain and before poisoning or
  // returning. Also safe after partial Initialize; destructors remain a backstop.
  virtual void ReleaseWorkspace() noexcept = 0;
};

struct ProjectionWorkspaceScope final {
  SessionProjectionIo& io;
  ~ProjectionWorkspaceScope() { io.ReleaseWorkspace(); }
};
}  // namespace harpq::native_runtime::detail
