#pragma once
#include "harpq/chunked_container_gemv.hpp"
#include "harpq/native/weight_cache_policy.hpp"

namespace harpq::native_runtime {
struct WeightCacheCounters {
  std::uint64_t requests = 0, gpu_hits = 0, ram_hits = 0, ssd_attempts = 0;
  std::uint64_t gpu_hit_logical_bytes = 0, ram_hit_logical_bytes = 0;
  std::uint64_t ssd_logical_bytes = 0, ssd_physical_bytes = 0, weight_h2d_bytes = 0;
  std::uint64_t ram_staging_copy_bytes = 0, committed_logical_bytes = 0;
  std::uint64_t computed_chunks = 0, discarded_chunks = 0;
  std::uint64_t discarded_logical_bytes = 0, discarded_physical_bytes = 0, discarded_h2d_bytes = 0;
  CachePolicyCounters gpu, ram;
  std::uint64_t direct_source_opens = 0;
  std::uint64_t direct_extent_groups = 0;
  std::uint64_t parallel_auth_groups = 0;
};
struct WeightCacheMemory {
  std::uint64_t gpu_reserved_bytes = 0, gpu_occupied_bytes = 0, gpu_high_water_bytes = 0;
  std::uint64_t ram_reserved_bytes = 0, ram_occupied_bytes = 0, ram_high_water_bytes = 0;
  std::size_t registered_host_bytes = 0, streaming_device_bytes = 0;
  // Lifetime high-water of observed call workspaces, not live bytes after Run.
  std::size_t host_validation_peak_bytes = 0, device_vector_bytes = 0, host_row_scratch_bytes = 0;
  std::size_t host_metadata_peak_bytes = 0;
  // Measured session object + fixed entry arrays only. Reader/policy metadata, pool/ring
  // control objects, allocator/CUDA overhead and caller/returned vectors excluded.
  std::size_t bookkeeping_bytes = 0;
};
struct WeightCacheStats {
  WeightCacheCounters counters;
  WeightCacheMemory memory;
  bool poisoned = false;
};
struct CachedChunkGemvResult {
  ChunkedGemvResult computation;
  WeightCacheCounters counters;  // Per-call deltas; memory is a snapshot, not a delta.
  WeightCacheMemory memory;
};

class CachedChunkSessionTestAccess;
// Opt-in Linux/CUDA/io_uring session, confined to its creating device/thread.
// Config is copied and immutable. Constructor SHA-verifies the owned reader and
// reserves exact fixed payload storage, or throws without shrinking the budget.
// No raw device/host pointers escape. Concurrent/reentrant calls are rejected.
// Destruction must occur on the owner thread, without an active call; otherwise
// cleanup is fail-stop. Lower-level owners select their device during teardown.
class CachedChunkSession final {
 public:
  explicit CachedChunkSession(const std::string& directory, WeightCacheConfig config = {},
                              ContainerLimits limits = {}, std::optional<std::string> trusted_demand_sha256 = {});
  ~CachedChunkSession();
  CachedChunkSession(const CachedChunkSession&) = delete;
  CachedChunkSession& operator=(const CachedChunkSession&) = delete;
  CachedChunkSession(CachedChunkSession&&) = delete;
  CachedChunkSession& operator=(CachedChunkSession&&) = delete;
  // Synchronous GPU -> ordinary RAM -> SSD lookup; either retention budget may be zero.
  // Invalid arguments/cap leave the session usable;
  // execution failures poison it. Optional I/O/CRC/codec failures roll back a
  // whole stage. Present packs are identity-checked before use and before return.
  // Internal RAM CRC/codec failures are fatal; RAM hits copy logical bytes through
  // the single registered staging slot. GPU eviction never demotes to RAM.
  [[nodiscard]] CachedChunkGemvResult Run(const std::string& matrix_id,
      const std::vector<float>& input, std::size_t prefix, const std::vector<float>& bias = {});
  // Drains owned consumers, empties entries; preserves storage, counters/high-water.
  // No reopen, rehash, allocation or payload copy. Rejected if poisoned.
  void ClearWeights();
  // One traversal of every catalog matrix, in any order, at a uniform prefix.
  // Only zero-cache or disjoint selective-base layouts have this order-independent cost.
  [[nodiscard]] std::vector<std::uint64_t> AlignedReadQuotes() const;
  void BeginReadLimit(std::uint64_t bytes);
  [[nodiscard]] std::uint64_t EndReadLimit();
  // Value snapshot; allowed after poisoning, but still owner-device/thread only.
  [[nodiscard]] WeightCacheStats Stats() const;
 private:
  friend class CachedChunkSessionTestAccess;
  friend class DeviceProjectionAccess;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace harpq::native_runtime
