#pragma once
// Private ownership layout shared with the lifecycle probe, not a public API.
#include "harpq/cached_chunk_session.hpp"
#include "harpq/cuda_direct_packet_io.hpp"
#include "base_residency.hpp"
#include "read_allowance.hpp"
#include "extent_auth_worker.hpp"
#include <cuda.h>
#include <thread>

namespace harpq::native_runtime {
namespace detail { class SessionProjectionIo; }
struct CachedChunkSession::Impl {
  struct RamEntry {
    const ContainerChunk* chunk = nullptr;
    const ContainerStage* stage = nullptr;
  };
  struct GpuEntry : RamEntry {
    std::optional<CudaPacketTransfer> transfer;
  };
  Impl(const std::string& directory, WeightCacheConfig config, ContainerLimits limits, std::optional<std::string> pin);
  void CheckAccess(bool allow_poisoned = false) const;
  WeightCacheStats Snapshot() const;
  CachedChunkGemvResult Execute(const std::string& id, std::size_t target,
                               detail::SessionProjectionIo& projection);
  static WeightCacheConfig Preflight(WeightCacheConfig config);
  static thread_local bool fail_ram_allocation;  // One-shot, test-only injection.
  void (*before_return_for_test)() = nullptr;  // Deterministic post-use file-mutation test gate.
  void (*before_eviction_for_test)(CudaPacketTransfer&) = nullptr;  // Pending-consumer test gate.

  const WeightCacheConfig config;
  const std::thread::id owner_thread = std::this_thread::get_id();
  int device = -1;
  CUcontext creation_context = nullptr;  // Borrowed identity, not an owned reference.
  bool busy = false, poisoned = false;
  ChunkedContainerReader reader;
  std::optional<detail::BaseResidency> base_plan;
  WeightCacheCounters counters;
  detail::ReadAllowance read_allowance;
  WeightCacheMemory memory;
  std::unique_ptr<WeightCacheTier> gpu_policy, ram_policy;
  // Reverse destruction: transfers before pools, pools before registered ring,
  // reader last. No in-flight source escapes the later synchronous Run call.
  std::unique_ptr<CudaPacketRing> ring;
  std::unique_ptr<CudaPacketDevicePool> streaming_pool, retention_pool;
  std::unique_ptr<std::uint8_t[]> ram_payload;
  std::vector<RamEntry> ram_entries;
  std::vector<GpuEntry> gpu_entries;
  std::unique_ptr<detail::ExtentAuthWorker> auth_helper;
};
}  // namespace harpq::native_runtime
