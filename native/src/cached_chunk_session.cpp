#include "harpq/cached_chunk_session.hpp"
#ifdef HARPQ_CACHED_CUDA
#include "cached_chunk_session_internal.hpp"
#include <cstdlib>
#include <limits>
#include <unistd.h>

namespace harpq::native_runtime {
namespace {
void CheckCuda(cudaError_t status) {
  if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
}
std::size_t Add(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a) {
    throw std::invalid_argument("session allocation arithmetic overflow");
  }
  return a + b;
}
std::size_t Bytes(std::uint64_t count, std::size_t item) {
  if (count > static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) / item) {
    throw std::invalid_argument("session allocation exceeds addressable size");
  }
  return static_cast<std::size_t>(count) * item;
}
struct CallGuard {
  explicit CallGuard(bool& busy) : busy(busy) { busy = true; }
  ~CallGuard() { busy = false; }
  bool& busy;
};
}
thread_local bool CachedChunkSession::Impl::fail_ram_allocation = false;

WeightCacheConfig CachedChunkSession::Impl::Preflight(WeightCacheConfig config) {
  config.Validate();
  const auto cap = Bytes(config.packet_capacity_bytes, 1);
  Bytes(config.gpu_cache_bytes, 1);
  Bytes(config.ram_cache_bytes, 1);
  const long page = sysconf(_SC_PAGESIZE);
  if (page <= 0 || cap % static_cast<std::size_t>(page) != 0) {
    throw std::invalid_argument("session capacity must also align to the host page size");
  }
  // Reject all count/byte arithmetic before reader or payload allocation.
  Add(sizeof(Impl), Add(Bytes(config.gpu_cache_bytes / cap, sizeof(GpuEntry)),
                        Bytes(config.ram_cache_bytes / cap, sizeof(RamEntry))));
  return config;
}
CachedChunkSession::Impl::Impl(const std::string& directory, WeightCacheConfig requested,
                               ContainerLimits limits)
    : config(Preflight(requested)), reader(directory, limits) {
  CheckCuda(cudaGetDevice(&device));
  const auto cap = static_cast<std::size_t>(config.packet_capacity_bytes);
  ring = std::make_unique<CudaPacketRing>(PacketRingConfig{1, cap, 4096});
  streaming_pool = std::make_unique<CudaPacketDevicePool>(1, cap);
  if (config.gpu_cache_bytes) {
    retention_pool = std::make_unique<CudaPacketDevicePool>(config.gpu_cache_bytes / cap, cap);
  }
  if (config.ram_cache_bytes) {
    if (fail_ram_allocation) { fail_ram_allocation = false; throw std::bad_alloc(); }
    ram_payload.reset(new std::uint8_t[static_cast<std::size_t>(config.ram_cache_bytes)]);
  }
  ram_entries.resize(config.ram_cache_bytes / cap);
  gpu_entries.resize(config.gpu_cache_bytes / cap);
  memory.registered_host_bytes = ring->slot_count() * ring->slot_stride();
  memory.streaming_device_bytes = streaming_pool->slot_count() * streaming_pool->slot_capacity();
  memory.gpu_reserved_bytes = retention_pool ? retention_pool->slot_count() * retention_pool->slot_capacity() : 0;
  memory.ram_reserved_bytes = ram_payload ? config.ram_cache_bytes : 0;
  memory.bookkeeping_bytes = Add(sizeof(CachedChunkSession), Add(sizeof(Impl),
      Add(Bytes(gpu_entries.capacity(), sizeof(GpuEntry)), Bytes(ram_entries.capacity(), sizeof(RamEntry)))));
  if (memory.registered_host_bytes != cap || memory.streaming_device_bytes != cap ||
      memory.gpu_reserved_bytes != config.gpu_cache_bytes || memory.ram_reserved_bytes != config.ram_cache_bytes) {
    throw ContainerError("session reservation differs from requested budget");
  }
}
void CachedChunkSession::Impl::CheckAccess(bool allow_poisoned) const {
  // Check immutable thread identity before reading mutable state or touching CUDA.
  if (owner_thread != std::this_thread::get_id()) { throw std::logic_error("session owner thread mismatch"); }
  int current = -1;
  CheckCuda(cudaGetDevice(&current));
  if (current != device) { throw std::logic_error("session CUDA device mismatch"); }
  if (busy) { throw std::logic_error("session call already active"); }
  if (poisoned && !allow_poisoned) { throw std::logic_error("session is poisoned"); }
}
WeightCacheStats CachedChunkSession::Impl::Snapshot() const {
  WeightCacheStats result{counters, memory, poisoned};
  for (const auto& entry : gpu_entries) {
    if (entry.transfer) { result.memory.gpu_occupied_bytes += config.packet_capacity_bytes; }
  }
  for (const auto& entry : ram_entries) {
    if (entry.stage) { result.memory.ram_occupied_bytes += config.packet_capacity_bytes; }
  }
  return result;
}
CachedChunkSession::CachedChunkSession(const std::string& directory, WeightCacheConfig config,
                                     ContainerLimits limits)
    : impl_(std::make_unique<Impl>(directory, config, limits)) {}
CachedChunkSession::~CachedChunkSession() {
  if (impl_ && (impl_->owner_thread != std::this_thread::get_id() || impl_->busy)) { std::abort(); }
}
WeightCacheStats CachedChunkSession::Stats() const {
  impl_->CheckAccess(true);
  return impl_->Snapshot();
}
void CachedChunkSession::ClearWeights() {
  impl_->CheckAccess();
  CallGuard call(impl_->busy);
  for (auto& entry : impl_->gpu_entries) { entry = Impl::GpuEntry{}; }
  for (auto& entry : impl_->ram_entries) { entry = Impl::RamEntry{}; }
}
CachedChunkGemvResult CachedChunkSession::Run(const std::string&, const std::vector<float>&,
                                            std::size_t, const std::vector<float>&) {
  impl_->CheckAccess();
  throw std::logic_error("cached session Run is unavailable until K5");
}
}  // namespace harpq::native_runtime
#else
namespace harpq::native_runtime {
struct CachedChunkSession::Impl {};
namespace {
[[noreturn]] void Unsupported() {
  throw ContainerDirectUnavailable("cached session requires Linux CUDA + io_uring");
}
}
CachedChunkSession::CachedChunkSession(const std::string&, WeightCacheConfig, ContainerLimits) { Unsupported(); }
CachedChunkSession::~CachedChunkSession() = default;
void CachedChunkSession::ClearWeights() { Unsupported(); }
WeightCacheStats CachedChunkSession::Stats() const { Unsupported(); }
CachedChunkGemvResult CachedChunkSession::Run(const std::string&, const std::vector<float>&,
                                            std::size_t, const std::vector<float>&) { Unsupported(); }
}  // namespace harpq::native_runtime
#endif
