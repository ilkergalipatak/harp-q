#include "harpq/cached_chunk_session.hpp"
#ifdef HARPQ_CACHED_CUDA
#include "cached_chunk_session_internal.hpp"
#include "serial_gemv_internal.hpp"
#include "session_projection_io.hpp"
#include <algorithm>
#include <array>
#include <cmath>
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
  Bytes(config.gpu_cache_bytes / cap, sizeof(std::optional<CachePolicyEntry>));
  Bytes(config.ram_cache_bytes / cap, sizeof(std::optional<CachePolicyEntry>));
  return config;
}
CachedChunkSession::Impl::Impl(const std::string& directory, WeightCacheConfig requested,
                               ContainerLimits limits, std::optional<std::string> pin)
    : config(Preflight(requested)), reader(directory, limits, std::move(pin)) {
  CheckCuda(cudaGetDevice(&device));
  const auto cap = static_cast<std::size_t>(config.packet_capacity_bytes);
  if (config.selective_base) {
    base_plan = detail::SelectBaseResidency(reader.matrices(), config.gpu_cache_bytes / cap,
        config.compact_ram ? 0 : config.ram_cache_bytes / cap, config.compact_ram ? config.ram_cache_bytes : 0,
        config.second_ram);
  }
  const std::size_t slots = config.extent_reads ? 4 : 1;
  ring = std::make_unique<CudaPacketRing>(PacketRingConfig{slots, cap, 4096});
  streaming_pool = std::make_unique<CudaPacketDevicePool>(1, cap);
  if (cuCtxGetCurrent(&creation_context) != CUDA_SUCCESS || !creation_context)
    throw ContainerError("cannot identify session CUDA context");
  if (config.gpu_cache_bytes) {
    gpu_policy = std::make_unique<WeightCacheTier>(config.gpu_cache_bytes, cap);
    retention_pool = std::make_unique<CudaPacketDevicePool>(config.gpu_cache_bytes / cap, cap);
  }
  if (config.ram_cache_bytes) {
    if (!config.compact_ram) ram_policy = std::make_unique<WeightCacheTier>(config.ram_cache_bytes, cap);
    if (fail_ram_allocation) { fail_ram_allocation = false; throw std::bad_alloc(); }
    ram_payload.reset(new std::uint8_t[static_cast<std::size_t>(config.ram_cache_bytes)]);
  }
  if (!config.compact_ram) ram_entries.resize(config.ram_cache_bytes / cap);
  gpu_entries.resize(config.gpu_cache_bytes / cap);
  memory.registered_host_bytes = ring->slot_count() * ring->slot_stride();
  memory.streaming_device_bytes = streaming_pool->slot_count() * streaming_pool->slot_capacity();
  memory.gpu_reserved_bytes = retention_pool ? retention_pool->slot_count() * retention_pool->slot_capacity() : 0;
  memory.ram_reserved_bytes = ram_payload ? config.ram_cache_bytes : 0;
  memory.bookkeeping_bytes = Add(sizeof(CachedChunkSession), Add(sizeof(Impl),
      Add(Bytes(gpu_entries.capacity(), sizeof(GpuEntry)), Bytes(ram_entries.capacity(), sizeof(RamEntry)))));
  if (config.compact_ram) {
    // Account for plan records; allocator/hash-node overhead is not an exact RSS measure.
    memory.bookkeeping_bytes = Add(memory.bookkeeping_bytes,
        Bytes(Add(base_plan->compact.size(),base_plan->second.size()), sizeof(decltype(base_plan->compact)::value_type)));
  }
  if (memory.registered_host_bytes != cap * slots || memory.streaming_device_bytes != cap ||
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
  if (config.compact_ram) result.memory.ram_occupied_bytes = base_plan->occupied;
  for (const auto& entry : gpu_entries) {
    if (entry.transfer) { result.memory.gpu_occupied_bytes += config.packet_capacity_bytes; }
  }
  for (const auto& entry : ram_entries) {
    if (entry.stage) { result.memory.ram_occupied_bytes += config.packet_capacity_bytes; }
  }
  return result;
}
CachedChunkSession::CachedChunkSession(const std::string& directory, WeightCacheConfig config,
                                     ContainerLimits limits, std::optional<std::string> pin)
    : impl_(std::make_unique<Impl>(directory, config, limits, std::move(pin))) {}
CachedChunkSession::~CachedChunkSession() {
  if (impl_ && (impl_->owner_thread != std::this_thread::get_id() || impl_->busy)) { std::abort(); }
}
WeightCacheStats CachedChunkSession::Stats() const {
  impl_->CheckAccess(true);
  return impl_->Snapshot();
}
void CachedChunkSession::BeginReadLimit(std::uint64_t bytes) {
  impl_->CheckAccess(); impl_->read_allowance.Begin(bytes);
}
std::uint64_t CachedChunkSession::EndReadLimit() {
  impl_->CheckAccess(true); return impl_->read_allowance.End();
}
std::vector<std::uint64_t> CachedChunkSession::AlignedReadQuotes() const {
  impl_->CheckAccess();
  const auto& s=*impl_;
  if (!s.base_plan && (s.config.gpu_cache_bytes || s.config.ram_cache_bytes))
    throw std::logic_error("read quotes require zero cache or selective base retention");
  std::uint64_t retained=0;
  // These tiers are disjoint in selective mode. Count real, resident extents,
  // not reservations, logical payload lengths or speculative future admissions.
  for (const auto& e:s.gpu_entries) if (e.stage) retained=Add(retained,e.stage->request.physical_bytes);
  for (const auto& e:s.ram_entries) if (e.stage) retained=Add(retained,e.stage->request.physical_bytes);
  if (s.config.compact_ram) for (const auto& item:s.base_plan->compact)
    if (item.second.resident) retained=Add(retained,item.first->stages[0]->request.physical_bytes);
  std::vector<std::uint64_t> quotes;
  std::uint64_t cumulative=0;
  for (std::size_t stage=0; stage<4; ++stage) {
    // A verified second packet only credits W4 and higher, never the standalone base.
    if (stage==1 && s.config.second_ram) for (const auto& item:s.base_plan->second)
      if (item.second.resident) retained=Add(retained,item.first->stages[1]->request.physical_bytes);
    for (const auto& m:s.reader.matrices()) for (const auto& c:m.chunks) {
      if (!c.stages[stage] || !c.stages[stage]->available) {
        if (!stage) throw ContainerError("required base unavailable");
        return quotes;
      }
      cumulative=Add(cumulative,c.stages[stage]->request.physical_bytes);
    }
    if (retained>cumulative) throw ContainerError("invalid resident read credit");
    quotes.push_back(cumulative-retained);
  }
  return quotes;
}
void CachedChunkSession::ClearWeights() {
  impl_->CheckAccess();
  CallGuard call(impl_->busy);
  // Validate both tiers before either mutation; no concurrent policy access is allowed.
  if (impl_->gpu_policy) { impl_->gpu_policy->ValidateClear(); }
  if (impl_->ram_policy) { impl_->ram_policy->ValidateClear(); }
  if (impl_->gpu_policy) { impl_->gpu_policy->Clear(); }
  if (impl_->ram_policy) { impl_->ram_policy->Clear(); }
  if (impl_->config.compact_ram) impl_->base_plan->ClearCompact();
  for (auto& entry : impl_->gpu_entries) { entry = Impl::GpuEntry{}; }
  for (auto& entry : impl_->ram_entries) { entry = Impl::RamEntry{}; }
}
namespace {
class HostProjectionIo final : public detail::SessionProjectionIo {
 public:
  HostProjectionIo(const std::vector<float>& input, const std::vector<float>& bias)
      : input_(input), bias_(bias) {}
  void ValidateInput(const MatrixGeometry& geometry) const override {
    const auto finite = [](const auto& values) {
      return std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); });
    };
    if (input_.size() != geometry.original_columns ||
        (!bias_.empty() && bias_.size() != geometry.original_rows) || !finite(input_) || !finite(bias_)) {
      throw std::invalid_argument("invalid session prefix, finite input/bias or shape");
    }
  }
  void Initialize(std::size_t rows, std::size_t columns, WeightCacheMemory& memory,
                  ChunkedGemvResult& result) override {
    rows_ = rows;
    const auto vector_peak = [&](std::size_t count) {
      memory.device_vector_bytes = std::max(memory.device_vector_bytes, count * sizeof(float));
    };
    x_.emplace(columns); vector_peak(columns);
    first_.emplace(rows); vector_peak(columns + rows);
    second_.emplace(rows); vector_peak(columns + 2 * rows);
    scratch_.emplace(128); vector_peak(columns + 2 * rows + 128);
    committed_ = first_->data;
    candidate_ = second_->data;
    detail::Check(cudaMemcpy(x_->data, input_.data(), columns * sizeof(float), cudaMemcpyHostToDevice));
    if (bias_.empty()) { detail::Check(cudaMemset(committed_, 0, rows * sizeof(float))); }
    else { detail::Check(cudaMemcpy(committed_, bias_.data(), rows * sizeof(float), cudaMemcpyHostToDevice)); }
    memory.host_row_scratch_bytes = sizeof(finite_rows_);
    result.host_packet_bytes = memory.registered_host_bytes;
    result.device_packet_bytes = memory.streaming_device_bytes;
    result.device_vector_bytes = (columns + 2 * rows + 128) * sizeof(float);
    result.host_row_scratch_bytes = sizeof(finite_rows_);
  }
  void SeedStage() override {
    detail::Check(cudaMemcpy(candidate_, committed_, rows_ * sizeof(float), cudaMemcpyDeviceToDevice));
    // D2D cudaMemcpy returns before completion; nonblocking consumers do not
    // wait for this default-stream seed (or earlier input/bias initialization).
    detail::Check(cudaStreamSynchronize(nullptr));
  }
  void ComputeChunk(const ContainerChunk& chunk, const ProgressiveGemvDeviceView& weights,
                    cudaStream_t stream) override {
    const auto& g = chunk.geometry;
    const ProgressiveGemvIoDeviceView io{x_->data + chunk.column_offset, g.original_columns,
        candidate_ + chunk.row_offset, g.original_rows, scratch_->data, g.original_rows};
    detail::Check(LaunchProgressiveGemv(io, weights, 1, stream));
    detail::Check(cudaMemcpyAsync(candidate_ + chunk.row_offset, scratch_->data, g.original_rows * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
    detail::Check(cudaStreamSynchronize(stream));
    detail::Check(cudaMemcpy(finite_rows_.data(), scratch_->data, g.original_rows * sizeof(float), cudaMemcpyDeviceToHost));
    if (!std::all_of(finite_rows_.begin(), finite_rows_.begin() + g.original_rows,
                     [](float value) { return std::isfinite(value); })) {
      throw std::runtime_error("nonfinite session arithmetic");
    }
  }
  void CommitStage() noexcept override { std::swap(committed_, candidate_); }
  void ReadHostResult(ChunkedGemvResult& result) override {
    result.output.resize(rows_);
    detail::Check(cudaMemcpy(result.output.data(), committed_, rows_ * sizeof(float), cudaMemcpyDeviceToHost));
  }
  void ReleaseWorkspace() noexcept override {
    scratch_.reset(); second_.reset(); first_.reset(); x_.reset();
  }
 private:
  const std::vector<float>& input_;
  const std::vector<float>& bias_;
  std::size_t rows_ = 0;
  std::optional<detail::DeviceFloats> x_, first_, second_, scratch_;
  float* committed_ = nullptr;
  float* candidate_ = nullptr;
  std::array<float, 128> finite_rows_{};
};
}
CachedChunkGemvResult CachedChunkSession::Run(const std::string& id, const std::vector<float>& input,
                                            std::size_t target, const std::vector<float>& bias) {
  HostProjectionIo projection(input, bias);
  return impl_->Execute(id, target, projection);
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
CachedChunkSession::CachedChunkSession(const std::string&, WeightCacheConfig, ContainerLimits,
                                       std::optional<std::string>) { Unsupported(); }
CachedChunkSession::~CachedChunkSession() = default;
void CachedChunkSession::ClearWeights() { Unsupported(); }
std::vector<std::uint64_t> CachedChunkSession::AlignedReadQuotes() const { Unsupported(); }
void CachedChunkSession::BeginReadLimit(std::uint64_t) { Unsupported(); }
std::uint64_t CachedChunkSession::EndReadLimit() { Unsupported(); }
WeightCacheStats CachedChunkSession::Stats() const { Unsupported(); }
CachedChunkGemvResult CachedChunkSession::Run(const std::string&, const std::vector<float>&,
                                            std::size_t, const std::vector<float>&) { Unsupported(); }
}  // namespace harpq::native_runtime
#endif
