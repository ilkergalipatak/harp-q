#include "harpq/cached_chunk_session.hpp"
#include "cached_validation_internal.hpp"
namespace harpq::native_runtime::detail {
bool BorrowedValidationEnabled() noexcept {
  return HARPQ_ENABLE_BORROWED_VALIDATION != 0;
}
}
#ifdef HARPQ_CACHED_CUDA
#include "cached_chunk_session_internal.hpp"
#include "stage_validation_internal.hpp"
#include "serial_gemv_internal.hpp"
#include "cache_diagnostics_internal.hpp"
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
                               ContainerLimits limits)
    : config(Preflight(requested)), reader(directory, limits) {
  CheckCuda(cudaGetDevice(&device));
  const auto cap = static_cast<std::size_t>(config.packet_capacity_bytes);
  ring = std::make_unique<CudaPacketRing>(PacketRingConfig{1, cap, 4096});
  streaming_pool = std::make_unique<CudaPacketDevicePool>(1, cap);
  if (config.gpu_cache_bytes) {
    gpu_policy = std::make_unique<WeightCacheTier>(config.gpu_cache_bytes, cap);
    retention_pool = std::make_unique<CudaPacketDevicePool>(config.gpu_cache_bytes / cap, cap);
  }
  if (config.ram_cache_bytes) {
    ram_policy = std::make_unique<WeightCacheTier>(config.ram_cache_bytes, cap);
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
  // Validate both tiers before either mutation; no concurrent policy access is allowed.
  if (impl_->gpu_policy) { impl_->gpu_policy->ValidateClear(); }
  if (impl_->ram_policy) { impl_->ram_policy->ValidateClear(); }
  if (impl_->gpu_policy) { impl_->gpu_policy->Clear(); }
  if (impl_->ram_policy) { impl_->ram_policy->Clear(); }
  for (auto& entry : impl_->gpu_entries) { entry = Impl::GpuEntry{}; }
  for (auto& entry : impl_->ram_entries) { entry = Impl::RamEntry{}; }
}
CachedChunkGemvResult CachedChunkSession::Run(const std::string& id, const std::vector<float>& input,
                                            std::size_t target, const std::vector<float>& bias) {
  HARPQ_DIAG_CALL();
  HARPQ_DIAG_SCOPE(call_phase, Workspace);
  impl_->CheckAccess();
  auto& state = *impl_;
  const auto& matrix = state.reader.matrix(id);
  const auto rows = matrix.geometry.original_rows, columns = matrix.geometry.original_columns;
  const auto finite = [](const auto& values) {
    return std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); });
  };
  if (!target || target > matrix.total_stage_count || input.size() != columns ||
      (!bias.empty() && bias.size() != rows) || !finite(input) || !finite(bias)) {
    throw std::invalid_argument("invalid session prefix, finite input/bias or shape");
  }
  for (const auto& chunk : matrix.chunks) {
    if (chunk.stages[0]->request.physical_bytes > state.config.packet_capacity_bytes) {
      throw ContainerError("stored chunk exceeds session packet capacity; repack offline");
    }
  }
  const auto max_floats = std::numeric_limits<std::size_t>::max() / sizeof(float);
  if (rows > (max_floats - 128) / 2 || columns > max_floats - 128 - rows * 2) {
    throw ContainerError("session vector size overflow");
  }
  CallGuard call_guard(state.busy);
  CachedChunkGemvResult result;
  auto& r = result.computation;
  auto& call = result.counters;
  WeightCacheCounters stage_before;
  bool stage_active = false;
  const auto record = [&](std::uint64_t WeightCacheCounters::* field, std::uint64_t amount) {
    // Whole-call headroom is checked below before any work or counter changes.
    call.*field += amount;
    state.counters.*field += amount;
  };
  const auto record_gpu = [&](std::uint64_t CachePolicyCounters::* field, std::uint64_t amount) {
    call.gpu.*field += amount;
    state.counters.gpu.*field += amount;
  };
  const auto record_ram = [&](std::uint64_t CachePolicyCounters::* field, std::uint64_t amount) {
    call.ram.*field += amount;
    state.counters.ram.*field += amount;
  };
  const auto discard_stage = [&] {
    record(&WeightCacheCounters::discarded_chunks, call.computed_chunks - stage_before.computed_chunks);
    record(&WeightCacheCounters::discarded_logical_bytes, call.ssd_logical_bytes - stage_before.ssd_logical_bytes);
    record(&WeightCacheCounters::discarded_physical_bytes, call.ssd_physical_bytes - stage_before.ssd_physical_bytes);
    record(&WeightCacheCounters::discarded_h2d_bytes, call.weight_h2d_bytes - stage_before.weight_h2d_bytes);
    stage_active = false;
  };
  try {
    // Conservative bounds include optional/failed work. Counter exhaustion is fatal,
    // but occurs before any partial request accounting or IO submission.
    std::uint64_t packets = 0, logical = 0, physical = 0;
    for (const auto& chunk : matrix.chunks) {
      for (std::size_t stage = 0; stage < target; ++stage) {
        if (!chunk.stages[stage]) { continue; }
        packets = Add(packets, 1);
        logical = Add(logical, chunk.stages[stage]->request.logical_bytes);
        physical = Add(physical, chunk.stages[stage]->request.physical_bytes);
      }
    }
    const auto headroom = [&](std::uint64_t current, std::uint64_t maximum) {
      if (maximum > std::numeric_limits<std::uint64_t>::max() - current) {
        throw std::overflow_error("session cumulative counter exhausted");
      }
    };
    for (auto field : {&WeightCacheCounters::requests, &WeightCacheCounters::ssd_attempts, &WeightCacheCounters::gpu_hits,
                       &WeightCacheCounters::ram_hits,
                       &WeightCacheCounters::computed_chunks, &WeightCacheCounters::discarded_chunks}) {
      headroom(state.counters.*field, packets);
    }
    for (auto field : {&WeightCacheCounters::ssd_logical_bytes, &WeightCacheCounters::weight_h2d_bytes,
                       &WeightCacheCounters::gpu_hit_logical_bytes, &WeightCacheCounters::ram_hit_logical_bytes,
                       &WeightCacheCounters::ram_staging_copy_bytes,
                       &WeightCacheCounters::committed_logical_bytes, &WeightCacheCounters::discarded_logical_bytes,
                       &WeightCacheCounters::discarded_h2d_bytes}) { headroom(state.counters.*field, logical); }
    headroom(state.counters.ssd_physical_bytes, physical);
    headroom(state.counters.discarded_physical_bytes, physical);
    for (const auto* tier : {state.gpu_policy ? &state.counters.gpu : nullptr,
                             state.ram_policy ? &state.counters.ram : nullptr}) {
      if (!tier) { continue; }
      if (packets > std::numeric_limits<std::uint64_t>::max() / 4) { throw std::overflow_error("policy work overflow"); }
      for (auto field : {&CachePolicyCounters::admissions, &CachePolicyCounters::dependency_bypasses,
                         &CachePolicyCounters::capacity_bypasses}) { headroom(tier->*field, packets); }
      headroom(tier->evictions, packets * 4);
      headroom(tier->cascade_victims, packets * 3);
    }
    std::vector<std::uint8_t> touched(state.reader.packs().size(), 0);
    state.memory.host_metadata_peak_bytes = std::max(state.memory.host_metadata_peak_bytes, touched.capacity());
    const auto vector_peak = [&](std::size_t count) {
      state.memory.device_vector_bytes = std::max(state.memory.device_vector_bytes, count * sizeof(float));
    };
    detail::DeviceFloats x(columns); vector_peak(columns);
    detail::DeviceFloats first(rows); vector_peak(columns + rows);
    detail::DeviceFloats second(rows); vector_peak(columns + 2 * rows);
    detail::DeviceFloats scratch(128); vector_peak(columns + 2 * rows + 128);
    float* committed = first.data;
    float* candidate = second.data;
    detail::Check(cudaMemcpy(x.data, input.data(), columns * sizeof(float), cudaMemcpyHostToDevice));
    if (bias.empty()) { detail::Check(cudaMemset(committed, 0, rows * sizeof(float))); }
    else { detail::Check(cudaMemcpy(committed, bias.data(), rows * sizeof(float), cudaMemcpyHostToDevice)); }
    std::array<float, 128> finite_rows{};
    state.memory.host_row_scratch_bytes = sizeof(finite_rows);
    r.host_packet_bytes = state.memory.registered_host_bytes;
    r.device_packet_bytes = state.memory.streaming_device_bytes;
    r.device_vector_bytes = (columns + 2 * rows + 128) * sizeof(float);
    r.host_row_scratch_bytes = sizeof(finite_rows);
    HARPQ_DIAG_SET(call_phase, Other);
    for (std::size_t stage = 0; stage < target; ++stage) {
      if (!std::all_of(matrix.chunks.begin(), matrix.chunks.end(), [&](const auto& chunk) {
            return chunk.stages[stage] && chunk.stages[stage]->available;
          })) {
        if (stage == 0) { throw ContainerError("required base unavailable"); }
        r.stop = ContainerGemvStop::kUnavailableResidual;
        break;
      }
      stage_before = call;
      stage_active = true;
      std::uint64_t stage_applied = 0;
      HARPQ_DIAG_SET(call_phase, Seed);
      detail::Check(cudaMemcpy(candidate, committed, rows * sizeof(float), cudaMemcpyDeviceToDevice));
      // D2D cudaMemcpy returns before completion; nonblocking consumers do not
      // wait for this default-stream seed (or earlier input/bias initialization).
      detail::Check(cudaStreamSynchronize(nullptr));
      HARPQ_DIAG_SET(call_phase, Other);
      for (const auto& chunk : matrix.chunks) {
        HARPQ_DIAG_SCOPE(packet_phase, Policy);
        const auto& descriptor = *chunk.stages[stage];
        const CacheKey key{state.gpu_policy || state.ram_policy ? id : "", chunk.index, stage};
        const bool hit = state.gpu_policy && state.gpu_policy->Contains(key);
        std::optional<CacheAdmission> plan;
        std::optional<CudaPacketTransfer> transfer;
        record(&WeightCacheCounters::requests, 1);
        touched[descriptor.pack_index] = 1;
        if (hit) {
          record(&WeightCacheCounters::gpu_hits, 1);
          record(&WeightCacheCounters::gpu_hit_logical_bytes, descriptor.request.logical_bytes);
          state.reader.CheckPackUnchanged(descriptor.pack_index);
          plan = state.gpu_policy->Plan(key);
          auto& entry = state.gpu_entries.at(*plan->slot());
          if (!entry.transfer || entry.chunk != &chunk || entry.stage != &descriptor) {
            throw ContainerError("GPU policy/payload mismatch");
          }
          state.gpu_policy->Commit(*plan, state.counters.requests, descriptor.request.logical_bytes);
          state.gpu_policy->Hold(key);
          // Local ownership drains a failing consumer before call vectors unwind.
          transfer.emplace(std::move(*entry.transfer));
          entry.transfer.reset();
        } else {
          const bool ram_hit = state.ram_policy && state.ram_policy->Contains(key);
          std::optional<CudaReadySlotLease> ram_ready;
          CudaDirectPacketLoadResult loaded;
          if (ram_hit) {
            record(&WeightCacheCounters::ram_hits, 1);
            record(&WeightCacheCounters::ram_hit_logical_bytes, descriptor.request.logical_bytes);
            state.reader.CheckPackUnchanged(descriptor.pack_index);
            const auto ram_plan = state.ram_policy->Plan(key);
            const auto slot = *ram_plan.slot();
            const auto& entry = state.ram_entries.at(slot);
            if (entry.chunk != &chunk || entry.stage != &descriptor) { throw ContainerError("RAM policy/payload mismatch"); }
            const auto* bytes = state.ram_payload.get() + slot * state.config.packet_capacity_bytes;
            HARPQ_DIAG_SET(packet_phase, Validate);
            if (Crc32c(bytes, descriptor.request.logical_bytes) != descriptor.request.expected_crc32c) {
              throw ContainerError("cached RAM CRC mismatch");
            }
            // Validate before publishing: internal corruption is fatal, never optional SSD fallback.
#if HARPQ_ENABLE_BORROWED_VALIDATION
            const auto decoded = detail::ValidateStagePayload(bytes, descriptor.request.logical_bytes, stage, chunk.scale_shape);
            if (decoded.code_bytes != chunk.code_bytes) { throw ContainerError("cached RAM geometry mismatch"); }
            const auto* copy_begin = bytes;
            const auto copy_size = descriptor.request.logical_bytes;
#else
            const std::vector<std::uint8_t> payload(bytes, bytes + descriptor.request.logical_bytes);
            state.memory.host_validation_peak_bytes = std::max(state.memory.host_validation_peak_bytes, payload.capacity());
            const auto decoded = DecodeStagePayload(payload, stage, chunk.scale_shape);
            r.host_validation_peak_bytes = std::max(r.host_validation_peak_bytes,
                payload.capacity() + decoded.packed_codes.capacity() + decoded.scales.capacity() * sizeof(float));
            state.memory.host_validation_peak_bytes = std::max(state.memory.host_validation_peak_bytes, r.host_validation_peak_bytes);
            if (decoded.packed_codes.size() != chunk.code_bytes) { throw ContainerError("cached RAM geometry mismatch"); }
            const auto* copy_begin = payload.data();
            const auto copy_size = payload.size();
#endif
            HARPQ_DIAG_SET(packet_phase, RamCopy);
            auto filling = state.ring->TryAcquireFilling();
            if (!filling) { throw ContainerError("RAM staging slot unavailable"); }
            std::copy_n(copy_begin, copy_size, filling->bytes().data);
            record(&WeightCacheCounters::ram_staging_copy_bytes, copy_size);
            ram_ready.emplace(std::move(*filling).Publish({descriptor.request.packet_id, copy_size,
                descriptor.request.physical_bytes, descriptor.request.expected_crc32c}));
            HARPQ_DIAG_SET(packet_phase, Policy);
            state.ram_policy->Commit(ram_plan, state.counters.requests, descriptor.request.logical_bytes);
          } else {
            record(&WeightCacheCounters::ssd_attempts, 1);
            HARPQ_DIAG_SET(packet_phase, SourceSetup);
            CudaDirectPackFile source(*state.ring, state.reader.DirectPackPath(descriptor.pack_index),
                                     state.reader.packs()[descriptor.pack_index].size);
            if (!source.direct_capability().supported) { throw ContainerDirectUnavailable("session requires direct IO"); }
            HARPQ_DIAG_SET(packet_phase, SsdWait);
            const auto submitted = source.Submit(descriptor.request);
            if (submitted.status != DirectPacketLoadStatus::kSubmitted) { throw ContainerError("session read not submitted"); }
            try { loaded = source.Wait(); }
            catch (const RequiredPacketLoadError& error) {
              record(&WeightCacheCounters::ssd_physical_bytes, error.failure().bytes_completed);
              record(&WeightCacheCounters::ssd_logical_bytes,
                     std::min(error.failure().bytes_completed, descriptor.request.logical_bytes));
              throw;
            }
            HARPQ_DIAG_SET(packet_phase, Validate);
            record(&WeightCacheCounters::ssd_physical_bytes, loaded.stats.file_bytes_returned);
            record(&WeightCacheCounters::ssd_logical_bytes,
                   std::min(loaded.stats.file_bytes_returned, descriptor.request.logical_bytes));
            state.reader.CheckPackUnchanged(descriptor.pack_index);
            if (loaded.status == DirectPacketLoadStatus::kOptionalUnavailable && stage > 0) {
              r.stop = ContainerGemvStop::kInvalidResidual; break;
            }
            if (loaded.status != DirectPacketLoadStatus::kReady || !loaded.ready ||
                loaded.operation_id != submitted.operation_id || !loaded.stats.used_ring_slot_buffer ||
                loaded.stats.file_bytes_returned != descriptor.request.physical_bytes) {
              throw ContainerError("unexpected session read completion");
            }
            try {
              const auto host = loaded.ready->view();
#if HARPQ_ENABLE_BORROWED_VALIDATION
              const auto decoded = detail::ValidateStagePayload(host.data, host.logical_bytes, stage, chunk.scale_shape);
              if (decoded.code_bytes != chunk.code_bytes) { throw StageCodecError("chunk code geometry mismatch"); }
              const auto* copy_begin = host.data;
              const auto copy_size = host.logical_bytes;
#else
              const std::vector<std::uint8_t> payload(host.data, host.data + host.logical_bytes);
              state.memory.host_validation_peak_bytes = std::max(state.memory.host_validation_peak_bytes, payload.capacity());
              const auto decoded = DecodeStagePayload(payload, stage, chunk.scale_shape);
              r.host_validation_peak_bytes = std::max(r.host_validation_peak_bytes,
                  payload.capacity() + decoded.packed_codes.capacity() + decoded.scales.capacity() * sizeof(float));
              state.memory.host_validation_peak_bytes = std::max(state.memory.host_validation_peak_bytes, r.host_validation_peak_bytes);
              if (decoded.packed_codes.size() != chunk.code_bytes) { throw StageCodecError("chunk code geometry mismatch"); }
              const auto* copy_begin = payload.data();
              const auto copy_size = payload.size();
#endif
              if (state.ram_policy) {
                HARPQ_DIAG_SET(packet_phase, Policy);
                const auto ram_plan = state.ram_policy->Plan(key);
                // RAM admission precedes GPU admission and cannot depend on GPU residency.
                std::vector<std::size_t> victim_slots;
                victim_slots.reserve(ram_plan.evicted().size());
                for (const auto& victim : ram_plan.evicted()) {
                  victim_slots.push_back(*state.ram_policy->Plan(victim).slot());
                }
                state.ram_policy->Commit(ram_plan, state.counters.requests, descriptor.request.logical_bytes);
                for (const auto slot : victim_slots) { state.ram_entries.at(slot) = Impl::RamEntry{}; }
                record_ram(&CachePolicyCounters::evictions, ram_plan.evicted().size());
                if (!ram_plan.evicted().empty()) { record_ram(&CachePolicyCounters::cascade_victims, ram_plan.evicted().size() - 1); }
                if (ram_plan.slot()) {
                  const auto slot = *ram_plan.slot();
                  HARPQ_DIAG_SET(packet_phase, RamCopy);
                  std::copy_n(copy_begin, copy_size, state.ram_payload.get() + slot * state.config.packet_capacity_bytes);
                  state.ram_entries.at(slot) = Impl::RamEntry{&chunk, &descriptor};
                  HARPQ_DIAG_SET(packet_phase, Policy);
                  record_ram(&CachePolicyCounters::admissions, 1);
                  const auto occupied = std::count_if(state.ram_entries.begin(), state.ram_entries.end(),
                                                      [](const auto& e) { return e.stage != nullptr; });
                  state.memory.ram_high_water_bytes = std::max(state.memory.ram_high_water_bytes,
                      static_cast<std::uint64_t>(occupied) * state.config.packet_capacity_bytes);
                } else {
                  record_ram(std::string(ram_plan.reason()) == "dependency" ? &CachePolicyCounters::dependency_bypasses
                                                                           : &CachePolicyCounters::capacity_bypasses, 1);
                }
              }
            } catch (const StageCodecError&) {
              if (stage == 0) { throw; }
              r.stop = ContainerGemvStop::kInvalidResidual; break;
            }
            HARPQ_DIAG_SET(packet_phase, Other);  // Existing direct-source cleanup stays in place.
          }
          HARPQ_DIAG_SET(packet_phase, Policy);
          if (state.gpu_policy) {
            plan = state.gpu_policy->Plan(key);
            std::size_t victim_number = 0;
            for (const auto& victim : plan->evicted()) {
              const auto slot = *state.gpu_policy->Plan(victim).slot();
              if (state.before_eviction_for_test) {
                state.before_eviction_for_test(*state.gpu_entries.at(slot).transfer);
              }
              state.gpu_entries.at(slot) = Impl::GpuEntry{};  // Join consumer before reuse.
              record_gpu(&CachePolicyCounters::evictions, 1);
              if (victim_number++) { record_gpu(&CachePolicyCounters::cascade_victims, 1); }
            }
            if (!plan->slot()) {
              state.gpu_policy->Commit(*plan, state.counters.requests, descriptor.request.logical_bytes);
              record_gpu(std::string(plan->reason()) == "dependency" ? &CachePolicyCounters::dependency_bypasses
                                                                    : &CachePolicyCounters::capacity_bypasses, 1);
            }
          }
          auto& pool = plan && plan->slot() ? *state.retention_pool : *state.streaming_pool;
          HARPQ_DIAG_SET(packet_phase, Enqueue);
          transfer = ram_hit ? CudaPacketTransfer::TryEnqueueFromRam(std::move(*ram_ready), pool)
                             : std::move(*loaded.ready).TryEnqueueH2d(pool);
          if (!transfer) { throw ContainerError("unexpected session backpressure"); }
          record(&WeightCacheCounters::weight_h2d_bytes, transfer->size_bytes());
        }
        HARPQ_DIAG_SET(packet_phase, Compute);
        const auto* bytes = static_cast<const std::uint8_t*>(transfer->device_data());
        const auto& g = chunk.geometry;
        ProgressiveGemvDeviceView view{};
        view.geometry = {g.original_rows, g.original_columns, g.padded_rows, g.padded_columns, 128, 128, g.group_size};
        view.stage_count = 1;
        view.stages[0] = {bytes + 20, chunk.code_bytes,
            reinterpret_cast<const std::uint16_t*>(bytes + 20 + chunk.code_bytes),
            (descriptor.request.logical_bytes - 20 - chunk.code_bytes) / sizeof(std::uint16_t)};
        const auto stream = transfer->consumer_stream();
        auto& active_pool = plan && plan->slot() ? *state.retention_pool : *state.streaming_pool;
        if (!active_pool.in_use()) { throw ContainerError("compute requires held session lease"); }
        const ProgressiveGemvIoDeviceView io{x.data + chunk.column_offset, g.original_columns,
            candidate + chunk.row_offset, g.original_rows, scratch.data, g.original_rows};
        detail::Check(LaunchProgressiveGemv(io, view, 1, stream));
        detail::Check(cudaMemcpyAsync(candidate + chunk.row_offset, scratch.data, g.original_rows * sizeof(float),
                                     cudaMemcpyDeviceToDevice, stream));
        detail::Check(cudaStreamSynchronize(stream));
        detail::Check(cudaMemcpy(finite_rows.data(), scratch.data, g.original_rows * sizeof(float), cudaMemcpyDeviceToHost));
        if (!std::all_of(finite_rows.begin(), finite_rows.begin() + g.original_rows,
                         [](float value) { return std::isfinite(value); })) {
          throw std::runtime_error("nonfinite session arithmetic");
        }
        HARPQ_DIAG_SET(packet_phase, Policy);
        if (plan && plan->slot()) {
          if (transfer->Wait() != CompletionState::kComplete) { throw ContainerError("retained upload failed"); }
          if (!hit) {
            state.gpu_policy->Commit(*plan, state.counters.requests, descriptor.request.logical_bytes);
            record_gpu(&CachePolicyCounters::admissions, 1);
          }
          auto& entry = state.gpu_entries.at(*plan->slot());
          entry.chunk = &chunk; entry.stage = &descriptor;
          entry.transfer.emplace(std::move(*transfer));
          if (hit) { state.gpu_policy->Release(key); }
          const auto occupied = std::count_if(state.gpu_entries.begin(), state.gpu_entries.end(),
                                              [](const auto& e) { return e.transfer.has_value(); });
          state.memory.gpu_high_water_bytes = std::max(state.memory.gpu_high_water_bytes,
              static_cast<std::uint64_t>(occupied) * state.config.packet_capacity_bytes);
        }
        transfer.reset();
        if (state.streaming_pool->in_use()) { throw ContainerError("session streaming lease retained"); }
        record(&WeightCacheCounters::computed_chunks, 1);
        stage_applied += descriptor.request.logical_bytes;
        HARPQ_DIAG_SET(packet_phase, Other);
      }
      if (r.stop == ContainerGemvStop::kInvalidResidual) { discard_stage(); break; }
      std::swap(committed, candidate);  // Sole whole-matrix stage commit.
      ++r.effective_prefix;
      record(&WeightCacheCounters::committed_logical_bytes, stage_applied);
      stage_active = false;
    }
    HARPQ_DIAG_SET(call_phase, Finalize);
    r.output.resize(rows);
    detail::Check(cudaMemcpy(r.output.data(), committed, rows * sizeof(float), cudaMemcpyDeviceToHost));
    if (state.before_return_for_test) { state.before_return_for_test(); }
    for (std::size_t pack = 0; pack < touched.size(); ++pack) {
      if (touched[pack]) { state.reader.CheckPackUnchanged(pack); }
    }
    r.reads = call.ssd_attempts; r.physical_bytes = call.ssd_physical_bytes;
    r.logical_bytes_read = call.ssd_logical_bytes; r.h2d_bytes = call.weight_h2d_bytes;
    r.applied_logical_bytes = call.committed_logical_bytes; r.computed_chunks = call.computed_chunks;
    r.discarded_chunks = call.discarded_chunks; r.discarded_physical_bytes = call.discarded_physical_bytes;
    r.discarded_logical_bytes = call.discarded_logical_bytes; r.discarded_h2d_bytes = call.discarded_h2d_bytes;
    result.memory = state.Snapshot().memory;
    return result;
  } catch (...) {
    if (stage_active) { discard_stage(); }
    state.poisoned = true;
    throw;
  }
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
