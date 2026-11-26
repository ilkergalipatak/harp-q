#include "cached_chunk_session_internal.hpp"
#include "session_projection_io.hpp"
#include "cache_diagnostics_internal.hpp"
#include <algorithm>
#include <limits>

namespace harpq::native_runtime {
namespace {
std::size_t Add(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a) {
    throw std::invalid_argument("session allocation arithmetic overflow");
  }
  return a + b;
}
struct CallGuard {
  explicit CallGuard(bool& busy) : busy(busy) { busy = true; }
  ~CallGuard() { busy = false; }
  bool& busy;
};
}
CachedChunkGemvResult CachedChunkSession::Impl::Execute(const std::string& id, std::size_t target,
                                                      detail::SessionProjectionIo& projection) {
  HARPQ_DIAG_CALL();
  HARPQ_DIAG_SCOPE(call_phase, Workspace);
  CheckAccess();
  auto& state = *this;
  const auto& matrix = state.reader.matrix(id);
  const auto rows = matrix.geometry.original_rows, columns = matrix.geometry.original_columns;
  if (!target || target > matrix.total_stage_count) {
    throw std::invalid_argument("invalid session prefix, finite input/bias or shape");
  }
  projection.ValidateInput(matrix.geometry);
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
  const auto publish_compact = [&](detail::BaseResidency::CompactSlot& slot) {
    slot.resident=true;
    state.base_plan->occupied+=slot.span;
    state.memory.ram_high_water_bytes=std::max<std::uint64_t>(state.memory.ram_high_water_bytes,state.base_plan->occupied);
    record_ram(&CachePolicyCounters::admissions,1);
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
                       &WeightCacheCounters::ram_hits, &WeightCacheCounters::direct_source_opens,
                       &WeightCacheCounters::computed_chunks, &WeightCacheCounters::discarded_chunks}) {
      headroom(state.counters.*field, packets);
    }
    for (auto field : {&WeightCacheCounters::ssd_logical_bytes, &WeightCacheCounters::weight_h2d_bytes,
                       &WeightCacheCounters::gpu_hit_logical_bytes, &WeightCacheCounters::ram_hit_logical_bytes,
                       &WeightCacheCounters::ram_staging_copy_bytes,
                       &WeightCacheCounters::committed_logical_bytes, &WeightCacheCounters::discarded_logical_bytes,
                       &WeightCacheCounters::discarded_h2d_bytes}) { headroom(state.counters.*field, logical); }
    headroom(state.counters.ssd_physical_bytes, physical);
    headroom(state.counters.direct_extent_groups, packets);
    headroom(state.counters.parallel_auth_groups, packets);
    headroom(state.counters.discarded_physical_bytes, physical);
    for (const auto* tier : {state.gpu_policy ? &state.counters.gpu : nullptr,
                             state.ram_payload ? &state.counters.ram : nullptr}) {
      if (!tier) { continue; }
      if (packets > std::numeric_limits<std::uint64_t>::max() / 4) { throw std::overflow_error("policy work overflow"); }
      for (auto field : {&CachePolicyCounters::admissions, &CachePolicyCounters::dependency_bypasses,
                         &CachePolicyCounters::capacity_bypasses}) { headroom(tier->*field, packets); }
      headroom(tier->evictions, packets * 4);
      headroom(tier->cascade_victims, packets * 3);
    }
    std::vector<std::uint8_t> touched(state.reader.packs().size(), 0);
    state.memory.host_metadata_peak_bytes = std::max(state.memory.host_metadata_peak_bytes, touched.capacity());
    detail::ProjectionWorkspaceScope workspace{projection};
    projection.Initialize(rows, columns, state.memory, r);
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
      projection.SeedStage();
      HARPQ_DIAG_SET(call_phase, Other);
      // The v2 reader enforces one canonical pack per stage. An all-hit stage never opens a source.
      std::optional<CudaDirectPackFile> stage_source;
      CudaDirectExtent extent;
      std::size_t next_ready=0, ready_count=0;
      for (const auto& chunk : matrix.chunks) {
        HARPQ_DIAG_SCOPE(packet_phase, Policy);
        const auto& descriptor = *chunk.stages[stage];
        const CacheKey key{state.gpu_policy || state.ram_policy ? id : "", chunk.index, stage};
        const bool allow_gpu = state.gpu_policy && (!state.base_plan ||
            (stage == 0 && state.base_plan->gpu.count(&chunk)));
        const bool allow_ram = state.ram_policy && (!state.base_plan ||
            (stage == 0 && state.base_plan->ram.count(&chunk)));
        auto* compact = state.config.compact_ram && (stage==0 || (stage==1 && state.config.second_ram))
            ? state.base_plan->Compact(chunk,stage) : nullptr;
        if (compact && (compact->span > state.config.ram_cache_bytes ||
            compact->offset > state.config.ram_cache_bytes - compact->span ||
            descriptor.request.logical_bytes > compact->span)) {
          throw ContainerError("compact RAM descriptor outside reservation");
        }
        const bool hit = allow_gpu && state.gpu_policy->Contains(key);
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
          const bool ram_hit = compact ? compact->resident : allow_ram && state.ram_policy->Contains(key);
          std::optional<CudaReadySlotLease> ram_ready;
          CudaDirectPacketLoadResult loaded;
          if (ram_hit) {
            record(&WeightCacheCounters::ram_hits, 1);
            record(&WeightCacheCounters::ram_hit_logical_bytes, descriptor.request.logical_bytes);
            state.reader.CheckPackUnchanged(descriptor.pack_index);
            std::optional<CacheAdmission> ram_plan;
            std::size_t offset = 0;
            if (compact) {
              offset = compact->offset;
            } else {
              ram_plan = state.ram_policy->Plan(key);
              const auto slot = *ram_plan->slot();
              const auto& entry = state.ram_entries.at(slot);
              if (entry.chunk != &chunk || entry.stage != &descriptor) { throw ContainerError("RAM policy/payload mismatch"); }
              offset = slot * state.config.packet_capacity_bytes;
            }
            const auto* bytes = state.ram_payload.get() + offset;
            HARPQ_DIAG_SET(packet_phase, Validate);
            if (Crc32c(bytes, descriptor.request.logical_bytes) != descriptor.request.expected_crc32c) {
              throw ContainerError("cached RAM CRC mismatch");
            }
            // Validate before publishing: internal corruption is fatal, never optional SSD fallback.
            const std::vector<std::uint8_t> payload(bytes, bytes + descriptor.request.logical_bytes);
            state.memory.host_validation_peak_bytes = std::max(state.memory.host_validation_peak_bytes, payload.capacity());
            const auto decoded = DecodeStagePayload(payload, stage, chunk.scale_shape);
            r.host_validation_peak_bytes = std::max(r.host_validation_peak_bytes,
                payload.capacity() + decoded.packed_codes.capacity() + decoded.scales.capacity() * sizeof(float));
            state.memory.host_validation_peak_bytes = std::max(state.memory.host_validation_peak_bytes, r.host_validation_peak_bytes);
            if (decoded.packed_codes.size() != chunk.code_bytes) { throw ContainerError("cached RAM geometry mismatch"); }
            HARPQ_DIAG_SET(packet_phase, RamCopy);
            auto filling = state.ring->TryAcquireFilling();
            if (!filling) { throw ContainerError("RAM staging slot unavailable"); }
            std::copy(payload.begin(), payload.end(), filling->bytes().data);
            record(&WeightCacheCounters::ram_staging_copy_bytes, payload.size());
            ram_ready.emplace(std::move(*filling).Publish({descriptor.request.packet_id, payload.size(),
                descriptor.request.physical_bytes, descriptor.request.expected_crc32c}));
            HARPQ_DIAG_SET(packet_phase, Policy);
            if (ram_plan) state.ram_policy->Commit(*ram_plan, state.counters.requests, descriptor.request.logical_bytes);
          } else {
            std::array<const PacketReadRequest*,4> group{&descriptor.request};
            std::size_t group_count=1, group_bytes=descriptor.request.physical_bytes;
            const bool buffered=next_ready<ready_count;
            if (state.config.extent_reads && !buffered) {
              while (group_count<group.size() && chunk.index+group_count<matrix.chunks.size()) {
                const auto& next=matrix.chunks[chunk.index+group_count];
                const auto& desc=*next.stages[stage];
                if (desc.pack_index!=descriptor.pack_index ||
                    desc.request.file_offset!=descriptor.request.file_offset+group_bytes ||
                    desc.request.physical_bytes>(1u<<20)-group_bytes) break;
                // Only disjoint, static placements are admitted in this mode:
                // consuming one miss cannot change another chunk's residency.
                if (stage==0 && state.base_plan) {
                  const CacheKey nk{id,next.index,stage};
                  const auto* entry=state.config.compact_ram ? state.base_plan->Compact(next) : nullptr;
                  if ((state.gpu_policy && state.gpu_policy->Contains(nk)) || (entry && entry->resident) ||
                      (state.ram_policy && state.ram_policy->Contains(nk))) break;
                }
                if (stage==1 && state.config.second_ram) {
                  const auto* slot=state.base_plan->Compact(next,1);
                  if (slot && slot->resident) break;
                }
                group[group_count++]=&desc.request;
                group_bytes+=desc.request.physical_bytes;
              }
            }
            if (!buffered) {
              state.read_allowance.Charge(group_bytes);
              record(&WeightCacheCounters::ssd_attempts, group_count);
            }
            HARPQ_DIAG_SET(packet_phase, SourceSetup);
            std::optional<CudaDirectPackFile> packet_source;
            auto& holder = state.config.reuse_stage_source ? stage_source : packet_source;
            if (!holder) {
              holder.emplace(*state.ring, state.reader.DirectPackPath(descriptor.pack_index),
                             state.reader.packs()[descriptor.pack_index].size);
              if (!holder->direct_capability().supported) { throw ContainerDirectUnavailable("session requires direct IO"); }
              record(&WeightCacheCounters::direct_source_opens, 1);
            } else {
              // Opening through DirectPackPath checked identity on the first miss; keep that gate on every reuse.
              state.reader.CheckPackUnchanged(descriptor.pack_index);
            }
            auto& source = *holder;
            HARPQ_DIAG_SET(packet_phase, SsdWait);
            if (buffered || group_count>1) {
              if (!buffered) {
#if HARPQ_PARALLEL_EXTENT_AUTH
                extent=source.ReadExtent(group,group_count,&state.auth_helper);
#else
                extent=source.ReadExtent(group,group_count);
#endif
                record(&WeightCacheCounters::direct_extent_groups,1);
                if (extent.parallel_auth) record(&WeightCacheCounters::parallel_auth_groups,1);
                record(&WeightCacheCounters::ssd_physical_bytes,extent.physical);
                record(&WeightCacheCounters::ssd_logical_bytes,extent.logical);
                state.reader.CheckPackUnchanged(descriptor.pack_index);
                if (!extent.valid) {
                  if (!stage) throw ContainerError("required base extent failed read or CRC");
                  r.stop=ContainerGemvStop::kInvalidResidual; break;
                }
                next_ready=0; ready_count=group_count;
              }
              loaded.ready=std::move(extent.packets[next_ready++]);
              if (!loaded.ready || loaded.ready->view().packet_id!=descriptor.request.packet_id)
                throw ContainerError("wrong extent packet");
              HARPQ_DIAG_SET(packet_phase, Validate);
            } else {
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
            }
            try {
              const auto host = loaded.ready->view();
              const std::vector<std::uint8_t> payload(host.data, host.data + host.logical_bytes);
              state.memory.host_validation_peak_bytes = std::max(state.memory.host_validation_peak_bytes, payload.capacity());
              const auto decoded = DecodeStagePayload(payload, stage, chunk.scale_shape);
              r.host_validation_peak_bytes = std::max(r.host_validation_peak_bytes,
                  payload.capacity() + decoded.packed_codes.capacity() + decoded.scales.capacity() * sizeof(float));
              state.memory.host_validation_peak_bytes = std::max(state.memory.host_validation_peak_bytes, r.host_validation_peak_bytes);
              if (decoded.packed_codes.size() != chunk.code_bytes) { throw StageCodecError("chunk code geometry mismatch"); }
              if (compact) {
                HARPQ_DIAG_SET(packet_phase, RamCopy);
                std::copy(payload.begin(), payload.end(), state.ram_payload.get() + compact->offset);
                if (!stage) publish_compact(*compact);
                // Second-stage bytes remain private until *all* chunks pass; failed stages get no credit.
              } else if (allow_ram) {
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
                  std::copy(payload.begin(), payload.end(), state.ram_payload.get() + slot * state.config.packet_capacity_bytes);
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
            HARPQ_DIAG_SET(packet_phase, Other);
          }
          HARPQ_DIAG_SET(packet_phase, Policy);
          if (allow_gpu) {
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
        projection.ComputeChunk(chunk, view, stream);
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
      projection.CommitStage();  // Sole whole-matrix stage commit.
      if (stage==1 && state.config.second_ram && !state.base_plan->second.empty()) {
        for (const auto& c:matrix.chunks) {
          auto* slot=state.base_plan->Compact(c,1);
          if (slot && !slot->resident) publish_compact(*slot);
        }
      }
      ++r.effective_prefix;
      record(&WeightCacheCounters::committed_logical_bytes, stage_applied);
      stage_active = false;
    }
    HARPQ_DIAG_SET(call_phase, Finalize);
    projection.ReadHostResult(r);
    if (state.before_return_for_test) { state.before_return_for_test(); }
    for (std::size_t pack = 0; pack < touched.size(); ++pack) {
      if (touched[pack]) { state.reader.CheckPackUnchanged(pack); }
    }
    projection.PublishDeviceResult();
    r.reads = call.ssd_attempts; r.physical_bytes = call.ssd_physical_bytes;
    r.logical_bytes_read = call.ssd_logical_bytes; r.h2d_bytes = call.weight_h2d_bytes;
    r.applied_logical_bytes = call.committed_logical_bytes; r.computed_chunks = call.computed_chunks;
    r.discarded_chunks = call.discarded_chunks; r.discarded_physical_bytes = call.discarded_physical_bytes;
    r.discarded_logical_bytes = call.discarded_logical_bytes; r.discarded_h2d_bytes = call.discarded_h2d_bytes;
    result.memory = state.Snapshot().memory;
    return result;
  } catch (const detail::NonfiniteProjectionInput&) {
    // Initialize has not looked up, read or modified any weight packet.
    throw;
  } catch (...) {
    if (stage_active) { discard_stage(); }
    state.poisoned = true;
    throw;
  }
}
}  // namespace harpq::native_runtime
