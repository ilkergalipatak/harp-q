#include "harpq/chunked_container_gemv.hpp"
#include "serial_gemv_internal.hpp"
#include "cache_diagnostics_internal.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace harpq::native_runtime {
namespace {
bool Finite(const std::vector<float>& values) {
  return std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); });
}
}
ChunkedGemvResult RunChunkedContainerGemv(
    const ChunkedContainerReader& reader, const std::string& id, const std::vector<float>& input,
    std::size_t target, const std::vector<float>& bias, std::size_t cap) {
  HARPQ_DIAG_CALL();
  HARPQ_DIAG_SCOPE(call_phase, Workspace);
  const auto& matrix = reader.matrix(id);
  const auto rows = matrix.geometry.original_rows, columns = matrix.geometry.original_columns;
  if (target == 0 || target > matrix.total_stage_count || input.size() != columns ||
      (!bias.empty() && bias.size() != rows) || !Finite(input) || !Finite(bias)) {
    throw std::invalid_argument("invalid chunk GEMV prefix, finite input/bias or shape");
  }
  if (cap == 0 || cap % 4096 != 0) { throw ContainerError("chunk packet budget must be positive and aligned"); }
  std::size_t capacity = 0;
  for (const auto& chunk : matrix.chunks) {
    // Geometry is identical across stages; base coverage is mandatory in v2.
    capacity = std::max(capacity, chunk.stages[0]->request.physical_bytes);
  }
  if (capacity > cap) { throw ContainerError("stored chunk exceeds runtime packet budget; repack offline"); }
  const auto max_floats = std::numeric_limits<std::size_t>::max() / sizeof(float);
  if (rows > (max_floats - 128) / 2 || columns > max_floats - 128 - rows * 2) {
    throw ContainerError("input/output allocation overflow");
  }
  CudaPacketRing ring({1, capacity, 4096});
  CudaPacketDevicePool pool(1, capacity);
  detail::DeviceFloats x(columns), first(rows), second(rows), scratch(128);
  float* committed = first.data;
  float* candidate = second.data;
  detail::Check(cudaMemcpy(x.data, input.data(), columns * sizeof(float), cudaMemcpyHostToDevice));
  if (bias.empty()) { detail::Check(cudaMemset(committed, 0, rows * sizeof(float))); }
  else { detail::Check(cudaMemcpy(committed, bias.data(), rows * sizeof(float), cudaMemcpyHostToDevice)); }
  ChunkedGemvResult result;
  result.host_packet_bytes = ring.slot_count() * ring.slot_stride();
  result.device_packet_bytes = pool.slot_count() * pool.slot_capacity();
  result.device_vector_bytes = (columns + rows * 2 + 128) * sizeof(float);
  std::array<float, 128> finite_rows{};
  result.host_row_scratch_bytes = sizeof(finite_rows);
  if (result.host_packet_bytes > cap || result.device_packet_bytes > cap) {
    throw ContainerError("actual packet allocation exceeds cap");
  }
  HARPQ_DIAG_SET(call_phase, Other);
  for (std::size_t stage = 0; stage < target; ++stage) {
    const bool available = std::all_of(matrix.chunks.begin(), matrix.chunks.end(), [&](const auto& chunk) {
      return chunk.stages[stage] && chunk.stages[stage]->available;
    });
    if (!available) {
      if (stage == 0) { throw ContainerError("required base unavailable"); }
      result.stop = ContainerGemvStop::kUnavailableResidual;
      break;
    }
    HARPQ_DIAG_SET(call_phase, Seed);
    detail::Check(cudaMemcpy(candidate, committed, rows * sizeof(float), cudaMemcpyDeviceToDevice));
    // D2D cudaMemcpy is host-asynchronous and the packet consumer is nonblocking.
    // Finish the seed and prior input/bias initialization before launching compute.
    detail::Check(cudaStreamSynchronize(nullptr));
    HARPQ_DIAG_SET(call_phase, Other);
    const auto before_reads = result.logical_bytes_read, before_physical = result.physical_bytes;
    const auto before_h2d = result.h2d_bytes, before_computed = result.computed_chunks;
    std::size_t stage_applied = 0;
    for (const auto& chunk : matrix.chunks) {
      HARPQ_DIAG_SCOPE(packet_phase, Policy);
      const auto& descriptor = *chunk.stages[stage];
      HARPQ_DIAG_SET(packet_phase, SourceSetup);
      CudaDirectPackFile source(ring, reader.DirectPackPath(descriptor.pack_index), reader.packs()[descriptor.pack_index].size);
      if (!source.direct_capability().supported) { throw ContainerDirectUnavailable("v2 requires direct-I/O capability"); }
      HARPQ_DIAG_SET(packet_phase, SsdWait);
      const auto submitted = source.Submit(descriptor.request);
      if (submitted.status != DirectPacketLoadStatus::kSubmitted) { throw ContainerError("chunk read not submitted"); }
      auto loaded = source.Wait();
      HARPQ_DIAG_SET(packet_phase, Validate);
      ++result.reads;
      result.physical_bytes += loaded.stats.file_bytes_returned;
      result.logical_bytes_read += std::min(loaded.stats.file_bytes_returned, descriptor.request.logical_bytes);
      reader.CheckPackUnchanged(descriptor.pack_index);
      if (loaded.status == DirectPacketLoadStatus::kOptionalUnavailable && stage > 0) {
        result.stop = ContainerGemvStop::kInvalidResidual;
        break;
      }
      if (loaded.status != DirectPacketLoadStatus::kReady || !loaded.ready ||
          loaded.operation_id != submitted.operation_id || !loaded.stats.used_ring_slot_buffer ||
          loaded.stats.file_bytes_returned != descriptor.request.physical_bytes) {
        throw ContainerError("unexpected chunk completion");
      }
      try {
        const auto host = loaded.ready->view();
        const std::vector<std::uint8_t> payload(host.data, host.data + host.logical_bytes);
        const auto decoded = DecodeStagePayload(payload, stage, chunk.scale_shape);
        result.host_validation_peak_bytes = std::max(result.host_validation_peak_bytes,
            payload.capacity() + decoded.packed_codes.capacity() + decoded.scales.capacity() * sizeof(float));
        if (decoded.packed_codes.size() != chunk.code_bytes) { throw StageCodecError("chunk code geometry mismatch"); }
        HARPQ_DIAG_SET(packet_phase, Enqueue);
        auto transfer = std::move(*loaded.ready).TryEnqueueH2d(pool);
        if (!transfer) { throw ContainerError("unexpected serial chunk backpressure"); }
        result.h2d_bytes += transfer->size_bytes();
        HARPQ_DIAG_SET(packet_phase, Compute);
        const auto* bytes = static_cast<const std::uint8_t*>(transfer->device_data());
        const auto& g = chunk.geometry;
        ProgressiveGemvDeviceView view{};
        view.geometry = {g.original_rows, g.original_columns, g.padded_rows, g.padded_columns, 128, 128, g.group_size};
        view.stage_count = 1;
        view.stages[0] = {bytes + 20, chunk.code_bytes,
            reinterpret_cast<const std::uint16_t*>(bytes + 20 + chunk.code_bytes), decoded.scales.size()};
        const auto stream = transfer->consumer_stream();
        if (pool.in_use() != 1) { throw ContainerError("chunk compute requires a held device lease"); }
        const ProgressiveGemvIoDeviceView io{x.data + chunk.column_offset, g.original_columns,
            candidate + chunk.row_offset, g.original_rows, scratch.data, g.original_rows};
        detail::Check(LaunchProgressiveGemv(io, view, 1, stream));
        detail::Check(cudaMemcpyAsync(candidate + chunk.row_offset, scratch.data, g.original_rows * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream));
        // Explicit sync surfaces asynchronous errors; the pooled lease also joins on unwind.
        detail::Check(cudaStreamSynchronize(stream));
        detail::Check(cudaMemcpy(finite_rows.data(), scratch.data, g.original_rows * sizeof(float), cudaMemcpyDeviceToHost));
        if (!std::all_of(finite_rows.begin(), finite_rows.begin() + g.original_rows,
                         [](float value) { return std::isfinite(value); })) {
          throw std::runtime_error("nonfinite chunk arithmetic");
        }
        HARPQ_DIAG_SET(packet_phase, Policy);
        transfer.reset();  // Completion proven before either packet/output scratch is reused.
      } catch (const StageCodecError&) {
        if (stage == 0) { throw; }
        result.stop = ContainerGemvStop::kInvalidResidual;
        break;
      }
      if (pool.in_use() != 0) { throw ContainerError("chunk retained pooled device slot"); }
      ++result.computed_chunks;
      stage_applied += descriptor.request.logical_bytes;
      HARPQ_DIAG_SET(packet_phase, Other);  // Includes existing source/payload destruction.
    }
    if (result.stop == ContainerGemvStop::kInvalidResidual) {
      result.discarded_chunks = result.computed_chunks - before_computed;
      result.discarded_logical_bytes = result.logical_bytes_read - before_reads;
      result.discarded_physical_bytes = result.physical_bytes - before_physical;
      result.discarded_h2d_bytes = result.h2d_bytes - before_h2d;
      break;
    }
    std::swap(committed, candidate);  // Sole matrix-wide stage commit point.
    ++result.effective_prefix;
    result.applied_logical_bytes += stage_applied;
  }
  HARPQ_DIAG_SET(call_phase, Finalize);
  result.output.resize(rows);
  detail::Check(cudaMemcpy(result.output.data(), committed, rows * sizeof(float), cudaMemcpyDeviceToHost));
  return result;
}
}  // namespace harpq::native_runtime
