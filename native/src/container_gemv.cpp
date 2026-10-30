#include "harpq/container_gemv.hpp"
#include "serial_gemv_internal.hpp"
#include <algorithm>

namespace harpq::native_runtime {
ContainerGemvResult RunContainerGemv(const ContainerReader& reader, const std::string& matrix_id,
                                    const std::vector<float>& input, std::size_t target,
                                    const std::vector<float>& supplied_bias, std::size_t max_packet_bytes) {
  const auto& matrix = reader.matrix(matrix_id);
  if (target == 0 || target > matrix.total_stage_count || input.size() != matrix.geometry.original_columns ||
      (!supplied_bias.empty() && supplied_bias.size() != matrix.geometry.original_rows)) {
    throw std::invalid_argument("invalid container GEMV prefix or input/bias shape");
  }
  ContainerGemvStop stop = ContainerGemvStop::kUnavailableResidual;
  std::size_t capacity = 0;
  for (std::size_t stage = 0; stage < std::min(target, matrix.stages.size()); ++stage) {
    const auto& descriptor = matrix.stages[stage];
    if (!descriptor.available) { break; }
    if (!descriptor.direct_extent) { throw ContainerError("buffered-only legacy extent: direct integration refuses silent fallback"); }
    capacity = std::max(capacity, descriptor.request.physical_bytes);
  }
  if (capacity == 0 || capacity > max_packet_bytes) { throw ContainerError("packet exceeds configured integration budget"); }
  const auto bias = supplied_bias.empty() ? std::vector<float>(matrix.geometry.original_rows, 0) : supplied_bias;
  CudaPacketRing ring(PacketRingConfig{1, capacity, 4096});
  CudaPacketDevicePool pool(1, capacity);
  detail::SerialGemv compute(matrix.geometry, matrix.scale_shape, input, bias);
  std::size_t reads = 0, physical = 0, logical = 0;
  for (std::size_t stage = 0; stage < std::min(target, matrix.stages.size()); ++stage) {
    const auto& descriptor = matrix.stages[stage];
    if (!descriptor.available) { break; }
    // /proc/self/fd reopens the retained verified inode, not a replaceable pack name.
    CudaDirectPackFile source(ring, reader.DirectPackPath(descriptor.pack_index), reader.packs()[descriptor.pack_index].size);
    if (!source.direct_capability().supported) { throw ContainerDirectUnavailable("direct-I/O capability unavailable"); }
    auto submitted = source.Submit(descriptor.request);
    if (submitted.status != DirectPacketLoadStatus::kSubmitted) { throw ContainerError("direct stage read not submitted"); }
    auto loaded = source.Wait();
    ++reads;
    physical += loaded.stats.file_bytes_returned;
    if (loaded.status == DirectPacketLoadStatus::kOptionalUnavailable && stage > 0) { stop = ContainerGemvStop::kInvalidResidual; break; }
    if (!loaded.ready || loaded.status != DirectPacketLoadStatus::kReady ||
        loaded.operation_id != submitted.operation_id || !loaded.stats.used_ring_slot_buffer ||
        loaded.stats.file_bytes_returned != descriptor.request.physical_bytes) {
      throw ContainerError("unexpected direct stage completion");
    }
    try {
      if (!compute.Apply(*loaded.ready, pool, stage)) { throw ContainerError("unexpected device backpressure"); }
    } catch (const StageCodecError&) { if (stage == 0) { throw; } stop = ContainerGemvStop::kInvalidResidual; break; }
    logical += descriptor.request.logical_bytes;
    if (pool.in_use() != 0) { throw ContainerError("completed stage retained device slot"); }
  }
  if (compute.prefix == target) { stop = ContainerGemvStop::kTargetPrefix; }
  return {compute.Output(), compute.prefix, reads, physical, logical, capacity, stop};
}
}  // namespace harpq::native_runtime
