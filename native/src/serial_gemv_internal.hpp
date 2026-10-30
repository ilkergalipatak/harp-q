#pragma once
#include "harpq/cuda_direct_packet_io.hpp"
#include "harpq/progressive_gemv.hpp"
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace harpq::native_runtime::detail {
using namespace harpq::native_runtime;
inline void Check(cudaError_t status) {
  if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
}
class DeviceFloats final {
 public:
  explicit DeviceFloats(std::size_t count) {
    void* allocation = nullptr;
    Check(cudaMalloc(&allocation, count * sizeof(float)));
    data = static_cast<float*>(allocation);
  }
  ~DeviceFloats() { if (cudaFree(data) != cudaSuccess) { std::abort(); } }
  DeviceFloats(const DeviceFloats&) = delete;
  DeviceFloats& operator=(const DeviceFloats&) = delete;
  float* data = nullptr;
};

// Private serial composition. Each kernel consumes ONE admitted packet on its
// own stream; the logical prefix is enforced here, never by renumbering requests.
// No multi-packet fused launch, async pipeline or FP32 weight materialization.
class SerialGemv final {
 public:
  SerialGemv(const MatrixGeometry& geometry, const ScaleShape& scale_shape,
             const std::vector<float>& input, const std::vector<float>& bias)
      : geometry_(geometry), scale_shape_(scale_shape), input_(input.size()),
        first_(bias.size()), second_(bias.size()), previous_(first_.data), next_(second_.data) {
    if (input.size() != geometry.original_columns || bias.size() != geometry.original_rows) {
      throw std::invalid_argument("serial GEMV input/bias shape mismatch");
    }
    Check(cudaMemcpy(input_.data, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
    Check(cudaMemcpy(previous_, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice));
  }
  bool Apply(CudaDirectReadyPacket& ready, CudaPacketDevicePool& pool, std::size_t stage,
             const std::function<void()>& admitted = {}) {
    if (stage != prefix || stage >= 4) { throw StageCodecError("non-contiguous compute prefix"); }
    const auto host = ready.view();
    const std::vector<std::uint8_t> payload(host.data, host.data + host.logical_bytes);
    const auto decoded = DecodeStagePayload(payload, stage, scale_shape_);
    const auto& g = geometry_;
    const auto code_bytes = decoded.packed_codes.size();
    constexpr std::size_t header_bytes = 20;  // Version-1 stage codec wire contract.
    if (code_bytes != (g.padded_rows * g.padded_columns + 3) / 4 ||
        (header_bytes + code_bytes) % alignof(std::uint16_t) != 0) {
      throw StageCodecError("invalid code extent or unaligned FP16 stage view");
    }
    auto transfer = std::move(ready).TryEnqueueH2d(pool);
    if (!transfer) { return false; }  // Ready lease and output remain retryable.
    if (admitted) { admitted(); }
    const auto* bytes = static_cast<const std::uint8_t*>(transfer->device_data());
    ProgressiveGemvDeviceView matrix{};
    matrix.geometry = {g.original_rows, g.original_columns, g.padded_rows, g.padded_columns,
                       g.tile_rows, g.tile_columns, g.group_size};
    matrix.stage_count = 1;
    matrix.stages[0] = {bytes + header_bytes, code_bytes,
        reinterpret_cast<const std::uint16_t*>(bytes + header_bytes + code_bytes),
        decoded.scales.size()};
    const ProgressiveGemvIoDeviceView io{input_.data, g.original_columns, previous_,
                                       g.original_rows, next_, g.original_rows};
    Check(LaunchProgressiveGemv(io, matrix, 1, transfer->consumer_stream()));
    // Release joins both H2D and real GEMV before either output or packet is reused.
    // No pointer from another pool lease is consumed on this stream.
    transfer.reset();
    std::swap(previous_, next_);
    ++prefix;
    return true;
  }
  std::vector<float> Output() const {
    std::vector<float> output(geometry_.original_rows);
    Check(cudaMemcpy(output.data(), previous_, output.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return output;
  }
  std::size_t prefix = 0;
 private:
  MatrixGeometry geometry_;
  ScaleShape scale_shape_;
  DeviceFloats input_, first_, second_;
  float* previous_;
  float* next_;
};

}  // namespace harpq::native_runtime::detail
