#pragma once
#include "harpq/native/container_reader.hpp"

namespace harpq::native_runtime {
enum class ContainerGemvStop { kTargetPrefix, kUnavailableResidual, kInvalidResidual };
struct ContainerGemvResult {
  std::vector<float> output;
  std::size_t effective_prefix = 0;
  std::size_t reads = 0;
  std::size_t physical_bytes = 0;
  std::size_t applied_logical_bytes = 0;
  std::size_t packet_pool_bytes = 0;
  ContainerGemvStop stop = ContainerGemvStop::kTargetPrefix;
};
class ContainerDirectUnavailable final : public ContainerError {
 public:
  using ContainerError::ContainerError;
};

// Synchronous batch-one Linux/CUDA reference composition; caller selects device.
// Input/bias are host FP32 vectors (empty bias means zero). Prefix must be 1..total.
// Uses one registered host packet slot and one owned-stream GPU destination.
// max_packet_bytes bounds EACH packet buffer, not total RAM/VRAM (I/O vectors,
// outputs and metadata have additional costs). No full FP32 weights, cache or overlap.
// Missing/invalid optional stages stop at the last committed prefix. Required-base,
// metadata, CUDA and unsupported legacy-extent errors throw; no silent buffered path.
// All transfers/consumers complete before returning. Files must stay immutable.
[[nodiscard]] ContainerGemvResult RunContainerGemv(
    const ContainerReader& reader, const std::string& matrix_id,
    const std::vector<float>& input, std::size_t prefix,
    const std::vector<float>& bias = {}, std::size_t max_packet_bytes = 64 * 1024 * 1024);
}  // namespace harpq::native_runtime
