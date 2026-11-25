#pragma once
#include "harpq/cached_chunk_session.hpp"
#include "harpq/progressive_gemv.hpp"

namespace harpq::native_runtime {
struct DeviceProjectionResult {
  std::size_t effective_prefix = 0;
  ContainerGemvStop stop = ContainerGemvStop::kTargetPrefix;
  WeightCacheCounters counters;
  WeightCacheMemory memory;
  std::size_t device_workspace_bytes = 0, host_status_bytes = 0;
  std::size_t caller_input_bytes = 0, caller_bias_bytes = 0, caller_output_bytes = 0;
  std::uint64_t activation_h2d_bytes = 0, activation_d2h_bytes = 0, status_d2h_bytes = 0;
};
// Borrow contiguous FP32 device storage (not managed/mapped). The caller must
// provide correct lengths, keep views/stream alive, and order input producers
// on caller_stream. Successful synchronous return publishes a ready output;
// discard output on failure. No input/output aliasing or graph capture.
[[nodiscard]] DeviceProjectionResult RunDeviceProjection(CachedChunkSession& session,
    const std::string& matrix_id, const ProgressiveGemvIoDeviceView& io,
    std::size_t prefix, cudaStream_t caller_stream);
// One common precision and one packet transaction for 1..8 contiguous token
// rows of the same projection. Counts include ALL rows; optional bias has one
// full row per token. A partial residual is never published for any token.
[[nodiscard]] DeviceProjectionResult RunPrefillProjection(CachedChunkSession& session,
    const std::string& matrix_id, const ProgressiveGemvIoDeviceView& io,
    std::size_t prefix, unsigned tokens, cudaStream_t caller_stream);
}
