#pragma once
#include "harpq/container_gemv.hpp"
#include "harpq/native/chunked_container_reader.hpp"

namespace harpq::native_runtime {
struct ChunkedGemvResult {
  std::vector<float> output;
  std::size_t effective_prefix = 0, reads = 0;
  std::size_t physical_bytes = 0, logical_bytes_read = 0, h2d_bytes = 0, applied_logical_bytes = 0;
  std::size_t computed_chunks = 0, discarded_chunks = 0;
  std::size_t discarded_physical_bytes = 0, discarded_logical_bytes = 0, discarded_h2d_bytes = 0;
  // Owned payload storage, excluding allocator/context overhead and reader metadata.
  std::size_t host_packet_bytes = 0, device_packet_bytes = 0, host_validation_peak_bytes = 0;
  std::size_t device_vector_bytes = 0, host_row_scratch_bytes = 0;
  ContainerGemvStop stop = ContainerGemvStop::kTargetPrefix;
};

// Synchronous Linux/CUDA, batch one; caller selects device. Opt-in v2 only.
// Candidate/committed outputs are distinct. Optional I/O/CRC/codec failure discards
// the WHOLE candidate stage; base, file-identity, CUDA and arithmetic errors throw.
// Finite input/bias and prefix/shape/cap are checked before allocating GPU storage.
// One registered host packet and one pooled GPU packet, EACH bounded by cap;
// O(cap) codec-validation copies and O(rows+columns) vectors are reported separately.
// No full weight materialization, cache or overlap. Consumers finish before reuse.
// A small per-chunk D2H finite check is intentional correctness overhead, not tuning.
[[nodiscard]] ChunkedGemvResult RunChunkedContainerGemv(
    const ChunkedContainerReader& reader, const std::string& matrix_id,
    const std::vector<float>& input, std::size_t prefix,
    const std::vector<float>& bias = {}, std::size_t max_packet_bytes = 256 * 1024);
}  // namespace harpq::native_runtime
