#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime_api.h>

#include "harpq/native/symmetric_progressive.hpp"

namespace harpq::native_runtime {

struct SymmetricGemvStageDeviceView {
  const std::uint8_t* packed_codes = nullptr;
  std::uint64_t packed_code_bytes = 0;
  // Null when derived from stage 0 as s_0 * 0.25^stage_index (nested mode).
  const std::uint16_t* scale_fp16_bits = nullptr;
  std::uint64_t scale_count = 0;
};

struct SymmetricGemvDeviceView {
  std::uint64_t original_rows = 0;
  std::uint64_t original_columns = 0;
  std::uint64_t padded_rows = 0;
  std::uint64_t padded_columns = 0;
  std::uint32_t group_size = 128;  // 128 (HQSP0001), or 64 / 32 (HQSP0002)
  bool rotated = false;
  const std::int8_t* rht_signs = nullptr;  // device pointer of length padded_columns when rotated
  SymmetricGemvStageDeviceView stages[kMaximumStageCount]{};
  std::size_t stage_count = 0;
};

struct SymmetricGemvIoDeviceView {
  const float* input = nullptr;          // device pointer [original_columns]
  float* rotated_scratch = nullptr;      // device scratch [padded_columns] (required when rotated or padded)
  const float* bias = nullptr;           // optional device pointer [original_rows]
  float* output = nullptr;               // device pointer [original_rows]
};

// Matched-block online RHT-B (block_size in {32, 64, 128}) for FP32 inputs.
[[nodiscard]] cudaError_t LaunchRhtBlockInputBatch(
    const float* input,
    const std::int8_t* signs,
    float* output,
    std::uint64_t batch_size,
    std::uint64_t original_columns,
    std::uint64_t padded_columns,
    std::uint32_t block_size,
    bool rotated,
    cudaStream_t stream) noexcept;

// Rotate (or zero-pad) a batch of *batch_size* input vectors [batch_size, original_columns]
// into [batch_size, padded_columns] once so q/k/v or gate/up share one RHT-128 launch.
[[nodiscard]] cudaError_t LaunchRht128InputBatch(
    const float* input,
    const std::int8_t* signs,
    float* output,
    std::uint64_t batch_size,
    std::uint64_t original_columns,
    std::uint64_t padded_columns,
    bool rotated,
    cudaStream_t stream) noexcept;

// Execute fused symmetric mid-riser 2+2+2+2 GEMV/GEMM against already-prepared
// [batch_size, padded_columns] inputs without materializing any FP32 weight matrix.
[[nodiscard]] cudaError_t LaunchSymmetricProgressiveGemvPreRotated(
    const float* prepared_input,
    const float* bias,
    float* output,
    std::uint64_t batch_size,
    const SymmetricGemvDeviceView& matrix,
    std::size_t prefix,
    cudaStream_t stream) noexcept;

// Enqueues online RHT-128 (when matrix.rotated) + fused symmetric mid-riser 2+2+2+2 GEMV
// on *stream* without materializing any FP32 weight matrix (batch=1 convenience entry).
[[nodiscard]] cudaError_t LaunchSymmetricProgressiveGemv(
    const SymmetricGemvIoDeviceView& io,
    const SymmetricGemvDeviceView& matrix,
    std::size_t prefix,
    cudaStream_t stream) noexcept;

// Matched-block FP16 online RHT-B (block_size in {32, 64, 128}; block_size=32 uses
// zero-SMEM register-only __shfl_xor_sync warp butterflies!).
[[nodiscard]] cudaError_t LaunchRhtBlockInputBatchF16(
    const std::uint16_t* input_f16,
    const std::int8_t* signs,
    std::uint16_t* output_f16,
    std::uint64_t batch_size,
    std::uint64_t original_columns,
    std::uint64_t padded_columns,
    std::uint32_t block_size,
    bool rotated,
    cudaStream_t stream) noexcept;

// FP16 (IEEE-754 binary16 stored as uint16_t) online RHT-128 batch input preparation with
// FP32 shared-memory butterfly accumulation.
[[nodiscard]] cudaError_t LaunchRht128InputBatchF16(
    const std::uint16_t* input_f16,
    const std::int8_t* signs,
    std::uint16_t* output_f16,
    std::uint64_t batch_size,
    std::uint64_t original_columns,
    std::uint64_t padded_columns,
    bool rotated,
    cudaStream_t stream) noexcept;

// FP16-I/O, FP32-accumulate fused symmetric mid-riser 2+2+2+2 GEMV/GEMM.
[[nodiscard]] cudaError_t LaunchSymmetricProgressiveGemvPreRotatedF16(
    const std::uint16_t* prepared_input_f16,
    const std::uint16_t* bias_f16,
    std::uint16_t* output_f16,
    std::uint64_t batch_size,
    const SymmetricGemvDeviceView& matrix,
    std::size_t prefix,
    cudaStream_t stream) noexcept;

// Single-launch FP16-I/O fused Gate + Up + SiLU(gate) * up with FP32 internal accumulation
// and per-matrix progressive prefixes (eliminates intermediate gate/up buffers).
[[nodiscard]] cudaError_t LaunchSymmetricProgressiveFusedGateUpSiluF16(
    const std::uint16_t* prepared_input_f16,
    std::uint16_t* output_f16,
    std::uint64_t batch_size,
    const SymmetricGemvDeviceView& gate_mat,
    std::size_t gate_prefix,
    const SymmetricGemvDeviceView& up_mat,
    std::size_t up_prefix,
    cudaStream_t stream) noexcept;

// Single-launch FP16-I/O fused Q/K/V projection sharing one pre-rotated input and supporting
// independent per-matrix progressive prefixes (e.g. q=p2, k=p2, v=p3).
[[nodiscard]] cudaError_t LaunchSymmetricProgressiveFusedQkvF16(
    const std::uint16_t* prepared_input_f16,
    std::uint16_t* out_q_f16,
    std::uint16_t* out_k_f16,
    std::uint16_t* out_v_f16,
    std::uint64_t batch_size,
    const SymmetricGemvDeviceView& q_mat,
    std::size_t q_prefix,
    const SymmetricGemvDeviceView& k_mat,
    std::size_t k_prefix,
    const SymmetricGemvDeviceView& v_mat,
    std::size_t v_prefix,
    cudaStream_t stream) noexcept;

// G77: Fused online RHT-128 + symmetric per-128-block INT8 activation quantization (Q8_128).
// Writes int8 rotated activations [batch_size, padded_columns] and coalesced FP32 block scales
// [padded_columns / 128, batch_size] (kInvSqrt128 folded directly into x_scales).
[[nodiscard]] cudaError_t LaunchRht128InputBatchQ8(
    const std::uint16_t* input_f16,
    const std::int8_t* signs,
    std::int8_t* output_q8,
    float* output_x_scales,
    std::uint64_t batch_size,
    std::uint64_t original_columns,
    std::uint64_t padded_columns,
    bool rotated,
    cudaStream_t stream) noexcept;

// G77: Ada sm_89 2x-rate INT8 Tensor Core (mma.m16n8k32.s32.s8.s8.s32) prefill GEMM over
// pre-rotated Q8_128 activations and nested 2+2+2+2 weights (group_size=128, prefix in {1,2,3}).
[[nodiscard]] cudaError_t LaunchSymmetricProgressiveGemvPreRotatedQ8(
    const std::int8_t* prepared_input_q8,
    const float* x_scales,
    const std::uint16_t* bias_f16,
    std::uint16_t* output_f16,
    std::uint64_t batch_size,
    const SymmetricGemvDeviceView& matrix,
    std::size_t prefix,
    cudaStream_t stream) noexcept;

// G77: Ada sm_89 INT8 Tensor Core warp-split zero-spill fused Gate + Up + SiLU(gate) * up.
[[nodiscard]] cudaError_t LaunchSymmetricProgressiveFusedGateUpSiluQ8(
    const std::int8_t* prepared_input_q8,
    const float* x_scales,
    std::uint16_t* output_f16,
    std::uint64_t batch_size,
    const SymmetricGemvDeviceView& gate_mat,
    std::size_t gate_prefix,
    const SymmetricGemvDeviceView& up_mat,
    std::size_t up_prefix,
    cudaStream_t stream) noexcept;

// G77: Ada sm_89 INT8 Tensor Core single-grid fused Q/K/V projection over Q8_128 activations.
[[nodiscard]] cudaError_t LaunchSymmetricProgressiveFusedQkvQ8(
    const std::int8_t* prepared_input_q8,
    const float* x_scales,
    std::uint16_t* out_q_f16,
    std::uint16_t* out_k_f16,
    std::uint16_t* out_v_f16,
    std::uint64_t batch_size,
    const SymmetricGemvDeviceView& q_mat,
    std::size_t q_prefix,
    const SymmetricGemvDeviceView& k_mat,
    std::size_t k_prefix,
    const SymmetricGemvDeviceView& v_mat,
    std::size_t v_prefix,
    cudaStream_t stream) noexcept;

// Owning correctness-first wrapper for tests and parity audits.
[[nodiscard]] std::vector<float> SymmetricProgressiveGemvCuda(
    const std::vector<float>& input,
    const SymmetricProgressiveMatrix& matrix,
    std::size_t prefix,
    const std::int8_t* signs = nullptr,
    const std::vector<float>& bias = {});

}  // namespace harpq::native_runtime
