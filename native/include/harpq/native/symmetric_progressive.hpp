#ifndef HARPQ_NATIVE_SYMMETRIC_PROGRESSIVE_HPP_
#define HARPQ_NATIVE_SYMMETRIC_PROGRESSIVE_HPP_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "harpq/native/stage_codec.hpp"

namespace harpq::native_runtime {

inline constexpr std::size_t kRhtBlockSize = 128;

enum class SymmetricMode : std::uint8_t {
  kNested = 0,
  kClippedNested = 1,
  kAdaptive = 2,
};

struct SymmetricStage {
  std::uint16_t stage_index = 0;
  // Packed unsigned 2-bit codes (4 weights per byte, LSB-first):
  //   0 -> -3, 1 -> -1, 2 -> +1, 3 -> +3.
  std::vector<std::uint8_t> packed_codes;
  // Raw IEEE-754 binary16 scales in [tile_row, tile_col, row_in_tile, group] order.
  // Empty when this stage derives its scale from stage 0 as s_0 * 0.25^stage_index.
  std::vector<std::uint16_t> scale_fp16_bits;
};

struct SymmetricProgressiveMatrix {
  MatrixGeometry geometry{};
  SymmetricMode mode = SymmetricMode::kNested;
  bool rotated = false;
  std::uint64_t seed = 0;
  std::vector<SymmetricStage> stages;
};

// Exact portable IEEE-754 binary16 -> float32 conversion.
[[nodiscard]] float Fp16BitsToFloat(std::uint16_t bits) noexcept;

// Exact portable float32 -> IEEE-754 binary16 round-to-nearest-even conversion.
[[nodiscard]] std::uint16_t FloatToFp16Bits(float value) noexcept;

// Deterministic +/-1 Rademacher sign vector generated with SplitMix64.
// Callers needing exact parity with NumPy PCG64 signs can pass explicit signs directly.
[[nodiscard]] std::vector<std::int8_t> GenerateRht128Signs(
    std::size_t padded_columns, std::uint64_t seed);

// In-place normalized block_size-point Walsh-Hadamard transform (H_B / sqrt(B))
// for block_size in {32, 64, 128} applied independently to each contiguous block of *data*.
void FwhtBlockInPlace(float* data, std::size_t count, std::size_t block_size);

// In-place normalized 128-point Walsh-Hadamard transform (H_128 / sqrt(128))
// applied independently to each contiguous 128-element block of *data*.
void Fwht128InPlace(float* data, std::size_t count);

// Apply matched-block forward RHT-B (B in {32, 64, 128}) along columns of a row-major (rows, cols)
// matrix, zero-padding cols up to a multiple of 128 when required.
[[nodiscard]] std::vector<float> RhtForward(
    const float* data,
    std::size_t rows,
    std::size_t cols,
    const std::int8_t* signs,
    std::size_t padded_cols,
    std::size_t block_size);

// Apply exact inverse matched-block RHT-B (B in {32, 64, 128}) and crop back to (rows, original_cols).
[[nodiscard]] std::vector<float> RhtInverse(
    const float* data,
    std::size_t rows,
    std::size_t padded_cols,
    std::size_t original_cols,
    const std::int8_t* signs,
    std::size_t block_size);

// Apply forward RHT-128 along columns of a row-major (rows, cols) matrix,
// zero-padding cols up to a multiple of 128 when required.
[[nodiscard]] std::vector<float> Rht128Forward(
    const float* data,
    std::size_t rows,
    std::size_t cols,
    const std::int8_t* signs,
    std::size_t padded_cols);

// Apply exact inverse RHT-128 and crop back to (rows, original_cols).
[[nodiscard]] std::vector<float> Rht128Inverse(
    const float* data,
    std::size_t rows,
    std::size_t padded_cols,
    std::size_t original_cols,
    const std::int8_t* signs);

// Reconstruct original_shape weights from stages 1..prefix (de-rotating when rotated=true).
// If signs == nullptr and matrix.rotated == true, uses GenerateRht128Signs(padded_columns, seed).
[[nodiscard]] std::vector<float> SymmetricDequantizePrefix(
    const SymmetricProgressiveMatrix& matrix,
    std::size_t prefix,
    const std::int8_t* signs = nullptr);

// Online fused reference linear projection: rotates input vectors once via RHT-128 when
// matrix.rotated == true and dots directly against packed 2-bit mid-riser stages without
// ever materializing an FP32 weight matrix.
[[nodiscard]] std::vector<float> SymmetricLinearFused(
    const float* inputs,
    std::size_t batch_size,
    const SymmetricProgressiveMatrix& matrix,
    std::size_t prefix,
    const std::int8_t* signs = nullptr,
    const float* bias = nullptr);

}  // namespace harpq::native_runtime

#endif  // HARPQ_NATIVE_SYMMETRIC_PROGRESSIVE_HPP_
