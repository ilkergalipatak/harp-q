#include "harpq/native/symmetric_progressive.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace harpq::native_runtime {
namespace {

constexpr float kInvSqrt128 = 0.08838834764831844F;  // 1 / sqrt(128)

std::uint64_t SplitMix64Next(std::uint64_t& state) noexcept {
  std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

bool IsValidGroupSize(std::size_t group_size) noexcept {
  return group_size == 32U || group_size == 64U || group_size == 128U;
}

void ValidateSymmetricMatrix(const SymmetricProgressiveMatrix& matrix,
                             std::size_t prefix) {
  const MatrixGeometry& g = matrix.geometry;
  if (g.original_rows == 0 || g.original_columns == 0 || g.padded_rows == 0 ||
      g.padded_columns == 0 || g.tile_rows != 128 || g.tile_columns != 128 ||
      !IsValidGroupSize(g.group_size)) {
    throw std::invalid_argument(
        "symmetric progressive requires positive dimensions, 128x128 tiles, and group_size in {32, 64, 128}");
  }
  if (g.padded_rows < g.original_rows || g.padded_columns < g.original_columns ||
      g.padded_rows % g.tile_rows != 0 || g.padded_columns % g.tile_columns != 0) {
    throw std::invalid_argument("invalid padded geometry for symmetric progressive matrix");
  }
  if (matrix.stages.empty() || matrix.stages.size() > kMaximumStageCount) {
    throw std::invalid_argument("stage count must be in [1, 4]");
  }
  if (prefix > matrix.stages.size()) {
    throw std::invalid_argument("prefix exceeds available stages");
  }
  const std::size_t expected_code_bytes = (g.padded_rows * g.padded_columns) / 4U;
  const std::size_t expected_scales = (g.padded_rows * g.padded_columns) / g.group_size;
  if (matrix.stages[0].scale_fp16_bits.size() != expected_scales) {
    throw std::invalid_argument("stage 0 must carry full per-group FP16 scales");
  }
  for (std::size_t s = 0; s < prefix; ++s) {
    const SymmetricStage& st = matrix.stages[s];
    if (st.packed_codes.size() != expected_code_bytes) {
      throw std::invalid_argument("unexpected packed_codes byte length");
    }
    if (!st.scale_fp16_bits.empty() && st.scale_fp16_bits.size() != expected_scales) {
      throw std::invalid_argument("unexpected scale_fp16_bits length");
    }
  }
}

inline float ResolveStageScale(const SymmetricProgressiveMatrix& matrix,
                               std::size_t stage_idx,
                               std::size_t scale_offset) noexcept {
  const SymmetricStage& st = matrix.stages[stage_idx];
  if (!st.scale_fp16_bits.empty()) {
    return Fp16BitsToFloat(st.scale_fp16_bits[scale_offset]);
  }
  const float base = Fp16BitsToFloat(matrix.stages[0].scale_fp16_bits[scale_offset]);
  float factor = 1.0F;
  for (std::size_t k = 0; k < stage_idx; ++k) {
    factor *= 0.25F;
  }
  return base * factor;
}

inline std::size_t ScaleIndexFor(const MatrixGeometry& g,
                                 std::size_t row,
                                 std::size_t col_block,
                                 std::size_t sub_group = 0U) noexcept {
  // Matches Python layout [tile_row, tile_col, row_in_tile, sub_group] where tile=128x128
  // and groups_per_tile_row = 128 / group_size (1 for g=128, 2 for g=64, 4 for g=32).
  const std::size_t tile_cols = g.padded_columns / 128U;
  const std::size_t tile_row = row / 128U;
  const std::size_t row_in_tile = row % 128U;
  const std::size_t groups_per_tile_row = 128U / g.group_size;
  return ((((tile_row * tile_cols + col_block) * 128U) + row_in_tile) * groups_per_tile_row) +
         sub_group;
}

}  // namespace

float Fp16BitsToFloat(std::uint16_t bits) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16;
  std::uint32_t exp = (bits >> 10) & 0x1FU;
  std::uint32_t mant = bits & 0x03FFU;
  std::uint32_t f32_bits = 0;

  if (exp == 0U) {
    if (mant == 0U) {
      f32_bits = sign;
    } else {
      // Subnormal binary16 -> normalized binary32
      exp = 127U - 14U;
      while ((mant & 0x0400U) == 0U) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFU;
      f32_bits = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 0x1FU) {
    f32_bits = sign | 0x7F800000U | (mant << 13);
  } else {
    f32_bits = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
  }
  float out = 0.0F;
  std::memcpy(&out, &f32_bits, sizeof(out));
  return out;
}

std::uint16_t FloatToFp16Bits(float value) noexcept {
  std::uint32_t f32 = 0;
  std::memcpy(&f32, &value, sizeof(f32));
  const std::uint16_t sign = static_cast<std::uint16_t>((f32 >> 16) & 0x8000U);
  const std::uint32_t exp = (f32 >> 23) & 0xFFU;
  const std::uint32_t mant = f32 & 0x007FFFFFU;

  if (exp == 0xFFU) {
    if (mant == 0U) {
      return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    std::uint16_t nan_mant = static_cast<std::uint16_t>(mant >> 13);
    if (nan_mant == 0U) nan_mant = 1U;
    return static_cast<std::uint16_t>(sign | 0x7C00U | nan_mant);
  }

  const int unbiased = static_cast<int>(exp) - 127;
  if (unbiased > 15) {
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  if (unbiased < -24) {
    return sign;
  }
  if (unbiased < -14) {
    // Subnormal binary16 with round-to-nearest-even
    const std::uint32_t full_mant = mant | 0x00800000U;
    const unsigned int shift = static_cast<unsigned int>(-14 - unbiased + 13);
    const std::uint32_t half_lsb = 1U << (shift - 1U);
    const std::uint32_t mask = (1U << shift) - 1U;
    std::uint32_t rounded = full_mant >> shift;
    const std::uint32_t rem = full_mant & mask;
    if (rem > half_lsb || (rem == half_lsb && (rounded & 1U))) {
      ++rounded;
    }
    return static_cast<std::uint16_t>(sign | rounded);
  }

  std::uint32_t h_exp = static_cast<std::uint32_t>(unbiased + 15);
  std::uint32_t h_mant = mant >> 13;
  const std::uint32_t rem = mant & 0x1FFFU;
  if (rem > 0x1000U || (rem == 0x1000U && (h_mant & 1U))) {
    ++h_mant;
    if (h_mant == 0x0400U) {
      h_mant = 0U;
      ++h_exp;
      if (h_exp >= 31U) {
        return static_cast<std::uint16_t>(sign | 0x7C00U);
      }
    }
  }
  return static_cast<std::uint16_t>(sign | (h_exp << 10) | h_mant);
}

std::vector<std::int8_t> GenerateRht128Signs(std::size_t padded_columns,
                                             std::uint64_t seed) {
  if (padded_columns == 0 || padded_columns % kRhtBlockSize != 0) {
    throw std::invalid_argument("padded_columns must be a positive multiple of 128");
  }
  std::vector<std::int8_t> signs(padded_columns);
  std::uint64_t state = seed;
  for (std::size_t i = 0; i < padded_columns; ++i) {
    signs[i] = (SplitMix64Next(state) & 1ULL) ? static_cast<std::int8_t>(1)
                                              : static_cast<std::int8_t>(-1);
  }
  return signs;
}

void FwhtBlockInPlace(float* data, std::size_t count, std::size_t block_size) {
  if (!IsValidGroupSize(block_size) || count == 0 || count % block_size != 0) {
    throw std::invalid_argument(
        "FwhtBlockInPlace requires block_size in {32, 64, 128} and positive multiple count");
  }
  const float inv_sqrt = (block_size == 128U)
                             ? kInvSqrt128
                             : (block_size == 64U ? 0.125F : (1.0F / std::sqrt(32.0F)));
  const std::size_t blocks = count / block_size;
  for (std::size_t b = 0; b < blocks; ++b) {
    float* x = data + b * block_size;
    for (std::size_t step = 1; step < block_size; step <<= 1) {
      const std::size_t span = step << 1;
      for (std::size_t base = 0; base < block_size; base += span) {
        for (std::size_t k = 0; k < step; ++k) {
          const float u = x[base + k];
          const float v = x[base + k + step];
          x[base + k] = u + v;
          x[base + k + step] = u - v;
        }
      }
    }
    for (std::size_t k = 0; k < block_size; ++k) {
      x[k] *= inv_sqrt;
    }
  }
}

void Fwht128InPlace(float* data, std::size_t count) {
  FwhtBlockInPlace(data, count, kRhtBlockSize);
}

std::vector<float> RhtForward(const float* data,
                              std::size_t rows,
                              std::size_t cols,
                              const std::int8_t* signs,
                              std::size_t padded_cols,
                              std::size_t block_size) {
  if (rows == 0 || cols == 0 || padded_cols < cols ||
      padded_cols % kRhtBlockSize != 0 || signs == nullptr || !IsValidGroupSize(block_size)) {
    throw std::invalid_argument("invalid RhtForward arguments");
  }
  std::vector<float> out(rows * padded_cols, 0.0F);
  for (std::size_t r = 0; r < rows; ++r) {
    float* dst = out.data() + r * padded_cols;
    const float* src = data + r * cols;
    for (std::size_t c = 0; c < cols; ++c) {
      dst[c] = src[c] * static_cast<float>(signs[c]);
    }
  }
  FwhtBlockInPlace(out.data(), out.size(), block_size);
  return out;
}

std::vector<float> RhtInverse(const float* data,
                              std::size_t rows,
                              std::size_t padded_cols,
                              std::size_t original_cols,
                              const std::int8_t* signs,
                              std::size_t block_size) {
  if (rows == 0 || original_cols == 0 || padded_cols < original_cols ||
      padded_cols % kRhtBlockSize != 0 || signs == nullptr || !IsValidGroupSize(block_size)) {
    throw std::invalid_argument("invalid RhtInverse arguments");
  }
  std::vector<float> tmp(data, data + rows * padded_cols);
  FwhtBlockInPlace(tmp.data(), tmp.size(), block_size);
  std::vector<float> out(rows * original_cols);
  for (std::size_t r = 0; r < rows; ++r) {
    const float* src = tmp.data() + r * padded_cols;
    float* dst = out.data() + r * original_cols;
    for (std::size_t c = 0; c < original_cols; ++c) {
      dst[c] = src[c] * static_cast<float>(signs[c]);
    }
  }
  return out;
}

std::vector<float> Rht128Forward(const float* data,
                                 std::size_t rows,
                                 std::size_t cols,
                                 const std::int8_t* signs,
                                 std::size_t padded_cols) {
  return RhtForward(data, rows, cols, signs, padded_cols, kRhtBlockSize);
}

std::vector<float> Rht128Inverse(const float* data,
                                 std::size_t rows,
                                 std::size_t padded_cols,
                                 std::size_t original_cols,
                                 const std::int8_t* signs) {
  return RhtInverse(data, rows, padded_cols, original_cols, signs, kRhtBlockSize);
}

std::vector<float> SymmetricDequantizePrefix(
    const SymmetricProgressiveMatrix& matrix,
    std::size_t prefix,
    const std::int8_t* signs) {
  ValidateSymmetricMatrix(matrix, prefix);
  const MatrixGeometry& g = matrix.geometry;
  std::vector<float> padded(g.padded_rows * g.padded_columns, 0.0F);
  const std::size_t blocks_per_row = g.padded_columns / kRhtBlockSize;

  const std::size_t groups_per_blk = kRhtBlockSize / g.group_size;
  const std::size_t bytes_per_grp = g.group_size / 4U;

  for (std::size_t s = 0; s < prefix; ++s) {
    const std::uint8_t* codes = matrix.stages[s].packed_codes.data();
    for (std::size_t r = 0; r < g.padded_rows; ++r) {
      float* dst_row = padded.data() + r * g.padded_columns;
      const std::size_t row_byte_base = (r * g.padded_columns) / 4U;
      for (std::size_t blk = 0; blk < blocks_per_row; ++blk) {
        const std::uint8_t* blk_bytes = codes + row_byte_base + blk * 32U;
        float* dst_blk = dst_row + blk * 128U;
        for (std::size_t sg = 0; sg < groups_per_blk; ++sg) {
          const float scale = ResolveStageScale(matrix, s, ScaleIndexFor(g, r, blk, sg));
          if (scale == 0.0F) continue;
          const std::uint8_t* grp_bytes = blk_bytes + sg * bytes_per_grp;
          float* dst_grp = dst_blk + sg * g.group_size;
          for (std::size_t bi = 0; bi < bytes_per_grp; ++bi) {
            const std::uint8_t byte = grp_bytes[bi];
            const std::size_t c = bi * 4U;
            dst_grp[c + 0] += static_cast<float>(static_cast<int>((byte >> 0) & 3U) * 2 - 3) * scale;
            dst_grp[c + 1] += static_cast<float>(static_cast<int>((byte >> 2) & 3U) * 2 - 3) * scale;
            dst_grp[c + 2] += static_cast<float>(static_cast<int>((byte >> 4) & 3U) * 2 - 3) * scale;
            dst_grp[c + 3] += static_cast<float>(static_cast<int>((byte >> 6) & 3U) * 2 - 3) * scale;
          }
        }
      }
    }
  }

  if (matrix.rotated) {
    std::vector<std::int8_t> owned_signs;
    if (signs == nullptr) {
      owned_signs = GenerateRht128Signs(g.padded_columns, matrix.seed);
      signs = owned_signs.data();
    }
    return RhtInverse(padded.data(), g.original_rows, g.padded_columns,
                      g.original_columns, signs, g.group_size);
  }

  std::vector<float> out(g.original_rows * g.original_columns);
  for (std::size_t r = 0; r < g.original_rows; ++r) {
    std::memcpy(out.data() + r * g.original_columns,
                padded.data() + r * g.padded_columns,
                g.original_columns * sizeof(float));
  }
  return out;
}

std::vector<float> SymmetricLinearFused(
    const float* inputs,
    std::size_t batch_size,
    const SymmetricProgressiveMatrix& matrix,
    std::size_t prefix,
    const std::int8_t* signs,
    const float* bias) {
  ValidateSymmetricMatrix(matrix, prefix);
  if (inputs == nullptr || batch_size == 0) {
    throw std::invalid_argument("inputs must be non-null with batch_size > 0");
  }
  const MatrixGeometry& g = matrix.geometry;
  std::vector<float> outputs(batch_size * g.original_rows, 0.0F);
  if (bias != nullptr) {
    for (std::size_t b = 0; b < batch_size; ++b) {
      std::memcpy(outputs.data() + b * g.original_rows, bias,
                  g.original_rows * sizeof(float));
    }
  }
  if (prefix == 0) {
    return outputs;
  }

  // Prepare input buffer: either rotated once via matched RHT-g or zero-padded to padded_columns.
  std::vector<float> x_work;
  if (matrix.rotated) {
    std::vector<std::int8_t> owned_signs;
    if (signs == nullptr) {
      owned_signs = GenerateRht128Signs(g.padded_columns, matrix.seed);
      signs = owned_signs.data();
    }
    x_work = RhtForward(inputs, batch_size, g.original_columns, signs, g.padded_columns, g.group_size);
  } else {
    x_work.assign(batch_size * g.padded_columns, 0.0F);
    for (std::size_t b = 0; b < batch_size; ++b) {
      std::memcpy(x_work.data() + b * g.padded_columns,
                  inputs + b * g.original_columns,
                  g.original_columns * sizeof(float));
    }
  }

  const std::size_t blocks_per_row = g.padded_columns / kRhtBlockSize;
  const std::size_t groups_per_blk = kRhtBlockSize / g.group_size;
  const std::size_t bytes_per_grp = g.group_size / 4U;
  for (std::size_t b = 0; b < batch_size; ++b) {
    const float* x_row = x_work.data() + b * g.padded_columns;
    float* y_row = outputs.data() + b * g.original_rows;
    for (std::size_t r = 0; r < g.original_rows; ++r) {
      float acc = y_row[r];
      const std::size_t row_byte_base = (r * g.padded_columns) / 4U;
      for (std::size_t blk = 0; blk < blocks_per_row; ++blk) {
        const float* x_blk = x_row + blk * 128U;
        float blk_acc = 0.0F;
        for (std::size_t sg = 0; sg < groups_per_blk; ++sg) {
          const float* x_grp = x_blk + sg * g.group_size;
          const std::size_t s_idx = ScaleIndexFor(g, r, blk, sg);
          for (std::size_t s = 0; s < prefix; ++s) {
            const float scale = ResolveStageScale(matrix, s, s_idx);
            if (scale == 0.0F) continue;
            const std::uint8_t* grp_bytes =
                matrix.stages[s].packed_codes.data() + row_byte_base + blk * 32U + sg * bytes_per_grp;
            float stage_dot = 0.0F;
            for (std::size_t bi = 0; bi < bytes_per_grp; ++bi) {
              const std::uint8_t byte = grp_bytes[bi];
              const std::size_t c = bi * 4U;
              stage_dot +=
                  x_grp[c + 0] * static_cast<float>(static_cast<int>((byte >> 0) & 3U) * 2 - 3) +
                  x_grp[c + 1] * static_cast<float>(static_cast<int>((byte >> 2) & 3U) * 2 - 3) +
                  x_grp[c + 2] * static_cast<float>(static_cast<int>((byte >> 4) & 3U) * 2 - 3) +
                  x_grp[c + 3] * static_cast<float>(static_cast<int>((byte >> 6) & 3U) * 2 - 3);
            }
            blk_acc += stage_dot * scale;
          }
        }
        acc += blk_acc;
      }
      y_row[r] = acc;
    }
  }
  return outputs;
}

}  // namespace harpq::native_runtime
