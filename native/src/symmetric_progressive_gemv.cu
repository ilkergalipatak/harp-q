#include "harpq/symmetric_progressive_gemv.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace harpq::native_runtime {
namespace {

constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;  // 128 threads = 4 output rows/block
constexpr float kInvSqrt128Device = 0.08838834764831844F;

static_assert(std::is_trivially_copyable_v<SymmetricGemvDeviceView>,
              "device view must be trivially copyable for CUDA kernel launch");

void CheckCuda(cudaError_t status, const char* op) {
  if (status != cudaSuccess) {
    std::ostringstream oss;
    oss << op << " failed: " << cudaGetErrorName(status) << " ("
        << cudaGetErrorString(status) << ')';
    throw std::runtime_error(oss.str());
  }
}

__global__ void Rht128InputBatchKernel(const float* __restrict__ input,
                                       const std::int8_t* __restrict__ signs,
                                       float* __restrict__ output,
                                       std::uint64_t original_columns,
                                       std::uint64_t padded_columns,
                                       bool rotated) {
  __shared__ float smem[128];
  const std::uint64_t tid = static_cast<std::uint64_t>(threadIdx.x);
  const std::uint64_t col = static_cast<std::uint64_t>(blockIdx.x) * 128ULL + tid;
  const std::uint64_t b = static_cast<std::uint64_t>(blockIdx.y);
  const float val = (col < original_columns) ? input[b * original_columns + col] : 0.0F;
  float* out_row = output + b * padded_columns;
  if (!rotated) {
    out_row[col] = val;
    return;
  }
  smem[tid] = val * static_cast<float>(signs[col]);
  __syncthreads();

  // Exact 7-stage 128-point Walsh-Hadamard butterfly in shared memory.
  for (unsigned int step = 1U; step < 128U; step <<= 1U) {
    const unsigned int pair = static_cast<unsigned int>(tid) ^ step;
    const float a = smem[tid];
    const float b_val = smem[pair];
    const float res = ((tid & step) == 0U) ? (a + b_val) : (b_val - a);
    __syncthreads();
    smem[tid] = res;
    __syncthreads();
  }
  out_row[col] = smem[tid] * kInvSqrt128Device;
}

__device__ __forceinline__ float DecodeMidriser4(std::uint8_t byte,
                                                 const float4& x4) noexcept {
  const float l0 = static_cast<float>(static_cast<int>((byte >> 0) & 3U) * 2 - 3);
  const float l1 = static_cast<float>(static_cast<int>((byte >> 2) & 3U) * 2 - 3);
  const float l2 = static_cast<float>(static_cast<int>((byte >> 4) & 3U) * 2 - 3);
  const float l3 = static_cast<float>(static_cast<int>((byte >> 6) & 3U) * 2 - 3);
  return fmaf(l0, x4.x, fmaf(l1, x4.y, fmaf(l2, x4.z, l3 * x4.w)));
}

template <int kPrefix>
__device__ __forceinline__ float DecodeNestedByte4(std::uint8_t b0,
                                                   std::uint8_t b1,
                                                   std::uint8_t b2,
                                                   std::uint8_t b3,
                                                   const float4& x4) noexcept {
  auto level = [&](unsigned int shift) -> float {
    unsigned int code = (b0 >> shift) & 3U;
    if constexpr (kPrefix >= 2) code = (code << 2) | ((b1 >> shift) & 3U);
    if constexpr (kPrefix >= 3) code = (code << 2) | ((b2 >> shift) & 3U);
    if constexpr (kPrefix >= 4) code = (code << 2) | ((b3 >> shift) & 3U);
    constexpr int kBias = (1 << (2 * kPrefix)) - 1;
    return static_cast<float>(static_cast<int>(code) * 2 - kBias);
  };
  return fmaf(level(0U), x4.x, fmaf(level(2U), x4.y, fmaf(level(4U), x4.z, level(6U) * x4.w)));
}

template <int kPrefix>
__device__ __forceinline__ float NestedScaleMul() noexcept {
  if constexpr (kPrefix == 1) return 1.0F;
  if constexpr (kPrefix == 2) return 0.25F;
  if constexpr (kPrefix == 3) return 0.0625F;
  return 0.015625F;
}

__device__ __forceinline__ float HalfBitsToFloatDevice(std::uint16_t bits) noexcept {
  __half h = __ushort_as_half(bits);
  return __half2float(h);
}

template <int kPrefix, bool kNested, bool kAlignedU32>
__global__ __launch_bounds__(kThreadsPerBlock) void SymmetricProgressiveGemvBatchKernel(
    const float* __restrict__ x_work,
    const float* __restrict__ bias,
    float* __restrict__ output,
    SymmetricGemvDeviceView mat) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const std::uint64_t row =
      static_cast<std::uint64_t>(blockIdx.x) * kWarpsPerBlock +
      static_cast<std::uint64_t>(warp_in_block);
  const std::uint64_t b = static_cast<std::uint64_t>(blockIdx.y);
  if (row >= mat.original_rows) return;

  float* out_row = output + b * mat.original_rows;
  if constexpr (kPrefix == 0) {
    if (lane == 0) {
      out_row[row] = (bias != nullptr) ? bias[row] : 0.0F;
    }
    return;
  }

  const std::uint64_t col_blocks = mat.padded_columns >> 7;  // / 128
  const std::uint64_t tile_row = row >> 7;
  const std::uint64_t row_in_tile = row & 127ULL;
  const std::uint64_t row_byte_base = (row * mat.padded_columns) >> 2;  // / 4

  const float4* x_vec = reinterpret_cast<const float4*>(x_work + b * mat.padded_columns);
  float acc = 0.0F;
  std::uint64_t blk = 0;

  // Fast 4-block vectorized path: 32 lanes load 32 contiguous uint32_t = 128 bytes (full cache line)
  // covering 4 consecutive 128-column blocks (512 weights) per warp iteration.
  if constexpr (kAlignedU32) {
    const int sub_blk = lane >> 3;      // 0..3 (which of the 4 blocks)
    const int word_in_blk = lane & 7;   // 0..7 (4 bytes = 16 weights per lane)
    const int scale_src_lane = lane & ~7;
    const std::uint64_t row_word_base = row_byte_base >> 2;
    const auto* c0_u32 = reinterpret_cast<const std::uint32_t*>(mat.stages[0].packed_codes);
    const auto* c1_u32 = (kPrefix >= 2)
                             ? reinterpret_cast<const std::uint32_t*>(mat.stages[1].packed_codes)
                             : nullptr;
    const auto* c2_u32 = (kPrefix >= 3)
                             ? reinterpret_cast<const std::uint32_t*>(mat.stages[2].packed_codes)
                             : nullptr;
    const auto* c3_u32 = (kPrefix >= 4)
                             ? reinterpret_cast<const std::uint32_t*>(mat.stages[3].packed_codes)
                             : nullptr;

    for (; blk + 3ULL < col_blocks; blk += 4ULL) {
      const std::uint64_t cur_blk = blk + static_cast<std::uint64_t>(sub_blk);
      const std::uint64_t scale_idx = ((tile_row * col_blocks + cur_blk) << 7) + row_in_tile;
      const std::uint64_t word_offset = row_word_base + (blk << 3) + static_cast<std::uint64_t>(lane);
      const std::uint64_t x4_base = (cur_blk << 5) + (static_cast<std::uint64_t>(word_in_blk) << 2);

      // Only 1 lane per 8-lane sub-block loads FP16 scale, then warp-shuffle broadcasts it.
      float s0 = 0.0F;
      if (word_in_blk == 0) {
        s0 = HalfBitsToFloatDevice(__ldg(mat.stages[0].scale_fp16_bits + scale_idx));
      }
      s0 = __shfl_sync(0xFFFFFFFFU, s0, scale_src_lane);

      const std::uint32_t w0 = __ldg(c0_u32 + word_offset);
      const std::uint32_t w1 = (kPrefix >= 2) ? __ldg(c1_u32 + word_offset) : 0U;
      const std::uint32_t w2 = (kPrefix >= 3) ? __ldg(c2_u32 + word_offset) : 0U;
      const std::uint32_t w3 = (kPrefix >= 4) ? __ldg(c3_u32 + word_offset) : 0U;

      const float4 x0 = __ldg(x_vec + x4_base + 0ULL);
      const float4 x1 = __ldg(x_vec + x4_base + 1ULL);
      const float4 x2 = __ldg(x_vec + x4_base + 2ULL);
      const float4 x3 = __ldg(x_vec + x4_base + 3ULL);

      if constexpr (kNested) {
        float sub_sum = DecodeNestedByte4<kPrefix>(
            static_cast<std::uint8_t>(w0 & 0xFFU),
            static_cast<std::uint8_t>(w1 & 0xFFU),
            static_cast<std::uint8_t>(w2 & 0xFFU),
            static_cast<std::uint8_t>(w3 & 0xFFU), x0);
        sub_sum += DecodeNestedByte4<kPrefix>(
            static_cast<std::uint8_t>((w0 >> 8) & 0xFFU),
            static_cast<std::uint8_t>((w1 >> 8) & 0xFFU),
            static_cast<std::uint8_t>((w2 >> 8) & 0xFFU),
            static_cast<std::uint8_t>((w3 >> 8) & 0xFFU), x1);
        sub_sum += DecodeNestedByte4<kPrefix>(
            static_cast<std::uint8_t>((w0 >> 16) & 0xFFU),
            static_cast<std::uint8_t>((w1 >> 16) & 0xFFU),
            static_cast<std::uint8_t>((w2 >> 16) & 0xFFU),
            static_cast<std::uint8_t>((w3 >> 16) & 0xFFU), x2);
        sub_sum += DecodeNestedByte4<kPrefix>(
            static_cast<std::uint8_t>((w0 >> 24) & 0xFFU),
            static_cast<std::uint8_t>((w1 >> 24) & 0xFFU),
            static_cast<std::uint8_t>((w2 >> 24) & 0xFFU),
            static_cast<std::uint8_t>((w3 >> 24) & 0xFFU), x3);
        acc = fmaf(sub_sum, s0 * NestedScaleMul<kPrefix>(), acc);
      } else {
        auto dot_u32 = [&](std::uint32_t w) -> float {
          float s = DecodeMidriser4(static_cast<std::uint8_t>(w & 0xFFU), x0);
          s += DecodeMidriser4(static_cast<std::uint8_t>((w >> 8) & 0xFFU), x1);
          s += DecodeMidriser4(static_cast<std::uint8_t>((w >> 16) & 0xFFU), x2);
          s += DecodeMidriser4(static_cast<std::uint8_t>((w >> 24) & 0xFFU), x3);
          return s;
        };
        float blk_sum = dot_u32(w0) * s0;
        if constexpr (kPrefix >= 2) {
          float s1 = s0 * 0.25F;
          if (mat.stages[1].scale_fp16_bits != nullptr) {
            if (word_in_blk == 0) {
              s1 = HalfBitsToFloatDevice(__ldg(mat.stages[1].scale_fp16_bits + scale_idx));
            }
            s1 = __shfl_sync(0xFFFFFFFFU, s1, scale_src_lane);
          }
          blk_sum = fmaf(dot_u32(w1), s1, blk_sum);
        }
        if constexpr (kPrefix >= 3) {
          float s2 = s0 * 0.0625F;
          if (mat.stages[2].scale_fp16_bits != nullptr) {
            if (word_in_blk == 0) {
              s2 = HalfBitsToFloatDevice(__ldg(mat.stages[2].scale_fp16_bits + scale_idx));
            }
            s2 = __shfl_sync(0xFFFFFFFFU, s2, scale_src_lane);
          }
          blk_sum = fmaf(dot_u32(w2), s2, blk_sum);
        }
        if constexpr (kPrefix >= 4) {
          float s3 = s0 * 0.015625F;
          if (mat.stages[3].scale_fp16_bits != nullptr) {
            if (word_in_blk == 0) {
              s3 = HalfBitsToFloatDevice(__ldg(mat.stages[3].scale_fp16_bits + scale_idx));
            }
            s3 = __shfl_sync(0xFFFFFFFFU, s3, scale_src_lane);
          }
          blk_sum = fmaf(dot_u32(w3), s3, blk_sum);
        }
        acc += blk_sum;
      }
    }
  }

  // Exact 1-block-per-iteration tail loop (handles col_blocks % 4 != 0 or unaligned pointers).
  for (; blk < col_blocks; ++blk) {
    const float4 x4 = __ldg(x_vec + (blk << 5) + static_cast<std::uint64_t>(lane));
    const std::uint64_t scale_idx = ((tile_row * col_blocks + blk) << 7) + row_in_tile;
    const std::uint64_t byte_offset = row_byte_base + (blk << 5) + static_cast<std::uint64_t>(lane);

    float s0 = 0.0F;
    if (lane == 0) {
      s0 = HalfBitsToFloatDevice(__ldg(mat.stages[0].scale_fp16_bits + scale_idx));
    }
    s0 = __shfl_sync(0xFFFFFFFFU, s0, 0);

    const std::uint8_t b0 = __ldg(mat.stages[0].packed_codes + byte_offset);
    if constexpr (kNested) {
      const std::uint8_t b1 = (kPrefix >= 2) ? __ldg(mat.stages[1].packed_codes + byte_offset) : 0U;
      const std::uint8_t b2 = (kPrefix >= 3) ? __ldg(mat.stages[2].packed_codes + byte_offset) : 0U;
      const std::uint8_t b3 = (kPrefix >= 4) ? __ldg(mat.stages[3].packed_codes + byte_offset) : 0U;
      acc = fmaf(DecodeNestedByte4<kPrefix>(b0, b1, b2, b3, x4),
                 s0 * NestedScaleMul<kPrefix>(), acc);
    } else {
      float blk_sum = DecodeMidriser4(b0, x4) * s0;
      if constexpr (kPrefix >= 2) {
        float s1 = s0 * 0.25F;
        if (mat.stages[1].scale_fp16_bits != nullptr) {
          if (lane == 0) s1 = HalfBitsToFloatDevice(__ldg(mat.stages[1].scale_fp16_bits + scale_idx));
          s1 = __shfl_sync(0xFFFFFFFFU, s1, 0);
        }
        blk_sum = fmaf(DecodeMidriser4(__ldg(mat.stages[1].packed_codes + byte_offset), x4), s1, blk_sum);
      }
      if constexpr (kPrefix >= 3) {
        float s2 = s0 * 0.0625F;
        if (mat.stages[2].scale_fp16_bits != nullptr) {
          if (lane == 0) s2 = HalfBitsToFloatDevice(__ldg(mat.stages[2].scale_fp16_bits + scale_idx));
          s2 = __shfl_sync(0xFFFFFFFFU, s2, 0);
        }
        blk_sum = fmaf(DecodeMidriser4(__ldg(mat.stages[2].packed_codes + byte_offset), x4), s2, blk_sum);
      }
      if constexpr (kPrefix >= 4) {
        float s3 = s0 * 0.015625F;
        if (mat.stages[3].scale_fp16_bits != nullptr) {
          if (lane == 0) s3 = HalfBitsToFloatDevice(__ldg(mat.stages[3].scale_fp16_bits + scale_idx));
          s3 = __shfl_sync(0xFFFFFFFFU, s3, 0);
        }
        blk_sum = fmaf(DecodeMidriser4(__ldg(mat.stages[3].packed_codes + byte_offset), x4), s3, blk_sum);
      }
      acc += blk_sum;
    }
  }

  // Exact warp reduction across 32 lanes.
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
  }
  if (lane == 0) {
    if (bias != nullptr) acc += bias[row];
    out_row[row] = acc;
  }
}

// ============================================================================
// FP16-I/O, FP32-accumulate kernels (G54): RHT-128, GEMV, Fused Gate+Up+SiLU, Fused QKV
// ============================================================================

__global__ void Rht128InputBatchF16Kernel(const __half* __restrict__ input,
                                          const std::int8_t* __restrict__ signs,
                                          __half* __restrict__ output,
                                          std::uint64_t original_columns,
                                          std::uint64_t padded_columns,
                                          bool rotated) {
  __shared__ float smem[128];
  const std::uint64_t tid = static_cast<std::uint64_t>(threadIdx.x);
  const std::uint64_t col = static_cast<std::uint64_t>(blockIdx.x) * 128ULL + tid;
  const std::uint64_t b = static_cast<std::uint64_t>(blockIdx.y);
  const float val = (col < original_columns) ? __half2float(input[b * original_columns + col]) : 0.0F;
  __half* out_row = output + b * padded_columns;
  if (!rotated) {
    out_row[col] = __float2half(val);
    return;
  }
  smem[tid] = val * static_cast<float>(signs[col]);
  __syncthreads();

  for (unsigned int step = 1U; step < 128U; step <<= 1U) {
    const unsigned int pair = static_cast<unsigned int>(tid) ^ step;
    const float a = smem[tid];
    const float b_val = smem[pair];
    const float res = ((tid & step) == 0U) ? (a + b_val) : (b_val - a);
    __syncthreads();
    smem[tid] = res;
    __syncthreads();
  }
  out_row[col] = __float2half(smem[tid] * kInvSqrt128Device);
}

__device__ __forceinline__ void UnpackHalf8ToTwoFloat4(const uint4& u,
                                                       float4& lo,
                                                       float4& hi) noexcept {
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
  lo = make_float4(f0.x, f0.y, f1.x, f1.y);
  hi = make_float4(f2.x, f2.y, f3.x, f3.y);
}

__device__ __forceinline__ float4 UnpackHalf4ToFloat4(const uint2& u) noexcept {
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <int kPrefix, bool kNested, bool kUseU32>
__device__ __forceinline__ float WarpDotRowF16(const __half* __restrict__ x_row,
                                               const SymmetricGemvDeviceView& mat,
                                               std::uint64_t row,
                                               int lane) noexcept {
  if constexpr (kPrefix == 0) {
    return 0.0F;
  }
  const std::uint64_t col_blocks = mat.padded_columns >> 7;
  const std::uint64_t tile_row = row >> 7;
  const std::uint64_t row_in_tile = row & 127ULL;
  const std::uint64_t row_byte_base = (row * mat.padded_columns) >> 2;
  float acc = 0.0F;
  std::uint64_t blk = 0;

  if constexpr (kUseU32) {
    const int sub_blk = lane >> 3;
    const int word_in_blk = lane & 7;
    const int scale_src_lane = lane & ~7;
    const std::uint64_t row_word_base = row_byte_base >> 2;
    const auto* x_u4 = reinterpret_cast<const uint4*>(x_row);
    const auto* c0_u32 = reinterpret_cast<const std::uint32_t*>(mat.stages[0].packed_codes);
    const auto* c1_u32 = (kPrefix >= 2)
                             ? reinterpret_cast<const std::uint32_t*>(mat.stages[1].packed_codes)
                             : nullptr;
    const auto* c2_u32 = (kPrefix >= 3)
                             ? reinterpret_cast<const std::uint32_t*>(mat.stages[2].packed_codes)
                             : nullptr;
    const auto* c3_u32 = (kPrefix >= 4)
                             ? reinterpret_cast<const std::uint32_t*>(mat.stages[3].packed_codes)
                             : nullptr;

    for (; blk + 3ULL < col_blocks; blk += 4ULL) {
      const std::uint64_t cur_blk = blk + static_cast<std::uint64_t>(sub_blk);
      const std::uint64_t scale_idx = ((tile_row * col_blocks + cur_blk) << 7) + row_in_tile;
      const std::uint64_t word_offset = row_word_base + (blk << 3) + static_cast<std::uint64_t>(lane);
      const std::uint64_t u4_base = (cur_blk << 4) + (static_cast<std::uint64_t>(word_in_blk) << 1);

      float s0 = 0.0F;
      if (word_in_blk == 0) {
        s0 = HalfBitsToFloatDevice(__ldg(mat.stages[0].scale_fp16_bits + scale_idx));
      }
      s0 = __shfl_sync(0xFFFFFFFFU, s0, scale_src_lane);

      const std::uint32_t w0 = __ldg(c0_u32 + word_offset);
      const std::uint32_t w1 = (kPrefix >= 2) ? __ldg(c1_u32 + word_offset) : 0U;
      const std::uint32_t w2 = (kPrefix >= 3) ? __ldg(c2_u32 + word_offset) : 0U;
      const std::uint32_t w3 = (kPrefix >= 4) ? __ldg(c3_u32 + word_offset) : 0U;

      // Only TWO 128-bit loads for all 16 FP16 activations!
      float4 x0, x1, x2, x3;
      UnpackHalf8ToTwoFloat4(__ldg(x_u4 + u4_base + 0ULL), x0, x1);
      UnpackHalf8ToTwoFloat4(__ldg(x_u4 + u4_base + 1ULL), x2, x3);

      if constexpr (kNested) {
        float sub_sum = DecodeNestedByte4<kPrefix>(
            static_cast<std::uint8_t>(w0 & 0xFFU),
            static_cast<std::uint8_t>(w1 & 0xFFU),
            static_cast<std::uint8_t>(w2 & 0xFFU),
            static_cast<std::uint8_t>(w3 & 0xFFU), x0);
        sub_sum += DecodeNestedByte4<kPrefix>(
            static_cast<std::uint8_t>((w0 >> 8) & 0xFFU),
            static_cast<std::uint8_t>((w1 >> 8) & 0xFFU),
            static_cast<std::uint8_t>((w2 >> 8) & 0xFFU),
            static_cast<std::uint8_t>((w3 >> 8) & 0xFFU), x1);
        sub_sum += DecodeNestedByte4<kPrefix>(
            static_cast<std::uint8_t>((w0 >> 16) & 0xFFU),
            static_cast<std::uint8_t>((w1 >> 16) & 0xFFU),
            static_cast<std::uint8_t>((w2 >> 16) & 0xFFU),
            static_cast<std::uint8_t>((w3 >> 16) & 0xFFU), x2);
        sub_sum += DecodeNestedByte4<kPrefix>(
            static_cast<std::uint8_t>((w0 >> 24) & 0xFFU),
            static_cast<std::uint8_t>((w1 >> 24) & 0xFFU),
            static_cast<std::uint8_t>((w2 >> 24) & 0xFFU),
            static_cast<std::uint8_t>((w3 >> 24) & 0xFFU), x3);
        acc = fmaf(sub_sum, s0 * NestedScaleMul<kPrefix>(), acc);
      } else {
        auto dot_u32 = [&](std::uint32_t w) -> float {
          float s = DecodeMidriser4(static_cast<std::uint8_t>(w & 0xFFU), x0);
          s += DecodeMidriser4(static_cast<std::uint8_t>((w >> 8) & 0xFFU), x1);
          s += DecodeMidriser4(static_cast<std::uint8_t>((w >> 16) & 0xFFU), x2);
          s += DecodeMidriser4(static_cast<std::uint8_t>((w >> 24) & 0xFFU), x3);
          return s;
        };
        float blk_sum = dot_u32(w0) * s0;
        if constexpr (kPrefix >= 2) {
          float s1 = s0 * 0.25F;
          if (mat.stages[1].scale_fp16_bits != nullptr) {
            if (word_in_blk == 0) s1 = HalfBitsToFloatDevice(__ldg(mat.stages[1].scale_fp16_bits + scale_idx));
            s1 = __shfl_sync(0xFFFFFFFFU, s1, scale_src_lane);
          }
          blk_sum = fmaf(dot_u32(w1), s1, blk_sum);
        }
        if constexpr (kPrefix >= 3) {
          float s2 = s0 * 0.0625F;
          if (mat.stages[2].scale_fp16_bits != nullptr) {
            if (word_in_blk == 0) s2 = HalfBitsToFloatDevice(__ldg(mat.stages[2].scale_fp16_bits + scale_idx));
            s2 = __shfl_sync(0xFFFFFFFFU, s2, scale_src_lane);
          }
          blk_sum = fmaf(dot_u32(w2), s2, blk_sum);
        }
        if constexpr (kPrefix >= 4) {
          float s3 = s0 * 0.015625F;
          if (mat.stages[3].scale_fp16_bits != nullptr) {
            if (word_in_blk == 0) s3 = HalfBitsToFloatDevice(__ldg(mat.stages[3].scale_fp16_bits + scale_idx));
            s3 = __shfl_sync(0xFFFFFFFFU, s3, scale_src_lane);
          }
          blk_sum = fmaf(dot_u32(w3), s3, blk_sum);
        }
        acc += blk_sum;
      }
    }
  }

  const auto* x_u2 = reinterpret_cast<const uint2*>(x_row);
  for (; blk < col_blocks; ++blk) {
    const float4 x4 = UnpackHalf4ToFloat4(__ldg(x_u2 + (blk << 5) + static_cast<std::uint64_t>(lane)));
    const std::uint64_t scale_idx = ((tile_row * col_blocks + blk) << 7) + row_in_tile;
    const std::uint64_t byte_offset = row_byte_base + (blk << 5) + static_cast<std::uint64_t>(lane);

    float s0 = 0.0F;
    if (lane == 0) {
      s0 = HalfBitsToFloatDevice(__ldg(mat.stages[0].scale_fp16_bits + scale_idx));
    }
    s0 = __shfl_sync(0xFFFFFFFFU, s0, 0);

    const std::uint8_t b0 = __ldg(mat.stages[0].packed_codes + byte_offset);
    if constexpr (kNested) {
      const std::uint8_t b1 = (kPrefix >= 2) ? __ldg(mat.stages[1].packed_codes + byte_offset) : 0U;
      const std::uint8_t b2 = (kPrefix >= 3) ? __ldg(mat.stages[2].packed_codes + byte_offset) : 0U;
      const std::uint8_t b3 = (kPrefix >= 4) ? __ldg(mat.stages[3].packed_codes + byte_offset) : 0U;
      acc = fmaf(DecodeNestedByte4<kPrefix>(b0, b1, b2, b3, x4),
                 s0 * NestedScaleMul<kPrefix>(), acc);
    } else {
      float blk_sum = DecodeMidriser4(b0, x4) * s0;
      if constexpr (kPrefix >= 2) {
        float s1 = s0 * 0.25F;
        if (mat.stages[1].scale_fp16_bits != nullptr) {
          if (lane == 0) s1 = HalfBitsToFloatDevice(__ldg(mat.stages[1].scale_fp16_bits + scale_idx));
          s1 = __shfl_sync(0xFFFFFFFFU, s1, 0);
        }
        blk_sum = fmaf(DecodeMidriser4(__ldg(mat.stages[1].packed_codes + byte_offset), x4), s1, blk_sum);
      }
      if constexpr (kPrefix >= 3) {
        float s2 = s0 * 0.0625F;
        if (mat.stages[2].scale_fp16_bits != nullptr) {
          if (lane == 0) s2 = HalfBitsToFloatDevice(__ldg(mat.stages[2].scale_fp16_bits + scale_idx));
          s2 = __shfl_sync(0xFFFFFFFFU, s2, 0);
        }
        blk_sum = fmaf(DecodeMidriser4(__ldg(mat.stages[2].packed_codes + byte_offset), x4), s2, blk_sum);
      }
      if constexpr (kPrefix >= 4) {
        float s3 = s0 * 0.015625F;
        if (mat.stages[3].scale_fp16_bits != nullptr) {
          if (lane == 0) s3 = HalfBitsToFloatDevice(__ldg(mat.stages[3].scale_fp16_bits + scale_idx));
          s3 = __shfl_sync(0xFFFFFFFFU, s3, 0);
        }
        blk_sum = fmaf(DecodeMidriser4(__ldg(mat.stages[3].packed_codes + byte_offset), x4), s3, blk_sum);
      }
      acc += blk_sum;
    }
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
  }
  return acc;
}

template <int kPrefix, bool kNested, bool kUseU32>
__global__ __launch_bounds__(kThreadsPerBlock) void SymmetricProgressiveGemvBatchF16Kernel(
    const __half* __restrict__ x_work,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    SymmetricGemvDeviceView mat) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const std::uint64_t row =
      static_cast<std::uint64_t>(blockIdx.x) * kWarpsPerBlock +
      static_cast<std::uint64_t>(warp_in_block);
  const std::uint64_t b = static_cast<std::uint64_t>(blockIdx.y);
  if (row >= mat.original_rows) return;

  const float acc = WarpDotRowF16<kPrefix, kNested, kUseU32>(
      x_work + b * mat.padded_columns, mat, row, lane);
  if (lane == 0) {
    float v = acc;
    if (bias != nullptr) v += __half2float(bias[row]);
    output[b * mat.original_rows + row] = __float2half(v);
  }
}

template <int kGatePrefix, int kUpPrefix, bool kNested>
__global__ __launch_bounds__(kThreadsPerBlock) void SymmetricFusedGateUpSiluF16Kernel(
    const __half* __restrict__ x_work,
    __half* __restrict__ output,
    SymmetricGemvDeviceView gate_mat,
    SymmetricGemvDeviceView up_mat) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const std::uint64_t row =
      static_cast<std::uint64_t>(blockIdx.x) * kWarpsPerBlock +
      static_cast<std::uint64_t>(warp_in_block);
  const std::uint64_t b = static_cast<std::uint64_t>(blockIdx.y);
  if (row >= gate_mat.original_rows) return;

  const __half* x_row = x_work + b * gate_mat.padded_columns;
  const std::uint64_t col_blocks = gate_mat.padded_columns >> 7;
  const std::uint64_t tile_row = row >> 7;
  const std::uint64_t row_in_tile = row & 127ULL;
  const std::uint64_t row_byte_base = (row * gate_mat.padded_columns) >> 2;

  float acc_g = 0.0F;
  float acc_u = 0.0F;
  std::uint64_t blk = 0;

  if constexpr (kNested && kGatePrefix >= 1 && kUpPrefix >= 1) {
    const int sub_blk = lane >> 3;
    const int word_in_blk = lane & 7;
    const int scale_src_lane = lane & ~7;
    const std::uint64_t row_word_base = row_byte_base >> 2;
    const auto* x_u4 = reinterpret_cast<const uint4*>(x_row);

    const auto* g0 = reinterpret_cast<const std::uint32_t*>(gate_mat.stages[0].packed_codes);
    const auto* g1 = (kGatePrefix >= 2) ? reinterpret_cast<const std::uint32_t*>(gate_mat.stages[1].packed_codes) : nullptr;
    const auto* g2 = (kGatePrefix >= 3) ? reinterpret_cast<const std::uint32_t*>(gate_mat.stages[2].packed_codes) : nullptr;
    const auto* g3 = (kGatePrefix >= 4) ? reinterpret_cast<const std::uint32_t*>(gate_mat.stages[3].packed_codes) : nullptr;

    const auto* u0 = reinterpret_cast<const std::uint32_t*>(up_mat.stages[0].packed_codes);
    const auto* u1 = (kUpPrefix >= 2) ? reinterpret_cast<const std::uint32_t*>(up_mat.stages[1].packed_codes) : nullptr;
    const auto* u2 = (kUpPrefix >= 3) ? reinterpret_cast<const std::uint32_t*>(up_mat.stages[2].packed_codes) : nullptr;
    const auto* u3 = (kUpPrefix >= 4) ? reinterpret_cast<const std::uint32_t*>(up_mat.stages[3].packed_codes) : nullptr;

    for (; blk + 3ULL < col_blocks; blk += 4ULL) {
      const std::uint64_t cur_blk = blk + static_cast<std::uint64_t>(sub_blk);
      const std::uint64_t scale_idx = ((tile_row * col_blocks + cur_blk) << 7) + row_in_tile;
      const std::uint64_t word_offset = row_word_base + (blk << 3) + static_cast<std::uint64_t>(lane);
      const std::uint64_t u4_base = (cur_blk << 4) + (static_cast<std::uint64_t>(word_in_blk) << 1);

      // Load x_rot ONCE in registers and share across BOTH gate and up projections!
      float4 x0, x1, x2, x3;
      UnpackHalf8ToTwoFloat4(__ldg(x_u4 + u4_base + 0ULL), x0, x1);
      UnpackHalf8ToTwoFloat4(__ldg(x_u4 + u4_base + 1ULL), x2, x3);

      float sg = 0.0F;
      float su = 0.0F;
      if (word_in_blk == 0) {
        sg = HalfBitsToFloatDevice(__ldg(gate_mat.stages[0].scale_fp16_bits + scale_idx));
        su = HalfBitsToFloatDevice(__ldg(up_mat.stages[0].scale_fp16_bits + scale_idx));
      }
      sg = __shfl_sync(0xFFFFFFFFU, sg, scale_src_lane);
      su = __shfl_sync(0xFFFFFFFFU, su, scale_src_lane);

      const std::uint32_t wg0 = __ldg(g0 + word_offset);
      const std::uint32_t wg1 = (kGatePrefix >= 2) ? __ldg(g1 + word_offset) : 0U;
      const std::uint32_t wg2 = (kGatePrefix >= 3) ? __ldg(g2 + word_offset) : 0U;
      const std::uint32_t wg3 = (kGatePrefix >= 4) ? __ldg(g3 + word_offset) : 0U;

      float sum_g = DecodeNestedByte4<kGatePrefix>(wg0 & 0xFFU, wg1 & 0xFFU, wg2 & 0xFFU, wg3 & 0xFFU, x0);
      sum_g += DecodeNestedByte4<kGatePrefix>((wg0 >> 8) & 0xFFU, (wg1 >> 8) & 0xFFU, (wg2 >> 8) & 0xFFU, (wg3 >> 8) & 0xFFU, x1);
      sum_g += DecodeNestedByte4<kGatePrefix>((wg0 >> 16) & 0xFFU, (wg1 >> 16) & 0xFFU, (wg2 >> 16) & 0xFFU, (wg3 >> 16) & 0xFFU, x2);
      sum_g += DecodeNestedByte4<kGatePrefix>((wg0 >> 24) & 0xFFU, (wg1 >> 24) & 0xFFU, (wg2 >> 24) & 0xFFU, (wg3 >> 24) & 0xFFU, x3);
      acc_g = fmaf(sum_g, sg * NestedScaleMul<kGatePrefix>(), acc_g);

      const std::uint32_t wu0 = __ldg(u0 + word_offset);
      const std::uint32_t wu1 = (kUpPrefix >= 2) ? __ldg(u1 + word_offset) : 0U;
      const std::uint32_t wu2 = (kUpPrefix >= 3) ? __ldg(u2 + word_offset) : 0U;
      const std::uint32_t wu3 = (kUpPrefix >= 4) ? __ldg(u3 + word_offset) : 0U;

      float sum_u = DecodeNestedByte4<kUpPrefix>(wu0 & 0xFFU, wu1 & 0xFFU, wu2 & 0xFFU, wu3 & 0xFFU, x0);
      sum_u += DecodeNestedByte4<kUpPrefix>((wu0 >> 8) & 0xFFU, (wu1 >> 8) & 0xFFU, (wu2 >> 8) & 0xFFU, (wu3 >> 8) & 0xFFU, x1);
      sum_u += DecodeNestedByte4<kUpPrefix>((wu0 >> 16) & 0xFFU, (wu1 >> 16) & 0xFFU, (wu2 >> 16) & 0xFFU, (wu3 >> 16) & 0xFFU, x2);
      sum_u += DecodeNestedByte4<kUpPrefix>((wu0 >> 24) & 0xFFU, (wu1 >> 24) & 0xFFU, (wu2 >> 24) & 0xFFU, (wu3 >> 24) & 0xFFU, x3);
      acc_u = fmaf(sum_u, su * NestedScaleMul<kUpPrefix>(), acc_u);
    }
  }

  if (blk < col_blocks) {
    // Fallback / tail blocks for non-nested or col_blocks % 4 != 0.
    // Note: if blk == 0 (non-nested), WarpDotRowF16 runs the full row cleanly.
    if (blk == 0) {
      acc_g = WarpDotRowF16<kGatePrefix, kNested, false>(x_row, gate_mat, row, lane);
      acc_u = WarpDotRowF16<kUpPrefix, kNested, false>(x_row, up_mat, row, lane);
      if (lane == 0) {
        const float silu_g = acc_g / (1.0F + expf(-acc_g));
        output[b * gate_mat.original_rows + row] = __float2half(silu_g * acc_u);
      }
      return;
    }
    const auto* x_u2 = reinterpret_cast<const uint2*>(x_row);
    for (; blk < col_blocks; ++blk) {
      const float4 x4 = UnpackHalf4ToFloat4(__ldg(x_u2 + (blk << 5) + static_cast<std::uint64_t>(lane)));
      const std::uint64_t scale_idx = ((tile_row * col_blocks + blk) << 7) + row_in_tile;
      const std::uint64_t byte_offset = row_byte_base + (blk << 5) + static_cast<std::uint64_t>(lane);
      float sg = 0.0F, su = 0.0F;
      if (lane == 0) {
        sg = HalfBitsToFloatDevice(__ldg(gate_mat.stages[0].scale_fp16_bits + scale_idx));
        su = HalfBitsToFloatDevice(__ldg(up_mat.stages[0].scale_fp16_bits + scale_idx));
      }
      sg = __shfl_sync(0xFFFFFFFFU, sg, 0);
      su = __shfl_sync(0xFFFFFFFFU, su, 0);
      const std::uint8_t bg0 = __ldg(gate_mat.stages[0].packed_codes + byte_offset);
      const std::uint8_t bg1 = (kGatePrefix >= 2) ? __ldg(gate_mat.stages[1].packed_codes + byte_offset) : 0U;
      const std::uint8_t bg2 = (kGatePrefix >= 3) ? __ldg(gate_mat.stages[2].packed_codes + byte_offset) : 0U;
      const std::uint8_t bg3 = (kGatePrefix >= 4) ? __ldg(gate_mat.stages[3].packed_codes + byte_offset) : 0U;
      acc_g = fmaf(DecodeNestedByte4<kGatePrefix>(bg0, bg1, bg2, bg3, x4), sg * NestedScaleMul<kGatePrefix>(), acc_g);

      const std::uint8_t bu0 = __ldg(up_mat.stages[0].packed_codes + byte_offset);
      const std::uint8_t bu1 = (kUpPrefix >= 2) ? __ldg(up_mat.stages[1].packed_codes + byte_offset) : 0U;
      const std::uint8_t bu2 = (kUpPrefix >= 3) ? __ldg(up_mat.stages[2].packed_codes + byte_offset) : 0U;
      const std::uint8_t bu3 = (kUpPrefix >= 4) ? __ldg(up_mat.stages[3].packed_codes + byte_offset) : 0U;
      acc_u = fmaf(DecodeNestedByte4<kUpPrefix>(bu0, bu1, bu2, bu3, x4), su * NestedScaleMul<kUpPrefix>(), acc_u);
    }
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    acc_g += __shfl_down_sync(0xFFFFFFFFU, acc_g, offset);
    acc_u += __shfl_down_sync(0xFFFFFFFFU, acc_u, offset);
  }
  if (lane == 0) {
    const float silu_g = acc_g / (1.0F + expf(-acc_g));
    output[b * gate_mat.original_rows + row] = __float2half(silu_g * acc_u);
  }
}

template <int kQPrefix, int kKPrefix, int kVPrefix>
__global__ __launch_bounds__(kThreadsPerBlock) void SymmetricFusedQkvNestedF16Kernel(
    const __half* __restrict__ x_work,
    __half* __restrict__ out_q,
    __half* __restrict__ out_k,
    __half* __restrict__ out_v,
    SymmetricGemvDeviceView q_mat,
    SymmetricGemvDeviceView k_mat,
    SymmetricGemvDeviceView v_mat) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const std::uint64_t grow =
      static_cast<std::uint64_t>(blockIdx.x) * kWarpsPerBlock +
      static_cast<std::uint64_t>(warp_in_block);
  const std::uint64_t b = static_cast<std::uint64_t>(blockIdx.y);
  const std::uint64_t q_rows = q_mat.original_rows;
  const std::uint64_t qk_rows = q_rows + k_mat.original_rows;
  const std::uint64_t total_rows = qk_rows + v_mat.original_rows;
  if (grow >= total_rows) return;

  const __half* x_row = x_work + b * q_mat.padded_columns;
  if (grow < q_rows) {
    const float acc = WarpDotRowF16<kQPrefix, true, (kQPrefix >= 2)>(x_row, q_mat, grow, lane);
    if (lane == 0) out_q[b * q_rows + grow] = __float2half(acc);
  } else if (grow < qk_rows) {
    const std::uint64_t lrow = grow - q_rows;
    const float acc = WarpDotRowF16<kKPrefix, true, (kKPrefix >= 2)>(x_row, k_mat, lrow, lane);
    if (lane == 0) out_k[b * k_mat.original_rows + lrow] = __float2half(acc);
  } else {
    const std::uint64_t lrow = grow - qk_rows;
    const float acc = WarpDotRowF16<kVPrefix, true, (kVPrefix >= 2)>(x_row, v_mat, lrow, lane);
    if (lane == 0) out_v[b * v_mat.original_rows + lrow] = __float2half(acc);
  }
}

template <int kPrefix>
void DispatchSymmetricKernelF16(dim3 grid,
                                cudaStream_t stream,
                                const __half* prepared_input,
                                const __half* bias,
                                __half* output,
                                const SymmetricGemvDeviceView& matrix,
                                bool nested,
                                bool use_u32) {
  if (nested && use_u32) {
    SymmetricProgressiveGemvBatchF16Kernel<kPrefix, true, true>
        <<<grid, kThreadsPerBlock, 0, stream>>>(prepared_input, bias, output, matrix);
  } else if (nested) {
    SymmetricProgressiveGemvBatchF16Kernel<kPrefix, true, false>
        <<<grid, kThreadsPerBlock, 0, stream>>>(prepared_input, bias, output, matrix);
  } else if (use_u32) {
    SymmetricProgressiveGemvBatchF16Kernel<kPrefix, false, true>
        <<<grid, kThreadsPerBlock, 0, stream>>>(prepared_input, bias, output, matrix);
  } else {
    SymmetricProgressiveGemvBatchF16Kernel<kPrefix, false, false>
        <<<grid, kThreadsPerBlock, 0, stream>>>(prepared_input, bias, output, matrix);
  }
}

bool ValidateMatrixPrefix(const SymmetricGemvDeviceView& matrix, std::size_t prefix,
                          bool& nested_out, bool& aligned_u32_out) noexcept {
  if (matrix.original_rows == 0 || matrix.original_columns == 0 ||
      matrix.padded_columns == 0 || (matrix.padded_columns % 128ULL) != 0ULL ||
      matrix.padded_columns < matrix.original_columns ||
      matrix.padded_rows < matrix.original_rows ||
      prefix > matrix.stage_count || matrix.stage_count > kMaximumStageCount) {
    return false;
  }
  if (prefix > 0 && matrix.stages[0].scale_fp16_bits == nullptr) {
    return false;
  }
  nested_out = true;
  aligned_u32_out = true;
  for (std::size_t s = 0; s < prefix; ++s) {
    if (matrix.stages[s].packed_codes == nullptr) return false;
    if ((reinterpret_cast<std::uintptr_t>(matrix.stages[s].packed_codes) & 3ULL) != 0ULL) {
      aligned_u32_out = false;
    }
    if (s >= 1 && matrix.stages[s].scale_fp16_bits != nullptr) {
      nested_out = false;
    }
  }
  return true;
}

template <int kPrefix>
void DispatchSymmetricKernel(dim3 grid,
                             cudaStream_t stream,
                             const float* prepared_input,
                             const float* bias,
                             float* output,
                             const SymmetricGemvDeviceView& matrix,
                             bool nested,
                             bool aligned_u32) {
  if (nested && aligned_u32) {
    SymmetricProgressiveGemvBatchKernel<kPrefix, true, true>
        <<<grid, kThreadsPerBlock, 0, stream>>>(prepared_input, bias, output, matrix);
  } else if (nested) {
    SymmetricProgressiveGemvBatchKernel<kPrefix, true, false>
        <<<grid, kThreadsPerBlock, 0, stream>>>(prepared_input, bias, output, matrix);
  } else if (aligned_u32) {
    SymmetricProgressiveGemvBatchKernel<kPrefix, false, true>
        <<<grid, kThreadsPerBlock, 0, stream>>>(prepared_input, bias, output, matrix);
  } else {
    SymmetricProgressiveGemvBatchKernel<kPrefix, false, false>
        <<<grid, kThreadsPerBlock, 0, stream>>>(prepared_input, bias, output, matrix);
  }
}

}  // namespace

cudaError_t LaunchRht128InputBatch(
    const float* input,
    const std::int8_t* signs,
    float* output,
    std::uint64_t batch_size,
    std::uint64_t original_columns,
    std::uint64_t padded_columns,
    bool rotated,
    cudaStream_t stream) noexcept {
  if (input == nullptr || output == nullptr || batch_size == 0 ||
      original_columns == 0 || padded_columns < original_columns ||
      (padded_columns % 128ULL) != 0ULL) {
    return cudaErrorInvalidValue;
  }
  if (rotated && signs == nullptr) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(static_cast<unsigned int>(padded_columns / 128ULL),
            static_cast<unsigned int>(batch_size));
  Rht128InputBatchKernel<<<grid, 128U, 0, stream>>>(
      input, signs, output, original_columns, padded_columns, rotated);
  return cudaGetLastError();
}

cudaError_t LaunchSymmetricProgressiveGemvPreRotated(
    const float* prepared_input,
    const float* bias,
    float* output,
    std::uint64_t batch_size,
    const SymmetricGemvDeviceView& matrix,
    std::size_t prefix,
    cudaStream_t stream) noexcept {
  if (prepared_input == nullptr || output == nullptr || batch_size == 0 ||
      matrix.original_rows == 0 || matrix.original_columns == 0 ||
      matrix.padded_columns == 0 || (matrix.padded_columns % 128ULL) != 0ULL ||
      matrix.padded_columns < matrix.original_columns ||
      matrix.padded_rows < matrix.original_rows ||
      prefix > matrix.stage_count || matrix.stage_count > kMaximumStageCount) {
    return cudaErrorInvalidValue;
  }
  if (prefix > 0 && matrix.stages[0].scale_fp16_bits == nullptr) {
    return cudaErrorInvalidValue;
  }
  bool nested = true;
  bool aligned_u32 = ((reinterpret_cast<std::uintptr_t>(prepared_input) & 15ULL) == 0ULL);
  for (std::size_t s = 0; s < prefix; ++s) {
    if (matrix.stages[s].packed_codes == nullptr) {
      return cudaErrorInvalidValue;
    }
    if ((reinterpret_cast<std::uintptr_t>(matrix.stages[s].packed_codes) & 3ULL) != 0ULL) {
      aligned_u32 = false;
    }
    if (s >= 1 && matrix.stages[s].scale_fp16_bits != nullptr) {
      nested = false;
    }
  }
  dim3 grid(static_cast<unsigned int>(
                (matrix.original_rows + static_cast<std::uint64_t>(kWarpsPerBlock) - 1ULL) /
                static_cast<std::uint64_t>(kWarpsPerBlock)),
            static_cast<unsigned int>(batch_size));
  switch (prefix) {
    case 0:
      SymmetricProgressiveGemvBatchKernel<0, true, false>
          <<<grid, kThreadsPerBlock, 0, stream>>>(prepared_input, bias, output, matrix);
      break;
    case 1:
      // Single-stage p1 is activation-LSU bound on 4-block stride; 1-block coalesced x4 is strictly faster.
      DispatchSymmetricKernel<1>(
          grid, stream, prepared_input, bias, output, matrix, nested, false);
      break;
    case 2:
      DispatchSymmetricKernel<2>(
          grid, stream, prepared_input, bias, output, matrix, nested, aligned_u32);
      break;
    case 3:
      DispatchSymmetricKernel<3>(
          grid, stream, prepared_input, bias, output, matrix, nested, aligned_u32);
      break;
    case 4:
      DispatchSymmetricKernel<4>(
          grid, stream, prepared_input, bias, output, matrix, nested, aligned_u32);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

cudaError_t LaunchSymmetricProgressiveGemv(
    const SymmetricGemvIoDeviceView& io,
    const SymmetricGemvDeviceView& matrix,
    std::size_t prefix,
    cudaStream_t stream) noexcept {
  if (io.input == nullptr || io.output == nullptr) {
    return cudaErrorInvalidValue;
  }
  const bool need_prep = matrix.rotated || (matrix.padded_columns != matrix.original_columns);
  const float* x_for_gemv = io.input;
  if (prefix > 0 && need_prep) {
    const cudaError_t prep_err = LaunchRht128InputBatch(
        io.input, matrix.rht_signs, io.rotated_scratch, 1ULL,
        matrix.original_columns, matrix.padded_columns, matrix.rotated, stream);
    if (prep_err != cudaSuccess) return prep_err;
    x_for_gemv = io.rotated_scratch;
  }
  return LaunchSymmetricProgressiveGemvPreRotated(
      x_for_gemv, io.bias, io.output, 1ULL, matrix, prefix, stream);
}

cudaError_t LaunchRht128InputBatchF16(
    const std::uint16_t* input_f16,
    const std::int8_t* signs,
    std::uint16_t* output_f16,
    std::uint64_t batch_size,
    std::uint64_t original_columns,
    std::uint64_t padded_columns,
    bool rotated,
    cudaStream_t stream) noexcept {
  if (input_f16 == nullptr || output_f16 == nullptr || batch_size == 0 ||
      original_columns == 0 || padded_columns < original_columns ||
      (padded_columns % 128ULL) != 0ULL) {
    return cudaErrorInvalidValue;
  }
  if (rotated && signs == nullptr) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(static_cast<unsigned int>(padded_columns / 128ULL),
            static_cast<unsigned int>(batch_size));
  Rht128InputBatchF16Kernel<<<grid, 128U, 0, stream>>>(
      reinterpret_cast<const __half*>(input_f16),
      signs,
      reinterpret_cast<__half*>(output_f16),
      original_columns,
      padded_columns,
      rotated);
  return cudaGetLastError();
}

cudaError_t LaunchSymmetricProgressiveGemvPreRotatedF16(
    const std::uint16_t* prepared_input_f16,
    const std::uint16_t* bias_f16,
    std::uint16_t* output_f16,
    std::uint64_t batch_size,
    const SymmetricGemvDeviceView& matrix,
    std::size_t prefix,
    cudaStream_t stream) noexcept {
  if (prepared_input_f16 == nullptr || output_f16 == nullptr || batch_size == 0) {
    return cudaErrorInvalidValue;
  }
  bool nested = true;
  bool aligned_u32 = true;
  if (!ValidateMatrixPrefix(matrix, prefix, nested, aligned_u32)) {
    return cudaErrorInvalidValue;
  }
  const bool x_aligned16 = ((reinterpret_cast<std::uintptr_t>(prepared_input_f16) & 15ULL) == 0ULL);
  const bool use_u32 = aligned_u32 && x_aligned16;
  dim3 grid(static_cast<unsigned int>(
                (matrix.original_rows + static_cast<std::uint64_t>(kWarpsPerBlock) - 1ULL) /
                static_cast<std::uint64_t>(kWarpsPerBlock)),
            static_cast<unsigned int>(batch_size));
  const auto* x_h = reinterpret_cast<const __half*>(prepared_input_f16);
  const auto* b_h = reinterpret_cast<const __half*>(bias_f16);
  auto* out_h = reinterpret_cast<__half*>(output_f16);
  switch (prefix) {
    case 0:
      SymmetricProgressiveGemvBatchF16Kernel<0, true, false>
          <<<grid, kThreadsPerBlock, 0, stream>>>(x_h, b_h, out_h, matrix);
      break;
    case 1:
      DispatchSymmetricKernelF16<1>(grid, stream, x_h, b_h, out_h, matrix, nested, false);
      break;
    case 2:
      DispatchSymmetricKernelF16<2>(grid, stream, x_h, b_h, out_h, matrix, nested, use_u32);
      break;
    case 3:
      DispatchSymmetricKernelF16<3>(grid, stream, x_h, b_h, out_h, matrix, nested, use_u32);
      break;
    case 4:
      DispatchSymmetricKernelF16<4>(grid, stream, x_h, b_h, out_h, matrix, nested, use_u32);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

cudaError_t LaunchSymmetricProgressiveFusedGateUpSiluF16(
    const std::uint16_t* prepared_input_f16,
    std::uint16_t* output_f16,
    std::uint64_t batch_size,
    const SymmetricGemvDeviceView& gate_mat,
    std::size_t gate_prefix,
    const SymmetricGemvDeviceView& up_mat,
    std::size_t up_prefix,
    cudaStream_t stream) noexcept {
  if (prepared_input_f16 == nullptr || output_f16 == nullptr || batch_size == 0) {
    return cudaErrorInvalidValue;
  }
  if (gate_mat.original_rows != up_mat.original_rows ||
      gate_mat.padded_columns != up_mat.padded_columns) {
    return cudaErrorInvalidValue;
  }
  bool g_nested = true, g_u32 = true, u_nested = true, u_u32 = true;
  if (!ValidateMatrixPrefix(gate_mat, gate_prefix, g_nested, g_u32) ||
      !ValidateMatrixPrefix(up_mat, up_prefix, u_nested, u_u32)) {
    return cudaErrorInvalidValue;
  }
  const bool x_aligned16 = ((reinterpret_cast<std::uintptr_t>(prepared_input_f16) & 15ULL) == 0ULL);
  const bool fast_nested = g_nested && u_nested && g_u32 && u_u32 && x_aligned16;
  dim3 grid(static_cast<unsigned int>(
                (gate_mat.original_rows + static_cast<std::uint64_t>(kWarpsPerBlock) - 1ULL) /
                static_cast<std::uint64_t>(kWarpsPerBlock)),
            static_cast<unsigned int>(batch_size));
  const auto* x_h = reinterpret_cast<const __half*>(prepared_input_f16);
  auto* out_h = reinterpret_cast<__half*>(output_f16);

  // Dispatch all (gate_prefix, up_prefix) in {1..4} x {1..4} cleanly!
  auto dispatch = [&](auto g_tag, auto u_tag) {
    constexpr int kGP = decltype(g_tag)::value;
    constexpr int kUP = decltype(u_tag)::value;
    if (fast_nested) {
      SymmetricFusedGateUpSiluF16Kernel<kGP, kUP, true>
          <<<grid, kThreadsPerBlock, 0, stream>>>(x_h, out_h, gate_mat, up_mat);
    } else {
      SymmetricFusedGateUpSiluF16Kernel<kGP, kUP, false>
          <<<grid, kThreadsPerBlock, 0, stream>>>(x_h, out_h, gate_mat, up_mat);
    }
  };
  auto dispatch_u = [&](auto g_tag) -> cudaError_t {
    switch (up_prefix) {
      case 1: dispatch(g_tag, std::integral_constant<int, 1>{}); return cudaGetLastError();
      case 2: dispatch(g_tag, std::integral_constant<int, 2>{}); return cudaGetLastError();
      case 3: dispatch(g_tag, std::integral_constant<int, 3>{}); return cudaGetLastError();
      case 4: dispatch(g_tag, std::integral_constant<int, 4>{}); return cudaGetLastError();
      default: return cudaErrorInvalidValue;
    }
  };
  switch (gate_prefix) {
    case 1: return dispatch_u(std::integral_constant<int, 1>{});
    case 2: return dispatch_u(std::integral_constant<int, 2>{});
    case 3: return dispatch_u(std::integral_constant<int, 3>{});
    case 4: return dispatch_u(std::integral_constant<int, 4>{});
    default: return cudaErrorInvalidValue;
  }
}

cudaError_t LaunchSymmetricProgressiveFusedQkvF16(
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
    cudaStream_t stream) noexcept {
  if (prepared_input_f16 == nullptr || out_q_f16 == nullptr ||
      out_k_f16 == nullptr || out_v_f16 == nullptr || batch_size == 0) {
    return cudaErrorInvalidValue;
  }
  if (q_mat.padded_columns != k_mat.padded_columns ||
      q_mat.padded_columns != v_mat.padded_columns) {
    return cudaErrorInvalidValue;
  }
  bool qn = true, qu = true, kn = true, ku = true, vn = true, vu = true;
  if (!ValidateMatrixPrefix(q_mat, q_prefix, qn, qu) ||
      !ValidateMatrixPrefix(k_mat, k_prefix, kn, ku) ||
      !ValidateMatrixPrefix(v_mat, v_prefix, vn, vu)) {
    return cudaErrorInvalidValue;
  }
  const bool x_aligned16 = ((reinterpret_cast<std::uintptr_t>(prepared_input_f16) & 15ULL) == 0ULL);
  const bool can_fuse = qn && kn && vn && qu && ku && vu && x_aligned16;
  const std::uint64_t total_rows = q_mat.original_rows + k_mat.original_rows + v_mat.original_rows;
  dim3 grid(static_cast<unsigned int>(
                (total_rows + static_cast<std::uint64_t>(kWarpsPerBlock) - 1ULL) /
                static_cast<std::uint64_t>(kWarpsPerBlock)),
            static_cast<unsigned int>(batch_size));
  const auto* x_h = reinterpret_cast<const __half*>(prepared_input_f16);
  auto* oq = reinterpret_cast<__half*>(out_q_f16);
  auto* ok = reinterpret_cast<__half*>(out_k_f16);
  auto* ov = reinterpret_cast<__half*>(out_v_f16);

  if (can_fuse) {
    if (q_prefix == 1 && k_prefix == 1 && v_prefix == 1) {
      SymmetricFusedQkvNestedF16Kernel<1, 1, 1><<<grid, kThreadsPerBlock, 0, stream>>>(
          x_h, oq, ok, ov, q_mat, k_mat, v_mat);
      return cudaGetLastError();
    }
    if (q_prefix == 2 && k_prefix == 2 && v_prefix == 2) {
      SymmetricFusedQkvNestedF16Kernel<2, 2, 2><<<grid, kThreadsPerBlock, 0, stream>>>(
          x_h, oq, ok, ov, q_mat, k_mat, v_mat);
      return cudaGetLastError();
    }
    if (q_prefix == 2 && k_prefix == 2 && v_prefix == 3) {
      SymmetricFusedQkvNestedF16Kernel<2, 2, 3><<<grid, kThreadsPerBlock, 0, stream>>>(
          x_h, oq, ok, ov, q_mat, k_mat, v_mat);
      return cudaGetLastError();
    }
    if (q_prefix == 3 && k_prefix == 3 && v_prefix == 3) {
      SymmetricFusedQkvNestedF16Kernel<3, 3, 3><<<grid, kThreadsPerBlock, 0, stream>>>(
          x_h, oq, ok, ov, q_mat, k_mat, v_mat);
      return cudaGetLastError();
    }
    if (q_prefix == 4 && k_prefix == 4 && v_prefix == 4) {
      SymmetricFusedQkvNestedF16Kernel<4, 4, 4><<<grid, kThreadsPerBlock, 0, stream>>>(
          x_h, oq, ok, ov, q_mat, k_mat, v_mat);
      return cudaGetLastError();
    }
  }
  // Arbitrary mixed-prefix or non-nested fallback on the exact same stream.
  cudaError_t err = LaunchSymmetricProgressiveGemvPreRotatedF16(
      prepared_input_f16, nullptr, out_q_f16, batch_size, q_mat, q_prefix, stream);
  if (err != cudaSuccess) return err;
  err = LaunchSymmetricProgressiveGemvPreRotatedF16(
      prepared_input_f16, nullptr, out_k_f16, batch_size, k_mat, k_prefix, stream);
  if (err != cudaSuccess) return err;
  return LaunchSymmetricProgressiveGemvPreRotatedF16(
      prepared_input_f16, nullptr, out_v_f16, batch_size, v_mat, v_prefix, stream);
}

std::vector<float> SymmetricProgressiveGemvCuda(
    const std::vector<float>& input,
    const SymmetricProgressiveMatrix& matrix,
    std::size_t prefix,
    const std::int8_t* signs,
    const std::vector<float>& bias) {
  const MatrixGeometry& g = matrix.geometry;
  if (input.size() != g.original_columns) {
    throw std::invalid_argument("input size does not match original_columns");
  }
  if (!bias.empty() && bias.size() != g.original_rows) {
    throw std::invalid_argument("bias size does not match original_rows");
  }
  if (prefix > matrix.stages.size()) {
    throw std::invalid_argument("prefix exceeds stage count");
  }

  std::vector<std::int8_t> owned_signs;
  if (matrix.rotated && signs == nullptr) {
    owned_signs = GenerateRht128Signs(g.padded_columns, matrix.seed);
    signs = owned_signs.data();
  }

  float* d_in = nullptr;
  float* d_scratch = nullptr;
  float* d_bias = nullptr;
  float* d_out = nullptr;
  std::int8_t* d_signs = nullptr;
  std::uint8_t* d_codes[kMaximumStageCount] = {nullptr, nullptr, nullptr, nullptr};
  std::uint16_t* d_scales[kMaximumStageCount] = {nullptr, nullptr, nullptr, nullptr};

  auto cleanup = [&]() noexcept {
    cudaFree(d_in);
    cudaFree(d_scratch);
    cudaFree(d_bias);
    cudaFree(d_out);
    cudaFree(d_signs);
    for (std::size_t s = 0; s < kMaximumStageCount; ++s) {
      cudaFree(d_codes[s]);
      cudaFree(d_scales[s]);
    }
  };

  try {
    CheckCuda(cudaMalloc(&d_in, input.size() * sizeof(float)), "cudaMalloc(d_in)");
    CheckCuda(cudaMemcpy(d_in, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice),
              "cudaMemcpy(d_in)");
    CheckCuda(cudaMalloc(&d_scratch, g.padded_columns * sizeof(float)), "cudaMalloc(d_scratch)");
    CheckCuda(cudaMalloc(&d_out, g.original_rows * sizeof(float)), "cudaMalloc(d_out)");
    if (!bias.empty()) {
      CheckCuda(cudaMalloc(&d_bias, bias.size() * sizeof(float)), "cudaMalloc(d_bias)");
      CheckCuda(cudaMemcpy(d_bias, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice),
                "cudaMemcpy(d_bias)");
    }
    if (matrix.rotated) {
      CheckCuda(cudaMalloc(&d_signs, g.padded_columns * sizeof(std::int8_t)), "cudaMalloc(d_signs)");
      CheckCuda(cudaMemcpy(d_signs, signs, g.padded_columns * sizeof(std::int8_t), cudaMemcpyHostToDevice),
                "cudaMemcpy(d_signs)");
    }

    SymmetricGemvDeviceView dev{};
    dev.original_rows = g.original_rows;
    dev.original_columns = g.original_columns;
    dev.padded_rows = g.padded_rows;
    dev.padded_columns = g.padded_columns;
    dev.rotated = matrix.rotated;
    dev.rht_signs = d_signs;
    dev.stage_count = matrix.stages.size();

    for (std::size_t s = 0; s < prefix; ++s) {
      const SymmetricStage& st = matrix.stages[s];
      CheckCuda(cudaMalloc(&d_codes[s], st.packed_codes.size()), "cudaMalloc(d_codes)");
      CheckCuda(cudaMemcpy(d_codes[s], st.packed_codes.data(), st.packed_codes.size(),
                           cudaMemcpyHostToDevice),
                "cudaMemcpy(d_codes)");
      dev.stages[s].packed_codes = d_codes[s];
      dev.stages[s].packed_code_bytes = st.packed_codes.size();
      if (!st.scale_fp16_bits.empty()) {
        CheckCuda(cudaMalloc(&d_scales[s], st.scale_fp16_bits.size() * sizeof(std::uint16_t)),
                  "cudaMalloc(d_scales)");
        CheckCuda(cudaMemcpy(d_scales[s], st.scale_fp16_bits.data(),
                             st.scale_fp16_bits.size() * sizeof(std::uint16_t),
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy(d_scales)");
        dev.stages[s].scale_fp16_bits = d_scales[s];
        dev.stages[s].scale_count = st.scale_fp16_bits.size();
      }
    }

    SymmetricGemvIoDeviceView io{d_in, d_scratch, d_bias, d_out};
    CheckCuda(LaunchSymmetricProgressiveGemv(io, dev, prefix, nullptr),
              "LaunchSymmetricProgressiveGemv");
    CheckCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    std::vector<float> host_out(g.original_rows);
    CheckCuda(cudaMemcpy(host_out.data(), d_out, g.original_rows * sizeof(float),
                         cudaMemcpyDeviceToHost),
              "cudaMemcpy(d_out)");
    cleanup();
    return host_out;
  } catch (...) {
    cleanup();
    throw;
  }
}

}  // namespace harpq::native_runtime
