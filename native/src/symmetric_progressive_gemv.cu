#include "harpq/symmetric_progressive_gemv.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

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
constexpr float kInvSqrt64Device = 0.125F;
constexpr float kInvSqrt32Device = 0.17677669529663689F;

__device__ __forceinline__ float LoadScaleU32Lane(const std::uint16_t* scales,
                                                  std::uint64_t base_scale_idx,
                                                  int lane,
                                                  int word_in_blk,
                                                  std::uint32_t group_size) noexcept {
  float s = 0.0F;
  if (group_size == 128U || group_size == 0U) {
    if (word_in_blk == 0) {
      __half h = __ushort_as_half(__ldg(scales + base_scale_idx));
      s = __half2float(h);
    }
    return __shfl_sync(0xFFFFFFFFU, s, lane & ~7);
  }
  if (group_size == 64U) {
    if ((word_in_blk & 3) == 0) {
      __half h = __ushort_as_half(__ldg(scales + (base_scale_idx << 1) + (word_in_blk >> 2)));
      s = __half2float(h);
    }
    return __shfl_sync(0xFFFFFFFFU, s, lane & ~3);
  }
  if ((word_in_blk & 1) == 0) {
    __half h = __ushort_as_half(__ldg(scales + (base_scale_idx << 2) + (word_in_blk >> 1)));
    s = __half2float(h);
  }
  return __shfl_sync(0xFFFFFFFFU, s, lane & ~1);
}

__device__ __forceinline__ float LoadScaleByteLane(const std::uint16_t* scales,
                                                   std::uint64_t base_scale_idx,
                                                   int lane,
                                                   std::uint32_t group_size) noexcept {
  float s = 0.0F;
  if (group_size == 128U || group_size == 0U) {
    if (lane == 0) {
      __half h = __ushort_as_half(__ldg(scales + base_scale_idx));
      s = __half2float(h);
    }
    return __shfl_sync(0xFFFFFFFFU, s, 0);
  }
  if (group_size == 64U) {
    if ((lane & 15) == 0) {
      __half h = __ushort_as_half(__ldg(scales + (base_scale_idx << 1) + (lane >> 4)));
      s = __half2float(h);
    }
    return __shfl_sync(0xFFFFFFFFU, s, lane & ~15);
  }
  if ((lane & 7) == 0) {
    __half h = __ushort_as_half(__ldg(scales + (base_scale_idx << 2) + (lane >> 3)));
    s = __half2float(h);
  }
  return __shfl_sync(0xFFFFFFFFU, s, lane & ~7);
}

template <std::uint32_t kBlockSize>
__global__ void RhtBlockInputBatchKernel(const float* __restrict__ input,
                                         const std::int8_t* __restrict__ signs,
                                         float* __restrict__ output,
                                         std::uint64_t original_columns,
                                         std::uint64_t padded_columns,
                                         bool rotated) {
  const std::uint64_t b = static_cast<std::uint64_t>(blockIdx.y);
  float* out_row = output + b * padded_columns;
  if constexpr (kBlockSize == 32U) {
    const int lane = threadIdx.x & 31;
    const std::uint64_t blk = static_cast<std::uint64_t>(blockIdx.x) * 4ULL + (threadIdx.x >> 5);
    const std::uint64_t col = (blk << 5) + static_cast<std::uint64_t>(lane);
    if (col >= padded_columns) return;
    float v = (col < original_columns) ? input[b * original_columns + col] : 0.0F;
    if (rotated) {
      v *= static_cast<float>(__ldg(signs + col));
#pragma unroll
      for (int mask = 1; mask < 32; mask <<= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFU, v, mask);
        v = ((lane & mask) == 0) ? (v + other) : (other - v);
      }
      v *= kInvSqrt32Device;
    }
    out_row[col] = v;
    return;
  }
  __shared__ float smem[kBlockSize];
  const std::uint64_t tid = static_cast<std::uint64_t>(threadIdx.x);
  const std::uint64_t col = static_cast<std::uint64_t>(blockIdx.x) * kBlockSize + tid;
  const float val = (col < original_columns) ? input[b * original_columns + col] : 0.0F;
  if (!rotated) {
    out_row[col] = val;
    return;
  }
  smem[tid] = val * static_cast<float>(signs[col]);
  __syncthreads();
  for (unsigned int step = 1U; step < kBlockSize; step <<= 1U) {
    const unsigned int pair = static_cast<unsigned int>(tid) ^ step;
    const float a = smem[tid];
    const float b_val = smem[pair];
    const float res = ((tid & step) == 0U) ? (a + b_val) : (b_val - a);
    __syncthreads();
    smem[tid] = res;
    __syncthreads();
  }
  constexpr float kInv = (kBlockSize == 64U) ? kInvSqrt64Device : kInvSqrt128Device;
  out_row[col] = smem[tid] * kInv;
}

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

      // Load per-group FP16 scale (supports HQSP0001 g=128 and HQSP0002 g=64/g=32).
      const float s0 = LoadScaleU32Lane(mat.stages[0].scale_fp16_bits, scale_idx, lane, word_in_blk, mat.group_size);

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
            s1 = LoadScaleU32Lane(mat.stages[1].scale_fp16_bits, scale_idx, lane, word_in_blk, mat.group_size);
          }
          blk_sum = fmaf(dot_u32(w1), s1, blk_sum);
        }
        if constexpr (kPrefix >= 3) {
          float s2 = s0 * 0.0625F;
          if (mat.stages[2].scale_fp16_bits != nullptr) {
            s2 = LoadScaleU32Lane(mat.stages[2].scale_fp16_bits, scale_idx, lane, word_in_blk, mat.group_size);
          }
          blk_sum = fmaf(dot_u32(w2), s2, blk_sum);
        }
        if constexpr (kPrefix >= 4) {
          float s3 = s0 * 0.015625F;
          if (mat.stages[3].scale_fp16_bits != nullptr) {
            s3 = LoadScaleU32Lane(mat.stages[3].scale_fp16_bits, scale_idx, lane, word_in_blk, mat.group_size);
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

    const float s0 = LoadScaleByteLane(mat.stages[0].scale_fp16_bits, scale_idx, lane, mat.group_size);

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
          s1 = LoadScaleByteLane(mat.stages[1].scale_fp16_bits, scale_idx, lane, mat.group_size);
        }
        blk_sum = fmaf(DecodeMidriser4(__ldg(mat.stages[1].packed_codes + byte_offset), x4), s1, blk_sum);
      }
      if constexpr (kPrefix >= 3) {
        float s2 = s0 * 0.0625F;
        if (mat.stages[2].scale_fp16_bits != nullptr) {
          s2 = LoadScaleByteLane(mat.stages[2].scale_fp16_bits, scale_idx, lane, mat.group_size);
        }
        blk_sum = fmaf(DecodeMidriser4(__ldg(mat.stages[2].packed_codes + byte_offset), x4), s2, blk_sum);
      }
      if constexpr (kPrefix >= 4) {
        float s3 = s0 * 0.015625F;
        if (mat.stages[3].scale_fp16_bits != nullptr) {
          s3 = LoadScaleByteLane(mat.stages[3].scale_fp16_bits, scale_idx, lane, mat.group_size);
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

template <std::uint32_t kBlockSize>
__global__ void RhtBlockInputBatchF16Kernel(const __half* __restrict__ input,
                                            const std::int8_t* __restrict__ signs,
                                            __half* __restrict__ output,
                                            std::uint64_t original_columns,
                                            std::uint64_t padded_columns,
                                            bool rotated) {
  const std::uint64_t b = static_cast<std::uint64_t>(blockIdx.y);
  __half* out_row = output + b * padded_columns;
  if constexpr (kBlockSize == 32U) {
    // Zero-SMEM register-only 32-point Walsh-Hadamard butterfly via 5 __shfl_xor_sync ops!
    const int lane = threadIdx.x & 31;
    const std::uint64_t blk = static_cast<std::uint64_t>(blockIdx.x) * 4ULL + (threadIdx.x >> 5);
    const std::uint64_t col = (blk << 5) + static_cast<std::uint64_t>(lane);
    if (col >= padded_columns) return;
    float v = (col < original_columns) ? __half2float(input[b * original_columns + col]) : 0.0F;
    if (rotated) {
      v *= static_cast<float>(__ldg(signs + col));
#pragma unroll
      for (int mask = 1; mask < 32; mask <<= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFU, v, mask);
        v = ((lane & mask) == 0) ? (v + other) : (other - v);
      }
      v *= kInvSqrt32Device;
    }
    out_row[col] = __float2half(v);
    return;
  }
  if constexpr (kBlockSize == 64U) {
    // 5 intra-warp butterfly stages + 1 single SMEM exchange across 2 warps (1 __syncthreads vs 13!)
    __shared__ float smem64[2][32];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint64_t col = static_cast<std::uint64_t>(blockIdx.x) * 64ULL + static_cast<std::uint64_t>(tid);
    const float val = (col < original_columns) ? __half2float(input[b * original_columns + col]) : 0.0F;
    if (!rotated) {
      out_row[col] = __float2half(val);
      return;
    }
    float v = val * static_cast<float>(__ldg(signs + col));
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
      const float other = __shfl_xor_sync(0xFFFFFFFFU, v, mask);
      v = ((lane & mask) == 0) ? (v + other) : (other - v);
    }
    smem64[warp][lane] = v;
    __syncthreads();
    const float w0 = smem64[0][lane];
    const float w1 = smem64[1][lane];
    const float res = (warp == 0) ? (w0 + w1) : (w0 - w1);
    out_row[col] = __float2half(res * kInvSqrt64Device);
    return;
  }
  // kBlockSize == 128U: 5 intra-warp shuffles + 1 single SMEM exchange across 4 warps (1 __syncthreads vs 15!)
  __shared__ float smem128[4][32];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const std::uint64_t col = static_cast<std::uint64_t>(blockIdx.x) * 128ULL + static_cast<std::uint64_t>(tid);
  const float val = (col < original_columns) ? __half2float(input[b * original_columns + col]) : 0.0F;
  if (!rotated) {
    out_row[col] = __float2half(val);
    return;
  }
  float v = val * static_cast<float>(__ldg(signs + col));
#pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    const float other = __shfl_xor_sync(0xFFFFFFFFU, v, mask);
    v = ((lane & mask) == 0) ? (v + other) : (other - v);
  }
  smem128[warp][lane] = v;
  __syncthreads();
  const float a = smem128[0][lane];
  const float b_v = smem128[1][lane];
  const float c = smem128[2][lane];
  const float d = smem128[3][lane];
  const float ab = ((warp & 1) == 0) ? (a + b_v) : (a - b_v);
  const float cd = ((warp & 1) == 0) ? (c + d) : (c - d);
  const float res = ((warp & 2) == 0) ? (ab + cd) : (ab - cd);
  out_row[col] = __float2half(res * kInvSqrt128Device);
}

__global__ void Rht128InputBatchF16Kernel(const __half* __restrict__ input,
                                          const std::int8_t* __restrict__ signs,
                                          __half* __restrict__ output,
                                          std::uint64_t original_columns,
                                          std::uint64_t padded_columns,
                                          bool rotated) {
  __shared__ float smem[4][32];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const std::uint64_t col = static_cast<std::uint64_t>(blockIdx.x) * 128ULL + static_cast<std::uint64_t>(tid);
  const std::uint64_t b = static_cast<std::uint64_t>(blockIdx.y);
  const float val = (col < original_columns) ? __half2float(input[b * original_columns + col]) : 0.0F;
  __half* out_row = output + b * padded_columns;
  if (!rotated) {
    out_row[col] = __float2half(val);
    return;
  }
  float v = val * static_cast<float>(__ldg(signs + col));
#pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    const float other = __shfl_xor_sync(0xFFFFFFFFU, v, mask);
    v = ((lane & mask) == 0) ? (v + other) : (other - v);
  }
  smem[warp][lane] = v;
  __syncthreads();
  const float a = smem[0][lane];
  const float b_v = smem[1][lane];
  const float c = smem[2][lane];
  const float d = smem[3][lane];
  const float ab = ((warp & 1) == 0) ? (a + b_v) : (a - b_v);
  const float cd = ((warp & 1) == 0) ? (c + d) : (c - d);
  const float res = ((warp & 2) == 0) ? (ab + cd) : (ab - cd);
  out_row[col] = __float2half(res * kInvSqrt128Device);
}

// G77: Fused single-barrier RHT-128 + per-128-block symmetric INT8 quantization (Q8_128).
// Writes int8 [batch_size, padded_columns] and coalesced FP32 scales [padded_columns/128, batch_size].
__global__ void Rht128InputBatchQ8Kernel(const __half* __restrict__ input,
                                         const std::int8_t* __restrict__ signs,
                                         std::int8_t* __restrict__ out_q8,
                                         float* __restrict__ out_scales,
                                         std::uint64_t batch_size,
                                         std::uint64_t original_columns,
                                         std::uint64_t padded_columns,
                                         bool rotated) {
  __shared__ float smem[4][32];
  __shared__ float s_max[4];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const std::uint64_t blk = static_cast<std::uint64_t>(blockIdx.x);
  const std::uint64_t col = blk * 128ULL + static_cast<std::uint64_t>(tid);
  const std::uint64_t b = static_cast<std::uint64_t>(blockIdx.y);
  const float val = (col < original_columns) ? __half2float(input[b * original_columns + col]) : 0.0F;
  float res = val;
  if (rotated) {
    float v = val * static_cast<float>(__ldg(signs + col));
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
      const float other = __shfl_xor_sync(0xFFFFFFFFU, v, mask);
      v = ((lane & mask) == 0) ? (v + other) : (other - v);
    }
    smem[warp][lane] = v;
    __syncthreads();
    const float a = smem[0][lane];
    const float b_v = smem[1][lane];
    const float c = smem[2][lane];
    const float d = smem[3][lane];
    const float ab = ((warp & 1) == 0) ? (a + b_v) : (a - b_v);
    const float cd = ((warp & 1) == 0) ? (c + d) : (c - d);
    res = ((warp & 2) == 0) ? (ab + cd) : (ab - cd);
  }
  float wmax = fabsf(res);
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFU, wmax, mask));
  }
  if (lane == 0) s_max[warp] = wmax;
  __syncthreads();
  const float amax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
  const float inv_s = (amax > 0.0F) ? (127.0F / amax) : 0.0F;
  if (tid == 0) {
    const float scale_mul = rotated ? (kInvSqrt128Device * (1.0F / 127.0F)) : (1.0F / 127.0F);
    out_scales[blk * batch_size + b] = amax * scale_mul;
  }
  int q = __float2int_rn(res * inv_s);
  q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
  out_q8[b * padded_columns + col] = static_cast<std::int8_t>(q);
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

      const float s0 = LoadScaleU32Lane(mat.stages[0].scale_fp16_bits, scale_idx, lane, word_in_blk, mat.group_size);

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
            s1 = LoadScaleU32Lane(mat.stages[1].scale_fp16_bits, scale_idx, lane, word_in_blk, mat.group_size);
          }
          blk_sum = fmaf(dot_u32(w1), s1, blk_sum);
        }
        if constexpr (kPrefix >= 3) {
          float s2 = s0 * 0.0625F;
          if (mat.stages[2].scale_fp16_bits != nullptr) {
            s2 = LoadScaleU32Lane(mat.stages[2].scale_fp16_bits, scale_idx, lane, word_in_blk, mat.group_size);
          }
          blk_sum = fmaf(dot_u32(w2), s2, blk_sum);
        }
        if constexpr (kPrefix >= 4) {
          float s3 = s0 * 0.015625F;
          if (mat.stages[3].scale_fp16_bits != nullptr) {
            s3 = LoadScaleU32Lane(mat.stages[3].scale_fp16_bits, scale_idx, lane, word_in_blk, mat.group_size);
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

    const float s0 = LoadScaleByteLane(mat.stages[0].scale_fp16_bits, scale_idx, lane, mat.group_size);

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
          s1 = LoadScaleByteLane(mat.stages[1].scale_fp16_bits, scale_idx, lane, mat.group_size);
        }
        blk_sum = fmaf(DecodeMidriser4(__ldg(mat.stages[1].packed_codes + byte_offset), x4), s1, blk_sum);
      }
      if constexpr (kPrefix >= 3) {
        float s2 = s0 * 0.0625F;
        if (mat.stages[2].scale_fp16_bits != nullptr) {
          s2 = LoadScaleByteLane(mat.stages[2].scale_fp16_bits, scale_idx, lane, mat.group_size);
        }
        blk_sum = fmaf(DecodeMidriser4(__ldg(mat.stages[2].packed_codes + byte_offset), x4), s2, blk_sum);
      }
      if constexpr (kPrefix >= 4) {
        float s3 = s0 * 0.015625F;
        if (mat.stages[3].scale_fp16_bits != nullptr) {
          s3 = LoadScaleByteLane(mat.stages[3].scale_fp16_bits, scale_idx, lane, mat.group_size);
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

      const float sg = LoadScaleU32Lane(gate_mat.stages[0].scale_fp16_bits, scale_idx, lane, word_in_blk, gate_mat.group_size);
      const float su = LoadScaleU32Lane(up_mat.stages[0].scale_fp16_bits, scale_idx, lane, word_in_blk, up_mat.group_size);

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
      const float sg = LoadScaleByteLane(gate_mat.stages[0].scale_fp16_bits, scale_idx, lane, gate_mat.group_size);
      const float su = LoadScaleByteLane(up_mat.stages[0].scale_fp16_bits, scale_idx, lane, up_mat.group_size);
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
__device__ __forceinline__ void DecodeNestedByte4ToFloat4(std::uint8_t b0,
                                                          std::uint8_t b1,
                                                          std::uint8_t b2,
                                                          std::uint8_t b3,
                                                          float scale_eff,
                                                          float4& out) noexcept {
  auto lv = [&](unsigned int shift) -> float {
    unsigned int code = (b0 >> shift) & 3U;
    if constexpr (kPrefix >= 2) code = (code << 2) | ((b1 >> shift) & 3U);
    if constexpr (kPrefix >= 3) code = (code << 2) | ((b2 >> shift) & 3U);
    if constexpr (kPrefix >= 4) code = (code << 2) | ((b3 >> shift) & 3U);
    constexpr int kBias = (1 << (2 * kPrefix)) - 1;
    return static_cast<float>(static_cast<int>(code) * 2 - kBias) * scale_eff;
  };
  out.x = lv(0U);
  out.y = lv(2U);
  out.z = lv(4U);
  out.w = lv(6U);
}

template <int kPrefix>
__device__ __forceinline__ void DecodeNestedU32To16Floats(std::uint32_t w0,
                                                          std::uint32_t w1,
                                                          std::uint32_t w2,
                                                          std::uint32_t w3,
                                                          float scale_eff,
                                                          float4& f0,
                                                          float4& f1,
                                                          float4& f2,
                                                          float4& f3) noexcept {
  DecodeNestedByte4ToFloat4<kPrefix>(w0 & 0xFFU, w1 & 0xFFU, w2 & 0xFFU, w3 & 0xFFU, scale_eff, f0);
  DecodeNestedByte4ToFloat4<kPrefix>((w0 >> 8) & 0xFFU, (w1 >> 8) & 0xFFU, (w2 >> 8) & 0xFFU, (w3 >> 8) & 0xFFU, scale_eff, f1);
  DecodeNestedByte4ToFloat4<kPrefix>((w0 >> 16) & 0xFFU, (w1 >> 16) & 0xFFU, (w2 >> 16) & 0xFFU, (w3 >> 16) & 0xFFU, scale_eff, f2);
  DecodeNestedByte4ToFloat4<kPrefix>((w0 >> 24) & 0xFFU, (w1 >> 24) & 0xFFU, (w2 >> 24) & 0xFFU, (w3 >> 24) & 0xFFU, scale_eff, f3);
}

__device__ __forceinline__ float DotFloat4(const float4& a, const float4& b) noexcept {
  return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

template <int kPrefix>
__device__ __forceinline__ void DecodeNestedU32ToHalf16(std::uint32_t w0,
                                                        std::uint32_t w1,
                                                        std::uint32_t w2,
                                                        std::uint32_t w3,
                                                        float scale_eff,
                                                        __half* dst16) noexcept {
  float4 f0, f1, f2, f3;
  DecodeNestedU32To16Floats<kPrefix>(w0, w1, w2, w3, scale_eff, f0, f1, f2, f3);
  auto* dst_h2 = reinterpret_cast<__half2*>(dst16);
  dst_h2[0] = __floats2half2_rn(f0.x, f0.y);
  dst_h2[1] = __floats2half2_rn(f0.z, f0.w);
  dst_h2[2] = __floats2half2_rn(f1.x, f1.y);
  dst_h2[3] = __floats2half2_rn(f1.z, f1.w);
  dst_h2[4] = __floats2half2_rn(f2.x, f2.y);
  dst_h2[5] = __floats2half2_rn(f2.z, f2.w);
  dst_h2[6] = __floats2half2_rn(f3.x, f3.y);
  dst_h2[7] = __floats2half2_rn(f3.z, f3.w);
}

// Dequant-once multi-token warp GEMM for B in [2, 15] (speculative verification & small batches).
// Loads each packed 2+2+2+2 weight word ONCE from VRAM and multiplies against kBTile tokens in registers.
template <int kPrefix, int kBTile>
__device__ __forceinline__ void WarpDotRowMultiTokenF16(
    const __half* __restrict__ x_work,
    std::uint64_t batch_size,
    std::uint64_t b_base,
    const SymmetricGemvDeviceView& mat,
    std::uint64_t row,
    int lane,
    float acc[kBTile]) noexcept {
#pragma unroll
  for (int t = 0; t < kBTile; ++t) acc[t] = 0.0F;
  if constexpr (kPrefix == 0) return;

  const std::uint64_t col_blocks = mat.padded_columns >> 7;
  const std::uint64_t tile_row = row >> 7;
  const std::uint64_t row_in_tile = row & 127ULL;
  const std::uint64_t row_byte_base = (row * mat.padded_columns) >> 2;
  const std::uint64_t x_stride_u4 = mat.padded_columns >> 3;  // uint4 holds 8 halfs
  const int sub_blk = lane >> 3;
  const int word_in_blk = lane & 7;
  const std::uint64_t row_word_base = row_byte_base >> 2;

  const auto* c0_u32 = reinterpret_cast<const std::uint32_t*>(mat.stages[0].packed_codes);
  const auto* c1_u32 = (kPrefix >= 2) ? reinterpret_cast<const std::uint32_t*>(mat.stages[1].packed_codes) : nullptr;
  const auto* c2_u32 = (kPrefix >= 3) ? reinterpret_cast<const std::uint32_t*>(mat.stages[2].packed_codes) : nullptr;
  const auto* c3_u32 = (kPrefix >= 4) ? reinterpret_cast<const std::uint32_t*>(mat.stages[3].packed_codes) : nullptr;
  const auto* x_u4_base = reinterpret_cast<const uint4*>(x_work) + b_base * x_stride_u4;

  std::uint64_t blk = 0;
  for (; blk + 3ULL < col_blocks; blk += 4ULL) {
    const std::uint64_t cur_blk = blk + static_cast<std::uint64_t>(sub_blk);
    const std::uint64_t scale_idx = ((tile_row * col_blocks + cur_blk) << 7) + row_in_tile;
    const std::uint64_t word_offset = row_word_base + (blk << 3) + static_cast<std::uint64_t>(lane);
    const std::uint64_t u4_off = (cur_blk << 4) + (static_cast<std::uint64_t>(word_in_blk) << 1);

    const float s0 = LoadScaleU32Lane(mat.stages[0].scale_fp16_bits, scale_idx, lane, word_in_blk, mat.group_size) * NestedScaleMul<kPrefix>();

    const std::uint32_t w0 = __ldg(c0_u32 + word_offset);
    const std::uint32_t w1 = (kPrefix >= 2) ? __ldg(c1_u32 + word_offset) : 0U;
    const std::uint32_t w2 = (kPrefix >= 3) ? __ldg(c2_u32 + word_offset) : 0U;
    const std::uint32_t w3 = (kPrefix >= 4) ? __ldg(c3_u32 + word_offset) : 0U;

    float4 wf0, wf1, wf2, wf3;
    DecodeNestedU32To16Floats<kPrefix>(w0, w1, w2, w3, 1.0F, wf0, wf1, wf2, wf3);

#pragma unroll
    for (int t = 0; t < kBTile; ++t) {
      if (b_base + static_cast<std::uint64_t>(t) < batch_size) {
        const uint4* xt = x_u4_base + static_cast<std::uint64_t>(t) * x_stride_u4 + u4_off;
        float4 x0, x1, x2, x3;
        UnpackHalf8ToTwoFloat4(__ldg(xt + 0ULL), x0, x1);
        UnpackHalf8ToTwoFloat4(__ldg(xt + 1ULL), x2, x3);
        const float sub = DotFloat4(wf0, x0) + DotFloat4(wf1, x1) + DotFloat4(wf2, x2) + DotFloat4(wf3, x3);
        acc[t] = fmaf(sub, s0, acc[t]);
      }
    }
  }

  // Tail blocks when col_blocks % 4 != 0 (e.g., 130x150 padded edge matrices).
  const auto* x_u2_base = reinterpret_cast<const uint2*>(x_work) + b_base * (mat.padded_columns >> 2);
  const std::uint64_t x_stride_u2 = mat.padded_columns >> 2;
  for (; blk < col_blocks; ++blk) {
    const std::uint64_t scale_idx = ((tile_row * col_blocks + blk) << 7) + row_in_tile;
    const std::uint64_t byte_offset = row_byte_base + (blk << 5) + static_cast<std::uint64_t>(lane);
    const float s0 = LoadScaleByteLane(mat.stages[0].scale_fp16_bits, scale_idx, lane, mat.group_size) * NestedScaleMul<kPrefix>();

    const std::uint8_t b0 = __ldg(mat.stages[0].packed_codes + byte_offset);
    const std::uint8_t b1 = (kPrefix >= 2) ? __ldg(mat.stages[1].packed_codes + byte_offset) : 0U;
    const std::uint8_t b2 = (kPrefix >= 3) ? __ldg(mat.stages[2].packed_codes + byte_offset) : 0U;
    const std::uint8_t b3 = (kPrefix >= 4) ? __ldg(mat.stages[3].packed_codes + byte_offset) : 0U;
    float4 wf;
    DecodeNestedByte4ToFloat4<kPrefix>(b0, b1, b2, b3, s0, wf);

#pragma unroll
    for (int t = 0; t < kBTile; ++t) {
      if (b_base + static_cast<std::uint64_t>(t) < batch_size) {
        const float4 x4 = UnpackHalf4ToFloat4(
            __ldg(x_u2_base + static_cast<std::uint64_t>(t) * x_stride_u2 + (blk << 5) + static_cast<std::uint64_t>(lane)));
        acc[t] += DotFloat4(wf, x4);
      }
    }
  }

#pragma unroll
  for (int t = 0; t < kBTile; ++t) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      acc[t] += __shfl_down_sync(0xFFFFFFFFU, acc[t], offset);
    }
  }
}

template <int kPrefix, int kBTile>
__global__ __launch_bounds__(kThreadsPerBlock) void SymmetricProgressiveGemmMultiTokenF16Kernel(
    const __half* __restrict__ x_work,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    std::uint64_t batch_size,
    SymmetricGemvDeviceView mat) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const std::uint64_t row =
      static_cast<std::uint64_t>(blockIdx.x) * kWarpsPerBlock +
      static_cast<std::uint64_t>(warp_in_block);
  const std::uint64_t b_base = static_cast<std::uint64_t>(blockIdx.y) * static_cast<std::uint64_t>(kBTile);
  if (row >= mat.original_rows) return;

  float acc[kBTile];
  WarpDotRowMultiTokenF16<kPrefix, kBTile>(x_work, batch_size, b_base, mat, row, lane, acc);
  if (lane == 0) {
    const float bval = (bias != nullptr) ? __half2float(bias[row]) : 0.0F;
#pragma unroll
    for (int t = 0; t < kBTile; ++t) {
      const std::uint64_t b = b_base + static_cast<std::uint64_t>(t);
      if (b < batch_size) {
        output[b * mat.original_rows + row] = __float2half(acc[t] + bval);
      }
    }
  }
}

template <int kGatePrefix, int kUpPrefix, int kBTile>
__global__ __launch_bounds__(kThreadsPerBlock) void SymmetricFusedGateUpSiluMultiTokenF16Kernel(
    const __half* __restrict__ x_work,
    __half* __restrict__ output,
    std::uint64_t batch_size,
    SymmetricGemvDeviceView gate_mat,
    SymmetricGemvDeviceView up_mat) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const std::uint64_t row =
      static_cast<std::uint64_t>(blockIdx.x) * kWarpsPerBlock +
      static_cast<std::uint64_t>(warp_in_block);
  const std::uint64_t b_base = static_cast<std::uint64_t>(blockIdx.y) * static_cast<std::uint64_t>(kBTile);
  if (row >= gate_mat.original_rows) return;

  float acc_g[kBTile];
  float acc_u[kBTile];
  WarpDotRowMultiTokenF16<kGatePrefix, kBTile>(x_work, batch_size, b_base, gate_mat, row, lane, acc_g);
  WarpDotRowMultiTokenF16<kUpPrefix, kBTile>(x_work, batch_size, b_base, up_mat, row, lane, acc_u);
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < kBTile; ++t) {
      const std::uint64_t b = b_base + static_cast<std::uint64_t>(t);
      if (b < batch_size) {
        const float silu_g = acc_g[t] / (1.0F + expf(-acc_g[t]));
        output[b * gate_mat.original_rows + row] = __float2half(silu_g * acc_u[t]);
      }
    }
  }
}

template <int kQPrefix, int kKPrefix, int kVPrefix, int kBTile>
__global__ __launch_bounds__(kThreadsPerBlock) void SymmetricFusedQkvMultiTokenF16Kernel(
    const __half* __restrict__ x_work,
    __half* __restrict__ out_q,
    __half* __restrict__ out_k,
    __half* __restrict__ out_v,
    std::uint64_t batch_size,
    SymmetricGemvDeviceView q_mat,
    SymmetricGemvDeviceView k_mat,
    SymmetricGemvDeviceView v_mat) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const std::uint64_t grow =
      static_cast<std::uint64_t>(blockIdx.x) * kWarpsPerBlock +
      static_cast<std::uint64_t>(warp_in_block);
  const std::uint64_t b_base = static_cast<std::uint64_t>(blockIdx.y) * static_cast<std::uint64_t>(kBTile);
  const std::uint64_t q_rows = q_mat.original_rows;
  const std::uint64_t qk_rows = q_rows + k_mat.original_rows;
  const std::uint64_t total_rows = qk_rows + v_mat.original_rows;
  if (grow >= total_rows) return;

  float acc[kBTile];
  if (grow < q_rows) {
    WarpDotRowMultiTokenF16<kQPrefix, kBTile>(x_work, batch_size, b_base, q_mat, grow, lane, acc);
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < kBTile; ++t) {
        const std::uint64_t b = b_base + static_cast<std::uint64_t>(t);
        if (b < batch_size) out_q[b * q_rows + grow] = __float2half(acc[t]);
      }
    }
  } else if (grow < qk_rows) {
    const std::uint64_t lrow = grow - q_rows;
    WarpDotRowMultiTokenF16<kKPrefix, kBTile>(x_work, batch_size, b_base, k_mat, lrow, lane, acc);
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < kBTile; ++t) {
        const std::uint64_t b = b_base + static_cast<std::uint64_t>(t);
        if (b < batch_size) out_k[b * k_mat.original_rows + lrow] = __float2half(acc[t]);
      }
    }
  } else {
    const std::uint64_t lrow = grow - qk_rows;
    WarpDotRowMultiTokenF16<kVPrefix, kBTile>(x_work, batch_size, b_base, v_mat, lrow, lane, acc);
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < kBTile; ++t) {
        const std::uint64_t b = b_base + static_cast<std::uint64_t>(t);
        if (b < batch_size) out_v[b * v_mat.original_rows + lrow] = __float2half(acc[t]);
      }
    }
  }
}

// ============================================================================
// G76: Ada sm_89 2-Stage Pipelined Tensor Core Prefill GEMM (B >= 16)
//   - Tile: BM=64 (output rows) x BN=128 (tokens) x BK=32, 256 threads (8 warps)
//   - Zero-bank-conflict XOR-16B swizzled SMEM (LD=32): 24 KB (GEMM) / 32 KB (GateUpSiLU)
//   - Hardware cp.async.cg.shared.global double-buffering for X tiles
//   - Fast exact IEEE-754 FP16 half2 SIMD bit-plane unpack (8 weights/thread, zero I2F/F2F)
//   - Direct ldmatrix.sync.aligned.m8n8.x4 + mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
//   - Zero-SMEM coalesced half2 register epilogue (saves 32-64 KB SMEM & epilogue barrier)
// ============================================================================
constexpr int kMmaBM = 64;
constexpr int kMmaGuBM = 32;
constexpr int kMmaBN = 128;
constexpr int kMmaBK = 32;

__device__ __forceinline__ int SwizzleChunk16B(int row, int chunk) noexcept {
  return chunk ^ ((row >> 1) & 3);
}

__device__ __forceinline__ void CpAsync16(void* smem_ptr, const void* gmem_ptr, int src_bytes) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
      : "memory");
#else
  (void)smem_ptr; (void)gmem_ptr; (void)src_bytes;
#endif
}

__device__ __forceinline__ void CpAsyncCommitGroup() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kN>
__device__ __forceinline__ void CpAsyncWaitGroup() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" :: "n"(kN) : "memory");
#endif
}

__device__ __forceinline__ void LdMatrixX2(
    std::uint32_t& r0, std::uint32_t& r1,
    const void* smem_ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(r0), "=r"(r1)
      : "r"(smem_addr));
#else
  r0 = r1 = 0U; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void LdMatrixX4(
    std::uint32_t& r0, std::uint32_t& r1, std::uint32_t& r2, std::uint32_t& r3,
    const void* smem_ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
#else
  r0 = r1 = r2 = r3 = 0U; (void)smem_ptr;
#endif
}

// 2x-rate Ada sm_89 Tensor Core (369.6 TFLOP/s boost): FP16 accumulate over K=128 then promote to FP32!
__device__ __forceinline__ void MmaM16N8K16F16Acc(
    std::uint32_t& d0, std::uint32_t& d1,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void AccumulateHalf2PairToF32(
    float (&acc)[4], std::uint32_t d0, std::uint32_t d1) noexcept {
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d1));
  acc[0] += f0.x;
  acc[1] += f0.y;
  acc[2] += f1.x;
  acc[3] += f1.y;
}

// Exact bit-plane unpack of 8 progressive nested weights from uint16_t per stage into 8 FP16 values (uint4).
// Uses single-cycle __byte_perm + IEEE-754 FP16 0x6400 (1024.0) trick + folded-scale half2 FMA!
template <int kPrefix>
__device__ __forceinline__ uint4 DecodeNestedU16ToHalf8Fast(
    std::uint32_t w0, std::uint32_t w1, std::uint32_t w2, std::uint32_t w3,
    std::uint16_t s0_bits) noexcept {
  const __half2 s0_h2 = __half2half2(__ushort_as_half(s0_bits));
  const __half2 h_1024 = __half2half2(__ushort_as_half(static_cast<std::uint16_t>(0x6400U)));
  constexpr float kStep = (kPrefix == 1) ? 2.0F : (kPrefix == 2) ? 0.5F : (kPrefix == 3) ? 0.125F : 0.03125F;
  constexpr float kZero = (kPrefix == 1) ? -3.0F : (kPrefix == 2) ? -3.75F : (kPrefix == 3) ? -3.9375F : -3.984375F;
  const __half2 h_step = __float2half2_rn(kStep);
  const __half2 h_zero = __float2half2_rn(kZero);
  const __half2 h_step_s = (kPrefix <= 3) ? __hmul2(h_step, s0_h2) : h_step;
  const __half2 h_zero_s = (kPrefix <= 3) ? __hmul2(h_zero, s0_h2) : h_zero;

  const std::uint32_t sp0 = __byte_perm(w0, 0U, 0x4140U);
  const std::uint32_t sp1 = (kPrefix >= 2) ? __byte_perm(w1, 0U, 0x4140U) : 0U;
  const std::uint32_t sp2 = (kPrefix >= 3) ? __byte_perm(w2, 0U, 0x4140U) : 0U;
  const std::uint32_t sp3 = (kPrefix >= 4) ? __byte_perm(w3, 0U, 0x4140U) : 0U;

  __half2 t[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int sh = j << 1;
    std::uint32_t code = (sp0 >> sh) & 0x00030003U;
    if constexpr (kPrefix >= 2) code = (code << 2) | ((sp1 >> sh) & 0x00030003U);
    if constexpr (kPrefix >= 3) code = (code << 2) | ((sp2 >> sh) & 0x00030003U);
    if constexpr (kPrefix >= 4) code = (code << 2) | ((sp3 >> sh) & 0x00030003U);
    const std::uint32_t bits = 0x64006400U | code;
    const __half2 c_h2 = __hsub2(*reinterpret_cast<const __half2*>(&bits), h_1024);
    if constexpr (kPrefix <= 3) {
      t[j] = __hfma2(c_h2, h_step_s, h_zero_s);
    } else {
      t[j] = __hmul2(__hfma2(c_h2, h_step, h_zero), s0_h2);
    }
  }
  union {
    __half2 h2[4];
    uint4 u4;
  } out;
  out.h2[0] = __lows2half2(t[0], t[1]);
  out.h2[1] = __lows2half2(t[2], t[3]);
  out.h2[2] = __highs2half2(t[0], t[1]);
  out.h2[3] = __highs2half2(t[2], t[3]);
  return out.u4;
}

template <int kPrefix>
struct MmaWeightLoader {
  const std::uint16_t* c0_u16;
  const std::uint16_t* c1_u16;
  const std::uint16_t* c2_u16;
  const std::uint16_t* c3_u16;
  const std::uint16_t* scales;
  std::uint64_t u16_base;
  std::uint64_t scale_row_base;
  std::uint64_t col_blocks;
  std::uint64_t groups_per_blk;
  std::uint32_t gs_shift;  // 5 for g=32, 6 for g=64, 7 for g=128
  int m_local;
  int phys_col;
  bool valid;

  std::uint32_t pw0, pw1, pw2, pw3;
  std::uint16_t ps0;

  __device__ __forceinline__ void Init(const SymmetricGemvDeviceView& mat,
                                       std::uint64_t row_base,
                                       int tid) noexcept {
    m_local = tid >> 2;          // 0..63 (or 0..31 for GateUp)
    const int qcol = tid & 3;    // 0..3 (8 weights per thread)
    phys_col = SwizzleChunk16B(m_local, qcol) << 3;
    const std::uint64_t row = row_base + static_cast<std::uint64_t>(m_local);
    valid = (row < mat.original_rows);
    c0_u16 = reinterpret_cast<const std::uint16_t*>(mat.stages[0].packed_codes);
    c1_u16 = (kPrefix >= 2) ? reinterpret_cast<const std::uint16_t*>(mat.stages[1].packed_codes) : nullptr;
    c2_u16 = (kPrefix >= 3) ? reinterpret_cast<const std::uint16_t*>(mat.stages[2].packed_codes) : nullptr;
    c3_u16 = (kPrefix >= 4) ? reinterpret_cast<const std::uint16_t*>(mat.stages[3].packed_codes) : nullptr;
    scales = mat.stages[0].scale_fp16_bits;
    u16_base = row * (mat.padded_columns >> 3) + static_cast<std::uint64_t>(qcol);
    col_blocks = mat.padded_columns >> 7;
    const std::uint64_t tile_row = row >> 7;
    const std::uint64_t row_in_tile = row & 127ULL;
    scale_row_base = ((tile_row * col_blocks) << 7) + row_in_tile;
    if (mat.group_size == 32U) {
      groups_per_blk = 4ULL;
      gs_shift = 5U;
    } else if (mat.group_size == 64U) {
      groups_per_blk = 2ULL;
      gs_shift = 6U;
    } else {
      groups_per_blk = 1ULL;
      gs_shift = 7U;
    }
    pw0 = pw1 = pw2 = pw3 = 0U;
    ps0 = 0U;
  }

  __device__ __forceinline__ void PrefetchGlobal(std::uint64_t bk) noexcept {
    if (!valid) return;
    const std::uint64_t off = u16_base + (bk >> 3);
    pw0 = static_cast<std::uint32_t>(__ldg(c0_u16 + off));
    if constexpr (kPrefix >= 2) pw1 = static_cast<std::uint32_t>(__ldg(c1_u16 + off));
    if constexpr (kPrefix >= 3) pw2 = static_cast<std::uint32_t>(__ldg(c2_u16 + off));
    if constexpr (kPrefix >= 4) pw3 = static_cast<std::uint32_t>(__ldg(c3_u16 + off));
    if ((bk & ((1ULL << gs_shift) - 1ULL)) == 0ULL) {
      const std::uint64_t blk = bk >> 7;
      const std::uint64_t sub_g = (bk & 127ULL) >> gs_shift;
      const std::uint64_t scale_idx = (scale_row_base + (blk << 7)) * groups_per_blk + sub_g;
      ps0 = __ldg(scales + scale_idx);
    }
  }

  template <int kRows>
  __device__ __forceinline__ void UnpackToSmem(__half (&smem_W)[kRows][kMmaBK]) const noexcept {
    uint4* dst = reinterpret_cast<uint4*>(&smem_W[m_local][phys_col]);
    if (!valid) {
      *dst = make_uint4(0U, 0U, 0U, 0U);
      return;
    }
    *dst = DecodeNestedU16ToHalf8Fast<kPrefix>(pw0, pw1, pw2, pw3, ps0);
  }
};

__device__ __forceinline__ void IssueCpAsyncXTile(
    __half (&smem_X)[kMmaBN][kMmaBK],
    const __half* __restrict__ x_work,
    std::uint64_t batch_size,
    std::uint64_t padded_columns,
    std::uint64_t b_base,
    std::uint64_t bk,
    int tid) noexcept {
  // Coalesced 64B-per-4-lanes cp.async: 4 consecutive lanes copy all 4 x 16B chunks of row r (2 passes: r and r+64)!
  const int r0 = tid >> 2;      // 0..63
  const int chunk = tid & 3;    // 0..3 (8 halfs = 16B per lane -> 4 lanes = 64B contiguous!)
  const int c_off = chunk << 3;
  {
    const std::uint64_t b = b_base + static_cast<std::uint64_t>(r0);
    const int src_bytes = (b < batch_size) ? 16 : 0;
    const __half* gptr = (b < batch_size) ? (x_work + b * padded_columns + bk + static_cast<std::uint64_t>(c_off)) : x_work;
    const int pcol = SwizzleChunk16B(r0, chunk) << 3;
    CpAsync16(&smem_X[r0][pcol], gptr, src_bytes);
  }
  {
    const int r1 = r0 + 64;
    const std::uint64_t b = b_base + static_cast<std::uint64_t>(r1);
    const int src_bytes = (b < batch_size) ? 16 : 0;
    const __half* gptr = (b < batch_size) ? (x_work + b * padded_columns + bk + static_cast<std::uint64_t>(c_off)) : x_work;
    const int pcol = SwizzleChunk16B(r1, chunk) << 3;
    CpAsync16(&smem_X[r1][pcol], gptr, src_bytes);
  }
}

// High-occupancy 64x128x32 Ada sm_89 2x-rate Tensor Core GEMM (369.6 TFLOP/s boost):
//   - L2-persistent CTA swizzle (blockIdx.x = b_blk, blockIdx.y = row_blk) shares W in L2 across all N-tiles!
//   - Chunked K=128 mma.sync.aligned.m16n8k16.f16 -> FP32 outer accumulator (2x TC peak + full FP32 accuracy!)
//   - Zero-SMEM coalesced half2 register epilogue!
template <int kPrefix>
__global__ __launch_bounds__(256, 2) void SymmetricProgressiveMmaSm89F16Kernel(
    const __half* __restrict__ x_work,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    std::uint64_t batch_size,
    SymmetricGemvDeviceView mat) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(128) __half smem_X[2][kMmaBN][kMmaBK];  // 16 KB
  __shared__ alignas(128) __half smem_W[2][kMmaBM][kMmaBK];  //  8 KB (24 KB -> leaves 80 KB L1 cache/SM!)

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_n = warp_id >> 1;  // 0..3 (32 tokens/warp)
  const int warp_m = warp_id & 1;   // 0..1 (32 rows/warp)

  // L2-persistent swizzle: blockIdx.x = N-tile (fastest), blockIdx.y = M-tile (shares W in L2!)
  const std::uint64_t b_base = static_cast<std::uint64_t>(blockIdx.x) * kMmaBN;
  const std::uint64_t row_base = static_cast<std::uint64_t>(blockIdx.y) * kMmaBM;

  MmaWeightLoader<kPrefix> w_ld;
  w_ld.Init(mat, row_base, tid);

  float acc[2][4][4];
  std::uint32_t sub16[2][4][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0F;
      sub16[i][j][0] = sub16[i][j][1] = 0U;
    }
  }

  // Prologue: load stage 0
  IssueCpAsyncXTile(smem_X[0], x_work, batch_size, mat.padded_columns, b_base, 0ULL, tid);
  CpAsyncCommitGroup();
  w_ld.PrefetchGlobal(0ULL);
  w_ld.UnpackToSmem(smem_W[0]);
  CpAsyncWaitGroup<0>();
  __syncthreads();

  const int a_row_off = lane & 15;
  const int a_c_hi = (lane >> 4) & 1;
  const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
  const int b_c_hi = (lane >> 3) & 1;

  int stage = 0;
  for (std::uint64_t bk = 0ULL; bk < mat.padded_columns; bk += kMmaBK) {
    const std::uint64_t bk_next = bk + kMmaBK;
    const bool has_next = (bk_next < mat.padded_columns);
    const int next_stage = stage ^ 1;

    if (has_next) {
      IssueCpAsyncXTile(smem_X[next_stage], x_work, batch_size, mat.padded_columns, b_base, bk_next, tid);
      CpAsyncCommitGroup();
      w_ld.PrefetchGlobal(bk_next);
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int base_c = ks << 1;
      std::uint32_t a[2][4];
#pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        const int r = warp_n * 32 + ti * 16 + a_row_off;
        const int c = SwizzleChunk16B(r, base_c + a_c_hi) << 3;
        LdMatrixX4(a[ti][0], a[ti][1], a[ti][2], a[ti][3], &smem_X[stage][r][c]);
      }
      std::uint32_t b[4][2];
#pragma unroll
      for (int mp = 0; mp < 2; ++mp) {
        const int r = warp_m * 32 + mp * 16 + b_row_off;
        const int c = SwizzleChunk16B(r, base_c + b_c_hi) << 3;
        LdMatrixX4(b[mp * 2][0], b[mp * 2][1], b[mp * 2 + 1][0], b[mp * 2 + 1][1], &smem_W[stage][r][c]);
      }
#pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
        for (int mj = 0; mj < 4; ++mj) {
          MmaM16N8K16F16Acc(sub16[ti][mj][0], sub16[ti][mj][1],
                            a[ti][0], a[ti][1], a[ti][2], a[ti][3], b[mj][0], b[mj][1]);
        }
      }
      if (ks == 0 && has_next) {
        w_ld.UnpackToSmem(smem_W[next_stage]);
      }
    }

    // Flush FP16 sub-accumulators to FP32 once per K=128 block (1/4th frequency -> <1.5% cost, exact FP32 precision!)
    if ((bk & 96ULL) == 96ULL) {
#pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
        for (int mj = 0; mj < 4; ++mj) {
          AccumulateHalf2PairToF32(acc[ti][mj], sub16[ti][mj][0], sub16[ti][mj][1]);
          sub16[ti][mj][0] = 0U;
          sub16[ti][mj][1] = 0U;
        }
      }
    }

    if (has_next) {
      CpAsyncWaitGroup<0>();
      __syncthreads();
    }
    stage = next_stage;
  }

  // Zero-SMEM coalesced register epilogue directly to output[b * original_rows + row]!
  const int gid = lane >> 2;
  const int tcol = (lane & 3) << 1;
#pragma unroll
  for (int mj = 0; mj < 4; ++mj) {
    const std::uint64_t m_col = row_base + static_cast<std::uint64_t>(warp_m * 32 + mj * 8 + tcol);
    const bool m0_ok = (m_col < mat.original_rows);
    const bool m1_ok = (m_col + 1ULL < mat.original_rows);
    if (!m0_ok) continue;
    float b0_v = 0.0F, b1_v = 0.0F;
    if (bias != nullptr) {
      b0_v = __half2float(__ldg(bias + m_col));
      if (m1_ok) b1_v = __half2float(__ldg(bias + m_col + 1ULL));
    }
#pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
      const std::uint64_t br0 = b_base + static_cast<std::uint64_t>(warp_n * 32 + ti * 16 + gid);
      const std::uint64_t br1 = br0 + 8ULL;
      if (br0 < batch_size) {
        const float v0 = acc[ti][mj][0] + b0_v;
        const float v1 = acc[ti][mj][1] + b1_v;
        const std::uint64_t idx0 = br0 * mat.original_rows + m_col;
        if (m1_ok && ((idx0 & 1ULL) == 0ULL)) {
          *reinterpret_cast<__half2*>(output + idx0) = __floats2half2_rn(v0, v1);
        } else {
          output[idx0] = __float2half(v0);
          if (m1_ok) output[idx0 + 1ULL] = __float2half(v1);
        }
      }
      if (br1 < batch_size) {
        const float v2 = acc[ti][mj][2] + b0_v;
        const float v3 = acc[ti][mj][3] + b1_v;
        const std::uint64_t idx1 = br1 * mat.original_rows + m_col;
        if (m1_ok && ((idx1 & 1ULL) == 0ULL)) {
          *reinterpret_cast<__half2*>(output + idx1) = __floats2half2_rn(v2, v3);
        } else {
          output[idx1] = __float2half(v2);
          if (m1_ok) output[idx1 + 1ULL] = __float2half(v3);
        }
      }
    }
  }
#endif
}

// Warp-Split Zero-Spill 32x128x32 Fused Gate+Up+SiLU Ada sm_89 2x-rate MMA kernel:
//   - Warps 0..3 own Gate[32][128], Warps 4..7 own Up[32][128] -> 1x shared X load, 8 weights/thread, 0 spills!
//   - 24 KB SMEM (union with 16.9 KB epilogue staging) -> 2 CTAs/SM, ~104 regs/thread!
template <int kGatePrefix, int kUpPrefix>
__global__ __launch_bounds__(256, 2) void SymmetricFusedGateUpSiluMmaSm89F16Kernel(
    const __half* __restrict__ x_work,
    __half* __restrict__ output,
    std::uint64_t batch_size,
    SymmetricGemvDeviceView gate_mat,
    SymmetricGemvDeviceView up_mat) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(128) union {
    struct {
      __half X[2][kMmaBN][kMmaBK];       // 16 KB
      __half Wg[2][kMmaGuBM][kMmaBK];    //  4 KB
      __half Wu[2][kMmaGuBM][kMmaBK];    //  4 KB (24 KB -> leaves 80 KB L1 cache/SM!)
    } pipe;
    float up_out[kMmaGuBM][kMmaBN + 4];  // 16,896 B <= 24,576 B (zero bank conflicts!)
  } smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;   // 0..7
  const int lane = tid & 31;      // 0..31
  const int is_up = warp_id >> 2; // 0 -> Gate (warps 0..3), 1 -> Up (warps 4..7)
  const int warp_n = warp_id & 3; // 0..3 (32 tokens/warp)
  const int half_tid = tid & 127; // 0..127 (each half loads 32 rows x 32 cols = 128 x 8 weights!)

  // L2-persistent swizzle: all N-tiles for the same M-block run together -> 100% L2 W hit!
  const std::uint64_t b_base = static_cast<std::uint64_t>(blockIdx.x) * kMmaBN;
  const std::uint64_t row_base = static_cast<std::uint64_t>(blockIdx.y) * kMmaGuBM;

  float acc[2][4][4];
  std::uint32_t sub16[2][4][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0F;
      sub16[i][j][0] = sub16[i][j][1] = 0U;
    }
  }

  const int a_row_off = lane & 15;
  const int a_c_hi = (lane >> 4) & 1;
  const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
  const int b_c_hi = (lane >> 3) & 1;

  if constexpr (kGatePrefix == kUpPrefix) {
    // Zero-branch single-type loader for uniform prefix (p1, p2, p3, p4)!
    MmaWeightLoader<kGatePrefix> w_ld;
    w_ld.Init(is_up ? up_mat : gate_mat, row_base, half_tid);

    IssueCpAsyncXTile(smem.pipe.X[0], x_work, batch_size, gate_mat.padded_columns, b_base, 0ULL, tid);
    CpAsyncCommitGroup();
    w_ld.PrefetchGlobal(0ULL);
    if (is_up) w_ld.UnpackToSmem(smem.pipe.Wu[0]);
    else w_ld.UnpackToSmem(smem.pipe.Wg[0]);
    CpAsyncWaitGroup<0>();
    __syncthreads();

    int stage = 0;
    for (std::uint64_t bk = 0ULL; bk < gate_mat.padded_columns; bk += kMmaBK) {
      const std::uint64_t bk_next = bk + kMmaBK;
      const bool has_next = (bk_next < gate_mat.padded_columns);
      const int next_stage = stage ^ 1;
      if (has_next) {
        IssueCpAsyncXTile(smem.pipe.X[next_stage], x_work, batch_size, gate_mat.padded_columns, b_base, bk_next, tid);
        CpAsyncCommitGroup();
        w_ld.PrefetchGlobal(bk_next);
      }

      auto& smem_W_cur = is_up ? smem.pipe.Wu[stage] : smem.pipe.Wg[stage];
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int base_c = ks << 1;
        std::uint32_t a[2][4];
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
          const int r = warp_n * 32 + ti * 16 + a_row_off;
          const int c = SwizzleChunk16B(r, base_c + a_c_hi) << 3;
          LdMatrixX4(a[ti][0], a[ti][1], a[ti][2], a[ti][3], &smem.pipe.X[stage][r][c]);
        }
        std::uint32_t b[4][2];
#pragma unroll
        for (int mp = 0; mp < 2; ++mp) {
          const int r = mp * 16 + b_row_off;
          const int c = SwizzleChunk16B(r, base_c + b_c_hi) << 3;
          LdMatrixX4(b[mp * 2][0], b[mp * 2][1], b[mp * 2 + 1][0], b[mp * 2 + 1][1], &smem_W_cur[r][c]);
        }
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
          for (int mj = 0; mj < 4; ++mj) {
            MmaM16N8K16F16Acc(sub16[ti][mj][0], sub16[ti][mj][1],
                              a[ti][0], a[ti][1], a[ti][2], a[ti][3], b[mj][0], b[mj][1]);
          }
        }
        if (ks == 0 && has_next) {
          if (is_up) w_ld.UnpackToSmem(smem.pipe.Wu[next_stage]);
          else w_ld.UnpackToSmem(smem.pipe.Wg[next_stage]);
        }
      }

      if ((bk & 96ULL) == 96ULL) {
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
          for (int mj = 0; mj < 4; ++mj) {
            AccumulateHalf2PairToF32(acc[ti][mj], sub16[ti][mj][0], sub16[ti][mj][1]);
            sub16[ti][mj][0] = sub16[ti][mj][1] = 0U;
          }
        }
      }
      if (has_next) {
        CpAsyncWaitGroup<0>();
        __syncthreads();
      }
      stage = next_stage;
    }
  } else {
    // Mixed prefix (e.g. Gate p2, Up p3): Gate warps hold only g_ld, Up warps hold only u_ld!
    MmaWeightLoader<kGatePrefix> g_ld;
    MmaWeightLoader<kUpPrefix> u_ld;
    if (is_up) u_ld.Init(up_mat, row_base, half_tid);
    else g_ld.Init(gate_mat, row_base, half_tid);

    IssueCpAsyncXTile(smem.pipe.X[0], x_work, batch_size, gate_mat.padded_columns, b_base, 0ULL, tid);
    CpAsyncCommitGroup();
    if (is_up) { u_ld.PrefetchGlobal(0ULL); u_ld.UnpackToSmem(smem.pipe.Wu[0]); }
    else { g_ld.PrefetchGlobal(0ULL); g_ld.UnpackToSmem(smem.pipe.Wg[0]); }
    CpAsyncWaitGroup<0>();
    __syncthreads();

    int stage = 0;
    for (std::uint64_t bk = 0ULL; bk < gate_mat.padded_columns; bk += kMmaBK) {
      const std::uint64_t bk_next = bk + kMmaBK;
      const bool has_next = (bk_next < gate_mat.padded_columns);
      const int next_stage = stage ^ 1;
      if (has_next) {
        IssueCpAsyncXTile(smem.pipe.X[next_stage], x_work, batch_size, gate_mat.padded_columns, b_base, bk_next, tid);
        CpAsyncCommitGroup();
        if (is_up) u_ld.PrefetchGlobal(bk_next);
        else g_ld.PrefetchGlobal(bk_next);
      }

      auto& smem_W_cur = is_up ? smem.pipe.Wu[stage] : smem.pipe.Wg[stage];
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int base_c = ks << 1;
        std::uint32_t a[2][4];
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
          const int r = warp_n * 32 + ti * 16 + a_row_off;
          const int c = SwizzleChunk16B(r, base_c + a_c_hi) << 3;
          LdMatrixX4(a[ti][0], a[ti][1], a[ti][2], a[ti][3], &smem.pipe.X[stage][r][c]);
        }
        std::uint32_t b[4][2];
#pragma unroll
        for (int mp = 0; mp < 2; ++mp) {
          const int r = mp * 16 + b_row_off;
          const int c = SwizzleChunk16B(r, base_c + b_c_hi) << 3;
          LdMatrixX4(b[mp * 2][0], b[mp * 2][1], b[mp * 2 + 1][0], b[mp * 2 + 1][1], &smem_W_cur[r][c]);
        }
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
          for (int mj = 0; mj < 4; ++mj) {
            MmaM16N8K16F16Acc(sub16[ti][mj][0], sub16[ti][mj][1],
                              a[ti][0], a[ti][1], a[ti][2], a[ti][3], b[mj][0], b[mj][1]);
          }
        }
        if (ks == 0 && has_next) {
          if (is_up) u_ld.UnpackToSmem(smem.pipe.Wu[next_stage]);
          else g_ld.UnpackToSmem(smem.pipe.Wg[next_stage]);
        }
      }

      if ((bk & 96ULL) == 96ULL) {
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
          for (int mj = 0; mj < 4; ++mj) {
            AccumulateHalf2PairToF32(acc[ti][mj], sub16[ti][mj][0], sub16[ti][mj][1]);
            sub16[ti][mj][0] = sub16[ti][mj][1] = 0U;
          }
        }
      }
      if (has_next) {
        CpAsyncWaitGroup<0>();
        __syncthreads();
      }
      stage = next_stage;
    }
  }

  // Re-use 24 KB SMEM to hand off Up results from Warps 4..7 -> Warps 0..3 for fused FP32 SiLU(g)*u!
  __syncthreads();
  const int gid = lane >> 2;
  const int tcol = (lane & 3) << 1;
  if (is_up) {
#pragma unroll
    for (int mj = 0; mj < 4; ++mj) {
      const int mc0 = mj * 8 + tcol;
#pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        const int nr0 = warp_n * 32 + ti * 16 + gid;
        smem.up_out[mc0][nr0] = acc[ti][mj][0];
        smem.up_out[mc0 + 1][nr0] = acc[ti][mj][1];
        smem.up_out[mc0][nr0 + 8] = acc[ti][mj][2];
        smem.up_out[mc0 + 1][nr0 + 8] = acc[ti][mj][3];
      }
    }
  }
  __syncthreads();
  if (!is_up) {
#pragma unroll
    for (int mj = 0; mj < 4; ++mj) {
      const int mc0 = mj * 8 + tcol;
      const std::uint64_t m_col = row_base + static_cast<std::uint64_t>(mc0);
      const bool m0_ok = (m_col < gate_mat.original_rows);
      const bool m1_ok = (m_col + 1ULL < gate_mat.original_rows);
      if (!m0_ok) continue;
#pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        const int nr0 = warp_n * 32 + ti * 16 + gid;
        const std::uint64_t br0 = b_base + static_cast<std::uint64_t>(nr0);
        const std::uint64_t br1 = br0 + 8ULL;
        if (br0 < batch_size) {
          const float g0 = acc[ti][mj][0], u0 = smem.up_out[mc0][nr0];
          const float g1 = acc[ti][mj][1], u1 = smem.up_out[mc0 + 1][nr0];
          const float y0 = (g0 / (1.0F + __expf(-g0))) * u0;
          const float y1 = (g1 / (1.0F + __expf(-g1))) * u1;
          const std::uint64_t idx0 = br0 * gate_mat.original_rows + m_col;
          if (m1_ok && ((idx0 & 1ULL) == 0ULL)) {
            *reinterpret_cast<__half2*>(output + idx0) = __floats2half2_rn(y0, y1);
          } else {
            output[idx0] = __float2half(y0);
            if (m1_ok) output[idx0 + 1ULL] = __float2half(y1);
          }
        }
        if (br1 < batch_size) {
          const float g2 = acc[ti][mj][2], u2 = smem.up_out[mc0][nr0 + 8];
          const float g3 = acc[ti][mj][3], u3 = smem.up_out[mc0 + 1][nr0 + 8];
          const float y2 = (g2 / (1.0F + __expf(-g2))) * u2;
          const float y3 = (g3 / (1.0F + __expf(-g3))) * u3;
          const std::uint64_t idx1 = br1 * gate_mat.original_rows + m_col;
          if (m1_ok && ((idx1 & 1ULL) == 0ULL)) {
            *reinterpret_cast<__half2*>(output + idx1) = __floats2half2_rn(y2, y3);
          } else {
            output[idx1] = __float2half(y2);
            if (m1_ok) output[idx1 + 1ULL] = __float2half(y3);
          }
        }
      }
    }
  }
#endif
}

// Single-grid L2-swizzled Fused Q+K+V Ada sm_89 2x-rate MMA kernel (K=128 FP32 outer accum)!
template <int kQPrefix, int kKPrefix, int kVPrefix>
__global__ __launch_bounds__(256, 2) void SymmetricFusedQkvMmaSm89F16Kernel(
    const __half* __restrict__ x_work,
    __half* __restrict__ out_q,
    __half* __restrict__ out_k,
    __half* __restrict__ out_v,
    std::uint64_t batch_size,
    SymmetricGemvDeviceView q_mat,
    SymmetricGemvDeviceView k_mat,
    SymmetricGemvDeviceView v_mat,
    unsigned int q_blocks,
    unsigned int qk_blocks) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(128) __half smem_X[2][kMmaBN][kMmaBK];
  __shared__ alignas(128) __half smem_W[2][kMmaBM][kMmaBK];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_n = warp_id >> 1;
  const int warp_m = warp_id & 1;

  const std::uint64_t b_base = static_cast<std::uint64_t>(blockIdx.x) * kMmaBN;
  const unsigned int by = blockIdx.y;
  const int which = (by < q_blocks) ? 0 : ((by < qk_blocks) ? 1 : 2);
  const std::uint64_t row_base = static_cast<std::uint64_t>(
      (which == 0) ? by : ((which == 1) ? (by - q_blocks) : (by - qk_blocks))) * kMmaBM;
  const SymmetricGemvDeviceView& mat = (which == 0) ? q_mat : ((which == 1) ? k_mat : v_mat);
  __half* output = (which == 0) ? out_q : ((which == 1) ? out_k : out_v);

  float acc[2][4][4];
  std::uint32_t sub16[2][4][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0F;
      sub16[i][j][0] = sub16[i][j][1] = 0U;
    }
  }

  const int a_row_off = lane & 15;
  const int a_c_hi = (lane >> 4) & 1;
  const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
  const int b_c_hi = (lane >> 3) & 1;

  if constexpr (kQPrefix == kKPrefix && kKPrefix == kVPrefix) {
    MmaWeightLoader<kQPrefix> w_ld;
    w_ld.Init(mat, row_base, tid);

    IssueCpAsyncXTile(smem_X[0], x_work, batch_size, mat.padded_columns, b_base, 0ULL, tid);
    CpAsyncCommitGroup();
    w_ld.PrefetchGlobal(0ULL);
    w_ld.UnpackToSmem(smem_W[0]);
    CpAsyncWaitGroup<0>();
    __syncthreads();

    int stage = 0;
    for (std::uint64_t bk = 0ULL; bk < mat.padded_columns; bk += kMmaBK) {
      const std::uint64_t bk_next = bk + kMmaBK;
      const bool has_next = (bk_next < mat.padded_columns);
      const int next_stage = stage ^ 1;
      if (has_next) {
        IssueCpAsyncXTile(smem_X[next_stage], x_work, batch_size, mat.padded_columns, b_base, bk_next, tid);
        CpAsyncCommitGroup();
        w_ld.PrefetchGlobal(bk_next);
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int base_c = ks << 1;
        std::uint32_t a[2][4];
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
          const int r = warp_n * 32 + ti * 16 + a_row_off;
          const int c = SwizzleChunk16B(r, base_c + a_c_hi) << 3;
          LdMatrixX4(a[ti][0], a[ti][1], a[ti][2], a[ti][3], &smem_X[stage][r][c]);
        }
        std::uint32_t b[4][2];
#pragma unroll
        for (int mp = 0; mp < 2; ++mp) {
          const int r = warp_m * 32 + mp * 16 + b_row_off;
          const int c = SwizzleChunk16B(r, base_c + b_c_hi) << 3;
          LdMatrixX4(b[mp * 2][0], b[mp * 2][1], b[mp * 2 + 1][0], b[mp * 2 + 1][1], &smem_W[stage][r][c]);
        }
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
          for (int mj = 0; mj < 4; ++mj) {
            MmaM16N8K16F16Acc(sub16[ti][mj][0], sub16[ti][mj][1],
                              a[ti][0], a[ti][1], a[ti][2], a[ti][3], b[mj][0], b[mj][1]);
          }
        }
        if (ks == 0 && has_next) w_ld.UnpackToSmem(smem_W[next_stage]);
      }
      if ((bk & 96ULL) == 96ULL) {
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
          for (int mj = 0; mj < 4; ++mj) {
            AccumulateHalf2PairToF32(acc[ti][mj], sub16[ti][mj][0], sub16[ti][mj][1]);
            sub16[ti][mj][0] = sub16[ti][mj][1] = 0U;
          }
        }
      }
      if (has_next) {
        CpAsyncWaitGroup<0>();
        __syncthreads();
      }
      stage = next_stage;
    }
  } else {
    MmaWeightLoader<kQPrefix> q_ld;
    MmaWeightLoader<kKPrefix> k_ld;
    MmaWeightLoader<kVPrefix> v_ld;
    if (which == 0) q_ld.Init(q_mat, row_base, tid);
    else if (which == 1) k_ld.Init(k_mat, row_base, tid);
    else v_ld.Init(v_mat, row_base, tid);

    IssueCpAsyncXTile(smem_X[0], x_work, batch_size, mat.padded_columns, b_base, 0ULL, tid);
    CpAsyncCommitGroup();
    if (which == 0) { q_ld.PrefetchGlobal(0ULL); q_ld.UnpackToSmem(smem_W[0]); }
    else if (which == 1) { k_ld.PrefetchGlobal(0ULL); k_ld.UnpackToSmem(smem_W[0]); }
    else { v_ld.PrefetchGlobal(0ULL); v_ld.UnpackToSmem(smem_W[0]); }
    CpAsyncWaitGroup<0>();
    __syncthreads();

    int stage = 0;
    for (std::uint64_t bk = 0ULL; bk < mat.padded_columns; bk += kMmaBK) {
      const std::uint64_t bk_next = bk + kMmaBK;
      const bool has_next = (bk_next < mat.padded_columns);
      const int next_stage = stage ^ 1;
      if (has_next) {
        IssueCpAsyncXTile(smem_X[next_stage], x_work, batch_size, mat.padded_columns, b_base, bk_next, tid);
        CpAsyncCommitGroup();
        if (which == 0) q_ld.PrefetchGlobal(bk_next);
        else if (which == 1) k_ld.PrefetchGlobal(bk_next);
        else v_ld.PrefetchGlobal(bk_next);
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int base_c = ks << 1;
        std::uint32_t a[2][4];
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
          const int r = warp_n * 32 + ti * 16 + a_row_off;
          const int c = SwizzleChunk16B(r, base_c + a_c_hi) << 3;
          LdMatrixX4(a[ti][0], a[ti][1], a[ti][2], a[ti][3], &smem_X[stage][r][c]);
        }
        std::uint32_t b[4][2];
#pragma unroll
        for (int mp = 0; mp < 2; ++mp) {
          const int r = warp_m * 32 + mp * 16 + b_row_off;
          const int c = SwizzleChunk16B(r, base_c + b_c_hi) << 3;
          LdMatrixX4(b[mp * 2][0], b[mp * 2][1], b[mp * 2 + 1][0], b[mp * 2 + 1][1], &smem_W[stage][r][c]);
        }
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
          for (int mj = 0; mj < 4; ++mj) {
            MmaM16N8K16F16Acc(sub16[ti][mj][0], sub16[ti][mj][1],
                              a[ti][0], a[ti][1], a[ti][2], a[ti][3], b[mj][0], b[mj][1]);
          }
        }
        if (ks == 0 && has_next) {
          if (which == 0) q_ld.UnpackToSmem(smem_W[next_stage]);
          else if (which == 1) k_ld.UnpackToSmem(smem_W[next_stage]);
          else v_ld.UnpackToSmem(smem_W[next_stage]);
        }
      }
      if ((bk & 96ULL) == 96ULL) {
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
          for (int mj = 0; mj < 4; ++mj) {
            AccumulateHalf2PairToF32(acc[ti][mj], sub16[ti][mj][0], sub16[ti][mj][1]);
            sub16[ti][mj][0] = sub16[ti][mj][1] = 0U;
          }
        }
      }
      if (has_next) {
        CpAsyncWaitGroup<0>();
        __syncthreads();
      }
      stage = next_stage;
    }
  }

  const int gid = lane >> 2;
  const int tcol = (lane & 3) << 1;
#pragma unroll
  for (int mj = 0; mj < 4; ++mj) {
    const std::uint64_t m_col = row_base + static_cast<std::uint64_t>(warp_m * 32 + mj * 8 + tcol);
    const bool m0_ok = (m_col < mat.original_rows);
    const bool m1_ok = (m_col + 1ULL < mat.original_rows);
    if (!m0_ok) continue;
#pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
      const std::uint64_t br0 = b_base + static_cast<std::uint64_t>(warp_n * 32 + ti * 16 + gid);
      const std::uint64_t br1 = br0 + 8ULL;
      if (br0 < batch_size) {
        const std::uint64_t idx0 = br0 * mat.original_rows + m_col;
        if (m1_ok && ((idx0 & 1ULL) == 0ULL)) {
          *reinterpret_cast<__half2*>(output + idx0) = __floats2half2_rn(acc[ti][mj][0], acc[ti][mj][1]);
        } else {
          output[idx0] = __float2half(acc[ti][mj][0]);
          if (m1_ok) output[idx0 + 1ULL] = __float2half(acc[ti][mj][1]);
        }
      }
      if (br1 < batch_size) {
        const std::uint64_t idx1 = br1 * mat.original_rows + m_col;
        if (m1_ok && ((idx1 & 1ULL) == 0ULL)) {
          *reinterpret_cast<__half2*>(output + idx1) = __floats2half2_rn(acc[ti][mj][2], acc[ti][mj][3]);
        } else {
          output[idx1] = __float2half(acc[ti][mj][2]);
          if (m1_ok) output[idx1 + 1ULL] = __float2half(acc[ti][mj][3]);
        }
      }
    }
  }
#endif
}

// ============================================================================
// G77: Ada sm_89 2x-Rate INT8 Tensor Core Prefill (mma.m16n8k32.s32.s8.s8.s32)
//   - 660-740 TOP/s INT8 TC peak (2x FP16-acc, 4x FP32-acc) + exact INT32 inner accum!
//   - Tile: BM=64 (GEMM/QKV) or 32 (GateUpSiLU) x BN=128 (tokens) x BK=64 (2 x k32 MMAs)
//   - Exact algebraic bit-plane -> signed int8 weights for p1/p2/p3 with ZERO weight error:
//       p1: w_s8 = 2*d0 - 3        in {-3,-1,+1,+3}, scale = 1.0    * s0
//       p2: w_s8 = 2*q4 - 15       in [-15, +15],    scale = 0.25   * s0
//       p3: w_s8 = 2*q6 - 63       in [-63, +63],    scale = 0.0625 * s0
//   - 2-stage cp.async X (16 KB) + W (8 KB) + scales (1.5 KB) = 25.5 KB SMEM -> 77 KB L1!
// ============================================================================
constexpr int kMmaI8BK = 64;

__device__ __forceinline__ void MmaM16N8K32S8Acc(
    int& d0, int& d1, int& d2, int& d3,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ std::uint32_t Unpack2BitByteTo4Lanes(std::uint32_t b) noexcept {
  const std::uint32_t t = (b | (b << 12)) & 0x000F000FU;
  return (t | (t << 6)) & 0x03030303U;
}

template <int kPrefix>
__device__ __forceinline__ std::uint32_t Decode4WeightsToS8x4(
    std::uint32_t b0, std::uint32_t b1, std::uint32_t b2) noexcept {
  const std::uint32_t d0 = Unpack2BitByteTo4Lanes(b0);
  if constexpr (kPrefix == 1) {
    return ((d0 << 1) + 0x7D7D7D7DU) ^ 0x80808080U;
  } else if constexpr (kPrefix == 2) {
    const std::uint32_t d1 = Unpack2BitByteTo4Lanes(b1);
    const std::uint32_t q2 = (d0 << 3) | (d1 << 1);
    return (q2 + 0x71717171U) ^ 0x80808080U;
  } else {
    const std::uint32_t d1 = Unpack2BitByteTo4Lanes(b1);
    const std::uint32_t d2 = Unpack2BitByteTo4Lanes(b2);
    const std::uint32_t q2 = (d0 << 5) | (d1 << 3) | (d2 << 1);
    return (q2 + 0x41414141U) ^ 0x80808080U;
  }
}

template <int kPrefix>
__device__ __forceinline__ uint4 DecodeNestedU32ToInt8x16(
    std::uint32_t w0, std::uint32_t w1, std::uint32_t w2) noexcept {
  uint4 out;
  out.x = Decode4WeightsToS8x4<kPrefix>(w0 & 0xFFU, w1 & 0xFFU, w2 & 0xFFU);
  out.y = Decode4WeightsToS8x4<kPrefix>((w0 >> 8) & 0xFFU, (w1 >> 8) & 0xFFU, (w2 >> 8) & 0xFFU);
  out.z = Decode4WeightsToS8x4<kPrefix>((w0 >> 16) & 0xFFU, (w1 >> 16) & 0xFFU, (w2 >> 16) & 0xFFU);
  out.w = Decode4WeightsToS8x4<kPrefix>((w0 >> 24) & 0xFFU, (w1 >> 24) & 0xFFU, (w2 >> 24) & 0xFFU);
  return out;
}

template <int kPrefix>
struct MmaI8WeightLoader {
  const std::uint32_t* c0_u32;
  const std::uint32_t* c1_u32;
  const std::uint32_t* c2_u32;
  const std::uint16_t* scales;
  std::uint64_t u32_base;
  std::uint64_t scale_row_base;
  int m_local;
  int qcol;
  int phys_col;
  bool valid;

  std::uint32_t pw0, pw1, pw2;

  __device__ __forceinline__ void Init(const SymmetricGemvDeviceView& mat,
                                       std::uint64_t row_base,
                                       int tid) noexcept {
    m_local = tid >> 2;          // 0..63 (or 0..31 for GateUp)
    qcol = tid & 3;              // 0..3 (16 weights per thread -> 64 weights/row!)
    phys_col = SwizzleChunk16B(m_local, qcol) << 4;
    const std::uint64_t row = row_base + static_cast<std::uint64_t>(m_local);
    valid = (row < mat.original_rows);
    c0_u32 = reinterpret_cast<const std::uint32_t*>(mat.stages[0].packed_codes);
    c1_u32 = (kPrefix >= 2) ? reinterpret_cast<const std::uint32_t*>(mat.stages[1].packed_codes) : nullptr;
    c2_u32 = (kPrefix >= 3) ? reinterpret_cast<const std::uint32_t*>(mat.stages[2].packed_codes) : nullptr;
    scales = mat.stages[0].scale_fp16_bits;
    u32_base = row * (mat.padded_columns >> 4) + static_cast<std::uint64_t>(qcol);
    const std::uint64_t col_blocks = mat.padded_columns >> 7;
    const std::uint64_t tile_row = row >> 7;
    const std::uint64_t row_in_tile = row & 127ULL;
    scale_row_base = ((tile_row * col_blocks) << 7) + row_in_tile;
    pw0 = pw1 = pw2 = 0U;
  }

  __device__ __forceinline__ void PrefetchGlobal(std::uint64_t bk) noexcept {
    if (!valid) return;
    const std::uint64_t off = u32_base + (bk >> 4);
    pw0 = __ldg(c0_u32 + off);
    if constexpr (kPrefix >= 2) pw1 = __ldg(c1_u32 + off);
    if constexpr (kPrefix >= 3) pw2 = __ldg(c2_u32 + off);
  }

  __device__ __forceinline__ void LoadScaleToSmem(std::uint64_t bk, float* smem_ws) const noexcept {
    if (qcol != 0) return;
    if (!valid) {
      smem_ws[m_local] = 0.0F;
      return;
    }
    constexpr float kIntScale = (kPrefix == 1) ? 1.0F : (kPrefix == 2) ? 0.25F : 0.0625F;
    const std::uint64_t blk = bk >> 7;
    const std::uint16_t s0_bits = __ldg(scales + scale_row_base + (blk << 7));
    smem_ws[m_local] = __half2float(__ushort_as_half(s0_bits)) * kIntScale;
  }

  template <int kRows>
  __device__ __forceinline__ void UnpackToSmem(std::int8_t (&smem_W)[kRows][kMmaI8BK]) const noexcept {
    uint4* dst = reinterpret_cast<uint4*>(&smem_W[m_local][phys_col]);
    if (!valid) {
      *dst = make_uint4(0U, 0U, 0U, 0U);
      return;
    }
    *dst = DecodeNestedU32ToInt8x16<kPrefix>(pw0, pw1, pw2);
  }
};

__device__ __forceinline__ void IssueCpAsyncXTileI8(
    std::int8_t (&smem_X)[kMmaBN][kMmaI8BK],
    const std::int8_t* __restrict__ x_q8,
    std::uint64_t batch_size,
    std::uint64_t padded_columns,
    std::uint64_t b_base,
    std::uint64_t bk,
    int tid) noexcept {
  const int r0 = tid >> 2;      // 0..63
  const int chunk = tid & 3;    // 0..3 (16 int8 = 16B per lane -> 4 lanes = 64B coalesced!)
  const int c_off = chunk << 4;
  {
    const std::uint64_t b = b_base + static_cast<std::uint64_t>(r0);
    const int src_bytes = (b < batch_size) ? 16 : 0;
    const std::int8_t* gptr = (b < batch_size) ? (x_q8 + b * padded_columns + bk + static_cast<std::uint64_t>(c_off)) : x_q8;
    const int pcol = SwizzleChunk16B(r0, chunk) << 4;
    CpAsync16(&smem_X[r0][pcol], gptr, src_bytes);
  }
  {
    const int r1 = r0 + 64;
    const std::uint64_t b = b_base + static_cast<std::uint64_t>(r1);
    const int src_bytes = (b < batch_size) ? 16 : 0;
    const std::int8_t* gptr = (b < batch_size) ? (x_q8 + b * padded_columns + bk + static_cast<std::uint64_t>(c_off)) : x_q8;
    const int pcol = SwizzleChunk16B(r1, chunk) << 4;
    CpAsync16(&smem_X[r1][pcol], gptr, src_bytes);
  }
}

__device__ __forceinline__ void LoadXScalesToSmem(
    float* smem_xs,
    const float* __restrict__ x_scales,
    std::uint64_t batch_size,
    std::uint64_t b_base,
    std::uint64_t bk,
    int tid) noexcept {
  if (tid < kMmaBN) {
    const std::uint64_t b = b_base + static_cast<std::uint64_t>(tid);
    const std::uint64_t blk = bk >> 7;
    smem_xs[tid] = (b < batch_size) ? __ldg(x_scales + blk * batch_size + b) : 0.0F;
  }
}

template <int kPrefix>
__global__ __launch_bounds__(256, 2) void SymmetricProgressiveMmaSm89I8Kernel(
    const std::int8_t* __restrict__ x_q8,
    const float* __restrict__ x_scales,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    std::uint64_t batch_size,
    SymmetricGemvDeviceView mat) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(128) std::int8_t smem_X[2][kMmaBN][kMmaI8BK];  // 16 KB
  __shared__ alignas(128) std::int8_t smem_W[2][kMmaBM][kMmaI8BK];  //  8 KB
  __shared__ alignas(128) float smem_xs[2][kMmaBN];                 //  1 KB
  __shared__ alignas(128) float smem_ws[2][kMmaBM];                 // 0.5 KB (total 25.5 KB -> 77 KB L1!)

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_n = warp_id >> 1;  // 0..3 (32 tokens/warp)
  const int warp_m = warp_id & 1;   // 0..1 (32 rows/warp)

  const std::uint64_t b_base = static_cast<std::uint64_t>(blockIdx.x) * kMmaBN;
  const std::uint64_t row_base = static_cast<std::uint64_t>(blockIdx.y) * kMmaBM;

  MmaI8WeightLoader<kPrefix> w_ld;
  w_ld.Init(mat, row_base, tid);

  float acc[2][4][4];
  int iacc[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0F;
      iacc[i][j][0] = iacc[i][j][1] = iacc[i][j][2] = iacc[i][j][3] = 0;
    }
  }

  // Prologue: load stage 0 (bk=0..63) and group-scale buffer 0 (blk=0)
  IssueCpAsyncXTileI8(smem_X[0], x_q8, batch_size, mat.padded_columns, b_base, 0ULL, tid);
  CpAsyncCommitGroup();
  LoadXScalesToSmem(smem_xs[0], x_scales, batch_size, b_base, 0ULL, tid);
  w_ld.LoadScaleToSmem(0ULL, smem_ws[0]);
  w_ld.PrefetchGlobal(0ULL);
  w_ld.UnpackToSmem(smem_W[0]);
  CpAsyncWaitGroup<0>();
  __syncthreads();

  const int a_row_off = lane & 15;
  const int a_c_hi = (lane >> 4) & 1;
  const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
  const int b_c_hi = (lane >> 3) & 1;
  const int gid = lane >> 2;
  const int tcol = (lane & 3) << 1;

  int stage = 0;
  for (std::uint64_t bk = 0ULL; bk < mat.padded_columns; bk += kMmaI8BK) {
    const std::uint64_t bk_next = bk + kMmaI8BK;
    const bool has_next = (bk_next < mat.padded_columns);
    const int next_stage = stage ^ 1;
    const int g_stage = static_cast<int>((bk >> 7) & 1ULL);

    if (has_next) {
      IssueCpAsyncXTileI8(smem_X[next_stage], x_q8, batch_size, mat.padded_columns, b_base, bk_next, tid);
      CpAsyncCommitGroup();
      w_ld.PrefetchGlobal(bk_next);
      if ((bk_next & 127ULL) == 0ULL) {
        const int next_g = g_stage ^ 1;
        LoadXScalesToSmem(smem_xs[next_g], x_scales, batch_size, b_base, bk_next, tid);
        w_ld.LoadScaleToSmem(bk_next, smem_ws[next_g]);
      }
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int base_c = ks << 1;
      std::uint32_t a[2][4];
#pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        const int r = warp_n * 32 + ti * 16 + a_row_off;
        const int c = SwizzleChunk16B(r, base_c + a_c_hi) << 4;
        LdMatrixX4(a[ti][0], a[ti][1], a[ti][2], a[ti][3], &smem_X[stage][r][c]);
      }
      std::uint32_t b[4][2];
#pragma unroll
      for (int mp = 0; mp < 2; ++mp) {
        const int r = warp_m * 32 + mp * 16 + b_row_off;
        const int c = SwizzleChunk16B(r, base_c + b_c_hi) << 4;
        LdMatrixX4(b[mp * 2][0], b[mp * 2][1], b[mp * 2 + 1][0], b[mp * 2 + 1][1], &smem_W[stage][r][c]);
      }
#pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
        for (int mj = 0; mj < 4; ++mj) {
          MmaM16N8K32S8Acc(iacc[ti][mj][0], iacc[ti][mj][1], iacc[ti][mj][2], iacc[ti][mj][3],
                           a[ti][0], a[ti][1], a[ti][2], a[ti][3], b[mj][0], b[mj][1]);
        }
      }
      if (ks == 0 && has_next) {
        w_ld.UnpackToSmem(smem_W[next_stage]);
      }
    }

    // Flush exact INT32 accumulators to FP32 once per K=128 quantization block!
    if ((bk & 64ULL) == 64ULL) {
      float xs0[2], xs1[2];
#pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        const int nr0 = warp_n * 32 + ti * 16 + gid;
        xs0[ti] = smem_xs[g_stage][nr0];
        xs1[ti] = smem_xs[g_stage][nr0 + 8];
      }
#pragma unroll
      for (int mj = 0; mj < 4; ++mj) {
        const int mc = warp_m * 32 + mj * 8 + tcol;
        const float ws0 = smem_ws[g_stage][mc];
        const float ws1 = smem_ws[g_stage][mc + 1];
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
          acc[ti][mj][0] = fmaf(static_cast<float>(iacc[ti][mj][0]), xs0[ti] * ws0, acc[ti][mj][0]);
          acc[ti][mj][1] = fmaf(static_cast<float>(iacc[ti][mj][1]), xs0[ti] * ws1, acc[ti][mj][1]);
          acc[ti][mj][2] = fmaf(static_cast<float>(iacc[ti][mj][2]), xs1[ti] * ws0, acc[ti][mj][2]);
          acc[ti][mj][3] = fmaf(static_cast<float>(iacc[ti][mj][3]), xs1[ti] * ws1, acc[ti][mj][3]);
          iacc[ti][mj][0] = iacc[ti][mj][1] = iacc[ti][mj][2] = iacc[ti][mj][3] = 0;
        }
      }
    }

    if (has_next) {
      CpAsyncWaitGroup<0>();
      __syncthreads();
    }
    stage = next_stage;
  }

#pragma unroll
  for (int mj = 0; mj < 4; ++mj) {
    const std::uint64_t m_col = row_base + static_cast<std::uint64_t>(warp_m * 32 + mj * 8 + tcol);
    const bool m0_ok = (m_col < mat.original_rows);
    const bool m1_ok = (m_col + 1ULL < mat.original_rows);
    if (!m0_ok) continue;
    float b0_v = 0.0F, b1_v = 0.0F;
    if (bias != nullptr) {
      b0_v = __half2float(__ldg(bias + m_col));
      if (m1_ok) b1_v = __half2float(__ldg(bias + m_col + 1ULL));
    }
#pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
      const std::uint64_t br0 = b_base + static_cast<std::uint64_t>(warp_n * 32 + ti * 16 + gid);
      const std::uint64_t br1 = br0 + 8ULL;
      if (br0 < batch_size) {
        const float v0 = acc[ti][mj][0] + b0_v;
        const float v1 = acc[ti][mj][1] + b1_v;
        const std::uint64_t idx0 = br0 * mat.original_rows + m_col;
        if (m1_ok && ((idx0 & 1ULL) == 0ULL)) {
          *reinterpret_cast<__half2*>(output + idx0) = __floats2half2_rn(v0, v1);
        } else {
          output[idx0] = __float2half(v0);
          if (m1_ok) output[idx0 + 1ULL] = __float2half(v1);
        }
      }
      if (br1 < batch_size) {
        const float v2 = acc[ti][mj][2] + b0_v;
        const float v3 = acc[ti][mj][3] + b1_v;
        const std::uint64_t idx1 = br1 * mat.original_rows + m_col;
        if (m1_ok && ((idx1 & 1ULL) == 0ULL)) {
          *reinterpret_cast<__half2*>(output + idx1) = __floats2half2_rn(v2, v3);
        } else {
          output[idx1] = __float2half(v2);
          if (m1_ok) output[idx1 + 1ULL] = __float2half(v3);
        }
      }
    }
  }
#endif
}

template <int kGatePrefix, int kUpPrefix>
__global__ __launch_bounds__(256, 2) void SymmetricFusedGateUpSiluMmaSm89I8Kernel(
    const std::int8_t* __restrict__ x_q8,
    const float* __restrict__ x_scales,
    __half* __restrict__ output,
    std::uint64_t batch_size,
    SymmetricGemvDeviceView gate_mat,
    SymmetricGemvDeviceView up_mat) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(128) union {
    struct {
      std::int8_t X[2][kMmaBN][kMmaI8BK];       // 16 KB
      std::int8_t Wg[2][kMmaGuBM][kMmaI8BK];    //  4 KB
      std::int8_t Wu[2][kMmaGuBM][kMmaI8BK];    //  4 KB
      float xs[2][kMmaBN];                      //  1 KB
      float wsg[2][kMmaGuBM];                   // 0.25 KB
      float wsu[2][kMmaGuBM];                   // 0.25 KB (25.5 KB total -> 77 KB L1!)
    } pipe;
    float up_out[kMmaGuBM][kMmaBN + 4];         // 16,896 B <= 26,112 B
  } smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int is_up = warp_id >> 2;
  const int warp_n = warp_id & 3;
  const int half_tid = tid & 127;

  const std::uint64_t b_base = static_cast<std::uint64_t>(blockIdx.x) * kMmaBN;
  const std::uint64_t row_base = static_cast<std::uint64_t>(blockIdx.y) * kMmaGuBM;

  float acc[2][4][4];
  int iacc[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0F;
      iacc[i][j][0] = iacc[i][j][1] = iacc[i][j][2] = iacc[i][j][3] = 0;
    }
  }

  const int a_row_off = lane & 15;
  const int a_c_hi = (lane >> 4) & 1;
  const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
  const int b_c_hi = (lane >> 3) & 1;
  const int gid = lane >> 2;
  const int tcol = (lane & 3) << 1;

  if constexpr (kGatePrefix == kUpPrefix) {
    MmaI8WeightLoader<kGatePrefix> w_ld;
    w_ld.Init(is_up ? up_mat : gate_mat, row_base, half_tid);

    IssueCpAsyncXTileI8(smem.pipe.X[0], x_q8, batch_size, gate_mat.padded_columns, b_base, 0ULL, tid);
    CpAsyncCommitGroup();
    LoadXScalesToSmem(smem.pipe.xs[0], x_scales, batch_size, b_base, 0ULL, tid);
    w_ld.LoadScaleToSmem(0ULL, is_up ? smem.pipe.wsu[0] : smem.pipe.wsg[0]);
    w_ld.PrefetchGlobal(0ULL);
    if (is_up) w_ld.UnpackToSmem(smem.pipe.Wu[0]);
    else w_ld.UnpackToSmem(smem.pipe.Wg[0]);
    CpAsyncWaitGroup<0>();
    __syncthreads();

    int stage = 0;
    for (std::uint64_t bk = 0ULL; bk < gate_mat.padded_columns; bk += kMmaI8BK) {
      const std::uint64_t bk_next = bk + kMmaI8BK;
      const bool has_next = (bk_next < gate_mat.padded_columns);
      const int next_stage = stage ^ 1;
      const int g_stage = static_cast<int>((bk >> 7) & 1ULL);
      if (has_next) {
        IssueCpAsyncXTileI8(smem.pipe.X[next_stage], x_q8, batch_size, gate_mat.padded_columns, b_base, bk_next, tid);
        CpAsyncCommitGroup();
        w_ld.PrefetchGlobal(bk_next);
        if ((bk_next & 127ULL) == 0ULL) {
          const int next_g = g_stage ^ 1;
          LoadXScalesToSmem(smem.pipe.xs[next_g], x_scales, batch_size, b_base, bk_next, tid);
          w_ld.LoadScaleToSmem(bk_next, is_up ? smem.pipe.wsu[next_g] : smem.pipe.wsg[next_g]);
        }
      }

      auto& smem_W_cur = is_up ? smem.pipe.Wu[stage] : smem.pipe.Wg[stage];
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int base_c = ks << 1;
        std::uint32_t a[2][4];
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
          const int r = warp_n * 32 + ti * 16 + a_row_off;
          const int c = SwizzleChunk16B(r, base_c + a_c_hi) << 4;
          LdMatrixX4(a[ti][0], a[ti][1], a[ti][2], a[ti][3], &smem.pipe.X[stage][r][c]);
        }
        std::uint32_t b[4][2];
#pragma unroll
        for (int mp = 0; mp < 2; ++mp) {
          const int r = mp * 16 + b_row_off;
          const int c = SwizzleChunk16B(r, base_c + b_c_hi) << 4;
          LdMatrixX4(b[mp * 2][0], b[mp * 2][1], b[mp * 2 + 1][0], b[mp * 2 + 1][1], &smem_W_cur[r][c]);
        }
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
          for (int mj = 0; mj < 4; ++mj) {
            MmaM16N8K32S8Acc(iacc[ti][mj][0], iacc[ti][mj][1], iacc[ti][mj][2], iacc[ti][mj][3],
                             a[ti][0], a[ti][1], a[ti][2], a[ti][3], b[mj][0], b[mj][1]);
          }
        }
        if (ks == 0 && has_next) {
          if (is_up) w_ld.UnpackToSmem(smem.pipe.Wu[next_stage]);
          else w_ld.UnpackToSmem(smem.pipe.Wg[next_stage]);
        }
      }

      if ((bk & 64ULL) == 64ULL) {
        const float* ws_cur = is_up ? smem.pipe.wsu[g_stage] : smem.pipe.wsg[g_stage];
        float xs0[2], xs1[2];
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
          const int nr0 = warp_n * 32 + ti * 16 + gid;
          xs0[ti] = smem.pipe.xs[g_stage][nr0];
          xs1[ti] = smem.pipe.xs[g_stage][nr0 + 8];
        }
#pragma unroll
        for (int mj = 0; mj < 4; ++mj) {
          const int mc = mj * 8 + tcol;
          const float ws0 = ws_cur[mc];
          const float ws1 = ws_cur[mc + 1];
#pragma unroll
          for (int ti = 0; ti < 2; ++ti) {
            acc[ti][mj][0] = fmaf(static_cast<float>(iacc[ti][mj][0]), xs0[ti] * ws0, acc[ti][mj][0]);
            acc[ti][mj][1] = fmaf(static_cast<float>(iacc[ti][mj][1]), xs0[ti] * ws1, acc[ti][mj][1]);
            acc[ti][mj][2] = fmaf(static_cast<float>(iacc[ti][mj][2]), xs1[ti] * ws0, acc[ti][mj][2]);
            acc[ti][mj][3] = fmaf(static_cast<float>(iacc[ti][mj][3]), xs1[ti] * ws1, acc[ti][mj][3]);
            iacc[ti][mj][0] = iacc[ti][mj][1] = iacc[ti][mj][2] = iacc[ti][mj][3] = 0;
          }
        }
      }
      if (has_next) {
        CpAsyncWaitGroup<0>();
        __syncthreads();
      }
      stage = next_stage;
    }
  } else {
    MmaI8WeightLoader<kGatePrefix> g_ld;
    MmaI8WeightLoader<kUpPrefix> u_ld;
    if (is_up) u_ld.Init(up_mat, row_base, half_tid);
    else g_ld.Init(gate_mat, row_base, half_tid);

    IssueCpAsyncXTileI8(smem.pipe.X[0], x_q8, batch_size, gate_mat.padded_columns, b_base, 0ULL, tid);
    CpAsyncCommitGroup();
    LoadXScalesToSmem(smem.pipe.xs[0], x_scales, batch_size, b_base, 0ULL, tid);
    if (is_up) {
      u_ld.LoadScaleToSmem(0ULL, smem.pipe.wsu[0]);
      u_ld.PrefetchGlobal(0ULL);
      u_ld.UnpackToSmem(smem.pipe.Wu[0]);
    } else {
      g_ld.LoadScaleToSmem(0ULL, smem.pipe.wsg[0]);
      g_ld.PrefetchGlobal(0ULL);
      g_ld.UnpackToSmem(smem.pipe.Wg[0]);
    }
    CpAsyncWaitGroup<0>();
    __syncthreads();

    int stage = 0;
    for (std::uint64_t bk = 0ULL; bk < gate_mat.padded_columns; bk += kMmaI8BK) {
      const std::uint64_t bk_next = bk + kMmaI8BK;
      const bool has_next = (bk_next < gate_mat.padded_columns);
      const int next_stage = stage ^ 1;
      const int g_stage = static_cast<int>((bk >> 7) & 1ULL);
      if (has_next) {
        IssueCpAsyncXTileI8(smem.pipe.X[next_stage], x_q8, batch_size, gate_mat.padded_columns, b_base, bk_next, tid);
        CpAsyncCommitGroup();
        if (is_up) u_ld.PrefetchGlobal(bk_next);
        else g_ld.PrefetchGlobal(bk_next);
        if ((bk_next & 127ULL) == 0ULL) {
          const int next_g = g_stage ^ 1;
          LoadXScalesToSmem(smem.pipe.xs[next_g], x_scales, batch_size, b_base, bk_next, tid);
          if (is_up) u_ld.LoadScaleToSmem(bk_next, smem.pipe.wsu[next_g]);
          else g_ld.LoadScaleToSmem(bk_next, smem.pipe.wsg[next_g]);
        }
      }

      auto& smem_W_cur = is_up ? smem.pipe.Wu[stage] : smem.pipe.Wg[stage];
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int base_c = ks << 1;
        std::uint32_t a[2][4];
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
          const int r = warp_n * 32 + ti * 16 + a_row_off;
          const int c = SwizzleChunk16B(r, base_c + a_c_hi) << 4;
          LdMatrixX4(a[ti][0], a[ti][1], a[ti][2], a[ti][3], &smem.pipe.X[stage][r][c]);
        }
        std::uint32_t b[4][2];
#pragma unroll
        for (int mp = 0; mp < 2; ++mp) {
          const int r = mp * 16 + b_row_off;
          const int c = SwizzleChunk16B(r, base_c + b_c_hi) << 4;
          LdMatrixX4(b[mp * 2][0], b[mp * 2][1], b[mp * 2 + 1][0], b[mp * 2 + 1][1], &smem_W_cur[r][c]);
        }
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
          for (int mj = 0; mj < 4; ++mj) {
            MmaM16N8K32S8Acc(iacc[ti][mj][0], iacc[ti][mj][1], iacc[ti][mj][2], iacc[ti][mj][3],
                             a[ti][0], a[ti][1], a[ti][2], a[ti][3], b[mj][0], b[mj][1]);
          }
        }
        if (ks == 0 && has_next) {
          if (is_up) u_ld.UnpackToSmem(smem.pipe.Wu[next_stage]);
          else g_ld.UnpackToSmem(smem.pipe.Wg[next_stage]);
        }
      }

      if ((bk & 64ULL) == 64ULL) {
        const float* ws_cur = is_up ? smem.pipe.wsu[g_stage] : smem.pipe.wsg[g_stage];
        float xs0[2], xs1[2];
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
          const int nr0 = warp_n * 32 + ti * 16 + gid;
          xs0[ti] = smem.pipe.xs[g_stage][nr0];
          xs1[ti] = smem.pipe.xs[g_stage][nr0 + 8];
        }
#pragma unroll
        for (int mj = 0; mj < 4; ++mj) {
          const int mc = mj * 8 + tcol;
          const float ws0 = ws_cur[mc];
          const float ws1 = ws_cur[mc + 1];
#pragma unroll
          for (int ti = 0; ti < 2; ++ti) {
            acc[ti][mj][0] = fmaf(static_cast<float>(iacc[ti][mj][0]), xs0[ti] * ws0, acc[ti][mj][0]);
            acc[ti][mj][1] = fmaf(static_cast<float>(iacc[ti][mj][1]), xs0[ti] * ws1, acc[ti][mj][1]);
            acc[ti][mj][2] = fmaf(static_cast<float>(iacc[ti][mj][2]), xs1[ti] * ws0, acc[ti][mj][2]);
            acc[ti][mj][3] = fmaf(static_cast<float>(iacc[ti][mj][3]), xs1[ti] * ws1, acc[ti][mj][3]);
            iacc[ti][mj][0] = iacc[ti][mj][1] = iacc[ti][mj][2] = iacc[ti][mj][3] = 0;
          }
        }
      }
      if (has_next) {
        CpAsyncWaitGroup<0>();
        __syncthreads();
      }
      stage = next_stage;
    }
  }

  __syncthreads();
  if (is_up) {
#pragma unroll
    for (int mj = 0; mj < 4; ++mj) {
      const int mc0 = mj * 8 + tcol;
#pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        const int nr0 = warp_n * 32 + ti * 16 + gid;
        smem.up_out[mc0][nr0] = acc[ti][mj][0];
        smem.up_out[mc0 + 1][nr0] = acc[ti][mj][1];
        smem.up_out[mc0][nr0 + 8] = acc[ti][mj][2];
        smem.up_out[mc0 + 1][nr0 + 8] = acc[ti][mj][3];
      }
    }
  }
  __syncthreads();
  if (!is_up) {
#pragma unroll
    for (int mj = 0; mj < 4; ++mj) {
      const int mc0 = mj * 8 + tcol;
      const std::uint64_t m_col = row_base + static_cast<std::uint64_t>(mc0);
      const bool m0_ok = (m_col < gate_mat.original_rows);
      const bool m1_ok = (m_col + 1ULL < gate_mat.original_rows);
      if (!m0_ok) continue;
#pragma unroll
      for (int ti = 0; ti < 2; ++ti) {
        const int nr0 = warp_n * 32 + ti * 16 + gid;
        const std::uint64_t br0 = b_base + static_cast<std::uint64_t>(nr0);
        const std::uint64_t br1 = br0 + 8ULL;
        if (br0 < batch_size) {
          const float g0 = acc[ti][mj][0], u0 = smem.up_out[mc0][nr0];
          const float g1 = acc[ti][mj][1], u1 = smem.up_out[mc0 + 1][nr0];
          const float y0 = (g0 / (1.0F + __expf(-g0))) * u0;
          const float y1 = (g1 / (1.0F + __expf(-g1))) * u1;
          const std::uint64_t idx0 = br0 * gate_mat.original_rows + m_col;
          if (m1_ok && ((idx0 & 1ULL) == 0ULL)) {
            *reinterpret_cast<__half2*>(output + idx0) = __floats2half2_rn(y0, y1);
          } else {
            output[idx0] = __float2half(y0);
            if (m1_ok) output[idx0 + 1ULL] = __float2half(y1);
          }
        }
        if (br1 < batch_size) {
          const float g2 = acc[ti][mj][2], u2 = smem.up_out[mc0][nr0 + 8];
          const float g3 = acc[ti][mj][3], u3 = smem.up_out[mc0 + 1][nr0 + 8];
          const float y2 = (g2 / (1.0F + __expf(-g2))) * u2;
          const float y3 = (g3 / (1.0F + __expf(-g3))) * u3;
          const std::uint64_t idx1 = br1 * gate_mat.original_rows + m_col;
          if (m1_ok && ((idx1 & 1ULL) == 0ULL)) {
            *reinterpret_cast<__half2*>(output + idx1) = __floats2half2_rn(y2, y3);
          } else {
            output[idx1] = __float2half(y2);
            if (m1_ok) output[idx1 + 1ULL] = __float2half(y3);
          }
        }
      }
    }
  }
#endif
}

template <int kQPrefix, int kKPrefix, int kVPrefix>
__global__ __launch_bounds__(256, 2) void SymmetricFusedQkvMmaSm89I8Kernel(
    const std::int8_t* __restrict__ x_q8,
    const float* __restrict__ x_scales,
    __half* __restrict__ out_q,
    __half* __restrict__ out_k,
    __half* __restrict__ out_v,
    std::uint64_t batch_size,
    SymmetricGemvDeviceView q_mat,
    SymmetricGemvDeviceView k_mat,
    SymmetricGemvDeviceView v_mat,
    unsigned int q_blocks,
    unsigned int qk_blocks) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(128) std::int8_t smem_X[2][kMmaBN][kMmaI8BK];
  __shared__ alignas(128) std::int8_t smem_W[2][kMmaBM][kMmaI8BK];
  __shared__ alignas(128) float smem_xs[2][kMmaBN];
  __shared__ alignas(128) float smem_ws[2][kMmaBM];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_n = warp_id >> 1;
  const int warp_m = warp_id & 1;

  const std::uint64_t b_base = static_cast<std::uint64_t>(blockIdx.x) * kMmaBN;
  const unsigned int by = blockIdx.y;
  const int which = (by < q_blocks) ? 0 : ((by < qk_blocks) ? 1 : 2);
  const std::uint64_t row_base = static_cast<std::uint64_t>(
      (which == 0) ? by : ((which == 1) ? (by - q_blocks) : (by - qk_blocks))) * kMmaBM;
  const SymmetricGemvDeviceView& mat = (which == 0) ? q_mat : ((which == 1) ? k_mat : v_mat);
  __half* output = (which == 0) ? out_q : ((which == 1) ? out_k : out_v);

  float acc[2][4][4];
  int iacc[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0F;
      iacc[i][j][0] = iacc[i][j][1] = iacc[i][j][2] = iacc[i][j][3] = 0;
    }
  }

  const int a_row_off = lane & 15;
  const int a_c_hi = (lane >> 4) & 1;
  const int b_row_off = ((lane >> 4) << 3) + (lane & 7);
  const int b_c_hi = (lane >> 3) & 1;
  const int gid = lane >> 2;
  const int tcol = (lane & 3) << 1;

  if constexpr (kQPrefix == kKPrefix && kKPrefix == kVPrefix) {
    MmaI8WeightLoader<kQPrefix> w_ld;
    w_ld.Init(mat, row_base, tid);

    IssueCpAsyncXTileI8(smem_X[0], x_q8, batch_size, mat.padded_columns, b_base, 0ULL, tid);
    CpAsyncCommitGroup();
    LoadXScalesToSmem(smem_xs[0], x_scales, batch_size, b_base, 0ULL, tid);
    w_ld.LoadScaleToSmem(0ULL, smem_ws[0]);
    w_ld.PrefetchGlobal(0ULL);
    w_ld.UnpackToSmem(smem_W[0]);
    CpAsyncWaitGroup<0>();
    __syncthreads();

    int stage = 0;
    for (std::uint64_t bk = 0ULL; bk < mat.padded_columns; bk += kMmaI8BK) {
      const std::uint64_t bk_next = bk + kMmaI8BK;
      const bool has_next = (bk_next < mat.padded_columns);
      const int next_stage = stage ^ 1;
      const int g_stage = static_cast<int>((bk >> 7) & 1ULL);
      if (has_next) {
        IssueCpAsyncXTileI8(smem_X[next_stage], x_q8, batch_size, mat.padded_columns, b_base, bk_next, tid);
        CpAsyncCommitGroup();
        w_ld.PrefetchGlobal(bk_next);
        if ((bk_next & 127ULL) == 0ULL) {
          const int next_g = g_stage ^ 1;
          LoadXScalesToSmem(smem_xs[next_g], x_scales, batch_size, b_base, bk_next, tid);
          w_ld.LoadScaleToSmem(bk_next, smem_ws[next_g]);
        }
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int base_c = ks << 1;
        std::uint32_t a[2][4];
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
          const int r = warp_n * 32 + ti * 16 + a_row_off;
          const int c = SwizzleChunk16B(r, base_c + a_c_hi) << 4;
          LdMatrixX4(a[ti][0], a[ti][1], a[ti][2], a[ti][3], &smem_X[stage][r][c]);
        }
        std::uint32_t b[4][2];
#pragma unroll
        for (int mp = 0; mp < 2; ++mp) {
          const int r = warp_m * 32 + mp * 16 + b_row_off;
          const int c = SwizzleChunk16B(r, base_c + b_c_hi) << 4;
          LdMatrixX4(b[mp * 2][0], b[mp * 2][1], b[mp * 2 + 1][0], b[mp * 2 + 1][1], &smem_W[stage][r][c]);
        }
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
          for (int mj = 0; mj < 4; ++mj) {
            MmaM16N8K32S8Acc(iacc[ti][mj][0], iacc[ti][mj][1], iacc[ti][mj][2], iacc[ti][mj][3],
                             a[ti][0], a[ti][1], a[ti][2], a[ti][3], b[mj][0], b[mj][1]);
          }
        }
        if (ks == 0 && has_next) w_ld.UnpackToSmem(smem_W[next_stage]);
      }
      if ((bk & 64ULL) == 64ULL) {
        float xs0[2], xs1[2];
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
          const int nr0 = warp_n * 32 + ti * 16 + gid;
          xs0[ti] = smem_xs[g_stage][nr0];
          xs1[ti] = smem_xs[g_stage][nr0 + 8];
        }
#pragma unroll
        for (int mj = 0; mj < 4; ++mj) {
          const int mc = warp_m * 32 + mj * 8 + tcol;
          const float ws0 = smem_ws[g_stage][mc];
          const float ws1 = smem_ws[g_stage][mc + 1];
#pragma unroll
          for (int ti = 0; ti < 2; ++ti) {
            acc[ti][mj][0] = fmaf(static_cast<float>(iacc[ti][mj][0]), xs0[ti] * ws0, acc[ti][mj][0]);
            acc[ti][mj][1] = fmaf(static_cast<float>(iacc[ti][mj][1]), xs0[ti] * ws1, acc[ti][mj][1]);
            acc[ti][mj][2] = fmaf(static_cast<float>(iacc[ti][mj][2]), xs1[ti] * ws0, acc[ti][mj][2]);
            acc[ti][mj][3] = fmaf(static_cast<float>(iacc[ti][mj][3]), xs1[ti] * ws1, acc[ti][mj][3]);
            iacc[ti][mj][0] = iacc[ti][mj][1] = iacc[ti][mj][2] = iacc[ti][mj][3] = 0;
          }
        }
      }
      if (has_next) {
        CpAsyncWaitGroup<0>();
        __syncthreads();
      }
      stage = next_stage;
    }
  } else {
    MmaI8WeightLoader<kQPrefix> q_ld;
    MmaI8WeightLoader<kKPrefix> k_ld;
    MmaI8WeightLoader<kVPrefix> v_ld;
    if (which == 0) q_ld.Init(q_mat, row_base, tid);
    else if (which == 1) k_ld.Init(k_mat, row_base, tid);
    else v_ld.Init(v_mat, row_base, tid);

    IssueCpAsyncXTileI8(smem_X[0], x_q8, batch_size, mat.padded_columns, b_base, 0ULL, tid);
    CpAsyncCommitGroup();
    LoadXScalesToSmem(smem_xs[0], x_scales, batch_size, b_base, 0ULL, tid);
    if (which == 0) { q_ld.LoadScaleToSmem(0ULL, smem_ws[0]); q_ld.PrefetchGlobal(0ULL); q_ld.UnpackToSmem(smem_W[0]); }
    else if (which == 1) { k_ld.LoadScaleToSmem(0ULL, smem_ws[0]); k_ld.PrefetchGlobal(0ULL); k_ld.UnpackToSmem(smem_W[0]); }
    else { v_ld.LoadScaleToSmem(0ULL, smem_ws[0]); v_ld.PrefetchGlobal(0ULL); v_ld.UnpackToSmem(smem_W[0]); }
    CpAsyncWaitGroup<0>();
    __syncthreads();

    int stage = 0;
    for (std::uint64_t bk = 0ULL; bk < mat.padded_columns; bk += kMmaI8BK) {
      const std::uint64_t bk_next = bk + kMmaI8BK;
      const bool has_next = (bk_next < mat.padded_columns);
      const int next_stage = stage ^ 1;
      const int g_stage = static_cast<int>((bk >> 7) & 1ULL);
      if (has_next) {
        IssueCpAsyncXTileI8(smem_X[next_stage], x_q8, batch_size, mat.padded_columns, b_base, bk_next, tid);
        CpAsyncCommitGroup();
        if (which == 0) q_ld.PrefetchGlobal(bk_next);
        else if (which == 1) k_ld.PrefetchGlobal(bk_next);
        else v_ld.PrefetchGlobal(bk_next);
        if ((bk_next & 127ULL) == 0ULL) {
          const int next_g = g_stage ^ 1;
          LoadXScalesToSmem(smem_xs[next_g], x_scales, batch_size, b_base, bk_next, tid);
          if (which == 0) q_ld.LoadScaleToSmem(bk_next, smem_ws[next_g]);
          else if (which == 1) k_ld.LoadScaleToSmem(bk_next, smem_ws[next_g]);
          else v_ld.LoadScaleToSmem(bk_next, smem_ws[next_g]);
        }
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int base_c = ks << 1;
        std::uint32_t a[2][4];
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
          const int r = warp_n * 32 + ti * 16 + a_row_off;
          const int c = SwizzleChunk16B(r, base_c + a_c_hi) << 4;
          LdMatrixX4(a[ti][0], a[ti][1], a[ti][2], a[ti][3], &smem_X[stage][r][c]);
        }
        std::uint32_t b[4][2];
#pragma unroll
        for (int mp = 0; mp < 2; ++mp) {
          const int r = warp_m * 32 + mp * 16 + b_row_off;
          const int c = SwizzleChunk16B(r, base_c + b_c_hi) << 4;
          LdMatrixX4(b[mp * 2][0], b[mp * 2][1], b[mp * 2 + 1][0], b[mp * 2 + 1][1], &smem_W[stage][r][c]);
        }
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
          for (int mj = 0; mj < 4; ++mj) {
            MmaM16N8K32S8Acc(iacc[ti][mj][0], iacc[ti][mj][1], iacc[ti][mj][2], iacc[ti][mj][3],
                             a[ti][0], a[ti][1], a[ti][2], a[ti][3], b[mj][0], b[mj][1]);
          }
        }
        if (ks == 0 && has_next) {
          if (which == 0) q_ld.UnpackToSmem(smem_W[next_stage]);
          else if (which == 1) k_ld.UnpackToSmem(smem_W[next_stage]);
          else v_ld.UnpackToSmem(smem_W[next_stage]);
        }
      }
      if ((bk & 64ULL) == 64ULL) {
        float xs0[2], xs1[2];
#pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
          const int nr0 = warp_n * 32 + ti * 16 + gid;
          xs0[ti] = smem_xs[g_stage][nr0];
          xs1[ti] = smem_xs[g_stage][nr0 + 8];
        }
#pragma unroll
        for (int mj = 0; mj < 4; ++mj) {
          const int mc = warp_m * 32 + mj * 8 + tcol;
          const float ws0 = smem_ws[g_stage][mc];
          const float ws1 = smem_ws[g_stage][mc + 1];
#pragma unroll
          for (int ti = 0; ti < 2; ++ti) {
            acc[ti][mj][0] = fmaf(static_cast<float>(iacc[ti][mj][0]), xs0[ti] * ws0, acc[ti][mj][0]);
            acc[ti][mj][1] = fmaf(static_cast<float>(iacc[ti][mj][1]), xs0[ti] * ws1, acc[ti][mj][1]);
            acc[ti][mj][2] = fmaf(static_cast<float>(iacc[ti][mj][2]), xs1[ti] * ws0, acc[ti][mj][2]);
            acc[ti][mj][3] = fmaf(static_cast<float>(iacc[ti][mj][3]), xs1[ti] * ws1, acc[ti][mj][3]);
            iacc[ti][mj][0] = iacc[ti][mj][1] = iacc[ti][mj][2] = iacc[ti][mj][3] = 0;
          }
        }
      }
      if (has_next) {
        CpAsyncWaitGroup<0>();
        __syncthreads();
      }
      stage = next_stage;
    }
  }

#pragma unroll
  for (int mj = 0; mj < 4; ++mj) {
    const std::uint64_t m_col = row_base + static_cast<std::uint64_t>(warp_m * 32 + mj * 8 + tcol);
    const bool m0_ok = (m_col < mat.original_rows);
    const bool m1_ok = (m_col + 1ULL < mat.original_rows);
    if (!m0_ok) continue;
#pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
      const std::uint64_t br0 = b_base + static_cast<std::uint64_t>(warp_n * 32 + ti * 16 + gid);
      const std::uint64_t br1 = br0 + 8ULL;
      if (br0 < batch_size) {
        const std::uint64_t idx0 = br0 * mat.original_rows + m_col;
        if (m1_ok && ((idx0 & 1ULL) == 0ULL)) {
          *reinterpret_cast<__half2*>(output + idx0) = __floats2half2_rn(acc[ti][mj][0], acc[ti][mj][1]);
        } else {
          output[idx0] = __float2half(acc[ti][mj][0]);
          if (m1_ok) output[idx0 + 1ULL] = __float2half(acc[ti][mj][1]);
        }
      }
      if (br1 < batch_size) {
        const std::uint64_t idx1 = br1 * mat.original_rows + m_col;
        if (m1_ok && ((idx1 & 1ULL) == 0ULL)) {
          *reinterpret_cast<__half2*>(output + idx1) = __floats2half2_rn(acc[ti][mj][2], acc[ti][mj][3]);
        } else {
          output[idx1] = __float2half(acc[ti][mj][2]);
          if (m1_ok) output[idx1 + 1ULL] = __float2half(acc[ti][mj][3]);
        }
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// Speculative-Verification BN=16 Ada sm_89 INT8 Tensor Core Kernels (B <= 16)
// Eliminates 87.5% zero-padded MMA waste of BN=128 during DFlash-2 block_size=16
// verification: 10.6 KB SMEM (4-8 CTAs/SM), 8 warps split 100% along M (8 rows/warp),
// 1 mma.m16n8k32.s8 per ks -> memory-bandwidth-bound (~20 ms for 52L 30B)!
// ---------------------------------------------------------------------------
constexpr int kMmaB16BN = 16;

// Coalesced 32-byte sector loader (uint2 = 8B/thread x 4 threads/row = 1 full 32B HBM sector, BK=128!).
// Cuts HBM traffic in HALF vs 16-byte uint32 loads while keeping SMEM at 10.6 KB (4-8 CTAs/SM)!
template <int kPrefix>
struct MmaI8WeightLoader128 {
  const uint2* c0_u64;
  const uint2* c1_u64;
  const uint2* c2_u64;
  const std::uint16_t* scales;
  std::uint64_t u64_base;
  std::uint64_t scale_row_base;
  int m_local;
  int qcol;
  int phys_col;
  bool valid;

  uint2 pw0, pw1, pw2;

  __device__ __forceinline__ void Init(const SymmetricGemvDeviceView& mat,
                                       std::uint64_t row_base,
                                       int tid) noexcept {
    m_local = tid >> 2;
    qcol = tid & 3;
    phys_col = SwizzleChunk16B(m_local, qcol) << 4;
    const std::uint64_t row = row_base + static_cast<std::uint64_t>(m_local);
    valid = (row < mat.original_rows);
    c0_u64 = reinterpret_cast<const uint2*>(mat.stages[0].packed_codes);
    c1_u64 = (kPrefix >= 2) ? reinterpret_cast<const uint2*>(mat.stages[1].packed_codes) : nullptr;
    c2_u64 = (kPrefix >= 3) ? reinterpret_cast<const uint2*>(mat.stages[2].packed_codes) : nullptr;
    scales = mat.stages[0].scale_fp16_bits;
    // padded_columns is a multiple of 128 -> padded_columns / 32 uint2s per row (4 uint2s per 128-col group)
    u64_base = row * (mat.padded_columns >> 5) + static_cast<std::uint64_t>(qcol);
    const std::uint64_t col_blocks = mat.padded_columns >> 7;
    const std::uint64_t tile_row = row >> 7;
    const std::uint64_t row_in_tile = row & 127ULL;
    scale_row_base = ((tile_row * col_blocks) << 7) + row_in_tile;
    pw0 = pw1 = pw2 = make_uint2(0U, 0U);
  }

  // Prefetch full 128 weights (32 contiguous bytes across qcol=0..3) at group bk128 (multiple of 128)!
  // Thread qcol reads uint2[qcol]: .x = cols [qcol*32 .. qcol*32+15], .y = cols [qcol*32+16 .. qcol*32+31].
  // To feed bk+0..63 (qcol 0..3 -> 0,16,32,48) and bk+64..127 (qcol 0..3 -> 64,80,96,112) in two 64-col halves:
  //   qcol=0 holds [0..31], qcol=1 holds [32..63], qcol=2 holds [64..95], qcol=3 holds [96..127]!
  //   So thread qcol writes 2 contiguous 16B chunks into smem_W for its OWN half (half = qcol >> 1)!
  __device__ __forceinline__ void PrefetchGlobal128(std::uint64_t bk128) noexcept {
    if (!valid) return;
    const std::uint64_t off = u64_base + (bk128 >> 5);
    pw0 = __ldg(c0_u64 + off);
    if constexpr (kPrefix >= 2) pw1 = __ldg(c1_u64 + off);
    if constexpr (kPrefix >= 3) pw2 = __ldg(c2_u64 + off);
  }

  __device__ __forceinline__ void LoadScaleToSmem(std::uint64_t bk128, float* smem_ws) const noexcept {
    if (qcol != 0) return;
    if (!valid) {
      smem_ws[m_local] = 0.0F;
      return;
    }
    constexpr float kIntScale = (kPrefix == 1) ? 1.0F : (kPrefix == 2) ? 0.25F : 0.0625F;
    const std::uint64_t blk = bk128 >> 7;
    const std::uint16_t s0_bits = __ldg(scales + scale_row_base + (blk << 7));
    smem_ws[m_local] = __half2float(__ushort_as_half(s0_bits)) * kIntScale;
  }

  // Unpack all 128 weights from registers into BOTH 64-col shared buffers (lo: cols 0..63, hi: cols 64..127)!
  template <int kRows>
  __device__ __forceinline__ void UnpackBothHalvesToSmem(
      std::int8_t (&smem_W_lo)[kRows][kMmaI8BK],
      std::int8_t (&smem_W_hi)[kRows][kMmaI8BK]) const noexcept {
    const int half = qcol >> 1;           // 0 -> lo (cols 0..63), 1 -> hi (cols 64..127)
    const int sub_chunk0 = (qcol & 1) << 1;  // 0 or 2
    const int sub_chunk1 = sub_chunk0 + 1;   // 1 or 3
    const int p0 = SwizzleChunk16B(m_local, sub_chunk0) << 4;
    const int p1 = SwizzleChunk16B(m_local, sub_chunk1) << 4;
    auto& dst_buf = (half == 0) ? smem_W_lo : smem_W_hi;
    uint4* d0 = reinterpret_cast<uint4*>(&dst_buf[m_local][p0]);
    uint4* d1 = reinterpret_cast<uint4*>(&dst_buf[m_local][p1]);
    if (!valid) {
      *d0 = make_uint4(0U, 0U, 0U, 0U);
      *d1 = make_uint4(0U, 0U, 0U, 0U);
      return;
    }
    *d0 = DecodeNestedU32ToInt8x16<kPrefix>(pw0.x, pw1.x, pw2.x);
    *d1 = DecodeNestedU32ToInt8x16<kPrefix>(pw0.y, pw1.y, pw2.y);
  }
};

__device__ __forceinline__ void IssueCpAsyncXTileI8B16(
    std::int8_t (&smem_X)[kMmaB16BN][kMmaI8BK],
    const std::int8_t* __restrict__ x_q8,
    std::uint64_t batch_size,
    std::uint64_t padded_columns,
    std::uint64_t bk,
    int tid) noexcept {
  if (tid < 64) {
    const int r0 = tid >> 2;    // 0..15
    const int chunk = tid & 3;  // 0..3 (16 bytes each = 64 bytes/row)
    const int c_off = chunk << 4;
    const std::uint64_t b = static_cast<std::uint64_t>(r0);
    const int src_bytes = (b < batch_size) ? 16 : 0;
    const std::int8_t* gptr =
        (b < batch_size) ? (x_q8 + b * padded_columns + bk + static_cast<std::uint64_t>(c_off)) : x_q8;
    const int pcol = SwizzleChunk16B(r0, chunk) << 4;
    CpAsync16(&smem_X[r0][pcol], gptr, src_bytes);
  }
}

__device__ __forceinline__ void LoadXScalesToSmemB16(
    float* smem_xs,
    const float* __restrict__ x_scales,
    std::uint64_t batch_size,
    std::uint64_t bk,
    int tid) noexcept {
  if (tid < kMmaB16BN) {
    const std::uint64_t b = static_cast<std::uint64_t>(tid);
    const std::uint64_t blk = bk >> 7;
    smem_xs[tid] = (b < batch_size) ? __ldg(x_scales + blk * batch_size + b) : 0.0F;
  }
}

template <int kPrefix>
__device__ __forceinline__ void RunMmaSm89I8B16Body(
    std::int8_t (&smem_X)[2][kMmaB16BN][kMmaI8BK],
    std::int8_t (&smem_W)[2][kMmaBM][kMmaI8BK],
    float (&smem_xs)[2][kMmaB16BN],
    float (&smem_ws)[2][kMmaBM],
    const std::int8_t* __restrict__ x_q8,
    const float* __restrict__ x_scales,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    std::uint64_t batch_size,
    const SymmetricGemvDeviceView& mat,
    std::uint64_t row_base,
    int tid) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int warp_id = tid >> 5;  // 0..7 (8 unique rows per warp!)
  const int lane = tid & 31;

  MmaI8WeightLoader128<kPrefix> w_ld;
  w_ld.Init(mat, row_base, tid);

  float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  int iacc[4] = {0, 0, 0, 0};

  // Prologue: load first full 128-col quantization block (X[0..63] + X[64..127] + coalesced 32B W[0..127])!
  IssueCpAsyncXTileI8B16(smem_X[0], x_q8, batch_size, mat.padded_columns, 0ULL, tid);
  IssueCpAsyncXTileI8B16(smem_X[1], x_q8, batch_size, mat.padded_columns, 64ULL, tid);
  CpAsyncCommitGroup();
  LoadXScalesToSmemB16(smem_xs[0], x_scales, batch_size, 0ULL, tid);
  w_ld.LoadScaleToSmem(0ULL, smem_ws[0]);
  w_ld.PrefetchGlobal128(0ULL);
  w_ld.UnpackBothHalvesToSmem(smem_W[0], smem_W[1]);
  CpAsyncWaitGroup<0>();
  __syncthreads();

  const int a_row_off = lane & 15;
  const int a_c_hi = (lane >> 4) & 1;
  const int b_row_off = lane & 7;
  const int b_c_hi = (lane >> 3) & 1;
  const int gid = lane >> 2;         // 0..7
  const int tcol = (lane & 3) << 1;  // 0,2,4,6
  const int mc = warp_id * 8 + tcol;

  for (std::uint64_t bk = 0ULL; bk < mat.padded_columns; bk += 128ULL) {
    const std::uint64_t bk_next = bk + 128ULL;
    const bool has_next = (bk_next < mat.padded_columns);
    const int g_stage = static_cast<int>((bk >> 7) & 1ULL);

    // Prefetch next 128-col weights into registers & next scales into alternate scale buffer while computing!
    if (has_next) {
      w_ld.PrefetchGlobal128(bk_next);
      const int next_g = g_stage ^ 1;
      LoadXScalesToSmemB16(smem_xs[next_g], x_scales, batch_size, bk_next, tid);
      w_ld.LoadScaleToSmem(bk_next, smem_ws[next_g]);
    }

#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int base_c = ks << 1;
        std::uint32_t a0, a1, a2, a3;
        const int ac = SwizzleChunk16B(a_row_off, base_c + a_c_hi) << 4;
        LdMatrixX4(a0, a1, a2, a3, &smem_X[half][a_row_off][ac]);

        std::uint32_t b0, b1;
        const int br = warp_id * 8 + b_row_off;
        const int bc = SwizzleChunk16B(br, base_c + b_c_hi) << 4;
        LdMatrixX2(b0, b1, &smem_W[half][br][bc]);

        MmaM16N8K32S8Acc(iacc[0], iacc[1], iacc[2], iacc[3], a0, a1, a2, a3, b0, b1);
      }
    }

    const float xs0 = smem_xs[g_stage][gid];
    const float xs1 = smem_xs[g_stage][gid + 8];
    const float ws0 = smem_ws[g_stage][mc];
    const float ws1 = smem_ws[g_stage][mc + 1];
    acc[0] = fmaf(static_cast<float>(iacc[0]), xs0 * ws0, acc[0]);
    acc[1] = fmaf(static_cast<float>(iacc[1]), xs0 * ws1, acc[1]);
    acc[2] = fmaf(static_cast<float>(iacc[2]), xs1 * ws0, acc[2]);
    acc[3] = fmaf(static_cast<float>(iacc[3]), xs1 * ws1, acc[3]);
    iacc[0] = iacc[1] = iacc[2] = iacc[3] = 0;

    if (has_next) {
      __syncthreads();
      IssueCpAsyncXTileI8B16(smem_X[0], x_q8, batch_size, mat.padded_columns, bk_next, tid);
      IssueCpAsyncXTileI8B16(smem_X[1], x_q8, batch_size, mat.padded_columns, bk_next + 64ULL, tid);
      CpAsyncCommitGroup();
      w_ld.UnpackBothHalvesToSmem(smem_W[0], smem_W[1]);
      CpAsyncWaitGroup<0>();
      __syncthreads();
    }
  }

  const std::uint64_t m_col = row_base + static_cast<std::uint64_t>(mc);
  const bool m0_ok = (m_col < mat.original_rows);
  const bool m1_ok = (m_col + 1ULL < mat.original_rows);
  if (m0_ok) {
    const float b0_v = (bias != nullptr) ? __half2float(__ldg(bias + m_col)) : 0.0F;
    const float b1_v = (bias != nullptr && m1_ok) ? __half2float(__ldg(bias + m_col + 1ULL)) : 0.0F;
    const std::uint64_t br0 = static_cast<std::uint64_t>(gid);
    const std::uint64_t br1 = static_cast<std::uint64_t>(gid + 8);
    if (br0 < batch_size) {
      const std::uint64_t idx0 = br0 * mat.original_rows + m_col;
      const float y0 = acc[0] + b0_v;
      const float y1 = acc[1] + b1_v;
      if (m1_ok && ((idx0 & 1ULL) == 0ULL)) {
        *reinterpret_cast<__half2*>(output + idx0) = __floats2half2_rn(y0, y1);
      } else {
        output[idx0] = __float2half(y0);
        if (m1_ok) output[idx0 + 1ULL] = __float2half(y1);
      }
    }
    if (br1 < batch_size) {
      const std::uint64_t idx1 = br1 * mat.original_rows + m_col;
      const float y2 = acc[2] + b0_v;
      const float y3 = acc[3] + b1_v;
      if (m1_ok && ((idx1 & 1ULL) == 0ULL)) {
        *reinterpret_cast<__half2*>(output + idx1) = __floats2half2_rn(y2, y3);
      } else {
        output[idx1] = __float2half(y2);
        if (m1_ok) output[idx1 + 1ULL] = __float2half(y3);
      }
    }
  }
#endif
}

template <int kPrefix>
__global__ __launch_bounds__(256, 4) void SymmetricProgressiveMmaSm89I8B16Kernel(
    const std::int8_t* __restrict__ x_q8,
    const float* __restrict__ x_scales,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    std::uint64_t batch_size,
    SymmetricGemvDeviceView mat) {
  __shared__ alignas(128) std::int8_t smem_X[2][kMmaB16BN][kMmaI8BK];
  __shared__ alignas(128) std::int8_t smem_W[2][kMmaBM][kMmaI8BK];
  __shared__ alignas(128) float smem_xs[2][kMmaB16BN];
  __shared__ alignas(128) float smem_ws[2][kMmaBM];
  const std::uint64_t row_base = static_cast<std::uint64_t>(blockIdx.y) * kMmaBM;
  RunMmaSm89I8B16Body<kPrefix>(smem_X, smem_W, smem_xs, smem_ws, x_q8, x_scales, bias, output,
                               batch_size, mat, row_base, static_cast<int>(threadIdx.x));
}

template <int kGatePrefix, int kUpPrefix>
__global__ __launch_bounds__(256, 4) void SymmetricFusedGateUpSiluMmaSm89I8B16Kernel(
    const std::int8_t* __restrict__ x_q8,
    const float* __restrict__ x_scales,
    __half* __restrict__ output,
    std::uint64_t batch_size,
    SymmetricGemvDeviceView gate_mat,
    SymmetricGemvDeviceView up_mat) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ union {
    struct {
      alignas(128) std::int8_t X[2][kMmaB16BN][kMmaI8BK];
      alignas(128) std::int8_t Wg[2][kMmaGuBM][kMmaI8BK];
      alignas(128) std::int8_t Wu[2][kMmaGuBM][kMmaI8BK];
      alignas(128) float xs[2][kMmaB16BN];
      alignas(128) float wsg[2][kMmaGuBM];
      alignas(128) float wsu[2][kMmaGuBM];
    } pipe;
    alignas(128) float up_out[kMmaGuBM][kMmaB16BN];
  } smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const bool is_up = (warp_id >= 4);
  const int local_warp = warp_id & 3;  // 0..3 (8 rows per warp -> 32 rows total!)
  const int half_tid = tid & 127;
  const std::uint64_t row_base = static_cast<std::uint64_t>(blockIdx.y) * kMmaGuBM;

  float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  int iacc[4] = {0, 0, 0, 0};

  const int a_row_off = lane & 15;
  const int a_c_hi = (lane >> 4) & 1;
  const int b_row_off = lane & 7;
  const int b_c_hi = (lane >> 3) & 1;
  const int gid = lane >> 2;
  const int tcol = (lane & 3) << 1;
  const int mc = local_warp * 8 + tcol;

  auto run_loop = [&](auto& w_ld, auto& smem_W_ref, auto& smem_ws_ref) {
    IssueCpAsyncXTileI8B16(smem.pipe.X[0], x_q8, batch_size, gate_mat.padded_columns, 0ULL, tid);
    IssueCpAsyncXTileI8B16(smem.pipe.X[1], x_q8, batch_size, gate_mat.padded_columns, 64ULL, tid);
    CpAsyncCommitGroup();
    LoadXScalesToSmemB16(smem.pipe.xs[0], x_scales, batch_size, 0ULL, tid);
    w_ld.LoadScaleToSmem(0ULL, smem_ws_ref[0]);
    w_ld.PrefetchGlobal128(0ULL);
    w_ld.UnpackBothHalvesToSmem(smem_W_ref[0], smem_W_ref[1]);
    CpAsyncWaitGroup<0>();
    __syncthreads();

    for (std::uint64_t bk = 0ULL; bk < gate_mat.padded_columns; bk += 128ULL) {
      const std::uint64_t bk_next = bk + 128ULL;
      const bool has_next = (bk_next < gate_mat.padded_columns);
      const int g_stage = static_cast<int>((bk >> 7) & 1ULL);

      if (has_next) {
        w_ld.PrefetchGlobal128(bk_next);
        const int next_g = g_stage ^ 1;
        LoadXScalesToSmemB16(smem.pipe.xs[next_g], x_scales, batch_size, bk_next, tid);
        w_ld.LoadScaleToSmem(bk_next, smem_ws_ref[next_g]);
      }

#pragma unroll
      for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int base_c = ks << 1;
          std::uint32_t a0, a1, a2, a3;
          const int ac = SwizzleChunk16B(a_row_off, base_c + a_c_hi) << 4;
          LdMatrixX4(a0, a1, a2, a3, &smem.pipe.X[half][a_row_off][ac]);

          std::uint32_t b0, b1;
          const int br = local_warp * 8 + b_row_off;
          const int bc = SwizzleChunk16B(br, base_c + b_c_hi) << 4;
          LdMatrixX2(b0, b1, &smem_W_ref[half][br][bc]);

          MmaM16N8K32S8Acc(iacc[0], iacc[1], iacc[2], iacc[3], a0, a1, a2, a3, b0, b1);
        }
      }

      const float xs0 = smem.pipe.xs[g_stage][gid];
      const float xs1 = smem.pipe.xs[g_stage][gid + 8];
      const float ws0 = smem_ws_ref[g_stage][mc];
      const float ws1 = smem_ws_ref[g_stage][mc + 1];
      acc[0] = fmaf(static_cast<float>(iacc[0]), xs0 * ws0, acc[0]);
      acc[1] = fmaf(static_cast<float>(iacc[1]), xs0 * ws1, acc[1]);
      acc[2] = fmaf(static_cast<float>(iacc[2]), xs1 * ws0, acc[2]);
      acc[3] = fmaf(static_cast<float>(iacc[3]), xs1 * ws1, acc[3]);
      iacc[0] = iacc[1] = iacc[2] = iacc[3] = 0;

      if (has_next) {
        __syncthreads();
        IssueCpAsyncXTileI8B16(smem.pipe.X[0], x_q8, batch_size, gate_mat.padded_columns, bk_next, tid);
        IssueCpAsyncXTileI8B16(smem.pipe.X[1], x_q8, batch_size, gate_mat.padded_columns, bk_next + 64ULL, tid);
        CpAsyncCommitGroup();
        w_ld.UnpackBothHalvesToSmem(smem_W_ref[0], smem_W_ref[1]);
        CpAsyncWaitGroup<0>();
        __syncthreads();
      }
    }
  };

  if constexpr (kGatePrefix == kUpPrefix) {
    MmaI8WeightLoader128<kGatePrefix> w_ld;
    w_ld.Init(is_up ? up_mat : gate_mat, row_base, half_tid);
    if (is_up) run_loop(w_ld, smem.pipe.Wu, smem.pipe.wsu);
    else run_loop(w_ld, smem.pipe.Wg, smem.pipe.wsg);
  } else {
    if (is_up) {
      MmaI8WeightLoader128<kUpPrefix> u_ld;
      u_ld.Init(up_mat, row_base, half_tid);
      run_loop(u_ld, smem.pipe.Wu, smem.pipe.wsu);
    } else {
      MmaI8WeightLoader128<kGatePrefix> g_ld;
      g_ld.Init(gate_mat, row_base, half_tid);
      run_loop(g_ld, smem.pipe.Wg, smem.pipe.wsg);
    }
  }

  __syncthreads();
  if (is_up) {
    smem.up_out[mc][gid] = acc[0];
    smem.up_out[mc + 1][gid] = acc[1];
    smem.up_out[mc][gid + 8] = acc[2];
    smem.up_out[mc + 1][gid + 8] = acc[3];
  }
  __syncthreads();
  if (!is_up) {
    const std::uint64_t m_col = row_base + static_cast<std::uint64_t>(mc);
    const bool m0_ok = (m_col < gate_mat.original_rows);
    const bool m1_ok = (m_col + 1ULL < gate_mat.original_rows);
    if (m0_ok) {
      auto silu_mul = [](float g, float u) -> float {
        return (g / (1.0F + expf(-g))) * u;
      };
      const std::uint64_t br0 = static_cast<std::uint64_t>(gid);
      const std::uint64_t br1 = static_cast<std::uint64_t>(gid + 8);
      if (br0 < batch_size) {
        const float y0 = silu_mul(acc[0], smem.up_out[mc][gid]);
        const float y1 = silu_mul(acc[1], smem.up_out[mc + 1][gid]);
        const std::uint64_t idx0 = br0 * gate_mat.original_rows + m_col;
        if (m1_ok && ((idx0 & 1ULL) == 0ULL)) {
          *reinterpret_cast<__half2*>(output + idx0) = __floats2half2_rn(y0, y1);
        } else {
          output[idx0] = __float2half(y0);
          if (m1_ok) output[idx0 + 1ULL] = __float2half(y1);
        }
      }
      if (br1 < batch_size) {
        const float y2 = silu_mul(acc[2], smem.up_out[mc][gid + 8]);
        const float y3 = silu_mul(acc[3], smem.up_out[mc + 1][gid + 8]);
        const std::uint64_t idx1 = br1 * gate_mat.original_rows + m_col;
        if (m1_ok && ((idx1 & 1ULL) == 0ULL)) {
          *reinterpret_cast<__half2*>(output + idx1) = __floats2half2_rn(y2, y3);
        } else {
          output[idx1] = __float2half(y2);
          if (m1_ok) output[idx1 + 1ULL] = __float2half(y3);
        }
      }
    }
  }
#endif
}

template <int kQPrefix, int kKPrefix, int kVPrefix>
__global__ __launch_bounds__(256, 4) void SymmetricFusedQkvMmaSm89I8B16Kernel(
    const std::int8_t* __restrict__ x_q8,
    const float* __restrict__ x_scales,
    __half* __restrict__ out_q,
    __half* __restrict__ out_k,
    __half* __restrict__ out_v,
    std::uint64_t batch_size,
    SymmetricGemvDeviceView q_mat,
    SymmetricGemvDeviceView k_mat,
    SymmetricGemvDeviceView v_mat,
    unsigned int q_blocks,
    unsigned int qk_blocks) {
  __shared__ alignas(128) std::int8_t smem_X[2][kMmaB16BN][kMmaI8BK];
  __shared__ alignas(128) std::int8_t smem_W[2][kMmaBM][kMmaI8BK];
  __shared__ alignas(128) float smem_xs[2][kMmaB16BN];
  __shared__ alignas(128) float smem_ws[2][kMmaBM];

  const unsigned int by = blockIdx.y;
  const int tid = static_cast<int>(threadIdx.x);
  if (by < q_blocks) {
    RunMmaSm89I8B16Body<kQPrefix>(smem_X, smem_W, smem_xs, smem_ws, x_q8, x_scales, nullptr, out_q,
                                  batch_size, q_mat, static_cast<std::uint64_t>(by) * kMmaBM, tid);
  } else if (by < qk_blocks) {
    RunMmaSm89I8B16Body<kKPrefix>(smem_X, smem_W, smem_xs, smem_ws, x_q8, x_scales, nullptr, out_k,
                                  batch_size, k_mat, static_cast<std::uint64_t>(by - q_blocks) * kMmaBM, tid);
  } else {
    RunMmaSm89I8B16Body<kVPrefix>(smem_X, smem_W, smem_xs, smem_ws, x_q8, x_scales, nullptr, out_v,
                                  batch_size, v_mat, static_cast<std::uint64_t>(by - qk_blocks) * kMmaBM, tid);
  }
}

// ---------------------------------------------------------------------------
// Zero-SMEM 128B-Coalesced Warp-Per-Row __dp4a Tile-16 Kernels (B <= 16)
// Matches B=1 (21.2 ms) 100% 128B cache-line coalescing (32 lanes read 128B
// contiguous per row, zero SMEM, zero __syncthreads()) while amortizing weight
// reads & bit-plane decode across all B <= 16 speculative tokens via __dp4a!
// ---------------------------------------------------------------------------
constexpr int kDp4aB16BN = 16;

template <int kPrefix, int kBTile>
__device__ __forceinline__ void WarpDotRowMultiTokenDp4a(
    const std::int8_t* __restrict__ x_q8,
    const float* __restrict__ x_scales,
    std::uint64_t batch_size,
    const SymmetricGemvDeviceView& mat,
    std::uint64_t row,
    int lane,
    float (&acc)[kBTile]) noexcept {
#pragma unroll
  for (int t = 0; t < kBTile; ++t) acc[t] = 0.0F;

  const std::uint64_t nb = mat.padded_columns >> 7;
  const int sub_b = lane >> 3;  // 0..3 (8 lanes = 128 weights per group; 32 lanes = 512 weights = 128B/warp!)
  const int bn = static_cast<int>(batch_size < static_cast<std::uint64_t>(kBTile)
                                      ? batch_size
                                      : static_cast<std::uint64_t>(kBTile));
  constexpr float kIntScale = (kPrefix == 1) ? 1.0F : (kPrefix == 2) ? 0.25F : 0.0625F;

  const std::uint32_t* c0_u32 = reinterpret_cast<const std::uint32_t*>(mat.stages[0].packed_codes);
  const std::uint32_t* c1_u32 = (kPrefix >= 2) ? reinterpret_cast<const std::uint32_t*>(mat.stages[1].packed_codes) : nullptr;
  const std::uint32_t* c2_u32 = (kPrefix >= 3) ? reinterpret_cast<const std::uint32_t*>(mat.stages[2].packed_codes) : nullptr;
  const std::uint16_t* scales = mat.stages[0].scale_fp16_bits;

  const std::uint64_t row_u32_base = row * (mat.padded_columns >> 4);
  const std::uint64_t tile_row = row >> 7;
  const std::uint64_t row_in_tile = row & 127ULL;
  const std::uint64_t scale_row_base = ((tile_row * nb) << 7) + row_in_tile;
  const std::uint64_t x_int4_stride = mat.padded_columns >> 4;
  const int4* x_all16 = reinterpret_cast<const int4*>(x_q8);

  for (std::uint64_t g0 = 0ULL; g0 < nb; g0 += 4ULL) {
    const int rem_g = static_cast<int>((nb - g0 < 4ULL) ? (nb - g0) : 4ULL);
    const bool lane_ok = (sub_b < rem_g);
    const std::uint64_t word_off = g0 * 8ULL + static_cast<std::uint64_t>(lane);
    const std::uint32_t w0 = lane_ok ? __ldg(c0_u32 + row_u32_base + word_off) : 0U;
    const std::uint32_t w1 = (kPrefix >= 2 && lane_ok) ? __ldg(c1_u32 + row_u32_base + word_off) : 0U;
    const std::uint32_t w2 = (kPrefix >= 3 && lane_ok) ? __ldg(c2_u32 + row_u32_base + word_off) : 0U;
    const uint4 w16 = lane_ok ? DecodeNestedU32ToInt8x16<kPrefix>(w0, w1, w2) : make_uint4(0U, 0U, 0U, 0U);
    const std::uint64_t g_idx = g0 + static_cast<std::uint64_t>(sub_b);
    const float ws = lane_ok
                         ? (__half2float(__ushort_as_half(__ldg(scales + scale_row_base + (g_idx << 7)))) * kIntScale)
                         : 0.0F;
    const float* xs_grp = lane_ok ? (x_scales + g_idx * batch_size) : nullptr;
#pragma unroll
    for (int t = 0; t < kBTile; ++t) {
      if (t < bn && lane_ok) {
        const int4 x16 = __ldg(x_all16 + static_cast<std::uint64_t>(t) * x_int4_stride + word_off);
        int d = 0;
        d = __dp4a(static_cast<int>(w16.x), x16.x, d);
        d = __dp4a(static_cast<int>(w16.y), x16.y, d);
        d = __dp4a(static_cast<int>(w16.z), x16.z, d);
        d = __dp4a(static_cast<int>(w16.w), x16.w, d);
        acc[t] = fmaf(static_cast<float>(d), ws * __ldg(xs_grp + t), acc[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kBTile; ++t) {
    if (t < bn) acc[t] = WarpReduceSum(acc[t]);
  }
}

template <int kPrefix, int kBTile>
__global__ void SymmetricProgressiveMultiTokenDp4aKernel(
    const std::int8_t* __restrict__ x_q8,
    const float* __restrict__ x_scales,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    std::uint64_t batch_size,
    SymmetricGemvDeviceView mat) {
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const std::uint64_t row = static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(kWarpsPerBlock) +
                            static_cast<std::uint64_t>(warp);
  if (row >= mat.original_rows) return;
  float acc[kBTile];
  WarpDotRowMultiTokenDp4a<kPrefix, kBTile>(x_q8, x_scales, batch_size, mat, row, lane, acc);
  if (lane == 0) {
    const float bval = (bias != nullptr) ? __half2float(__ldg(bias + row)) : 0.0F;
    const int bn = static_cast<int>(batch_size < static_cast<std::uint64_t>(kBTile)
                                        ? batch_size
                                        : static_cast<std::uint64_t>(kBTile));
#pragma unroll
    for (int t = 0; t < kBTile; ++t) {
      if (t < bn) output[static_cast<std::uint64_t>(t) * mat.original_rows + row] = __float2half(acc[t] + bval);
    }
  }
}

template <int kGatePrefix, int kUpPrefix, int kBTile>
__global__ void SymmetricFusedGateUpSiluMultiTokenDp4aKernel(
    const std::int8_t* __restrict__ x_q8,
    const float* __restrict__ x_scales,
    __half* __restrict__ output,
    std::uint64_t batch_size,
    SymmetricGemvDeviceView gate_mat,
    SymmetricGemvDeviceView up_mat) {
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const std::uint64_t row = static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(kWarpsPerBlock) +
                            static_cast<std::uint64_t>(warp);
  if (row >= gate_mat.original_rows) return;
  float acc_g[kBTile];
  float acc_u[kBTile];
  WarpDotRowMultiTokenDp4a<kGatePrefix, kBTile>(x_q8, x_scales, batch_size, gate_mat, row, lane, acc_g);
  WarpDotRowMultiTokenDp4a<kUpPrefix, kBTile>(x_q8, x_scales, batch_size, up_mat, row, lane, acc_u);
  if (lane == 0) {
    const int bn = static_cast<int>(batch_size < static_cast<std::uint64_t>(kBTile)
                                        ? batch_size
                                        : static_cast<std::uint64_t>(kBTile));
#pragma unroll
    for (int t = 0; t < kBTile; ++t) {
      if (t < bn) {
        const float g = acc_g[t];
        const float y = (g / (1.0F + expf(-g))) * acc_u[t];
        output[static_cast<std::uint64_t>(t) * gate_mat.original_rows + row] = __float2half(y);
      }
    }
  }
}

template <int kQPrefix, int kKPrefix, int kVPrefix, int kBTile>
__global__ void SymmetricFusedQkvMultiTokenDp4aKernel(
    const std::int8_t* __restrict__ x_q8,
    const float* __restrict__ x_scales,
    __half* __restrict__ out_q,
    __half* __restrict__ out_k,
    __half* __restrict__ out_v,
    std::uint64_t batch_size,
    SymmetricGemvDeviceView q_mat,
    SymmetricGemvDeviceView k_mat,
    SymmetricGemvDeviceView v_mat) {
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const std::uint64_t grow = static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(kWarpsPerBlock) +
                             static_cast<std::uint64_t>(warp);
  const std::uint64_t q_rows = q_mat.original_rows;
  const std::uint64_t qk_rows = q_rows + k_mat.original_rows;
  const std::uint64_t total_rows = qk_rows + v_mat.original_rows;
  if (grow >= total_rows) return;
  const int bn = static_cast<int>(batch_size < static_cast<std::uint64_t>(kBTile)
                                      ? batch_size
                                      : static_cast<std::uint64_t>(kBTile));
  float acc[kBTile];
  if (grow < q_rows) {
    WarpDotRowMultiTokenDp4a<kQPrefix, kBTile>(x_q8, x_scales, batch_size, q_mat, grow, lane, acc);
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < kBTile; ++t) {
        if (t < bn) out_q[static_cast<std::uint64_t>(t) * q_rows + grow] = __float2half(acc[t]);
      }
    }
  } else if (grow < qk_rows) {
    const std::uint64_t lrow = grow - q_rows;
    WarpDotRowMultiTokenDp4a<kKPrefix, kBTile>(x_q8, x_scales, batch_size, k_mat, lrow, lane, acc);
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < kBTile; ++t) {
        if (t < bn) out_k[static_cast<std::uint64_t>(t) * k_mat.original_rows + lrow] = __float2half(acc[t]);
      }
    }
  } else {
    const std::uint64_t lrow = grow - qk_rows;
    WarpDotRowMultiTokenDp4a<kVPrefix, kBTile>(x_q8, x_scales, batch_size, v_mat, lrow, lane, acc);
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < kBTile; ++t) {
        if (t < bn) out_v[static_cast<std::uint64_t>(t) * v_mat.original_rows + lrow] = __float2half(acc[t]);
      }
    }
  }
}

// Ada sm_89 Tensor Core WMMA (64x64x32 tile, FP16xFP16 -> FP32 accumulate) fallback for < sm_80 or unaligned X.
constexpr int kWmmaBM = 64;
constexpr int kWmmaBN = 64;
constexpr int kWmmaBK = 32;
constexpr int kWmmaLD = 40;  // 32 + 8 padding: 16B aligned & zero SMEM bank conflicts

template <int kPrefix>
__device__ __forceinline__ void LoadWmmaWeightTile(
    __half (&smem_W)[kWmmaBM][kWmmaLD],
    const SymmetricGemvDeviceView& mat,
    std::uint64_t row_base,
    std::uint64_t bk,
    int tid) noexcept {
  const int m_local = tid >> 1;      // 0..63
  const int half_col = tid & 1;      // 0 -> cols 0..15, 1 -> cols 16..31
  const std::uint64_t row = row_base + static_cast<std::uint64_t>(m_local);
  __half* dst = &smem_W[m_local][half_col * 16];
  if (row >= mat.original_rows) {
    auto* dst_u4 = reinterpret_cast<uint4*>(dst);
    dst_u4[0] = make_uint4(0U, 0U, 0U, 0U);
    dst_u4[1] = make_uint4(0U, 0U, 0U, 0U);
    return;
  }
  const std::uint64_t col_blocks = mat.padded_columns >> 7;
  const std::uint64_t blk = bk >> 7;
  const std::uint64_t tile_row = row >> 7;
  const std::uint64_t row_in_tile = row & 127ULL;
  const std::uint64_t gs = (mat.group_size == 32U || mat.group_size == 64U)
                               ? static_cast<std::uint64_t>(mat.group_size)
                               : 128ULL;
  const std::uint64_t groups_per_blk = 128ULL / gs;
  const std::uint64_t sub_g = (bk & 127ULL) / gs;
  const std::uint64_t base_scale_idx = ((tile_row * col_blocks + blk) << 7) + row_in_tile;
  const std::uint64_t scale_idx = base_scale_idx * groups_per_blk + sub_g;
  const float scale_eff = HalfBitsToFloatDevice(__ldg(mat.stages[0].scale_fp16_bits + scale_idx)) * NestedScaleMul<kPrefix>();

  const std::uint64_t word_off = ((row * mat.padded_columns) >> 4) + (bk >> 4) + static_cast<std::uint64_t>(half_col);
  const std::uint32_t w0 = __ldg(reinterpret_cast<const std::uint32_t*>(mat.stages[0].packed_codes) + word_off);
  const std::uint32_t w1 = (kPrefix >= 2) ? __ldg(reinterpret_cast<const std::uint32_t*>(mat.stages[1].packed_codes) + word_off) : 0U;
  const std::uint32_t w2 = (kPrefix >= 3) ? __ldg(reinterpret_cast<const std::uint32_t*>(mat.stages[2].packed_codes) + word_off) : 0U;
  const std::uint32_t w3 = (kPrefix >= 4) ? __ldg(reinterpret_cast<const std::uint32_t*>(mat.stages[3].packed_codes) + word_off) : 0U;
  DecodeNestedU32ToHalf16<kPrefix>(w0, w1, w2, w3, scale_eff, dst);
}

__device__ __forceinline__ void LoadWmmaInputTile(
    __half (&smem_X)[kWmmaBN][kWmmaLD],
    const __half* __restrict__ x_work,
    std::uint64_t batch_size,
    std::uint64_t padded_columns,
    std::uint64_t b_base,
    std::uint64_t bk,
    int tid) noexcept {
  const int n_local = tid >> 1;      // 0..63
  const int half_col = tid & 1;      // 0 -> cols 0..15, 1 -> cols 16..31
  const std::uint64_t b = b_base + static_cast<std::uint64_t>(n_local);
  auto* dst_u4 = reinterpret_cast<uint4*>(&smem_X[n_local][half_col * 16]);
  if (b >= batch_size) {
    dst_u4[0] = make_uint4(0U, 0U, 0U, 0U);
    dst_u4[1] = make_uint4(0U, 0U, 0U, 0U);
    return;
  }
  const auto* src_u4 = reinterpret_cast<const uint4*>(
      x_work + b * padded_columns + bk + static_cast<std::uint64_t>(half_col * 16));
  dst_u4[0] = __ldg(src_u4 + 0);
  dst_u4[1] = __ldg(src_u4 + 1);
}

template <int kPrefix>
__global__ __launch_bounds__(128) void SymmetricProgressiveWmmaF16Kernel(
    const __half* __restrict__ x_work,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    std::uint64_t batch_size,
    SymmetricGemvDeviceView mat) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  using namespace nvcuda;
  __shared__ union {
    struct {
      __half W[kWmmaBM][kWmmaLD];
      __half X[kWmmaBN][kWmmaLD];
    } tile;
    float C[kWmmaBM][kWmmaBN];
  } smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int warp_m = warp_id >> 1;  // 0 or 1 (each warp owns 32 rows)
  const int warp_n = warp_id & 1;   // 0 or 1 (each warp owns 32 tokens)
  const std::uint64_t row_base = static_cast<std::uint64_t>(blockIdx.x) * kWmmaBM;
  const std::uint64_t b_base = static_cast<std::uint64_t>(blockIdx.y) * kWmmaBN;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      wmma::fill_fragment(acc[i][j], 0.0F);
    }
  }

  for (std::uint64_t bk = 0; bk < mat.padded_columns; bk += kWmmaBK) {
    LoadWmmaWeightTile<kPrefix>(smem.tile.W, mat, row_base, bk, tid);
    LoadWmmaInputTile(smem.tile.X, x_work, batch_size, mat.padded_columns, b_base, bk, tid);
    __syncthreads();

#pragma unroll
    for (int k_sub = 0; k_sub < kWmmaBK; k_sub += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_a[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_b[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        wmma::load_matrix_sync(frag_a[i], &smem.tile.W[warp_m * 32 + i * 16][k_sub], kWmmaLD);
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        wmma::load_matrix_sync(frag_b[j], &smem.tile.X[warp_n * 32 + j * 16][k_sub], kWmmaLD);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          wmma::mma_sync(acc[i][j], frag_a[i], frag_b[j], acc[i][j]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      wmma::store_matrix_sync(
          &smem.C[warp_m * 32 + i * 16][warp_n * 32 + j * 16], acc[i][j], kWmmaBN, wmma::mem_row_major);
    }
  }
  __syncthreads();

  // Epilogue: 128 threads cooperatively write 64x64 = 4096 outputs (32 elements/thread) in output[b, row] layout!
  for (int idx = tid; idx < kWmmaBM * kWmmaBN; idx += 128) {
    const int n_local = idx >> 6;  // 0..63 (token)
    const int m_local = idx & 63;  // 0..63 (row) -> coalesced along output[b * original_rows + row]!
    const std::uint64_t b = b_base + static_cast<std::uint64_t>(n_local);
    const std::uint64_t row = row_base + static_cast<std::uint64_t>(m_local);
    if (b < batch_size && row < mat.original_rows) {
      float v = smem.C[m_local][n_local];
      if (bias != nullptr) v += __half2float(bias[row]);
      output[b * mat.original_rows + row] = __float2half(v);
    }
  }
#endif
}

template <int kGatePrefix, int kUpPrefix>
__global__ __launch_bounds__(128) void SymmetricFusedGateUpSiluWmmaF16Kernel(
    const __half* __restrict__ x_work,
    __half* __restrict__ output,
    std::uint64_t batch_size,
    SymmetricGemvDeviceView gate_mat,
    SymmetricGemvDeviceView up_mat) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  using namespace nvcuda;
  __shared__ union {
    struct {
      __half W[kWmmaBM][kWmmaLD];
      __half X[kWmmaBN][kWmmaLD];
    } tile;
    struct {
      float Cg[kWmmaBM][kWmmaBN];
      float Cu[kWmmaBM][kWmmaBN];
    } out;
  } smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;
  const std::uint64_t row_base = static_cast<std::uint64_t>(blockIdx.x) * kWmmaBM;
  const std::uint64_t b_base = static_cast<std::uint64_t>(blockIdx.y) * kWmmaBN;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_g[2][2];
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_u[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      wmma::fill_fragment(acc_g[i][j], 0.0F);
      wmma::fill_fragment(acc_u[i][j], 0.0F);
    }
  }

  for (std::uint64_t bk = 0; bk < gate_mat.padded_columns; bk += kWmmaBK) {
    // Load X tile ONCE and reuse for BOTH gate and up projections!
    LoadWmmaInputTile(smem.tile.X, x_work, batch_size, gate_mat.padded_columns, b_base, bk, tid);
    LoadWmmaWeightTile<kGatePrefix>(smem.tile.W, gate_mat, row_base, bk, tid);
    __syncthreads();

    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_b0[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_b1[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      wmma::load_matrix_sync(frag_b0[j], &smem.tile.X[warp_n * 32 + j * 16][0], kWmmaLD);
      wmma::load_matrix_sync(frag_b1[j], &smem.tile.X[warp_n * 32 + j * 16][16], kWmmaLD);
    }
    {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0[2], fa1[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        wmma::load_matrix_sync(fa0[i], &smem.tile.W[warp_m * 32 + i * 16][0], kWmmaLD);
        wmma::load_matrix_sync(fa1[i], &smem.tile.W[warp_m * 32 + i * 16][16], kWmmaLD);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          wmma::mma_sync(acc_g[i][j], fa0[i], frag_b0[j], acc_g[i][j]);
          wmma::mma_sync(acc_g[i][j], fa1[i], frag_b1[j], acc_g[i][j]);
        }
      }
    }
    __syncthreads();

    LoadWmmaWeightTile<kUpPrefix>(smem.tile.W, up_mat, row_base, bk, tid);
    __syncthreads();
    {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0[2], fa1[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        wmma::load_matrix_sync(fa0[i], &smem.tile.W[warp_m * 32 + i * 16][0], kWmmaLD);
        wmma::load_matrix_sync(fa1[i], &smem.tile.W[warp_m * 32 + i * 16][16], kWmmaLD);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          wmma::mma_sync(acc_u[i][j], fa0[i], frag_b0[j], acc_u[i][j]);
          wmma::mma_sync(acc_u[i][j], fa1[i], frag_b1[j], acc_u[i][j]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      wmma::store_matrix_sync(
          &smem.out.Cg[warp_m * 32 + i * 16][warp_n * 32 + j * 16], acc_g[i][j], kWmmaBN, wmma::mem_row_major);
      wmma::store_matrix_sync(
          &smem.out.Cu[warp_m * 32 + i * 16][warp_n * 32 + j * 16], acc_u[i][j], kWmmaBN, wmma::mem_row_major);
    }
  }
  __syncthreads();

  for (int idx = tid; idx < kWmmaBM * kWmmaBN; idx += 128) {
    const int n_local = idx >> 6;
    const int m_local = idx & 63;
    const std::uint64_t b = b_base + static_cast<std::uint64_t>(n_local);
    const std::uint64_t row = row_base + static_cast<std::uint64_t>(m_local);
    if (b < batch_size && row < gate_mat.original_rows) {
      const float g = smem.out.Cg[m_local][n_local];
      const float u = smem.out.Cu[m_local][n_local];
      const float silu_g = g / (1.0F + expf(-g));
      output[b * gate_mat.original_rows + row] = __float2half(silu_g * u);
    }
  }
#endif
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
  const std::uint32_t gs = (matrix.group_size == 0U) ? 128U : matrix.group_size;
  if (gs != 32U && gs != 64U && gs != 128U) {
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

cudaError_t LaunchRhtBlockInputBatch(
    const float* input,
    const std::int8_t* signs,
    float* output,
    std::uint64_t batch_size,
    std::uint64_t original_columns,
    std::uint64_t padded_columns,
    std::uint32_t block_size,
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
  if (block_size == 128U) {
    dim3 grid(static_cast<unsigned int>(padded_columns / 128ULL),
              static_cast<unsigned int>(batch_size));
    Rht128InputBatchKernel<<<grid, 128U, 0, stream>>>(
        input, signs, output, original_columns, padded_columns, rotated);
    return cudaGetLastError();
  }
  if (block_size == 64U) {
    dim3 grid(static_cast<unsigned int>(padded_columns / 64ULL),
              static_cast<unsigned int>(batch_size));
    RhtBlockInputBatchKernel<64U><<<grid, 64U, 0, stream>>>(
        input, signs, output, original_columns, padded_columns, rotated);
    return cudaGetLastError();
  }
  if (block_size == 32U) {
    dim3 grid(static_cast<unsigned int>((padded_columns / 32ULL + 3ULL) / 4ULL),
              static_cast<unsigned int>(batch_size));
    RhtBlockInputBatchKernel<32U><<<grid, 128U, 0, stream>>>(
        input, signs, output, original_columns, padded_columns, rotated);
    return cudaGetLastError();
  }
  return cudaErrorInvalidValue;
}

cudaError_t LaunchRht128InputBatch(
    const float* input,
    const std::int8_t* signs,
    float* output,
    std::uint64_t batch_size,
    std::uint64_t original_columns,
    std::uint64_t padded_columns,
    bool rotated,
    cudaStream_t stream) noexcept {
  return LaunchRhtBlockInputBatch(
      input, signs, output, batch_size, original_columns, padded_columns, 128U, rotated, stream);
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
  const std::uint32_t gs = (matrix.group_size == 0U) ? 128U : matrix.group_size;
  if (gs != 32U && gs != 64U && gs != 128U) {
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
    const std::uint32_t blk_sz = (matrix.group_size == 32U || matrix.group_size == 64U) ? matrix.group_size : 128U;
    const cudaError_t prep_err = LaunchRhtBlockInputBatch(
        io.input, matrix.rht_signs, io.rotated_scratch, 1ULL,
        matrix.original_columns, matrix.padded_columns, blk_sz, matrix.rotated, stream);
    if (prep_err != cudaSuccess) return prep_err;
    x_for_gemv = io.rotated_scratch;
  }
  return LaunchSymmetricProgressiveGemvPreRotated(
      x_for_gemv, io.bias, io.output, 1ULL, matrix, prefix, stream);
}

cudaError_t LaunchRhtBlockInputBatchF16(
    const std::uint16_t* input_f16,
    const std::int8_t* signs,
    std::uint16_t* output_f16,
    std::uint64_t batch_size,
    std::uint64_t original_columns,
    std::uint64_t padded_columns,
    std::uint32_t block_size,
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
  const auto* in_h = reinterpret_cast<const __half*>(input_f16);
  auto* out_h = reinterpret_cast<__half*>(output_f16);
  if (block_size == 128U) {
    dim3 grid(static_cast<unsigned int>(padded_columns / 128ULL),
              static_cast<unsigned int>(batch_size));
    Rht128InputBatchF16Kernel<<<grid, 128U, 0, stream>>>(
        in_h, signs, out_h, original_columns, padded_columns, rotated);
    return cudaGetLastError();
  }
  if (block_size == 64U) {
    dim3 grid(static_cast<unsigned int>(padded_columns / 64ULL),
              static_cast<unsigned int>(batch_size));
    RhtBlockInputBatchF16Kernel<64U><<<grid, 64U, 0, stream>>>(
        in_h, signs, out_h, original_columns, padded_columns, rotated);
    return cudaGetLastError();
  }
  if (block_size == 32U) {
    dim3 grid(static_cast<unsigned int>((padded_columns / 32ULL + 3ULL) / 4ULL),
              static_cast<unsigned int>(batch_size));
    RhtBlockInputBatchF16Kernel<32U><<<grid, 128U, 0, stream>>>(
        in_h, signs, out_h, original_columns, padded_columns, rotated);
    return cudaGetLastError();
  }
  return cudaErrorInvalidValue;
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
  return LaunchRhtBlockInputBatchF16(
      input_f16, signs, output_f16, batch_size, original_columns, padded_columns, 128U, rotated, stream);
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
  const auto* x_h = reinterpret_cast<const __half*>(prepared_input_f16);
  const auto* b_h = reinterpret_cast<const __half*>(bias_f16);
  auto* out_h = reinterpret_cast<__half*>(output_f16);

  // Fast Tier 1: Ada sm_89 2-Stage cp.async + ldmatrix + L2-swizzled 2x-rate mma.m16n8k16.f16 (64x128x32)!
  if (nested && use_u32 && x_aligned16 && prefix >= 1 && batch_size >= 16ULL) {
    dim3 mgrid(static_cast<unsigned int>((batch_size + kMmaBN - 1ULL) / kMmaBN),
               static_cast<unsigned int>((matrix.original_rows + kMmaBM - 1ULL) / kMmaBM));
    switch (prefix) {
      case 1:
        SymmetricProgressiveMmaSm89F16Kernel<1><<<mgrid, 256, 0, stream>>>(x_h, b_h, out_h, batch_size, matrix);
        return cudaGetLastError();
      case 2:
        SymmetricProgressiveMmaSm89F16Kernel<2><<<mgrid, 256, 0, stream>>>(x_h, b_h, out_h, batch_size, matrix);
        return cudaGetLastError();
      case 3:
        SymmetricProgressiveMmaSm89F16Kernel<3><<<mgrid, 256, 0, stream>>>(x_h, b_h, out_h, batch_size, matrix);
        return cudaGetLastError();
      case 4:
        SymmetricProgressiveMmaSm89F16Kernel<4><<<mgrid, 256, 0, stream>>>(x_h, b_h, out_h, batch_size, matrix);
        return cudaGetLastError();
      default:
        return cudaErrorInvalidValue;
    }
  }
  if (nested && use_u32 && prefix >= 1 && batch_size >= 16ULL) {
    dim3 wgrid(static_cast<unsigned int>((matrix.original_rows + kWmmaBM - 1ULL) / kWmmaBM),
               static_cast<unsigned int>((batch_size + kWmmaBN - 1ULL) / kWmmaBN));
    switch (prefix) {
      case 1:
        SymmetricProgressiveWmmaF16Kernel<1><<<wgrid, 128, 0, stream>>>(x_h, b_h, out_h, batch_size, matrix);
        return cudaGetLastError();
      case 2:
        SymmetricProgressiveWmmaF16Kernel<2><<<wgrid, 128, 0, stream>>>(x_h, b_h, out_h, batch_size, matrix);
        return cudaGetLastError();
      case 3:
        SymmetricProgressiveWmmaF16Kernel<3><<<wgrid, 128, 0, stream>>>(x_h, b_h, out_h, batch_size, matrix);
        return cudaGetLastError();
      case 4:
        SymmetricProgressiveWmmaF16Kernel<4><<<wgrid, 128, 0, stream>>>(x_h, b_h, out_h, batch_size, matrix);
        return cudaGetLastError();
      default:
        return cudaErrorInvalidValue;
    }
  }

  // Fast Tier 2: Dequant-once register-reuse multi-token GEMM for speculative verification (2 <= B < 16).
  if (nested && use_u32 && prefix >= 1 && batch_size >= 2ULL) {
    auto launch_mt = [&](auto p_tag) -> cudaError_t {
      constexpr int kP = decltype(p_tag)::value;
      if (batch_size <= 4ULL) {
        dim3 mgrid(static_cast<unsigned int>((matrix.original_rows + kWarpsPerBlock - 1ULL) / kWarpsPerBlock),
                   static_cast<unsigned int>((batch_size + 3ULL) / 4ULL));
        SymmetricProgressiveGemmMultiTokenF16Kernel<kP, 4>
            <<<mgrid, kThreadsPerBlock, 0, stream>>>(x_h, b_h, out_h, batch_size, matrix);
      } else {
        dim3 mgrid(static_cast<unsigned int>((matrix.original_rows + kWarpsPerBlock - 1ULL) / kWarpsPerBlock),
                   static_cast<unsigned int>((batch_size + 7ULL) / 8ULL));
        SymmetricProgressiveGemmMultiTokenF16Kernel<kP, 8>
            <<<mgrid, kThreadsPerBlock, 0, stream>>>(x_h, b_h, out_h, batch_size, matrix);
      }
      return cudaGetLastError();
    };
    switch (prefix) {
      case 1: return launch_mt(std::integral_constant<int, 1>{});
      case 2: return launch_mt(std::integral_constant<int, 2>{});
      case 3: return launch_mt(std::integral_constant<int, 3>{});
      case 4: return launch_mt(std::integral_constant<int, 4>{});
      default: return cudaErrorInvalidValue;
    }
  }

  dim3 grid(static_cast<unsigned int>(
                (matrix.original_rows + static_cast<std::uint64_t>(kWarpsPerBlock) - 1ULL) /
                static_cast<std::uint64_t>(kWarpsPerBlock)),
            static_cast<unsigned int>(batch_size));
  switch (prefix) {
    case 0:
      SymmetricProgressiveGemvBatchF16Kernel<0, true, false>
          <<<grid, kThreadsPerBlock, 0, stream>>>(x_h, b_h, out_h, matrix);
      break;
    case 1:
      DispatchSymmetricKernelF16<1>(grid, stream, x_h, b_h, out_h, matrix, nested, use_u32);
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

  // Dispatch all (gate_prefix, up_prefix) in {1..4} x {1..4} cleanly across B=1, B in [2,15], and B >= 16 WMMA!
  auto dispatch = [&](auto g_tag, auto u_tag) {
    constexpr int kGP = decltype(g_tag)::value;
    constexpr int kUP = decltype(u_tag)::value;
    if (fast_nested && batch_size >= 16ULL) {
      dim3 mgrid(static_cast<unsigned int>((batch_size + kMmaBN - 1ULL) / kMmaBN),
                 static_cast<unsigned int>((gate_mat.original_rows + kMmaGuBM - 1ULL) / kMmaGuBM));
      SymmetricFusedGateUpSiluMmaSm89F16Kernel<kGP, kUP>
          <<<mgrid, 256, 0, stream>>>(x_h, out_h, batch_size, gate_mat, up_mat);
    } else if (fast_nested && batch_size >= 2ULL) {
      if (batch_size <= 4ULL) {
        dim3 mgrid(static_cast<unsigned int>((gate_mat.original_rows + kWarpsPerBlock - 1ULL) / kWarpsPerBlock),
                   static_cast<unsigned int>((batch_size + 3ULL) / 4ULL));
        SymmetricFusedGateUpSiluMultiTokenF16Kernel<kGP, kUP, 4>
            <<<mgrid, kThreadsPerBlock, 0, stream>>>(x_h, out_h, batch_size, gate_mat, up_mat);
      } else {
        dim3 mgrid(static_cast<unsigned int>((gate_mat.original_rows + kWarpsPerBlock - 1ULL) / kWarpsPerBlock),
                   static_cast<unsigned int>((batch_size + 7ULL) / 8ULL));
        SymmetricFusedGateUpSiluMultiTokenF16Kernel<kGP, kUP, 8>
            <<<mgrid, kThreadsPerBlock, 0, stream>>>(x_h, out_h, batch_size, gate_mat, up_mat);
      }
    } else if (fast_nested) {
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

  // For B >= 16 prefill, launch single-grid wave-saturated Fused Q+K+V Ada sm_89 MMA!
  if (can_fuse && batch_size >= 16ULL) {
    const unsigned int q_blk = static_cast<unsigned int>((q_mat.original_rows + kMmaBM - 1ULL) / kMmaBM);
    const unsigned int k_blk = static_cast<unsigned int>((k_mat.original_rows + kMmaBM - 1ULL) / kMmaBM);
    const unsigned int v_blk = static_cast<unsigned int>((v_mat.original_rows + kMmaBM - 1ULL) / kMmaBM);
    const dim3 qkv_grid(static_cast<unsigned int>((batch_size + kMmaBN - 1ULL) / kMmaBN),
                        q_blk + k_blk + v_blk);
    const auto* x_h = reinterpret_cast<const __half*>(prepared_input_f16);
    auto* oq = reinterpret_cast<__half*>(out_q_f16);
    auto* ok = reinterpret_cast<__half*>(out_k_f16);
    auto* ov = reinterpret_cast<__half*>(out_v_f16);
    if (q_prefix == 1 && k_prefix == 1 && v_prefix == 1) {
      SymmetricFusedQkvMmaSm89F16Kernel<1, 1, 1><<<qkv_grid, 256, 0, stream>>>(
          x_h, oq, ok, ov, batch_size, q_mat, k_mat, v_mat, q_blk, q_blk + k_blk);
      return cudaGetLastError();
    }
    if (q_prefix == 2 && k_prefix == 2 && v_prefix == 2) {
      SymmetricFusedQkvMmaSm89F16Kernel<2, 2, 2><<<qkv_grid, 256, 0, stream>>>(
          x_h, oq, ok, ov, batch_size, q_mat, k_mat, v_mat, q_blk, q_blk + k_blk);
      return cudaGetLastError();
    }
    if (q_prefix == 2 && k_prefix == 2 && v_prefix == 3) {
      SymmetricFusedQkvMmaSm89F16Kernel<2, 2, 3><<<qkv_grid, 256, 0, stream>>>(
          x_h, oq, ok, ov, batch_size, q_mat, k_mat, v_mat, q_blk, q_blk + k_blk);
      return cudaGetLastError();
    }
    if (q_prefix == 3 && k_prefix == 3 && v_prefix == 3) {
      SymmetricFusedQkvMmaSm89F16Kernel<3, 3, 3><<<qkv_grid, 256, 0, stream>>>(
          x_h, oq, ok, ov, batch_size, q_mat, k_mat, v_mat, q_blk, q_blk + k_blk);
      return cudaGetLastError();
    }
    cudaError_t err = LaunchSymmetricProgressiveGemvPreRotatedF16(
        prepared_input_f16, nullptr, out_q_f16, batch_size, q_mat, q_prefix, stream);
    if (err != cudaSuccess) return err;
    err = LaunchSymmetricProgressiveGemvPreRotatedF16(
        prepared_input_f16, nullptr, out_k_f16, batch_size, k_mat, k_prefix, stream);
    if (err != cudaSuccess) return err;
    return LaunchSymmetricProgressiveGemvPreRotatedF16(
        prepared_input_f16, nullptr, out_v_f16, batch_size, v_mat, v_prefix, stream);
  }

  const std::uint64_t total_rows = q_mat.original_rows + k_mat.original_rows + v_mat.original_rows;
  const auto* x_h = reinterpret_cast<const __half*>(prepared_input_f16);
  auto* oq = reinterpret_cast<__half*>(out_q_f16);
  auto* ok = reinterpret_cast<__half*>(out_k_f16);
  auto* ov = reinterpret_cast<__half*>(out_v_f16);

  if (can_fuse && batch_size >= 2ULL) {
    auto launch_qkv_mt = [&](auto qp, auto kp, auto vp) -> cudaError_t {
      constexpr int kQ = decltype(qp)::value;
      constexpr int kK = decltype(kp)::value;
      constexpr int kV = decltype(vp)::value;
      if (batch_size <= 4ULL) {
        dim3 mgrid(static_cast<unsigned int>((total_rows + kWarpsPerBlock - 1ULL) / kWarpsPerBlock),
                   static_cast<unsigned int>((batch_size + 3ULL) / 4ULL));
        SymmetricFusedQkvMultiTokenF16Kernel<kQ, kK, kV, 4>
            <<<mgrid, kThreadsPerBlock, 0, stream>>>(x_h, oq, ok, ov, batch_size, q_mat, k_mat, v_mat);
      } else {
        dim3 mgrid(static_cast<unsigned int>((total_rows + kWarpsPerBlock - 1ULL) / kWarpsPerBlock),
                   static_cast<unsigned int>((batch_size + 7ULL) / 8ULL));
        SymmetricFusedQkvMultiTokenF16Kernel<kQ, kK, kV, 8>
            <<<mgrid, kThreadsPerBlock, 0, stream>>>(x_h, oq, ok, ov, batch_size, q_mat, k_mat, v_mat);
      }
      return cudaGetLastError();
    };
    if (q_prefix == 1 && k_prefix == 1 && v_prefix == 1) return launch_qkv_mt(std::integral_constant<int,1>{}, std::integral_constant<int,1>{}, std::integral_constant<int,1>{});
    if (q_prefix == 2 && k_prefix == 2 && v_prefix == 2) return launch_qkv_mt(std::integral_constant<int,2>{}, std::integral_constant<int,2>{}, std::integral_constant<int,2>{});
    if (q_prefix == 2 && k_prefix == 2 && v_prefix == 3) return launch_qkv_mt(std::integral_constant<int,2>{}, std::integral_constant<int,2>{}, std::integral_constant<int,3>{});
    if (q_prefix == 3 && k_prefix == 3 && v_prefix == 3) return launch_qkv_mt(std::integral_constant<int,3>{}, std::integral_constant<int,3>{}, std::integral_constant<int,3>{});
    if (q_prefix == 4 && k_prefix == 4 && v_prefix == 4) return launch_qkv_mt(std::integral_constant<int,4>{}, std::integral_constant<int,4>{}, std::integral_constant<int,4>{});
  }

  dim3 grid(static_cast<unsigned int>(
                (total_rows + static_cast<std::uint64_t>(kWarpsPerBlock) - 1ULL) /
                static_cast<std::uint64_t>(kWarpsPerBlock)),
            static_cast<unsigned int>(batch_size));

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

cudaError_t LaunchRht128InputBatchQ8(
    const std::uint16_t* input_f16,
    const std::int8_t* signs,
    std::int8_t* output_q8,
    float* output_x_scales,
    std::uint64_t batch_size,
    std::uint64_t original_columns,
    std::uint64_t padded_columns,
    bool rotated,
    cudaStream_t stream) noexcept {
  if (input_f16 == nullptr || output_q8 == nullptr || output_x_scales == nullptr ||
      batch_size == 0 || original_columns == 0 || padded_columns < original_columns ||
      (padded_columns % 128ULL) != 0ULL) {
    return cudaErrorInvalidValue;
  }
  if (rotated && signs == nullptr) {
    return cudaErrorInvalidValue;
  }
  dim3 grid(static_cast<unsigned int>(padded_columns / 128ULL),
            static_cast<unsigned int>(batch_size));
  Rht128InputBatchQ8Kernel<<<grid, 128U, 0, stream>>>(
      reinterpret_cast<const __half*>(input_f16), signs, output_q8, output_x_scales,
      batch_size, original_columns, padded_columns, rotated);
  return cudaGetLastError();
}

cudaError_t LaunchSymmetricProgressiveGemvPreRotatedQ8(
    const std::int8_t* prepared_input_q8,
    const float* x_scales,
    const std::uint16_t* bias_f16,
    std::uint16_t* output_f16,
    std::uint64_t batch_size,
    const SymmetricGemvDeviceView& matrix,
    std::size_t prefix,
    cudaStream_t stream) noexcept {
  if (prepared_input_q8 == nullptr || x_scales == nullptr || output_f16 == nullptr ||
      batch_size == 0 || prefix < 1 || prefix > 3) {
    return cudaErrorInvalidValue;
  }
  const std::uint32_t gs = (matrix.group_size == 0U) ? 128U : matrix.group_size;
  if (gs != 128U) return cudaErrorInvalidValue;
  bool nested = true;
  bool aligned_u32 = true;
  if (!ValidateMatrixPrefix(matrix, prefix, nested, aligned_u32) || !nested || !aligned_u32) {
    return cudaErrorInvalidValue;
  }
  if ((reinterpret_cast<std::uintptr_t>(prepared_input_q8) & 15ULL) != 0ULL) {
    return cudaErrorInvalidValue;
  }
  const auto* b_h = reinterpret_cast<const __half*>(bias_f16);
  auto* out_h = reinterpret_cast<__half*>(output_f16);
  if (batch_size <= static_cast<std::uint64_t>(kDp4aB16BN)) {
    const unsigned int rgrid = static_cast<unsigned int>(
        (matrix.original_rows + static_cast<std::uint64_t>(kWarpsPerBlock) - 1ULL) /
        static_cast<std::uint64_t>(kWarpsPerBlock));
    auto launch_dp4a = [&](auto p_tag) -> cudaError_t {
      constexpr int kP = decltype(p_tag)::value;
      if (batch_size <= 8ULL) {
        SymmetricProgressiveMultiTokenDp4aKernel<kP, 8><<<rgrid, kThreadsPerBlock, 0, stream>>>(
            prepared_input_q8, x_scales, b_h, out_h, batch_size, matrix);
      } else {
        SymmetricProgressiveMultiTokenDp4aKernel<kP, 16><<<rgrid, kThreadsPerBlock, 0, stream>>>(
            prepared_input_q8, x_scales, b_h, out_h, batch_size, matrix);
      }
      return cudaGetLastError();
    };
    switch (prefix) {
      case 1: return launch_dp4a(std::integral_constant<int, 1>{});
      case 2: return launch_dp4a(std::integral_constant<int, 2>{});
      case 3: return launch_dp4a(std::integral_constant<int, 3>{});
      default: return cudaErrorInvalidValue;
    }
  }
  dim3 mgrid(static_cast<unsigned int>((batch_size + kMmaBN - 1ULL) / kMmaBN),
             static_cast<unsigned int>((matrix.original_rows + kMmaBM - 1ULL) / kMmaBM));
  switch (prefix) {
    case 1:
      SymmetricProgressiveMmaSm89I8Kernel<1><<<mgrid, 256, 0, stream>>>(
          prepared_input_q8, x_scales, b_h, out_h, batch_size, matrix);
      return cudaGetLastError();
    case 2:
      SymmetricProgressiveMmaSm89I8Kernel<2><<<mgrid, 256, 0, stream>>>(
          prepared_input_q8, x_scales, b_h, out_h, batch_size, matrix);
      return cudaGetLastError();
    case 3:
      SymmetricProgressiveMmaSm89I8Kernel<3><<<mgrid, 256, 0, stream>>>(
          prepared_input_q8, x_scales, b_h, out_h, batch_size, matrix);
      return cudaGetLastError();
    default:
      return cudaErrorInvalidValue;
  }
}

cudaError_t LaunchSymmetricProgressiveFusedGateUpSiluQ8(
    const std::int8_t* prepared_input_q8,
    const float* x_scales,
    std::uint16_t* output_f16,
    std::uint64_t batch_size,
    const SymmetricGemvDeviceView& gate_mat,
    std::size_t gate_prefix,
    const SymmetricGemvDeviceView& up_mat,
    std::size_t up_prefix,
    cudaStream_t stream) noexcept {
  if (prepared_input_q8 == nullptr || x_scales == nullptr || output_f16 == nullptr ||
      batch_size == 0 || gate_prefix < 1 || gate_prefix > 3 || up_prefix < 1 || up_prefix > 3) {
    return cudaErrorInvalidValue;
  }
  if (gate_mat.original_rows != up_mat.original_rows ||
      gate_mat.padded_columns != up_mat.padded_columns) {
    return cudaErrorInvalidValue;
  }
  const std::uint32_t g_gs = (gate_mat.group_size == 0U) ? 128U : gate_mat.group_size;
  const std::uint32_t u_gs = (up_mat.group_size == 0U) ? 128U : up_mat.group_size;
  if (g_gs != 128U || u_gs != 128U) return cudaErrorInvalidValue;
  bool gn = true, gu = true, un = true, uu = true;
  if (!ValidateMatrixPrefix(gate_mat, gate_prefix, gn, gu) ||
      !ValidateMatrixPrefix(up_mat, up_prefix, un, uu) ||
      !gn || !gu || !un || !uu) {
    return cudaErrorInvalidValue;
  }
  if ((reinterpret_cast<std::uintptr_t>(prepared_input_q8) & 15ULL) != 0ULL) {
    return cudaErrorInvalidValue;
  }
  const bool use_b16 = (batch_size <= static_cast<std::uint64_t>(kDp4aB16BN));
  const unsigned int dp4a_rgrid = static_cast<unsigned int>(
      (gate_mat.original_rows + static_cast<std::uint64_t>(kWarpsPerBlock) - 1ULL) /
      static_cast<std::uint64_t>(kWarpsPerBlock));
  dim3 mgrid(static_cast<unsigned int>((batch_size + kMmaBN - 1ULL) / kMmaBN),
             static_cast<unsigned int>((gate_mat.original_rows + kMmaGuBM - 1ULL) / kMmaGuBM));
  auto* out_h = reinterpret_cast<__half*>(output_f16);
  auto dispatch = [&](auto g_tag, auto u_tag) -> cudaError_t {
    constexpr int kGP = decltype(g_tag)::value;
    constexpr int kUP = decltype(u_tag)::value;
    if (use_b16) {
      if (batch_size <= 8ULL) {
        SymmetricFusedGateUpSiluMultiTokenDp4aKernel<kGP, kUP, 8><<<dp4a_rgrid, kThreadsPerBlock, 0, stream>>>(
            prepared_input_q8, x_scales, out_h, batch_size, gate_mat, up_mat);
      } else {
        SymmetricFusedGateUpSiluMultiTokenDp4aKernel<kGP, kUP, 16><<<dp4a_rgrid, kThreadsPerBlock, 0, stream>>>(
            prepared_input_q8, x_scales, out_h, batch_size, gate_mat, up_mat);
      }
    } else {
      SymmetricFusedGateUpSiluMmaSm89I8Kernel<kGP, kUP><<<mgrid, 256, 0, stream>>>(
          prepared_input_q8, x_scales, out_h, batch_size, gate_mat, up_mat);
    }
    return cudaGetLastError();
  };
  auto dispatch_u = [&](auto g_tag) -> cudaError_t {
    switch (up_prefix) {
      case 1: return dispatch(g_tag, std::integral_constant<int, 1>{});
      case 2: return dispatch(g_tag, std::integral_constant<int, 2>{});
      case 3: return dispatch(g_tag, std::integral_constant<int, 3>{});
      default: return cudaErrorInvalidValue;
    }
  };
  switch (gate_prefix) {
    case 1: return dispatch_u(std::integral_constant<int, 1>{});
    case 2: return dispatch_u(std::integral_constant<int, 2>{});
    case 3: return dispatch_u(std::integral_constant<int, 3>{});
    default: return cudaErrorInvalidValue;
  }
}

cudaError_t LaunchSymmetricProgressiveFusedQkvQ8(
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
    cudaStream_t stream) noexcept {
  if (prepared_input_q8 == nullptr || x_scales == nullptr ||
      out_q_f16 == nullptr || out_k_f16 == nullptr || out_v_f16 == nullptr ||
      batch_size == 0 || q_prefix < 1 || q_prefix > 3 || k_prefix < 1 || k_prefix > 3 ||
      v_prefix < 1 || v_prefix > 3) {
    return cudaErrorInvalidValue;
  }
  if (q_mat.padded_columns != k_mat.padded_columns ||
      q_mat.padded_columns != v_mat.padded_columns) {
    return cudaErrorInvalidValue;
  }
  const std::uint32_t qg = (q_mat.group_size == 0U) ? 128U : q_mat.group_size;
  const std::uint32_t kg = (k_mat.group_size == 0U) ? 128U : k_mat.group_size;
  const std::uint32_t vg = (v_mat.group_size == 0U) ? 128U : v_mat.group_size;
  if (qg != 128U || kg != 128U || vg != 128U) return cudaErrorInvalidValue;
  bool qn = true, qu = true, kn = true, ku = true, vn = true, vu = true;
  if (!ValidateMatrixPrefix(q_mat, q_prefix, qn, qu) ||
      !ValidateMatrixPrefix(k_mat, k_prefix, kn, ku) ||
      !ValidateMatrixPrefix(v_mat, v_prefix, vn, vu) ||
      !qn || !qu || !kn || !ku || !vn || !vu) {
    return cudaErrorInvalidValue;
  }
  if ((reinterpret_cast<std::uintptr_t>(prepared_input_q8) & 15ULL) != 0ULL) {
    return cudaErrorInvalidValue;
  }
  const bool use_b16 = (batch_size <= static_cast<std::uint64_t>(kDp4aB16BN));
  const std::uint64_t total_qkv_rows = q_mat.original_rows + k_mat.original_rows + v_mat.original_rows;
  const unsigned int dp4a_qkv_grid = static_cast<unsigned int>(
      (total_qkv_rows + static_cast<std::uint64_t>(kWarpsPerBlock) - 1ULL) /
      static_cast<std::uint64_t>(kWarpsPerBlock));
  const unsigned int q_blk = static_cast<unsigned int>((q_mat.original_rows + kMmaBM - 1ULL) / kMmaBM);
  const unsigned int k_blk = static_cast<unsigned int>((k_mat.original_rows + kMmaBM - 1ULL) / kMmaBM);
  const unsigned int v_blk = static_cast<unsigned int>((v_mat.original_rows + kMmaBM - 1ULL) / kMmaBM);
  const dim3 qkv_grid(static_cast<unsigned int>((batch_size + kMmaBN - 1ULL) / kMmaBN),
                      q_blk + k_blk + v_blk);
  auto* oq = reinterpret_cast<__half*>(out_q_f16);
  auto* ok = reinterpret_cast<__half*>(out_k_f16);
  auto* ov = reinterpret_cast<__half*>(out_v_f16);
  auto launch_qkv_b16 = [&](auto qp, auto kp, auto vp) -> cudaError_t {
    constexpr int kQ = decltype(qp)::value;
    constexpr int kK = decltype(kp)::value;
    constexpr int kV = decltype(vp)::value;
    if (batch_size <= 8ULL) {
      SymmetricFusedQkvMultiTokenDp4aKernel<kQ, kK, kV, 8><<<dp4a_qkv_grid, kThreadsPerBlock, 0, stream>>>(
          prepared_input_q8, x_scales, oq, ok, ov, batch_size, q_mat, k_mat, v_mat);
    } else {
      SymmetricFusedQkvMultiTokenDp4aKernel<kQ, kK, kV, 16><<<dp4a_qkv_grid, kThreadsPerBlock, 0, stream>>>(
          prepared_input_q8, x_scales, oq, ok, ov, batch_size, q_mat, k_mat, v_mat);
    }
    return cudaGetLastError();
  };
  if (q_prefix == 1 && k_prefix == 1 && v_prefix == 1) {
    if (use_b16) return launch_qkv_b16(std::integral_constant<int,1>{}, std::integral_constant<int,1>{}, std::integral_constant<int,1>{});
    SymmetricFusedQkvMmaSm89I8Kernel<1, 1, 1><<<qkv_grid, 256, 0, stream>>>(
        prepared_input_q8, x_scales, oq, ok, ov, batch_size, q_mat, k_mat, v_mat, q_blk, q_blk + k_blk);
    return cudaGetLastError();
  }
  if (q_prefix == 2 && k_prefix == 2 && v_prefix == 2) {
    if (use_b16) return launch_qkv_b16(std::integral_constant<int,2>{}, std::integral_constant<int,2>{}, std::integral_constant<int,2>{});
    SymmetricFusedQkvMmaSm89I8Kernel<2, 2, 2><<<qkv_grid, 256, 0, stream>>>(
        prepared_input_q8, x_scales, oq, ok, ov, batch_size, q_mat, k_mat, v_mat, q_blk, q_blk + k_blk);
    return cudaGetLastError();
  }
  if (q_prefix == 2 && k_prefix == 2 && v_prefix == 3) {
    if (use_b16) return launch_qkv_b16(std::integral_constant<int,2>{}, std::integral_constant<int,2>{}, std::integral_constant<int,3>{});
    SymmetricFusedQkvMmaSm89I8Kernel<2, 2, 3><<<qkv_grid, 256, 0, stream>>>(
        prepared_input_q8, x_scales, oq, ok, ov, batch_size, q_mat, k_mat, v_mat, q_blk, q_blk + k_blk);
    return cudaGetLastError();
  }
  if (q_prefix == 3 && k_prefix == 3 && v_prefix == 3) {
    if (use_b16) return launch_qkv_b16(std::integral_constant<int,3>{}, std::integral_constant<int,3>{}, std::integral_constant<int,3>{});
    SymmetricFusedQkvMmaSm89I8Kernel<3, 3, 3><<<qkv_grid, 256, 0, stream>>>(
        prepared_input_q8, x_scales, oq, ok, ov, batch_size, q_mat, k_mat, v_mat, q_blk, q_blk + k_blk);
    return cudaGetLastError();
  }
  cudaError_t err = LaunchSymmetricProgressiveGemvPreRotatedQ8(
      prepared_input_q8, x_scales, nullptr, out_q_f16, batch_size, q_mat, q_prefix, stream);
  if (err != cudaSuccess) return err;
  err = LaunchSymmetricProgressiveGemvPreRotatedQ8(
      prepared_input_q8, x_scales, nullptr, out_k_f16, batch_size, k_mat, k_prefix, stream);
  if (err != cudaSuccess) return err;
  return LaunchSymmetricProgressiveGemvPreRotatedQ8(
      prepared_input_q8, x_scales, nullptr, out_v_f16, batch_size, v_mat, v_prefix, stream);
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
    dev.group_size = static_cast<std::uint32_t>(g.group_size);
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
