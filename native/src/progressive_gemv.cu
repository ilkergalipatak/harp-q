#include "harpq/progressive_gemv.hpp"
#include "prefill_packet.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace harpq::native_runtime {
namespace {

constexpr unsigned int kThreadsPerBlock = 256;
constexpr unsigned int kMaximumBlocks = 65535;

static_assert(kThreadsPerBlock % 32 == 0,
              "progressive GEMV reduction requires whole warps");
static_assert(kMaximumStageCount == 4,
              "the fused kernel is specialized for four progressive stages");
static_assert(std::is_trivially_copyable_v<ProgressiveGemvDeviceView>,
              "the device view must be safe to pass as a kernel argument");

[[noreturn]] void ThrowCudaError(cudaError_t status, const char* operation) {
  std::ostringstream message;
  message << operation << " failed: " << cudaGetErrorName(status) << " ("
          << cudaGetErrorString(status) << ')';
  throw std::runtime_error(message.str());
}

void CheckCuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    ThrowCudaError(status, operation);
  }
}

std::size_t CheckedMultiply(std::size_t left,
                            std::size_t right,
                            const char* label) {
  if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
    throw std::overflow_error(std::string(label) + " size overflows size_t");
  }
  return left * right;
}

std::size_t CeilDiv(std::size_t numerator, std::size_t denominator) {
  return numerator / denominator + (numerator % denominator != 0 ? 1U : 0U);
}

struct ValidatedGeometry {
  std::size_t original_rows;
  std::size_t original_columns;
  std::size_t padded_rows;
  std::size_t padded_columns;
  std::size_t tile_rows;
  std::size_t tile_columns;
  std::size_t group_size;
  std::size_t tile_grid_rows;
  std::size_t tile_grid_columns;
  std::size_t groups_per_tile;
  std::size_t expected_code_bytes;
  std::size_t expected_scale_count;
};

ValidatedGeometry ValidateHostMatrix(const ProgressiveMatrix& matrix,
                                     std::size_t prefix) {
  const MatrixGeometry& geometry = matrix.geometry;
  if (geometry.original_rows == 0 || geometry.original_columns == 0 ||
      geometry.padded_rows == 0 || geometry.padded_columns == 0 ||
      geometry.tile_rows == 0 || geometry.tile_columns == 0 ||
      geometry.group_size == 0) {
    throw std::invalid_argument("matrix geometry dimensions must be positive");
  }
  if (geometry.tile_columns % geometry.group_size != 0) {
    throw std::invalid_argument("tile width must be divisible by group size");
  }

  const std::size_t expected_padded_rows =
      CheckedMultiply(CeilDiv(geometry.original_rows, geometry.tile_rows),
                      geometry.tile_rows, "padded rows");
  const std::size_t expected_padded_columns =
      CheckedMultiply(CeilDiv(geometry.original_columns, geometry.tile_columns),
                      geometry.tile_columns, "padded columns");
  if (geometry.padded_rows != expected_padded_rows ||
      geometry.padded_columns != expected_padded_columns) {
    throw std::invalid_argument(
        "padded matrix shape disagrees with tile geometry");
  }
  if (matrix.stages.empty() || matrix.stages.size() > kMaximumStageCount) {
    throw std::invalid_argument(
        "a progressive matrix must contain between one and four stages");
  }
  if (prefix > matrix.stages.size()) {
    throw std::invalid_argument("prefix exceeds the available stage count");
  }

  ValidatedGeometry result{
      geometry.original_rows,
      geometry.original_columns,
      geometry.padded_rows,
      geometry.padded_columns,
      geometry.tile_rows,
      geometry.tile_columns,
      geometry.group_size,
      geometry.padded_rows / geometry.tile_rows,
      geometry.padded_columns / geometry.tile_columns,
      geometry.tile_columns / geometry.group_size,
      0,
      0,
  };
  const std::size_t padded_elements =
      CheckedMultiply(result.padded_rows, result.padded_columns,
                      "padded matrix");
  result.expected_code_bytes =
      padded_elements / 4 + (padded_elements % 4 != 0 ? 1U : 0U);
  result.expected_scale_count =
      CheckedMultiply(result.tile_grid_rows, result.tile_grid_columns,
                      "scale grid");
  result.expected_scale_count =
      CheckedMultiply(result.expected_scale_count, result.tile_rows,
                      "scale rows");
  result.expected_scale_count =
      CheckedMultiply(result.expected_scale_count, result.groups_per_tile,
                      "scale groups");

  const ScaleShape expected_shape = {
      result.tile_grid_rows,
      result.tile_grid_columns,
      result.tile_rows,
      result.groups_per_tile,
  };
  for (std::size_t stage_index = 0; stage_index < matrix.stages.size();
       ++stage_index) {
    const DecodedStage& stage = matrix.stages[stage_index];
    if (stage.stage_index != stage_index) {
      throw std::invalid_argument(
          "stages must form a zero-based contiguous prefix");
    }
    if (stage.packed_codes.size() != result.expected_code_bytes) {
      throw std::invalid_argument(
          "stage packed-code byte count disagrees with geometry");
    }
    if (stage.scale_shape != expected_shape ||
        stage.scales.size() != result.expected_scale_count) {
      throw std::invalid_argument(
          "stage scale shape disagrees with geometry");
    }
    for (float scale : stage.scales) {
      if (!std::isfinite(scale) || scale < 0.0F) {
        throw std::invalid_argument(
            "stage scales must be finite and non-negative");
      }
      const __half encoded = __float2half_rn(scale);
      const float decoded = __half2float(encoded);
      if (!std::isfinite(decoded)) {
        throw std::invalid_argument(
            "stage scale is outside the finite FP16 range");
      }
      if (decoded != scale) {
        throw std::invalid_argument(
            "stage scale is not exactly representable as FP16");
      }
    }
  }
  return result;
}

void ValidateFinite(const std::vector<float>& values, const char* label) {
  for (float value : values) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument(std::string(label) +
                                  " must contain only finite values");
    }
  }
}

template <typename T>
class DeviceBuffer final {
 public:
  DeviceBuffer() = default;

  explicit DeviceBuffer(std::size_t count) : count_(count) {
    if (count_ != 0) {
      CheckCuda(cudaMalloc(reinterpret_cast<void**>(&data_),
                           CheckedMultiply(count_, sizeof(T),
                                           "device allocation")),
                "cudaMalloc");
    }
  }

  ~DeviceBuffer() {
    if (data_ != nullptr) {
      static_cast<void>(cudaFree(data_));
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        count_(std::exchange(other.count_, 0)) {}

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      if (data_ != nullptr) {
        static_cast<void>(cudaFree(data_));
      }
      data_ = std::exchange(other.data_, nullptr);
      count_ = std::exchange(other.count_, 0);
    }
    return *this;
  }

  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] const T* get() const noexcept { return data_; }

 private:
  T* data_ = nullptr;
  std::size_t count_ = 0;
};

class CudaStream final {
 public:
  CudaStream() {
    CheckCuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
              "cudaStreamCreateWithFlags");
  }

  ~CudaStream() {
    if (stream_ != nullptr) {
      // On exceptional exits, finish queued operations before host staging
      // vectors and device buffers are destroyed.
      static_cast<void>(cudaStreamSynchronize(stream_));
      static_cast<void>(cudaStreamDestroy(stream_));
    }
  }

  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;

  [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
};

bool CheckedMultiplyU64(std::uint64_t left,
                        std::uint64_t right,
                        std::uint64_t* result) noexcept {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    return false;
  }
  *result = left * right;
  return true;
}

bool ValidateDeviceView(const ProgressiveGemvIoDeviceView& io,
                        const ProgressiveGemvDeviceView& matrix,
                        std::size_t prefix) noexcept {
  const ProgressiveGemvGeometry& geometry = matrix.geometry;
  if (geometry.original_rows == 0 || geometry.original_columns == 0 ||
      geometry.padded_rows == 0 || geometry.padded_columns == 0 ||
      geometry.tile_rows == 0 || geometry.tile_columns == 0 ||
      geometry.group_size == 0 ||
      geometry.tile_columns % geometry.group_size != 0 ||
      matrix.stage_count == 0 || matrix.stage_count > kMaximumStageCount ||
      prefix > matrix.stage_count || io.input == nullptr ||
      io.input_count != geometry.original_columns || io.output == nullptr ||
      io.output_count != geometry.original_rows ||
      ((io.bias == nullptr) != (io.bias_count == 0)) ||
      (io.bias != nullptr && io.bias_count != geometry.original_rows)) {
    return false;
  }

  const std::uint64_t grid_rows =
      geometry.original_rows / geometry.tile_rows +
      (geometry.original_rows % geometry.tile_rows != 0 ? 1U : 0U);
  const std::uint64_t grid_columns =
      geometry.original_columns / geometry.tile_columns +
      (geometry.original_columns % geometry.tile_columns != 0 ? 1U : 0U);
  std::uint64_t expected_padded_rows = 0;
  std::uint64_t expected_padded_columns = 0;
  std::uint64_t padded_elements = 0;
  std::uint64_t scale_grid = 0;
  if (!CheckedMultiplyU64(grid_rows, geometry.tile_rows,
                          &expected_padded_rows) ||
      !CheckedMultiplyU64(grid_columns, geometry.tile_columns,
                          &expected_padded_columns) ||
      expected_padded_rows != geometry.padded_rows ||
      expected_padded_columns != geometry.padded_columns ||
      !CheckedMultiplyU64(geometry.padded_rows, geometry.padded_columns,
                          &padded_elements) ||
      !CheckedMultiplyU64(grid_rows, grid_columns, &scale_grid) ||
      !CheckedMultiplyU64(scale_grid, geometry.tile_rows, &scale_grid) ||
      !CheckedMultiplyU64(scale_grid,
                          geometry.tile_columns / geometry.group_size,
                          &scale_grid)) {
    return false;
  }
  const std::uint64_t expected_code_bytes =
      padded_elements / 4 + (padded_elements % 4 != 0 ? 1U : 0U);
  const std::uint64_t expected_scale_count = scale_grid;
  for (std::size_t stage_index = 0; stage_index < prefix; ++stage_index) {
    if (matrix.stages[stage_index].packed_codes == nullptr ||
        matrix.stages[stage_index].packed_code_bytes != expected_code_bytes ||
        matrix.stages[stage_index].scale_fp16_bits == nullptr ||
        matrix.stages[stage_index].scale_count != expected_scale_count) {
      return false;
    }
  }
  return true;
}

__device__ __forceinline__ float WarpSum(float value) {
  constexpr unsigned int kFullWarpMask = 0xffffffffU;
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_down_sync(kFullWarpMask, value, offset);
  }
  return value;
}

__device__ __forceinline__ float BlockSum(float value) {
  __shared__ float warp_sums[kThreadsPerBlock / 32];
  const unsigned int lane = threadIdx.x & 31U;
  const unsigned int warp = threadIdx.x >> 5U;
  value = WarpSum(value);
  if (lane == 0) {
    warp_sums[warp] = value;
  }
  __syncthreads();
  if (warp == 0) {
    value = lane < (blockDim.x + 31U) / 32U ? warp_sums[lane] : 0.0F;
    value = WarpSum(value);
  }
  return value;
}

__global__ void ProgressiveGemvKernel(const float* input,
                                      ProgressiveGemvDeviceView matrix,
                                      std::uint64_t prefix,
                                      const float* bias,
                                      float* output, std::uint64_t input_stride,
                                      std::uint64_t bias_stride) {
  const ProgressiveGemvGeometry geometry = matrix.geometry;
  input += blockIdx.y * input_stride;
  if (bias != nullptr) bias += blockIdx.y * bias_stride;
  output += blockIdx.y * geometry.original_rows;
  const std::uint64_t tile_grid_columns =
      geometry.padded_columns / geometry.tile_columns;
  const std::uint64_t groups_per_tile =
      geometry.tile_columns / geometry.group_size;

  for (std::uint64_t row = blockIdx.x; row < geometry.original_rows;) {
    float thread_sum = 0.0F;
    for (std::uint64_t column = threadIdx.x;
         column < geometry.original_columns;) {
      const std::uint64_t padded_index = row * geometry.padded_columns + column;
      const std::uint64_t tile_row = row / geometry.tile_rows;
      const std::uint64_t row_in_tile = row % geometry.tile_rows;
      const std::uint64_t tile_column = column / geometry.tile_columns;
      const std::uint64_t group_in_tile =
          (column % geometry.tile_columns) / geometry.group_size;
      const std::uint64_t scale_index =
          (((tile_row * tile_grid_columns + tile_column) * geometry.tile_rows +
            row_in_tile) *
               groups_per_tile +
           group_in_tile);

      float progressive_weight = 0.0F;
#pragma unroll
      for (std::uint64_t stage_index = 0; stage_index < kMaximumStageCount;
           ++stage_index) {
        if (stage_index < prefix) {
          const std::uint8_t encoded = static_cast<std::uint8_t>(
              (matrix.stages[stage_index].packed_codes[padded_index / 4] >>
               (2 * (padded_index % 4))) &
              0x03U);
          const int code = encoded >= 2U ? static_cast<int>(encoded) - 4
                                         : static_cast<int>(encoded);
          const __half scale = __ushort_as_half(
              matrix.stages[stage_index].scale_fp16_bits[scale_index]);
          progressive_weight = fmaf(static_cast<float>(code),
                                    __half2float(scale), progressive_weight);
        }
      }
      thread_sum = fmaf(input[column], progressive_weight, thread_sum);
      if (geometry.original_columns - column <= blockDim.x) {
        break;
      }
      column += blockDim.x;
    }

    const float sum = BlockSum(thread_sum);
    if (threadIdx.x == 0) {
      output[row] = sum + (bias == nullptr ? 0.0F : bias[row]);
    }
    // Blocks may cover more than one row when original_rows exceeds the grid
    // limit. Do not reuse reduction shared memory until every warp is done.
    __syncthreads();
    if (geometry.original_rows - row <= gridDim.x) {
      break;
    }
    row += gridDim.x;
  }
}

#ifdef HARPQ_CANONICAL_PACKET
// Exactly one 128-row tile band, group size 128, no edge padding. Only
// packet-local indices are narrowed; token strides belong to the full matrix.
__global__ void CanonicalPacketKernel(const float* input, const std::uint8_t* codes,
                                      const std::uint16_t* scales, unsigned columns,
                                      const float* bias, float* output,
                                      std::uint64_t input_stride, std::uint64_t bias_stride) {
  const unsigned row = blockIdx.x;
  input += blockIdx.y * input_stride;
  codes += row * (columns / 4);
  const unsigned shift = 2 * (threadIdx.x % 4);
  float sum = 0.0F;
  for (unsigned col = threadIdx.x; col < columns; col += kThreadsPerBlock) {
    const int bits = (codes[col / 4] >> shift) & 3;
    const float scale = __half2float(__ushort_as_half(scales[(col & ~127U) + row]));
    const float w = fmaf(static_cast<float>(bits >= 2 ? bits - 4 : bits), scale, 0.0F);
    sum = fmaf(input[col], w, sum);
  }
  sum = BlockSum(sum);
  if (threadIdx.x == 0)
    output[blockIdx.y * 128 + row] = sum + (bias ? bias[blockIdx.y * bias_stride + row] : 0.0F);
}
#endif

#ifdef HARPQ_WIDE_RESIDENT_W4
#ifdef HARPQ_RESIDENT_LANE_TABLE
#define HARPQ_SELECTED_W4_KERNEL TableResidentW4Kernel
#else
#define HARPQ_SELECTED_W4_KERNEL WideResidentW4Kernel
#endif
__global__ void HARPQ_SELECTED_W4_KERNEL(const float4* input, unsigned columns,
                                     const std::uint8_t* c0, const std::uint8_t* c1,
                                     const std::uint16_t* s0, const std::uint16_t* s1,
                                     const float* bias, float* output) {
  static_assert(kThreadsPerBlock == 256);
  constexpr unsigned kRowThreads = 64;
  const unsigned t = threadIdx.x % kRowThreads, local_row = threadIdx.x / kRowThreads;
  const unsigned row = blockIdx.x * 4 + local_row, words = columns / 4;
  const unsigned scale_base = (row >> 7) * columns + (row & 127);
  float sums[4]{};
  for (unsigned word = t; word < words; word += kRowThreads) {
    const unsigned a = c0[row * words + word], b = c1[row * words + word];
    const unsigned si = scale_base + (word >> 5) * 128;
    const float scale0 = __half2float(__ushort_as_half(s0[si]));
    const float scale1 = __half2float(__ushort_as_half(s1[si]));
    const float4 x = input[word];
    const float activation[4] = {x.x,x.y,x.z,x.w};
#ifdef HARPQ_RESIDENT_LANE_TABLE
    // Each full warp covers exactly one row's 128-column scale group.
    // Lanes 0..15 evaluate the sixteen signed int2 pairs in the original FMA order.
    const int qa_lane = static_cast<int>((t & 3U) ^ 2U) - 2;
    const int qb_lane = static_cast<int>(((t >> 2) & 3U) ^ 2U) - 2;
    const float entry = fmaf(static_cast<float>(qb_lane),scale1,fmaf(static_cast<float>(qa_lane),scale0,0.0F));
#endif
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
#ifdef HARPQ_RESIDENT_LANE_TABLE
      const unsigned pair = ((a >> (2*j)) & 3U) | (((b >> (2*j)) & 3U) << 2);
      const float weight = __shfl_sync(0xffffffffU,entry,static_cast<int>(pair));
#else
      const int qa = static_cast<int>(((a >> (2*j)) & 3U) ^ 2U) - 2;
      const int qb = static_cast<int>(((b >> (2*j)) & 3U) ^ 2U) - 2;
      const float weight = fmaf(static_cast<float>(qb),scale1,fmaf(static_cast<float>(qa),scale0,0.0F));
#endif
      sums[j] = fmaf(activation[j],weight,sums[j]);
    }
  }
  // Eight physical lanes hold one generic 32-thread warp. Preserve its
  // 16,8,4 reductions before combining register pairs at offsets 2 and 1.
#pragma unroll
  for (int off = 4; off; off >>= 1) {
#pragma unroll
    for (int j = 0; j < 4; ++j) sums[j] += __shfl_down_sync(0xffffffffU,sums[j],off,8);
  }
  __shared__ float warps[4][8];
  if ((t & 7) == 0) warps[local_row][t >> 3] = (sums[0]+sums[2])+(sums[1]+sums[3]);
  __syncthreads();
  if (t < 32) {
    const float sum = WarpSum(t < 8 ? warps[local_row][t] : 0.0F);
    if (!t) output[row] = sum + (bias ? bias[row] : 0.0F);
  }
}
#endif

std::uint16_t EncodeFp16(float value) {
  const __half_raw encoded = __float2half_rn(value);
  return encoded.x;
}

}  // namespace

cudaError_t LaunchProgressiveGemv(const ProgressiveGemvIoDeviceView& io,
                                  const ProgressiveGemvDeviceView& matrix,
                                  std::size_t prefix,
                                  cudaStream_t stream) noexcept {
  return detail::LaunchPacketRows(io, matrix, prefix, 1, io.input_count, io.bias_count, stream);
}

cudaError_t detail::LaunchPacketRows(const ProgressiveGemvIoDeviceView& io,
    const ProgressiveGemvDeviceView& matrix, std::size_t prefix, unsigned tokens,
    std::uint64_t input_stride, std::uint64_t bias_stride, cudaStream_t stream,
    bool single_stage_packet) noexcept {
  if (!ValidateDeviceView(io, matrix, prefix) || !tokens || tokens > kMaxPrefillRows ||
      input_stride < io.input_count || bias_stride < io.bias_count) {
    return cudaErrorInvalidValue;
  }
  // A stale thread-local CUDA error must not be reported as this kernel's
  // launch result. Surface it without enqueueing new work, then use the
  // standard clearing launch check below.
  const cudaError_t prior_error = cudaGetLastError();
  if (prior_error != cudaSuccess) {
    return prior_error;
  }
#ifdef HARPQ_CANONICAL_PACKET
  const auto& g = matrix.geometry;
  if (single_stage_packet && prefix == 1 && matrix.stage_count == 1 &&
      g.original_rows == 128 && g.tile_rows == 128 && g.tile_columns == 128 && g.group_size == 128 &&
      (g.original_columns == 4096 || g.original_columns == 6656 || g.original_columns == 7680)) {
    CanonicalPacketKernel<<<dim3(128,tokens), kThreadsPerBlock, 0, stream>>>(
        io.input, matrix.stages[0].packed_codes, matrix.stages[0].scale_fp16_bits,
        static_cast<unsigned>(g.original_columns), io.bias, io.output, input_stride, bias_stride);
    return cudaGetLastError();
  }
#else
  (void)single_stage_packet;
#endif
#ifdef HARPQ_WIDE_RESIDENT_W4
  const auto& w = matrix.geometry;
  if (!single_stage_packet && prefix == 2 && tokens == 1 && w.tile_rows == 128 &&
      w.tile_columns == 128 && w.group_size == 128 &&
      ((w.original_rows == 4096 && (w.original_columns == 4096 || w.original_columns == 14336)) ||
       (w.original_rows == 14336 && w.original_columns == 4096)) &&
      reinterpret_cast<std::uintptr_t>(io.input) % alignof(float4) == 0) {
    HARPQ_SELECTED_W4_KERNEL<<<static_cast<unsigned>(w.original_rows/4),kThreadsPerBlock,0,stream>>>(
        reinterpret_cast<const float4*>(io.input),static_cast<unsigned>(w.original_columns),
        matrix.stages[0].packed_codes,matrix.stages[1].packed_codes,
        matrix.stages[0].scale_fp16_bits,matrix.stages[1].scale_fp16_bits,io.bias,io.output);
    return cudaGetLastError();
  }
#endif
  const unsigned int blocks = static_cast<unsigned int>(
      std::min<std::uint64_t>(matrix.geometry.original_rows, kMaximumBlocks));
  ProgressiveGemvKernel<<<dim3(blocks,tokens), kThreadsPerBlock, 0, stream>>>(
      io.input, matrix, static_cast<std::uint64_t>(prefix), io.bias, io.output, input_stride, bias_stride);
  return cudaGetLastError();
}

std::vector<float> ProgressiveGemvCuda(const std::vector<float>& input,
                                       const ProgressiveMatrix& matrix,
                                       std::size_t prefix,
                                       const std::vector<float>& bias) {
  const ValidatedGeometry geometry = ValidateHostMatrix(matrix, prefix);
  if (input.size() != geometry.original_columns) {
    throw std::invalid_argument(
        "batch-one input element count disagrees with matrix geometry");
  }
  if (!bias.empty() && bias.size() != geometry.original_rows) {
    throw std::invalid_argument(
        "bias element count disagrees with output features");
  }
  ValidateFinite(input, "input");
  ValidateFinite(bias, "bias");

  DeviceBuffer<float> device_input(input.size());
  DeviceBuffer<float> device_output(geometry.original_rows);
  DeviceBuffer<float> device_bias(bias.size());
  std::array<DeviceBuffer<std::uint8_t>, kMaximumStageCount> device_codes;
  std::array<DeviceBuffer<std::uint16_t>, kMaximumStageCount> device_scales;
  std::array<std::vector<std::uint16_t>, kMaximumStageCount> encoded_scales;
  // Declared after every resource used by queued work, so its synchronizing
  // destructor runs first during stack unwinding.
  CudaStream stream;

  CheckCuda(cudaMemcpyAsync(device_input.get(), input.data(),
                            CheckedMultiply(input.size(), sizeof(float),
                                            "input copy"),
                            cudaMemcpyHostToDevice, stream.get()),
            "cudaMemcpyAsync(input H2D)");
  if (!bias.empty()) {
    CheckCuda(cudaMemcpyAsync(device_bias.get(), bias.data(),
                              CheckedMultiply(bias.size(), sizeof(float),
                                              "bias copy"),
                              cudaMemcpyHostToDevice, stream.get()),
              "cudaMemcpyAsync(bias H2D)");
  }

  ProgressiveGemvDeviceView device_view{};
  device_view.geometry = {
      geometry.original_rows,
      geometry.original_columns,
      geometry.padded_rows,
      geometry.padded_columns,
      geometry.tile_rows,
      geometry.tile_columns,
      geometry.group_size,
  };
  device_view.stage_count = matrix.stages.size();

  for (std::size_t stage_index = 0; stage_index < prefix; ++stage_index) {
    const DecodedStage& stage = matrix.stages[stage_index];
    encoded_scales[stage_index].reserve(stage.scales.size());
    for (float scale : stage.scales) {
      encoded_scales[stage_index].push_back(EncodeFp16(scale));
    }
    device_codes[stage_index] =
        DeviceBuffer<std::uint8_t>(stage.packed_codes.size());
    device_scales[stage_index] =
        DeviceBuffer<std::uint16_t>(encoded_scales[stage_index].size());
    CheckCuda(cudaMemcpyAsync(device_codes[stage_index].get(),
                              stage.packed_codes.data(),
                              stage.packed_codes.size(), cudaMemcpyHostToDevice,
                              stream.get()),
              "cudaMemcpyAsync(stage codes H2D)");
    CheckCuda(cudaMemcpyAsync(
                  device_scales[stage_index].get(),
                  encoded_scales[stage_index].data(),
                  CheckedMultiply(encoded_scales[stage_index].size(),
                                  sizeof(std::uint16_t), "stage scale copy"),
                  cudaMemcpyHostToDevice, stream.get()),
              "cudaMemcpyAsync(stage scales H2D)");
    device_view.stages[stage_index] = {
        device_codes[stage_index].get(),
        static_cast<std::uint64_t>(stage.packed_codes.size()),
        device_scales[stage_index].get(),
        static_cast<std::uint64_t>(encoded_scales[stage_index].size())};
  }

  const ProgressiveGemvIoDeviceView io{
      device_input.get(),
      static_cast<std::uint64_t>(input.size()),
      bias.empty() ? nullptr : device_bias.get(),
      static_cast<std::uint64_t>(bias.size()),
      device_output.get(),
      static_cast<std::uint64_t>(geometry.original_rows),
  };
  CheckCuda(LaunchProgressiveGemv(io, device_view, prefix, stream.get()),
            "ProgressiveGemvKernel launch");

  std::vector<float> output(geometry.original_rows);
  CheckCuda(cudaMemcpyAsync(output.data(), device_output.get(),
                            CheckedMultiply(output.size(), sizeof(float),
                                            "output copy"),
                            cudaMemcpyDeviceToHost, stream.get()),
            "cudaMemcpyAsync(output D2H)");
  CheckCuda(cudaStreamSynchronize(stream.get()),
            "ProgressiveGemvKernel execution");
  return output;
}

}  // namespace harpq::native_runtime
