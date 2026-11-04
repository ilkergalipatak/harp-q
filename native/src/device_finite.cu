#include "device_finite.hpp"
#include <algorithm>
#include <limits>

namespace harpq::native_runtime::detail {
namespace {
__global__ void CheckFinite(const float* input, std::size_t input_count,
                            const float* bias, std::size_t bias_count, std::uint32_t* flag) {
  const auto first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  bool invalid = false;
  for (auto i = first; i < input_count; i += stride) { invalid = invalid || !isfinite(input[i]); }
  for (auto i = first; i < bias_count; i += stride) { invalid = invalid || !isfinite(bias[i]); }
  if (invalid) { atomicExch(flag, 1U); }
}
}
cudaError_t LaunchFiniteCheck(const float* input, std::size_t input_count,
    const float* bias, std::size_t bias_count, std::uint32_t* flag, cudaStream_t stream) noexcept {
  constexpr auto max_count = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(float);
  if (!flag || (input_count && !input) || (bias_count && !bias) ||
      input_count > max_count || bias_count > max_count) { return cudaErrorInvalidValue; }
  const auto prior = cudaGetLastError();
  if (prior != cudaSuccess) { return prior; }
  const auto reset = cudaMemsetAsync(flag, 0, sizeof(*flag), stream);
  if (reset != cudaSuccess) { return reset; }
  const auto count = std::max(input_count, bias_count);
  if (!count) { return cudaSuccess; }
  constexpr unsigned threads = 256;
  const auto blocks = static_cast<unsigned>(std::min<std::size_t>((count + threads - 1) / threads, 1024));
  CheckFinite<<<blocks, threads, 0, stream>>>(input, input_count, bias, bias_count, flag);
  return cudaGetLastError();
}
}  // namespace harpq::native_runtime::detail
