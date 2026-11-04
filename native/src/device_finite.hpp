#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace harpq::native_runtime::detail {
// Private asynchronous check: reset flag, then set it to 1 if either view has
// NaN/Inf. No allocation, host payload copy or synchronization. Caller provides
// same-device live contiguous FP32 views, a distinct aligned uint32 device flag,
// and producer dependencies on stream; keep them alive until completion.
// Null views are allowed only with zero count. On error discard the flag.
[[nodiscard]] cudaError_t LaunchFiniteCheck(const float* input, std::size_t input_count,
    const float* bias, std::size_t bias_count, std::uint32_t* flag, cudaStream_t stream) noexcept;
}  // namespace harpq::native_runtime::detail
