#pragma once
#include "harpq/progressive_gemv.hpp"

namespace harpq::native_runtime::detail {
// Internal packet consumer. Per-row extents in io describe one tile slice;
// strides are in floats. Session preflight validates the containing allocations' views.
constexpr unsigned kMaxPrefillRows = 8;
cudaError_t LaunchPacketRows(const ProgressiveGemvIoDeviceView& io,
    const ProgressiveGemvDeviceView& matrix, std::size_t prefix, unsigned tokens,
    std::uint64_t input_stride, std::uint64_t bias_stride, cudaStream_t stream,
    bool single_stage_packet = false) noexcept;
}
