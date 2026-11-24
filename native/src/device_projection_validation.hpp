#pragma once
#include "harpq/device_projection.hpp"

namespace harpq::native_runtime::detail {
void ValidateProjectionView(const ProgressiveGemvIoDeviceView& io, std::uint64_t rows,
    std::uint64_t columns, std::size_t prefix, std::size_t stages, int device, cudaStream_t stream);
}
