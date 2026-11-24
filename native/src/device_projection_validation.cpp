#include "device_projection_validation.hpp"
#include <cuda.h>
#include <limits>
#include <stdexcept>

namespace harpq::native_runtime::detail {
namespace {
struct Range { std::uintptr_t first, end; };
Range FloatRange(const float* pointer, std::uint64_t count) {
  const auto first = reinterpret_cast<std::uintptr_t>(pointer);
  if (!pointer || !count || first % alignof(float) ||
      count > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float) ||
      count > (std::numeric_limits<std::uintptr_t>::max() - first) / sizeof(float)) {
    throw std::invalid_argument("invalid projection address range");
  }
  return {first, first + static_cast<std::uintptr_t>(count) * sizeof(float)};
}
bool Overlap(Range a, Range b) { return a.first < b.end && b.first < a.end; }
void RequireDeviceMemory(const void* p, int device, CUcontext current) {
  cudaPointerAttributes a{};
  const auto error = cudaPointerGetAttributes(&a, p);
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
  if (a.type != cudaMemoryTypeDevice || a.device != device)
    throw std::invalid_argument("projection requires session-device memory");
  CUcontext owner{};
  if (cuPointerGetAttribute(&owner, CU_POINTER_ATTRIBUTE_CONTEXT, reinterpret_cast<CUdeviceptr>(p)) != CUDA_SUCCESS ||
      owner != current) throw std::invalid_argument("foreign projection allocation context");
}
}
void ValidateProjectionView(const ProgressiveGemvIoDeviceView& io, std::uint64_t rows,
    std::uint64_t columns, std::size_t prefix, std::size_t stages, int device, cudaStream_t stream) {
  if (!rows || !columns || !prefix || prefix > kMaximumStageCount || prefix > stages ||
      io.input_count != columns || io.output_count != rows || io.bias_count != (io.bias ? rows : 0))
    throw std::invalid_argument("invalid projection shape, bias or prefix");
  const auto out = FloatRange(io.output, rows);
  if (Overlap(out, FloatRange(io.input, columns)) || (io.bias && Overlap(out, FloatRange(io.bias, rows))))
    throw std::invalid_argument("projection output overlaps a read view");
  CUcontext current{}, owner{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current)
    throw std::runtime_error("no active CUDA context for projection");
  CUdevice active_device{};
  if (cuCtxGetDevice(&active_device) != CUDA_SUCCESS)
    throw std::runtime_error("cannot query active projection device");
  if (active_device != device) throw std::invalid_argument("foreign projection device");
  CUcontext primary{};
  if (cuDevicePrimaryCtxRetain(&primary, active_device) != CUDA_SUCCESS)
    throw std::runtime_error("cannot query primary projection context");
  if (cuDevicePrimaryCtxRelease(active_device) != CUDA_SUCCESS)
    throw std::runtime_error("cannot release primary context reference");
  if (current != primary) throw std::invalid_argument("custom projection context unsupported");
  if (stream && (cuStreamGetCtx(stream, &owner) != CUDA_SUCCESS || owner != current))
    throw std::invalid_argument("foreign projection stream context");
  CUstreamCaptureStatus capture{};
  const auto status = cuStreamIsCapturing(stream, &capture);
  if (status == CUDA_ERROR_STREAM_CAPTURE_IMPLICIT || (status == CUDA_SUCCESS && capture != CU_STREAM_CAPTURE_STATUS_NONE))
    throw std::invalid_argument("projection cannot run under CUDA graph capture");
  if (status != CUDA_SUCCESS) throw std::runtime_error("cannot query CUDA stream capture status");
  RequireDeviceMemory(io.input, device, current);
  if (io.bias) RequireDeviceMemory(io.bias, device, current);
  RequireDeviceMemory(io.output, device, current);
}
}
