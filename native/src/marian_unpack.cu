#include <cuda_runtime.h>
#include <cstdint>

namespace {
// One selected 256 x 512 band. Each thread writes one contiguous FP32 value.
__global__ void unpack(const std::uint8_t* codes, const float* scales, float* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int u = (codes[i / 4] >> (2 * (i % 4))) & 3;
    const float digit = static_cast<float>(u < 2 ? u : u - 4);
    output[i] = __fmul_rn(__fmul_rn(scales[i], digit), 0.25f);
}
}

extern "C" int harpq_marian_unpack(const std::uint8_t* codes, const float* scales,
                                   float* output, cudaStream_t stream) {
    if (!codes || !scales || !output) return int(cudaErrorInvalidValue);
    unpack<<<512, 256, 0, stream>>>(codes, scales, output);
    return int(cudaGetLastError());
}
