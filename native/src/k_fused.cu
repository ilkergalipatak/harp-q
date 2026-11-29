// HQKA0001 single-vector projection from separate verified planes in current-stream order.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
using Byte = unsigned char;

__device__ int digit(const Byte* plane, int qbyte, int nibble) {
    return (plane[qbyte / 2] >> (2 * (qbyte % 2) + nibble)) & 3;
}

__device__ float half_at(const Byte* ptr) {
    return __half2float(__ushort_as_half(unsigned(ptr[0]) | (unsigned(ptr[1]) << 8)));
}

template<bool Six, int Depth>
__global__ void project(const Byte* base, const Byte* middle, const Byte* tail,
                        const float* x, float* y, int cols) {
    constexpr int width = Six ? 82 : 80;
    const int row = blockIdx.x, lane = threadIdx.x % 32;
    float sum = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const int block = row * (cols / 256) + c / 256, j = c % 256;
        const Byte* b = base + size_t(block) * width;
        float weight;
        if constexpr (!Six) {
            const int group = j / 32, qbyte = j / 64 * 32 + lane, nib = (group % 2) * 4;
            const int a = b[4 + group % 4], m = b[8 + group % 4], h = b[12 + group % 4];
            const int scale = group < 4 ? a & 63 : (h & 15) | ((a >> 6) << 4);
            const int minv = group < 4 ? m & 63 : (h >> 4) | ((m >> 6) << 4);
            const int lo = Depth == 2 ? digit(middle + size_t(block) * 64, qbyte, nib) : 2;
            const int q = 4 * digit(b + 16, qbyte, nib) + lo;
            // Match the reference's separately rounded FP32 affine dequantization.
            weight = __fsub_rn(__fmul_rn(half_at(b) * scale, float(q)), half_at(b + 2) * minv);
        } else {
            const int half = j / 128, group = (j % 128) / 32;
            const int qbyte = half * 64 + (group % 2) * 32 + lane, nib = (group / 2) * 4;
            int low = 8; // base alone: midpoint of the missing low nibble
            if constexpr (Depth >= 2) {
                const int lo = Depth == 3 ? digit(tail + size_t(block) * 64, qbyte, nib) : 2;
                low = 4 * digit(middle + size_t(block) * 64, qbyte, nib) + lo;
            }
            const int high = (b[half * 32 + lane] >> (2 * group)) & 3;
            const int scale = int(b[64 + j / 16]);
            weight = (half_at(b + 80) * (scale < 128 ? scale : scale - 256)) * (16 * high + low - 32);
        }
        sum = fmaf(x[c], weight, sum);
    }
    __shared__ float sums[4];
    for (int d = 16; d; d /= 2) sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (lane == 0) sums[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        sum = lane < 4 ? sums[lane] : 0.f;
        for (int d = 16; d; d /= 2) sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (lane == 0) y[row] = sum;
    }
}
}  // namespace

extern "C" int hq_k_project(int bits, int depth, int rows, int cols, const Byte* base,
                            const Byte* middle, const Byte* tail, const float* x, float* y,
                            cudaStream_t stream) {
    if ((bits != 4 && bits != 6) || depth < 1 || depth > (bits == 4 ? 2 : 3) ||
        rows <= 0 || rows > 65536 || rows % 128 || cols <= 0 || cols > 65536 || cols % 256 ||
        !base || !x || !y || bool(middle) != (depth >= 2) || bool(tail) != (depth == 3))
        return int(cudaErrorInvalidValue);
    if (bits == 4 && depth == 1) project<false,1><<<rows,128,0,stream>>>(base,middle,tail,x,y,cols);
    else if (bits == 4) project<false,2><<<rows,128,0,stream>>>(base,middle,tail,x,y,cols);
    else if (depth == 1) project<true,1><<<rows,128,0,stream>>>(base,middle,tail,x,y,cols);
    else if (depth == 2) project<true,2><<<rows,128,0,stream>>>(base,middle,tail,x,y,cols);
    else project<true,3><<<rows,128,0,stream>>>(base,middle,tail,x,y,cols);
    return int(cudaGetLastError());
}
