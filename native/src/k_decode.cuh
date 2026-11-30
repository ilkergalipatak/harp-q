// Decode the sealed k_fused.cu layout; leave that binary's source and digest reproducible.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace hq_k {
using Byte = unsigned char;
__device__ __forceinline__ int digit(const Byte* plane, int qbyte, int nibble) {
    return (plane[qbyte / 2] >> (2 * (qbyte % 2) + nibble)) & 3;
}

__device__ __forceinline__ float half_at(const Byte* ptr) {
    return __half2float(__ushort_as_half(unsigned(ptr[0]) | (unsigned(ptr[1]) << 8)));
}

template<bool Six, int Depth>
__device__ __forceinline__ float weight_at(const Byte* base, const Byte* middle, const Byte* tail, int block, int j) {
    constexpr int width = Six ? 82 : 80;
    const int lane = j % 32;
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
    return weight;
}
}  // namespace hq_k
