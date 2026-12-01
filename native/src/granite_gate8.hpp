#pragma once

namespace gn {
// The eight terms are in descending router-rank order, not expert-ID order.
// Preserve FP32 rounding at each 4, 2, 1 stride of the reference reduction.
#ifdef __CUDACC__
__host__ __device__
#endif
inline float gate8_denominator(const float (&v)[8]) {
    return ((v[0] + v[4]) + (v[2] + v[6]))
         + ((v[1] + v[5]) + (v[3] + v[7]));
}
}  // namespace gn
