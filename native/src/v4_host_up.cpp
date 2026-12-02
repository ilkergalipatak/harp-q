// Experiment only: compute selected, authenticated HQV40001 W2 up parents in RAM.
// No fallback/selection logic, weight expansion, child reads or CUDA dependency.
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {
float scale(const std::uint8_t* p) {
    const unsigned h = unsigned(p[0]) | unsigned(p[1]) << 8;
    const int e = (h >> 10) & 31;
    const unsigned m = h & 1023;
    if ((h > 0x8000u) || e == 31) return NAN;
    return std::ldexp(float(e ? 1024+m : m), e ? e-25 : -24);
}

float row_dot(const std::uint8_t* p, int row, int cols, const float* book, const float* x) {
    // Match the 128-lane FMA order and two shuffle reductions in v4_role.cu.
    float lane[128] = {};
    const auto* idx = p + 4*cols + row*(cols/4);
    const auto* sc = p + 2*row*(cols/64);
    for (int k=0; k<cols; k+=64) {
        const float s = scale(sc + 2*(k/64));
        for (int j=k; j<k+64; j+=4) {
            const float* code = book + 4*idx[j/4];
            float& a = lane[(j/4)%128];
            for (int z=0; z<4; ++z) a = std::fma(s*code[z], x[j+z], a);
        }
    }
    for (int start=0; start<128; start+=32)
        for (int stride=16; stride; stride/=2)
            for (int i=0; i<stride; ++i) lane[start+i] += lane[start+i+stride];
    return (lane[0]+lane[64]) + (lane[32]+lane[96]);
}
}

// body is the compact, immutable RAM pool of this up matrix. ids are sorted,
// unique physical group numbers; y has count*128 FP32 entries in that order.
// On nonzero return the caller must discard y. Build without fast-math.
extern "C" int hq_v4_host_up(const std::uint8_t* body, std::size_t bytes, int groups, int cols,
                            const std::uint8_t* ids, int count, const float* book,
                            const float* x, float* y, int threads) {
    if (!body || !ids || !book || !x || !y || groups<1 || groups>112 ||
        (cols!=128 && cols!=4096) || count<1 || count>groups || threads<1 || threads>64 ||
        bytes!=std::size_t(groups)*36*cols) return 1;
    for (int i=0; i<count; ++i)
        if (ids[i]>=groups || (i && ids[i]<=ids[i-1])) return 1;
    int invalid = 0;
#ifdef _OPENMP
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(|:invalid)
#else
    if (threads!=1) return 1;
#endif
    for (int row=0; row<count*128; ++row) {
        const auto* parent = body + std::size_t(ids[row/128])*36*cols;
        y[row] = row_dot(parent, row%128, cols, book, x);
        invalid |= !std::isfinite(y[row]);
    }
    return invalid ? 2 : 0;
}
