// Width-one B1 G0 + diagonal T1 gate. Accepts the identical body as hq_b1_project.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__AVX512F__) && defined(__AVX512DQ__)
#define HQ_GATE_SIMD 1
#include <immintrin.h>
#endif

namespace {
float half(const uint8_t* p, int i) {
    _Float16 h;
    std::memcpy(&h, p + 2*i, 2);
    return static_cast<float>(h);
}

#ifdef HQ_GATE_SIMD
template<int Z>
inline __m512 term(__m512 sum, __m512i base, __m512i child, __m512 lut, const float* x) {
    auto m = _mm512_set1_epi32(3);
    auto hi = _mm512_and_si512(_mm512_srli_epi32(base, 2*Z), m);
    auto lo = _mm512_and_si512(_mm512_srli_epi32(child, 2*Z), m);
    auto idx = _mm512_or_si512(_mm512_slli_epi32(hi, 2), lo);
    return _mm512_fmadd_ps(_mm512_permutexvar_ps(idx, lut), _mm512_loadu_ps(x+16*Z), sum);
}
#endif
}

extern "C" int hq_b1_host_gate(const uint8_t* p, size_t bytes, const float* x, float* y,
                               int rows, int c, int threads) {
    if (!p || !x || !y || rows<=0 || rows>65536 || c<=0 || c>65536 ||
        rows%128 || c%128 || threads<1 || threads>64 ||
        bytes!=size_t(rows/128)*(70ull*c+32)) return 1;
    const size_t child_offset = size_t(rows/128)*36*c;
#ifdef HQ_GATE_SIMD
    // Interleave the input ONCE per projection. Never repack or expand the weights.
    alignas(64) float input[65536];
    for (int k=0; k<c; k+=64)
        for (int z=0; z<4; ++z) for (int j=0; j<16; ++j)
            input[k+16*z+j]=x[k+4*j+z];
#endif
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (int row=0; row<rows; ++row) {
        const auto* b = p + size_t(row/128)*36*c;
        const auto* t = p + child_offset + size_t(row/128)*(34*c+32);
        float cb[8];
        std::memcpy(cb,t,sizeof(cb));
#ifdef HQ_GATE_SIMD
        __m512 s0=_mm512_setzero_ps(), s1=s0, s2=s0, s3=s0;
#else
        float sum=0;
#endif
        for (int k=0; k<c; k+=128) {
            int g=(row%128)*(c/128)+k/128;
            float mid=.5f*(half(b,g)+half(b+2*c,g));
            float width=std::max(0.f,half(t+32,g)-mid);
            const auto* q=b+4*c+32*g;
            const auto* v=t+32+2*c+32*g;
#ifdef HQ_GATE_SIMD
            __m128 m=_mm_set1_ps(mid);
            auto low=_mm_mul_ps(m,_mm_loadu_ps(cb));
            auto high=_mm_add_ps(m,_mm_mul_ps(_mm_set1_ps(width),_mm_loadu_ps(cb+4)));
            auto lut=_mm512_insertf32x4(_mm512_castps128_ps512(low),high,1);
            auto minus=_mm_set1_ps(-0.f);
            lut=_mm512_insertf32x4(lut,_mm_xor_ps(low,minus),2);
            lut=_mm512_insertf32x4(lut,_mm_xor_ps(high,minus),3);
            for (int j=0; j<2; ++j) {
                auto a=_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q+16*j)));
                auto b2=_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v+16*j)));
                const float* f=input+k+64*j;
                s0=term<0>(s0,a,b2,lut,f); s1=term<1>(s1,a,b2,lut,f);
                s2=term<2>(s2,a,b2,lut,f); s3=term<3>(s3,a,b2,lut,f);
            }
#else
            for (int j=0; j<128; ++j) {
                int shift=2*(j%4), a=(q[j/4]>>shift)&3, b2=(v[j/4]>>shift)&3;
                float w=(a&1)?mid+width*cb[4+b2]:mid*cb[b2];
                sum+=((a&2)?-w:w)*x[k+j];
            }
#endif
        }
#ifdef HQ_GATE_SIMD
        y[row]=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0,s1),_mm512_add_ps(s2,s3)));
#else
        y[row]=sum;
#endif
    }
    return 0;
}
