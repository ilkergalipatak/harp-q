// Private, equal-byte CPU execution layout for already authenticated HQRA W6/W8.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
#include <immintrin.h>
#define HQ_DOWN_SIMD 1
#endif

namespace {
using byte = unsigned char;
bool geometry(int r,int c,int d,size_t n) {
  return (d==3 || d==4) && r>0 && c>0 && r<=65536 && c<=65536 && !(r%128 || c%128)
      && n==size_t(r/128)*c*(34+32*(d-1));
}
int digit(const byte* p,size_t i) { return (p[i/4]>>(2*(i%4)))&3; }
int signed2(int u) { return (u^2)-2; }
float scale(const byte* p) {
  uint16_t u=uint16_t(p[0])|(uint16_t(p[1])<<8);
#ifdef HQ_DOWN_SIMD
  return _cvtsh_ss(u);
#else
  const int e=(u>>10)&31,m=u&1023;
  return std::ldexp(float(e ? 1024+m : m),e ? e-25 : -24);
#endif
}
}

extern "C" int hq_host_simd() {
#ifdef HQ_DOWN_SIMD
  return 1;
#else
  return 0;
#endif
}

extern "C" int hq_host_repack(const byte* raw,size_t n,byte* out,size_t cap,int r,int c,int d) {
  if (!raw || !out || !geometry(r,c,d,n) || cap!=n) return 1;
  const uintptr_t a=reinterpret_cast<uintptr_t>(raw), b=reinterpret_cast<uintptr_t>(out);
  if ((a<b ? b-a : a-b)<n) return 1;
  const size_t base=size_t(r/128)*34*c,span=size_t(r)*c/4,scales=size_t(r)*c/64;
  #pragma omp parallel for schedule(static)
  for(int row=0; row<r; ++row) {
    const byte* stripe=raw+size_t(row/128)*34*c;
    std::memcpy(out+size_t(row)*c/64,stripe+(row%128)*(c/64),c/64);
    const byte* hi=stripe+2*c+(row%128)*(c/4);
    const byte* lo=raw+base+size_t(row)*c/4;
    byte* dest=out+scales+size_t(row)*(c/4)*d;
    for(int k=0;k<c;k+=64) {
      byte q[64];
      for(int j=0;j<64;++j) {
        int i=k+j,top=digit(hi,i);
        int v=4*(4*(top&1)+digit(lo,i))+signed2(digit(lo+span,i));
        if(d==4)v=4*v+signed2(digit(lo+2*span,i));
        q[j]=byte((top&2) ? -v : v);
      }
      if(d==4) { std::memcpy(dest,q,64);dest+=64; }
      else {
        for(int j=0;j<48;++j) dest[j]=(q[j]&63)|byte((q[48+j%16]>>(2*(j/16)))<<6);
        dest+=48;
      }
    }
  }
  return 0;
}

extern "C" int hq_host_dot(const byte* w,size_t n,const float* x,size_t nx,float* y,size_t ny,int r,int c,int d) {
  if(!w || !x || !y || !geometry(r,c,d,n) || nx!=size_t(c) || ny!=size_t(r))return 1;
  const size_t scales=size_t(r)*c/64;
  #pragma omp parallel for schedule(static)
  for(int row=0;row<r;++row) {
    const byte* p=w+scales+size_t(row)*(c/4)*d;
    const byte* s=w+size_t(row)*c/64;
#ifdef HQ_DOWN_SIMD
    __m512 total=_mm512_setzero_ps();
#else
    float total=0;
#endif
    for(int k=0;k<c;k+=128) {
      float factor=scale(s)*(d==3 ? .25f : .0625f);s+=2;
#ifdef HQ_DOWN_SIMD
      __m512 acc=_mm512_setzero_ps();
      for(int half=0;half<128;half+=64) {
        __m512i v[4];
        if(d==3) {
          for(int j=0;j<3;++j)v[j]=_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+16*j)));
          v[3]=_mm512_or_si512(_mm512_srli_epi32(v[0],6),_mm512_or_si512(
              _mm512_and_si512(_mm512_srli_epi32(v[1],4),_mm512_set1_epi32(12)),
              _mm512_and_si512(_mm512_srli_epi32(v[2],2),_mm512_set1_epi32(48))));
          for(auto &t:v)t=_mm512_srai_epi32(_mm512_slli_epi32(t,26),26);
        } else for(int j=0;j<4;++j)v[j]=_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+16*j)));
        for(int j=0;j<4;++j)acc=_mm512_fmadd_ps(_mm512_cvtepi32_ps(v[j]),_mm512_loadu_ps(x+k+half+16*j),acc);
        p+=16*d;
      }
      total=_mm512_fmadd_ps(acc,_mm512_set1_ps(factor),total);
#else
      float acc=0;
      for(int j=0;j<128;++j) {
        int t=j%64,i=t%16;const byte* b=p+(j/64)*(16*d);
        int v=d==4 ? (int(b[t])^128)-128 :
            (((t<48 ? (b[t]&63) : ((b[i]>>6)|((b[16+i]>>4)&12)|((b[32+i]>>2)&48)))^32)-32);
        acc+=v*x[k+j];
      }
      p+=32*d;total+=acc*factor;
#endif
    }
#ifdef HQ_DOWN_SIMD
    y[row]=_mm512_reduce_add_ps(total);
#else
    y[row]=total;
#endif
  }
  return 0;
}
