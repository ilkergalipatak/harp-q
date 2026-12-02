// Diagnostic W4 overlay: one writer per touched row, in sorted index order.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>
namespace {
__device__ float h(const unsigned char* p,int g){return __half2float(reinterpret_cast<const __half*>(p)[g]);}
__global__ void correct(const unsigned char* data,const unsigned char* page,const float* x,float* y,
                        int r,int c,int mode){
  const auto* ix=reinterpret_cast<const uint32_t*>(page);
  const auto* words=reinterpret_cast<const uint16_t*>(page+1024);
  int i=threadIdx.x;const int token=blockIdx.x;
  const unsigned row=ix[i]/c;
  if(row>=unsigned(r)||(i>0 && ix[i-1]/c==row))return;
  const size_t base=(mode==2?36ull:34ull)*c,child=32+(mode==2?34ull:32ull)*c;
  auto* b=data+(row/128)*base;
  auto* z=data+(r/128)*base+(row/128)*child;
  float sum=0;
  for(;i<256 && ix[i]/c==row;++i){
    int col=ix[i]%c,flat=(row%128)*c+col,g=flat/128,sh=2*(flat%4);
    int k=(b[(mode==2?4:2)*c+flat/4]>>sh)&3;
    int v=(z[32+(mode==2?2*c:0)+flat/4]>>sh)&3;
    float a=h(b,g),high=mode==2?h(b+2*c,g):3*a,t=(a+high)*.5f;
    float cb=reinterpret_cast<const float*>(z)[(k&1)*4+v];
    float span=mode==2?fmaxf(h(z+32,g)-t,0.f):high-t;
    float old=(k&1)?__fadd_rn(t,__fmul_rn(span,cb)):t*cb;
    if(k&2)old=-old;
    float exact=__uint_as_float(uint32_t(words[i])<<16);
    sum=fmaf(exact-old,x[size_t(token)*c+col],sum);
  }
  y[size_t(token)*r+row]+=sum;
}
}
extern "C" int hq_b1_exception(const unsigned char* p,size_t bytes,const unsigned char* page,size_t pb,
                               const float* x,float* y,int r,int c,int mode,int tokens,cudaStream_t stream){
  if(!p||!page||!x||!y||r<128||c<128||r>65536||c>65536||r%128||c%128||(mode!=0&&mode!=2)||
     tokens<1||tokens>1024||pb!=1536||reinterpret_cast<uintptr_t>(page)%4||reinterpret_cast<uintptr_t>(p)%4||
     reinterpret_cast<uintptr_t>(x)%4||reinterpret_cast<uintptr_t>(y)%4||
     bytes!=size_t(r/128)*(32+(mode==2?70ull:66ull)*c))return int(cudaErrorInvalidValue);
  correct<<<tokens,256,0,stream>>>(p,page,x,y,r,c,mode);return int(cudaGetLastError());
}
