// HQBF0001 packed projections. Only the supplied contiguous prefix is addressable.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {
__device__ float half_at(const unsigned char* p,int k){return __half2float(reinterpret_cast<const __half*>(p)[k]);}
__device__ float warp_sum(float x){for(int d=16;d;d/=2)x+=__shfl_down_sync(0xffffffffu,x,d);return x;}
template<int D> __global__ void dot(const unsigned char* data,const float* x,float* y,int rows,int c,int mode){
  const int row=blockIdx.x,token=blockIdx.y,j=row/128,sub=row%128,words=c/4,N=rows/128;
  const size_t B=(mode?36ull:34ull)*c,R=32+(mode==2?34ull:32ull)*c,U=34ull*c;
  const auto* b=data+j*B;
  const auto* p1=D>=2 ? data+N*B+j*R : b;
  const auto* p2=D>=3 ? data+N*(B+R)+j*U : b;
  const auto* p3=D>=4 ? data+N*(B+R+U)+j*U : b;
  float acc=0;
  const auto* input=reinterpret_cast<const float4*>(x+size_t(token)*c);
  for(int k=threadIdx.x;k<words;k+=blockDim.x){
    int g=sub*(c/128)+k/32,at=sub*words+k;
    float a=half_at(b,g),h=mode?half_at(b+2*c,g):3*a,t=(a+h)*.5f;
    unsigned hi=b[(mode?4:2)*c+at],lo=0,u=0,v=0;float span=h-t,s2=0,s3=0;
    if constexpr(D>=2){lo=p1[32+(mode==2?2*c:0)+at];if(mode==2)span=fmaxf(half_at(p1+32,g)-t,0);}
    if constexpr(D>=3){u=p2[2*c+at];s2=half_at(p2,g);}
    if constexpr(D>=4){v=p3[2*c+at];s3=half_at(p3,g);}
    const float4 f=input[k];const float in[4]={f.x,f.y,f.z,f.w};
    #pragma unroll
    for(int z=0;z<4;z++){
      int q=(hi>>(2*z))&3;float val=q&1?h:a;
      if constexpr(D>=2){
        float cb=reinterpret_cast<const float*>(p1)[(q&1)*4+((lo>>(2*z))&3)];
        val=q&1?__fadd_rn(t,__fmul_rn(span,cb)):t*cb;
      }
      if(q&2)val=-val;
      if constexpr(D>=3)val=__fadd_rn(val,s2*(int((u>>(2*z))&3)-1));
      if constexpr(D>=4)val=__fadd_rn(val,s3*(int((v>>(2*z))&3)-1));
      acc=fmaf(val,in[z],acc);
    }
  }
  __shared__ float partial[4];acc=warp_sum(acc);
  if(threadIdx.x%32==0)partial[threadIdx.x/32]=acc;
  __syncthreads();
  if(threadIdx.x<32){acc=warp_sum(threadIdx.x<4?partial[threadIdx.x]:0.f);if(!threadIdx.x)y[size_t(token)*rows+row]=acc;}
}
}
extern "C" int hq_b1_project(const unsigned char* p,size_t bytes,const float* x,float* y,
                            int rows,int c,int mode,int depth,int tokens,cudaStream_t stream){
  if(!p||!x||!y||rows<=0||c<=0||rows>65536||c>65536||rows%128||c%128||tokens<1||tokens>1024||
     mode<0||mode>2||depth<1||depth>(mode==2?4:2)||reinterpret_cast<uintptr_t>(p)%4||
     reinterpret_cast<uintptr_t>(x)%16||reinterpret_cast<uintptr_t>(y)%4)return int(cudaErrorInvalidValue);
  size_t s=(mode?36ull:34ull)*c;
  if(depth>=2)s+=32+(mode==2?34ull:32ull)*c;
  if(depth>2)s+=(depth-2)*34ull*c;
  if(bytes!=size_t(rows/128)*s)return int(cudaErrorInvalidValue);
  dim3 grid(rows,tokens);
  #define CALL(d) case d:dot<d><<<grid,128,0,stream>>>(p,x,y,rows,c,mode);break
  switch(depth){CALL(1);CALL(2);CALL(3);CALL(4);}
  #undef CALL
  return int(cudaGetLastError());
}
