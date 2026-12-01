// One already-resident activation, one full lower prefix, one sparse last-stage payload.
#include "mc1_band_word.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
__device__ float reduce(float v){
    for(int step=16;step;step/=2)v+=__shfl_down_sync(0xffffffffu,v,step);
    return v;
}
__global__ void gemv(const unsigned char* p,const unsigned char* b,int count,
                     const float* x,float* y,int rows,int cols,int d){
    const int r=blockIdx.x;
    const auto* base=p+std::size_t(r/128)*34*cols;
    const auto* scales=reinterpret_cast<const __half*>(base)+(r%128)*(cols/128);
    float v=0.f;
    for(int k=threadIdx.x;k<cols/4;k+=blockDim.x){
        const auto w=mbl1::get(p,b,count,rows,cols,d,r,k);
        if(!w.depth){v=__int_as_float(0x7fc00000);continue;}
        const float s=__half2float(scales[k/32]);
        const float4 a=reinterpret_cast<const float4*>(x)[k];
        const float four[]={a.x,a.y,a.z,a.w};
        #pragma unroll
        for(int j=0;j<4;++j)v=fmaf(four[j],s*mbl1::signed_magnitude(w,j),v);
    }
    __shared__ float partial[4];
    v=reduce(v);
    if(threadIdx.x%32==0)partial[threadIdx.x/32]=v;
    __syncthreads();
    if(threadIdx.x<32){
        v=reduce(threadIdx.x<4?partial[threadIdx.x]:0.f);
        if(!threadIdx.x)y[r]=v;
    }
}
}

extern "C" int hq_mbl1_gemv(const unsigned char* p,std::size_t pn,const unsigned char* b,
                            std::size_t bn,const float* x,float* y,int rows,int cols,int d,cudaStream_t stream){
    if(!p||!x||!y||(bn&&!b)||!mbl1::geometry(rows,cols,d,pn,bn)||
       reinterpret_cast<std::uintptr_t>(p)%2 || reinterpret_cast<std::uintptr_t>(x)%16 ||
       reinterpret_cast<std::uintptr_t>(y)%4)return int(cudaErrorInvalidValue);
    gemv<<<rows,128,0,stream>>>(p,b,bn?int((bn-4096)/(rows*16u)):0,x,y,rows,cols,d);
    return int(cudaGetLastError());
}
