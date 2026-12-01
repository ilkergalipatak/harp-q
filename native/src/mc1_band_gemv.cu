// One already-resident activation, one full lower prefix, one sparse last-stage payload.
#include "mc1_band_word.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
__device__ float reduce(float v){
    for(int step=16;step;step/=2)v+=__shfl_down_sync(0xffffffffu,v,step);
    return v;
}
template<bool use_table>
__global__ void gemv(const unsigned char* p,const unsigned char* b,int count,
                     const float* x,float* y,int rows,int cols,int d,const __half* table){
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
        for(int j=0;j<4;++j){
            float mag=mbl1::signed_magnitude(w,j);
            if constexpr(use_table){
                const int i=mbl1::fallback_index(w,d,j);
                if(i>=0){mag=__half2float(table[i]);if((w.hi>>(2*j))&2u)mag=-mag;}
            }
            v=fmaf(four[j],s*mag,v);
        }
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
    gemv<false><<<rows,128,0,stream>>>(p,b,bn?int((bn-4096)/(rows*16u)):0,x,y,rows,cols,d,nullptr);
    return int(cudaGetLastError());
}

extern "C" int hq_mbl1_fallback(const unsigned char* p,std::size_t pn,const unsigned char* b,
    std::size_t bn,const float* x,float* y,int rows,int cols,int d,cudaStream_t stream,
    const __half* table,std::size_t tn){
    if(!p||!x||!y||(bn&&!b)||!mbl1::geometry(rows,cols,d,pn,bn)||!table||tn!=4096||
       reinterpret_cast<std::uintptr_t>(table)%2 || reinterpret_cast<std::uintptr_t>(p)%2 ||
       reinterpret_cast<std::uintptr_t>(x)%16 || reinterpret_cast<std::uintptr_t>(y)%4)
        return int(cudaErrorInvalidValue);
    gemv<true><<<rows,128,0,stream>>>(p,b,bn?int((bn-4096)/(rows*16u)):0,x,y,rows,cols,d,table);
    return int(cudaGetLastError());
}
