// Single-token V4 (20;60,12,0). No dense matrix, no read beyond a supplied prefix.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
using byte=unsigned char;
constexpr int leaf=34*4096;
__device__ float scale(const byte* p,int at){return __half2float(reinterpret_cast<const __half*>(p)[at]);}
__device__ float sumwarp(float x){for(int k=16;k;k/=2)x+=__shfl_down_sync(0xffffffff,x,k);return x;}

template<bool Down>
__device__ float4 decode(const byte* p,const byte* children,const short* slots,
                         const float4* book,int row,int col,int count){
    constexpr int c=Down?14336:4096;
    const int stripe=row/128, sub=row%128, at=sub*c+col;
    const byte* base=p+stripe*(36*c);
    float s=scale(base,at/64);
    float4 v=book[base[4*c+at/4]];
    v.x*=s;v.y*=s;v.z*=s;v.w*=s;
    const int group=Down?col/128:stripe;
    #pragma unroll
    for(int depth=0;depth<(Down?2:1);++depth){
        int slot=slots[112*depth+group];
        if(slot<0||slot>=count)break;
        const byte* chunk=children+slot*leaf+(Down?stripe*(34*128):0);
        int pos=Down?sub*128+col%128:at;
        constexpr int width=Down?128:4096;
        float h=scale(chunk,pos/128);float4 t=book[chunk[2*width+pos/4]];
        v.x=__fadd_rn(v.x,__fmul_rn(h,t.x));v.y=__fadd_rn(v.y,__fmul_rn(h,t.y));
        v.z=__fadd_rn(v.z,__fmul_rn(h,t.z));v.w=__fadd_rn(v.w,__fmul_rn(h,t.w));
    }
    return v;
}

template<bool Down>
__global__ void dot(const byte* p,const byte* child,const short* slots,const float4* cb,
                    const uint32_t* exceptions,const float* x,float* y,int count){
    int row=blockIdx.x;constexpr int c=Down?14336:4096;
    float acc=0;
    for(int j=threadIdx.x;j<c/4;j+=128){
        auto w=decode<Down>(p,child,slots,cb,row,4*j,count);
        auto f=reinterpret_cast<const float4*>(x)[j];
        acc=fmaf(w.x,f.x,acc);acc=fmaf(w.y,f.y,acc);acc=fmaf(w.z,f.z,acc);acc=fmaf(w.w,f.w,acc);
    }
    if constexpr(Down){
        __shared__ int bounds[2];
        if(threadIdx.x<2){
            int target=(row+threadIdx.x)*c,l=0,r=256;
            while(l<r){int m=(l+r)/2;if(exceptions[m]<target)l=m+1;else r=m;}
            bounds[threadIdx.x]=l;
        }
        __syncthreads();
        for(int j=bounds[0]+threadIdx.x;j<bounds[1];j+=128){
            int k=exceptions[j]%c;auto w=decode<true>(p,child,slots,cb,row,k&~3,count);
            float old=(k&2)?((k&1)?w.w:w.z):((k&1)?w.y:w.x);
            float gold=__uint_as_float(uint32_t(reinterpret_cast<const uint16_t*>(exceptions+256)[j])<<16);
            acc=fmaf(gold-old,x[k],acc);
        }
    }
    __shared__ float sums[4];acc=sumwarp(acc);
    if(threadIdx.x%32==0)sums[threadIdx.x/32]=acc;
    __syncthreads();
    if(threadIdx.x<32){acc=sumwarp(threadIdx.x<4?sums[threadIdx.x]:0.f);if(!threadIdx.x)y[row]=acc;}
}
}
extern "C" int hq_v4_role(const byte* p,size_t np,const byte* children,size_t nc,const short* slots,
                          const float4* cb,const uint32_t* ex,const float* x,float* y,int down,cudaStream_t stream){
    if(!p||!children||!slots||!cb||!ex||!x||!y||np!=36ull*4096*112||nc%leaf||
       nc>72ull*leaf||(down!=0&&down!=1)||(!down&&nc>20ull*leaf)||
       (reinterpret_cast<uintptr_t>(cb)|reinterpret_cast<uintptr_t>(x))%16||
       (reinterpret_cast<uintptr_t>(ex)|reinterpret_cast<uintptr_t>(y))%4||
       (reinterpret_cast<uintptr_t>(p)|reinterpret_cast<uintptr_t>(children)|reinterpret_cast<uintptr_t>(slots))%2)
        return int(cudaErrorInvalidValue);
    if(down)dot<true><<<4096,128,0,stream>>>(p,children,slots,cb,ex,x,y,nc/leaf);
    else dot<false><<<14336,128,0,stream>>>(p,children,slots,cb,ex,x,y,nc/leaf);
    return int(cudaGetLastError());
}
