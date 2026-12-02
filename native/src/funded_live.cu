// One token, physical learned order. Child slot = authenticated up-T1 then
// 32 tile bodies per down stage T1,T2,T3. No child pointer on a base-only band.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
using byte = unsigned char;
constexpr int up1=32+34*4096, tile1=32+34*128, tail=34*128;
constexpr int cell=up1+32*(tile1+2*tail);
#ifdef HARPQ_WIDE
constexpr int slab=30*(cell-32*tail)+2*32*tail;
#else
constexpr int slab=23*cell;
#endif
__device__ float h(const byte* p,int i){return __half2float(reinterpret_cast<const __half*>(p)[i]);}
__device__ int digit(const byte* p,int i){return (p[i/4]>>(2*(i%4)))&3;}
template<bool Down>
__device__ float weight(const byte* base,const byte* children,const short* slots,
                        int row,int col){
    constexpr int c=Down?14336:4096;
    const int stripe=row/128, sub=row%128, flat=sub*c+col;
    const byte* b=base+stripe*36*c;
    const int q=digit(b+4*c,flat), g=flat/128;
    const float a=h(b,g), high=h(b+2*c,g);
    int slot=slots[Down?col/128:stripe];
    if(slot<0)return (q&2?-1.f:1.f)*(q&1?high:a);
#ifdef HARPQ_WIDE
    const byte* chunk=children+slot*(cell-32*tail)+min(slot,2)*32*tail;
#else
    const byte* chunk=children+slot*cell;
#endif
    const byte* p=Down?chunk+up1+stripe*tile1:chunk;
    constexpr int width=Down?128:4096;
    int at=Down?sub*128+col%128:flat;
    int lo=digit(p+32+2*width,at);
    float center=(a+high)*.5f, cb=reinterpret_cast<const float*>(p)[4*(q&1)+lo];
    float v=(q&1)?__fadd_rn(center,__fmul_rn(fmaxf(h(p+32,at/128)-center,0.f),cb)):center*cb;
    if(q&2)v=-v;
    if constexpr(Down){
        const byte* t=chunk+up1+32*tile1+stripe*tail;
        v=__fadd_rn(v,h(t,sub)*(digit(t+256,at)-1));
#ifdef HARPQ_WIDE
        if(slot>=2)return v;
#endif
        t+=32*tail;
        v=__fadd_rn(v,h(t,sub)*(digit(t+256,at)-1));
    }
    return v;
}
__device__ float sumwarp(float v){for(int d=16;d;d/=2)v+=__shfl_down_sync(0xffffffff,v,d);return v;}
template<bool Down>
__global__ void project(const byte* b,const byte* child,const short* slots,const byte* ex,
                        const float* x,float* y){
    int row=blockIdx.x;constexpr int c=Down?14336:4096;
    if constexpr(!Down)if(slots[row/128]<0)return; // y already holds the cheap projection
    float acc=0;
    for(int k=threadIdx.x;k<c;k+=128)acc=fmaf(weight<Down>(b,child,slots,row,k),x[k],acc);
    if constexpr(Down){
        const auto* ix=reinterpret_cast<const uint32_t*>(ex);
        const auto* words=reinterpret_cast<const uint16_t*>(ex+1024);
        __shared__ int first,end;
        if(threadIdx.x<2){
            int target=(row+threadIdx.x)*c,l=0,r=256;
            while(l<r){int m=(l+r)/2;if(ix[m]<target)l=m+1;else r=m;}
            if(threadIdx.x==0)first=l;else end=l;
        }
        __syncthreads();
        for(int j=first+threadIdx.x;j<end;j+=128){
            int k=ix[j]%c;float exact=__uint_as_float(uint32_t(words[j])<<16);
            acc=fmaf(exact-weight<true>(b,child,slots,row,k),x[k],acc);
        }
    }
    __shared__ float partial[4];acc=sumwarp(acc);
    if(threadIdx.x%32==0)partial[threadIdx.x/32]=acc;
    __syncthreads();
    if(threadIdx.x<32){acc=sumwarp(threadIdx.x<4?partial[threadIdx.x]:0.f);if(!threadIdx.x)y[row]=acc;}
}
}
extern "C" int hq_funded_project(const byte* b,size_t nb,const byte* ch,size_t nc,const short* slots,
                                 const byte* ex,const float* x,float* y,int down,cudaStream_t s){
    if(!b||!ch||!slots||!ex||!x||!y||(down!=0&&down!=1)||nc!=slab||
       nb!=36ull*4096*112 || (reinterpret_cast<uintptr_t>(b)|reinterpret_cast<uintptr_t>(ch)|
       reinterpret_cast<uintptr_t>(ex)|reinterpret_cast<uintptr_t>(x)|reinterpret_cast<uintptr_t>(y))%4||
       reinterpret_cast<uintptr_t>(slots)%2)return int(cudaErrorInvalidValue);
    if(down)project<true><<<4096,128,0,s>>>(b,ch,slots,ex,x,y);
    else project<false><<<14336,128,0,s>>>(b,ch,slots,ex,x,y);
    return int(cudaGetLastError());
}
