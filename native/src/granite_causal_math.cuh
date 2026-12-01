// Shared by the decoder and the model-free, boundary-by-boundary CUDA witness.
#pragma once
#include <cuda_bf16.h>
#include <math_constants.h>
namespace granite_causal {
using B=__nv_bfloat16;
__device__ inline float as_bf(float x){return __bfloat162float(__float2bfloat16_rn(x));}
__global__ void rotate(B* v,int pos){
    int k=threadIdx.x,j=blockIdx.x*64+k;
    // Match position * inv_freq, not position / base**exponent: the intermediate
    // FP32 rounding changes a BF16 sine even within the first 64 positions.
    float inv=__fdiv_rn(1.f,powf(1500000.f,k/32.f));
    float theta=__fmul_rn(float(pos),inv),cs=as_bf(cosf(theta)),sn=as_bf(sinf(theta));
    float a=__bfloat162float(v[j]),b=__bfloat162float(v[j+32]);
    v[j]=__float2bfloat16_rn(as_bf(a*cs)+as_bf(-b*sn));
    v[j+32]=__float2bfloat16_rn(as_bf(b*cs)+as_bf(a*sn));
}

template<bool Extend>
__global__ void probabilities(B* a,int n){
    int i=threadIdx.x,width=n<=8?8:(n<=16?16:32);
    B* row=a+blockIdx.x*n;
    float x=i<n?as_bf(__bfloat162float(row[i])/64.f):-CUDART_INF_F;
    bool second=Extend && i+32<n;
    float y=second?as_bf(__bfloat162float(row[i+32])/64.f):-CUDART_INF_F;
    float mx=second?fmaxf(x,y):x;
    for(int d=width/2;d;d/=2)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,d,width));
    float term=i<n?expf(x-mx):0.f, tail=second?expf(y-mx):0.f;
    float z=second?__fadd_rn(term,tail):term;
    for(int d=width/2;d;d/=2)z+=__shfl_xor_sync(0xffffffffu,z,d,width);
    if(i<n)row[i]=__float2bfloat16_rn(term/z);
    if(second)row[i+32]=__float2bfloat16_rn(tail/z);
}
}
