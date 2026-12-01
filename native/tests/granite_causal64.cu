#include "granite_attention32.cuh"
#include "granite_causal_math.cuh"
#include <initializer_list>

// Diagnostic only. Inputs are distinct contiguous BF16 tensors on the default
// CUDA stream. K/V are time-major with eight KV heads; never repeat KV natively.
using B=__nv_bfloat16;
extern "C" int granite_causal_step(int n,B* q,B* k,const B* v,B* raw,B* prob,B* ctx,B* control){
    if(n<1 || n>64)return cudaErrorInvalidValue;
    granite_causal::rotate<<<16,32>>>(q,n-1);
    granite_causal::rotate<<<8,32>>>(k+(n-1)*512,n-1);
    granite32::product<false>(true,k,q,raw,n);
    for(B* dst:{prob,control}){
        auto rc=cudaMemcpyAsync(dst,raw,2*16*n,cudaMemcpyDeviceToDevice);
        if(rc!=cudaSuccess)return rc;
    }
    granite_causal::probabilities<true><<<16,32>>>(prob,n);
    granite_causal::probabilities<false><<<16,32>>>(control,n);
    granite32::product<false>(false,v,prob,ctx,n);
    return cudaGetLastError();
}
