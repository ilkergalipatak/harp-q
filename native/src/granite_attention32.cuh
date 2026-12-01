// Research-only BF16 BMM at Granite's batch=16, width=64, keys=1..64.
// Frozen scalar schedules from the cancellation panel; only 24-key AV uses WMMA.
#pragma once
#include <cuda_bf16.h>
#include <mma.h>
namespace granite32 {
using B=__nv_bfloat16;
template<bool Packed>
__device__ B at(const B* m,int h,int t,int j,int n){
    return m[(Packed?h*n+t:t*8+h/2)*64+j];
}
template<bool Packed,bool QK>
__global__ void scalar(const B* m,const B* v,B* out,int n){
    int h=blockIdx.x,i=threadIdx.x,k=QK?64:n,width=QK?n:64;
    if(i>=width)return;
    int lanes;bool strided;
    if(QK){
        if(n>44 && n%8!=0)lanes=8;
        else lanes=n==1?2:(n>16 && n%2==0 && n%8!=0?16:4);
        strided=n%8==0;
    }else{
        lanes=n>32?16:(n<=8 || n==32?2:(n<=16?4:8));
        strided=n<=7 || n==10 || n==12 || n==14;
    }
    // Fixed four-element AV groups (last groups can be partial or empty).
    int chunk=!QK && ((n>16 && n<24) || n>32)?4:(k+lanes-1)/lanes;
    float sums[16]={};
    for(int part=0;part<lanes;++part){
        int first=strided?part:part*chunk,last=strided?k:min(k,first+chunk),hop=strided?lanes:1;
        for(int j=first;j<last;j+=hop){
            B a=at<Packed>(m,h,QK?i:j,QK?j:i,n);
            sums[part]=__fmaf_rn(__bfloat162float(a),__bfloat162float(v[h*k+j]),sums[part]);
        }
    }
    for(int d=lanes/2;d;d/=2)for(int p=0;p<d;++p)sums[p]=__fadd_rn(sums[p],sums[p+d]);
    out[h*width+i]=__float2bfloat16_rn(sums[0]);
}
template<bool Packed>
__global__ void value24(const B* m,const B* v,B* out){
    using namespace nvcuda;
    int h=blockIdx.x,base=blockIdx.y*16,lane=threadIdx.x;
    __shared__ __align__(32) B a[256],b[256];
    __shared__ __align__(32) float c[256];
    wmma::fragment<wmma::matrix_a,16,16,16,B,wmma::col_major> A;
    wmma::fragment<wmma::matrix_b,16,16,16,B,wmma::col_major> W;
    wmma::fragment<wmma::accumulator,16,16,16,float> S;
    wmma::fill_fragment(S,0.f);
    for(int start=0;start<24;start+=16){
        for(int i=lane;i<256;i+=32){
            int t=start+i/16,j=i%16;
            a[i]=t<24?at<Packed>(m,h,t,base+j,24):__float2bfloat16(0);
            b[i]=i<16 && start+j<24?v[h*24+start+j]:__float2bfloat16(0);
        }
        __syncwarp();wmma::load_matrix_sync(A,a,16);wmma::load_matrix_sync(W,b,16);
        wmma::mma_sync(S,A,W,S);__syncwarp();
    }
    wmma::store_matrix_sync(c,S,16,wmma::mem_col_major);__syncwarp();
    if(lane<16)out[h*64+base+lane]=__float2bfloat16_rn(c[lane]);
}
template<bool Packed>
void product(bool qk,const B* m,const B* v,B* out,int n){
    if(qk)scalar<Packed,true><<<16,64>>>(m,v,out,n);
    else if(n==24)value24<Packed><<<dim3(16,4),32>>>(m,v,out);
    else scalar<Packed,false><<<16,64>>>(m,v,out,n);
}
}
