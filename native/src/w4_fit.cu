// Offline only. One warp fits 128 columns of one row, within fixed B1 parent classes.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
namespace {
__global__ void fit(const float* w,const uint8_t* base,const float* threshold,const float* span,
                    const float* cb,const uint8_t* exact,const double* u,uint8_t* out,int rows,int groups){
  int row=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32, group=blockIdx.y;
  if(row>=rows)return;
  size_t i=size_t(row)*groups+group,off=i*128;
  double v[4],levels[4][4];
  #pragma unroll
  for(int k=0;k<4;k++){
    int j=k*32+lane;v[k]=w[off+j];unsigned q=base[off+j];
    #pragma unroll
    for(int h=0;h<4;h++){
      float z=q&1?__fadd_rn(threshold[i],__fmul_rn(span[i],cb[4+h])):threshold[i]*cb[h];
      levels[k][h]=q&2?-z:z;
    }
  }
  for(int j=0;j<128;j++){
    double err=0;int k=j>>5;
    if(lane==(j&31)){
      int best=0;
      #pragma unroll
      for(int h=1;h<4;h++)if(fabs(v[k]-levels[k][h])<fabs(v[k]-levels[k][best]))best=h;
      out[off+j]=best;
      err=v[k]-(exact[off+j]?double(w[off+j]):levels[k][best]);
    }
    err=__shfl_sync(0xffffffff,err,j&31);
    #pragma unroll
    for(int l=0;l<4;l++)if(l*32+lane>j)v[l]-=err*u[(size_t(group)*128+j)*128+l*32+lane];
  }
}
}
extern "C" int hq_aw4_feedback(const float* w,const uint8_t* base,const float* t,const float* span,
                               const float* cb,const uint8_t* exact,const double* u,uint8_t* out,
                               int rows,int c,cudaStream_t stream){
  if(!w||!base||!t||!span||!cb||!exact||!u||!out||rows<=0||rows>65536||c<=0||c>65536||c%128)
      return int(cudaErrorInvalidValue);
  fit<<<dim3((rows+3)/4,c/128),128,0,stream>>>(w,base,t,span,cb,exact,u,out,rows,c/128);
  return int(cudaGetLastError());
}
