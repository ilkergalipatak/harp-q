// HQRA0001 compact projection. No dense W allocation or decoded weight store.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {
#ifdef HARPQ_MB1
#include "mask_lookup.cuh"
#endif
constexpr int threads = 128;
__device__ float sum_warp(float v) {
  for (int step=16; step; step/=2) v+=__shfl_down_sync(0xffffffffu,v,step);
  return v;
}
__device__ int signed_digit(unsigned v) { return (v&2u) ? int(v)-4 : int(v); }

template<int D, bool cells=false>
__global__ void project(const unsigned char* data,const float* x,float* y,int rows,int cols,
                        const unsigned char* pages=nullptr,const int* slots=nullptr,int page_count=0
#ifdef HARPQ_MB1
                        ,size_t mb_bytes=0,int mb_mode=0
#endif
                        ) {
  const int row=blockIdx.x, token=blockIdx.y, stripe=row/128, subrow=row%128, words=cols/4;
  const size_t base_size=34ull*cols, res_size=32ull*cols, count=rows/128;
#ifdef HARPQ_MB1
  if(*reinterpret_cast<const unsigned*>(data)!=unsigned(mb_mode)){
    if(!threadIdx.x)y[row]=__int_as_float(0x7fc00000);return;
  }
  const bool masked=mb_mode!=0;
  const auto* base=data+4+stripe*(masked?size_t(2)*cols:base_size);
  const auto* residual=data+mb_bytes;
#else
  const auto* base=data+stripe*base_size;
  const auto* residual=data+count*base_size;
#endif
  const size_t span=count*res_size, start=stripe*res_size+subrow*words;
  const auto* input=reinterpret_cast<const float4*>(x+size_t(token)*cols);
  int slot=-1;
  if constexpr (D==5) slot=slots[row/4];
  float sum=0;
  for (int k=threadIdx.x;k<words;k+=threads) {
#ifdef HARPQ_MB1
    const unsigned hi=masked?mb1_word(data,mb_bytes,size_t(rows)*cols,size_t(row)*words+k):
                             base[2*cols+subrow*words+k];
    if(hi>255)sum=__int_as_float(0x7fc00000);
#else
    const unsigned hi=base[2*cols+subrow*words+k];
#endif
    unsigned lo=0, fine=0, finer=0;
    if constexpr (D>=2) lo=residual[start+k];
    if constexpr (D==3 || D==4) fine=residual[span+start+k];
    if constexpr (D==4) finer=residual[2*span+start+k];
    if constexpr (D==5) {
      if(slot>=0 && slot<page_count) fine=pages[size_t(slot)*4096+(row%4)*words+k];
    }
    const float scale=__half2float(reinterpret_cast<const __half*>(base)[subrow*(cols/128)+k/32]);
    const float4 v=input[k];
    const float a[4]={v.x,v.y,v.z,v.w};
    #pragma unroll
    for(int j=0;j<4;++j) {
      const unsigned shift=2*j, top=(hi>>shift)&3;
      float magnitude=float((top&1)*4 + (D==1 ? 1 : ((lo>>shift)&3)));
      if constexpr (cells && D>=3) {
        constexpr int bins=D==3 ? 4 : 16;
        const int digit=(fine>>shift)&3;
        const int index=D==3 ? digit : 4*digit+int((finer>>shift)&3);
        const float left=fmaxf(0.f,magnitude-.5f), right=fminf(7.f,magnitude+.5f);
        if (magnitude==0.f && index==0) magnitude=0.f;
        else if (magnitude==7.f && index==bins-1) magnitude=7.f;
        else magnitude=left+(index+.5f)*((right-left)/bins);
      } else {
        if constexpr (D>=3) magnitude+=0.25f*signed_digit((fine>>shift)&3);
        if constexpr (D==4) magnitude+=0.0625f*signed_digit((finer>>shift)&3);
      }
      sum=fmaf(a[j],((top&2) ? -magnitude : magnitude)*scale,sum);
    }
  }
  __shared__ float warps[threads/32];
  sum=sum_warp(sum);
  if (!(threadIdx.x%32)) warps[threadIdx.x/32]=sum;
  __syncthreads();
  if(threadIdx.x<32) {
    sum=sum_warp(threadIdx.x<threads/32 ? warps[threadIdx.x] : 0.f);
    if(!threadIdx.x) y[size_t(token)*rows+row]=sum;
  }
}

}  // namespace

#ifdef HARPQ_MB1
// Only admitted internally produced MB1 wires: mode 0 requires the full raw byte count.
extern "C" int hq_mask_project(const unsigned char* data,size_t bytes,size_t base,int mode,
                               const unsigned char* pages,size_t page_bytes,const int* slots,
                               const float* x,float* y,int rows,int cols,int depth,int mc1,
                               cudaStream_t stream) {
  if(!data||!x||!y||rows<=0||cols<=0||rows>65536||cols>65536||rows%128||cols%128||
     mode<0||mode>1||depth<1||depth>5||mc1<0||mc1>1||reinterpret_cast<uintptr_t>(data)%4||
     reinterpret_cast<uintptr_t>(x)%16||reinterpret_cast<uintptr_t>(y)%4)return int(cudaErrorInvalidValue);
  const size_t w=size_t(rows)*cols,raw=w/128*34+4;
  if((mode==0 && base!=raw)||(mode==1 && (base<=4+w/64+w/8+40*(w/1024)||base>=raw))||
     base%4||bytes!=base+w/4*(depth==5?1:depth-1))return int(cudaErrorInvalidValue);
  if(depth==5) {
    if(mc1||cols!=4096||!slots||!pages||!page_bytes||page_bytes%4096||page_bytes/4096>size_t(rows/4))
      return int(cudaErrorInvalidValue);
    project<5><<<rows,threads,0,stream>>>(data,x,y,rows,cols,pages,slots,int(page_bytes/4096),base,mode);
  } else {
#define MB_CASE(d) case d: if(mc1) project<d,true><<<rows,threads,0,stream>>>(data,x,y,rows,cols,nullptr,nullptr,0,base,mode); else project<d><<<rows,threads,0,stream>>>(data,x,y,rows,cols,nullptr,nullptr,0,base,mode); break
    switch(depth){ MB_CASE(1); MB_CASE(2); MB_CASE(3); MB_CASE(4); }
#undef MB_CASE
  }
  return int(cudaGetLastError());
}
#else
#ifndef HARPQ_MC1_ONLY
extern "C" int hq_anchor_mixed_pages(const unsigned char* base,size_t bytes,
                                      const unsigned char* pages,size_t nbytes,const int* slots,
                                      const float* x,float* y,int rows,int cols,cudaStream_t stream) {
  if(!base || !pages || !slots || !x || !y || rows<128 || rows>65536 || rows%128 || cols!=4096 ||
     bytes!=size_t(rows/128)*cols*66 || !nbytes || nbytes%4096 || nbytes/4096>size_t(rows/4) ||
     reinterpret_cast<uintptr_t>(base)%2 || reinterpret_cast<uintptr_t>(x)%alignof(float4) ||
     reinterpret_cast<uintptr_t>(slots)%alignof(int) || reinterpret_cast<uintptr_t>(y)%alignof(float))
    return int(cudaErrorInvalidValue);
  project<5><<<rows,threads,0,stream>>>(base,x,y,rows,cols,pages,slots,int(nbytes/4096));
  return int(cudaGetLastError());
}

#define HARPQ_PROJECTION hq_anchor_project
constexpr bool cell_wire=false;
#else
#define HARPQ_PROJECTION hq_mc1_project
constexpr bool cell_wire=true;
#endif

extern "C" int HARPQ_PROJECTION(const unsigned char* compact,size_t bytes,const float* x,float* y,
                                 int rows,int cols,int depth,int tokens,cudaStream_t stream) {
  if(!compact || !x || !y || rows<=0 || cols<=0 || rows>65536 || cols>65536 ||
     rows%128 || cols%128 || depth<1 || depth>4 || tokens<1 || tokens>1024 ||
     reinterpret_cast<uintptr_t>(x)%alignof(float4) || reinterpret_cast<uintptr_t>(compact)%2 ||
     bytes!=size_t(rows/128)*cols*(34+32*(depth-1))) return int(cudaErrorInvalidValue);
  const dim3 grid(rows,tokens);
  switch(depth) {
    case 1: project<1,cell_wire><<<grid,threads,0,stream>>>(compact,x,y,rows,cols);break;
    case 2: project<2,cell_wire><<<grid,threads,0,stream>>>(compact,x,y,rows,cols);break;
    case 3: project<3,cell_wire><<<grid,threads,0,stream>>>(compact,x,y,rows,cols);break;
    case 4: project<4,cell_wire><<<grid,threads,0,stream>>>(compact,x,y,rows,cols);break;
  }
  return int(cudaGetLastError());
}
#endif
