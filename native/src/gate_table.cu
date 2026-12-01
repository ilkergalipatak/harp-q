// HQGT0001: each warp reads one compact row, accumulates one FP32 output and
// never materializes a dense weight matrix. The caller admits packet ancestry.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
template<int depth>
__global__ void gate(const unsigned char* data, const __half* table, const float* x,
                     float* y, int rows, int cols) {
  const int lane = threadIdx.x % 32, row = blockIdx.x*4 + threadIdx.x/32;
  const int token = blockIdx.y, subrow = row%128, words = cols/4;
  const size_t span = size_t(rows)*words;
  const auto* stripe = data + size_t(row/128)*34*cols;
  const auto* high = stripe + 2*cols + subrow*words;
  const auto* res = data + (depth>=2 ? size_t(rows/128)*34*cols + size_t(row)*words : 0);
  const auto* scales = reinterpret_cast<const __half*>(stripe) + subrow*(cols/128);
  const auto* input = reinterpret_cast<const float4*>(x + size_t(token)*cols);
  float sum = 0.f;
  for (int k=lane; k<words; k+=32) {
    const unsigned hi = high[k];
    unsigned lo=0, fine=0, finer=0;
    if constexpr (depth>=2) lo = res[k];
    if constexpr (depth>=3) fine = res[span+k];
    if constexpr (depth==4) finer = res[2*span+k];
    const float scale = __half2float(scales[k/32]);
    const float4 v = input[k];
    const float a[4] = {v.x,v.y,v.z,v.w};
    #pragma unroll
    for (int j=0; j<4; ++j) {
      const int shift=2*j, top=(hi>>shift)&3;
      const int anchor=4*(top&1) + (depth==1 ? 1 : int((lo>>shift)&3));
      float mag=float(anchor);
      if constexpr (depth>=3) {
        const int p=(fine>>shift)&3;
        const int idx=depth==3 ? p : 4 + 4*p + int((finer>>shift)&3);
        mag=__half2float(table[20*anchor+idx]);
      }
      sum=fmaf(a[j], ((top&2) ? -scale : scale)*mag, sum);
    }
  }
  for (int step=16; step; step/=2) sum+=__shfl_down_sync(0xffffffffu,sum,step);
  if (!lane) y[size_t(token)*rows+row]=sum;
}
}

extern "C" int hq_gate_table_project(const unsigned char* compact, size_t bytes,
  const __half* table, size_t table_bytes, const float* x, float* y,
  int rows, int cols, int depth, int tokens, cudaStream_t stream) {
  if (!compact || !x || !y || rows<=0 || rows>65536 || cols<=0 || cols>65536 ||
      rows%128 || cols%128 || depth<1 || depth>4 || tokens<1 || tokens>1024 ||
      reinterpret_cast<uintptr_t>(compact)%2 || reinterpret_cast<uintptr_t>(x)%16 ||
      reinterpret_cast<uintptr_t>(y)%4 ||
      bytes!=size_t(rows/128)*cols*(34+32*(depth-1)) ||
      (depth>=3 ? (!table || table_bytes!=320 || reinterpret_cast<uintptr_t>(table)%2)
                : (table!=nullptr || table_bytes!=0))) return int(cudaErrorInvalidValue);
  const dim3 grid(rows/4,tokens);
  switch (depth) {
#define HQGT_CASE(d) case d: gate<d><<<grid,128,0,stream>>>(compact,table,x,y,rows,cols); break
    HQGT_CASE(1); HQGT_CASE(2); HQGT_CASE(3); HQGT_CASE(4);
#undef HQGT_CASE
  }
  return int(cudaGetLastError());
}
