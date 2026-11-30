// Prefill: materialize only the requested projection. No weight or prefix cache.
#include "k_decode.cuh"
using hq_k::Byte;

template<bool Six, int Depth>
__global__ void expand_k(const Byte* base,const Byte* middle,const Byte* tail,float* out) {
    const int block=blockIdx.x,j=threadIdx.x;
    out[size_t(block)*256+j]=hq_k::weight_at<Six,Depth>(base,middle,tail,block,j);
}

extern "C" int hq_k_expand(int bits,int depth,int rows,int cols,const Byte* base,
                           const Byte* middle,const Byte* tail,float* out,cudaStream_t stream) {
    if ((bits!=4 && bits!=6) || depth<1 || depth>(bits==4?2:3) || rows<=0 || rows>65536 ||
        rows%128 || cols<=0 || cols>65536 || cols%256 || !base || !out ||
        bool(middle)!=(depth>=2) || bool(tail)!=(depth==3)) return int(cudaErrorInvalidValue);
    const int n=rows*(cols/256);
    if (bits==4 && depth==1) expand_k<false,1><<<n,256,0,stream>>>(base,middle,tail,out);
    else if (bits==4) expand_k<false,2><<<n,256,0,stream>>>(base,middle,tail,out);
    else if (depth==1) expand_k<true,1><<<n,256,0,stream>>>(base,middle,tail,out);
    else if (depth==2) expand_k<true,2><<<n,256,0,stream>>>(base,middle,tail,out);
    else expand_k<true,3><<<n,256,0,stream>>>(base,middle,tail,out);
    return int(cudaGetLastError());
}
