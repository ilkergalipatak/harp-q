#include <cuda_runtime.h>
#include "base_inflate.hpp"

namespace {
__global__ void decode(const unsigned char* blob, unsigned bytes, const unsigned* offsets,
                       unsigned char* output, unsigned total, unsigned* status, unsigned blocks) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=blocks) return;
    unsigned start=offsets[i], end=offsets[i+1];
    status[i]=0;
    if (start>end || end>bytes || end-start<4 || (!i && start) || (i+1==blocks && end!=bytes)) return;
    const unsigned char* p=blob+start;
    unsigned word=unsigned(p[0]) | (unsigned(p[1])<<8) | (unsigned(p[2])<<16) | (unsigned(p[3])<<24);
    unsigned len=end-start-4, size=min(65536u,total-i*65536u);
    if ((word&0x7fffffffu)!=len) return;
    unsigned char* out=output+i*65536u;
    if (word>>31) {
        if (len!=size) return;
        for (unsigned j=0;j<size;++j) out[j]=p[j+4];
        status[i]=1;
    } else if (len<=65560) status[i]=base_wire::inflate(p+4,int(len),out,int(size));
}
}

extern "C" int harpq_base_inflate(const unsigned char* blob, unsigned bytes, const unsigned* offsets,
                                  unsigned char* out, unsigned size, unsigned* status, cudaStream_t stream) {
    if (!blob || !offsets || !out || !status || !bytes || !size || size>32u*1024u*1024u)
        return int(cudaErrorInvalidValue);
    unsigned n=(size+65535u)/65536u;
    decode<<<(n+31)/32,32,0,stream>>>(blob,bytes,offsets,out,size,status,n);
    return int(cudaGetLastError());
}
