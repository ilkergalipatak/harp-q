#pragma once
#include <cstddef>
#include <cstdint>

// Shared between the CUDA GEMV and a host probe tested against NumPy MC1 decoding.
namespace mbl1 {
#ifdef __CUDACC__
#define MBL_FN __host__ __device__ __forceinline__
#else
#define MBL_FN inline
#endif
using byte = unsigned char;
MBL_FN bool geometry(int rows,int cols,int d,std::size_t prefix,std::size_t leaf) {
    if(rows<256||rows>4096||rows%256||cols<128||cols>14336||cols%128||(d!=3&&d!=4))return false;
    const std::size_t band=std::size_t(rows)*16;
    return prefix==std::size_t(rows/128)*cols*(34+32*(d-2)) &&
           (leaf==0 || (leaf>4096 && (leaf-4096)%band==0 && (leaf-4096)/band<=std::size_t(cols/64)));
}
struct Word { unsigned hi,lo,fine,finer; int depth; };
MBL_FN Word get(const byte* prefix,const byte* leaf,int count,int rows,int cols,int d,int r,int k) {
    const std::size_t row_words=cols/4, pos=r*row_words+k;
    const byte* base=prefix+std::size_t(r/128)*cols*34;
    const byte* low=prefix+std::size_t(rows/128)*cols*34;
    Word w{base[2*cols+(r%128)*row_words+k],low[pos],0,0,d-1};
    if(d==4)w.fine=low[rows*row_words+pos]; // mandatory W6 ancestor
    if(count==0)return w;
    const byte* p=leaf+4*(k/16);
    const std::uint32_t slot=p[0]|(unsigned(p[1])<<8)|(unsigned(p[2])<<16)|(unsigned(p[3])<<24);
    if(slot==0xffffffffu)return w;
    if(slot>=unsigned(count)){w.depth=0;return w;}
    unsigned tail=leaf[4096+(std::size_t(slot)*rows+r)*16+k%16];
    if(d==3)w.fine=tail;else w.finer=tail;
    w.depth=d;return w;
}
MBL_FN float signed_magnitude(Word w,int j) {
    const unsigned s=2*j, hi=(w.hi>>s)&3, q=(hi&1)*4+((w.lo>>s)&3);
    float m=float(q);
    if(w.depth>=3){
        int digit=(w.fine>>s)&3, bins=4;
        if(w.depth==4){digit=digit*4+int((w.finer>>s)&3);bins=16;}
        const float left=q==0?0.f:m-.5f, right=q==7?7.f:m+.5f;
        if((q!=0||digit!=0)&&(q!=7||digit!=bins-1))m=left+(digit+.5f)*((right-left)/bins);
    }
    return (hi&2)?-m:m;
}
// First 8 FP16 values decode missing W6 leaves; next 32 decode missing W8 leaves.
MBL_FN int fallback_index(Word w,int requested,int j){
    if(w.depth!=requested-1)return -1;
    const unsigned s=2*j,q=((w.hi>>s)&1u)*4+((w.lo>>s)&3u);
    return requested==3?int(q):int(8+4*q+((w.fine>>s)&3u));
}
#undef MBL_FN
}
