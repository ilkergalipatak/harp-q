// Test/qualification oracle for the exact packed values consumed inside the new GPU kernel.
#include "../native/src/mc1_band_word.hpp"
#include <cmath>

extern "C" int hq_mbl1_host_decode(const unsigned char* p,std::size_t pn,
    const unsigned char* b,std::size_t bn,int rows,int cols,int d,int r,float* out) {
    if(!p||!out||(bn&&!b)||!mbl1::geometry(rows,cols,d,pn,bn)||r<0||r>=rows)return 1;
    const int count=bn?int((bn-4096)/(rows*16u)):0;
    const auto* base=p+std::size_t(r/128)*34*cols;
    for(int k=0;k<cols/4;++k){
        const auto w=mbl1::get(p,b,count,rows,cols,d,r,k);
        if(!w.depth)return 2;
        const unsigned off=2*((r%128)*(cols/128)+k/32), half=base[off]+256u*base[off+1];
        const unsigned ex=half>>10, f=half&1023u;
        if(ex>=31)return 3; // serialized scales must be finite and nonnegative
        const float scale=ex?std::ldexp(float(1024+f),int(ex)-25):std::ldexp(float(f),-24);
        for(int j=0;j<4;++j)out[4*k+j]=scale*mbl1::signed_magnitude(w,j);
    }
    return 0;
}
