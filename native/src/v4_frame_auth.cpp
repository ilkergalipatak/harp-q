// Linux/x86 WSL research backend. Immutable role slab; no reads or cache writes.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <nmmintrin.h>
extern "C" unsigned char* SHA256(const unsigned char*,std::size_t,unsigned char*);
namespace {
using B=unsigned char;
constexpr int frame=35*4096,body=34*4096,header=152;
std::uint32_t u32(const B* p){std::uint32_t x;std::memcpy(&x,p,4);return x;}
std::uint32_t crc32c(const B* p){
    std::uint64_t c=0xffffffffu;
    for(int i=0;i<body;i+=8){std::uint64_t x;std::memcpy(&x,p+i,8);c=_mm_crc32_u64(c,x);}
    return ~std::uint32_t(c);
}
bool digest(const B* p,int n,const B* required){
    B buf[32];return SHA256(p,n,buf)!=nullptr && std::memcmp(buf,required,32)==0;
}
}
extern "C" int hq_v4_validate(const B* slab,std::size_t nbytes,const std::int32_t* indices,int count,
                               const B* pins,std::size_t np,const B* name,const B* book,int up,int workers){
    if(!slab||!indices||!pins||!name||!book||np!=112*3*32||count<1||count>72||
       (up!=0&&up!=1)||(up&&count>20)||(workers!=1&&workers!=4)||nbytes!=std::size_t(count)*frame)return -1;
    for(int i=0;i<count;++i){
        int p=indices[i];if(p<0||p>=448||(i&&p<=indices[i-1])||
             (up ? p%4!=0 : (p%4!=1&&p%4!=2)))return -1;
    }
    int bad=0;
    #pragma omp parallel for if(workers>1) num_threads(workers) schedule(static) reduction(|:bad)
    for(int i=0;i<count;++i){
        int p=indices[i],k=p/4,t=up?1:p%4;
        const B* f=slab+std::size_t(i)*frame;const B* ref=pins+(3*k+t)*32;
        bool ok=std::memcmp(f,"HQV40001",8)==0 && u32(f+8)==std::uint32_t(up?128*k:0) &&
            u32(f+12)==std::uint32_t(up?0:k) && u32(f+16)==std::uint32_t(t) &&
            std::memcmp(f+20,name,32)==0 && std::memcmp(f+52,book,32)==0 &&
            std::memcmp(f+84,ref-32,32)==0 && digest(f,frame,ref) &&
            digest(f+header,body,f+116) && crc32c(f+header)==u32(f+148) &&
            std::all_of(f+header+body,f+frame,[](B v){return v==0;});
        bad|=int(!ok);
    }
    return bad; // 1: let the serial decoder recover the longest valid prefix
}
