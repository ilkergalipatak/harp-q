// Compile-time diagnostic for the single-submitter/default-stream extent path only.
#pragma once
#ifdef HARPQ_GRANITE_TERMINAL_WAIT
#include <cuda.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>
namespace gnwait {
using Ns=long long;
inline Ns now(){return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now().time_since_epoch()).count();}
inline int idle(){
    auto rc=cuStreamQuery(nullptr);
    if(rc==CUDA_SUCCESS)return 1;
    if(rc==CUDA_ERROR_NOT_READY)return 0;
    throw std::runtime_error("terminal wait stream query");
}
struct Read {int l,e,p,start,offset,n,before,after; Ns a,b,c,d;};
inline std::array<Read,4> records{};
inline int used=0,position=-1;
inline Read* active=nullptr;
inline void begin_step(int pos){used=0;position=pos;active=nullptr;}
template<class F> int extent(int l,int e,int p,int start,int depth,F read){
    if(position<16 || l!=23 || depth!=4)return read();
    if(used==4 || active)throw std::runtime_error("unexpected terminal wait call");
    auto& row=records[used++];row={l,e,p,start};active=&row;
    row.before=idle();row.a=now();
    int result=read();
    row.d=now();row.after=idle();active=nullptr;
    return result;
}
inline void flush(int q){
    if(used!=(position>=16?4:0))throw std::runtime_error("incomplete terminal wait calls");
    for(int i=0;i<used;++i){auto& r=records[i];
        std::fprintf(stderr,"GNWAIT %d %d %d %d %d %d %d %d %d %d %lld %lld %lld %lld\n",
            q,position,r.l,r.e,r.p,r.start,r.offset,r.n,r.before,r.after,r.a,r.b,r.c,r.d);
    }
}
}
#endif
