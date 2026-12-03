// Research-only: a four-symbol byte-rANS stream conditioned on four parent symbols.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {
using U = std::uint32_t;
using B = std::uint8_t;
using Table = std::array<std::array<U,4>,4>;
constexpr U total=4096, lower=1u<<23;
constexpr std::size_t max_digits=1u<<20, header=36;
void put(B* dst,U v,unsigned n){for(unsigned i=0;i<n;++i)dst[i]=B(v>>(8*i));}
U get(const B* src,unsigned n){U v=0;for(unsigned i=0;i<n;++i)v|=U(src[i])<<(8*i);return v;}
}

extern "C" int hq_anchor_enc(const B* q,std::size_t n,B* out,std::size_t cap){
    if(!q||!out||!n||n>max_digits||cap<header||cap>2*max_digits+64)return -1;
    Table count{},freq{},start{};
    for(std::size_t i=0;i<n;++i){if(q[i]>15)return -2;++count[q[i]>>2][q[i]&3];}
    for(unsigned c=0;c<4;++c){
        U m=0,sum=0;for(U v:count[c])m+=v;
        std::array<U,4> rem{};
        for(unsigned s=0;s<4;++s){
            const auto scaled=std::uint64_t(count[c][s])*(total-4);
            freq[c][s]=m?1+U(scaled/m):total/4;rem[s]=m?U(scaled%m):0;sum+=freq[c][s];
        }
        for(;sum<total;++sum){
            auto it=std::max_element(rem.begin(),rem.end());
            ++freq[c][std::size_t(it-rem.begin())];*it=0;
        }
        U cumulative=0;
        for(unsigned s=0;s<4;++s){
            put(out+2*(c*4+s),freq[c][s],2);start[c][s]=cumulative;cumulative+=freq[c][s];
        }
    }
    U x=lower;std::size_t pos=cap;
    for(std::size_t i=n;i-->0;){
        const U c=q[i]>>2,s=q[i]&3,f=freq[c][s];
        while(x>=((lower>>12)<<8)*f){if(pos==header)return -3;out[--pos]=B(x);x>>=8;}
        x=((x/f)<<12)+(x%f)+start[c][s];
    }
    put(out+32,x,4);std::memmove(out+header,out+pos,cap-pos);
    return int(header+cap-pos);
}

extern "C" int hq_anchor_dec(const B* hi,std::size_t n,const B* in,std::size_t bytes,B* q){
    if(!hi||!in||!q||!n||n>max_digits||bytes<header||bytes>2*n+64)return -1;
    Table freq{},start{};
    for(unsigned c=0;c<4;++c){
        U sum=0;for(unsigned s=0;s<4;++s){
            start[c][s]=sum;const U f=get(in+2*(c*4+s),2);
            if(!f||f>total)return -2;
            freq[c][s]=f;sum+=f;
        }
        if(sum!=total)return -2;
    }
    U x=get(in+32,4);std::size_t pos=header;
    if(x<lower||x>=lower*256u)return -3;
    for(std::size_t i=0;i<n;++i){
        const U c=hi[i],slot=x&(total-1);
        if(c>=4)return -4;
        unsigned s=0;while(s<3 && start[c][s+1]<=slot)++s;
        q[i]=B((c<<2)|s);
        x=freq[c][s]*(x>>12)+slot-start[c][s];
        while(x<lower){if(pos==bytes)return -5;x=(x<<8)|in[pos++];}
    }
    return pos==bytes && x==lower?0:-6;
}
