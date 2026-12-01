// Research H2D layout only; the input must have passed original packet authentication.
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {
using u8=std::uint8_t; using u32=std::uint32_t; using u64=std::uint64_t;
void put(u8* p,u32 v){for(int j=0;j<4;++j)p[j]=u8(v>>(8*j));}
u32 get(const u8* p){return u32(p[0])|(u32(p[1])<<8)|(u32(p[2])<<16)|(u32(p[3])<<24);}
struct Tables {
    u8 gather[256]{},spread[16]{},kind[256]{},code[256]{},pair[28]{};
    Tables(){
        for(unsigned x=0;x<256;++x) {
            for(int j=0;j<4;++j) gather[x]|=((x>>(2*j))&1)<<j;
            if(x<16) for(int j=0;j<4;++j) spread[x]|=((x>>j)&1)<<(2*j);
            int c=__builtin_popcount(x);
            kind[x]=c<3?c:3;
            if(c==1)code[x]=__builtin_ctz(x);
            if(c==2){
                int lo=__builtin_ctz(x),hi=__builtin_ctz(x&(x-1));
                code[x]=hi*(hi-1)/2+lo;pair[code[x]]=x;
            }
            if(c>2)code[x]=x;
        }
    }
};
const Tables tables;
constexpr int bits[]={0,3,5,8};
struct Layout {
    size_t w,sc,sign,super,meta,plain,head,bound;
    Layout(unsigned rows,unsigned cols) {
        w=size_t(rows)*cols;sc=w/64;sign=w/8;super=w/1024;meta=40*super;
        plain=sc+w/4;head=4+sc+sign+meta;bound=(head+sign+4)&~size_t(3);
    }
};
bool dims(unsigned r,unsigned c){return r && c && !(r%128) && !(c%128) && r<=65536 && c<=65536;}
}

extern "C" size_t hq_mask_encode(unsigned r,unsigned c,const u8* src,size_t bytes,u8* out,size_t cap,u64* stats) {
    if(!dims(r,c)||!src||!out||!stats)return 0;
    Layout l(r,c);if(bytes!=l.plain||cap<l.bound)return 0;
    std::memset(out,0,l.bound);std::memset(stats,0,5*sizeof(u64));put(out,1);
    u8* signs=out+4+l.sc;u8* descriptors=signs+l.sign;u8* payload=out+l.head;
    size_t p=0;
    for(unsigned stripe=0;stripe<r/128;++stripe){
        const u8* base=src+size_t(stripe)*34*c;
        std::memcpy(out+4+size_t(stripe)*2*c,base,2*c);
        const u8* digits=base+2*c;
        for(unsigned s=0;s<c/8;++s){
            size_t id=size_t(stripe)*(c/8)+s,begin=p;u8* d=descriptors+40*id;put(d,u32(p));
            for(unsigned g=0;g<4;++g){
                d[4+g]=u8(p-begin);u32 a=0,b=0;unsigned bit=0;
                for(unsigned j=0;j<32;++j){
                    unsigned i=s*128+g*32+j;u8 x=digits[2*i],y=digits[2*i+1];
                    u8 m=tables.gather[x]|(tables.gather[y]<<4);
                    signs[id*128+g*32+j]=tables.gather[x>>1]|(tables.gather[y>>1]<<4);
                    unsigned tag=tables.kind[m];++stats[tag];
                    a|=(tag&1u)<<j;b|=(tag>>1)<<j;
                    unsigned v=unsigned(tables.code[m])<<(bit&7);
                    payload[p+bit/8]|=u8(v);payload[p+bit/8+1]|=u8(v>>8);
                    bit+=bits[tag];
                }
                put(d+8+8*g,a);put(d+12+8*g,b);p+=(bit+7)/8;
            }
        }
    }
    stats[4]=p;
    size_t size=(l.head+p+4)&~size_t(3);
    if(size>=4+l.plain){put(out,0);std::memcpy(out+4,src,l.plain);return 4+l.plain;}
    return size;
}

extern "C" int hq_mask_decode(unsigned r,unsigned c,const u8* src,size_t bytes,u8* out,size_t cap) {
    if(!dims(r,c)||!src||!out||bytes<4)return 0;
    Layout l(r,c);if(cap!=l.plain)return 0;
    if(!get(src)){if(bytes!=4+l.plain)return 0;std::memcpy(out,src+4,l.plain);return 1;}
    if(get(src)!=1||bytes<=l.head||bytes>=4+l.plain||bytes%4)return 0;
    const u8* signs=src+4+l.sc;const u8* desc=signs+l.sign;const u8* payload=src+l.head;
    size_t p=0,avail=bytes-l.head;
    for(unsigned stripe=0;stripe<r/128;++stripe){
        u8* base=out+size_t(stripe)*34*c;std::memcpy(base,src+4+size_t(stripe)*2*c,2*c);
        for(unsigned s=0;s<c/8;++s){
            size_t id=size_t(stripe)*(c/8)+s,begin=p;const u8* d=desc+40*id;
            if(get(d)!=p)return 0;
            for(unsigned g=0;g<4;++g){
                u32 a=get(d+8+8*g),b=get(d+12+8*g);
                unsigned nbits=3*__builtin_popcount(a)+5*__builtin_popcount(b),nb=(nbits+7)/8;
                if(d[4+g]!=p-begin||p+nb>=avail || ((nbits&7) && (payload[p+nb-1]>>(nbits&7))))return 0;
                unsigned bit=0;
                for(unsigned j=0;j<32;++j){
                    unsigned tag=((a>>j)&1)|(((b>>j)&1)<<1),v=0;
                    if(tag){
                        unsigned pos=bit/8;
                        v=((unsigned(payload[p+pos])|(unsigned(payload[p+pos+1])<<8))>>(bit&7))&((1u<<bits[tag])-1);
                    }
                    if((tag==2 && v>=28)||(tag==3 && __builtin_popcount(v)<3))return 0;
                    u8 m=tag==0?0:tag==1?u8(1u<<v):tag==2?tables.pair[v]:u8(v);
                    u8 sign=signs[id*128+g*32+j];u8* word=base+2*c+2*(s*128+g*32+j);
                    word[0]=tables.spread[m&15]|(tables.spread[sign&15]<<1);
                    word[1]=tables.spread[m>>4]|(tables.spread[sign>>4]<<1);
                    bit+=bits[tag];
                }
                p+=nb;
            }
        }
    }
    if(bytes!=((l.head+p+4)&~size_t(3)))return 0;
    while(p<avail)if(payload[p++])return 0;
    return 1;
}
