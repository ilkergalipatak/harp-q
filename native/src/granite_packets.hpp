// HQRG3201 study reader. Only a selected logical matrix can cause an open.
#pragma once
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <nmmintrin.h>

namespace gn {
using Byte=unsigned char;
using Hash=std::array<Byte,32>;
extern "C" unsigned char* SHA256(const unsigned char*,size_t,unsigned char*);
inline void need(bool ok,const std::string& why){if(!ok)throw std::runtime_error(why);}
inline Hash sha(const void* p,size_t n){Hash h{};need(SHA256(static_cast<const Byte*>(p),n,h.data())!=nullptr,"sha");return h;}
inline std::string hex(const Hash& h){
    const char* d="0123456789abcdef";std::string s;for(auto b:h){s+=d[b>>4];s+=d[b&15];}return s;
}
inline std::vector<Byte> small(const std::string& path,size_t limit,const std::string& pin){
    std::ifstream f(path,std::ios::binary|std::ios::ate);auto n=f.tellg();
    need(n>0 && size_t(n)<=limit,"invalid input "+path);std::vector<Byte> v(static_cast<size_t>(n));
    f.seekg(0);need(bool(f.read(reinterpret_cast<char*>(v.data()),n)) && hex(sha(v.data(),v.size()))==pin,"unsealed "+path);return v;
}
inline std::string matrix(int l,int e,int p){
    need(l>=0 && l<24 && e>=0 && e<32 && (p==0||p==1),"invalid identity");
    char n[40];std::snprintf(n,sizeof(n),"l%02d_e%02d_%s",l,e,p?"output":"input");return n;
}
inline uint32_t u32(const Byte* p){uint32_t x;std::memcpy(&x,p,4);return x;}
inline uint32_t crc(const Byte* p,int n){
    uint64_t v=0xffffffffu;for(int j=0;j<n;j+=8){uint64_t x;std::memcpy(&x,p+j,8);v=_mm_crc32_u64(v,x);}return uint32_t(v)^0xffffffffu;
}
using Parents=std::array<Hash,8>;
struct Projection {int depth=0;size_t file=0;std::vector<Byte> body;Parents w6{};};
struct Reader {
    static constexpr int hdr=120;
    std::map<std::string,std::array<std::string,4>> index;
    std::string root;
    std::unique_ptr<Byte,decltype(&std::free)> raw{nullptr,&std::free};
    Reader(const std::string& idx,const std::string& pack):root(pack){
        auto v=small(idx,600000,"9666edfb9cb5d49f72fe625547fe69d09432165c1d02a1df6641c01a1622951d");
        std::istringstream in(std::string(v.begin(),v.end()));std::string name,extra;
        for(int l=0;l<24;++l)for(int e=0;e<32;++e)for(int p=0;p<2;++p){
            need(bool(in>>name)&&name==matrix(l,e,p),"index order");for(auto& s:index[name])need(bool(in>>s)&&s.size()==64,"stage pin");
        }need(!(in>>extra),"index tail");
        void* ptr=nullptr;need(!posix_memalign(&ptr,4096,8*45056),"stage buffer");raw.reset(static_cast<Byte*>(ptr));
    }
    Projection load(int l,int e,int p,int depth){
        return range(l,e,p,0,depth,{});
    }
    Projection extend_w6(int l,int e,int p,const Parents& w6){
        return range(l,e,p,3,4,w6);
    }
private:
    Projection range(int l,int e,int p,int start,int depth,Parents parent){
        const auto name=matrix(l,e,p);const auto id=sha(name.data(),name.size());const int cols=p?512:1024;
        need(depth>=1&&depth<=4,"precision");Projection r;r.depth=start;
        for(int s=start;s<depth;++s){
            auto path=root+"/"+name+"."+std::to_string(s);
            int fd=open(path.c_str(),O_RDONLY|O_DIRECT|O_NOFOLLOW|O_CLOEXEC);
            if(fd<0 && errno==ENOENT && s>0)break;
            need(fd>=0,"stage open "+path);struct stat st{};
            int b=cols*(s?32:40),f=(hdr+b+4095)/4096*4096,n=8*f;
            bool ok=!fstat(fd,&st)&&S_ISREG(st.st_mode)&&st.st_size==n&&pread(fd,raw.get(),n,0)==n;
            int rc=close(fd);need(ok&&!rc,"stage length/read "+path);
            need(hex(sha(raw.get(),n))==index.at(name)[s],"stage digest "+path);
            for(int j=0;j<8;++j){
                auto h=raw.get()+j*f,a=h+hdr;auto body=sha(a,b);
                need(!std::memcmp(h,"HQRG3201",8)&&u32(h+8)==unsigned(j*128)&&u32(h+12)==unsigned(cols)&&u32(h+16)==unsigned(s)
                     && !std::memcmp(h+20,id.data(),32)&&!std::memcmp(h+52,parent[j].data(),32)&&!std::memcmp(h+84,body.data(),32)
                     && u32(h+116)==crc(a,b)&&std::all_of(a+b,h+f,[](Byte z){return !z;}),"frame authenticity "+path);
                parent[j]=sha(h,f);r.body.insert(r.body.end(),a,a+b);
            }
            if(s==2)r.w6=parent;
            ++r.depth;r.file+=n;
        }
        return r;
    }
};
}
