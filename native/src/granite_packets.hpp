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
#include <utility>
#include <vector>
#include <nmmintrin.h>
#include "granite_phase.hpp"
#include "granite_terminal_wait.hpp"
#include "one_read.hpp"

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
// Indexed in authenticated (layer,expert,stage) order; contains no expert weights.
struct CompactCatalog {
    static constexpr size_t size=40+24*32*4*68;
    std::vector<Byte> bytes;
    void open(const std::string& path){
        bytes=small(path,size,"e3dfb953698fa4e9d248fc7c14ffb6e526995ebba515174b5e32a52e8558a63b");
        need(bytes.size()==size && !memcmp(bytes.data(),"HQGI0001",8),"compact catalog");
    }
    static constexpr int component(int p,int s){return 8*(p?512:1024)*(s?32:40);}
    static constexpr int boundary(int d){return d?8*1536*(40+(d-1)*32):0;}
    const Byte* row(int l,int e,int s)const{return bytes.data()+40+68*((l*32+e)*4+s);}
    Parents token(int l,int e,int p)const{
        Parents t{};std::memcpy(t[0].data(),row(l,e,2)+36,32);t[1][0]=Byte(p+1);return t;
    }
    void verify(const Byte* data,int l,int e,int start,int stop)const{
        for(int s=start;s<stop;++s){
            int n=component(0,s)+component(1,s);const Byte* rec=row(l,e,s);
            need(sha(data,n)==hash_at(rec+4) && crc(data,n)==u32(rec),"compact stage authenticity");
            data+=n;
        }
    }
private:
    static Hash hash_at(const Byte* p){Hash h{};std::memcpy(h.data(),p,32);return h;}
};
struct Reader {
    static constexpr int hdr=120;
    struct Calls {size_t opens=0,reads=0,bytes=0,offsets=0;} calls;
    static constexpr int frame_size(int cols,int stage){
        return (hdr+cols*(stage?32:40)+4095)/4096*4096;
    }
    static constexpr int end(int cols,int depth){
        return depth?8*(frame_size(cols,0)+(depth-1)*frame_size(cols,1)):0;
    }
    std::map<std::string,std::array<std::string,4>> index;
    std::string root;
private:
    std::vector<Byte> trained_frames;
    CompactCatalog compact;
public:
    void use_trained_frames(const std::string& path){
        constexpr size_t bytes=40+24*32*2*4*8*32;
        need(paired && trained_frames.empty(),"certificate requires paired immutable input");
        auto v=small(path,bytes,"c9ca197ff0466c68a4aaf4d40142b8867a1418017041a9e3b2b89700c9fc76d3");
        need(v.size()==bytes && !memcmp(v.data(),"HQGF0001",8),"wrong certificate geometry");
        trained_frames=std::move(v);
    }
    bool extents,paired;
    int active_l=-1,active_e=-1,active_start=0,active_want=0,active_stop=0;
    std::unique_ptr<Byte,decltype(&std::free)> raw{nullptr,&std::free};
    size_t issued=0,consumed=0;
private:
    decltype(raw) spare{nullptr,&std::free};
    bool pending=false;
    std::array<int,4> staged{};
    Calls staged_calls{};
    int staged_stop=0;
    // Destroy/join before freeing anything the worker captures.
    std::unique_ptr<OneRead> worker;
public:
    Reader(const Reader&)=delete;
    Reader& operator=(const Reader&)=delete;
    Reader(const std::string& idx,const std::string& pack,bool joined=false,bool pair=false,bool compact_pair=false):root(pack),extents(joined),paired(pair){
        need(!(extents&&paired),"ambiguous layout");
        if(compact_pair){
            need(paired,"compact mode needs paired reads");compact.open(idx);void* ptr=nullptr;
            need(!posix_memalign(&ptr,4096,CompactCatalog::boundary(4)),"compact buffer");
            raw.reset(static_cast<Byte*>(ptr));return;
        }
        auto v=small(idx,600000,"9666edfb9cb5d49f72fe625547fe69d09432165c1d02a1df6641c01a1622951d");
        std::istringstream in(std::string(v.begin(),v.end()));std::string name,extra;
        for(int l=0;l<24;++l)for(int e=0;e<32;++e)for(int p=0;p<2;++p){
            need(bool(in>>name)&&name==matrix(l,e,p),"index order");for(auto& s:index[name])need(bool(in>>s)&&s.size()==64,"stage pin");
        }need(!(in>>extra),"index tail");
        void* ptr=nullptr;need(!posix_memalign(&ptr,4096,paired?pair_end(4):end(1024,extents?4:1)),"stage buffer");raw.reset(static_cast<Byte*>(ptr));
    }
    static constexpr int pair_end(int depth){return end(1024,depth)+end(512,depth);}
    void enable_ahead(){
#ifdef HARPQ_GRANITE_PHASES
        throw std::logic_error("phase counters require serial input");
#endif
        need(paired && (!trained_frames.empty() || !compact.bytes.empty()) && !worker,"read-ahead requires certified pairs");
        void* ptr=nullptr;need(!posix_memalign(&ptr,4096,compact.bytes.empty()?pair_end(4):CompactCatalog::boundary(4)),"read-ahead slot");
        spare.reset(static_cast<Byte*>(ptr));
        worker=std::make_unique<OneRead>();
    }
    bool ahead()const{return bool(worker);}
private:
    std::string pair_path(int l,int e)const{
        auto m=matrix(l,e,0);
        return root+"/"+(compact.bytes.empty()?m+".hqgp1":m.substr(0,7));
    }
public:
    void stage_pair(int l,int e,int start,int want){
        need(worker && !pending && (start==0||start==3) && start<want && want<=4,"staging request");
        auto path=pair_path(l,e);
        staged={l,e,start,want};
        worker->submit([this,path=std::move(path),start,want]{
            staged_calls={};staged_stop=read_extent(path,0,start,want,spare.get(),staged_calls,!compact.bytes.empty());
        });
        pending=true;++issued;
    }
    // The second projection authenticates its view of the same direct-read window.
    void begin_pair(int l,int e,int start,int want){
        need(paired && (start==0||start==3) && start<want && want<=4,"pair request");
        active_l=-1;
        if(pending){
            need(staged==std::array<int,4>{l,e,start,want},"staged identity");pending=false;
            worker->finish();raw.swap(spare);active_stop=staged_stop;++consumed;
            calls.opens+=staged_calls.opens;calls.reads+=staged_calls.reads;
            calls.bytes+=staged_calls.bytes;calls.offsets+=staged_calls.offsets;
        }else active_stop=read_extent(pair_path(l,e),0,start,want,raw.get(),calls,!compact.bytes.empty());
        // A staged read is not a verified projection: check the entire pair before publication.
        if(!compact.bytes.empty())compact.verify(raw.get(),l,e,start,active_stop);
        active_l=l;active_e=e;active_start=start;active_want=want;
    }
    Projection load(int l,int e,int p,int depth){
        return range(l,e,p,0,depth,{});
    }
    Projection extend_w6(int l,int e,int p,const Parents& w6){
        return range(l,e,p,3,4,w6);
    }
private:
    static bool read_image(int fd,int n,int offset,Byte* dst,Calls& bill){
        GN_SPAN(read);
#ifdef HARPQ_GRANITE_TERMINAL_WAIT
        auto* w=gnwait::active;
        if(w){w->n=n;w->offset=offset;w->b=gnwait::now();}
#endif
        auto result=pread(fd,dst,n,offset);
#ifdef HARPQ_GRANITE_TERMINAL_WAIT
        if(w)w->c=gnwait::now();
#endif
        if(result!=n)return false;
        ++bill.reads;bill.bytes+=n;bill.offsets+=offset;return true;
    }
    static int read_extent(const std::string& path,int cols,int start,int depth,Byte* dst,Calls& bill,bool small_pair=false){
        GN_SPAN(file);
        int fd=open(path.c_str(),O_RDONLY|O_DIRECT|O_NOFOLLOW|O_CLOEXEC);
        // Only a held, already-authenticated prefix can survive a missing backing file.
        if(fd<0 && errno==ENOENT && start>0)return start;
        need(fd>=0,"extent open "+path);++bill.opens;
        struct stat st{};int available=1;
        bool ok=!fstat(fd,&st)&&S_ISREG(st.st_mode);
        auto boundary=[&](int d){return small_pair?CompactCatalog::boundary(d):(cols?end(cols,d):pair_end(d));};
        while(available<=4 && boundary(available)!=st.st_size)++available;
        ok=ok && available<=4;
        int stop=std::min(depth,available),offset=boundary(start);
        if(ok && stop>start)ok=read_image(fd,boundary(stop)-offset,offset,dst,bill);
        int rc=close(fd);need(ok&&!rc,"extent length/read "+path);return stop;
    }
    Projection range(int l,int e,int p,int start,int depth,Parents parent){
        const auto name=matrix(l,e,p);const auto id=sha(name.data(),name.size());const int cols=p?512:1024;
        need(depth>=1&&depth<=4,"precision");Projection r;r.depth=start;
        auto prefix=root+"/"+name+".";
        std::string joined;
        if(paired){
            need(l==active_l && e==active_e && start==active_start && depth==active_want,"pair identity");
            depth=active_stop;
            if(!compact.bytes.empty()){
                const auto w6=compact.token(l,e,p);
                if(start==3)need(parent==w6,"wrong compact W6 parent");
                for(int s=start;s<depth;++s){
                    int n=CompactCatalog::component(p,s);
                    auto component=raw.get()+CompactCatalog::boundary(s)-CompactCatalog::boundary(start)
                        +(p?CompactCatalog::component(0,s):0);
                    r.body.insert(r.body.end(),component,component+n);
                    r.file+=n;++r.depth;if(s==2)r.w6=w6;
                }
                return r;
            }
        }else if(extents){
            joined=prefix+"hqge1";
            auto read=[&]{return read_extent(joined,cols,start,depth,raw.get(),calls);};
#ifdef HARPQ_GRANITE_TERMINAL_WAIT
            depth=gnwait::extent(l,e,p,start,depth,read);
#else
            depth=read();
#endif
        }
        for(int s=start;s<depth;++s){
            auto path=extents?joined:prefix+std::to_string(s);
            int b=cols*(s?32:40),f=frame_size(cols,s),n=8*f;
            auto image=raw.get();
            if(paired)image+=pair_end(s)-pair_end(start)+(p?end(1024,s+1)-end(1024,s):0);
            else if(extents)image+=end(cols,s)-end(cols,start);
            else {
                int fd=open(path.c_str(),O_RDONLY|O_DIRECT|O_NOFOLLOW|O_CLOEXEC);
                if(fd<0 && errno==ENOENT && s>0)break;
                need(fd>=0,"stage open "+path);++calls.opens;struct stat st{};
                bool ok=!fstat(fd,&st)&&S_ISREG(st.st_mode)&&st.st_size==n&&read_image(fd,n,0,raw.get(),calls);
                int rc=close(fd);need(ok&&!rc,"stage length/read "+path);
            }
            GN_SPAN(stage);
            bool sealed=!trained_frames.empty();
            if(!sealed)need(hex(sha(image,n))==index.at(name)[s],"stage digest "+path);
            for(int j=0;j<8;++j){
                auto h=image+j*f,a=h+hdr;
                if(sealed){
                    // Enrollment authenticated the stage, body and padding before pinning these exact bytes.
                    auto link=sha(h,f);
                    size_t slot=((((l*32+e)*2+p)*4+s)*8+j);
                    need(!memcmp(link.data(),trained_frames.data()+40+32*slot,32),"frame seal "+name);
                    need(!memcmp(h+52,parent[j].data(),32),"frame authenticity "+path);
                    parent[j]=link;
                }else{
                    auto body=sha(a,b);
                    need(!memcmp(h+52,parent[j].data(),32)&&!memcmp(h+84,body.data(),32),"frame authenticity "+path);
#ifdef HARPQ_GRANITE_PHASES
                    if(s==3){GN_SPAN(terminal);parent[j]=sha(h,f);}else
#endif
                    {parent[j]=sha(h,f);}
                }
                need(!std::memcmp(h,"HQRG3201",8)&&u32(h+8)==unsigned(j*128)&&u32(h+12)==unsigned(cols)&&u32(h+16)==unsigned(s)
                     && !std::memcmp(h+20,id.data(),32)
                     && u32(h+116)==crc(a,b)&&std::all_of(a+b,h+f,[](Byte z){return !z;}),"frame authenticity "+path);
                {GN_SPAN(copy);r.body.insert(r.body.end(),a,a+b);}
            }
            if(s==2)r.w6=parent;
            ++r.depth;r.file+=n;
        }
        return r;
    }
};
}
