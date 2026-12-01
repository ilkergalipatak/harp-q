// Native direct-read qualification on an owned copy of one trained expert.
#include "granite_packets.hpp"
#include <filesystem>
namespace fs=std::filesystem;
template<class F> static void reject(F fn,const std::string& error){
    try{fn();}catch(const std::runtime_error& e){gn::need(std::string(e.what()).find(error)!=std::string::npos,e.what());return;}
    throw std::runtime_error("unexpected success: "+error);
}
int main(int argc,char** argv)try{
    bool ahead=argc==7 && std::string(argv[6])=="--ahead";
    if(argc!=6 && !ahead)return 2;
    fs::path dir=argv[5];gn::need(fs::create_directory(dir),"fixture exists");
    auto file=dir/"l00_e00";gn::Reader old(argv[1],argv[2]),r(argv[3],dir.string(),false,true,true);
    reject([&]{r.begin_pair(0,0,0,2);},"extent open");
    fs::copy_file(fs::path(argv[4])/"l00_e00",file);
    gn::Parents oldheld[2],held[2];
    for(int d=1;d<=4;++d){
        auto pre=r.calls;r.begin_pair(0,0,0,d);
        for(int p=0;p<2;++p){
            auto x=r.load(0,0,p,d),y=old.load(0,0,p,d);
            gn::need(x.depth==d && x.body==y.body && x.file==x.body.size(),"prefix differs");
            if(d==3){held[p]=x.w6;oldheld[p]=y.w6;}
        }
        gn::need(r.calls.reads-pre.reads==1 && r.calls.bytes-pre.bytes==size_t(gn::CompactCatalog::boundary(d)),"prefix range");
    }
    auto before=r.calls;r.begin_pair(0,0,3,4);
    for(int p=0;p<2;++p)gn::need(r.extend_w6(0,0,p,held[p]).body==old.extend_w6(0,0,p,oldheld[p]).body,"tail");
    gn::need(r.calls.reads-before.reads==1 && r.calls.bytes-before.bytes==393216 && r.calls.offsets-before.offsets==1277952,"suffix range");
    reject([&]{r.extend_w6(0,0,0,held[1]);},"W6 parent");
    auto bad=held[1];bad[0][0]^=1;reject([&]{r.extend_w6(0,0,1,bad);},"W6 parent");
    reject([&]{r.extend_w6(1,0,0,held[0]);},"pair identity");
    auto flip=[&](int off){std::fstream f(file,std::ios::binary|std::ios::in|std::ios::out);char v;
        f.seekg(off);f.get(v);f.seekp(off);f.put(char(v^1));gn::need(bool(f),"flip");};
    int tail=gn::CompactCatalog::boundary(3);flip(tail);r.begin_pair(0,0,0,3);
    reject([&]{r.begin_pair(0,0,3,4);},"authenticity");flip(tail);flip(0);
    reject([&]{r.begin_pair(0,0,0,3);},"authenticity");flip(0);
    if(ahead){
        r.enable_ahead();
        before=r.calls;r.stage_pair(0,0,3,4);
        reject([&]{r.begin_pair(0,1,3,4);},"staged identity");
        r.begin_pair(0,0,3,4);
        for(int p=0;p<2;++p)gn::need(r.extend_w6(0,0,p,held[p]).body==old.extend_w6(0,0,p,oldheld[p]).body,"staged suffix");
        gn::need(r.issued==1 && r.consumed==1 && r.calls.bytes-before.bytes==393216 &&
            r.calls.reads-before.reads==1 && r.calls.offsets-before.offsets==1277952,"staged physical range");
        flip(tail);r.stage_pair(0,0,3,4);reject([&]{r.begin_pair(0,0,3,4);},"authenticity");
        reject([&]{r.extend_w6(0,0,0,held[0]);},"pair identity");flip(tail);
        fs::resize_file(file,tail);r.stage_pair(0,0,0,4);r.begin_pair(0,0,0,4);
        for(int p=0;p<2;++p)gn::need(r.load(0,0,p,4).body==old.load(0,0,p,3).body,"staged fallback");
        before=r.calls;r.stage_pair(0,0,3,4);r.begin_pair(0,0,3,4);
        gn::need(r.extend_w6(0,0,1,held[1]).depth==3 && r.calls.reads==before.reads,"staged held fallback");
    }
    fs::resize_file(file,tail+4096);reject([&]{r.begin_pair(0,0,3,4);},"extent length");
    for(int d=3;d>=1;--d){fs::resize_file(file,gn::CompactCatalog::boundary(d));r.begin_pair(0,0,0,4);
        for(int p=0;p<2;++p)gn::need(r.load(0,0,p,4).body==old.load(0,0,p,d).body,"fallback");}
    fs::rename(file,dir/"unmounted");before=r.calls;r.begin_pair(0,0,3,4);
    gn::need(r.extend_w6(0,0,0,held[0]).depth==3 && r.calls.reads==before.reads,"held fallback");
    std::puts("PASS HQGC0001 four prefixes, held-parent tail range, rejection and fallback");
    if(ahead)std::puts("PASS HQGC0001 selected read-ahead, physical tail, staged corruption and truncation");
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 3;}
