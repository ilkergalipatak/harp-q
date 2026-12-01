// Linux direct-I/O and corruption control on one expert; no synthesis of trained bytes.
#include "granite_packets.hpp"
#include <filesystem>
namespace fs=std::filesystem;
template<class F> void rejects(F f,const char* message){
    try{f();}catch(const std::runtime_error& e){gn::need(std::string(e.what()).find(message)!=std::string::npos,e.what());return;}
    throw std::runtime_error("unexpected acceptance");
}
int main(int argc,char** argv)try{
    if(argc<5 || argc>7 || (argc==7 && std::string(argv[6])!="ahead"))return 2;
    fs::path fixture=argv[4];gn::need(fs::create_directory(fixture),"fixture exists");
    auto file=gn::matrix(0,0,0)+".hqgp1";auto path=fixture/file;
    gn::Reader old(argv[1],argv[2]),r(argv[1],fixture.string(),false,true);
    bool certified=argc>=6,ahead=argc==7;
    if(certified){
        auto bad=fixture/"wrong-table";fs::copy_file(argv[5],bad);
        std::fstream f(bad,std::ios::binary|std::ios::in|std::ios::out);f.put('!');f.close();
        rejects([&]{r.use_trained_frames(bad.string());},"unsealed");
        r.use_trained_frames(argv[5]);
    }
    if(ahead)r.enable_ahead();
    auto start=[&](int have,int want){
        if(ahead){
            r.stage_pair(0,0,have,want);
            rejects([&]{r.begin_pair(0,1,have,want);},"staged identity");
        }
        r.begin_pair(0,0,have,want);
    };
    rejects([&]{start(0,1);},"extent open");
    fs::copy_file(fs::path(argv[3])/file,path);
    gn::Parents held[2];size_t ends[5]{};
    for(int d=1;d<=4;++d){
        auto before=r.calls;start(0,d);
        for(int p=0;p<2;++p){
            auto x=r.load(0,0,p,d),y=old.load(0,0,p,d);
            gn::need(x.depth==d && x.file==y.file && x.body==y.body && x.w6==y.w6,"prefix disagreement");
            if(d==3)held[p]=x.w6;ends[d]+=x.file;
        }
        gn::need(r.calls.opens==before.opens+1 && r.calls.reads==before.reads+1 &&
                 r.calls.bytes-before.bytes==ends[d],"wrong prefix call bill");
    }
    auto before=r.calls;start(3,4);
    for(int p=0;p<2;++p)
        gn::need(r.extend_w6(0,0,p,held[p]).body==old.extend_w6(0,0,p,held[p]).body,"suffix disagreement");
    gn::need(r.calls.reads==before.reads+1 && r.calls.offsets-before.offsets==ends[3] &&
             r.calls.bytes-before.bytes==ends[4]-ends[3],"wrong suffix bill");
    auto wrong=held[1];wrong[3][0]^=1;start(3,4);
    rejects([&]{r.extend_w6(0,0,1,wrong);},"frame authenticity");
    rejects([&]{r.extend_w6(0,1,1,held[1]);},"pair identity");
    if(certified){
        auto flip=[&](int off){
            std::fstream f(path,std::ios::binary|std::ios::in|std::ios::out);
            char a;f.seekg(off);f.get(a);f.seekp(off);f.put(char(a^1));
            gn::need(bool(f),"private fixture mutation");
        };
        // Corrupt the first base frame's header and payload independently.
        for(int off:{0,gn::Reader::hdr}){
            flip(off);start(0,1);rejects([&]{r.load(0,0,0,1);},"frame seal");flip(off);
        }
        int stripe=gn::Reader::frame_size(1024,0);
        auto swap_frames=[&]{
            std::fstream f(path,std::ios::binary|std::ios::in|std::ios::out);
            std::vector<char> a(stripe),b(stripe);
            f.read(a.data(),stripe);f.read(b.data(),stripe);f.seekp(0);
            f.write(b.data(),stripe);f.write(a.data(),stripe);gn::need(bool(f),"private stripe swap");
        };
        swap_frames();start(0,1);rejects([&]{r.load(0,0,0,1);},"frame seal");swap_frames();
    }
    {std::fstream f(path,std::ios::binary|std::ios::in|std::ios::out);
     char c;f.seekg(ends[4]-1);f.get(c);f.seekp(ends[4]-1);f.put(char(c^1));gn::need(bool(f),"fixture corruption");}
    start(0,3);gn::need(r.load(0,0,1,3).depth==3,"unrequested suffix touched");
    start(3,4);rejects([&]{r.extend_w6(0,0,1,held[1]);},certified?"frame seal":"stage digest");
    fs::resize_file(path,ends[3]+4096);rejects([&]{start(0,4);},"extent length");
    for(int d=3;d>=1;--d){
        fs::resize_file(path,ends[d]);start(0,4);
        for(int p=0;p<2;++p)gn::need(r.load(0,0,p,4).body==old.load(0,0,p,d).body,"fallback");
    }
    fs::rename(path,fixture/"parked");before=r.calls;start(3,4);
    gn::need(r.extend_w6(0,0,0,held[0]).depth==3 && r.calls.reads==before.reads,"missing suffix");
    fs::create_symlink("parked",path);rejects([&]{start(3,4);},"extent open");
    if(ahead)gn::need(r.issued>0 && r.consumed+3==r.issued,"completed/error read accounting");
    std::puts("PASS trained W2/W4/W6/W8, suffix, missing, corrupt-parent/data, identity and direct call counts");
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 3;}
