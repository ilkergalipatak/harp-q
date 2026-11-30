// Linux O_DIRECT control against immutable trained stage images. No GPU timings.
#include "granite_packets.hpp"
#include <filesystem>
namespace fs=std::filesystem;

template<class F> void rejects(F f,const std::string& reason){
    try{f();}catch(const std::runtime_error& e){gn::need(std::string(e.what()).find(reason)!=std::string::npos,e.what());return;}
    throw std::runtime_error("accepted "+reason);
}
int main(int argc,char** argv)try{
    if(argc!=5)return 2;
    gn::Reader legacy(argv[1],argv[2]),extent(argv[1],argv[3],true);
    fs::path fixture=argv[4];gn::need(fs::create_directory(fixture),"fixture already exists");
    gn::Reader bad(argv[1],fixture.string(),true);
    for(int p=0;p<2;++p){
        auto file=gn::matrix(0,0,p)+".hqge1";auto path=fixture/file;
        auto load=[&](int d){return bad.load(0,0,p,d);};
        rejects([&]{load(1);},"extent open");
        std::vector<gn::Byte> image;std::array<size_t,5> ends{};
        for(int d=1;d<=4;++d){
            auto a=legacy.calls,b=extent.calls;
            auto x=legacy.load(0,0,p,d),y=extent.load(0,0,p,d);
            gn::need(x.depth==d && y.depth==d && x.body==y.body && x.file==y.file && x.w6==y.w6,"prefix mismatch");
            gn::need(legacy.calls.opens-a.opens==size_t(d) && legacy.calls.reads-a.reads==size_t(d) &&
                     extent.calls.opens-b.opens==1 && extent.calls.reads-b.reads==1 &&
                     extent.calls.bytes-b.bytes==y.file && extent.calls.offsets==b.offsets,"prefix syscalls");
            ends[d]=x.file;
        }
        auto base=extent.load(0,0,p,3);auto before=extent.calls;
        auto suffix=extent.extend_w6(0,0,p,base.w6);
        gn::need(suffix.body==legacy.extend_w6(0,0,p,base.w6).body && extent.calls.reads==before.reads+1 &&
                 extent.calls.offsets==before.offsets+ends[3] && extent.calls.bytes==before.bytes+ends[4]-ends[3],"suffix range");
        auto wrong=base.w6;wrong[0][0]^=1;
        rejects([&]{extent.extend_w6(0,0,p,wrong);},"frame authenticity");
        std::ifstream original(fs::path(argv[3])/file,std::ios::binary);image.resize(ends[4]);
        gn::need(bool(original.read(reinterpret_cast<char*>(image.data()),image.size())),"read test image");
        auto write=[&](size_t n){std::ofstream out(path,std::ios::binary);out.write(reinterpret_cast<char*>(image.data()),n);
                                  out.close();gn::need(bool(out),"write fixture");};
        for(int d=1;d<=3;++d){write(ends[d]);auto x=load(4);
            gn::need(x.depth==d && x.body==legacy.load(0,0,p,d).body && x.file==ends[d],"optional fallback");}
        before=bad.calls;auto missing=bad.extend_w6(0,0,p,base.w6);
        gn::need(missing.depth==3 && missing.body.empty() && bad.calls.reads==before.reads,"absent suffix read");
        write(ends[3]+1);rejects([&]{load(4);},"extent length");
        write(0);rejects([&]{load(1);},"extent length");
        image.back()^=1;write(image.size());
        gn::need(load(3).body==base.body,"unrequested suffix used");
        rejects([&]{load(4);},"stage digest");
        fs::copy_file(fs::path(argv[3])/(gn::matrix(0,1,p)+".hqge1"),path,fs::copy_options::overwrite_existing);
        rejects([&]{load(1);},"stage digest");
        // Lose only our private fixture after this same reader has validated its parent.
        image.back()^=1;write(image.size());auto held=load(3);
        auto parked=fixture/(file+".parked");fs::rename(path,parked);before=bad.calls;
        auto gone=bad.extend_w6(0,0,p,held.w6);
        gn::need(gone.depth==3 && !gone.file && gone.body.empty() && bad.calls.reads==before.reads,
                 "missing backing with resident W6");
        rejects([&]{load(1);},"extent open");
        fs::create_symlink(parked.filename(),path);
        rejects([&]{bad.extend_w6(0,0,p,held.w6);},"extent open");
        std::printf("part=%d four prefixes, exact spans, resident/partial fallback and integrity controls passed\n",p);
    }
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 3;}
