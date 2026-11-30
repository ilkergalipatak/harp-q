// Separate Linux reader regression. No score, routing, or timing evidence.
#include "granite_packets.hpp"

int main(int argc,char** argv)try{
    if(argc!=4)return 2;
    gn::Reader pack(argv[1],argv[2]),absent(argv[1],argv[3]);
    for(int p=0;p<2;++p){
        auto base=pack.load(0,0,p,3),full=pack.load(0,0,p,4);
        auto suffix=pack.extend_w6(0,0,p,base.w6);
        gn::need(base.depth==3 && full.depth==4 && base.w6==full.w6 && suffix.depth==4,"parent depth");
        base.body.insert(base.body.end(),suffix.body.begin(),suffix.body.end());
        gn::need(base.body==full.body && base.file+suffix.file==full.file,"split prefix differs");
        auto fallback=absent.extend_w6(0,0,p,base.w6);
        gn::need(fallback.depth==3 && !fallback.file && fallback.body.empty(),"missing optional suffix");
        auto wrong=base.w6;wrong[7][0]^=1;
        bool rejected=false;
        try{pack.extend_w6(0,0,p,wrong);}catch(const std::runtime_error& e){
            rejected=std::string(e.what()).find("frame authenticity")==0;
        }
        gn::need(rejected,"incorrect retained parent accepted");
    }
    std::puts("input/output: split equals whole; absent W8 falls back; mismatched W6 parent rejected");
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 3;}
