#pragma once
#include <array>
#include <stdexcept>
namespace gn {
inline int eligible_lanes(int finished,bool serial,bool staggered,int first_position){
    int mask=3^finished;
    return serial || (staggered && first_position<16) ? mask&-mask : mask;
}
struct ReadyExpert {int slot[2]={-1,-1},depth[2]={0,0};};
template<class Apply> inline void acquisitions(const ReadyExpert& use,bool separate,Apply apply){
    if(!use.depth[0] && !use.depth[1])return;
    if(!separate || !use.depth[0] || !use.depth[1]){apply(use);return;}
    for(int j=0;j<2;++j){
        ReadyExpert one;one.slot[j]=use.slot[j];one.depth[j]=use.depth[j];apply(one);
    }
}
inline int ready_depth(int requested,int available){
    if((requested!=3 && requested!=4) || available<1 || available>4)
        throw std::invalid_argument("missing base or unsupported expert prefix");
    return requested<available?requested:available;
}
inline std::array<ReadyExpert,32> ready_experts(const int (&ids)[2][8],int mask=3){
    if(mask<1 || mask>3)throw std::invalid_argument("empty or unknown lanes");
    std::array<ReadyExpert,32> out{};
    for(int lane=0;lane<2;++lane)if(mask&(1<<lane)){
        for(int rank=0;rank<8;++rank){
            int e=ids[lane][rank];
            if(e<0 || e>=32 || out[e].depth[lane])throw std::invalid_argument("invalid routed expert");
            out[e].depth[lane]=rank<2?4:3;
        }
        int k=0;for(auto& use:out)if(use.depth[lane])use.slot[lane]=k++;
    }
    return out;
}
}
