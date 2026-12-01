#pragma once
#include <array>
#include <stdexcept>
namespace gn {
struct ReadyExpert {int slot[2]={-1,-1},depth[2]={0,0};};
inline std::array<ReadyExpert,32> ready_experts(const int (&ids)[2][8]){
    std::array<ReadyExpert,32> out{};
    for(int lane=0;lane<2;++lane){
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
