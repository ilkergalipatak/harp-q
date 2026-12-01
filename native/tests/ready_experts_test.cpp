#include "../src/ready_experts.hpp"
int main() {
    if(gn::eligible_lanes(0,false,true,15)!=1 || gn::eligible_lanes(0,false,true,16)!=3 ||
       gn::eligible_lanes(1,false,true,16)!=2 || gn::eligible_lanes(0,true,false,16)!=1 ||
       gn::eligible_lanes(0,false,false,0)!=3)return 9;
    const int r[2][8]={{7,6,5,4,3,2,1,0},{15,7,6,5,4,3,2,1}};
    auto q=gn::ready_experts(r);
    if(q[6].depth[0]!=4 || q[6].depth[1]!=3 || q[6].slot[0]!=6 || q[6].slot[1]!=5
       || q[15].depth[0] || q[15].slot[1]!=7 || q[8].depth[0] || q[8].depth[1])return 1;
    int calls=0,d0=0,d1=0,s0=-1,s1=-1;
    auto capture=[&](const gn::ReadyExpert& v){
        ++calls;if(v.depth[0]){d0=v.depth[0];s0=v.slot[0];}
        if(v.depth[1]){d1=v.depth[1];s1=v.slot[1];}
    };
    gn::acquisitions(q[8],true,capture);gn::acquisitions(q[6],true,capture);
    if(calls!=2 || d0!=4 || d1!=3 || s0!=6 || s1!=5)return 7;
    gn::acquisitions(q[6],false,capture);if(calls!=3)return 8;
    if(gn::ready_depth(4,3)!=3 || gn::ready_depth(3,4)!=3 || gn::ready_depth(4,1)!=1)return 3;
    auto remaining=gn::ready_experts(r,2);
    if(remaining[0].slot[0]!=-1 || remaining[7].depth[0] || remaining[7].depth[1]!=4)return 5;
    try{gn::ready_experts(r,4);return 6;}catch(const std::invalid_argument&){}
    try{gn::ready_depth(4,0);return 4;}catch(const std::invalid_argument&){}
    int bad[2][8]={};
    try{gn::ready_experts(bad);}catch(const std::invalid_argument&){return 0;}
    return 2;
}
