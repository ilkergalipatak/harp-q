#include "../src/ready_experts.hpp"
int main() {
    const int r[2][8]={{7,6,5,4,3,2,1,0},{15,7,6,5,4,3,2,1}};
    auto q=gn::ready_experts(r);
    if(q[6].depth[0]!=4 || q[6].depth[1]!=3 || q[6].slot[0]!=6 || q[6].slot[1]!=5
       || q[15].depth[0] || q[15].slot[1]!=7 || q[8].depth[0] || q[8].depth[1])return 1;
    if(gn::ready_depth(4,3)!=3 || gn::ready_depth(3,4)!=3 || gn::ready_depth(4,1)!=1)return 3;
    try{gn::ready_depth(4,0);return 4;}catch(const std::invalid_argument&){}
    int bad[2][8]={};
    try{gn::ready_experts(bad);}catch(const std::invalid_argument&){return 0;}
    return 2;
}
