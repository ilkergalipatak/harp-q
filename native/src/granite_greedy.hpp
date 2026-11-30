#pragma once
#include <cmath>
#include <stdexcept>

namespace gn {
// Match first-argmax on an entire finite native score row, including ties.
inline int greedy_id(const float* scores,int vocab){
    if(!scores || vocab<=0)throw std::runtime_error("empty native score row");
    int best=0;
    for(int i=0;i<vocab;++i){
        if(!std::isfinite(scores[i]))throw std::runtime_error("nonfinite native scores");
        if(scores[i]>scores[best])best=i;
    }
    return best;
}
}
