#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using B = std::uint8_t;
extern "C" int hq_anchor_enc(const B*, std::size_t, B*, std::size_t);
extern "C" int hq_anchor_dec(const B*, std::size_t, const B*, std::size_t, B*);
extern "C" int hq_anchor_dec_lut(const B*, std::size_t, const B*, std::size_t, B*);

int main() {
    std::mt19937 rng(91451);
    for (std::size_t n : {1, 17, 513, 524288}) {
        std::vector<B> ctx(n), truth(n), old(n), found(n), wire(2*n+64);
        for (std::size_t j=0; j<n; ++j) {
            ctx[j] = rng()%4;
            truth[j] = (ctx[j]<<2) | ((j%3==0 || ctx[j]==1) ? (rng()%4) : ctx[j]);
        }
        const int len=hq_anchor_enc(truth.data(),n,wire.data(),wire.size());
        if (len<36) return 1;
        auto compare = [&](std::size_t bytes, bool valid) {
            int a=hq_anchor_dec(ctx.data(),n,wire.data(),bytes,old.data());
            int b=hq_anchor_dec_lut(ctx.data(),n,wire.data(),bytes,found.data());
            return a==b && (valid ? a==0 && old==truth && found==truth : a!=0);
        };
        if (!compare(len,true) || !compare(len-1,false) || !compare(len+1,false)) return 2;
        ctx.back()=4;
        if (!compare(len,false)) return 3;
        ctx.back()=truth.back()>>2;
        const auto saved=wire;
        wire[0]=wire[1]=0;
        if (!compare(len,false)) return 4;
        wire=saved;wire[0]=0x00;wire[1]=0x10;  // Positive but overflowing row sum.
        if (!compare(len,false)) return 5;
        wire=saved;std::fill(wire.begin()+32,wire.begin()+36,0);
        if (!compare(len,false)) return 6;
    }
    std::puts("rANS lookup matches original and known digits");
}
