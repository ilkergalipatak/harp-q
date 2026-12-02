// Fixed HQLANE-PAIR-1 ABI. Existing independent packet proofs; no new trust root.
#include <cstddef>
#include <cstdint>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif

using B = unsigned char;
using CRC = std::uint32_t (*)(const B*, std::size_t);
using SHA = B* (*)(const B*, std::size_t, B*);

extern "C" int hq_lane_group(int stage, const B* slab, std::size_t bytes,
                             const B* mid, std::size_t nm, const B* tail, std::size_t nt,
                             int row, int workers, CRC crc, SHA sha) {
    constexpr std::size_t sizes[]{327680,139264,122880};
    if (!slab || !mid || !tail || !crc || !sha || stage<0 || stage>2 ||
        row<0 || row%8 || row>3576 || (workers!=1 && workers!=2) ||
        bytes!=8*sizes[stage] || nm%104 || nt%68 || nm/104!=nt/68 ||
        nm/104<std::size_t(row+8)) return -1;
#ifndef _OPENMP
    if (workers!=1) return -2;
#endif
    int bad=0;
#ifdef _OPENMP
    #pragma omp parallel for if(workers==2) num_threads(workers) schedule(static) reduction(|:bad)
#endif
    for (int j=0;j<8;++j) {
#ifdef _OPENMP
        if (omp_get_num_threads()!=workers) bad|=1;
#endif
        const auto *m=mid+104*(row+j), *t=tail+68*(row+j), *payload=slab+j*sizes[stage];
        const B* expected=stage==2 ? t+4 : m+8+32*stage;
        const B* c=stage==2 ? t : m+4*stage;
        std::uint32_t want=std::uint32_t(c[0])|(std::uint32_t(c[1])<<8)|
                           (std::uint32_t(c[2])<<16)|(std::uint32_t(c[3])<<24);
        B out[32];
        if (std::memcmp(m+8,m+72,32) || (stage==2 && std::memcmp(t+36,m+40,32)) ||
            crc(payload,sizes[stage])!=want || !sha(payload,sizes[stage],out) ||
            std::memcmp(out,expected,32)) bad|=1;
    }
    return bad;
}
