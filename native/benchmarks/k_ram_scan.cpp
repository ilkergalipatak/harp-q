// Research read-only comparator: stream *all* bytes of each real FFN payload.
#include <cstdint>
#include <cstring>
#include <omp.h>
extern "C" int hq_scan(const unsigned char* bytes, std::size_t size, int workers, uint64_t* out) {
    if (!bytes || !size || !out || (workers!=8 && workers!=16)) return 0;
    uint64_t checksum=0;
    int team=0;
    #pragma omp parallel num_threads(workers) reduction(^:checksum)
    {
        #pragma omp single
        team=omp_get_num_threads();
        #pragma omp for simd schedule(static)
        for (std::size_t i=0;i<size/8;++i) {
            uint64_t word;
            std::memcpy(&word,bytes+8*i,8);
            checksum^=word;
        }
    }
    uint64_t tail=0;
    std::memcpy(&tail,bytes+(size/8)*8,size%8);
    *out=checksum^tail;
    return team;
}
