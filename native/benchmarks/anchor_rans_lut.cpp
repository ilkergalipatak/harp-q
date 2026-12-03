// Experimental drop-in decoder for the existing four-symbol gate transport.
#include <array>
#include <cstddef>
#include <cstdint>

extern "C" int hq_anchor_dec_lut(const std::uint8_t* hi, std::size_t n,
                                const std::uint8_t* in, std::size_t bytes,
                                std::uint8_t* q) {
    using U = std::uint32_t;
    constexpr U total=4096, lower=1u<<23;
    constexpr std::size_t header=36, max_digits=1u<<20;
    if (!hi || !in || !q || n==0 || n>max_digits || bytes<header || bytes>2*n+64) return -1;
    std::array<U,4*total> table;
    for (U c=0; c<4; ++c) {
        U freq[4], sum=0;
        for (U s=0; s<4; ++s) {
            const auto p=in+2*(4*c+s);
            freq[s]=U(p[0]) | U(p[1])<<8;
            if (!freq[s] || freq[s]>total) return -2;
            sum+=freq[s];
        }
        if (sum!=total) return -2;
        auto* dest=table.data()+c*total;
        for (U s=0; s<4; ++s)
            for (U offset=0; offset<freq[s]; ++offset)
                *dest++=(freq[s]<<14) | (offset<<2) | s;
    }
    U x=U(in[32]) | U(in[33])<<8 | U(in[34])<<16 | U(in[35])<<24;
    if (x<lower || x>=lower*256u) return -3;
    std::size_t pos=header;
    for (std::size_t i=0; i<n; ++i) {
        U c=hi[i];
        if (c>=4) return -4;
        U entry=table[c*total+(x&(total-1))];
        q[i]=std::uint8_t((c<<2)|(entry&3));
        x=(entry>>14)*(x>>12)+((entry>>2)&(total-1));
        while (x<lower) {
            if (pos==bytes) return -5;
            x=(x<<8)|in[pos++];
        }
    }
    return pos==bytes && x==lower ? 0 : -6;
}
