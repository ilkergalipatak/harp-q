#pragma once
// Bounded reader for authenticated independent zlib records (RFC 1950/1951).
// This deliberately simple shared host/device oracle is not a production inflater.
#ifdef __CUDACC__
#define HARPQ_INFLATE __device__
#else
#define HARPQ_INFLATE inline
#endif

namespace base_wire {
using Byte = unsigned char;
struct Bits {
    const Byte* data;
    int len, pos = 0;
    bool ok = true;
    HARPQ_INFLATE int take(int n) {
        if (pos + n > 8 * len) { ok = false; return 0; }
        int v = 0;
        for (int i = 0; i < n; ++i, ++pos)
            v |= ((data[pos / 8] >> (pos % 8)) & 1) << i;
        return v;
    }
};

struct Tree {
    int count[16], symbols[288];
    HARPQ_INFLATE bool build(const int* widths, int n, bool alphabet = false) {
        int offset[16] = {}, left = 1;
        for (int d = 0; d <= 15; ++d) count[d] = 0;
        for (int i = 0; i < n; ++i) ++count[widths[i]];
        for (int d = 1; d <= 15; ++d) {
            left = left * 2 - count[d];
            if (left < 0) return false;
            if (d < 15) offset[d+1] = offset[d] + count[d];
        }
        if (left && (alphabet || n-count[0] != count[1] || count[1] > 1)) return false;
        for (int i = 0; i < n; ++i) if (widths[i]) symbols[offset[widths[i]]++] = i;
        return true;
    }
    HARPQ_INFLATE int next(Bits& b) const {
        int code = 0, first = 0, base = 0;
        for (int d = 1; d <= 15; ++d) {
            code = code * 2 + b.take(1);
            if (!b.ok) return -1;
            if (code < first + count[d]) return symbols[base + code - first];
            base += count[d]; first = (first + count[d]) * 2;
        }
        return -1;
    }
};

HARPQ_INFLATE bool trees(Bits& b, int type, Tree& lit, Tree& dist) {
    int widths[320], nl = 288, nd = 32;
    if (type == 1) {
        for (int i = 0; i < 288; ++i) widths[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
        for (int i = 288; i < 320; ++i) widths[i] = 5;
    } else {
        nl = 257 + b.take(5); nd = 1 + b.take(5); const int nc = 4 + b.take(4);
        if (!b.ok || nl > 286) return false;
        const int order[] = {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};
        int lens[19] = {}; Tree lengths;
        for (int i = 0; i < nc; ++i) lens[order[i]] = b.take(3);
        if (!lengths.build(lens,19,true)) return false;
        for (int i = 0; i < nl + nd;) {
            int s = lengths.next(b);
            if (s < 0 || (s == 16 && !i)) return false;
            if (s < 16) { widths[i++] = s; continue; }
            int v = s == 16 ? widths[i-1] : 0;
            int repeat = s == 18 ? 11+b.take(7) : 3+b.take(s == 16 ? 2 : 3);
            if (!b.ok || repeat > nl+nd-i) return false;
            while (repeat--) widths[i++] = v;
        }
    }
    return widths[256] && lit.build(widths,nl) && dist.build(widths+nl,nd);
}

HARPQ_INFLATE bool inflate(const Byte* src, int bytes, Byte* out, int size) {
    if (bytes < 8 || bytes > 65560 || size < 1 || size > 65536 || (src[0]&15)!=8 ||
        (src[0]>>4)>7 || (src[1]&32) || (256*src[0]+src[1])%31) return false;
    Bits b{src+2,bytes-6};
    int pos = 0, final = 0, window = 1 << (8+(src[0]>>4));
    while (!final) {
        final = b.take(1); int type = b.take(2);
        if (!b.ok || type==3) return false;
        if (!type) {
            b.pos = (b.pos+7)&~7;
            int n=b.take(16), inv=b.take(16);
            if (!b.ok || (n^inv)!=65535 || n>size-pos || b.pos/8+n>b.len) return false;
            for (int i=0;i<n;++i) out[pos++]=b.data[b.pos/8+i];
            b.pos+=8*n;
            continue;
        }
        Tree lit,dist;
        if (!trees(b,type,lit,dist)) return false;
        for (;;) {
            int sym=lit.next(b);
            if (sym==256) break;
            if (sym<0 || sym>285 || pos>=size) return false;
            if (sym<256) { out[pos++]=Byte(sym); continue; }
            int i=sym-257, extra=i<8?0:i/4-1;
            int n=i==28?258 : i<8?3+i : 3+((4+(i%4))<<extra)+b.take(extra);
            int ds=dist.next(b);
            if (ds<0 || ds>29) return false;
            extra=ds<4?0:ds/2-1;
            int back=ds<4?1+ds:1+((2+(ds%2))<<extra)+b.take(extra);
            if (!b.ok || back>pos || back>window || n>size-pos) return false;
            for (int j=0;j<n;++j,++pos) out[pos]=out[pos-back];
        }
    }
    if (pos!=size || (b.pos+7)/8!=b.len) return false;
    unsigned a=1,s=0;
    for (int i=0;i<size;++i) { a=(a+out[i])%65521u; s=(s+a)%65521u; }
    unsigned tail=0;
    for (int i=bytes-4;i<bytes;++i) tail=(tail<<8)|src[i];
    return ((s<<16)|a)==tail;
}
}  // namespace base_wire
#undef HARPQ_INFLATE
