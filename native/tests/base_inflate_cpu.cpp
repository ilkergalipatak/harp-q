#include "../src/base_inflate.hpp"
extern "C" int base_inflate(const unsigned char* src, int bytes, unsigned char* out, int size) {
    return base_wire::inflate(src,bytes,out,size);
}
