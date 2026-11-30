#include "granite_attention32.cuh"
extern "C" void compact_bmm(bool qk,void* m,void* v,void* out,int n){
    using namespace granite32;
    product<true>(qk,static_cast<B*>(m),static_cast<B*>(v),static_cast<B*>(out),n);
}
