// Optional Linux research adapter for the pinned b6000 ggml CPU ABI. No model file access.
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <array>
#include <cstdint>
#include <cstring>
#ifndef HARPQ_HOST_WORKERS
#define HARPQ_HOST_WORKERS 8
#endif
static_assert(HARPQ_HOST_WORKERS==8 || HARPQ_HOST_WORKERS==16, "unqualified CPU team size");

// Rebuild one GGML row in thread-private scratch, not a second model cache.
static inline void block(int k, int depth, const uint8_t *a, const uint8_t *b,
                         const uint8_t *c, uint8_t *dst) {
    const bool q4 = k == 4;
    if (q4) std::memcpy(dst, a, 16);
    else std::memcpy(dst + 128, a, 82);
    auto *q = q4 ? dst + 16 : dst;
    if (!q4 && depth == 1) { std::memset(q, 0x88, 128); return; }
    const auto *hi = q4 ? a + 16 : b;
    const auto *lo = q4 ? b : c;
    for (int j=0; j<64; ++j) {
        const int h=hi[j], l=lo ? lo[j] : 0xaa;
        q[2*j]   = ((h & 0x33)<<2) | (l & 0x33);
        q[2*j+1] = (h & 0xcc) | ((l>>2) & 0x33);
    }
}

extern "C" void hq_host_init() { ggml_cpu_init(); }

static int dot(int k,int depth,int rows,int cols,int q8,
               const uint8_t *a,const uint8_t *b,const uint8_t *c,
               const float *x,float *y,const uint8_t *resident) {
    if ((k!=4 && k!=6) || depth<1 || depth>(k==4?2:3) || rows<=0 || rows>65536 ||
        cols<=0 || cols>16384 || cols%256 || !x || !y || q8<0 || q8>2) return 1;
    if (resident ? (depth!=(k==4?2:3) || a || b || c) :
        (!a || (b!=nullptr)!=(depth>=2) || (c!=nullptr)!=(depth==3))) return 1;
    const auto type=k==4 ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K;
    const auto *cpu=ggml_get_type_traits_cpu(type);
    const auto *traits=ggml_get_type_traits(type);
    const int stride=k==4?144:210, w=k==4?80:82, n=cols/256;
    alignas(64) std::array<block_q8_K,64> act, correction;
    if (traits->type_size!=size_t(stride) || traits->blck_size!=256 ||
        !traits->to_float || !cpu->vec_dot || cpu->vec_dot_type!=GGML_TYPE_Q8_K ||
        ggml_row_size(GGML_TYPE_Q8_K, cols)!=n*sizeof(block_q8_K)) return 2;
    if (q8) {
        const auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
        quantize(x,act.data(),cols);
        if (q8==2) {
            alignas(64) float residual[16384];
            for (int j=0;j<cols;++j)
                residual[j]=x[j]-act[j/256].d*float(act[j/256].qs[j%256]);
            quantize(residual,correction.data(),cols);
        }
    }
    #pragma omp parallel num_threads(HARPQ_HOST_WORKERS)
    {
        alignas(64) uint8_t packed[64*210];
        alignas(64) float decoded[16384];
        #pragma omp for schedule(static)
        for (int row=0; row<rows; ++row) {
            const auto *weight=resident ? resident+size_t(row)*n*stride : packed;
            if (!resident) for (int j=0; j<n; ++j) {
                const size_t i=size_t(row)*n+j;
                block(k,depth,a+i*w,b?b+i*64:nullptr,c?c+i*64:nullptr,packed+j*stride);
            }
            if (q8) {
                cpu->vec_dot(cols,y+row,0,weight,0,act.data(),0,1);
                if (q8==2) {
                    float delta;
                    cpu->vec_dot(cols,&delta,0,weight,0,correction.data(),0,1);
                    y[row]+=delta;
                }
            }
            else {
                traits->to_float(weight,decoded,cols);
                float sum=0;
                #pragma omp simd reduction(+:sum)
                for (int j=0; j<cols; ++j) sum+=decoded[j]*x[j];
                y[row]=sum;
            }
        }
    }
    return 0;
}

extern "C" int hq_host_dot(int k,int depth,int rows,int cols,int q8,
                           const uint8_t *a,const uint8_t *b,const uint8_t *c,
                           const float *x,float *y) {
    return dot(k,depth,rows,cols,q8,a,b,c,x,y,nullptr);
}

extern "C" int hq_rows_dot(int k,int rows,int cols,const uint8_t *packed,const float *x,float *y) {
    if (!packed) return 1;
    return dot(k,k==4?2:3,rows,cols,2,nullptr,nullptr,nullptr,x,y,packed);
}

extern "C" int hq_rows_pack(int k,int rows,int cols,const uint8_t *a,const uint8_t *b,
                            const uint8_t *c,uint8_t *out) {
    if ((k!=4 && k!=6) || rows<=0 || rows>65536 || cols<=0 || cols>16384 || cols%256 ||
        !a || !b || (c!=nullptr)!=(k==6) || !out) return 1;
    const int n=rows*(cols/256),stride=k==4?144:210,w=k==4?80:82;
    #pragma omp parallel for num_threads(8) schedule(static)
    for (int i=0;i<n;++i)
        block(k,k==4?2:3,a+size_t(i)*w,b+size_t(i)*64,c?c+size_t(i)*64:nullptr,out+size_t(i)*stride);
    return 0;
}

#ifdef HARPQ_ENABLE_HOST_PAIR
// Independent opt-in symbol: same two dot calls per row, one activation conversion and team.
extern "C" int hq_host_pair(int rows,int cols,const int *k,const int *d,const uint8_t *const *p,
                            const float *x,float *y) {
    if (!k || !d || !p || !x || !y || rows<=0 || rows>65536 || cols<=0 || cols>16384 || cols%256) return 1;
    const int n=cols/256;
    decltype(ggml_get_type_traits_cpu(GGML_TYPE_Q4_K)) cpu[2];
    for (int a=0;a<2;++a) {
        if ((k[a]!=4 && k[a]!=6) || d[a]<1 || d[a]>(k[a]==4?2:3) ||
            !p[a*3] || bool(p[a*3+1])!=(d[a]>=2) || bool(p[a*3+2])!=(d[a]==3)) return 1;
        const auto type=k[a]==4?GGML_TYPE_Q4_K:GGML_TYPE_Q6_K;
        cpu[a]=ggml_get_type_traits_cpu(type);
        if (!cpu[a]->vec_dot || cpu[a]->vec_dot_type!=GGML_TYPE_Q8_K ||
            ggml_row_size(type,cols)!=size_t(n)*(k[a]==4?144:210)) return 2;
    }
    if (ggml_row_size(GGML_TYPE_Q8_K,cols)!=n*sizeof(block_q8_K)) return 2;
    alignas(64) std::array<block_q8_K,64> act, correction;
    alignas(64) float residual[16384];
    const auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    quantize(x,act.data(),cols);
    for (int j=0;j<cols;++j) residual[j]=x[j]-act[j/256].d*float(act[j/256].qs[j%256]);
    quantize(residual,correction.data(),cols);
    #pragma omp parallel num_threads(8)
    {
        alignas(64) uint8_t packed[64*210];
        #pragma omp for schedule(static)
        for (int i=0;i<2*rows;++i) {
            const int a=i/rows,r=i%rows,w=k[a]==4?80:82,stride=k[a]==4?144:210;
            const auto *planes=p+3*a;
            for (int j=0;j<n;++j) {
                const size_t at=size_t(r)*n+j;
                block(k[a],d[a],planes[0]+at*w,planes[1]?planes[1]+at*64:nullptr,
                      planes[2]?planes[2]+at*64:nullptr,packed+j*stride);
            }
            float delta;
            cpu[a]->vec_dot(cols,y+i,0,packed,0,act.data(),0,1);
            cpu[a]->vec_dot(cols,&delta,0,packed,0,correction.data(),0,1);
            y[i]+=delta;
        }
    }
    return 0;
}
#endif
