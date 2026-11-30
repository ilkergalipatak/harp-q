// Linked ONLY into the experimental worker executable (no system-wide preloading).
// The pinned ggml CUDA backend imports these three device allocation entry points.
// VMM creation is conservatively charged until process exit, even after unmapping.
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace {
#ifndef HARPQ_GRANITE_CAP_MIB
#define HARPQ_GRANITE_CAP_MIB 640
#endif
constexpr size_t MiB=1u<<20,cap=HARPQ_GRANITE_CAP_MIB*MiB;
static_assert(cap==640*MiB || cap==320*MiB || cap==288*MiB);
struct Ledger {
    std::mutex mu;
    size_t used=0,peak=0,runtime=0,vmm=0,managed=0,rejected=0;
    std::unordered_map<void*,size_t> sizes;
};
Ledger& book(){static auto *p=new Ledger;return *p;}
template<class T> T real(const char *s){
    auto p=dlsym(RTLD_NEXT,s);if(!p) std::abort();return reinterpret_cast<T>(p);
}
bool debit(size_t n) {
    auto &b=book();std::lock_guard<std::mutex> l(b.mu);
    if(n>cap-b.used){b.rejected++;return false;}
    b.used+=n;b.peak=std::max(b.peak,b.used);return true;
}
void refund(size_t n){auto &b=book();std::lock_guard<std::mutex> l(b.mu);b.used-=n;}
void record(void *p,size_t n,bool managed) {
    auto &b=book();std::lock_guard<std::mutex> l(b.mu);
    if(!b.sizes.emplace(p,n).second)std::abort();
    (managed?b.managed:b.runtime)+=n;
}
}

extern "C" cudaError_t cudaMalloc(void **p,size_t n) {
    if(!debit(n)){*p=nullptr;return cudaErrorMemoryAllocation;}
    static auto f=real<decltype(&cudaMalloc)>("cudaMalloc");auto rc=f(p,n);
    if(rc==cudaSuccess && *p)record(*p,n,false);else refund(n);
    return rc;
}
extern "C" cudaError_t cudaMallocManaged(void **p,size_t n,unsigned flags) {
    if(!debit(n)){*p=nullptr;return cudaErrorMemoryAllocation;}
    static auto f=real<decltype(&cudaMallocManaged)>("cudaMallocManaged");auto rc=f(p,n,flags);
    if(rc==cudaSuccess && *p)record(*p,n,true);else refund(n);
    return rc;
}
extern "C" cudaError_t cudaFree(void *p) {
    // This worker is single-client; remove the old pointer before the allocator
    // can reuse its address, but refund bytes only after successful release.
    size_t n=0;auto &b=book();
    {std::lock_guard<std::mutex> l(b.mu);auto it=b.sizes.find(p);
     if(it!=b.sizes.end()){n=it->second;b.sizes.erase(it);}}
    static auto f=real<decltype(&cudaFree)>("cudaFree");auto rc=f(p);
    if(rc==cudaSuccess)refund(n);else if(n)std::abort();
    return rc;
}
extern "C" CUresult cuMemCreate(CUmemGenericAllocationHandle *h,size_t n,const CUmemAllocationProp *p,unsigned long long flags) {
    if(!debit(n))return CUDA_ERROR_OUT_OF_MEMORY;
    static auto f=real<decltype(&cuMemCreate)>("cuMemCreate");auto rc=f(h,n,p,flags);
    if(rc!=CUDA_SUCCESS)refund(n);
    else {auto &b=book();std::lock_guard<std::mutex> l(b.mu);b.vmm+=n;}
    return rc;
}
extern "C" bool gx_probe() {
    int devices=0;cudaDeviceProp prop{};size_t avail=0,total=0;
    if(cudaGetDeviceCount(&devices)!=cudaSuccess || devices!=1 || cudaGetDeviceProperties(&prop,0)!=cudaSuccess ||
       std::strcmp(prop.name,"NVIDIA GeForce RTX 4090") || cudaMemGetInfo(&avail,&total)!=cudaSuccess || avail<3ULL*1024*MiB)return false;
    void *p=nullptr,*q=nullptr;CUmemGenericAllocationHandle h{};CUmemAllocationProp a{};
    constexpr size_t part=cap/8*5;
    if(cudaMalloc(&p,part)!=cudaSuccess || cudaMalloc(&q,cap-part+MiB)!=cudaErrorMemoryAllocation ||
       cudaFree(p)!=cudaSuccess || cuMemCreate(&h,cap+MiB,&a,0)!=CUDA_ERROR_OUT_OF_MEMORY ||
       cudaMalloc(&p,MiB)!=cudaSuccess || cudaFree(p)!=cudaSuccess)return false;
    cudaGetLastError();
    auto &b=book();std::lock_guard<std::mutex> l(b.mu);
    if(b.used || !b.sizes.empty() || b.rejected!=2)return false;
    std::fprintf(stderr,"GXPROBE %zu %zu %zu\n",cap,b.peak,b.rejected);
    b.peak=b.runtime=b.managed=b.vmm=b.rejected=0;
    return true;
}
extern "C" void gx_report(){
    auto &b=book();std::lock_guard<std::mutex> l(b.mu);
    std::fprintf(stderr,"GXBUDGET %zu %zu %zu %zu %zu %zu\n",cap,b.peak,b.runtime,b.vmm,b.managed,b.rejected);
}
