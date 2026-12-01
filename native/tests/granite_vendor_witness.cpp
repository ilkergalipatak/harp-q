// Model-free GPU witness. Only raw operands enter stdin; no torch or expert access.
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

extern "C" bool gx_probe();
extern "C" void gx_report();
#ifdef HARPQ_GRANITE_COMPACT_WITNESS
extern "C" void compact_bmm(bool,void*,void*,void*,int);
#endif
namespace {
void check(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
void cu(cudaError_t rc) { check(rc == cudaSuccess, cudaGetErrorString(rc)); }
void bl(cublasStatus_t rc) { if(rc != CUBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr,"cuBLAS status: %d\n",int(rc)); throw std::runtime_error("cuBLAS"); } }
template<class T> T symbol(void* lib,const char* name) {
    auto p=dlsym(lib,name);check(p!=nullptr,name);return reinterpret_cast<T>(p);
}
size_t available() {
    size_t free=0,total=0;cu(cudaDeviceSynchronize());cu(cudaMemGetInfo(&free,&total));return free;
}
struct Buffer {
    void* p=nullptr;
    explicit Buffer(size_t bytes){cu(cudaMalloc(&p,bytes));cu(cudaMemset(p,0,bytes));}
    ~Buffer(){cudaFree(p);}
    Buffer(const Buffer&)=delete;
};
void transfer(void* p,size_t elements,bool input) {
    std::vector<unsigned short> bytes(elements);
    if(input){
        check(std::fread(bytes.data(),2,elements,stdin)==elements,"short operands");
        cu(cudaMemcpy(p,bytes.data(),2*elements,cudaMemcpyHostToDevice));
    }else{
        cu(cudaMemcpy(bytes.data(),p,2*elements,cudaMemcpyDeviceToHost));
        check(std::fwrite(bytes.data(),2,elements,stdout)==elements,"output write");
    }
}
}
int main(int argc,char** argv) try {
    check(argc==2,"mode");
#ifdef HARPQ_GRANITE_COMPACT_WITNESS
    bool late=!std::strcmp(argv[1],"compact-late64");
    bool compact=late || !std::strcmp(argv[1],"compact");
#else
    bool compact=false,late=false;
#endif
    check(compact || !std::strcmp(argv[1],"vendor") || !std::strcmp(argv[1],"control"),"mode");
    bool vendor=!std::strcmp(argv[1],"vendor");
    constexpr size_t mib=1UL<<20,cap=HARPQ_GRANITE_CAP_MIB*mib;
    const size_t ballast=259940464+(HARPQ_GRANITE_CAP_MIB==288?24:48)*1277952
                         +(late?32*24*2*512*sizeof(unsigned short):0);
    check(gx_probe(),"device guard preflight");auto empty=available();Buffer resident(ballast);
    auto base=available();size_t low=base;
    std::fprintf(stderr,"GNBALLAST %zu %zu %zu\n",ballast,empty,base);
    auto sample=[&](const char* stage) {auto now=available();low=std::min(low,now);
        std::fprintf(stderr,"GNBMM %s %zu %zu\n",stage,base,now);};
    // Conservatively charge even q/ctx, which are already live in the real decoder.
    Buffer workspace(mib), matrix(2*16*(late?64:32)*64),vec(2*16*64),out(2*16*64);
    sample("buffers");
    cublasHandle_t handle{};void* lib=nullptr;
    using Gemm=cublasStatus_t(*)(cublasHandle_t,cublasOperation_t,cublasOperation_t,
        int,int,int,const void*,const void*,cudaDataType,int,long long,
        const void*,cudaDataType,int,long long,const void*,void*,cudaDataType,
        int,long long,int,cublasComputeType_t,cublasGemmAlgo_t);
    static_assert(sizeof(static_cast<Gemm>(&cublasGemmStridedBatchedEx))==sizeof(Gemm));
    Gemm gemm=nullptr;
    if(vendor){
        lib=dlopen("libcublas.so.12",RTLD_NOW|RTLD_LOCAL);
        if(!lib)throw std::runtime_error(dlerror());
        sample("dlopen");bl(symbol<decltype(&cublasCreate)>(lib,"cublasCreate_v2")(&handle));
        sample("handle");int version=0;
        bl(symbol<decltype(&cublasGetVersion)>(lib,"cublasGetVersion_v2")(handle,&version));
        std::fprintf(stderr,"GNVERSION %d\n",version);
        bl(symbol<decltype(&cublasSetWorkspace)>(lib,"cublasSetWorkspace_v2")(handle,workspace.p,mib));
        gemm=symbol<decltype(gemm)>(lib,"cublasGemmStridedBatchedEx");sample("workspace");
    }
    int byte,cases=0;float one=1,zero=0;
    while((byte=std::fgetc(stdin))!=EOF){
        int n=byte;check(late?(cases<264 && n==32+cases/8):(n>=1 && n<=32 && cases<280),"bad operand length");
        for(bool qk:{true,false}){
            int m=qk?n:64,k=qk?64:n;
            transfer(vec.p,16*k,true);transfer(matrix.p,16*n*64,true);
            if(vendor)bl(gemm(handle,qk?CUBLAS_OP_T:CUBLAS_OP_N,CUBLAS_OP_N,m,1,k,
                &one,matrix.p,CUDA_R_16BF,64,n*64,vec.p,CUDA_R_16BF,k,k,
                &zero,out.p,CUDA_R_16BF,m,m,16,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
#ifdef HARPQ_GRANITE_COMPACT_WITNESS
            if(compact)compact_bmm(qk,matrix.p,vec.p,out.p,n);
#endif
            transfer(out.p,16*m,false);
            auto now=available();
            if(now<low){low=now;std::fprintf(stderr,"GNLOW %d %d %zu\n",n,int(qk),low);}
        }
        ++cases;
    }
    check(!std::ferror(stdin) && cases==(late?264:280) && !std::fflush(stdout),"operand schedule/output");
    if(vendor){bl(symbol<decltype(&cublasDestroy)>(lib,"cublasDestroy_v2")(handle));sample("destroy");dlclose(lib);}
    std::fprintf(stderr,"GNDELTA %zu %zu %zu %d\n",ballast,cap-ballast,base-low,cases);
    gx_report();return 0; // Physical delta is evaluated separately; never call this a model admission.
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 2;}
