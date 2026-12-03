// Experimental in-graph ABI. No ML framework, copies or allocations in submit().
#include <cuda.h>
#if __has_include(<nv/target>)
#include <cublas_v2.h>
#else
// CUDA-12 wheel-only WSL: the vendor umbrella header needs CCCL even for
// FP32 calls. This experiment uses only these four checked Linux C ABI exports.
struct cublasContext;
using cublasHandle_t=cublasContext*;
using cudaStream_t=CUstream;
enum cublasStatus_t:int {CUBLAS_STATUS_SUCCESS=0};
enum cublasOperation_t:int {CUBLAS_OP_N=0,CUBLAS_OP_T=1};
enum cublasPointerMode_t:int {CUBLAS_POINTER_MODE_HOST=0,CUBLAS_POINTER_MODE_DEVICE=1};
enum cublasMath_t:int {CUBLAS_DEFAULT_MATH=0,CUBLAS_PEDANTIC_MATH=2};
extern "C" cublasStatus_t cublasGetStream_v2(cublasHandle_t,cudaStream_t*);
extern "C" cublasStatus_t cublasGetPointerMode_v2(cublasHandle_t,cublasPointerMode_t*);
extern "C" cublasStatus_t cublasGetMathMode(cublasHandle_t,cublasMath_t*);
extern "C" cublasStatus_t cublasSgemm_v2(cublasHandle_t,cublasOperation_t,cublasOperation_t,int,int,int,
    const float*,const float*,int,const float*,int,const float*,float*,int);
#define cublasGetStream cublasGetStream_v2
#define cublasGetPointerMode cublasGetPointerMode_v2
#define cublasSgemm cublasSgemm_v2
#endif
#include <cstdint>
#include <cstring>
#include <new>

struct ProjectionSession {
    CUcontext context{};
    CUmodule module{};
    CUfunction emit{};
};
extern "C" int hq_open_projection(ProjectionSession** out,const void* verified_cubin){
    if(!out||*out||!verified_cubin)return 1;
    CUcontext ctx{};CUdevice dev;CUuuid uuid{};
    constexpr unsigned char expected[]={0xed,0x86,0x18,0xeb,0x07,0xd2,0xc1,0x3f,0x78,0xc3,0x19,0x64,0x8f,0xaf,0x90,0xb8};
    if(cuCtxGetCurrent(&ctx)!=CUDA_SUCCESS||!ctx||cuCtxGetDevice(&dev)!=CUDA_SUCCESS||
       cuDeviceGetUuid(&uuid,dev)!=CUDA_SUCCESS||std::memcmp(expected,uuid.bytes,16))return 2;
    CUmodule mod{};CUfunction fn{};
    if(cuModuleLoadData(&mod,verified_cubin)!=CUDA_SUCCESS)return 3;
    if(cuModuleGetFunction(&fn,mod,"emit")!=CUDA_SUCCESS){cuModuleUnload(mod);return 4;}
    auto* s=new(std::nothrow) ProjectionSession{ctx,mod,fn};
    if(!s){cuModuleUnload(mod);return 5;}
    *out=s;return 0;
}

extern "C" int hq_submit_projection(ProjectionSession* s,cublasHandle_t handle,CUstream stream,
    CUdeviceptr packed,CUdeviceptr work,CUdeviceptr x,CUdeviceptr y,int n){
    if(!s||!handle||(n!=1&&n!=8&&n!=16)||!packed||!work||!x||!y)return 1;
    CUcontext current{};cudaStream_t actual{};cublasPointerMode_t pointer_mode;cublasMath_t math;
    if(cuCtxGetCurrent(&current)!=CUDA_SUCCESS||s->context!=current||
       cublasGetStream(handle,&actual)!=CUBLAS_STATUS_SUCCESS||actual!=stream||
       cublasGetPointerMode(handle,&pointer_mode)!=CUBLAS_STATUS_SUCCESS||pointer_mode!=CUBLAS_POINTER_MODE_HOST||
       cublasGetMathMode(handle,&math)!=CUBLAS_STATUS_SUCCESS||
       (math!=CUBLAS_DEFAULT_MATH&&math!=CUBLAS_PEDANTIC_MATH))return 2;
    CUdeviceptr scratch=0;void* args[]={&packed,&work,&scratch};
    if(cuLaunchKernel(s->emit,57344,1,1,128,1,1,0,stream,args,nullptr)!=CUDA_SUCCESS)return 3;
    constexpr int K=14336,D=4096;
    float one=1.f,zero=0.f;
    // Column-major view: Y^T = W * X^T, same storage as row-major X @ W.T.
    auto rc=cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,D,n,K,&one,
        reinterpret_cast<const float*>(work),K,reinterpret_cast<const float*>(x),K,&zero,
        reinterpret_cast<float*>(y),D);
    return rc==CUBLAS_STATUS_SUCCESS?0:10+static_cast<int>(rc);
}
extern "C" int hq_close_projection(ProjectionSession* s){
    if(!s)return 1;
    const auto status=cuModuleUnload(s->module);delete s;
    return status==CUDA_SUCCESS?0:2;
}
