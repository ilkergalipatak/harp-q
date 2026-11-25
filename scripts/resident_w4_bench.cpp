// Research-only executable, compiled on Ubuntu against the pinned production libraries.
#include "harpq/progressive_gemv.hpp"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <cuda_profiler_api.h>
#include <nvToolsExt.h>
#include <nvml.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <unistd.h>

namespace fs=std::filesystem;
using namespace harpq::native_runtime;
using Clock=std::chrono::steady_clock;
static void need(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
static void cu(cudaError_t rc){if(rc!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(rc));}
template<class T> std::vector<T> file(fs::path p,size_t n){
    need(fs::file_size(p)==n*sizeof(T),"wrong fixture length");
    std::vector<T> data(n);std::ifstream f(p,std::ios::binary);
    need(bool(f.read(reinterpret_cast<char*>(data.data()),n*sizeof(T))),"unreadable fixture");return data;
}
static int unpack(const std::vector<uint8_t>& b,size_t i){
    int v=(b[i/4]>>(2*(i%4)))&3;return v<2?v:v-4;
}
static float scale(uint16_t b){
    need(b>0 && b<0x7c00 && (b>>10)>0,"expected normal positive scale");
    return std::ldexp(float(1024+(b&1023)),int(b>>10)-25);
}
struct Arena {
    std::vector<void*> owned;
    template<class T> T* alloc(size_t n){void* p=nullptr;cu(cudaMalloc(&p,n*sizeof(T)));owned.push_back(p);return static_cast<T*>(p);}
    template<class T> T* upload(const std::vector<T>& v,size_t skip=0){
        auto* p=alloc<T>(v.size());need(skip<v.size(),"invalid bank");
        cu(cudaMemcpy(p,v.data()+skip,(v.size()-skip)*sizeof(T),cudaMemcpyHostToDevice));
        if(skip)cu(cudaMemcpy(p+v.size()-skip,v.data(),skip*sizeof(T),cudaMemcpyHostToDevice));
        return p;
    }
    ~Arena(){for(void* p:owned)cudaFree(p);}
};

struct Static {
    ggml_context* ctx=nullptr;ggml_backend_t be=nullptr;ggml_backend_buffer_t buf=nullptr;
    ggml_cgraph* graphs[2]{};std::vector<ggml_tensor*> outputs;size_t bytes=0;
    void init(ggml_type type,int r,int k,int banks,const std::vector<float>& dense,const std::vector<float>& x){
        ctx=ggml_init({8U<<20,nullptr,true});need(ctx,"ggml context");be=ggml_backend_cuda_init(0);need(be,"CUDA backend");
        auto* input=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,1);
        graphs[0]=ggml_new_graph_custom(ctx,256,false);graphs[1]=ggml_new_graph_custom(ctx,256,false);
        std::vector<ggml_tensor*> weights;
        for(int b=0;b<banks;++b){
            auto* w=ggml_new_tensor_2d(ctx,type,k,r);weights.push_back(w);
            auto* y=ggml_mul_mat(ctx,w,input);need(ggml_backend_supports_op(be,y),"GPU does not support requested matmul");
            outputs.push_back(y);ggml_build_forward_expand(graphs[1],y);if(!b)ggml_build_forward_expand(graphs[0],y);
        }
        buf=ggml_backend_alloc_ctx_tensors(ctx,be);need(buf,"GPU tensor buffers");
        ggml_backend_tensor_set(input,x.data(),0,x.size()*sizeof(float));
        const auto rowbytes=ggml_row_size(type,k);bytes=rowbytes*r;std::vector<uint8_t> packed(bytes);
        need(ggml_quantize_chunk(type,dense.data(),packed.data(),0,r,k,nullptr)==bytes,"wrong static bytes");
        std::vector<float> decoded(k);
        for(int i=0;i<r;++i){
            ggml_get_type_traits(type)->to_float(packed.data()+i*rowbytes,decoded.data(),k);
            need(std::equal(decoded.begin(),decoded.end(),dense.begin()+size_t(i)*k),"official static dequant differs");
        }
        for(int b=0;b<banks;++b){
            size_t off=b*128*rowbytes;need(ggml_nbytes(weights[b])==bytes,"wrong ggml shape");
            ggml_backend_tensor_set(weights[b],packed.data()+off,0,bytes-off);
            if(off)ggml_backend_tensor_set(weights[b],packed.data(),bytes-off,off);
        }
    }
    void launch(bool rotate){need(ggml_backend_graph_compute_async(be,graphs[rotate])==GGML_STATUS_SUCCESS,"ggml dispatch");}
    ~Static(){if(buf)ggml_backend_buffer_free(buf);if(be)ggml_backend_free(be);if(ctx)ggml_free(ctx);}
};

static std::array<unsigned,2> clocks(nvmlDevice_t dev){
    nvmlProcessInfo_t clients[16]{};unsigned count=16;
    need(nvmlDeviceGetComputeRunningProcesses(dev,&count,clients)==NVML_SUCCESS &&
         count==1 && clients[0].pid==static_cast<unsigned>(getpid()),"foreign or unidentified CUDA client");
    std::array<unsigned,2> v{};need(nvmlDeviceGetClockInfo(dev,NVML_CLOCK_SM,&v[0])==NVML_SUCCESS &&
        nvmlDeviceGetClockInfo(dev,NVML_CLOCK_MEM,&v[1])==NVML_SUCCESS,"missing device clocks");return v;
}
int main(int argc,char** argv)try{
    need(argc==5,"usage: resident_w4_bench FIXTURE ROWS COLS plain|trace");
    fs::path root=argv[1];int r=std::stoi(argv[2]),k=std::stoi(argv[3]);
    bool traced=std::string(argv[4])=="trace";need(traced||std::string(argv[4])=="plain","invalid measurement mode");
    need((r==4096&&(k==4096||k==14336))||(r==14336&&k==4096),"unregistered shape");
    int banks=r==k?32:8;size_t n=size_t(r)*k;
    cu(cudaSetDevice(0));cudaDeviceProp prop{};cu(cudaGetDeviceProperties(&prop,0));
    need(std::string(prop.name)=="NVIDIA GeForce RTX 4090" && prop.major==8 && prop.minor==9,"wrong GPU");
    need(nvmlInit_v2()==NVML_SUCCESS,"NVML initialization");nvmlDevice_t dev{};
    char pci[32]{};cu(cudaDeviceGetPCIBusId(pci,sizeof(pci),0));
    need(nvmlDeviceGetHandleByPciBusId_v2(pci,&dev)==NVML_SUCCESS,"missing device telemetry");
    auto c0=file<uint8_t>(root/"c0",n/4),c1=file<uint8_t>(root/"c1",n/4);
    auto s0=file<uint16_t>(root/"s0",n/128),s1=file<uint16_t>(root/"s1",n/128);
    auto x=file<float>(root/"x",k),gold=file<float>(root/"y",r);
    std::vector<float> dense(n);
    for(int i=0;i<r;++i)for(int j=0;j<k;++j){
        size_t t=size_t(i)*k+j,s=((i/128)*(k/128)+j/128)*128+i%128;
        dense[t]=unpack(c0,t)*scale(s0[s])+unpack(c1,t)*scale(s1[s]);
    }
    Static gg[2];gg[0].init(GGML_TYPE_Q4_0,r,k,banks,dense,x);gg[1].init(GGML_TYPE_Q4_1,r,k,banks,dense,x);
    std::vector<float>().swap(dense);
    Arena arena;float* dx=arena.upload(x);std::vector<ProgressiveGemvDeviceView> w(banks);
    std::vector<ProgressiveGemvIoDeviceView> io(banks);
    for(int b=0;b<banks;++b){
        auto& v=w[b];v.geometry={uint64_t(r),uint64_t(k),uint64_t(r),uint64_t(k),128,128,128};v.stage_count=2;
        size_t co=size_t(b)*128*k/4,so=size_t(b)*k;
        v.stages[0]={arena.upload(c0,co),c0.size(),arena.upload(s0,so),s0.size()};
        v.stages[1]={arena.upload(c1,co),c1.size(),arena.upload(s1,so),s1.size()};
        io[b]={dx,uint64_t(k),nullptr,0,arena.alloc<float>(r),uint64_t(r)};
    }
    need(size_t(banks)*(c0.size()+c1.size()+4*s0.size())>2*size_t(prop.l2CacheSize),"rotor too small");
    auto run=[&](int arm,bool rotate,int ops){
        int nb=rotate?banks:1;need(ops%nb==0,"partial bank sweep");
        for(int it=0;it<ops/nb;++it){
            if(arm)gg[arm-1].launch(rotate);
            else for(int b=0;b<nb;++b)cu(LaunchProgressiveGemv(io[b],w[b],2,nullptr));
        }
        cu(cudaDeviceSynchronize());
    };
    auto validate=[&](){
        std::vector<float> y(r);
        for(int arm=0;arm<3;++arm){
            run(arm,true,banks);
            for(int b=0;b<banks;++b){
                if(arm)ggml_backend_tensor_get(gg[arm-1].outputs[b],y.data(),0,r*sizeof(float));
                else cu(cudaMemcpy(y.data(),io[b].output,r*sizeof(float),cudaMemcpyDeviceToHost));
                for(int j=0;j<r;++j)need(y[j]==gold[(128*b+j)%r],"GPU differs from exact integer oracle");
            }
        }
    };
    validate();
    std::cout<<"geometry "<<r<<' '<<k<<' '<<banks<<' '<<prop.l2CacheSize<<' '
        <<c0.size()+c1.size()+4*s0.size()<<' '<<gg[0].bytes<<' '<<gg[1].bytes<<'\n';
    const int order[6][3]={{0,1,2},{1,2,0},{2,0,1},{2,1,0},{1,0,2},{0,2,1}};
    if(traced)cu(cudaProfilerStart());
    for(int rep=0;rep<6;++rep)for(int mode=0;mode<2;++mode)for(int arm:order[rep]){
        bool rotate=(mode+rep)%2;run(arm,rotate,128);
        auto label="w4/"+std::to_string(rep)+"/"+std::to_string(rotate)+"/"+std::to_string(arm);
        auto pre=clocks(dev);nvtxRangePushA(label.c_str());auto start=Clock::now();
        run(arm,rotate,256);auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
        nvtxRangePop();auto post=clocks(dev);
        std::cout<<label<<' '<<ns<<' '<<pre[0]<<' '<<pre[1]<<' '<<post[0]<<' '<<post[1]<<'\n';
    }
    if(traced)cu(cudaProfilerStop());
    validate();std::cout<<"all_bank_outputs_exact\n";nvmlShutdown();return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
