// Experimental single-token expert operator; no torch or precomputed routing.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "granite_packets.hpp"
using gn::need;using B=__nv_bfloat16;using U=unsigned char;
extern "C" bool gx_probe();extern "C" void gx_report();
static void cudaok(cudaError_t rc){need(rc==cudaSuccess,cudaGetErrorString(rc));}
static void blas(cublasStatus_t rc){need(rc==CUBLAS_STATUS_SUCCESS,"cublas status "+std::to_string(int(rc)));}
template<class T> T* alloc(size_t n){T* p;cudaok(cudaMalloc(&p,n*sizeof(T)));return p;}
template<class T> void send(T* p,const void* src,size_t n){cudaok(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice));}
template<class T> void dump(std::ofstream& f,const T* p,size_t n){
    std::vector<U> v(n*sizeof(T));cudaok(cudaMemcpy(v.data(),p,v.size(),cudaMemcpyDeviceToHost));
    need(bool(f.write(reinterpret_cast<const char*>(v.data()),v.size())),"diagnostic write");
}
__global__ void dequant(const U* body,B* w,int c,int d){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=1024*c)return;
    int j=i/(128*c),k=i%(128*c),shift=2*(k%4);
    const U* base=body+j*40*c;float scale=__half2float(reinterpret_cast<const __half*>(base)[k/32]);
    unsigned hi=(base[8*c+k/4]>>shift)&3,mag=hi&1;
    for(int s=1;s<d;++s)mag=mag*4+((body[8*40*c+(s-1)*8*32*c+j*32*c+k/4]>>shift)&3);
    int width=1<<(8-2*d);w[i]=__float2bfloat16_rn((hi>=2?-scale:scale)*(mag*width+(width-1)*.5f));
}
__global__ void select8(const B* z,int* ids,B* gates){
    if(threadIdx.x)return;
    unsigned seen=0;float sum=0,weights[8];
    for(int j=0;j<8;++j){int best=-1;for(int e=0;e<32;++e){
        if(!(seen&(1u<<e)) && (best<0||__bfloat162float(z[e])>__bfloat162float(z[best])))best=e;
    }ids[j]=best;seen|=1u<<best;weights[j]=expf(__bfloat162float(z[best])-__bfloat162float(z[ids[0]]));sum+=weights[j];}
    // Wire and index-add order is increasing expert id, independent of rank.
    for(int j=0;j<8;++j){int slot=0;for(int k=0;k<8;++k)slot+=ids[k]<ids[j];gates[slot]=__float2bfloat16_rn(weights[j]/sum);}
}
__global__ void activate(const B* up,B* act){
    int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=512)return;
    float a=__bfloat162float(up[j]);B gate=__float2bfloat16_rn(a/(1.f+expf(-a)));
    act[j]=__float2bfloat16_rn(__bfloat162float(gate)*__bfloat162float(up[j+512]));
}
__global__ void combine(const B* down,const B* gates,B* mix){
    int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=1024)return;
    float sum=0;for(int k=0;k<8;++k){B v=__float2bfloat16_rn(__bfloat162float(down[k*1024+j])*__bfloat162float(gates[k]));
        sum+=__bfloat162float(v);}
    mix[j]=__float2bfloat16_rn(sum);
}
struct Engine {
    cublasHandle_t h;U* data=alloc<U>(8*136*1024);B* weight=alloc<B>(1024*1024);
    B *router=alloc<B>(24*32*1024),*x=alloc<B>(1024),*z=alloc<B>(32),*gates=alloc<B>(8);
    B *up=alloc<B>(8192),*act=alloc<B>(4096),*down=alloc<B>(8192),*mix=alloc<B>(1024);int* order=alloc<int>(8);
    U* scratch=alloc<U>(4<<20);
    Engine(){blas(cublasCreate(&h));blas(cublasSetWorkspace(h,scratch,4<<20));}
    ~Engine(){cublasDestroy(h);for(void* p:std::vector<void*>{data,weight,router,x,z,gates,up,act,down,mix,order,scratch})cudaFree(p);}
    void dot(B* w,B* in,B* out,int rows,int cols){
        float a=1,b=0;blas(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,rows,1,cols,&a,w,CUDA_R_16BF,cols,
                          in,CUDA_R_16BF,cols,&b,out,CUDA_R_16BF,rows,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    void project(gn::Reader& reader,int l,int e,int p,int d,B* in,B* out,std::ofstream& io){
        auto v=reader.load(l,e,p,d);send(data,v.body.data(),v.body.size());int c=p?512:1024;
        dequant<<<1024*c/256,256>>>(data,weight,c,v.depth);cudaok(cudaGetLastError());dot(weight,in,out,1024,c);
        io<<l<<" "<<e<<" "<<p<<" "<<d<<" "<<v.depth<<" "<<v.file<<" "<<v.body.size()<<"\n";
    }
};
int main(int argc,char** argv)try {
    if(argc!=7)return 2;
    gn::Reader reader(argv[1],argv[2]);
    auto inputs=gn::small(argv[3],336*2048,"d381b0795c06ff77aff69319ea51545812f9b4f9933199aa89fa85bce7cb5b85");
    auto routers=gn::small(argv[4],24*32*2048,"758a8462381a04d503f993d95c3d95b46c5c8526b459860b6bc4c2c4595216e9");
    need(gx_probe(),"GPU allocation probe");struct End{~End(){gx_report();}} report;
    Engine g;send(g.router,routers.data(),routers.size()/2);
    std::ofstream f(argv[5],std::ios::binary),io(argv[6]);need(bool(f)&&bool(io),"out");
    for(int j=0;j<336;++j){
        int l=j%24;send(g.x,inputs.data()+2048*j,1024);g.dot(g.router+l*32*1024,g.x,g.z,32,1024);
        select8<<<1,1>>>(g.z,g.order,g.gates);int ids[8];cudaok(cudaMemcpy(ids,g.order,sizeof(ids),cudaMemcpyDeviceToHost));
        int sorted[8];std::copy_n(ids,8,sorted);std::sort(sorted,sorted+8);
        for(int k=0;k<8;++k){int e=sorted[k],d=(e==ids[0]||e==ids[1])?4:3;
            g.project(reader,l,e,0,d,g.x,g.up+k*1024,io);
            activate<<<2,256>>>(g.up+k*1024,g.act+k*512);
        }
        for(int k=0;k<8;++k){int e=sorted[k];g.project(reader,l,e,1,(e==ids[0]||e==ids[1])?4:3,g.act+k*512,g.down+k*1024,io);}
        combine<<<4,256>>>(g.down,g.gates,g.mix);cudaok(cudaGetLastError());dump(f,g.z,32);
        f.write(reinterpret_cast<char*>(ids),sizeof(ids));dump(f,g.gates,8);dump(f,g.up,8192);dump(f,g.act,4096);
        dump(f,g.down,8192);dump(f,g.mix,1024);
    }
    f.close();io.close();need(bool(f)&&bool(io),"output close");return 0;
}catch(const std::exception& e){std::fprintf(stderr,"granite: %s\n",e.what());return 3;}
