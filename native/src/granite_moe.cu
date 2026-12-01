// Experimental single-token expert operator; no torch or precomputed routing.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "granite_packets.hpp"
#ifdef HARPQ_GRANITE_CONTEXT64
#include "granite_gate8.hpp"
#endif
using gn::need;using B=__nv_bfloat16;using U=unsigned char;
extern "C" bool gx_probe();extern "C" void gx_report();
static void cudaok(cudaError_t rc){need(rc==cudaSuccess,cudaGetErrorString(rc));}
template<class T> T* alloc(size_t n){T* p;cudaok(cudaMalloc(&p,n*sizeof(T)));return p;}
template<class T> void send(T* p,const void* src,size_t n){GN_SPAN(h2d);cudaok(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice));}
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
    unsigned seen=0;float weights[8];
    for(int j=0;j<8;++j){int best=-1;for(int e=0;e<32;++e){
        if(!(seen&(1u<<e)) && (best<0||__bfloat162float(z[e])>__bfloat162float(z[best])))best=e;
    }ids[j]=best;seen|=1u<<best;}
    // PyTorch 2.7: gather strict winners then boundary ties in source order;
    // its <=32 unstable sort uses a padded 32-way bitonic network.
    float cutoff=__bfloat162float(z[ids[7]]);int lane[32],used=0;
    for(int j=0;j<32;++j)lane[j]=-1;
    for(int pass=0;pass<2;++pass)for(int e=0;e<32 && used<8;++e){
        float val=__bfloat162float(z[e]);if(pass?val==cutoff:val>cutoff)lane[used++]=e;}
    for(int size=2;size<=32;size*=2)for(int stride=size/2;stride;stride/=2)for(int a=0;a<32;++a){
        if(a&stride)continue;int b=a+stride;bool dir=(a&size)!=0;
        bool first=lane[b]<0||(lane[a]>=0&&__bfloat162float(z[lane[a]])>__bfloat162float(z[lane[b]]));
        if(first==dir){int t=lane[a];lane[a]=lane[b];lane[b]=t;}
    }
    for(int j=0;j<8;++j){ids[j]=lane[j];weights[j]=expf(__bfloat162float(z[lane[j]])-__bfloat162float(z[lane[0]]));}
#ifdef HARPQ_GRANITE_CONTEXT64
    float sum=gn::gate8_denominator(weights);
#else
    float sum=0;for(int j=0;j<8;++j)sum+=weights[j];
#endif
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
        sum=__bfloat162float(__float2bfloat16_rn(sum+__bfloat162float(v)));}
    mix[j]=__float2bfloat16_rn(sum);
}
__global__ void gemv(const B* w,const B* in,B* out,int cols){
    int lane=threadIdx.x%32,row=blockIdx.x*4+threadIdx.x/32;
    // Independent cancellation probes distinguish the K=512 contiguous lane
    // chunk from the K=1024 interleaved traversal (same launch geometry).
    float sum=0;int chunk=cols==512?16:1;
    for(int base=lane*chunk;base<cols;base+=32*chunk)for(int k=0;k<chunk;++k){
        int i=base+k;sum=fmaf(__bfloat162float(w[row*cols+i]),__bfloat162float(in[i]),sum);}
    for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffffu,sum,d);
    if(!lane)out[row]=__float2bfloat16_rn(sum);
}
#include "granite_prefix_cache.cuh"
struct Engine {
#ifdef HARPQ_GRANITE_PHASES
    struct ProjectionEvents {
        static constexpr int count=24*8*2;
        std::array<cudaEvent_t,count> first{},last{};
        int used=0;
        ProjectionEvents(){for(int i=0;i<count;++i){cudaok(cudaEventCreate(&first[i]));cudaok(cudaEventCreate(&last[i]));}}
        ~ProjectionEvents(){for(int i=0;i<count;++i){cudaEventDestroy(first[i]);cudaEventDestroy(last[i]);}}
        void begin(){need(used<count,"too many timed projections");cudaok(cudaEventRecord(first[used]));}
        void end(){cudaok(cudaEventRecord(last[used++]));}
        long long elapsed(){
            need(used==count,"missing projection interval");
            double ms=0;
            for(int i=0;i<used;++i){float v=0;cudaok(cudaEventElapsedTime(&v,first[i],last[i]));ms+=v;}
            used=0;return static_cast<long long>(ms*1e6+.5);
        }
    } events;
#endif
    std::unique_ptr<PrefixCache> cache;
    U* data=alloc<U>(8*136*1024);B* weight=alloc<B>(1024*1024);
    B *router=alloc<B>(24*32*1024),*x=alloc<B>(1024),*z=alloc<B>(32),*gates=alloc<B>(8);
    B *up=alloc<B>(8192),*act=alloc<B>(4096),*down=alloc<B>(8192),*mix=alloc<B>(1024);int* order=alloc<int>(8);
    ~Engine(){for(void* p:std::vector<void*>{data,weight,router,x,z,gates,up,act,down,mix,order})cudaFree(p);}
    void dot(B* w,B* in,B* out,int rows,int cols){
        gemv<<<rows/4,128>>>(w,in,out,cols);cudaok(cudaGetLastError());
    }
    void project(gn::Reader& reader,int l,int e,int p,int d,B* in,B* out,std::ofstream& io){
        PrefixCache::Fetch f;
        if(cache)f=cache->fetch(reader,l,e,p,d,data);
        else{
            auto v=reader.load(l,e,p,d);send(data,v.body.data(),v.body.size());
            f={data,v.depth,0,v.file,v.body.size()};
        }
        int c=p?512:1024;
#ifdef HARPQ_GRANITE_PHASES
        events.begin();
#endif
        dequant<<<1024*c/256,256>>>(f.body,weight,c,f.actual);cudaok(cudaGetLastError());dot(weight,in,out,1024,c);
#ifdef HARPQ_GRANITE_PHASES
        events.end();
#endif
        io<<l<<" "<<e<<" "<<p<<" "<<d<<" "<<f.actual<<" "<<f.file<<" "<<f.h2d;
        if(cache)io<<" "<<f.prior;
        io<<"\n";
    }
};
static long long read_bytes(){
    std::ifstream f("/proc/self/io");std::string key;long long n;
    while(f>>key>>n)if(key=="read_bytes:")return n;throw std::runtime_error("no process read counter");
}
static void routed(Engine& g,gn::Reader& reader,int l,B* router,int (&ids)[8],std::ofstream& io,bool refine=true){
    g.dot(router,g.x,g.z,32,1024);
    select8<<<1,1>>>(g.z,g.order,g.gates);cudaok(cudaMemcpy(ids,g.order,sizeof(ids),cudaMemcpyDeviceToHost));
    int sorted[8];std::copy_n(ids,8,sorted);std::sort(sorted,sorted+8);
    auto depth=[&](int e){return refine&&(e==ids[0]||e==ids[1])?4:3;};
    for(int k=0;k<8;++k){int e=sorted[k],d=depth(e);
        if(reader.paired){need(bool(g.cache),"paired worker requires prefix cache");g.cache->begin_pair(reader,l,e,d);}
        if(reader.ahead() && k+1<8){
            const int next=sorted[k+1],want=depth(next),start=g.cache->held_depth(l,next);
            if(start<want)reader.stage_pair(l,next,start,want);
        }
        g.project(reader,l,e,0,d,g.x,g.up+k*1024,io);
        activate<<<2,256>>>(g.up+k*1024,g.act+k*512);
        if(reader.paired)g.project(reader,l,e,1,d,g.act+k*512,g.down+k*1024,io);
    }
    if(!reader.paired)for(int k=0;k<8;++k){int e=sorted[k];g.project(reader,l,e,1,depth(e),g.act+k*512,g.down+k*1024,io);}
    combine<<<4,256>>>(g.down,g.gates,g.mix);cudaok(cudaGetLastError());
}
#ifdef HARPQ_GRANITE_FULL
#include "granite_full.cuh"
#else
#include "granite_ready_boundary.cuh"
int main(int argc,char** argv)try {
    if(argc==9 && std::string(argv[1])=="--two-ready")return ready_boundary(argv);
    if(argc==9 && std::string(argv[1])=="prefix"){
        gn::Reader r(argv[2],argv[3]);auto x=gn::small(argv[4],336*2048,"d381b0795c06ff77aff69319ea51545812f9b4f9933199aa89fa85bce7cb5b85");
        need(gx_probe(),"GPU probe");Engine g;send(g.x,x.data(),1024);
        std::ofstream f(argv[7],std::ios::binary),io(argv[8]);int p=std::stoi(argv[5]),d=std::stoi(argv[6]);
        g.project(r,0,28,p,d,g.x,g.up,io);dump(f,g.up,1024);gx_report();return 0;
    }
    if(argc!=7)return 2;
    gn::Reader reader(argv[1],argv[2]);
    auto inputs=gn::small(argv[3],336*2048,"d381b0795c06ff77aff69319ea51545812f9b4f9933199aa89fa85bce7cb5b85");
    auto routers=gn::small(argv[4],24*32*2048,"758a8462381a04d503f993d95c3d95b46c5c8526b459860b6bc4c2c4595216e9");
    need(gx_probe(),"GPU allocation probe");struct End{~End(){gx_report();}} report;
    Engine g;send(g.router,routers.data(),routers.size()/2);
    std::ofstream f(argv[5],std::ios::binary),io(argv[6]);need(bool(f)&&bool(io),"out");
    for(int mode=0;mode<2;++mode){
        B synthetic[32];for(int k=0;k<32;++k)synthetic[k]=__float2bfloat16_rn(float(mode?k%3:0));
        send(g.z,synthetic,32);select8<<<1,1>>>(g.z,g.order,g.gates);int v[8];cudaok(cudaMemcpy(v,g.order,sizeof(v),cudaMemcpyDeviceToHost));
        std::fprintf(stderr,"GNTIE");for(int e:v)std::fprintf(stderr," %d",e);std::fprintf(stderr,"\n");
    }
    auto before=read_bytes();for(int j=0;j<336;++j){
        int l=j%24,ids[8];send(g.x,inputs.data()+2048*j,1024);routed(g,reader,l,g.router+l*32*1024,ids,io);dump(f,g.z,32);
        f.write(reinterpret_cast<char*>(ids),sizeof(ids));dump(f,g.gates,8);dump(f,g.up,8192);dump(f,g.act,4096);
        dump(f,g.down,8192);dump(f,g.mix,1024);
    }
    std::fprintf(stderr,"GNREAD %lld\n",read_bytes()-before);f.close();io.close();need(bool(f)&&bool(io),"output close");return 0;
}catch(const std::exception& e){std::fprintf(stderr,"granite: %s\n",e.what());return 3;}
#endif
