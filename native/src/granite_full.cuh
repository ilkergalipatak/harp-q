// Fixed-geometry evidence path. Shared BF16 stays on device, expert planes never do.
#include <iostream>
#include <chrono>
#include "granite_greedy.hpp"
#include <math_constants.h>
#include "granite_causal_math.cuh"
#ifdef HARPQ_GRANITE_ATTENTION32
#include "granite_attention32.cuh"
#endif
namespace full {
constexpr int H=1024,V=49152,L=24;
#if defined(HARPQ_GRANITE_CONTEXT64)
constexpr int C=64;
#elif defined(HARPQ_GRANITE_CONTEXT32)
constexpr int C=32;
#else
constexpr int C=7;
#endif
constexpr size_t bank_bytes=253333504, chunk=1<<20;
__device__ float val(B a){return __bfloat162float(a);}
__device__ float bf(float a){return val(__float2bfloat16_rn(a));}
__global__ void embed(const B* row,B* x){
    int i=blockIdx.x*blockDim.x+threadIdx.x;x[i]=__float2bfloat16_rn(val(row[i])*12);
}
__global__ void norm(const B* x,const B* scale,B* y){
    __shared__ float squares[256];int i=threadIdx.x;float s=0;
    // Reference mean([1,1,1024]): one contiguous float4 per lane, halve to
    // one warp, then combine adjacent subtrees in ascending shuffle distance.
    for(int k=4*i;k<4*i+4;++k){float v=val(x[k]);s=__fadd_rn(s,__fmul_rn(v,v));}
    squares[i]=s;__syncthreads();
    for(int d=128;d>=32;d/=2){if(i<d)squares[i]+=squares[i+d];__syncthreads();}
    if(i<32){s=squares[i];for(int d=1;d<32;d*=2)s+=__shfl_down_sync(0xffffffffu,s,d);
        if(!i)squares[0]=s;}
    __syncthreads();
    float inv=rsqrtf(squares[0]*(1.f/H)+1e-6f);
    for(int k=i;k<H;k+=256)y[k]=__float2bfloat16_rn(bf(val(x[k])*inv)*val(scale[k]));
}
__global__ void residual(B* h,const B* delta){
    int i=blockIdx.x*blockDim.x+threadIdx.x;h[i]=__float2bfloat16_rn(val(h[i])+bf(val(delta[i])*.22f));
}
using granite_causal::rotate;
__global__ void attend(const B* q,const B* keys,const B* values,B* ctx,int pos){
    int h=blockIdx.x,i=threadIdx.x;__shared__ float prob[C];
    if(i<=pos){
        // Synthetic QK probes: four contiguous 16-term accumulators, then half-tree.
        float part[4]={};for(int k=0;k<4;++k)for(int j=k*16;j<k*16+16;++j)
            part[k]=fmaf(val(q[64*h+j]),val(keys[i*512+(h/2)*64+j]),part[k]);
        float s=(part[0]+part[2])+(part[1]+part[3]);
        prob[i]=bf(bf(s)/64);
    }
    __syncthreads();
    if(i<32){
        int width=C==7 || pos<8 ? 8 : (pos<16 ? 16 : 32);
        float v=i<=pos?prob[i]:-CUDART_INF_F,mx=v;
        for(int d=width/2;d;d/=2)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,d,width));
        float term=i<=pos?expf(v-mx):0.f,z=term;
        for(int d=width/2;d;d/=2)z+=__shfl_xor_sync(0xffffffffu,z,d,width);
        if(i<=pos)prob[i]=bf(term/z);
    }
    __syncthreads();
    // Small BF16 value BMM: two interleaved FP32 chains, then round the sum once.
    // Verified for the legacy seven-position path, not all longer contexts.
    float even=0,odd=0;
    for(int t=0;t<=pos;t+=2)even=fmaf(prob[t],val(values[t*512+(h/2)*64+i]),even);
    for(int t=1;t<=pos;t+=2)odd=fmaf(prob[t],val(values[t*512+(h/2)*64+i]),odd);
    ctx[h*64+i]=__float2bfloat16_rn(even+odd);
}
__global__ void head(const B* w,const B* in,float* y){
    // The tied 49152-row matrix dispatches 16 lanes per row, not 32 like expert GEMV.
    int lane=threadIdx.x%16,row=blockIdx.x*4+threadIdx.x/16;float sum=0;
    for(int i=lane;i<H;i+=16)sum=fmaf(val(w[row*H+i]),val(in[i]),sum);
    for(int d=8;d;d/=2)sum+=__shfl_down_sync(0xffffffffu,sum,d,16);
    if(!lane)y[row]=bf(bf(sum)/6.f);
}
struct Shared {
    B* bank=alloc<B>(bank_bytes/2);
    Shared(const std::string& dir){
        auto pins=gn::small(dir+"/shared.pins",242*32,"7f2f5202794da64f77511c59604bff2fc039453f71445cea0b94ce2fa0e0c059");
        int fd=open((dir+"/shared.bf16").c_str(),O_RDONLY|O_DIRECT|O_NOFOLLOW|O_CLOEXEC);
        struct stat st{};need(fd>=0 && !fstat(fd,&st) && S_ISREG(st.st_mode) && st.st_size==bank_bytes,"shared bank size");
        void* buf=nullptr;need(!posix_memalign(&buf,4096,chunk),"shared staging");
        std::unique_ptr<void,decltype(&std::free)> mem(buf,&std::free);
        for(size_t off=0;off<bank_bytes;off+=chunk){auto n=std::min(chunk,bank_bytes-off);
            need(pread(fd,buf,n,off)==ssize_t(n) && !memcmp(gn::sha(buf,n).data(),pins.data()+off/chunk*32,32),"shared digest");
            send(bank+off/2,buf,n/2);
        }
        need(!close(fd),"shared bank close");
    }
    ~Shared(){cudaFree(bank);}
};
struct State {
    B *h=alloc<B>(H),*q=alloc<B>(H),*ctx=alloc<B>(H),*att=alloc<B>(H);
    B *keys=alloc<B>(L*C*512),*values=alloc<B>(L*C*512);float* scores=alloc<float>(V);
    ~State(){for(void* p:std::vector<void*>{h,q,ctx,att,keys,values,scores})cudaFree(p);}
};
static B* attention(Engine& g,State& s,B*& w,int l,int pos,bool debug,std::ofstream& trace){
    auto take=[&](int n){B* old=w;w+=n;return old;};
    norm<<<1,256>>>(s.h,take(H),g.x);
    B* keys=s.keys+l*C*512;B* values=s.values+l*C*512;
    g.dot(take(H*H),g.x,s.q,H,H);g.dot(take(512*H),g.x,keys+pos*512,512,H);
    g.dot(take(512*H),g.x,values+pos*512,512,H);
    rotate<<<16,32>>>(s.q,pos);rotate<<<8,32>>>(keys+pos*512,pos);
#ifdef HARPQ_GRANITE_ATTENTION32
    // Reuse the future output-projection buffer (16*C <= H). Same stream
    // and grouped device KV as before; no packed matrix or new allocation.
    granite32::product<false>(true,keys,s.q,s.att,pos+1);
    static_assert(16*C<=H,"attention scratch must cover every head and key");
    granite_causal::probabilities<C==64><<<16,32>>>(s.att,pos+1);
    granite32::product<false>(false,values,s.att,s.ctx,pos+1);
#else
    attend<<<16,64>>>(s.q,keys,values,s.ctx,pos);
#endif
    g.dot(take(H*H),s.ctx,s.att,H,H);
    if(debug){dump(trace,s.h,H);dump(trace,g.x,H);dump(trace,s.ctx,H);dump(trace,s.att,H);}
    residual<<<4,256>>>(s.h,s.att);norm<<<1,256>>>(s.h,take(H),g.x);
    if(debug){dump(trace,s.h,H);dump(trace,g.x,H);}
    return take(32*H);
}
}
#include "granite_live_ready.cuh"
#include "granite_gap.hpp"
int main(int argc,char** argv)try {
    using namespace full;
    if(argc==10 && (std::string(argv[5])=="--ready-full" || std::string(argv[5])=="--ready-clock"))
        return live_ready(argv);
    bool reset_only=argc==6 && std::string(argv[5])=="--reset-only";
    bool framed_ahead=argc==10 && std::string(argv[5])=="--generate-certified-ahead";
    bool compact_ahead=argc==9 && std::string(argv[5])=="--generate-compact-ahead";
    bool ahead=framed_ahead || compact_ahead;
    bool certified=framed_ahead || (argc==10 && std::string(argv[5])=="--generate-certified");
    bool compact=compact_ahead || (argc==9 && std::string(argv[5])=="--generate-compact");
    bool paired=certified || compact || (argc==9 && std::string(argv[5])=="--generate-paired");
    bool gap=argc==10 && std::string(argv[5])=="--generate-gap";
    int gap_layer=gap?granite_gap::layer(argv[9]):-1;
#ifdef HARPQ_GRANITE_TERMINAL_WAIT
    if(!gap || gap_layer!=-1)return 2;
#endif
    if(gap && (gap_layer==-2 || C!=32 || std::string(argv[8])!="1"))return 2;
    bool generate=gap || paired || (argc==9 && std::string(argv[5])=="--generate-extents");
    if(generate && C!=32 && C!=64)return 2;
    if(C==64 && ((!certified && !compact) || (ahead && std::string(argv[8])!="5")))return 2;
    bool extents=generate || (argc==9 && std::string(argv[5])=="--extent-io");
    bool observe=extents || (argc==9 && std::string(argv[5])=="--stage-io");
    bool cached=observe || (argc==9 && std::string(argv[5])=="--prefix-cache");
    if(argc!=5 && !reset_only && !cached)return 2;
    int pairs=1;
    if(cached){std::string n=argv[8];need(n=="1" || n=="5","cache periods");pairs=n=="5"?5:1;}
    gn::Reader reader(argv[1],argv[2],extents&&!paired,paired,compact);
    if(certified){reader.use_trained_frames(argv[9]);std::fprintf(stderr,"GNCERT HQGF0001 1572904\n");}
    if(compact)std::fprintf(stderr,"GNCERT HQGI0001 %zu\n",gn::CompactCatalog::size);
    if(ahead)reader.enable_ahead();
    need(gx_probe(),"GPU allocation probe");
    struct End{~End(){gx_report();}} report;
    Engine g;Shared shared(argv[3]);State s;
    if(cached)g.cache=std::make_unique<PrefixCache>(argv[6],argv[7]);
    std::string dir=argv[4];std::ofstream scores(dir+"/scores.bin",std::ios::binary),io(dir+"/io.txt"),routes(dir+"/routes.bin",std::ios::binary);
    bool debug=std::getenv("HARPQ_FULL_DEBUG")!=nullptr;std::ofstream trace;
    if(debug)trace.open(dir+"/boundary.bin",std::ios::binary);
    auto before=read_bytes();int token,next=-1;
    std::vector<float> generated_row(generate?V:0);
    for(int request=0;request<2*pairs;++request)for(int pos=0;pos<C;++pos){
#ifdef HARPQ_GRANITE_TERMINAL_WAIT
        gnwait::begin_step(pos);
#endif
        if(generate && pos>=16){need(next>=0,"no native continuation");token=next;}
        else need(bool(std::cin>>token)&&token>=0&&token<V,"token");
        auto step_before=(reset_only||cached)?read_bytes():0;
        auto prior=reader.calls;
        auto submitted=reader.issued,finished=reader.consumed;
#ifdef HARPQ_GRANITE_PHASES
        need(paired&&cached&&generate,"phase diagnostics require a paired prompt-only worker");
        gnphase::counters={};
#endif
        std::chrono::steady_clock::time_point started;
        if(cached){started=std::chrono::steady_clock::now();if(pos==0)g.cache->clear();}
        if(pos==0){cudaok(cudaMemset(s.keys,0,L*C*512*sizeof(B)));cudaok(cudaMemset(s.values,0,L*C*512*sizeof(B)));}
        embed<<<4,256>>>(shared.bank+token*H,s.h);
        B* w=shared.bank+V*H;
        for(int l=0;l<L;++l){
            B* router=attention(g,s,w,l,pos,debug,trace);
            int ids[8];routed(g,reader,l,router,ids,io,(!reset_only||pos==0) && granite_gap::refine(gap_layer,l,pos));
            routes.write(reinterpret_cast<char*>(ids),sizeof(ids));residual<<<4,256>>>(s.h,g.mix);
        }
        need(size_t(w+H-shared.bank)*2==(bank_bytes-2048),"model geometry");
        norm<<<1,256>>>(s.h,w,g.x);
        head<<<V/4,64>>>(shared.bank,g.x,s.scores);
        if(generate){
            cudaok(cudaMemcpy(generated_row.data(),s.scores,V*sizeof(float),cudaMemcpyDeviceToHost));
            next=gn::greedy_id(generated_row.data(),V);
            need(bool(scores.write(reinterpret_cast<const char*>(generated_row.data()),V*sizeof(float))),"generated scores");
            std::fprintf(stderr,"GNFEED %d %d %d %d\n",request,pos,token,next);
        }else dump(scores,s.scores,V);
        if(cached){
            auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count();
#ifdef HARPQ_GRANITE_TERMINAL_WAIT
            gnwait::flush(request);
#endif
            if(ahead)std::fprintf(stderr,"GNAHEAD %d %d %zu %zu\n",request,pos,reader.issued-submitted,reader.consumed-finished);
#ifdef HARPQ_GRANITE_PHASES
            // The synchronous score D2H above already completed every recorded event.
            const auto& h=gnphase::counters;
            auto count=g.events.used;auto device_ns=g.events.elapsed();
            std::fprintf(stderr,"GNPHASE %d %d %lld %lld %lld %lld %lld %lld %d %lld\n",request,pos,
                         h.file,h.read,h.stage,h.copy,h.terminal,h.h2d,count,device_ns);
#endif
            std::fprintf(stderr,"GNCACHE %d %d %lld %zu %zu %lld\n",request,pos,read_bytes()-step_before,
                         g.cache->owned[0],g.cache->owned[1],static_cast<long long>(ns));
            if(observe)std::fprintf(stderr,"GNRANGE %d %d %d %zu %zu %zu %zu\n",request,pos,paired?2:int(extents),
                reader.calls.opens-prior.opens,reader.calls.reads-prior.reads,
                reader.calls.bytes-prior.bytes,reader.calls.offsets-prior.offsets);
        }
        if(reset_only)std::fprintf(stderr,"GNSTEP %d %d %lld\n",request,pos,read_bytes()-step_before);
    }
    std::string tail;need(!(std::cin>>tail),"trailing token");
    std::fprintf(stderr,"GNREAD %lld\n",read_bytes()-before);scores.close();routes.close();io.close();
    if(debug){trace.close();need(bool(trace),"diagnostics");}
    need(scores&&routes&&io,"output close");return 0;
}catch(const std::exception& e){std::fprintf(stderr,"granite full: %s\n",e.what());return 3;}
