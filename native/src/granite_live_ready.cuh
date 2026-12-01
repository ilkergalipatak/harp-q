// Two prompt-only requests: only compressed expert prefixes may cross lane boundaries.
#include "ready_experts.hpp"
namespace full {
struct ExpertLane {
    B *x,*gates,*act,*down;
};
static int live_ready(char** argv){
    need(C==32,"context32 required");
    std::string policy=argv[6];const bool separate=policy=="separate";
    const bool staggered=policy=="staggered",serial=policy=="serial";
    need(serial || policy=="paired" || separate || staggered,"ready policy");
    const bool clock=std::string(argv[5])=="--ready-clock";
    int prompt[2][16],pos[2]{},next[2]{},finished=0;
    for(auto& row:prompt)for(auto& id:row)need(bool(std::cin>>id) && id>=0 && id<V,"prompt ID");
    std::string tail;need(!(std::cin>>tail),"unexpected continuation");
    gn::Reader reader(argv[1],argv[2],false,true);reader.use_trained_frames(argv[9]);
    need(gx_probe(),"GPU allocation probe");struct Report{~Report(){gx_report();}} report;
    Engine g;Shared shared(argv[3]);State state[2];
    g.cache=std::make_unique<PrefixCache>(argv[7],argv[8]);
    B* extra=alloc<B>(H+8+4096+8192);
    struct Release{B* p;~Release(){cudaFree(p);}} release{extra};
    ExpertLane v[2]={{g.x,g.gates,g.act,g.down},{extra,extra+H,extra+H+8,extra+H+8+4096}};
    std::string dir=argv[4];
    std::ofstream io(dir+"/io.txt"),scores(dir+"/scores.bin",std::ios::binary),
        routes(dir+"/routes.bin",std::ios::binary),unused;
    need(io&&scores&&routes,"ready output open");
    std::vector<float> row(V);
    auto epoch=std::chrono::steady_clock::now();
    for(int step=0;finished!=3;++step){
        int mask=gn::eligible_lanes(finished,serial,staggered,pos[0]);
        B* w=shared.bank+V*H;int token[2]{};
        auto prior=reader.calls;auto before=read_bytes();size_t h2d=0;
        for(int j=0;j<2;++j)if(mask&(1<<j)){
            token[j]=pos[j]<16?prompt[j][pos[j]]:next[j];
            embed<<<4,256>>>(shared.bank+token[j]*H,state[j].h);
        }
        for(int l=0;l<L;++l){
            B* layer=w;int ids[2][8]{};
            // Process lane 1 first: attention uses g.x as scratch, also lane 0's expert input.
            for(int j=1;j>=0;--j)if(mask&(1<<j)){
                w=layer;B* router=attention(g,state[j],w,l,pos[j],false,unused);
                if(j)cudaok(cudaMemcpy(v[j].x,g.x,H*sizeof(B),cudaMemcpyDeviceToDevice));
                g.dot(router,v[j].x,g.z,32,H);select8<<<1,1>>>(g.z,g.order,v[j].gates);
                cudaok(cudaMemcpy(ids[j],g.order,sizeof(ids[j]),cudaMemcpyDeviceToHost));
            }
            auto wanted=gn::ready_experts(ids,mask);
            for(int e=0;e<32;++e)gn::acquisitions(wanted[e],separate,[&](const gn::ReadyExpert& u){
                int d=std::max(u.depth[0],u.depth[1]);
                g.cache->begin_pair(reader,l,e,d);
                for(int p=0;p<2;++p){
                    auto f=g.cache->fetch(reader,l,e,p,d,g.data);int cols=p?512:H,last=0;
                    for(int j=0;j<2;++j)if(u.depth[j]){
                        int slot=u.slot[j],depth=gn::ready_depth(u.depth[j],f.actual);
                        if(last!=depth){
                            dequant<<<1024*cols/256,256>>>(f.body,g.weight,cols,depth);
                            cudaok(cudaGetLastError());last=depth;
                        }
                        g.dot(g.weight,p?v[j].act+slot*512:v[j].x,p?v[j].down+slot*H:g.up,H,cols);
                        if(!p)activate<<<2,256>>>(g.up,v[j].act+slot*512);
                    }
                    h2d+=f.h2d;
                    if(!clock)io<<step<<' '<<l<<' '<<e<<' '<<p<<' '<<u.depth[0]<<' '<<u.depth[1]<<' '
                      <<f.actual<<' '<<f.prior<<' '<<f.file<<' '<<f.h2d<<'\n';
                }
            });
            for(int j=0;j<2;++j)if(mask&(1<<j)){
                routes.write(reinterpret_cast<char*>(ids[j]),sizeof(ids[j]));
                combine<<<4,256>>>(v[j].down,v[j].gates,g.mix);residual<<<4,256>>>(state[j].h,g.mix);
            }
        }
        need(size_t(w+H-shared.bank)*2==bank_bytes-2048,"model geometry");
        for(int j=0;j<2;++j)if(mask&(1<<j)){
            norm<<<1,256>>>(state[j].h,w,g.x);head<<<V/4,64>>>(shared.bank,g.x,state[j].scores);
            cudaok(cudaMemcpy(row.data(),state[j].scores,V*sizeof(float),cudaMemcpyDeviceToHost));
            next[j]=gn::greedy_id(row.data(),V);scores.write(reinterpret_cast<char*>(row.data()),V*sizeof(float));
            auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-epoch).count();
            std::fprintf(stderr,"GNLANE %d %d %d %d %d %lld\n",step,j,pos[j],token[j],next[j],(long long)elapsed);
            if(pos[j]>=15 && (next[j]==0 || pos[j]==30))finished|=1<<j;
            ++pos[j];
        }
        if(clock)std::fprintf(stderr,"GNBILL %d %zu\n",step,h2d);
        std::fprintf(stderr,"GNLIVE %d %d %zu %zu %zu %zu %lld %zu %zu\n",step,mask,
            reader.calls.opens-prior.opens,reader.calls.reads-prior.reads,reader.calls.bytes-prior.bytes,
            reader.calls.offsets-prior.offsets,read_bytes()-before,g.cache->owned[0],g.cache->owned[1]);
    }
    scores.close();routes.close();io.close();need(scores&&routes&&io,"ready output close");return 0;
}
}
