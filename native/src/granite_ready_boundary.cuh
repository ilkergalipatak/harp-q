// Isolated trained-boundary qualification. No supplied routes, expected outputs, or retained experts.
#include "ready_experts.hpp"
static int ready_boundary(char** argv){
    gn::Reader reader(argv[2],argv[3],false,true);reader.use_trained_frames(argv[6]);
    auto inputs=gn::small(argv[4],336*2048,"d381b0795c06ff77aff69319ea51545812f9b4f9933199aa89fa85bce7cb5b85");
    auto routers=gn::small(argv[5],24*32*2048,"758a8462381a04d503f993d95c3d95b46c5c8526b459860b6bc4c2c4595216e9");
    need(gx_probe(),"GPU probe");struct Report{~Report(){gx_report();}} report;
    Engine g;send(g.router,routers.data(),routers.size()/2);
    struct Lane{B *x,*z,*gates,*up,*act,*down,*mix;};
    constexpr int nx=1024,nr=32,ng=8,nu=8192,na=4096,nd=8192,nm=1024;
    B* extra=alloc<B>(nx+nr+ng+nu+na+nd+nm);
    struct Release{B* p;~Release(){cudaFree(p);}} release{extra};
    Lane lanes[2]={{g.x,g.z,g.gates,g.up,g.act,g.down,g.mix},{}};
    auto take=[p=extra](int n)mutable{B* v=p;p+=n;return v;};
    lanes[1]={take(nx),take(nr),take(ng),take(nu),take(na),take(nd),take(nm)};
    std::ofstream out(argv[7],std::ios::binary),io(argv[8]);need(bool(out)&&bool(io),"output open");
    size_t h2d=0;auto before=read_bytes();
    for(int t=0;t<7;++t)for(int l=0;l<24;++l){
        int ids[2][8];
        for(int j=0;j<2;++j){
            auto& v=lanes[j];send(v.x,inputs.data()+2048*((j*7+t)*24+l),nx);
            g.dot(g.router+l*32*1024,v.x,v.z,nr,nx);
            select8<<<1,1>>>(v.z,g.order,v.gates);
            cudaok(cudaMemcpy(ids[j],g.order,sizeof(ids[j]),cudaMemcpyDeviceToHost));
        }
        auto wanted=gn::ready_experts(ids);
        for(int e=0;e<32;++e){
            const auto& u=wanted[e];int depth=std::max(u.depth[0],u.depth[1]);
            if(!depth)continue;
            reader.begin_pair(l,e,0,depth);
            size_t file=0,payload=0;
            for(int p=0;p<2;++p){
                auto prefix=reader.load(l,e,p,depth);
                need(prefix.depth==depth,"qualification requires full trained prefix");
                send(g.data,prefix.body.data(),prefix.body.size());file+=prefix.file;payload+=prefix.body.size();
                int c=p?512:1024,last=0;
                for(int j=0;j<2;++j)if(u.depth[j]){
                    auto& v=lanes[j];int s=u.slot[j],d=u.depth[j];
                    if(last!=d){
                        dequant<<<1024*c/256,256>>>(g.data,g.weight,c,d);cudaok(cudaGetLastError());last=d;
                    }
                    g.dot(g.weight,p?v.act+s*512:v.x,p?v.down+s*1024:v.up+s*1024,1024,c);
                    if(!p){activate<<<2,256>>>(v.up+s*1024,v.act+s*512);cudaok(cudaGetLastError());}
                }
            }
            h2d+=payload;io<<t<<' '<<l<<' '<<e<<' '<<u.depth[0]<<' '<<u.depth[1]<<' '<<file<<' '<<payload<<'\n';
        }
        for(int j=0;j<2;++j){
            auto& v=lanes[j];combine<<<4,256>>>(v.down,v.gates,v.mix);cudaok(cudaGetLastError());
            dump(out,v.z,nr);out.write(reinterpret_cast<char*>(ids[j]),sizeof(ids[j]));
            dump(out,v.gates,ng);dump(out,v.up,nu);dump(out,v.act,na);dump(out,v.down,nd);dump(out,v.mix,nm);
        }
    }
    std::fprintf(stderr,"GNREADY %zu %zu %zu %zu %lld\n",reader.calls.opens,reader.calls.reads,reader.calls.bytes,h2d,read_bytes()-before);
    out.close();io.close();need(bool(out)&&bool(io),"output close");return 0;
}
