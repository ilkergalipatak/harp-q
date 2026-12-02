// Experimental single-role read/validate replay. Not built by the serving target.
#define HARPQ_STUDY_V4_CQE
#include "mc1_band_uring_linux.cpp"
#include <atomic>
#include <omp.h>
extern "C" int hq_v4_validate(const unsigned char*,size_t,const std::int32_t*,int,
                              const unsigned char*,size_t,const unsigned char*,const unsigned char*,int,int);
namespace {
constexpr unsigned F=35*4096;
using B=unsigned char;
struct Jobs {
    B* slab;const B *pins,*name,*book;int up;
    std::array<unsigned,60> start{},length{};
    std::array<std::int32_t,72> ids{};
    std::atomic<bool> last{false};
    std::atomic<unsigned> bad{0},verified{0},early_start{0},early_end{0};
};
void release(void* ctx,unsigned id,bool ok,bool last){
    auto* j=static_cast<Jobs*>(ctx);
    if(last)j->last.store(true);
    if(!ok)return;
    #pragma omp task firstprivate(j,id)
    {
        if(!j->last.load())++j->early_start;
        unsigned s=j->start[id],n=j->length[id];
        int rc=hq_v4_validate(j->slab+s*F,n*F,j->ids.data()+s,n,j->pins,112*3*32,
                              j->name,j->book,j->up,1);
        if(rc)++j->bad;
        if(!j->last.load())++j->early_end;
        ++j->verified;
    }
}
}
extern "C" int hq_v4_completion(void* handle,int fd,const U* offsets,const unsigned* lens,unsigned n,
                                B* out,U bytes,U* stats,U* trace,const B* pins,const B* name,const B* book,
                                int up,int mode,U* witness){
    auto* r=static_cast<Ring*>(handle);
    if(!r||!r->owner()||r->cfg.sq_entries!=64||r->notify||!out||!offsets||!lens||!stats||!trace||
       !pins||!name||!book||!witness||(up!=0&&up!=1)||mode<0||mode>2||!n||n>(up?20u:60u))return -EINVAL;
    Jobs j{out,pins,name,book,up};unsigned frames=0;
    for(unsigned i=0;i<n;++i){
        U p=offsets[i]/F;unsigned k=lens[i]/F;
        if(offsets[i]%F||lens[i]%F||!k||k>2||p>=448||frames+k>72||
           (up?(p%4!=0||k!=1):!(p%4==1||(p%4==2&&k==1))))return -EINVAL;
        j.start[i]=frames;j.length[i]=k;
        for(unsigned t=0;t<k;++t)j.ids[frames++]=static_cast<std::int32_t>(p+t);
    }
    if(bytes!=U(frames)*F)return -EINVAL;
    std::fill_n(witness,3,U(0));std::fill_n(trace,3*n,U(0));
    int rc=0;
    if(mode==0){
        rc=read_extents<true>(r,fd,offsets,lens,n,out,bytes,stats,trace);
        if(rc)return rc;
        witness[0]=n;
        return hq_v4_validate(out,bytes,j.ids.data(),frames,pins,112*3*32,name,book,up,4);
    }
    r->notify=release;r->context=&j;r->barrier=mode==1;
    #pragma omp parallel num_threads(4) shared(rc,j)
    {
        #pragma omp master
        {
            if(omp_get_num_threads()!=4)rc=-EAGAIN;
            else rc=read_extents<true>(r,fd,offsets,lens,n,out,bytes,stats,trace);
        }
        // Implicit barrier joins every task before slab reuse, including errors.
    }
    r->notify=nullptr;r->context=nullptr;
    witness[0]=j.verified.load();witness[1]=j.early_start.load();witness[2]=j.early_end.load();
    if(rc)return rc;
    if(witness[0]!=n)return -EIO;
    return j.bad.load()?1:0;
}
