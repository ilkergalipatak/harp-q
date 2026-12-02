// Experimental read-only CPU backend. One thread, bounded batches, no kernel polling.
#include <linux/io_uring.h>
#include <linux/stat.h>
#include <sys/syscall.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <new>

namespace {
using U=std::uint64_t;
struct Mapping {
    unsigned char* p=nullptr; size_t n=0;
    int map(int fd,size_t size,off_t off){
        auto* v=mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_SHARED,fd,off);
        if(v==MAP_FAILED)return -errno;
        p=static_cast<unsigned char*>(v);n=size;
        return madvise(p,n,MADV_DONTFORK)<0?-errno:0;
    }
    ~Mapping(){if(p)munmap(p,n);}
    template<class T>T* at(unsigned off){return reinterpret_cast<T*>(p+off);}
};
unsigned load(const unsigned* p){return __atomic_load_n(p,__ATOMIC_ACQUIRE);}
void store(unsigned* p,unsigned v){__atomic_store_n(p,v,__ATOMIC_RELEASE);}
struct Ring {
    int fd=-1; pid_t pid=getpid(); long tid=syscall(SYS_gettid);
    Mapping shared,entries; io_uring_params cfg{};
    bool owner() const {return getpid()==pid && syscall(SYS_gettid)==tid;}
    ~Ring(){if(fd>=0)close(fd);}
    int init(unsigned depth){
        fd=syscall(SYS_io_uring_setup,depth,&cfg);
        if(fd<0)return -errno;
        if(!(cfg.features&IORING_FEAT_SINGLE_MMAP)||cfg.sq_entries!=depth||cfg.cq_entries<depth)return -EOPNOTSUPP;
        size_t n=std::max(cfg.sq_off.array+depth*sizeof(unsigned),
                          cfg.cq_off.cqes+cfg.cq_entries*sizeof(io_uring_cqe));
        int rc=shared.map(fd,n,IORING_OFF_SQ_RING);
        return rc?rc:entries.map(fd,depth*sizeof(io_uring_sqe),IORING_OFF_SQES);
    }
#ifdef HARPQ_STUDY_V4_CQE
#include "v4_study_cq.inc"
#endif
    int batch(int source,unsigned first,unsigned n,const U* offsets,const unsigned* lens,
              unsigned char* data,U* stats,U* trace){
        auto& s=cfg.sq_off;auto& c=cfg.cq_off;
        auto word=[&](unsigned off){return shared.at<unsigned>(off);};
        unsigned tail=load(word(s.tail)),head=load(word(c.head)),sqmask=load(word(s.ring_mask)),cqmask=load(word(c.ring_mask));
        if(load(word(s.head))!=tail||head!=load(word(c.tail)))return -EBUSY;
        auto* sq=entries.at<io_uring_sqe>(0);auto* cq=shared.at<io_uring_cqe>(c.cqes);
        for(unsigned j=0;j<n;++j){
            unsigned id=first+j,slot=(tail+j)&sqmask;auto& e=sq[slot];e={};
            e.opcode=IORING_OP_READ;e.fd=source;e.off=offsets[id];e.addr=reinterpret_cast<uintptr_t>(data);
            e.len=lens[id];e.user_data=id+1;word(s.array)[slot]=slot;data+=e.len;
            trace[3*id]=e.off;trace[3*id+1]=e.len;
        }
        store(word(s.tail),tail+n);
        for(unsigned done=0;done<n;){
            long rc=syscall(SYS_io_uring_enter,fd,n-done,0,0,nullptr,0);
            if(rc>0){++stats[0];stats[1]=std::max(stats[1],U(rc));}
            // Ordinary (non-SQPOLL) ring; the kernel head counts consumed SQEs,
            // including any partial progress across an interrupted enter.
            unsigned moved=load(word(s.head))-tail;
            if(moved<done||moved>n)std::abort();
            if(rc<=0 && !(rc<0&&errno==EINTR)){
                if(!moved){int err=rc<0?errno:EIO;store(word(s.tail),tail);return -err;}
                std::abort(); // kernel ownership cannot be proven; never release a live destination
            }
            done=moved;
        }
        stats[2]+=n;
#ifdef HARPQ_STUDY_V4_CQE
        if(notify)return harvest(first,n,lens,stats,trace,head,cqmask,cq);
#endif
        while(load(word(c.tail))-head<n){
            ++stats[3];
            long rc=syscall(SYS_io_uring_enter,fd,0,n,IORING_ENTER_GETEVENTS,nullptr,0);
            if(rc<0&&errno!=EINTR)std::abort();
        }
        if(load(word(c.tail))-head!=n||load(word(c.overflow))||load(word(s.dropped)))std::abort();
        std::array<bool,64> seen{};int error=0;
        for(unsigned j=0;j<n;++j){
            const auto& e=cq[(head+j)&cqmask];
            if(e.user_data<first+1||e.user_data>first+n||e.flags)std::abort();
            unsigned id=unsigned(e.user_data-1);if(seen[id-first])std::abort();seen[id-first]=true;
            ++stats[4];
            if(e.res<0 || unsigned(e.res)!=lens[id])error=e.res<0?e.res:-EIO;
            else{trace[3*id+2]=U(e.res);stats[5]+=U(e.res);}
        }
        store(word(c.head),head+n);
        return error;
    }
};
}

extern "C" int hq_mbl_ring_open(unsigned depth,void** handle){
    if(!handle||*handle||(depth!=1&&depth!=2&&depth!=64))return -EINVAL;
    auto* r=new(std::nothrow) Ring;if(!r)return -ENOMEM;
    int rc=r->init(depth);if(rc){delete r;return rc;}*handle=r;return 0;
}
extern "C" int hq_mbl_ring_close(void* handle){
    auto* r=static_cast<Ring*>(handle);if(!r||!r->owner())return -EINVAL;delete r;return 0;
}
template<bool V4>
static int read_extents(void* handle,int fd,const U* offsets,const unsigned* lens,unsigned n,
                                unsigned char* out,U bytes,U* stats,U* trace){
    auto* r=static_cast<Ring*>(handle);
    if(!r||!r->owner()||!offsets||!lens||!out||!stats||!trace||!n||n>224||bytes>16u*1024*1024)return -EINVAL;
    int flags=fcntl(fd,F_GETFL);if(flags<0)return -errno;if(!(flags&O_DIRECT)||(flags&O_ACCMODE)!=O_RDONLY)return -EBADF;
    struct statx st{};
    if(statx(fd,"",AT_EMPTY_PATH,STATX_BASIC_STATS|STATX_DIOALIGN,&st)<0)return -errno;
    if(!(st.stx_mask&STATX_DIOALIGN)||!st.stx_dio_mem_align||!st.stx_dio_offset_align)return -EOPNOTSUPP;
    if(!S_ISREG(st.stx_mode)||reinterpret_cast<uintptr_t>(out)%st.stx_dio_mem_align)return -EINVAL;
    constexpr U frame=35*4096;
    if constexpr(V4) if(st.stx_size!=448*frame || n>60 || bytes>72*frame)return -EINVAL;
    U total=0,end=0;
    for(unsigned j=0;j<n;++j){
        const U a=offsets[j],b=lens[j];
        if constexpr(V4){
            U stage=a/frame%4;
            if(a%frame || stage>2 || (b!=frame && !(stage==1 && b==2*frame)))return -EINVAL;
        }
        if((!V4&&a<12288)||((j||!V4)&&a<=end)||!b||a%4096||b%4096||a%st.stx_dio_offset_align||b%st.stx_dio_offset_align||
           total%st.stx_dio_mem_align||a>st.stx_size||b>st.stx_size-a||b>bytes-total)return -EINVAL;
        total+=b;end=a+b;
    }
    if(total!=bytes)return -EINVAL;
    std::fill_n(stats,6,U(0));
    for(unsigned first=0;first<n;){
        unsigned k=std::min(n-first,r->cfg.sq_entries);
        int rc=r->batch(fd,first,k,offsets,lens,out,stats,trace);if(rc)return rc;
        for(unsigned j=0;j<k;++j)out+=lens[first+j];
        first+=k;
    }
    return 0;
}

extern "C" int hq_mbl_ring_read(void* h,int fd,const U* offsets,const unsigned* lens,unsigned n,
                                unsigned char* out,U bytes,U* stats,U* trace){
    return read_extents<false>(h,fd,offsets,lens,n,out,bytes,stats,trace);
}
extern "C" int hq_v4_role_read(void* h,int fd,const U* offsets,const unsigned* lens,unsigned n,
                               unsigned char* out,U bytes,U* stats,U* trace){
    return read_extents<true>(h,fd,offsets,lens,n,out,bytes,stats,trace);
}
