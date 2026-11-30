// Optional Linux native AIO (not io_uring). One synchronous owner, no buffered fallback.
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <array>

using U=std::uint64_t;
static_assert(sizeof(aio_context_t)==sizeof(U));
constexpr int maxq=64, block=4096;
extern "C" int hq_leaf_queue_open(int depth,aio_context_t* ctx){
  if(!ctx || *ctx || depth<=0 || depth>maxq)return -EINVAL;
  return syscall(SYS_io_setup,depth,ctx)<0 ? -errno : 0;
}
extern "C" int hq_leaf_queue_close(aio_context_t* ctx){
  if(!ctx)return -EINVAL;
  if(!*ctx)return 0;
  long rc;do{rc=syscall(SYS_io_destroy,*ctx);}while(rc<0 && errno==EINTR);
  if(rc<0)return -errno;
  *ctx=0;return 0;
}
extern "C" int hq_leaf_reads(aio_context_t* ctx,int depth,int fd,unsigned char* buf,U bytes,
                              const std::int64_t* ids,int n,int pages,U* receipt){
  if(!ctx || !*ctx || depth<1 || depth>maxq || !buf || !ids || !receipt || n<1 || n>pages ||
     pages>3584 || bytes!=U(n)*block || reinterpret_cast<uintptr_t>(buf)%block)return -EINVAL;
  for(int i=0;i<n;i++)if(ids[i]<0 || ids[i]>=pages || (i && ids[i]<=ids[i-1]))return -EINVAL;
  struct stat st{};int flags=fcntl(fd,F_GETFL);
  if(flags<0 || fstat(fd,&st)<0)return -errno;
  if(!(flags&O_DIRECT) || !S_ISREG(st.st_mode) || st.st_size!=int64_t(pages)*block)return -EBADF;
  std::fill_n(receipt,5,U(0));
  std::array<iocb,maxq> ops;std::array<iocb*,maxq> ptrs;std::array<io_event,maxq> events;
  int page=0;
  while(page<n){
    int count=0;
    while(page<n && count<depth){
      int begin=page++;
      while(page<n && ids[page]==ids[page-1]+1)++page;
      auto &op=ops[count];op={};
      op.aio_data=count;op.aio_lio_opcode=IOCB_CMD_PREAD;op.aio_fildes=fd;
      op.aio_buf=reinterpret_cast<uintptr_t>(buf+size_t(begin)*block);
      op.aio_nbytes=U(page-begin)*block;op.aio_offset=ids[begin]*block;
      ptrs[count]=&op;++count;
    }
    for(int pos=0;pos<count;){
      long sent;
      do{sent=syscall(SYS_io_submit,*ctx,count-pos,ptrs.data()+pos);}while(sent<0 && errno==EINTR);
      if(sent<=0)return sent<0 ? -errno : -EIO;
      receipt[0]+=sent;++receipt[1];receipt[2]=std::max(receipt[2],U(sent));
      std::array<bool,maxq> done{};int error=0;
      for(int remaining=sent;remaining;){
        long got;do{got=syscall(SYS_io_getevents,*ctx,1,remaining,events.data(),nullptr);}while(got<0 && errno==EINTR);
        if(got<=0){
          int e=got<0 ? errno : EIO;
          // Never return a pinned buffer to its caller with an unaccounted kernel write.
          if(hq_leaf_queue_close(ctx))std::abort();
          return -e;
        }
        for(int j=0;j<got;++j){
          const auto &v=events[j];
          if(v.data<U(pos) || v.data>=U(pos+sent) || done[v.data] ||
             v.obj!=reinterpret_cast<uintptr_t>(&ops[v.data])){error=EIO;continue;}
          done[v.data]=true;
          if(v.res2 || v.res<0 || U(v.res)!=ops[v.data].aio_nbytes)error=v.res<0 ? int(-v.res) : EIO;
          else {receipt[3]+=v.res;++receipt[4];}
        }
        remaining-=got;
      }
      if(error)return -error;
      pos+=sent;
    }
  }
  return receipt[3]==bytes && receipt[0]==receipt[4] ? 0 : -EIO;
}
