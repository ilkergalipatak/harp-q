// Opt-in study only, included inside Ring. The owner alone touches SQ/CQ state.
void* context=nullptr;
void (*notify)(void*,unsigned,bool,bool)=nullptr;
bool barrier=false;
int harvest(unsigned first,unsigned n,const unsigned* lens,U* stats,U* trace,
            unsigned head,unsigned mask,io_uring_cqe* cq){
    auto word=[&](unsigned off){return shared.at<unsigned>(off);};
    auto& c=cfg.cq_off;unsigned count=0;std::array<bool,64> seen{};int error=0;
    while(count<n){
        unsigned available=load(word(c.tail))-head;
        if(available>n-count||load(word(c.overflow))||load(word(cfg.sq_off.dropped)))std::abort();
        if(!available||(barrier&&available<n)){
            ++stats[3];
            long rc=syscall(SYS_io_uring_enter,fd,0,barrier?n:1,IORING_ENTER_GETEVENTS,nullptr,0);
            if(rc<0&&errno!=EINTR)std::abort();
            continue;
        }
        const bool last_visible=available==n-count;
        for(unsigned j=0;j<available;++j){
            const auto e=cq[(head+j)&mask];
            if(e.user_data<first+1||e.user_data>first+n||e.flags)std::abort();
            unsigned id=unsigned(e.user_data-1);
            if(seen[id-first])std::abort();
            seen[id-first]=true;++stats[4];++count;
            bool ok=e.res>=0&&unsigned(e.res)==lens[id];
            if(ok){trace[3*id+2]=U(e.res);stats[5]+=U(e.res);}
            else error=e.res<0?e.res:-EIO;
            notify(context,id,ok,barrier||last_visible);
        }
        head+=available;store(word(c.head),head);
    }
    return error;
}
