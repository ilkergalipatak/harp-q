"""Partition consumer wait, not producer service, on a single CPU monotonic clock."""


def cold_service(frames,expected):
    inventory=((n,i,size) for n,sizes in expected for i,size in enumerate(sizes))
    prev=read=verify=total=0
    for frame,identity in zip(frames,inventory,strict=True):
        n,i,size,start,middle,end=frame
        if (n,i,size)!=identity or not (0<start<=middle<=end and prev<=start):
            raise ValueError("invalid serial prefill frame")
        read+=middle-start;verify+=end-middle;total+=size;prev=end
    return dict(frames=len(frames),bytes=total,read=read,verify=verify)


def account(frames,jobs,expected):
    def require(ok):
        if not ok:raise ValueError("inconsistent frame, clock or dense schedule")
    pos=last_end=last_resume=0
    total=read=verify=read_wait=verify_wait=wait=0
    for job,(name,sizes) in zip(jobs,expected,strict=True):
        key,start,end,demand,resume=job
        require(key==name and 0<start<=end<=resume and 0<demand<=resume
                and start>=last_end and demand>=last_resume)
        last_end,last_resume=end,resume
        edge=start
        for i,size in enumerate(sizes):
            require(pos<len(frames))
            n,k,b,t0,t1,t2=frames[pos];pos+=1
            require((n,k,b)==(name,i,size) and edge<=t0<=t1<=t2<=end)
            edge=t2
            read+=t1-t0;verify+=t2-t1;total+=b
            read_wait+=max(0,t1-max(demand,t0));verify_wait+=max(0,t2-max(demand,t1))
        wait+=resume-demand
    require(pos==len(frames))
    return dict(bundles=len(jobs),frames=pos,bytes=total,read=read,verify=verify,
                read_wait=read_wait,verify_wait=verify_wait,other_wait=wait-read_wait-verify_wait,wait=wait)
