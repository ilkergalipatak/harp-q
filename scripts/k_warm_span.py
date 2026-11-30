"""Joint wall-time accounting on the single client's CLOCK_MONOTONIC epoch."""
from collections import Counter, defaultdict
from statistics import mean

from k_warm_capture import ADAPTER,CALLEE,TARGET


def representative(plain,traced):
    """Four matched means (2 histories x reversed order); qualify before attributing a bottleneck."""
    if len(plain)!=4 or len(traced)!=4 or min(*plain,*traced)<=0:
        raise ValueError("incomplete warm observer controls")
    diffs=[b/a-1 for a,b in zip(plain,traced,strict=True)]
    change=sum(traced)/sum(plain)-1
    return dict(change=change,pairs=diffs,passed=abs(change)<=.10 and max(map(abs,diffs))<=.20)


def partition(start,end,host,device):
    if not 0<start<end:raise ValueError("invalid forward interval")
    edges=defaultdict(Counter);edges[start];edges[end]
    for rows,cpu in ((host,True),(device,False)):
        for key,a,b in rows:
            if not start<=a<b<=end:raise ValueError("activity outside synchronized forward")
            label=("cpu:" if cpu else "gpu:")+key
            if not cpu and key not in ("kernel","copy"):raise ValueError("unknown device activity")
            edges[a][label]+=1;edges[b][label]-=1
    active=Counter();joint=Counter();prev=start
    for t,deltas in sorted(edges.items()):
        if t>prev:
            c=[k[4:] for k,v in active.items() if k.startswith("cpu:") for _ in range(v)]
            if len(c)>1:raise ValueError("overlapping serial host calls")
            k=active["gpu:kernel"]>0;m=active["gpu:copy"]>0
            gpu="both" if k and m else "kernel" if k else "copy" if m else "idle"
            joint[(c or ["other"])[0]+"/"+gpu]+=t-prev
        active.update(deltas);prev=t
    return {"joint":dict(joint)}


def verify_copies(rows,host,weights):
    hs=Counter([8,*weights,*(v[2] for v in host)])
    ds=Counter([8,*(v[1] for v in host)])
    observed={k:Counter(v[2] for v in rows if v[3:5]==[1,k]) for k in (1,2,8)}
    if observed[1]!=hs or observed[2]!=ds or any(v[3]==1 and v[4] not in observed for v in rows):
        raise ValueError("missing copy, wrong direction or bytes")
    return {name+"_bytes":sum(b*n for b,n in observed[k].items())
            for k,name in ((1,"h2d"),(2,"d2h"),(8,"d2d"))}


def account(trace,req,raw):
    if ([s["i"] for s in trace["steps"]]!=list(TARGET) or
        (trace["adapter"],trace["cupti"])!=(ADAPTER,CALLEE) or not trace["device"]):
        raise ValueError("different library or sample")
    for a,b,size,kind,sub,dev,stream in trace["device"]:
        if not (0<a<b and dev==0 and stream>=0 and kind in (0,1,2) and size>=0):
            raise ValueError("invalid device clock or identity")
    reports=[]
    for s in trace["steps"]:
        i=s["i"];step=req["steps"][i];lo,hi=s["start"],s["end"]
        if not (hi-lo==step["ns"] and int(raw["events"][i][0].split()[-1])<lo<hi<=
                int(raw["events"][i+1][0].split()[-1])):
            raise ValueError("cannot bind token wall clock")
        transfer=step["scope"]["transfer"];hosts=transfer["host"]
        cpu=iter(s["host"]);n_host=0;spans=[]
        for key,_,_,_ in step["traffic"]:
            h=hosts[n_host] if n_host<len(hosts) and key==hosts[n_host][0] else None
            for j,expected in enumerate(("input","dot","return") if h else ("submit",)):
                name,k,a,b=next(cpu)
                if name!=key or k!=expected or (h and (b-a!=h[j+3] or (j and a!=spans[-1][2]))):
                    raise ValueError("interval not from the real host operation")
                spans.append((k,a,b))
            n_host+=bool(h)
        if n_host!=len(hosts) or n_host!=80 or next(cpu,None) is not None or len(step["traffic"])!=224:
            raise ValueError("partial forward")
        rows=[v for v in trace["device"] if v[0]<hi and v[1]>lo]
        kernels=sum(v[3]==0 for v in rows)
        if kernels<144 or not any(v[3]==1 for v in rows):raise ValueError("incomplete device trace")
        stats=partition(lo,hi,spans,[("kernel" if v[3]==0 else "copy",v[0],v[1]) for v in rows])
        stats.update(verify_copies(rows,hosts,[v[3] for v in step["traffic"] if v[3]]))
        stats.update(kernels=kernels,copies=sum(v[3]==1 for v in rows),ns=hi-lo)
        reports.append(stats)
    return reports


def summary(cases):
    arms={m:[cases[f"t{rep}-g4-r{row}-{h}-{m}"] for rep in (0,1)
             for row,h in ((1,"own"),(3,"common"))] for m in ("plain","span")}
    gate={k:representative(*[[v[k] for v in arm] for arm in arms.values()]) for k in ("sample_forward","sample_wire")}
    samples=[s for v in arms["span"] for s in v["sample"]]
    joint={k:mean(s["joint"].get(k,0) for s in samples)/1e6 for k in sorted(set().union(*(s["joint"] for s in samples)))}
    return dict(cases=cases,observer=gate,representative=all(v["passed"] for v in gate.values()),joint_ms=joint,
                wall_ms=mean(s["ns"] for s in samples)/1e6,
                sample_ms={m:{k:mean(v[k] for v in vs) for k in gate} for m,vs in arms.items()},
                formal_gate=False)
