"""Evidence checks for identical cgroups and aligned native step IO and clocks."""
import re


LIMITS=[1472<<20,1536<<20,0]


def scope_result(before,after):
    name=before["scope"]
    if (not re.fullmatch(r"run-[\w-]+\.scope",name) or after["scope"]!=name
            or any(s["limits"]!=LIMITS for s in (before,after))
            or not 0<before["peak"]<=after["peak"]):
        raise ValueError("wrong scope, memory.high/max/swap or peak")
    a,b=before["events"],after["events"]
    if any(b[k]<a[k] or a[k]<0 for k in ("oom","oom_kill","high","max")) or b["oom"] or b["oom_kill"]:
        raise ValueError("invalid cgroup events or OOM")
    return dict(over=max(0,after["peak"]-LIMITS[1]),peak=after["peak"],
                high_events=b["high"]-a["high"],max_events=b["max"]-a["max"])


def native_steps(log):
    clock=[tuple(map(int,m)) for m in re.findall(r"^history_step (\d+) (\d+) (\d+)$",log,re.M)]
    io=[tuple(map(int,m)) for m in re.findall(r"^history_io (\d+) (\d+) (\d+)$",log,re.M)]
    pos=[0,*range(16,64)]
    if ([(p,n) for p,n,_ in clock]!=[(p,16 if p==0 else 1) for p in pos]
            or [p for p,_,_ in io]!=pos or any(ns<=0 for _,_,ns in clock)
            or any(b<a or (j and a<io[j-1][2]) for j,(_,a,b) in enumerate(io))):
        raise ValueError("incomplete history, bad timing or regressing IO")
    return [ns/1e6 for _,_,ns in clock[:9]],[b-a for _,a,b in io[:9]]
