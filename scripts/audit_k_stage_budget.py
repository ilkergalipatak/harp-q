"""Predict each deliberate counter change against the immutable prefill/steady oracle."""
from copy import deepcopy
from harpq.k_resident import cost
from harpq.k_stage_budget import stage_plan
from audit_k_host import need


def expected(ref,index,mode):
    slots=ref["slots"];costs={n:cost(n,index[n])[1] for n in slots}
    old=max(costs[n] for n in slots if slots[n]=="ram")
    cap,kept=stage_plan(costs,slots,old);wanted=set(kept);moved=sum(costs[n] for n in wanted)
    need((old,cap,len(kept),moved)==(48168960,2359296,3,7077888),"different placement frontier")
    r=deepcopy(ref)
    for i,step in enumerate(r["steps"]):
        t=step["scope"]["transfer"]
        if not i:continue
        need(set(t["uploads"])==wanted and len(t["uploads"])==3 and t["slot_bytes"]==old,"changed reference uploads")
        if mode=="size":t["slot_bytes"]=cap
        if mode=="keep":
            t.update(slot_bytes=0,uploads=[])
            step["occupied"][0]-=moved;step["occupied"][1]+=moved
            for j,(n,depth,file,dma) in enumerate(step["traffic"]):
                if n not in wanted:continue
                need(step["sources"][j]=="ram" and file==0 and dma==costs[n],"unexpected reference source")
                if i>1:step["traffic"][j][3]=0;step["sources"][j]="gpu"
    return r


def stage_events(r,ref,mode):
    for i,(s,b) in enumerate(zip(r["steps"],ref["steps"],strict=True)):
        t=s["scope"]["transfer"]
        names=b["scope"]["transfer"]["uploads"] if i==1 and mode=="keep" else []
        if mode!="base":
            need(t["old_capacity"]==48168960 and t["reachable_capacity"]==2359296 and not t["fallback"] and
                 t["moved"]==[[n,2359296] for n in names],"incorrect on-demand promotion")
        else:need("moved" not in t,"unexpected promotion")
        a,peak,reserved,rpeak=s["memory"]
        need(0<a<=peak<=rpeak and a<=reserved<=rpeak and s["occupied"][1]+2*t["slot_bytes"]<=a,
             "invalid allocator accounting")


def memory_gate(a,b):
    from audit_k_gate import contrast
    c=contrast(a,b)
    if "clock" not in c:return dict(**c,memory_pass=False)
    diffs=[x[0]-y[0] for old,new in zip(a,b,strict=True) for x,y in zip(old["mem"][1:],new["mem"][1:],strict=True)]
    not_higher=all(all(new["mem"][-1][i]<=old["mem"][-1][i] for i in (1,3)) for old,new in zip(a,b,strict=True))
    return dict(**c,min_live_saved=min(diffs),peak_not_higher=not_higher,
                memory_pass=not_higher and min(diffs)>=64<<20 and c["clock"]["gain"]>=-.05 and
                c["p95_ratio"]<=1.05 and c["ttft_ratio"]<=1.05 and all(v["peak"]<=4<<30 for v in a+b))
