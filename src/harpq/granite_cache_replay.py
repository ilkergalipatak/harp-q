"""Independent chronological cache oracle; no torch, weights, or disk decoder."""
import numpy as np
from .granite_selected import _routes
from .granite_rtn_wire import projection_bill


def expected_trace(ids,priority,g):
    x=_routes(ids);priority=np.asarray(priority)
    if (x.ndim!=3 or priority.shape!=(x.shape[1],32) or
            not np.all(np.sort(priority,axis=1)==np.arange(32)) or g not in (0,1,2,4)):
        raise ValueError("invalid placement")
    n,layers,_=x.shape;rows=[];per=np.zeros((n,2),dtype="i8");owned=np.zeros(2,dtype="i8")
    for l in range(layers):
        pair=[];rank=np.argsort(priority[l])
        for part in ("input","output"):
            base=np.array(projection_bill(part,3));high=np.array(projection_bill(part,4))
            seen=set();trace=[]
            for t,ids in enumerate(x[:,l]):
                actual=[]
                for e in sorted(ids.tolist()):
                    tier="gpu" if rank[e]<g else "ram" if rank[e]<3*g else "disk"
                    hit=tier if e in seen else "disk";d=4 if e in ids[:2] else 3
                    f,h=(high if d==4 else base).tolist()
                    if hit!="disk":f-=int(base[0])
                    if hit=="gpu":h-=int(base[1])
                    if tier!="disk" and e not in seen:
                        seen.add(e);owned[int(tier=="ram")]+=base[1]
                    per[t]+=(f,h);actual.append([e,d,hit,f,h])
                trace.append(actual)
            pair.append(trace)
        rows.append(pair)
    return rows,per,owned


def clock_result(ns):
    x=np.asarray(ns,dtype="f8")/1e6
    if x.shape!=(6,4,2,7) or not np.isfinite(x).all() or x.min()<=0:raise ValueError("incomplete six-period clock")
    cells={}
    for k,idx in (("zero",[0,5]),("frequency2",[1,4]),("frequency4",[2,3])):
        cells[k]=[]
        for req in (0,1):
            v=x[idx,:,req,4:]
            c=dict(n=v.size,mean_ms=float(v.mean()),p95_ms=float(np.quantile(v,.95)),period_means=v.mean(axis=(1,2)).tolist())
            if k!="zero":c["pass"]=all(c[m]<=.9*cells["zero"][req][m] for m in ("mean_ms","p95_ms"))
            cells[k].append(c)
    return cells
