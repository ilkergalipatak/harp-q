"""Independent eligibility and registered batch-one time comparisons."""
import numpy as np

def admit_repeat(passed, original, replication):
    if (passed is not True or len(original)!=10 or len(replication)!=10
            or original[:2]!=replication[:2] or len(set(original))!=10
            or len(set(replication))!=10 or set(original[2:]) & set(replication[2:])):
        raise ValueError("replication requires a passing pilot and eight disjoint scored prompts")

def expected_staged(raw,order):
    # (..., layer, sorted expert, projection, receipt columns)
    if order.shape[-1]!=8 or raw.shape!=order.shape+(2,8):
        raise ValueError("incomplete selected expert trace")
    ids=np.sort(order,-1);refine=(ids[...,None]==order[...,:2][...,None,:]).any(-1)
    depth=3+refine;held=raw[...,0,7]
    disk=(held==0)|(depth==4)
    if (not (np.diff(ids,axis=-1)>0).all() or not np.isin(held,[0,1,2]).all()
            or not (raw[...,1]==ids[...,None]).all() or not (raw[...,2]==[0,1]).all()
            or not (raw[...,3]==depth[...,None]).all() or not (raw[...,4]==raw[...,3]).all()
            or not (raw[...,7]==held[...,None]).all() or not ((raw[...,5]>0)==disk[...,None]).all()):
        raise ValueError("unexpected route, precision, tier or read")
    return disk[...,1:].sum(axis=(-1,-2))

def compare(periods,budget,*,steps=16):
    x=np.asarray(periods,dtype="f8")
    if steps not in (16,48) or budget not in ("tight","wide") or x.shape!=(4,8,steps) or not np.isfinite(x).all() or x.min()<=0:
        raise ValueError("incomplete timing study")
    a,b=(x[[0,3]],x[[1,2]]) if budget=="tight" else (x[[1,2]],x[[0,3]])
    mean=b.mean()/a.mean();p95=np.quantile(b,.95)/np.quantile(a,.95)
    adjacent=b.mean(axis=(1,2))/a.mean(axis=(1,2));wins=int((b.mean(axis=(0,2))<a.mean(axis=(0,2))).sum())
    return dict(mean_ms=[float(v.mean()/1e6) for v in (a,b)],p95_ms=[float(np.quantile(v,.95)/1e6) for v in (a,b)],
                mean_ratio=float(mean),p95_ratio=float(p95),adjacent_ratios=adjacent.tolist(),prompt_wins=wins,
                passes=bool(mean<=.95 and p95<=.95 and adjacent.max()<1 and wins>=6))
