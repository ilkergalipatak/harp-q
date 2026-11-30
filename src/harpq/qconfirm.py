"""Blind, guarded fixed-quota sampling and paired full-panel confirmation."""
import math
import json
import numpy as np
from .lazy_experts import bound_bytes

SEAL="5694b949aa29dbb87cec40d1bf3c0c44dec2dc84fe94d010170365a131780b47"
PANEL="d8fc80620098c8f8fb61c23f529e2419d84bae80083b757586f215386a506964"


def source_intervals(corpus,starts,rows):
    """Prove that each recorded 65-ID history came from its claimed source position."""
    a=np.asarray(corpus);x=np.asarray(rows)
    if (a.ndim!=1 or x.shape!=(len(starts),65) or a.dtype.kind not in "iu"
            or x.dtype.kind not in "iu" or not len(starts) or len(set(starts))!=len(starts)):
        raise ValueError("invalid prior source geometry")
    for offset,row in zip(starts,x,strict=True):
        if type(offset) is not int or not 0<=offset<=len(a)-65 or not np.array_equal(a[offset:offset+65],row):
            raise ValueError("prior rows do not match the verified corpus")
    return [(s,s+65) for s in starts]


def chunk_pin(seal,index):
    rec=json.loads(bound_bytes(seal,SEAL,65536))
    if type(index)!=int or not 0<=index<8 or rec["panel"]!=PANEL or len(set(rec["chunks"]))!=8:
        raise ValueError("invalid confirmation shard")
    return rec["chunks"][index]


def freeze_starts(corpus,blocked,prior,strata,per,seed):
    a=np.asarray(corpus)
    if a.ndim!=1 or a.dtype.kind not in "iu" or min(strata,per)<=0 or len(a)<65*strata*per:
        raise ValueError("invalid confirmation geometry")
    n=len(a);ok=np.ones(n-64,dtype=bool);used=set();chosen=[]
    def grams(v):
        v=np.asarray(v,dtype="<i8")
        if v.ndim!=1:raise ValueError("invalid prior row")
        return {v[i:i+12].tobytes() for i in range(len(v)-11)}
    def exclude(lo,hi):
        if not 0<=lo<hi<=n:raise ValueError("invalid prior interval")
        ok[max(0,lo-128):hi+64]=False
    for lo,hi in blocked:
        exclude(lo,hi);used.update(grams(a[lo:hi]))
    for row in prior:used.update(grams(row))
    rng=np.random.default_rng(seed)
    for j in range(strata):
        lo=j*n//strata;hi=(j+1)*n//strata
        for at in rng.permutation(np.arange(lo,hi-64)):
            s=int(at)
            if not ok[s]:continue
            g=grams(a[s:s+65])
            if used.isdisjoint(g):
                chosen.append(s);exclude(s,s+65);used.update(g)
                if len(chosen)==(j+1)*per:break
        else:raise ValueError(f"no complete blind quota for stratum {j}")
    return sorted(chosen)


def decision(scores):
    if set(scores)!={"micro","dynamic472","staticmicro","external"}:raise ValueError("missing comparator")
    w={k:np.asarray(v,dtype="f8") for k,v in scores.items()}
    if any(v.shape!=(512,) or not np.isfinite(v).all() or v.min()<0 for v in w.values()):
        raise ValueError("need 512 complete finite losses per arm")
    checks={}
    for width in (2,16):
        blocks=512//width;draw=np.random.default_rng(620300).integers(0,blocks,size=(10000,blocks))
        checks[width]={}
        for k in ("external","dynamic472","staticmicro"):
            d=(w["micro"]-w[k]).reshape(blocks,width).mean(1)
            upper=float(np.quantile(d[draw].mean(1),.95));mean=float(d.mean())
            checks[width][k]=dict(delta=mean,upper=upper,ppl_pct=100*math.expm1(mean),
                                   upper_pct=100*math.expm1(upper),wins=int((w["micro"]<w[k]).sum()))
    def passes(c):
        return (c["external"]["upper"]<=math.log(1.01) and c["dynamic472"]["upper"]<=math.log(1.005)
                and c["staticmicro"]["delta"]<0)
    return dict(nll={k:float(v.mean()) for k,v in w.items()},ppl={k:round(math.exp(v.mean()),10) for k,v in w.items()},
                primary=checks[2],coarse=checks[16],pass_primary=passes(checks[2]),
                pass_all=passes(checks[2]) and passes(checks[16]))
