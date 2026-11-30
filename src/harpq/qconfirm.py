"""Blind, guarded fixed-quota sampling and paired full-panel confirmation."""
import math
import json
import re
import numpy as np
from . import k_requests
from .lazy_experts import bound_bytes

SEAL="5694b949aa29dbb87cec40d1bf3c0c44dec2dc84fe94d010170365a131780b47"
PANEL="d8fc80620098c8f8fb61c23f529e2419d84bae80083b757586f215386a506964"
PLAY="86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"


def check_placement(record,layers,stderr=None):
    if layers not in (14,33) or record.get("gpu_layers",33)!=layers:
        raise ValueError("external placement mismatch")
    if stderr is not None and re.findall(r"offloaded (\d+)/33 layers to GPU",stderr)!=[str(layers)]:
        raise ValueError("external loader did not confirm the registered placement")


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


def locked_panel(seal,second_seal=None):
    # The second digest must come from an independently archived pre-score seal.
    rec=json.loads(bound_bytes(seal,SEAL if second_seal is None else second_seal,65536))
    chunks=rec["chunks"];s=rec["starts"]
    def digest(h):return isinstance(h,str) and re.fullmatch("[0-9a-f]{64}",h) is not None
    if (not digest(rec["panel"]) or len(chunks)!=8 or not all(map(digest,chunks))
            or len(set(chunks))!=8 or len(s)!=512 or not all(type(v) is int for v in s)
            or any(b-a<129 for a,b in zip(s,s[1:]))):
        raise ValueError("invalid confirmation geometry")
    if second_seal is None:
        n=334660
        if (rec["panel"],rec["seed"],rec["blocked"])!=(PANEL,620403,959):
            raise ValueError("not the original WikiText panel")
    else:
        n=361972
        if (rec.get("first_source_seal"),rec.get("requests_seal"),rec["source"],rec["seed"],rec["blocked"])!=(
                SEAL,k_requests.SEAL,PLAY,620430,514):
            raise ValueError("not the registered second source")
    if any(not j*n//32<=v<=((j+1)*n//32)-65 for j in range(32) for v in s[j*16:j*16+16]):
        raise ValueError("confirmation strata changed")
    return rec


def chunk_pin(seal,index,second_seal=None):
    if type(index)!=int or not 0<=index<8:
        raise ValueError("invalid confirmation shard")
    return locked_panel(seal,second_seal)["chunks"][index]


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


def _window_losses(scores):
    v=np.asarray(scores,dtype=np.float64)
    if v.shape!=(512,) or not np.isfinite(v).all() or np.any(v<0):
        raise ValueError("expected 512 finite, nonnegative mean losses per arm")
    return v


def window_risk(candidate, comparator):
    """Descriptive paired PPL changes for one complete equal-length confirmation panel."""
    d=np.sort(_window_losses(candidate)-_window_losses(comparator))
    def pct(value):return 100*math.expm1(value)
    stats={name:pct(d[math.ceil(q*len(d))-1]) for name,q in
           (('p05_pct',.05),('p50_pct',.5),('p95_pct',.95))}
    return dict(**stats,min_pct=pct(d[0]),max_pct=pct(d[-1]),
                panel_pct=pct(math.fsum(d)/len(d)),wins=int((d<0).sum()),ties=int((d==0).sum()),
                worse_gt1pct=int((d>math.log1p(.01)).sum()),worse_gt5pct=int((d>math.log1p(.05)).sum()),
                better_gt5pct=int((d<math.log1p(-.05)).sum()))


def tail_overlap(band,alternative,external):
    """Complete matched 2x2 table of >5% PPL losses versus the same Q4 control."""
    ref=_window_losses(external)
    b,a=(_window_losses(v)-ref>math.log1p(.05) for v in (band,alternative))
    return dict(both=int((b&a).sum()),band_only=int((b&~a).sum()),
                alternative_only=int((~b&a).sum()),neither=int((~b&~a).sum()))


def placement_replay(original,hybrid):
    """Freeze all HARP arms; only replace the paired external comparator."""
    if "external" not in original:raise ValueError("missing full-offload reference")
    result=decision(dict(original,external=hybrid))
    result["hybrid_vs_full"]=window_risk(hybrid,original["external"])
    return result
