"""Exclusive host-side attribution; never adds a CUDA barrier or a device clock."""
from collections import defaultdict
from math import isfinite
from time import monotonic_ns
from .mistral_spec import PROJECTIONS


def attach(engine,clock=monotonic_ns):
    rows=[]
    def wrap(owner,field,slot):
        fn=getattr(owner,field)
        def timed(*args,**kwargs):
            if not slot:rows.append([args[0],None,None,None,None])
            row=rows[-1];i=slot+1
            if row[i] is not None:raise ValueError('duplicate phase')
            start=clock();result=fn(*args,**kwargs);end=clock()
            row[i]=[start,end]
            return result
        setattr(owner,field,timed)
    wrap(engine,'linear',0);wrap(engine.base,'acquire',1)
    wrap(engine.base.reader,'load',2);wrap(engine.base,'upload',3)
    return rows


def partition(rows,names,tiers,wall,bounds=None):
    """Sum disjoint intervals. Upload includes any waiting in the host call, not pure DMA."""
    def span(pair):
        if (not isinstance(pair,list) or len(pair)!=2 or any(type(x)!=int for x in pair)
                or not 0<=pair[0]<=pair[1]):raise ValueError('invalid host interval')
        return pair[1]-pair[0]
    if type(wall)!=int or wall<=0 or not rows:raise ValueError('missing host wall')
    if bounds is not None and span(bounds)!=wall:raise ValueError('wrong wall')
    out=defaultdict(int);previous=0 if bounds is None else bounds[0]
    for r,n,tier in zip(rows,names,tiers,strict=True):
        name,call,acq,read,upload=r
        parts=name.split('.',3)
        if (name!=n or len(parts)!=4 or parts[:2]!=['model','layers'] or not parts[2].isdigit()
                or parts[3] not in PROJECTIONS or tier not in ('disk','ram','gpu')):raise ValueError('wrong route')
        kind={'mlp.down_proj':'down','mlp.up_proj':'up','mlp.gate_proj':'gate'}.get(parts[3],'attention')
        total=span(call);base=span(acq)
        if (call[0]<previous or not call[0]<=acq[0]<=acq[1]<=call[1] or
            (read is not None)!=(tier=='disk') or (upload is not None)!=(tier!='gpu')):
            raise ValueError('invalid projection nesting or source')
        last=acq[0];inner=0
        for k,p in (('read',read),('upload',upload)):
            dt=0 if p is None else span(p)
            if p is not None:
                if not last<=p[0]<=p[1]<=acq[1]:raise ValueError('overlapping base operations')
                last=p[1]
            out[kind+'.'+k]+=dt;inner+=dt
        out[kind+'.acquire_other']+=base-inner;out[kind+'.other']+=total-base
        previous=call[1]
    outer=wall-sum(out.values())
    if outer<0 or bounds is not None and previous>bounds[1]:raise ValueError('phases outside forward')
    out['outside']=outer
    return dict(out)


def contrast(blocks):
    if len(blocks)!=2:raise ValueError('need QF and FQ')
    winners=None;reports=[]
    for block in blocks:
        q,f=(block[k]['parts_ms'] for k in ('queue','full'))
        if q.keys()!=f.keys() or not all(isfinite(v) and v>=0 for d in (q,f) for v in d.values()):
            raise ValueError('incomparable partitions')
        family=defaultdict(float);d={k:q[k]-f[k] for k in q}
        for k,v in d.items():family[k.split('.')[0]]+=v
        gap=sum(d.values());w={k for k,v in family.items() if gap>0 and v>=gap/2}
        winners=w if winners is None else winners&w
        reports.append(dict(gap_ms=gap,family_ms=dict(family),exclusive_ms=d))
    return dict(pairs=reports,dominant=sorted(winners))


def classify(first,second):
    """Both byte fields are worst paired per-position deltas (Q minus F)."""
    def ok(v):
        return v['same_tier'] and v['file_bytes']<=0 and v['h2d_bytes']<=0 and v['host_ns']<0
    return ok(first),ok(first) and ok(second)
