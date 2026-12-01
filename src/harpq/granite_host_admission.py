"""Chronological MoE host-tag counterfactual: only the W6 retention policy varies."""
import numpy as np
from .granite_prompt_slots import _routes,_tiers
from .granite_rtn_wire import projection_bill


def oracle_hits(stream,capacity):
    """Free initial RAM. On a miss choose the closest future uses, including bypass."""
    if capacity<1:raise ValueError('invalid oracle capacity')
    first={};after=[len(stream)]*len(stream)
    for j in reversed(range(len(stream))):
        x=stream[j];after[j]=first.get(x,len(stream));first[x]=j
    next_use={x:first[x] for x in sorted(first,key=first.get)[:capacity]}
    hits=[]
    for x,nxt in zip(stream,after,strict=True):
        hits.append(x in next_use);next_use[x]=nxt
        if len(next_use)>capacity:del next_use[max(next_use,key=next_use.get)]
    return hits


def route_bills(routes,order,width,policy):
    if policy not in ('fixed','lru','protected','oracle'):raise ValueError('unknown host policy')
    ids=_routes(routes,64);dest=_tiers(order,width)
    if policy=='oracle':
        hitmask=np.zeros_like(ids,dtype=bool)
        for layer in range(24):
            seq=ids[16:,layer];eligible=dest[layer,seq]!=1
            hitmask[16:,layer][eligible]=oracle_hits(seq[eligible].tolist(),2*width)
    sizes={d:tuple(sum(x) for x in zip(*(projection_bill(p,d) for p in ('input','output'))))
           for d in (3,4)}
    f6,h6=sizes[3];gpu=[set() for _ in range(24)];ram=[{} for _ in range(24)];steps=[]
    for selections in ids:
        reads=file=h2d=0
        for layer,selected in enumerate(selections):
            g,r=gpu[layer],ram[layer]
            for rank,id_ in enumerate(selected):
                e=int(id_);tier=dest[layer,e];gf=e in g;hit=gf or e in r
                optimal=policy=='oracle' and len(steps)>=16
                if optimal:hit=gf or bool(hitmask[len(steps),layer,rank])
                f,h=sizes[4 if rank<2 else 3]
                reads+=int(not hit or rank<2);file+=f-(f6 if hit else 0);h2d+=h-(h6 if gf else 0)
                if tier==1:g.add(e)
                elif not optimal and (policy in ('lru','protected') or tier==2):
                    if e in r:del r[e]
                    elif len(r)==2*width:
                        if policy=='protected':
                            victim=next((k for k in r if k not in selected[rank+1:]),None)
                            if victim is None:continue
                        else:victim=next(iter(r))
                        del r[victim]
                    r[e]=None
        steps.append([reads,file,h2d])
    return np.asarray(steps,dtype='i8')
