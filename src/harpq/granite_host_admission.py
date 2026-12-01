"""Chronological MoE host-tag counterfactual: only the W6 retention policy varies."""
import numpy as np
from .granite_prompt_slots import _routes,_tiers
from .granite_rtn_wire import projection_bill


def route_bills(routes,order,width,policy):
    if policy not in ('fixed','lru'):raise ValueError('unknown host policy')
    ids=_routes(routes,64);dest=_tiers(order,width)
    sizes={d:tuple(sum(x) for x in zip(*(projection_bill(p,d) for p in ('input','output'))))
           for d in (3,4)}
    f6,h6=sizes[3];gpu=[set() for _ in range(24)];ram=[{} for _ in range(24)];steps=[]
    for selections in ids:
        reads=file=h2d=0
        for layer,selected in enumerate(selections):
            g,r=gpu[layer],ram[layer]
            for rank,id_ in enumerate(selected):
                e=int(id_);tier=dest[layer,e];gf=e in g;hit=gf or e in r
                f,h=sizes[4 if rank<2 else 3]
                reads+=int(not hit or rank<2);file+=f-(f6 if hit else 0);h2d+=h-(h6 if gf else 0)
                if tier==1:g.add(e)
                elif policy=='lru' or tier==2:
                    if e in r:del r[e]
                    elif len(r)==2*width:del r[next(iter(r))]
                    r[e]=None
        steps.append([reads,file,h2d])
    return np.asarray(steps,dtype='i8')
