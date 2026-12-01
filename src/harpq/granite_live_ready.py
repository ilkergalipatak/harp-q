"""Independent event/extent replay for two real, prompt-only Granite requests."""
from functools import lru_cache
from .granite_extent import span


def clock_job(budget,period):
    if budget not in ("tight","wide") or type(period)!=int or period not in range(4):
        raise ValueError("unknown Granite budget or clock period")
    serial=(period in (0,3))==(budget=="tight")
    return ("serial" if serial else "paired",period>=2)


def ticks(choices,policy):
    if policy not in ("paired","serial") or len(choices)!=2 or any(len(r)<31 for r in choices):
        raise ValueError("invalid reference or policy")
    stops=[next((p+1 for p in range(15,31) if row[p]==0),31) for row in choices]
    pos=[0,0]
    while pos!=stops:
        lanes=[(i,p) for i,p in enumerate(pos) if p<stops[i]]
        if policy=="serial":lanes=lanes[:1]
        yield lanes
        for i,p in lanes:pos[i]=p+1


@lru_cache(maxsize=12)
def geometry(projection,tier,depth):
    return span(("input","output")[projection],tier,depth)


def projection_rows(step,layer,ranks,slots,seen):
    demand={}
    for lane,ids in ranks.items():
        if lane not in (0,1) or len(ids)!=8 or len(set(ids))!=8 or not all(0<=e<32 for e in ids):
            raise ValueError("invalid native route")
        for k,e in enumerate(ids):demand.setdefault(e,[0,0])[lane]=4 if k<2 else 3
    for e,(a,b) in sorted(demand.items()):
        tier=int(slots[layer][e]) if (layer,e) in seen else 0
        seen.add((layer,e))
        for p in range(2):
            _,size,h2d,_=geometry(p,tier,max(a,b))
            yield step,layer,e,p,a,b,max(a,b),tier,size,h2d
