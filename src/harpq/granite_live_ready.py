"""Independent event/extent replay for two real, prompt-only Granite requests."""
from functools import lru_cache
from .granite_extent import span

def arrival_latencies(first,last):
    if len(first)!=2 or len(last)!=2 or not 0<first[0]<first[1] or any(a>b for a,b in zip(first,last)):
        raise ValueError("invalid arrival/emission timestamps")
    return dict(ttft_ns=[first[0],first[1]-first[0]],completion_ns=[last[0],last[1]-first[0]])


def clock_job(budget,period,*,lockstep=False,staggered=False):
    if (budget not in ("tight","wide") or type(period)!=int or period not in range(4)
            or (lockstep and staggered)):
        raise ValueError("unknown Granite budget or clock period")
    serial=(period in (0,3))==(budget=="tight")
    return (("separate" if lockstep else "serial") if serial else
            ("staggered" if staggered else "paired"),period>=2)


def ticks(choices,policy):
    if policy not in ("paired","serial","separate","staggered") or len(choices)!=2 or any(len(r)<31 for r in choices):
        raise ValueError("invalid reference or policy")
    stops=[next((p+1 for p in range(15,31) if row[p]==0),31) for row in choices]
    pos=[0,0]
    while pos!=stops:
        lanes=[(i,p) for i,p in enumerate(pos) if p<stops[i]]
        if policy=="serial":lanes=lanes[:1]
        if policy=="staggered" and pos[0]<16:lanes=lanes[:1]
        yield lanes
        for i,p in lanes:pos[i]=p+1


@lru_cache(maxsize=12)
def geometry(projection,tier,depth):
    return span(("input","output")[projection],tier,depth)


def projection_rows(step,layer,ranks,slots,seen,*,separate=False):
    demand={}
    for lane,ids in ranks.items():
        if lane not in (0,1) or len(ids)!=8 or len(set(ids))!=8 or not all(0<=e<32 for e in ids):
            raise ValueError("invalid native route")
        for k,e in enumerate(ids):demand.setdefault(e,[0,0])[lane]=4 if k<2 else 3
    for e,(a,b) in sorted(demand.items()):
        for x,y in ([(a,0),(0,b)] if separate and a and b else [(a,b)]):
            tier=int(slots[layer][e]) if (layer,e) in seen else 0
            seen.add((layer,e))
            for p in range(2):
                _,size,h2d,_=geometry(p,tier,max(x,y))
                yield step,layer,e,p,x,y,max(x,y),tier,size,h2d
