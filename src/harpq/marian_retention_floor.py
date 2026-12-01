"""Offline per-tier minimum for fixed order, unit-cost bands and optional retention."""
from .marian_band_cache import BANDS,CAPS,CODE,FRAME_PAIR,LAYERS


def minimum(trace,capacity):
    if type(capacity)!=int or not 0<=capacity<=BANDS or any(not 0<=b<BANDS for b in trace):
        raise ValueError("invalid slot count or band")
    end=len(trace);later=[end]*BANDS;following=[end]*end
    for i in reversed(range(end)):
        b=trace[i];following[i]=later[b];later[b]=i
    # After serving, drop the farthest next use, possibly the current band.
    resident={};misses=0
    for b,n in zip(trace,following,strict=True):
        misses+=b not in resident;resident[b]=n
        if len(resident)>capacity:del resident[max(resident,key=resident.get)]
    return misses


def floors(a,b,cap):
    if cap not in ("narrow","wide") or any(type(x)!=bytes or not x or len(x)%LAYERS or max(x)>=BANDS for x in (a,b)):
        raise ValueError("invalid paired trace")
    g,h=CAPS[cap];bill={"serial":[0,0],"paired":[0,0]}
    for k in range(LAYERS):
        x,y=a[k::LAYERS],b[k::LAYERS];joint=bytearray()
        for i in range(max(len(x),len(y))):
            if i<len(x):joint.append(x[i])
            if i<len(y) and (i>=len(x) or x[i]!=y[i]):joint.append(y[i])
        for key,order in (("serial",x+y),("paired",joint)):
            bill[key][0]+=FRAME_PAIR*minimum(order,h)
            bill[key][1]+=CODE*minimum(order,g)
    return bill
