"""Validate the disjoint foreground ledger and separate same-stream observations."""
from math import isfinite
from re import fullmatch


def partition(step, calls, device_counts):
    p=step['profile']; wall=p['ns']; spans=p['cuda_ms']
    if (p['calls']!=calls or set(wall)!=set(calls)|{'other'} or
            not all(type(x) is int and x>=0 for x in wall.values()) or
            sum(wall.values())!=step['ns'] or step['ns']<=0):
        raise ValueError('incomplete caller-thread partition')
    if (set(spans)!=set(device_counts) or any(len(spans[k])!=n for k,n in device_counts.items()) or
            not all(isfinite(x) and x>0 for vv in spans.values() for x in vv)):
        raise ValueError('incomplete CUDA interval ledger')
    return wall,{k:sum(v) for k,v in spans.items()}


def signature(ring):
    out=[]
    for (submit,peak,sq,wait,cq,size),digest,bad in ring:
        if (bad or not fullmatch('[0-9a-f]{64}',digest) or sq!=cq or
                not 0<=submit<=sq or not 0<=peak<=sq or wait<0 or size<0 or
                not (bool(sq)==bool(peak)==bool(submit)==bool(size))):
            raise ValueError('invalid ring completion')
        out.append((cq,size,digest))
    return out
