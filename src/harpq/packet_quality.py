"""Exact whole-packet allocation for disjoint output strips, each with two input chunks."""
from functools import reduce
from math import gcd
from numbers import Integral

import numpy as np


def allocate(losses, costs, cap):
    losses = np.asarray(losses, dtype=np.float64)
    n = len(costs)
    if (not n or losses.shape != (n,4,4) or not np.isfinite(losses).all() or
            np.any(losses<0) or not isinstance(cap,Integral) or isinstance(cap,bool) or
            any(len(pair)!=2 or any(not isinstance(v,Integral) or isinstance(v,bool) or
                                    v<=0 or v%4096 for v in pair) for pair in costs)):
        raise ValueError('invalid packet options or unaligned extent')
    base = sum(a+b for a,b in costs)
    if cap < base:
        raise ValueError('unfunded base')
    unit = reduce(gcd,(v for pair in costs for v in pair))
    size = min(cap,4*base)//unit+1
    # Successively prepend choices so the first exact tie is lexicographic.
    tail=np.full(size,np.inf);tail[0]=0
    choices=np.zeros((n,size),dtype=np.uint8)
    for i in reversed(range(n)):
        best=np.full(size,np.inf)
        a,b=costs[i]
        for l in range(1,5):
            for r in range(1,5):
                k=(l*a+r*b)//unit
                if k>=size:continue
                cand=losses[i,l-1,r-1]+tail[:-k]
                wins=cand<best[k:]
                best[k:][wins]=cand[wins]
                choices[i,k:][wins]=(l-1)*4+r
        tail=best
    remaining=cost=int(np.argmin(tail))
    ps=[]
    for i,(a,b) in enumerate(costs):
        code=int(choices[i,remaining])-1
        if code<0:raise ArithmeticError('no feasible predecessor')
        l,r=divmod(code,4);ps.append((l+1,r+1));remaining-=((l+1)*a+(r+1)*b)//unit
    if remaining:raise ArithmeticError('incorrect allocation reconstruction')
    return float(tail[cost]), cost*unit, tuple(ps)


def novel_positions(train_ids, train, test_ids, test):
    """Never credit an identical full causal prefix or a fit activation as held out."""
    if len(train_ids)!=len(train) or len(test_ids)!=len(test):
        raise ValueError('token and activation rows do not align')
    prefixes={tuple(train_ids[:i+1]) for i in range(len(train))}
    seen={row.tobytes() for row in train}
    return [i for i,row in enumerate(test) if tuple(test_ids[:i+1]) not in prefixes and row.tobytes() not in seen]
