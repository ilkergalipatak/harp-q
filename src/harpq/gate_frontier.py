"""Exact integer bounds, given two native slot sizes and uniform reuse."""
from collections import defaultdict
from itertools import accumulate


def best_flat(rows,cap):
    if type(cap)!=int or cap<0:raise ValueError('invalid capacity')
    buckets=defaultdict(list);seen=set()
    for i,cost,value in rows:
        if i in seen or type(cost)!=int or cost<=0 or type(value)!=int or value<=0:raise ValueError('bad cache item')
        seen.add(i);buckets[cost].append((value,i))
    if len(buckets)!=2:raise ValueError('expected two cost classes')
    c,d=sorted(buckets);a,b=(sorted(buckets[t],key=lambda x:(-x[0],x[1])) for t in (c,d))
    av,bv=(list(accumulate((v for v,_ in q),initial=0)) for q in (a,b))
    best=None
    for x in range(1+min(len(a),cap//c)):
        y=min(len(b),(cap-c*x)//d);used=c*x+d*y;gain=av[x]+bv[y]
        rank=(gain,-used,-x)
        if best is None or rank>best[0]:best=rank,used,gain,x,y
    _,used,gain,x,y=best
    return used,gain,sorted(i for _,i in a[:x]+b[:y])


def minimum_omissions(paid,static,available):
    if any(type(v)!=int or v<=0 for v in [paid,static,*available]):raise ValueError('expected positive byte counts')
    shortfall=paid-95*static//100
    if shortfall<=0:return 0,0
    for n,size in enumerate(sorted(available,reverse=True),1):
        shortfall-=size
        if shortfall<=0:return n,0
    return None,shortfall
