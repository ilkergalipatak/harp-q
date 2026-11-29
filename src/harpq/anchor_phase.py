"""Disjoint synchronous host phases; the CUDA stream interval is reported separately."""
from statistics import median
from fractions import Fraction
from math import ceil


def optimistic_file_floor(costs,capacity):
    """Lower bound, not a realizable placement: pool GPU+RAM; allow fractional complete-prefix items."""
    costs=list(costs)
    if capacity<0 or any(b<=0 or f<=0 for b,f in costs):raise ValueError('invalid residency costs')
    needed=sum(f for b,f in costs)
    for b,f in sorted(costs,key=lambda x:Fraction(x[1],x[0]),reverse=True):
        take=min(capacity,b);needed-=Fraction(take*f,b);capacity-=take
        if not capacity:break
    return ceil(needed)


def ab_order():
    for rep in (0,1):
        for gib in (2,4):
            for row in (0,1):
                yield rep,gib,row,((4,1) if (rep+gib//2+row)%2 else (1,4))


def grade(values):
    if set(values)!={(i,g,r) for i,g,r,_ in ab_order()}:raise ValueError('missing/unplanned pair')
    out={};passed=True
    for g in (2,4):
        pairs=[];startup=[0,0];warm=[[],[]]
        for i,b,r,_ in ab_order():
            if b!=g:continue
            v=values[i,b,r]
            if set(v)!={1,4}:raise ValueError('unpaired timings')
            med=[]
            for k,w in enumerate((1,4)):
                steps,first=v[w]
                if len(steps)!=3 or min(*steps,first)<=0:raise ValueError('incomplete or invalid timings')
                startup[k]+=first;warm[k].extend(steps);med.append(median(steps))
            pairs.append(dict(rep=i,row=r,median_ns=med,gain=1-med[1]/med[0]))
            passed=passed and med[1]*100<=95*med[0]
        passed=passed and startup[1]*100<=105*startup[0]
        out[str(g)]=dict(pairs=pairs,ttft_ratio=startup[1]/startup[0],
                         mean_ns=[sum(s)/len(s) for s in warm],mean_gain=1-sum(warm[1])/sum(warm[0]))
    return dict(budgets=out,passed=passed)


def summarize(rows,step_ns,fused_ns,projections=224):
    def find(fn):
        found=[r for r in rows if fn(r[0],r[1])]
        if len(found)!=1:raise ValueError('ambiguous/missing profiler counter')
        return found[0]
    read=find(lambda f,n:"'readinto'" in n and 'FileIO' in n)
    sha=find(lambda f,n:'openssl_sha256' in n)
    upload=find(lambda f,n:f=='anchor_device.py' and n=='upload')
    other=step_ns-read[3]-sha[3]-upload[4]
    if (len(fused_ns)!=projections or other<0 or min(fused_ns)<=0 or
            min(read[2],sha[2],upload[2])<=0):raise ValueError('invalid phase accounting')
    return dict(read_ns=read[3],sha_ns=sha[3],upload_wall_ns=upload[4],other_wall_ns=other,
                fused_stream_ns=sum(fused_ns),step_ns=step_ns,read_calls=read[2],hash_calls=sha[2],uploads=upload[2])
