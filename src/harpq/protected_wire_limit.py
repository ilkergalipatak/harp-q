"""Exact wire envelope for fixed parity quotas and uniform split upgrade cost per family."""
from itertools import accumulate, product


def envelope(split, seek_base, fees, quotas):
    """None marks an upgrade already bundled in a mandatory seekable extent."""
    if (len(fees)!=2 or len(quotas)!=2 or any(type(x)!=int or x<=0 for x in (split,seek_base))):
        raise ValueError("expected positive byte counts and two layer families")
    choices=[]
    for row,q in zip(fees,quotas):
        if (type(q)!=int or q<0 or row.count(None)!=q or
                any(v is not None and (type(v)!=int or v<=0) for v in row)):
            raise ValueError("fixed control must have the same quota, with priced alternative frames")
        prices=sorted(v for v in row if v is not None)
        low=list(accumulate(prices,initial=0))
        high=list(accumulate(reversed(prices),initial=0))
        choices.append([(n,low[n],high[n]) for n in range(1+min(q,len(prices)))])
    bounds={}
    for (a,lo,hi),(b,lo2,hi2) in product(*choices):
        k=a+b
        l,h=seek_base+lo+lo2,seek_base+hi+hi2
        l0,h0=bounds.get(k,(l,h))
        bounds[k]=(min(l,l0),max(h,h0))
    return dict(seek_bytes_by_miss=[[k,*bounds[k]] for k in sorted(bounds)],
                first_possible_misses={f"{p}%":next((k for k,(_,h) in sorted(bounds.items())
                    if 100*(h-split)>=p*h),None) for p in (1,5)})
