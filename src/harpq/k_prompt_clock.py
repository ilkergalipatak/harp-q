"""Offline receipt checks for one stream, one prompt, and the actually demanded stages."""
from math import isfinite
from statistics import mean


def account(rows, expected, forward_ns):
    if not expected or len(rows)!=len(expected) or type(forward_ns) is not int or forward_ns<=0:
        raise ValueError("missing prompt projection or forward clock")
    prev=expand=linear=0
    for row, key in zip(rows,expected,strict=True):
        name,depth,tokens,a,b,c,d=row
        if ([name,depth]!=list(key) or tokens!=16 or any(type(v) is not int for v in (a,b,c,d))
                or not prev<=a<b<=c<d<=forward_ns):
            raise ValueError("incorrect prompt, projection, or CUDA timeline")
        expand+=b-a;linear+=d-c;prev=d
    if rows[0][3]!=0:raise ValueError("first event must be the origin")
    return dict(expand_ns=expand,linear_ns=linear,count=len(rows))


def decision(control,profile,service,gap):
    if not (len(control)==len(profile)==len(service)==4 and isfinite(gap) and gap>0 and
            all(isfinite(x) and x>0 for arr in (control,profile,service) for x in arr)
            and all(x<=y for x,y in zip(service,profile,strict=True))):
        raise ValueError("requires four positive finite pairs and valid service times")
    ratio=mean(profile)/mean(control);share=mean(service)/mean(control)
    representative=.95<=ratio<=1.05
    return dict(ttft_ratio=ratio,share=share,representative=representative,
                covers_prior_gap=mean(service)>=gap,invest=representative and share>=.1)
