"""Byte geometry and interval algebra for warmed, single-consumer K projection transfers."""
import math


def plane_spans(sizes, widths, capacity):
    if (tuple(widths) not in ((80,64),(82,64,64)) or not 1 <= len(sizes) <= len(widths)
            or type(capacity) is not int or any(type(n) is not int or n<=0 for n in sizes)):
        raise ValueError("invalid K packet lengths")
    blocks = sizes[0]//widths[0]
    if sum(sizes)>capacity or any(n != blocks*w for n,w in zip(sizes,widths)):
        raise ValueError("inconsistent block count or staging overflow")
    spans=[]; begin=0
    for n,w in zip(sizes,widths):
        spans.append((begin,begin+n,w));begin+=n
    return spans


def overlap_ms(left,right):
    """Duration inside both streams, excluding idle gaps between consecutive events."""
    for stream in (left,right):
        last=0.
        for a,b in stream:
            if not (last<=a<=b and math.isfinite(b)):
                raise ValueError("invalid ordered stream events")
            last=b
    i=j=0;total=0.
    while i<len(left) and j<len(right):
        a,b=left[i];c,d=right[j]
        total+=max(0.,min(b,d)-max(a,c))
        if b<=d:i+=1
        else:j+=1
    return total


def gains(old,new,threshold=.10):
    import numpy as np
    a,b=(np.asarray(v,dtype="f8") for v in (old,new))
    if a.shape!=(4,7) or b.shape!=a.shape or not np.isfinite([a,b]).all() or min(a.min(),b.min())<=0:
        raise ValueError("four matched seven-step requests required")
    changes=1-b.mean(1)/a.mean(1)
    gain=float(1-b.mean()/a.mean())
    def stats(x):
        return dict(mean=float(x.mean()),p50=float(np.median(x)),p95=float(np.quantile(x,.95)))
    return dict(old=stats(a),new=stats(b),gain=gain,pairs=changes.tolist(),passed=bool(gain>=threshold and changes.min()>0))
