"""Join actual read addresses and device activities, not cache-size estimates."""
from bisect import bisect_right
from collections import Counter


def guarded_window(ticks,margin):
    """Six physical stamps: outer, open, synchronized forward start/end, close, outer."""
    a,b,c,d,e,f=ticks
    if margin<=0 or c>=d or min(b-a,c-b,e-d,f-e)<margin:
        raise ValueError("missing measured isolation around device window")
    return b,e


def compare_reads(before,after,donors,recipients):
    def tally(rows):
        c=Counter()
        for source,off,n in rows:
            if source not in ("common","coupled","tail") or off<0 or n<=0 or off%4096 or n%4096:
                raise ValueError("invalid direct read extent")
            c[source,off,n]+=1
        return c
    a,b,plus,minus=map(tally,(before,after,donors,recipients))
    if b-a!=plus or a-b!=minus:
        raise ValueError("wrong added or removed direct-read extent")


def device_totals(windows,lines):
    if not windows or any(a>=b or (i and a<=windows[i-1][1]) for i,(a,b) in enumerate(windows)):
        raise ValueError("invalid synchronized windows")
    starts=[a for a,_ in windows];out=[0]*len(windows)
    for row in lines:
        a,b,n,label=row.strip().split("\t");a,b,n=map(int,(a,b,n))
        if not 0<a<b or n<0:raise ValueError("invalid event")
        idx=bisect_right(starts,a)-1
        if idx<0 or a>=windows[idx][1]:
            if idx+1<len(starts) and b>starts[idx+1]:raise ValueError("crosses start")
        elif b>windows[idx][1]:raise ValueError("crosses end")
        elif label=="h2d":out[idx]+=n
    return out
