"""Frozen-timeline ceiling for one narrow middle-packet scheduling change."""


def bound(events,groups):
    if type(groups)!=int or groups<=0:raise ValueError('invalid group count')
    proofs={}
    for kind,r,k,s,e in events:
        if kind!='verify' or k not in (0,1):continue
        if (r,k) in proofs or r%8 or not 0<=r<8*groups or not 0<=s<e:
            raise ValueError('invalid or duplicate proof')
        proofs[r,k]=(s,e)
    if len(proofs)!=2*groups:raise ValueError('incomplete paired proofs')
    duration=slack=cover=full=0;last=-1
    for r in range(0,8*groups,8):
        a,b=proofs[r,0];c,d=proofs[r,1]
        if a<last or c<b:raise ValueError('unexpected foreground proof order')
        last=d;gap=c-b;work=d-c
        duration+=work;slack+=gap;cover+=min(gap,work);full+=int(work<=gap)
    return duration,slack,cover,full
