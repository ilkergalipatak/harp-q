"""Offline selection of legal prefix depths under an aligned file-byte budget."""
from math import gcd
import numpy as np


def allocate(rows, cap):
    if not rows or type(cap)!=int or cap<0: raise ValueError('invalid budget')
    names=sorted(rows); initial=0; unit=0
    for n in names:
        c,e=rows[n]
        if (len(c)!=3 or any(type(v)!=int for v in c) or not 0<c[0]<c[1]<c[2] or
                np.shape(e)!=(3,) or not np.isfinite(e).all() or min(e)<0):
            raise ValueError('expected physical prefix sizes and finite errors')
        initial+=c[0]; unit=gcd(unit,gcd(c[1]-c[0],c[2]-c[0]))
    if initial>cap: raise ValueError('base W4 exceeds budget')
    available=(min(cap,sum(rows[n][0][-1] for n in names))-initial)//unit
    if available>250000: raise ValueError('budget lattice too large')
    dp=np.full(available+1,np.inf);dp[0]=0.; back=[]
    for n in names:
        c,e=rows[n]; new=dp+e[0]; choice=np.zeros(len(dp),'u1')
        for i in (1,2):
            step=(c[i]-c[0])//unit
            if step>available: continue
            trial=dp[:-step]+e[i];better=trial<new[step:]
            np.copyto(new[step:],trial,where=better);choice[step:][better]=i
        dp=new;back.append(choice)
    k=int(np.argmin(dp));value=float(dp[k]);spent=initial+k*unit; plan={}
    for n,b in reversed(list(zip(names,back))):
        i=int(b[k]);c=rows[n][0];plan[n]=i+2;k-=(c[i]-c[0])//unit
    if k!=0:raise ValueError('invalid traceback')
    return value,spent,plan


def permuted_control(plan):
    other={}
    for n in plan:
        _,_,layer,rest=n.split('.',3)
        other[n]=plan[f'model.layers.{(int(layer)+13)%32}.{rest}']
    return other


def load_table(names,data):
    keys=sorted(names)
    if len(keys)!=len(data) or len(set(keys))!=len(keys) or not all(d in (2,3,4) for d in data):
        raise ValueError('invalid prefix table')
    return dict(zip(keys,data,strict=True))


def table_bytes(plan):
    data=bytes(plan[n] for n in sorted(plan))
    if load_table(plan,data)!=plan:raise ValueError('unserializable plan')
    return data


def stratified(corpus,count,blocked,prior_rows,seed):
    """65 IDs per stratum, 64 ID gap; no common contiguous 12-ID text."""
    a=np.asarray(corpus)
    if a.ndim!=1 or a.dtype.kind not in 'iu' or count<=0 or len(a)<count*129:
        raise ValueError('invalid corpus')
    def grams(row): return {row[i:i+12].astype('<i8',copy=False).tobytes() for i in range(len(row)-11)}
    used=set()
    for panel in prior_rows:
        for row in panel: used.update(grams(row))
    spans=list(blocked);starts=[]
    for lo,hi in spans:
        if not 0<=lo<hi<=len(a):raise ValueError('out-of-range exclusion')
        used.update(grams(a[lo:hi]))
    rng=np.random.default_rng(seed)
    for j in range(count):
        for at in rng.permutation(np.arange(j*len(a)//count,(j+1)*len(a)//count-64)):
            s=int(at)
            if any(s<hi+64 and lo<s+129 for lo,hi in spans):continue
            g=grams(a[s:s+65])
            if g & used:continue
            starts.append(s);used.update(g);spans.append((s,s+65));break
        else:raise ValueError('no eligible window')
    return starts,np.stack([a[s:s+65] for s in starts]).astype('<i8')
