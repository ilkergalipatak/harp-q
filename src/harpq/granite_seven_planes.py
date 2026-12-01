"""Savings from overlap, independently of service timestamps or trace order."""
import numpy as np

def tally(routes,table,overlap):
    r=np.asarray(routes);placement=np.asarray(table)
    if (r.ndim!=4 or r.shape[0]!=2 or r.shape[-1]!=8 or not 0<overlap<=r.shape[1]
            or placement.shape!=(r.shape[2],32) or not np.isin(placement,[0,1,2]).all()
            or r.dtype.kind not in "iu" or r.min()<0 or r.max()>=32
            or np.any(np.diff(np.sort(r,axis=-1).astype("i8"),axis=-1)==0)):
        raise ValueError("invalid paired routes")
    counts=np.zeros((3,3),"i8")
    for pos in range(overlap):
        for layer,(a,b) in enumerate(zip(r[0,pos],r[1,pos],strict=True)):
            for expert in set(a)&set(b):
                kind=int(expert in a[:2])+int(expert in b[:2])
                counts[placement[layer,expert],kind]+=1
    return counts

def stage_bills(counts,base,suffix):
    c=np.asarray(counts)
    if c.shape!=(3,3) or c.dtype.kind not in "iu" or np.any(c<0):raise ValueError("invalid overlap table")
    n4=int(c[:,2].sum())
    return dict(w6_file_h2d=[int(c[0].sum())*base[0],int(c[[0,2]].sum())*base[1]],
                w8_file_h2d=[n4*suffix[0],n4*suffix[1]])
