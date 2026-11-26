"""Research screen: equal-cost, complete output tile rows of a fourth residual stage."""
from hashlib import sha256
import numpy as np


def row_prices(records,rows):
    groups=[{} for _ in range(rows)]
    for row,col,size in records:
        if not 0<=row<rows or col<0 or size<=0 or col in groups[row]:
            raise ValueError('invalid or repeated packet coordinate')
        groups[row][col]=size
    if (not groups or not groups[0] or set(groups[0])!=set(range(len(groups[0])))
            or any(g!=groups[0] for g in groups)):
        raise ValueError('output rows do not have identical packet geometry')
    lengths=groups[0].values()
    return dict(per_row_packets=len(groups[0]),per_row_logical=sum(lengths),
                per_row_aligned=sum((n+4095)//4096*4096 for n in lengths))


def shares(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=3 or not x.size or not np.isfinite(x).all() or x.min()<0:
        raise ValueError('invalid group energies')
    total=x.sum(-1,keepdims=True)
    if (total<=0).any():raise ValueError('zero total correction or predictor')
    return x/total


def compare_rows(train_y,train_q,test_y,test_q,k):
    a,b,y,q=map(shares,(train_y,train_q,test_y,test_q))
    if a.shape!=b.shape or y.shape!=q.shape or a.shape[-1]!=q.shape[-1] or not 0<k<q.shape[-1]:
        raise ValueError('incompatible train/test rows')
    fixed=a.mean((0,1));mean_q=b.mean((0,1))
    if (mean_q<=0).any():raise ValueError('unobserved training group')
    gain=(fixed/mean_q).astype('<f4')
    def choose(scores):return np.argsort(-scores,axis=-1,kind='stable')[...,:k]
    static=choose(fixed);selected=choose(q*gain);best=choose(y)
    def lost(ix):return (1-np.take_along_axis(y,np.broadcast_to(ix,(*y.shape[:2],k)),-1).sum(-1)).mean(1)
    return dict(fixed=lost(static),adaptive=lost(selected),oracle=lost(best),fixed_rows=static.tolist(),
                gain=gain.tolist(),map_sha=sha256(selected.astype('<u4').tobytes()).hexdigest(),
                changed=float(np.mean(np.any(np.sort(selected,axis=-1)!=np.sort(static),axis=-1))))


def union_four(ids,groups):
    """Bill the union of four *adjacent* decisions within the same window."""
    a=np.asarray(ids)
    if (a.ndim!=3 or not a.size or a.dtype.kind not in 'iu' or a.shape[1]%4
            or a.min()<0 or a.max()>=groups or (np.diff(np.sort(a,axis=-1),axis=-1)==0).any()):
        raise ValueError('invalid four-token row selections')
    chosen=np.zeros((*a.shape[:2],groups),dtype=bool)
    np.put_along_axis(chosen,a,True,axis=-1)
    return chosen.reshape(a.shape[0],-1,4,groups).any(2).sum(-1)


def decide(delta):
    d=np.asarray(delta,dtype=np.float64)
    if d.shape!=(32,64) or not np.isfinite(d).all():raise ValueError('need all layers and windows')
    group=d.mean(0).reshape(32,2).mean(1)
    idx=np.random.default_rng(20261126).integers(0,32,(10000,32))
    lo,hi=np.quantile(group[idx].mean(1),[.025,.975]).tolist()
    mean=float(d.mean());wins=int((d.mean(1)>0).sum())
    return dict(mean=mean,interval=[lo,hi],winning_layers=wins,advance=bool(mean>=.01 and lo>0 and wins>=24))
