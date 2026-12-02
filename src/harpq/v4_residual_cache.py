"""Trace-only decisions for immutable coarse V4 leaves. Window-local state, no layer skipping."""
import numpy as np
from .channel_bands import LEAF
from .host_gate_placement import BODY
from .w2_first import size

GROUPS=32*112
KEYS=GROUPS*3  # up1, down1, down2; bank and base identities fixed for this experiment
ROLES=(20,60,12)


def capacity(donors):
    if type(donors)!=int or donors not in (0,2,8):
        raise ValueError('unregistered number of gate donors')
    # Two int16 direct/reverse slot tables (upper bound), flags/selection scratch,
    # allocator rounding, immutable catalog already used for normal serving.
    meta=65536 if donors else 0
    freed=BODY*donors
    return dict(donated=freed,metadata=meta,slots=(freed-meta)//LEAF,
                disk=donors*112*sum(size(4096,k) for k in ('g0','t1')))


def leaf_ids(paid):
    z=np.asarray(paid)
    if (z.shape[-2:]!=(32,80) or z.dtype!=np.uint8 or z.size==0 or z.max()>=112 or
            any(np.any(np.diff(np.sort(v,axis=-1),axis=-1)==0) for v in (z[...,:20],z[...,20:]))):
        raise ValueError('expected 20 and 60 distinct paid group IDs per layer')
    # First 12 positions of the down rank also purchased down2.
    keys=(z.astype('i2')+112*np.arange(32,dtype='i2')[:,None])*3
    return np.concatenate((keys[...,:20],keys[...,20:]+1,keys[...,20:32]+2),axis=-1)


def fit_hot(train,donors):
    if train.ndim!=4:raise ValueError('expected separate windows')
    counts=np.zeros(KEYS,'i8')
    for window in train:counts+=np.bincount(leaf_ids(window).ravel(),minlength=KEYS)
    ids=np.argsort(-counts,kind='stable')[:capacity(donors)['slots']]
    chosen=np.zeros(KEYS,bool);chosen[ids]=True
    return chosen


def last_quotas(k):
    # Hamilton allocation over 32 layers and 3 roles. Ascending layer/role breaks ties.
    weights=np.tile(ROLES,32);total=weights.sum()
    q,rem=np.divmod(k*weights,total)
    q[np.argsort(-rem,kind='stable')[:k-int(q.sum())]]+=1
    return q.reshape(32,3)


def replay(window,donors,mode,hot,*,with_misses=False):
    cap=capacity(donors);k=cap['slots']
    if window.ndim!=3 or mode not in ('fixed','last') or hot.dtype!=bool or hot.shape!=(KEYS,) or hot.sum()!=k:
        raise ValueError('invalid frozen cache policy')
    resident=np.zeros(KEYS,bool);seen=resident.copy()
    qs=last_quotas(k)
    retain=np.concatenate([np.arange(n)<qs[:,i,None] for i,n in enumerate(ROLES)],axis=1)
    # Each group key occurs at most once per token; only earlier tokens can produce hits.
    for ids in leaf_ids(window):
        present=resident[ids];h=int(present.sum())
        oracle=min(k,int(seen[ids].sum()))
        r=dict(hits=h,oracle_cap=oracle,optional=(ids.size-h)*LEAF,
               net_delta=cap['disk']-h*LEAF)
        if with_misses:r['misses']=[row[~ok] for row,ok in zip(ids,present,strict=True)]
        if mode=='last':
            resident.fill(False);resident[ids[retain]]=True
        else:
            resident[ids]=hot[ids]
        seen[ids]=True
        yield r


def extent_runs(missed,layer):
    """Return (physical leaf offset, leaf count), up pass then down pass; no over-read."""
    v=np.asarray(missed,dtype='i8')
    if type(layer)!=int or not 0<=layer<32 or v.ndim!=1 or len(np.unique(v))!=len(v) or np.any(v//336!=layer):
        raise ValueError('invalid layer-specific misses')
    key=set((v%336).tolist())
    up=[(4*(j//3),1) for j in sorted(key) if j%3==0]
    down=[]
    for band in sorted({j//3 for j in key if j%3}):
        first,second=3*band+1 in key,3*band+2 in key
        down.append((4*band+(1 if first else 2),int(first)+int(second)))
    return up+down
