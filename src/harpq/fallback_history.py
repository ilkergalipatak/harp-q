"""Registered physical plan, authenticated compact leaf scope, exact sparse read ranges."""
from itertools import groupby
import re

def leaf_size(path):
    size=path.stat().st_size
    if size!=12288+224*65536:raise ValueError('incomplete or oversized MBL1')
    return size

def depth(n,*,full=False):
    m=re.fullmatch(r'model\.layers\.(\d+)\.(mlp\.(?:up|gate|down)_proj|self_attn\.[qkvo]_proj)',n)
    if not m or not 0<=int(m[1])<32:raise ValueError('not a Mistral projection')
    if m[2]=='mlp.down_proj':return (3 if int(m[1]) in (1,24,29,30) else 2)+int(full)
    if m[2]=='mlp.up_proj':return 2
    return 3 if m[2]=='mlp.gate_proj' else 4


def extents(ids):
    if len(ids)!=112 or len(set(ids))!=112 or any(type(i)!=int or not 0<=i<224 for i in ids):
        raise ValueError('need exactly 112 distinct physical down leaves')
    out=[(0,12288)]
    for _,run in groupby(enumerate(sorted(ids)),lambda kv:kv[1]-kv[0]):
        bands=[b for _,b in run];out.append((12288+65536*bands[0],65536*len(bands)))
    return out


def fidelity(physical,reference):
    import numpy as np
    x,y=[np.asarray(v,'f8') for v in (physical,reference)]
    if x.shape!=(64,) or x.shape!=y.shape or not np.isfinite([x,y]).all() or min(x.min(),y.min())<0:
        raise ValueError('need all finite matched target NLLs')
    err=np.abs(x-y);s=err[16:]
    return dict(suffix_mae=float(s.mean()),suffix_max=float(s.max()),worst_position=17+int(s.argmax()),
                prefill_max=float(err[:16].max()),passed=bool(s.mean()<=.03 and s.max()<=.15))


def logical_mask(ids,bands,width,perm=None):
    import numpy as np
    x=np.asarray(ids)
    if (x.ndim!=2 or x.dtype.kind not in 'ui' or not x.size or width<=0 or x.min()<0 or x.max()>=bands or
        np.any(np.diff(np.sort(x,axis=1),axis=1)==0)):raise ValueError('invalid fixed route')
    m=np.zeros((len(x),bands),bool);np.put_along_axis(m,x.astype('i8'),True,axis=1)
    m=m.repeat(width,axis=1)
    if perm is None:return m
    if np.asarray(perm).dtype.kind not in 'ui' or not np.array_equal(np.sort(perm),np.arange(m.shape[1])):
        raise ValueError('invalid permutation')
    return m[:,np.argsort(perm)]
