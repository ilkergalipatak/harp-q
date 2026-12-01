"""Weight-only estimators for a missing down refinement; selected weights are untouched."""
import numpy as np
from .anchor_packets import length
from .mistral_cells import _digits


def geometry(depth):
    if depth not in (2,3):raise ValueError('W4 or W6 parent required')
    q=np.arange(8,dtype='f4');left=np.maximum(0,q-.5);right=np.minimum(7,q+.5)
    if depth==2:return q,left,right
    edges=left[:,None]+(right-left)[:,None]*np.arange(5,dtype='f4')/4
    l,r=edges[:,:-1].ravel(),edges[:,1:].ravel()
    v=(l+r)/2;v[0]=0;v[-1]=7
    return v,l,r


def fields(parts,cols):
    if len(parts) not in (2,3) or any(len(p)!=length(cols,i) for i,p in enumerate(parts)):
        raise ValueError('only complete W4/W6 parent fields accepted')
    s=np.frombuffer(parts[0],'<f2',count=cols).astype('f4')[:,None]
    if not np.isfinite(s).all() or s.min()<0:raise ValueError('invalid scale')
    hi=_digits(parts[0],2*cols);k=(hi&1)*4+_digits(parts[1])
    if len(parts)==3:k=k*4+_digits(parts[2])
    return s,hi>=2,k


def reconstruct(scale,negative,code,table):
    v=np.asarray(table,'f4')[code]
    return (np.where(negative,-v,v)*scale).reshape(128,-1)


def moments(code,scale,ref,bins):
    k=np.asarray(code);s=np.asarray(scale,'f8');y=np.asarray(ref,'f8')
    if (k.ndim!=2 or not k.size or k.dtype.kind!='u' or k.max()>=bins or s.shape!=(len(k),1)
            or y.shape!=k.shape or not np.isfinite(y).all() or not np.isfinite(s).all() or s.min()<0):
        raise ValueError('bad magnitude observations')
    return np.array([np.bincount(k.ravel(),np.broadcast_to(w,k.shape).ravel(),minlength=bins)
                     for w in (s*s,s*y,y*y)])


def fit_table(m,depth):
    _,l,r=geometry(depth)
    if m.shape!=(3,len(l)) or not np.isfinite(m).all() or m[0].min()<=0:
        raise ValueError('missing finite scale mass for a code')
    return np.clip(m[1]/m[0],l,r).astype('<f2')


def error(m,table):
    v=np.asarray(table,'f8')
    return float(np.sum(m[2]-2*m[1]*v+m[0]*v*v))


def wire(tables):
    raw=b''.join(np.asarray(tables[d],'<f2').tobytes() for d in (2,3))
    if len(raw)!=80:raise ValueError('bad table dimensions')
    raw+=bytes(4096-80);unwire(raw)
    return raw


def unwire(raw):
    if len(raw)!=4096 or any(raw[80:]):raise ValueError('invalid aligned table')
    flat=np.frombuffer(raw[:80],'<f2');t={2:flat[:8],3:flat[8:]}
    for d,v in t.items():
        _,l,r=geometry(d)
        if not np.isfinite(v).all() or (v<l).any() or (v>r).any():raise ValueError('outside parent cell')
    return t


def gate(rows):
    if set(rows)!=set(range(32)):raise ValueError('all layers needed')
    for i,r in rows.items():
        if (r['depth']!=(3 if i in (1,24,29,30) else 2) or
            not np.isfinite(r['old']) or r['old']<=0 or
            (r['new'] is None)!=(i%2==0) or
            (i%2 and (not np.isfinite(r['new']) or r['new']<0))):raise ValueError('bad held-out sample')
    ratios={}
    for d in (2,3):
        held=[rows[i] for i in range(1,32,2) if rows[i]['depth']==d]
        ratios[d]=sum(r['new'] for r in held)/sum(r['old'] for r in held)
    return ratios[2]<=.95 and ratios[3]<=.99 and all(rows[i]['new']<rows[i]['old'] for i in range(1,32,2)),ratios
