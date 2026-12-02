"""Fixed-code B1-T base retuning. Refined weights depend only on a+b."""
import numpy as np
from .w2_first import length

TRAIN='a9b977366f4e99cd5c861685e05d7b770cf0403f37f681189a49f3b4c30f4ae8'
SELECT='64778821ffc88a97c2c856f15557869cff20a9d76de1445cd9149194efc612cb'
GROUPS=tuple(f'b{i}-{role}' for i in range(8) for role in ('up','down'))


def shift_pair(a,b,delta,strength):
    a,b,d=map(np.asarray,(a,b,delta))
    if (a.dtype!=np.dtype('<f2') or b.dtype!=a.dtype or a.shape!=b.shape or d.shape!=a.shape
            or not all(np.isfinite(v).all() for v in (a,b,d)) or (a<0).any() or (a>b).any()
            or strength not in (.5,1.)):raise ValueError('invalid fixed-midpoint fit')
    af,bf=a.astype('f8'),b.astype('f8');total=af+bf;limit=(bf-af)*.25
    target=bf+np.clip(d*strength,-limit,limit);best=np.abs(bf-target)
    lo=a.copy();hi=b.copy();h=target.clip(0,65504).astype('<f2')
    with np.errstate(over='ignore'):
        for v in (h,np.nextafter(h,np.float16(0)),np.nextafter(h,np.float16(np.inf))):
            u=(total-v.astype('f8')).astype('<f2');err=np.abs(v.astype('f8')-target)
            use=((u>=0)&(u<=v)&(np.abs(v.astype('f8')-bf)<=limit)&(u.astype('f8')+v.astype('f8')==total)&(err<best))
            lo=np.where(use,u,lo);hi=np.where(use,v,hi);best=np.where(use,err,best)
    return lo,hi


def replace_words(old,c,a,b):
    a,b=map(np.asarray,(a,b))
    if (len(old)!=length(c,'g0') or a.shape!=(c,) or b.shape!=a.shape or
            any(x.dtype!=np.dtype('<f2') or not np.isfinite(x).all() for x in (a,b))
            or (a<0).any() or (b<a).any()):raise ValueError('invalid replacement')
    prev=np.frombuffer(old,'<f2',count=2*c).reshape(2,c).astype('f8')
    if not np.array_equal(prev.sum(0),a.astype('f8')+b.astype('f8')):raise ValueError('midpoint changed')
    return a.tobytes()+b.tobytes()+old[4*c:]


def choose_strength(old,half,full):
    old,a,b=(np.asarray(v,'f8') for v in (old,half,full))
    if any(x.shape!=(16,) or not np.isfinite(x).all() or (x<0).any() for x in (old,a,b)):
        raise ValueError('expected sixteen calibration row losses')
    name,x=('half',a) if a[:8].sum()<=b[:8].sum() else ('full',b)
    d=x-old
    return name,bool(d[:8].sum()<0 and d[8:].sum()<0 and (d[8:]<0).sum()>=5)


def select_groups(old,loss):
    old=np.asarray(old,'f8')
    if set(loss)!=set(GROUPS) or old.shape!=(16,) or not np.isfinite(old).all() or (old<0).any():
        raise ValueError('incomplete causal sensitivity panel')
    eligible=[]
    for k in GROUPS:
        v=np.asarray(loss[k],'f8')
        if v.shape!=old.shape or not np.isfinite(v).all() or (v<0).any():raise ValueError('bad sensitivity')
        d=v-old
        if max(d[:8].sum(),d[8:].sum())<0 and (d<0).sum()>=11:eligible.append((float(d.mean()),k))
    return [k for _,k in sorted(eligible)[:4]]


def applies(n,groups):
    layer=int(n.split('.')[2]);role=n.rsplit('.',1)[-1].split('_')[0]
    return f'b{layer//4}-{role}' in groups
