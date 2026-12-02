"""Causal, label-fitted layer choices. Both stages always come from the same bank."""
import numpy as np

FIRST='a9b977366f4e99cd5c861685e05d7b770cf0403f37f681189a49f3b4c30f4ae8'
LAST='64778821ffc88a97c2c856f15557869cff20a9d76de1445cd9149194efc612cb'
CAT='f71d3968d83f3cdb9bb887251820d08b245a194da4fc1c27c802d7bcc634c620'
ARMS=tuple(f'single{i:02d}' for i in range(32))


def double_half(ids):
    a=np.asarray(ids)
    if a.shape!=(16,64) or a.dtype!=np.dtype('<i8'):raise ValueError('expected only the selected half')
    return np.concatenate((a,a))


def distinct_scores(values):
    a=np.asarray(values)
    if a.shape!=(32,64) or not np.array_equal(a[:16],a[16:]):raise ValueError('duplicate outputs differ')
    return a[:16]


def select(base,one):
    b,v=map(lambda z:np.asarray(z,'f8'),(base,one))
    if b.shape!=(16,) or v.shape!=(32,16) or not np.isfinite(b).all() or not np.isfinite(v).all():
        raise ValueError('expected single-layer intervention scores on 16 histories')
    d=v-b;draws=np.random.default_rng(620531).integers(0,16,(10000,16))
    upper=np.quantile(d[:,draws].mean(-1),1-.05/32,axis=1);mean=d.mean(1)
    good=(upper<0)&(d[:,:8].mean(1)<0)&(d[:,8:].mean(1)<0)
    picks=sorted(sorted((int(i) for i in np.flatnonzero(good)),key=lambda i:(mean[i],i))[:4])
    return dict(bits=sum(1<<i for i in picks),layers=picks,mean_nll=mean.tolist(),upper=upper.tolist())


def decision16(delta):
    d=np.asarray(delta,'f8')
    if d.shape!=(16,) or not np.isfinite(d).all():raise ValueError('expected paired held NLL')
    draws=np.random.default_rng(620532).integers(0,16,(10000,16))
    upper=float(np.quantile(d[draws].mean(1),.95));half=100*np.expm1(d.reshape(2,8).mean(1));change=float(100*np.expm1(d.mean()))
    return dict(relative_ppl_pct=change,half_ppl_pct=half.tolist(),upper_nll=upper,
                advance=bool(upper<0 and change<=-1 and half.max()<0))
