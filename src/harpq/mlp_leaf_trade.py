"""Calibration-only Mistral MLP leaf exchange. No deployment or clock estimators."""
from itertools import combinations
import numpy as np

ARMS = {'center': (59,112), 'up': (75,104), 'down': (43,120)}
DEV_SEAL = '9edcb2e4e0bd663e839cc819c7bba6de658046903a9302b2457c0ec4f4be7757'


def bill(up, down):
    if (up,down) not in ARMS.values():raise ValueError('unregistered trade')
    bodies=up*8*4096+down*65536
    return bodies+12288,bodies+4096  # down identity/directory on file, slot map on GPU


def request(arm, up, down):
    for ids,n,limit in zip((up,down),ARMS[arm],(448,224),strict=True):
        if len(ids)!=n or any(type(i)!=int or not 0<=i<limit for i in ids) or len(set(ids))!=n:
            raise ValueError('wrong selected band set')
    return [8*i+j for i in sorted(up) for j in range(8)],sorted(down)


def check_transfer(row,pages,down):
    u,d=len(pages)*4096,len(down)*65536
    def runs(ids):
        members=set(ids)
        return sum(i-1 not in members for i in ids)
    if (row['file']!=[u,d+12288] or row['h2d']!=[u,d+4096] or
        (row['up_extents'],row['down_extents'])!=(runs(pages),runs(down))):
        raise ValueError('transferred leaves or extents differ from request')


def separate(cal, dev):
    a,b=sorted(cal),sorted(dev)
    if (not a or not b or min(*a,*b)<0 or
        any(y-x<65 for rows in (a,b) for x,y in zip(rows,rows[1:])) or
        any(abs(x-y)<65 for x in a for y in b)):
        raise ValueError('overlapping or missing 65-token intervals')


def select(x, width, count, perm=None):
    """Float64 band energies, ties by band ID; return original-channel mask."""
    x=np.asarray(x)
    if x.ndim<2 or not np.isfinite(x).all() or width<1 or x.shape[-1]%width or not 0<count<=x.shape[-1]//width:
        raise ValueError('invalid activation or band size')
    if perm is not None:
        if np.asarray(perm).dtype.kind not in 'ui' or not np.array_equal(np.sort(perm),np.arange(x.shape[-1])):
            raise ValueError('invalid up layout')
        x=x[...,perm]
    energy=np.square(x.astype('f8').reshape(*x.shape[:-1],-1,width)).sum(-1)
    ids=np.argsort(-energy,axis=-1,kind='stable')[...,:count]
    mask=np.zeros(energy.shape,bool)
    np.put_along_axis(mask,ids,True,axis=-1)
    mask=mask.repeat(width,axis=-1)
    return ids,mask if perm is None else mask[...,np.argsort(perm)]


def _losses(rows):
    if set(rows)!=set(ARMS):raise ValueError('incomplete trade')
    x={a:np.asarray(rows[a],'f8') for a in ARMS}
    if any(v.shape!=(32,64) or not np.isfinite(v).all() or v.min()<0 for v in x.values()):
        raise ValueError('need 32 paired calibration windows with all 64 losses')
    return x


def choice_ceiling(rows):
    """Exploratory, future labels allowed; choose one whole trajectory per window."""
    x=_losses(rows)
    z=np.stack([x[a][:,16:].mean(1) for a in ARMS])
    d=z.min(0)-z[0]
    return dict(relative_ppl_pct=float(100*np.expm1(d.mean())),
                windows_strictly_better=int((d<0).sum()),
                winners=dict(zip(ARMS,np.bincount(z.argmin(0),minlength=3).tolist(),strict=True)))


def decision(rows):
    x=_losses(rows)
    ix=np.random.default_rng(620478).integers(0,32,(10000,32))
    result={};wins={k:set() for k in ARMS}
    for phase,s in [('first16',slice(0,16)),('suffix',slice(16,64))]:
        pairs={}
        for a,b in combinations(ARMS,2):
            d=(x[a][:,s]-x[b][:,s]).mean(1)
            lo,hi=np.quantile(d[ix].mean(1),[.05/6,1-.05/6])
            pairs[a+'-'+b]=dict(relative_ppl_pct=(100*np.expm1([d.mean(),lo,hi])).tolist(),
                                windows_better=int((d<0).sum()))
            if phase=='suffix':
                if hi<0:wins[a].add(b)
                if lo>0:wins[b].add(a)
        result[phase]=pairs
    result['advance']=next((a for a in ('up','down') if len(wins[a])==2),None)
    return result
