"""Causal W4 warm prefix followed by one fixed, equal-read suffix placement."""
import numpy as np
from .mistral_mixed import PROJECTIONS

MID=tuple(range(12,20))
STRIDE=tuple(range(0,32,4))
ARMS=('w4','mid','stride','w6','attn','mlp','head')
WARM=8


def slices(ids,phase,excluded):
    a=np.asarray(ids)
    if a.ndim!=1 or a.dtype.kind not in 'iu' or phase not in ('fit','gate','confirm'):
        raise ValueError('wrong signal corpus or phase')
    k={'fit':1,'gate':3,'confirm':7}[phase]
    starts=[len(a)*(8*i+k)//256-64 for i in range(32)]
    if (starts[0]<0 or starts[-1]+129>len(a) or min(np.diff(starts))<129 or
            any(abs(s-t)<129 for s in starts for t in excluded)):raise ValueError('overlapping windows')
    return starts,np.stack([a[s:s+129] for s in starts]).astype('<i8')


def prefix(arm,name):
    if name not in PROJECTIONS or arm not in ARMS:raise ValueError('invalid projection or arm')
    _,_,i,family,_=name.split('.');i=int(i)
    up=(arm=='w6' or (arm=='mid' and i in MID) or (arm=='stride' and i in STRIDE)
        or (i<2 and (arm=='head' or (arm=='attn' and family=='self_attn') or (arm=='mlp' and family=='mlp'))))
    return 3 if up else 2


def arrays(*items):
    a=[np.asarray(x,dtype='f8') for x in items]
    if any(x.shape!=(32,) or not np.isfinite(x).all() for x in a):raise ValueError('expected 32 finite windows')
    return a


def fit_rule(feature,mid,stride):
    f,m,s=arrays(feature,mid,stride);baseline='mid' if m.mean()<=s.mean() else 'stride'
    fixed=float(min(m.mean(),s.mean()));ordered=np.sort(f);candidates=[]
    for n in (8,16,24):
        cut=float((ordered[n-1]+ordered[n])/2)
        mask=f<=cut
        if not 8<=mask.sum()<=24:continue
        for low in ('mid','stride'):
            losses=np.where(mask if low=='mid' else ~mask,m,s)
            candidates.append((float(losses.mean()),cut,low))
    if candidates:
        v,cut,low=min(candidates)
        if fixed-v>=.02:return dict(low=low,high='stride' if low=='mid' else 'mid',cut=cut,baseline=baseline)
    return dict(low=baseline,high=baseline,cut=None,baseline=baseline)


def choose(rule,value):
    if not np.isfinite(value):raise ValueError('nonfinite signal')
    return rule['low'] if rule['cut'] is None or value<=rule['cut'] else rule['high']


def assess(rule,feature,mid,stride,w4):
    f,m,s,b=arrays(feature,mid,stride,w4)
    choices=[choose(rule,v) for v in f];pick=np.array(choices)=='mid';y=np.where(pick,m,s)
    gains=[float((a-y).mean()) for a in (m,s,b)]
    safe=int(np.count_nonzero(y-(m if rule['baseline']=='mid' else s)<=.01))
    return dict(passed=bool(min(gains[:2])>=.05 and gains[2]>0 and 3*safe>=64 and 0<pick.sum()<32),
                choices=choices,counts={'mid':int(pick.sum()),'stride':int((~pick).sum())},
                gains_vs_mid_stride_w4=gains,noninferior_windows=safe,ppl=float(np.exp(y.mean())),
                oracle_ppl=float(np.exp(np.minimum(m,s).mean())))
