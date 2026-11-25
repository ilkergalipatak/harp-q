"""Preregistered Mistral whole-group interactions, all scores in nats/target."""
from itertools import combinations
import numpy as np


def windows(ids, phase, excluded):
    phases={'search':(8,8,1,64),'gate':(16,4,3,64),'confirm':(32,4,1,128)}
    a=np.asarray(ids)
    if phase not in phases or a.ndim!=1 or a.dtype.kind not in 'iu':
        raise ValueError('invalid corpus or phase')
    n,step,offset,den=phases[phase]
    starts=[len(a)*(step*i+offset)//den-64 for i in range(n)]
    if (starts[0]<0 or starts[-1]+129>len(a) or min(np.diff(starts))<129 or
            any(abs(s-t)<129 for s in starts for t in excluded)):
        raise ValueError('incomplete or overlapping windows')
    return starts,np.stack([a[s:s+129] for s in starts]).astype('<i8')


def arms():
    groups=[list(range(4*i,4*i+4)) for i in range(8)]
    return {'w4':[],**{f'g{i}':g for i,g in enumerate(groups)},
            **{f'p{i}{j}':groups[i]+groups[j] for i,j in combinations(range(8),2)}}


def checked(x,n):
    a=np.asarray(x,dtype='f8')
    if a.shape!=(n,128) or not np.isfinite(a).all() or a.min()<0:
        raise ValueError('invalid per-target loss')
    return a


def select(scores):
    if set(scores)!=set(arms()):raise ValueError('incomplete search')
    mean={k:float(checked(v,8).mean()) for k,v in scores.items()}
    pairs=sorted(k for k in mean if k.startswith('p'))
    additive=sorted(sorted(range(8),key=lambda i:(mean[f'g{i}'],i))[:2])
    return dict(joint=min(pairs,key=lambda k:(mean[k],k)),additive='p%d%d'%tuple(additive),
                means=mean,interactions={k:mean[k]-mean['g'+k[1]]-mean['g'+k[2]]+mean['w4']
                                         for k in pairs})


def gate(candidate,w4,stride,local):
    n=len(candidate)
    if n not in (16,32):raise ValueError('invalid gate size')
    c,b,s,l=[checked(a,n).mean(axis=1) for a in (candidate,w4,stride,local)]
    gains=[float(np.mean(x-c)) for x in (b,s,l)]
    wins=int(np.count_nonzero(c<s))
    return dict(passed=min(gains[:2])>=.05 and gains[2]>0 and 3*wins>=2*n,
                gains_vs_w4_stride_local=gains,wins_vs_stride=wins,windows=n)


def native_blocks(pair,calibration,confirmation):
    selected=arms().get(pair,[])
    if len(selected)!=8 or any(r['gate']['passed'] is not True or
            r['rows']['joint']['blocks']!=selected for r in (calibration,confirmation)):
        raise ValueError('expected the same eight-block winner accepted at both gates')
    return selected


def require_calibration_pass(report,search_sha256):
    if report['gate']['passed'] is not True or report['search_sha256']!=search_sha256:
        raise ValueError('confirmation withheld: failed calibration or changed candidate')


def old_profile_ablation(blocks):
    if blocks!=[0,1,26,27,28,29,30,31]:raise ValueError('not the frozen failed profile')
    return dict(w4=[],head=blocks[:2],tail=blocks[2:],both=blocks)


def decompose(scores):
    if set(scores)!={'w4','head','tail','both'}:raise ValueError('incomplete factorial')
    b,h,t,ht=[checked(scores[k],8) for k in ('w4','head','tail','both')]
    return {k:float(a.mean()) for k,a in dict(head_on_w4=h-b,tail_on_w4=t-b,
            head_on_tail=ht-t,tail_on_head=ht-h,interaction=ht-h-t+b,total=ht-b).items()}
