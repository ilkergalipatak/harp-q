"""Fixed quality design; no timers, losses or model outputs enter the row draw."""
import hashlib
import math
from io import BytesIO

import numpy as np

from .lazy_experts import bound_bytes
from .micro_teacher import PANELS,SENTINELS

EXCLUDE=frozenset((0,*SENTINELS))
EIGHT='1cf43f30d4c5a8e903deb7b50203ec0d49532e4a644854c1aee33fa3cc123df9'
ROW_BILL=(8872001536,8758231040)
PROMPT_DEV='b106bd7447817bd8b756529e4f4aed2b935ff57202f360cfc8d2707d7525bff0'
PROMPT_VIEW='2dd532b17d9a953a9b080395757f15521cac50bda4a75f4f21757b9713df193f'


def prompt_pins(key):
    """Input, 16-ID view, and original two-policy control identity (never a fitted parameter)."""
    pins={'dev':(PROMPT_DEV,PROMPT_VIEW,'13bf4ddd370cef0319795264567aac6cd140a38c1f23ca049801c3d72c6f1430'),
          'wiki':('14b91311e0a5439d39a89dcb915f5bef4051c2b1c4e78998b41e3b3cf20182e1',
                  '77a1f9c1abb2fe816efbed1542c5a6e2289e69bb4f110099e8b23acde376eee4',
                  '23d10744a3e76140d20d842221b57a2a18bae6d1af7f4a87a3d95eb564be27f9'),
          'play':('7329f017884205cc42c6d6dc72e511783bc5cd962670a70783ea6e22da6ed918',
                  '3eb147a0de51de541c7c3dc3af4ecc0f931e1c5634ebc5a315222948ab62cde0',
                  '63b1004b83c6a91fea17ba2cd724eef9b908058800cafa78d32a0086aa9edfe1')}
    if key not in pins:raise ValueError('unregistered first chunk')
    return pins[key]


def _matched_losses(dynamic,fixed,width):
    d,f=(np.asarray(v,dtype='f8') for v in (dynamic,fixed))
    if any(v.shape!=(64,width) or not np.isfinite(v).all() or v.min()<0 for v in (d,f)):
        raise ValueError('incomplete development loss panel')
    return d,f


def prompt_choices(dynamic,fixed):
    d,f=_matched_losses(dynamic,fixed,15)
    return f.mean(1)<d.mean(1)


def prompt_policy_result(choices,dynamic,fixed):
    d,f=_matched_losses(dynamic,fixed,49);m=np.asarray(choices)
    if m.shape!=(64,) or m.dtype!=bool:raise ValueError('need all sealed boolean decisions')
    delta=(np.where(m[:,None],f,d)-d).mean(1)
    ix=np.random.default_rng(620471).integers(0,64,(10000,64))
    upper=float(np.quantile(delta[ix].mean(1),.95));mean=float(delta.mean())
    return dict(switches=int(m.sum()),wins_ties_losses=[int(v.sum()) for v in (delta<0,delta==0,delta>0)],
                targets=d.size,delta_nll=mean,ppl_change_pct=100*math.expm1(mean),upper_nll=upper,
                advance=bool(m.sum()>=4 and upper<0))


def prompt_chunk_result(choices,dynamic,fixed,q4):
    import itertools
    d,f=_matched_losses(dynamic,fixed,49);_,q=_matched_losses(d,q4,49);m=np.asarray(choices)
    if m.shape!=(64,) or m.dtype!=bool:raise ValueError('need sealed decisions')
    chosen=np.where(m[:,None],f,d);ix=np.asarray(list(itertools.product(range(4),repeat=4)))
    def compare(other):
        delta=(chosen-other).mean(1);strata=delta.reshape(4,16).mean(1);mean=float(delta.mean())
        upper=float(np.quantile(strata[ix].mean(1),.95))
        return dict(strata=strata.tolist(),draws=len(ix),delta_nll=mean,ppl_pct=100*math.expm1(mean),
                    upper_nll=upper,upper_pct=100*math.expm1(upper),
                    wins_ties_losses=[int(v.sum()) for v in (delta<0,delta==0,delta>0)])
    x,y=compare(d),compare(q)
    return dict(targets=chosen.size,switches=int(m.sum()),vs_dynamic=x,vs_q4=y,
                advance=bool(m.sum()>=4 and sum(v<0 for v in x['strata'])>=3 and
                             x['delta_nll']<0 and y['upper_nll']<=math.log1p(.01)))


def draw(key):
    if key not in PANELS:raise ValueError('unknown panel')
    def rank(i):
        return hashlib.sha256(f'harpq-quality-cohort-v1:{key}:{i}'.encode('ascii')).digest(),i
    return [i for s in range(32) for i in sorted(set(range(16*s,16*s+16))-EXCLUDE,key=rank)[:2]]


def jobs():
    return [(g,k,draw(k)[q*16]) for q in range(4)
            for k in (('wiki','play') if q%2==0 else ('play','wiki'))
            for g in ((2,4) if q%2==0 else (4,2))]


def input_view(panels,g,key,i):
    if (g,key,i) not in jobs():raise ValueError('only the registered first slice can run')
    return panels[key][i,:64].tolist()


def bill(n):
    if type(n)!=int or n<1:raise ValueError('expected a positive number of histories')
    return [n*b for b in ROW_BILL]


def panel(path,key):
    a=np.load(BytesIO(bound_bytes(path,PANELS[key],1<<20)),allow_pickle=False)
    if a.shape!=(512,65) or a.dtype!=np.int64 or a.min()<0 or a.max()>=32000:
        raise ValueError('wrong physical cohort panel')
    return a


def identities(panels):
    if set(panels)!=set(PANELS):raise ValueError('both original sources required')
    def digest(key,i):
        return hashlib.sha256(panels[key][i,:64].astype('<u2').tobytes()).hexdigest()
    used={digest(k,i) for k in panels for i in EXCLUDE};out={}
    for k in panels:
        out[k]=[]
        for i in draw(k):
            h=digest(k,i)
            if h in used:raise ValueError('duplicate or previously streamed physical history; do not redraw')
            used.add(h);out[k].append([i,h])
    return out


def forecast(delta):
    d=np.asarray(delta,dtype='f8')
    if d.shape!=(64,) or not np.isfinite(d).all():raise ValueError('need 32 complete paired strata')
    idx=np.random.default_rng(620433).integers(0,32,(10000,32))
    upper=float(np.quantile(d.reshape(32,2).mean(1)[idx].mean(1),.95))
    interval=[upper-1e-4,upper+1e-4];limit=math.log1p(.01)
    return dict(dense_point_pct=100*math.expm1(float(d.mean())),dense_upper_nll=upper,
                dense_upper_pct=100*math.expm1(upper),physical_upper_nll_range=interval,
                physical_upper_pct_range=[100*math.expm1(v) for v in interval],
                decision='incompatible' if interval[0]>limit else
                         'within_if_faithful' if interval[1]<=limit else 'indeterminate')


def pilot_summary(rows):
    a=np.asarray(rows,dtype='f8')
    if a.shape!=(4,3) or not np.isfinite(a).all() or a.min()<0:
        raise ValueError('need four complete physical, dense and external losses')
    physical,dense,external=a.T
    delta=float((physical-external).mean());error=float(abs(physical-dense).max())
    return dict(windows=4,targets=256,physical_nll=float(physical.mean()),external_nll=float(external.mean()),
                delta_nll=delta,relative_ppl_pct=100*math.expm1(delta),max_dense_drift=error,faithful=error<=1e-4)


def window_policy_floor(dynamic,fixed,external):
    d,f,q=(np.asarray(v,dtype='f8') for v in (dynamic,fixed,external))
    if any(v.shape!=(64,) or not np.isfinite(v).all() or v.min()<0 for v in (d,f,q)):
        raise ValueError('need three complete matched 64-window loss vectors')
    floor=forecast(np.minimum(d,f)-q)
    margin=math.log1p(.01)-floor['physical_upper_nll_range'][0]
    return dict(dynamic=forecast(d-q),fixed=forecast(f-q),oracle=floor,
                strict_dynamic_fixed_ties=[int(v.sum()) for v in (d<f,f<d,d==f)],
                optimistic_margin_nats=margin,decision='ruled_out' if margin<0 else 'not_ruled_out')


def token_detail(delta,same):
    d=np.asarray(delta,dtype='f8');s=np.asarray(same)
    if d.shape!=(256,) or not np.isfinite(d).all() or s.shape!=d.shape or s.dtype!=bool:
        raise ValueError('four once-counted histories per source required')
    harm=np.sort(d[d>0]);gross=float(harm.sum())
    return dict(wins=int((d<0).sum()),ties=int((d==0).sum()),losses=len(harm),top1_agree=int(s.sum()),
                mean_delta_nll=float(d.mean()),gross_excess_nats=gross,
                worst_five_share=None if not gross else float(harm[-5:].sum()/gross))


def selection_gain(delta,physical,static):
    ref=forecast(delta)
    h,s=(np.asarray(v,dtype='f8') for v in (physical,static))
    if any(a.shape!=(4,) or not np.isfinite(a).all() or a.min()<0 for a in (h,s)):
        raise ValueError('four matched nonnegative physical and static row losses required')
    return dict(dense_point_pct=ref['dense_point_pct'],dense_upper_pct=ref['dense_upper_pct'],
                conditional_range_pct=ref['physical_upper_pct_range'],
                below_zero_if_faithful=ref['physical_upper_nll_range'][1]<0,
                physical_point_pct=100*math.expm1(float((h-s).mean())),physical_window_wins=int((h<s).sum()))
