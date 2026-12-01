"""Descriptive, paired within-pack selection contrast on 64 development histories."""
import math
from hashlib import sha256
import numpy as np
from .fixed_band_slot import calibrated_pages
from .mistral_cell_receipts import down_external


def jobs():
    return [(k,0,t) for k in ('wiki','play') for t in ('dynamic','fixed','repeat')]+[
            (k,i,'fixed') for i in range(1,8) for k in ('wiki','play')]


def arms(tag,chunk):
    if (type(chunk)!=int or chunk not in range(8) or tag not in ('fixed','repeat','dynamic') or
            tag!='fixed' and chunk!=0):raise ValueError('unregistered selector arm or control chunk')
    return ('micro',) if tag=='dynamic' else ('staticmicro',)


def fixed_receipt(ranking):
    bands=(calibrated_pages(ranking).reshape(59,8)[:,0]//8).astype('<u2')
    return dict(hash=sha256(bands.tobytes()*4096).hexdigest(),pages=472*4096,
                ranges=4096*(1+int(np.count_nonzero(np.diff(np.sort(bands))!=1))))


def external(dynamic,fixed,q4):
    ref=down_external(dynamic,fixed,q4);stat=down_external(fixed,dynamic,q4)
    return dict(dynamic_fixed=ref['original'],dynamic_q4=ref['q4'],fixed_q4=stat['q4'],
                fixed_q4_noninferior=stat['q4']['upper_nll']<=math.log1p(.01),
                passes=ref['advance'],ppl={k:float(np.exp(np.mean(x,dtype='f8')))
                    for k,x in [('dynamic',dynamic),('fixed',fixed),('q4',q4)]})


def development(dynamic,fixed):
    d,f=(np.asarray(x,dtype='f8') for x in (dynamic,fixed))
    if d.shape!=(64,) or f.shape!=d.shape or not np.isfinite([d,f]).all() or min(d.min(),f.min())<0:
        raise ValueError('expected 64 nonnegative paired development NLLs')
    delta=d-f;draws=np.random.default_rng(620472).integers(0,64,(10000,64))
    avg=float(delta.mean());upper=float(np.quantile(delta[draws].mean(1),.95))
    return dict(dynamic_ppl=math.exp(d.mean()),fixed_ppl=math.exp(f.mean()),delta_nll=avg,upper_nll=upper,
                ppl_pct=100*math.expm1(avg),upper_pct=100*math.expm1(upper),
                wins_ties_losses=[int(x.sum()) for x in (delta<0,delta==0,delta>0)])
