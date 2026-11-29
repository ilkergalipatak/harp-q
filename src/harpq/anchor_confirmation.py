"""Locked, two-source, outcome-blind test for the trained block swap."""
import math
import numpy as np
from .anchor_allocation import stratified

SEAL='68e6826aa11ef7884fb6c193d2b9801c3426f80eb589005b41035cf1c6e1b359'
EXECUTABLE='b5d784f30c435ab742eaecaa5d4ec0c3771a34b3ed278147bd158f36894eeebf'
GATE='1df3c2f8a4b133377cb40e18fe9e71e80b46bd173ef33ea8d79f4f5dac42c760'
CHOICE='7c9866e56c88f5b6e7fe8ccfe227d2797cd7ec16e6925be471f1feff250e464b'


def choose_panels(wiki,play,wiki_spans,play_spans,seen):
    starts={};rows={}
    starts['wiki'],rows['wiki']=stratified(wiki,64,wiki_spans,seen,620306)
    starts['play'],rows['play']=stratified(play,64,play_spans,[*seen,rows['wiki']],620307)
    return starts,rows


def final_decision(panels):
    if set(panels)!={'wiki','play'}:raise ValueError('two sealed panels required')
    report={}
    for k,entries in panels.items():
        if set(entries)!={'chosen','w6','rotated','q4'}:raise ValueError('missing quality controls')
        x={n:np.asarray(v,dtype='f8') for n,v in entries.items()}
        if any(v.shape!=(64,) or not np.isfinite(v).all() for v in x.values()):raise ValueError('invalid losses')
        comparisons={}
        indices=np.random.default_rng(620300).integers(0,32,(10000,32))
        for n in ('w6','rotated','q4'):
            d=x['chosen']-x[n];draws=d.reshape(32,2).mean(1)[indices].mean(1)
            comparisons[n]=dict(mean=float(d.mean()),upper=float(np.quantile(draws,.95)),wins=int((d<0).sum()))
        w,r,q=(comparisons[n] for n in ('w6','rotated','q4'))
        internal=bool(w['mean']<=-.005 and w['upper']<0 and r['upper']<0)
        external=bool(q['upper']<=math.log1p(.01))
        report[k]=dict(internal=internal,external=external,passed=internal and external,
                       comparisons=comparisons,ppl={n:math.exp(v.mean()) for n,v in x.items()})
    return dict(**report,advance=all(v['passed'] for v in report.values()))
