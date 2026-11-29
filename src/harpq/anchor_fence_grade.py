"""Predeclared early stop for the matched single-staging DMA experiment."""
from statistics import median
from collections import Counter
from math import isfinite
from .anchor_phase import ab_order,grade
from .anchor_residency import sizes


def upload_sequence(idx,plan,slots,order):
    if set(order)!=set(idx) or len(order)!=len(idx) or set(plan)!=set(idx):
        raise ValueError('incomplete projection traversal')
    return [sizes(idx[n],plan[n])[1] for n in order if n not in slots or slots[n][0]!='gpu']


def copy_summary(data,seq):
    trials=data['trials'];modes=[False,True,True,False,False,True]
    if (not seq or data['sequence']!=seq or data['guards']!=sorted(set(seq)) or
            data['histogram']!={str(k):v for k,v in Counter(seq).items()} or data['warmup_per_mode']!=1 or
            len(trials)!=len(modes) or any(t['queued'] is not m or type(t['wall_ns'])!=int or t['wall_ns']<=0
            or not isfinite(t['stream_ms']) or t['stream_ms']<=0 for m,t in zip(modes,trials))):
        raise ValueError('invalid isolated copy plan or timing evidence')
    out={}
    for m in (False,True):
        cases=[t for t in trials if t['queued'] is m];wall=median(t['wall_ns'] for t in cases)
        out['queued' if m else 'blocking']=dict(median_wall_ns=wall,gb_s=sum(seq)/wall,
                                               median_stream_ms=median(t['stream_ms'] for t in cases))
    return out


def design():
    for rep,g,row,arms in ab_order():
        yield (rep,g,row),tuple('block' if a==1 else 'fence' for a in arms)


def decision(rows):
    keys=dict(design());first={k for k in keys if k[0]==0}
    if set(rows) not in (first,set(keys)):raise ValueError('incomplete or unplanned time series')
    screen={};pairs={}
    for k,arms in rows.items():
        if set(arms)!={'block','fence'}:raise ValueError('unpaired trial')
        for s,t in arms.values():
            if len(s)!=3 or any(type(v)!=int or v<=0 for v in (*s,t)):raise ValueError('bad times')
        pairs[k]={1:arms['block'],4:arms['fence']}
        if k in first:
            a,b=(median(arms[n][0]) for n in ('block','fence'))
            screen[f'{k[1]}-{k[2]}']=dict(medians_ns=[a,b],passed=100*b<=95*a)
    advance=all(p['passed'] for p in screen.values())
    if set(rows)==first:
        return dict(screen=screen,verdict='repeat required' if advance else 'screen failed')
    if not advance:raise ValueError('unplanned repeat after failed screen')
    result=grade(pairs)
    return dict(screen=screen,result=result,verdict='passed' if result['passed'] else 'repeat failed')
