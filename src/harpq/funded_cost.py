"""Exclusive wall-clock attribution; never add nested reader and acquire clocks."""
import numpy as np

FIELDS = ('parent','parent_load','parent_read','parent_sha','parent_h2d',
          'child_read','child_check','child_h2d','project')


def paired_staging(existing, half, slack):
    if any(type(v)!=int or v<0 for v in (existing,half,slack)) or not half or not existing:
        raise ValueError('invalid workspace geometry')
    total=max(existing,2*half)
    if total-existing>slack:raise ValueError('up/down workspace exceeds reserved slack')
    return total,half


def partition(wall, spans):
    if set(spans)!=set(FIELDS) or any(type(v)!=int or v<0 for v in [wall,*spans.values()]):
        raise ValueError('invalid time counters')
    bill={k:spans[k] for k in FIELDS if k not in ('parent','parent_load')}
    bill['parent_host']=spans['parent']-spans['parent_load']-spans['parent_h2d']
    bill['parent_unpack_other']=spans['parent_load']-spans['parent_read']-spans['parent_sha']
    bill['other']=wall-sum(bill.values())
    if min(bill.values())<0:raise ValueError('overlapping or misnested clocks')
    return bill


def paired_clock(plain, ahead):
    a,b=(np.asarray(x,dtype='f8') for x in (plain,ahead))
    if a.shape!=(11,) or b.shape!=(11,) or not all(np.isfinite(x).all() and x.min()>0 for x in (a,b)):
        raise ValueError('expected eleven positive paired clocks')
    def stats(x):return np.array([x.mean(),np.quantile(x,.95,method='linear')])
    old,new=stats(a),stats(b);reduction=1-new/old
    return dict(plain_ms=(old/1e6).tolist(),ahead_ms=(new/1e6).tolist(),reduction=reduction.tolist(),
                passes=bool(np.all(new<=.9*old)))
