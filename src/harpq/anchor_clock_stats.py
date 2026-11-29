"""Numeric component only: paired request bootstrap, never evidence of a verified memory envelope."""
import numpy as np


def _metrics(rows,weights):
    if len(rows)!=32:raise ValueError('32 requests required in fixed panel order')
    times=[];owner=[];totals=[];counts=[];ttft=[]
    def valid(x):return type(x) is int and 0<x<=3600*10**9
    for i,repeat in enumerate(rows):
        if len(repeat)!=3:raise ValueError('all repeats required; do not drop failed cases')
        group=[];cold=0
        for r in repeat:
            d=r['decode_ns'];t=r['ttft_ns']
            if not valid(t) or not 0<=len(d)<=31 or not all(map(valid,d)):raise ValueError('invalid nanoseconds')
            group.extend(d);cold+=t
        # Do not erase immediate EOS requests or invent warm samples for them.
        if not group:raise ValueError('no warm sample for this request/arm: inconclusive')
        times.extend(group);owner.extend([i]*len(group))
        counts.append(len(group));totals.append(sum(group));ttft.append(cold)
    order=np.argsort(times,kind='stable')
    values=np.asarray(times)[order];owners=np.asarray(owner)[order]
    count=weights@counts
    out=dict(mean=(weights@totals)/count,ttft=(weights@ttft)/(32*3))
    # Linear quantile of the repeated observations, including ragged EOS lengths.
    for key,p in [('p50',.5),('p95',.95)]:
        q=(count-1)*p;lo=q.astype(np.int64);frac=q-lo;dest=[]
        for at in range(0,len(weights),64):
            sl=slice(at,at+64);cdf=weights[sl,owners].cumsum(axis=1)
            lower=(cdf<=lo[sl,None]).sum(axis=1)
            upper=(cdf<=(lo[sl]+(frac[sl]>0))[:,None]).sum(axis=1)
            dest.extend(values[lower]+frac[sl]*(values[upper]-values[lower]))
        out[key]=np.array(dest)
    return out


def cluster_ratios(samples):
    """Inputs: within one panel/budget/history, both arms in identical request and repeat order."""
    if set(samples)!={'q4','harp'}:raise ValueError('paired engines required')
    indices=np.random.default_rng(620309).integers(0,32,(10000,32))
    weights=np.zeros((10001,32),dtype=np.int64);weights[0]=1
    np.add.at(weights,(np.arange(1,10001)[:,None],indices),1)
    harp=_metrics(samples['harp'],weights);q4=_metrics(samples['q4'],weights)
    point={};upper={}
    for key in harp:
        ratio=harp[key]/q4[key]
        point[key]=float(ratio[0]);upper[key]=float(np.quantile(ratio[1:],.95))
    passed=point['mean']<=.90 and upper['mean']<1 and upper['p95']<=1.05 and upper['ttft']<=1.05
    return dict(point=point,upper95=upper,numeric_thresholds_met=passed)
