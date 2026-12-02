"""Frozen upstream × downstream original-weight interventions, and paired window inference."""
import numpy as np

ARMS=tuple(format(i,'03b') for i in range(8))


def is_original(k,n):
    if k not in ARMS:raise ValueError('unknown arm')
    _,_,layer,_,projection=n.split('.')
    i=int(layer)
    return (i==0 and k[0]=='1') or (i==1 and k[2 if projection=='down_proj' else 1]=='1')


def effects(loss):
    if set(loss)!=set(ARMS) or any(np.shape(v)!=(64,) or not np.isfinite(v).all() for v in loss.values()):
        raise ValueError('expected eight paired window means')
    d={k[:2]:loss[k[:2]+'1']-loss[k] for k in ARMS if k.endswith('0')}
    series={**{'down_'+u:v for u,v in d.items()},**{'interaction_'+u:v-d['00'] for u,v in d.items() if u!='00'}}
    a=np.stack(list(series.values()));mean=a.mean(1)
    draws=np.random.default_rng(620520).integers(64,size=(10000,64))
    radius=float(np.quantile(np.abs(a[:,draws].mean(2)-mean[:,None]).max(0),.95))
    return {k:dict(mean=float(m),ci=[float(m-radius),float(m+radius)],
                   halves=[float(x.mean()) for x in np.split(v,2)]) for (k,v),m in zip(series.items(),mean,strict=True)}
