"""Prespecified paired prefill and whole-request decisions; periods remain separate."""
import numpy as np


def decision(periods):
    if len(periods)!=2:
        raise ValueError('two complete periods required')
    result=[]
    modes=('base','serial','early')
    for rows in periods:
        if set(rows)!=set(range(48,64)) or any(set(arms)!=set(modes) for arms in rows.values()):
            raise ValueError('wrong row/arm set')
        metrics={}; data={}
        for m in modes:
            values=[rows[r][m] for r in range(48,64)]
            if any(len(v)!=9 or any(type(n)!=int or n<=0 for n in v) for v in values):
                raise ValueError('expected nine positive integer forward clocks in ns')
            x=np.array(values,dtype=np.int64)
            pre=x[:,0];request=x.sum(axis=1);tail=float(np.quantile(x[:,1:],.95))
            data[m]=(pre,request,tail)
            metrics[m]=dict(prefill_ms=float(np.median(pre))/1e6,request_s=float(np.median(request))/1e9,
                            decode_p50_ms=float(np.median(x[:,1:]))/1e6,decode_p95_ms=tail/1e6)
        vs={}
        p,q,d=data['early']
        for m in ('base','serial'):
            b,s,t=data[m];a,z=float(np.median(p)),float(np.median(b));c,y=float(np.median(q)),float(np.median(s))
            halves=[float(np.median((b-p)[i:i+8]))/1e6 for i in (0,8)]
            pw=int((p<b).sum());qw=int((q<s).sum())
            vs[m]=dict(prefill_change_pct=100*(a/z-1),request_change_pct=100*(c/y-1),
                       decode_p95_change_pct=100*(d/t-1),prefill_wins=pw,request_wins=qw,
                       half_prefill_saving_ms=halves,prefill_pass=100*a<85*z and pw>=12 and min(halves)>0,
                       request_pass=100*c<95*y and qw>=12 and d<=t)
        result.append(dict(metrics=metrics,vs=vs))
    return dict(periods=result,**{k:all(v[k] for period in result for v in period['vs'].values())
                                  for k in ('prefill_pass','request_pass')})
