"""Independent read arithmetic for these pinned Mixtral geometries and clustered tail contrast."""
import numpy as np

FRESH_SEAL='268d3f5a27afac418e7057d2c18fedfa167fa0d3e135a914d1ab497d5ab0567a'


def expected_reads(routes,mode):
    if mode not in ('fixed','swap'): raise ValueError('unknown placement')
    seen=set(); out=[]; stage=47841280
    for step,rows in enumerate(routes):
        if not rows or any(len(pair)!=2 or len(set(pair))!=2 or
               any(type(i)!=int or not 0<=i<8 for i in pair) for pair in rows):
            raise ValueError('invalid top-2 routes')
        used={i for pair in rows for i in pair}
        # Each attention group first needs 200 aligned packets, 28,672,000 B.
        n=57344000 if step==0 else 0
        for i in used:
            if i not in seen: n+=(3 if i==6 else 2)*stage
            elif mode=='fixed' and i==6: n+=2*stage
            elif mode=='swap' and i==3: n+=stage
        seen.update(used); out.append(n)
    return out


def paired_p95(old,new):
    x,y=(np.asarray(t,dtype='f8')/1e6 for t in (old,new))
    if any(t.shape!=(2,24,32) or not np.isfinite(t).all() or t.min()<=0 for t in (x,y)):
        raise ValueError('invalid paired tail data')
    rng=np.random.default_rng(620294); d=[]
    for _ in range(100):
        draws=rng.integers(24,size=(100,24))
        def q(t): return np.quantile(t.transpose(1,0,2)[draws].reshape(100,-1),.95,axis=1)
        d.extend(q(y)-q(x))
    ci=np.quantile(d,[.025,.975]).tolist()
    repeats=(np.quantile(y,.95,axis=(1,2))-np.quantile(x,.95,axis=(1,2))).tolist()
    return dict(paired_ci_ms=ci,per_repeat_delta_ms=repeats,lower=bool(max(repeats)<0 and ci[1]<0))
