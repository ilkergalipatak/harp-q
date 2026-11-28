"""Frozen block-0 output-fidelity follow-up; no device or checkpoint dependency."""
import numpy as np

ROWS=(63,3,11,19,27,36,43,51,59)  # first is unscored
PREFILL=6
DECODE=56
LENGTH=PREFILL+DECODE
GROUPS=(PREFILL,)+(1,)*DECODE
ARMS=(22,33,32)  # W4 control, always V/O W6, prefill-only V/O W6


def choose(data):
    if data.shape!=(64,65) or data.dtype!=np.int64 or not 0<=data.min()<=data.max()<32000:
        raise ValueError('wrong sealed ID array')
    xs=data[list(ROWS),:LENGTH].copy()
    prompts=set(map(tuple,xs[:,:PREFILL]))
    prior=set(map(tuple,data[[0,5,15,25,35,45,55],16:22]))
    if len(prompts)!=len(ROWS) or prompts & prior:
        raise ValueError('duplicated or previously used prefill')
    return xs


def token_errors(arm,source):
    """Exclude prefill; normalize each position by its own BF16 output norm."""
    y,z=(np.asarray(v,dtype=np.float64) for v in (arm,source))
    if (z.ndim!=2 or z.shape[0]!=LENGTH or z.shape[1]<1 or y.shape!=z.shape
            or not np.isfinite(y).all() or not np.isfinite(z).all()):
        raise ValueError('incomplete layer outputs')
    base=z[PREFILL:]
    norm=np.linalg.norm(base,axis=1)
    if not (norm>0).all():raise ValueError('zero reference output')
    err=np.linalg.norm(y[PREFILL:]-base,axis=1)/norm
    if not np.isfinite(err).all():raise ValueError('undefined relative error')
    return err


def fidelity(w4,mixed,high):
    """Pair at identical positions, then resample requests, never individual tokens."""
    x,y,z=(np.asarray(a,dtype=np.float64) for a in (w4,mixed,high))
    n=len(ROWS)-1
    if any(a.shape!=(n,DECODE) or not np.isfinite(a).all() or a.min()<0 for a in (x,y,z)):
        raise ValueError('expected three complete sets of token errors')
    draws=np.random.default_rng(20261129).integers(n,size=(10000,n))
    def metric(v):
        return dict(mean=float(v.mean()),per_context=v.tolist(),
                    paired_interval=np.quantile(v[draws].mean(axis=1),[.025,.975]).tolist())
    def bins(a):return a.reshape(n,7,8).mean(axis=2)
    low,mix,hi=map(bins,(x,y,z));extra=mix-hi
    r=dict(late_excess=metric(extra[:,-1]),excess_growth=metric(extra[:,-1]-extra[:,0]),
           late_vs_w4=metric(mix[:,-1]-low[:,-1]),
           mean_error_by_bin={k:a.mean(0).tolist() for k,a in ((22,low),(32,mix),(33,hi))})
    limits={'late_excess':.05,'excess_growth':.02,'late_vs_w4':.01}
    r['checks']={k:r[k]['paired_interval'][1]<=v for k,v in limits.items()}
    r['advance']=all(r['checks'].values())
    return r
