"""One fixed 16-position prompt, followed by decisions from each live hybrid activation."""
import math
import numpy as np
from .qlayer import micro_choices

ARMS=('staticmicro','micro','phase16')


def require_prompt(h,f):
    h,f=(np.asarray(v,dtype='<f8') for v in (h,f))
    if h.shape!=f.shape or h.ndim!=2 or h.shape[1]!=64 or not np.array_equal(h[:,:16].view('<u8'),f[:,:16].view('<u8')):
        raise ValueError('hybrid prompt target losses differ from the pure fixed forward')


def bands(fixed,suffix_energy):
    f=np.asarray(fixed);s=np.asarray(suffix_energy)
    if (f.shape!=(59,) or f.dtype.kind not in 'iu' or f.min()<0 or f.max()>=448 or
            len(np.unique(f))!=59 or s.ndim!=3 or s.shape[1:]!=(48,448) or not len(s)):
        raise ValueError('expected 59 fixed bands and 48 live suffix positions')
    dynamic,_=micro_choices(s)
    return np.concatenate([np.broadcast_to(f,(len(s),16,59)),dynamic],axis=1)


def compare(hybrid,dynamic,fixed,q4=None):
    n=64 if q4 is None else 512
    h,d,f=[np.asarray(v,dtype='f8') for v in (hybrid,dynamic,fixed)]
    if any(v.shape!=(n,64) or not np.isfinite(v).all() or v.min()<0 for v in (h,d,f)):
        raise ValueError('expected complete nonnegative target-loss panels')
    groups=n if q4 is None else 32
    draw=np.random.default_rng(620472 if q4 is None else 620474).integers(0,groups,(10000,groups))
    def pair(y,z):
        delta=y-z;g=delta.reshape(groups,-1).mean(1);mu=float(g.mean())
        upper=float(np.quantile(g[draw].mean(1),.95))
        return dict(delta_nll=mu,upper_nll=upper,ppl_pct=100*math.expm1(mu),upper_pct=100*math.expm1(upper),
                    window_wins=int((delta<0).sum()),group_wins=int((g<0).sum()))
    def part(s):
        x,y,z=(v[:,s].mean(1) for v in (h,d,f))
        return dict(vs_dynamic=pair(x,y),vs_fixed=pair(x,z),ppl={
            k:math.exp(v.mean()) for k,v in [('hybrid',x),('dynamic',y),('fixed',z)]})
    out=part(slice(None))
    out['segments']={k:part(s) for k,s in [('prompt',slice(0,16)),('continuation',slice(16,None))]}
    out['passed']=out['vs_dynamic']['upper_nll']<=math.log1p(.005) and out['vs_fixed']['upper_nll']<0
    if q4 is not None:
        q=np.asarray(q4,dtype='f8')
        if q.shape!=(n,) or not np.isfinite(q).all() or q.min()<0:raise ValueError('missing paired Q4 windows')
        out['vs_q4']=pair(h.mean(1),q);out['ppl']['q4']=math.exp(q.mean())
        out['passed']=out['passed'] and out['vs_q4']['upper_nll']<=math.log1p(.01)
    return out
