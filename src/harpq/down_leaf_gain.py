"""Down-projection leaf admission: estimate output error removed, not input energy."""
import numpy as np


def gains(reference,low,high):
    """Additive over output-row stripes; negative gains are valid."""
    r,l,h=(np.asarray(t,'f8') for t in (reference,low,high))
    if r.ndim!=2 or not r.size or r.shape!=l.shape or r.shape!=h.shape or not all(np.isfinite(t).all() for t in (r,l,h)):
        raise ValueError('need three matching finite weight stripes')
    return ((r-l)**2-(r-h)**2).sum(0)


def ranked(x,coeff,width,keep):
    v=np.asarray(x,'f8');c=np.asarray(coeff,'f8')
    if (v.ndim<2 or c.shape!=(v.shape[-1],) or not np.isfinite(v).all() or not np.isfinite(c).all()
        or width<=0 or len(c)%width or not 0<keep<=len(c)//width):
        raise ValueError('bad gain score inputs')
    score=(v*v*c).reshape(*v.shape[:-1],-1,width).sum(-1)
    return np.argsort(-score,axis=-1,kind='stable')[...,:keep]


def verdict(energy_nll,gain_nll,energy_sse,gain_sse):
    e,g,a,b=(np.asarray(z,'f8') for z in (energy_nll,gain_nll,energy_sse,gain_sse))
    if (e.shape!=g.shape or e.shape!=(32,64) or a.shape!=b.shape or a.shape!=(32,2)
        or any(not np.isfinite(z).all() or z.min()<0 for z in (e,g,a,b)) or a.min()<=0):
        raise ValueError('incomplete whole-window evidence')
    ix=np.random.Generator(np.random.PCG64(620480)).integers(0,32,(10000,32))
    out={}
    for j,(key,s) in enumerate([('first16',slice(16)),('suffix',slice(16,None))]):
        delta=(g[:,s]-e[:,s]).mean(1);dr=delta[ix].mean(1)
        ratios=b[ix,j].sum(1)/a[ix,j].sum(1)
        out[key]=dict(ppl_pct=(100*np.expm1([delta.mean(),np.quantile(dr,.95)])).tolist(),
            sse_ratio=[float(b[:,j].sum()/a[:,j].sum()),float(np.quantile(ratios,.95))],
            language_wins=int((delta<0).sum()),local_wins=int((b[:,j]<a[:,j]).sum()))
    out['advance']=bool(out['suffix']['ppl_pct'][1]<0 and out['suffix']['sse_ratio'][1]<1)
    return out
