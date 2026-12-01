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


def local_rows(errors,turnover):
    keys=list(map(str,range(32)))
    if set(errors)!=set(keys) or set(turnover)!=set(keys):raise ValueError('incomplete layers')
    s=np.array([errors[k] for k in keys],dtype='f8')
    if s.shape!=(32,2,32,2) or not np.isfinite(s).all() or s.min()<0 or s[:,0].sum(1).min()<=0:
        raise ValueError('invalid per-window layer errors')
    r=np.array([turnover[k]['replaced'] for k in keys])
    if r.shape!=(32,2) or r.dtype.kind not in 'iu' or r.min()<0 or (r>[32*16*112,32*48*112]).any():
        raise ValueError('invalid set turnover')
    ratios=s[:,1,:,1].sum(1)/s[:,0,:,1].sum(1)
    return (*s.sum(0),dict(suffix_replaced=int(r[:,1].sum()),suffix_selected=32*32*48*112,
               suffix_layers_better=int((ratios<1).sum()),suffix_layer_ratios=ratios.tolist()))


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


def attribution(ee,ge,eg,gg):
    """Symmetric contributions to gain-minus-energy NLL in a two-by-two cross."""
    z=[np.asarray(v,'f8') for v in (ee,ge,eg,gg)]
    if any(v.shape!=(32,64) or not np.isfinite(v).all() or v.min()<0 for v in z):
        raise ValueError('need four complete trajectories')
    ix=np.random.default_rng(620481).integers(0,32,(10000,32))
    out={}
    for key,s in [('first16',slice(16)),('suffix',slice(16,None))]:
        a,b,c,d=[v[:,s].mean(1) for v in z]
        contrasts=dict(early_mnat=((b-a)+(d-c))/2,last_mnat=((c-a)+(d-b))/2,
                       difference_mnat=b-c,interaction_mnat=d-b-c+a,total_mnat=d-a)
        out[key]={k:(1000*np.r_[v.mean(),np.quantile(v[ix].mean(1),[.025,.975])]).tolist()
                  for k,v in contrasts.items()}
    return out
