"""Same-input local counterfactual: refine one whole band, score all output coordinates."""
import numpy as np


def choices(x,base,high,original,bands):
    x,base,high,original=[np.asarray(z,'f8') for z in (x,base,high,original)]
    if (type(bands)!=int or bands<2 or x.ndim!=2 or base.ndim!=2 or base.shape!=high.shape
            or base.shape!=original.shape or x.shape[1]!=base.shape[0] or x.shape[1]%bands
            or not all(np.isfinite(a).all() for a in (x,base,high,original))):
        raise ValueError('invalid activation or weight geometry')
    err=x@(base-original)
    width=x.shape[1]//bands
    def cost(i):
        sl=slice(i*width,(i+1)*width)
        return np.square(err+x[:,sl]@(high[sl]-base[sl])).sum(1)
    energy=np.square(x).reshape(len(x),bands,width).sum(2)
    return energy,np.stack([cost(i) for i in range(bands)],axis=1)


def reduce(layers,ends):
    if (len(layers)!=6 or len(ends)!=12 or ends[-1]!=101 or
            any(type(v)!=int or v<=u for u,v in zip([0]+ends[:-1],ends,strict=True))):
        raise ValueError('incomplete authored sentence/layer panel')
    positions={k:np.zeros(101) for k in ('energy','proxy','fixed','oracle')}
    changed=oracle_diff=0
    for layer in layers:
        e,y,fit=[np.asarray(layer[k],'f8') for k in ('energy','cost','fit')]
        if (e.shape!=(101,8) or y.shape!=e.shape or fit.shape!=(8,2) or
                any(not a.size or not np.isfinite(a).all() or a.min()<0 for a in (e,y,fit))
                or type(layer['fixed'])!=int or layer['fixed'] not in range(8)):
            raise ValueError('invalid layer evidence')
        gain=np.maximum(fit[:,0]-fit[:,1],0)
        picks=dict(energy=e.argmax(1),proxy=(e*gain).argmax(1),fixed=layer['fixed'],oracle=y.argmin(1))
        changed+=int((picks['proxy']!=picks['energy']).sum());oracle_diff+=int((picks['energy']!=picks['oracle']).sum())
        for k,j in picks.items():positions[k]+=y[np.arange(101),j]
    total={k:float(a.sum()) for k,a in positions.items()};base=total['energy'];gap=base-total['oracle']
    if base<=0 or gap<0:raise ValueError('invalid reference squared error')
    wins=sum(positions['proxy'][i:j].sum()<positions['energy'][i:j].sum()
             for i,j in zip([0]+ends[:-1],ends,strict=True))
    recovery=(base-total['proxy'])/gap if gap else None
    return dict(sse=total,oracle_reduction_pct=100*gap/base,recovery=recovery,wins=int(wins),
                proxy_changed=changed,oracle_changed=oracle_diff,pass_screen=bool(
                gap/base>=.05 and recovery is not None and recovery>=.25 and wins>=8 and total['proxy']<total['fixed']))
