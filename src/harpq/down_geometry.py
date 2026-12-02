"""Portable fixed-input down error accounting. Arrays: layer, window, metric."""
import numpy as np

FIELDS=('unpaid','paid','cross','applied','unpaid_diag','paid_diag','all_w2','all_w4','all_w6','gold')
TERMS=('unpaid_diag','paid_diag','unpaid_offdiag','paid_offdiag','cross')


def metrics(x):
    x=np.asarray(x,'f8')
    if (x.ndim!=3 or x.shape[2]!=len(FIELDS) or min(x.shape[:2])<1 or not np.isfinite(x).all()
            or (x[:,:,[0,1,3,4,5,6,7,8,9]]<0).any()):raise ValueError('malformed energies')
    a,b,c,d=x[:,:,:4].transpose(2,0,1)
    if np.any(abs(c)>2*np.sqrt(a*b)+1e-8) or not np.allclose(a+b+c,d,rtol=5e-5,atol=1e-10):
        raise ValueError('partition energy does not reproduce direct output error')
    return x


def compare(old,new,draws=10000):
    o,n=metrics(old),metrics(new)
    if o.shape!=n.shape or not np.array_equal(o[:,:,-1],n[:,:,-1]):raise ValueError('unpaired gold')
    d=o[:,:,3];v=n[:,:,3]
    if (d<=0).any():raise ValueError('zero baseline error')
    def relative(mask):return float((v[:,mask].sum(1)/d[:,mask].sum(1)).mean())
    ratio=relative(slice(None));total=d.sum(1)
    delta=(n-o).sum(1)/total[:,None];t=delta.mean(0)
    terms=dict(zip(TERMS,[t[4],t[5],t[0]-t[4],t[1]-t[5],t[2]],strict=True))
    if abs(sum(terms.values())-(ratio-1))>2e-4:raise ValueError('change decomposition')
    windows=d.shape[1];rng=np.random.default_rng(620518)
    counts=rng.multinomial(windows,np.full(windows,1/windows),size=draws)
    boot=((counts@v.T)/(counts@d.T)).mean(1)
    ratios=v.sum(1)/total
    return dict(ratio=ratio,ci95=np.quantile(boot,[.025,.975]).tolist(),pooled_ratio=float(v.sum()/d.sum()),
                halves=[relative(s) for s in np.array_split(np.arange(windows),2)],wins=int(np.sum(ratios<1)),
                ratios_by_layer=ratios.tolist(),uniform_ratios={FIELDS[k]:float(np.mean(n[:,:,k].sum(1)/o[:,:,k].sum(1)))
                                                               for k in (6,7,8)},terms=terms)
