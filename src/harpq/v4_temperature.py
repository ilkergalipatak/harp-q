"""Offline quality diagnostics; nothing here changes the quantizer or serving path."""
import numpy as np

BETAS=np.arange(75,126,dtype=np.float64)/100
UNIT=25


def append_logits(path,first,raw,length=64,vocab=32000):
    if (first<0 or raw.ndim!=3 or raw.shape[1:]!=(length,vocab) or not raw.shape[0] or
            raw.dtype!=np.dtype('<f4') or not np.isfinite(raw).all()):
        raise ValueError('invalid vocabulary export')
    if first and (not path.exists() or path.stat().st_size!=first*length*vocab*4):
        raise ValueError('non-contiguous vocabulary export')
    with path.open('ab' if first else 'xb') as f:raw.tofile(f)


def curves(scores,target):
    """Window mean NLL at each beta; center logits before the exponential."""
    x=np.asarray(scores);y=np.asarray(target)
    if (x.ndim!=2 or not x.size or y.shape!=(len(x),) or y.dtype.kind not in 'iu'
            or y.min()<0 or y.max()>=x.shape[1] or not np.isfinite(x).all()):
        raise ValueError('invalid logits or labels')
    v=x.astype('f8');v-=v.max(1,keepdims=True);selected=v[np.arange(len(y)),y]
    tmp=np.empty_like(v);out=[]
    for b in BETAS:
        np.multiply(v,b,out=tmp);np.exp(tmp,out=tmp)
        out.append(np.mean(np.log(tmp.sum(1))-b*selected))
    return np.array(out),int(np.sum(v.argmax(1)==y))


def choose(windows):
    a=np.asarray(windows)
    if a.ndim!=2 or not len(a) or a.shape[1]!=len(BETAS) or not np.isfinite(a).all():raise ValueError('invalid fit')
    v=a.mean(axis=0)
    return min(range(len(v)),key=lambda i:(v[i],abs(i-UNIT),i))


def oracle_floor(loss):
    """Secant extrapolation bounds the minimum of convex mean NLL, incl. off-grid."""
    v=np.asarray(loss,dtype='f8')
    if v.shape!=BETAS.shape or not np.isfinite(v).all() or np.diff(v,2).min() < -1e-9:
        raise ValueError('not a convex grid')
    k=int(v.argmin())
    if k==0:return float(min(v[0],2*v[1]-v[2])),False
    if k==len(v)-1:return float(min(v[-1],2*v[-2]-v[-3])),False
    return float(2*v[k]-max(v[k-1],v[k+1])),True


def assess(h,q,chosen,correct):
    h,q,c=map(np.asarray,(h,q,correct))
    if (h.shape not in ((32,len(BETAS)),(64,len(BETAS))) or h.shape!=q.shape or
            c.shape!=(2,len(h)) or not np.isfinite(c).all() or (c<0).any() or (c>48).any()
            or len(chosen)!=2 or any(type(i) is not int or not 0<=i<len(BETAS) for i in chosen)
            or not np.isfinite(h).all() or not np.isfinite(q).all()):raise ValueError('invalid holdout')
    a,b=chosen
    result={}
    draws=np.random.default_rng(620519).integers(0,len(h),size=(10000,len(h)))
    for label,i,j in [('raw',UNIT,UNIT),('calibrated',a,b)]:
        u,w=h[:,i],q[:,j];gap=u-w;boot=gap[draws].mean(1)
        result[label]=dict(ppl=np.exp([u.mean(),w.mean()]).tolist(),gap_nll=float(gap.mean()),
            gap_pct=float(100*np.expm1(gap.mean())),ci95_pct=(100*np.expm1(np.quantile(boot,[.025,.975]))).tolist(),
            upper95_pct=float(100*np.expm1(np.quantile(boot,.95))),harp_wins=int(np.sum(gap<0)))
    floor,global_bound=oracle_floor(h.mean(0))
    delta=(h[:,a]-q[:,b])-(h[:,UNIT]-q[:,UNIT])
    return dict(**result,beta=[BETAS[a],BETAS[b]],correct_rate=(c.mean(1)/48).tolist(),windows=len(h),
        gap_change_nll=float(delta.mean()),gap_change_ci95_nll=np.quantile(delta[draws].mean(1),[.025,.975]).tolist(),
        harp_oracle_floor_pct=float(100*np.expm1(floor-q[:,b].mean())),floor_all_positive_beta=global_bound,
        external_pass=result['calibrated']['upper95_pct']<=1.)
