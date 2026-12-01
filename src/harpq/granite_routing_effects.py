"""Paired target diagnostics; routing classification alone is not causal."""
import numpy as np

GROUPS=("identical","order_only","w8_only","active_only","both")

def classify(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if a.ndim!=3 or a.shape[-1]!=8 or a.shape!=b.shape or not a.size:
        raise ValueError("expected token/layer/eight routes")
    for x in (a,b):
        if x.dtype.kind not in "ui" or x.min()<0 or x.max()>=32 or np.any(np.diff(np.sort(x,-1))==0):
            raise ValueError("invalid router identities")
    active=(np.sort(a,-1)!=np.sort(b,-1)).any(axis=(1,2))
    suffix=(np.sort(a[:,:,:2],-1)!=np.sort(b[:,:,:2],-1)).any(axis=(1,2))
    rank=(a!=b).any(axis=(1,2))
    return np.select([active&suffix,active,suffix,rank],[4,3,2,1],default=0)

def localization(a,b,base,new,pred0,pred1):
    kind=classify(a,b);delta=new-base
    if not (delta.shape==base.shape==new.shape==pred0.shape==pred1.shape==(64,64)
            and kind.shape==(4096,) and np.isfinite(delta).all()):raise ValueError("incomplete panel")
    out={};flat=delta.ravel();changed=(pred1!=pred0).ravel()
    for j,k in enumerate(GROUPS):
        use=kind==j;v=flat[use];gain=-v[v<0].sum();cost=v[v>0].sum()
        out[k]=dict(n=v.size,better=int((v<0).sum()),tied=int((v==0).sum()),worse=int((v>0).sum()),
                    gross_gain=float(gain),gross_loss=float(cost),net=float(v.sum()),
                    mean=float(v.mean()) if v.size else None,changed_prediction=int(changed[use].sum()))
    if sum(g["n"] for g in out.values())!=delta.size or not np.isclose(sum(g["net"] for g in out.values()),delta.sum()):
        raise ValueError("strata failed to reconcile")
    blocks=delta.reshape(16,-1).mean(1);loo=(blocks.sum()-blocks)/15
    return dict(groups=out,block_means=blocks.tolist(),block_wins=int((blocks<0).sum()),
                loo_mean_range=[float(loo.min()),float(loo.max())],ratio=float(np.exp(delta.mean())))

def contrast(loss):
    if set(loss)!={"MM","MC","CM","CC"} or any(v.shape!=(64,64) or not np.isfinite(v).all() for v in loss.values()):
        raise ValueError("incomplete two-by-two cohort")
    mm,mc,cm,cc=(loss[k] for k in ("MM","MC","CM","CC"))
    w0,w1,r0,r1=cm-mm,cc-mc,mc-mm,cc-cm
    w=(w0+w1)/2;r=(r0+r1)/2;total=cc-mm
    if not np.allclose(w+r,total,rtol=0,atol=1e-12):raise ValueError("effects do not sum per target")
    indices=np.random.default_rng(620414).integers(0,16,size=(5000,16));out={}
    for k,x in dict(weight_m_routes=w0,weight_c_routes=w1,route_m_weights=r0,route_c_weights=r1,
                    weight=w,router=r,total=total,interaction=w1-w0).items():
        blocks=x.reshape(16,-1).mean(1)
        out[k]=dict(mean=float(x.mean()),ci95=np.quantile(blocks[indices].mean(1),[.025,.975]).tolist())
    return out
