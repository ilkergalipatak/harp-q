"""Offline pruning of the final MC1 refinement, never its ancestors."""
import numpy as np


def masks(active,calibration,*,width=64,keep=112):
    a,b=(np.asarray(v,dtype='f8') for v in (active,calibration))
    if (a.ndim!=2 or b.ndim!=2 or not min(len(a),len(b)) or a.shape[1]!=b.shape[1]
            or type(width)!=int or width<=0 or a.shape[1]%width or type(keep)!=int
            or not 0<keep<=a.shape[1]//width or not all(np.isfinite(v).all() for v in (a,b))):
        raise ValueError('invalid activation, calibration or quota')
    def energy(v):return np.square(v.reshape(len(v),-1,width)).sum(-1)
    def top(e):
        m=np.zeros(e.shape,bool)
        np.put_along_axis(m,np.argsort(-e,axis=1,kind='stable')[:,:keep],True,axis=1)
        return m
    d=top(energy(a))
    return d,np.broadcast_to(top(energy(b).sum(0,keepdims=True)),d.shape)


def errors(x,delta,dynamic,fixed):
    x,d=np.asarray(x,'f8'),np.asarray(delta,'f8');m,s=map(np.asarray,(dynamic,fixed))
    if (x.ndim!=2 or d.ndim!=2 or d.shape[1]!=x.shape[1] or m.ndim!=2 or m.shape!=s.shape
            or len(m)!=len(x) or m.dtype!=bool or s.dtype!=bool or m.shape[1]==0 or x.shape[1]%m.shape[1]
            or not np.isfinite(x).all() or not np.isfinite(d).all()):
        raise ValueError('incompatible output stripe or mask')
    width=x.shape[1]//m.shape[1]
    inputs=np.concatenate((x,x*np.repeat(~m,width,axis=1),x*np.repeat(~s,width,axis=1)))
    y=(inputs@d.T).reshape(3,len(x),d.shape[0])
    return np.square(y).sum(2).T


def replacement():
    payload=112*65536
    return payload+8192+4096,payload+4096


def verdict(rows):
    a=np.asarray(rows,'f8')
    if a.ndim!=2 or a.shape[1]!=3 or not np.isfinite(a).all() or (a<0).any():
        raise ValueError('invalid squared errors')
    base,dynamic,fixed=a.sum(0)
    if min(base,fixed)<=0:raise ValueError('undefined comparison')
    return bool(dynamic<=.5*base and dynamic<=.90*fixed)


def development(candidate,control):
    """Decision on the fixed 64-window development set, not an external quality gate."""
    a,b = (np.asarray(v,dtype='f8') for v in (candidate,control))
    if any(v.shape!=(64,) or not np.isfinite(v).all() or np.min(v)<0 for v in (a,b)):
        raise ValueError('64 paired finite window losses required')
    d=a-b
    index=np.random.default_rng(620475).integers(0,64,(10000,64))
    upper=float(np.quantile(d[index].mean(1),.95,method='linear'))
    return dict(targets=4096,delta_nll=float(d.mean()),upper_nll=upper,
                relative_ppl_pct=float(100*np.expm1(d.mean())),upper_pct=float(100*np.expm1(upper)),
                advance=bool(upper<=np.log1p(.01)))
