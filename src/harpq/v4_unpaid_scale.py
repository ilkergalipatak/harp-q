"""Fit only currently serialized FP16 scales. Zero/unused features keep their old scales."""
import numpy as np

LAYERS=(0,8,16,24)
BANDS=(0,16,32,48,64,80,96,111)


def merge_child(old,new,take):
    """Select whole ordinary W4 residual groups (FP16 scale and 32 four-vector indices)."""
    mask=np.asarray(take)
    if (mask.ndim!=1 or mask.dtype!=bool or not mask.size or
            len(old)!=len(new) or len(old)!=34*mask.size):raise ValueError('W4 group geometry')
    a,b=(np.frombuffer(z,'u1') for z in (old,new));k=2*mask.size
    return np.where(mask[:,None],b[:k].reshape(-1,2),a[:k].reshape(-1,2)).tobytes()+np.where(
        mask[:,None],b[k:].reshape(-1,32),a[k:].reshape(-1,32)).tobytes()


def refit(phi,scale,target,weight):
    x,s,y,w=map(np.asarray,(phi,scale,target,weight))
    if (x.ndim!=2 or not x.size or s.shape!=(x.shape[1],) or s.dtype!=np.dtype('<f2') or
            y.shape!=w.shape or y.shape!=(len(x),) or (s<0).any() or (w<0).any() or
            not all(np.isfinite(z).all() for z in (x,s,y,w))):raise ValueError('invalid scale design')
    old=s.astype('f8');d=x.astype('f8')*old;v=d*np.sqrt(w)[:,None];a=v.T@v;diag=a.diagonal().copy()
    valid=diag>0;delta=np.zeros_like(old)
    if np.any(valid):
        a=a[np.ix_(valid,valid)]+np.diag(.1*diag[valid])
        delta[valid]=np.linalg.solve(a,d[:,valid].T@(w*(y-d.sum(1))))
    return (old*(1+np.clip(delta,-.125,.125))).clip(0,65504).astype('<f2')
