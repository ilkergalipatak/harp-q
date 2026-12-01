"""Optional W6 representation fitted in absolute weight units; legacy midpoint remains the default."""
import numpy as np

MID=4*np.arange(32,dtype=float)+1.5

def index_scale(w):
    w=np.asarray(w,dtype="<f4")
    if w.ndim!=2 or w.shape[1]%32 or not np.isfinite(w).all():raise ValueError("invalid group32 matrix")
    g=np.abs(w.reshape(-1,32))
    s=(g.max(axis=1,keepdims=True)/127).astype("<f2").astype("<f4")
    return np.rint(g/np.where(s>0,s,1)).clip(0,127).astype(np.uint8)//4,s

def moments(w):
    idx,s=index_scale(w);s=s.astype(float)
    y=np.abs(w.reshape(-1,32)).astype(float);i=idx.ravel()
    return np.stack([np.bincount(i,weights=weight.ravel(),minlength=32)
                     for weight in (y*y,s*y,np.broadcast_to(s*s,y.shape))])

def table(m):
    c=np.divide(m[1],m[2],out=MID.copy(),where=m[2]>0)
    return np.clip(c,MID-1.5,MID+1.5).astype("<f2")

def weight(w,c):
    if (c.dtype!=np.dtype("<f2") or c.shape!=(32,) or not np.isfinite(c).all() or
            np.any(c<MID-1.5) or np.any(c>MID+1.5)):raise ValueError("invalid explicit W6 table")
    idx,s=index_scale(w)
    return np.copysign((s*c.astype("<f4")[idx]).reshape(w.shape),w)

def error(m,c):
    c=np.asarray(c,dtype=float)
    return float(np.sum(m[0]-2*c*m[1]+c*c*m[2]))

def calibration(raw):
    if raw.shape!=(2,2,3,32) or not np.isfinite(raw).all():raise ValueError("invalid calibration inventory")
    final=[];gains={}
    for j,part in enumerate(("input","output")):
        m=raw[j];final.append(table(m.sum(axis=0)));gains[part]=[]
        for test,train in ((0,1),(1,0)):
            before=error(m[test],MID);after=error(m[test],table(m[train]))
            if before<=0 or after<0:raise ValueError("invalid control SSE")
            gains[part].append(dict(test_parity=test,mid=before,fitted=after,reduction=1-after/before))
    return np.stack(final),dict(cells=gains,passes=all(o["reduction"]>=.01 for cells in gains.values() for o in cells))
