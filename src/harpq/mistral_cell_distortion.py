"""Additive counts, SSE and signed magnitude errors, split by actual W4 code."""
import numpy as np
from .anchor_packets import decode_stripe
from .mistral_cells import _digits,decode


def stripe(w,old,new):
    cols=w.shape[1]
    if not (len(old)==len(new)==4 and old[:2]==new[:2]):raise ValueError('unmatched full prefixes')
    q=((_digits(old[0],2*cols)&1)*4+_digits(old[1])).ravel()
    group=np.where(q==0,0,np.where(q==7,2,1))
    out=np.zeros((3,9),'f8');out[:,0]=np.bincount(group,minlength=3)
    truth=w.ravel().astype('f8');absolute=np.abs(truth)
    for i,(d,fn,bodies) in enumerate([(3,decode_stripe,old),(3,decode,new),(4,decode_stripe,old),(4,decode,new)]):
        v=fn(bodies[:d],cols).ravel().astype('f8')
        out[:,1+i]=np.bincount(group,weights=(v-truth)**2,minlength=3)
        out[:,5+i]=np.bincount(group,weights=np.abs(v)-absolute,minlength=3)
    if not np.isfinite(out).all():raise ValueError('nonfinite distortion')
    return out


def summary(layers):
    x=np.asarray(layers,dtype='f8')
    if (x.shape!=(32,3,9) or not np.isfinite(x).all() or (x[:,:,:5]<0).any() or
            not np.all(x[:,:,0].sum(1)==14336*4096) or not np.all(x[:,:,0]==np.floor(x[:,:,0]))):
        raise ValueError('incomplete 32-layer accounting')
    groups=x.sum(0);out={}
    for name,row in zip(('zero','interior','seven','all'),[*groups,groups.sum(0)],strict=True):
        n=row[0]
        if n<=0 or min(row[1],row[3])<=0:raise ValueError('unidentified distortion denominator')
        out[name]=dict(count=int(n),mse=(row[1:5]/n).tolist(),bias=(row[5:9]/n).tolist(),
            sse_change_pct=(100*(row[[2,4]]/row[[1,3]]-1)).tolist())
    return out


def down_summary(layers,depths):
    from .mistral_cell_pack import down_levels
    total=summary(layers)['all']['count']
    if len(depths)!=32:raise ValueError('expected the actual 32 layer depths')
    down_levels({f'model.layers.{i}.mlp.down_proj':v for i,v in enumerate(depths)})
    x=np.asarray(layers,dtype='f8').sum(1);i=np.arange(32);j=np.where(np.array(depths)==3,1,3)
    old=float(x[i,j].sum());new=float(x[i,j+1].sum())
    if old<=0:raise ValueError('undefined distortion comparison')
    return dict(count=total,old_mse=old/total,new_mse=new/total,change_pct=100*(new/old-1))
