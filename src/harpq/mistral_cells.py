"""Experimental MC1 up-projection bodies. Never decode an HQRA tail as MC1."""
import numpy as np
from .anchor_packets import _pack, decode_stripe, encode_stripe, length


def _digits(part,offset=0):
    raw=np.frombuffer(part,'u1',offset=offset)
    return ((raw[:,None]>>np.array([0,2,4,6],'u1'))&3).reshape(-1,128)


def _cell(base,low,cols):
    hi=_digits(base,2*cols)
    q=((hi&1)*4+_digits(low)).astype('f4')
    left=np.maximum(0,q-.5)
    return hi>=2,left,np.minimum(7,q+.5)-left


def encode(weight):
    base,low,*_=encode_stripe(weight)
    cols=weight.shape[1]
    s=np.frombuffer(base,'<f2',count=cols).astype('f4')[:,None]
    _,left,width=_cell(base,low,cols)
    mag=np.abs(np.asarray(weight,'f4')).reshape(-1,128)/np.where(s>0,s,1)
    bin16=np.floor((mag-left)*(16/width)).clip(0,15).astype('u1')
    return base,low,_pack(bin16>>2),_pack(bin16)


def decode(parts,cols):
    if len(parts)<=2:return decode_stripe(parts,cols)
    if len(parts)>4 or any(len(p)!=length(cols,i) for i,p in enumerate(parts)):
        raise ValueError('incomplete magnitude-cell prefix')
    sign,left,width=_cell(*parts[:2],cols)
    index=_digits(parts[2]);count=4
    if len(parts)==4:index=index*4+_digits(parts[3]);count=16
    val=left+(index.astype('f4')+.5)*(width/count)
    val[(left==0)&(index==0)]=0
    val[(left==6.5)&(index==count-1)]=7
    s=np.frombuffer(parts[0],'<f2',count=cols).astype('f4')[:,None]
    if not np.isfinite(s).all() or np.any(s<0):raise ValueError('invalid magnitude-cell scale')
    return (np.where(sign,-val,val)*s).reshape(128,cols)


def verdict(old_fixed,new_fixed,old_dynamic,new_dynamic):
    out={}
    draws=np.random.default_rng(620472).integers(0,64,(10000,64))
    for key,old,new in [('fixed',old_fixed,new_fixed),('dynamic',old_dynamic,new_dynamic)]:
        x,y=(np.asarray(v,'f8') for v in (old,new))
        if x.shape!=(64,) or y.shape!=x.shape or not np.isfinite([x,y]).all():
            raise ValueError('64 paired finite development losses required')
        diff=y-x;mean=float(diff.mean());upper=float(np.quantile(diff[draws].mean(1),.95))
        out[key]=dict(delta_nll=mean,ppl_pct=float(np.expm1(mean)*100),upper_nll=upper,
                      wins_ties_losses=[int(f.sum()) for f in (diff<0,diff==0,diff>0)])
    out['advance']=out['fixed']['delta_nll']<0 and out['dynamic']['ppl_pct']<=-.2 and out['dynamic']['upper_nll']<0
    return out
