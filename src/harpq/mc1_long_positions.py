"""Paired position summaries. All deltas are signed natural-log loss, never averages of PPL."""
import numpy as np
from .mc1_deployment32 import ROWS


def _array(x,shape):
    a=np.asarray(x,dtype='f8')
    if a.shape!=shape or not np.isfinite(a).all() or (a<0).any():
        raise ValueError('invalid target or loss geometry')
    return a


def disclose(target,old):
    a=_array(target,(64,64))
    if not np.array_equal(a.mean(1),_array(old,(64,))):
        raise ValueError('archived window means changed')
    return a


def contrast(h,q,short_h,short_q):
    h,q=(_array(x,(512,64)) for x in (h,q))
    sh,sq=(_array(x,(32,)) for x in (short_h,short_q))
    result={};idx=list(ROWS)
    for key,a in [('all',h-q),('selected',(h-q)[idx])]:
        prefix,suffix,full=(float(x.mean()) for x in (a[:,:16],a[:,16:],a))
        if not np.isclose((prefix+3*suffix)/4,full,rtol=0,atol=1e-12):
            raise ValueError('position partition does not reconcile')
        result[key]=dict(rows=len(a),prefix=prefix,suffix=suffix,full=full)
    p=result['selected']['prefix']
    dh=float(np.mean(sh-h[idx,:16].mean(1)));dq=float(np.mean(q[idx,:16].mean(1)-sq))
    total=float(np.mean(sh-sq))
    if not np.isclose(p+dh+dq,total,rtol=0,atol=1e-12):raise ValueError('shape bridge mismatch')
    result['bridge']=dict(dense_prefix=p,harp_shape=dh,q4_shape=dq,physical=total)
    return result


def shape_errors(short,long_prefix):
    d=_array(short,(32,16))-_array(long_prefix,(32,16))
    a=np.abs(d);i,j=np.unravel_index(a.argmax(),a.shape)
    return dict(signed_mean=float(d.mean()),mean_abs=float(a.mean()),max_abs=float(a[i,j]),
                max_at=[ROWS[i],int(j)+1])
