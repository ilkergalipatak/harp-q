"""One fixed power-of-two up-only preconditioner; private calibration study."""
import numpy as np

STRIPES=(tuple(range(0,112,28)),tuple(range(7,112,14)))


def fit(rms):
    r=np.asarray(rms,'f8')
    if r.shape!=(4096,) or not np.isfinite(r).all() or (r<0).any():raise ValueError('bad fit RMS')
    x=np.log2(np.maximum(r,2.**-30)).reshape(-1,64)
    out=np.rint(.5*(x-np.median(x,axis=1)[:,None])).clip(-2,2).astype('i1').ravel()
    out[r==0]=0
    return out


def pack(exp):
    x=np.asarray(exp)
    if x.shape!=(4096,) or x.dtype!=np.int8 or x.min()<-2 or x.max()>2:raise ValueError('invalid exponents')
    bits=((x.astype('u1')[:,None]+2)>>np.arange(3,dtype='u1'))&1
    return np.packbits(bits,bitorder='little').tobytes()


def unpack(buf):
    if len(buf)!=1536:raise ValueError('short scale map')
    bits=np.unpackbits(np.frombuffer(buf,'u1'),bitorder='little').reshape(-1,3)
    e=bits.astype('i1')@np.array([1,2,4],'i1')-2
    if pack(e)!=buf:raise ValueError('noncanonical scale map')
    return e


def reduce_screen(energy):
    x=np.asarray(energy,'f8')
    if x.shape!=(32,2,32,2,2) or not np.isfinite(x).all() or x.min()<0:raise ValueError('bad panel')
    out={}; passed=True
    for s,sl in [('fit',slice(0,16)),('held-first',slice(16,24)),('held-last',slice(24,32)),('held',slice(16,32))]:
        e=x[:,:,sl].sum((0,2))
        if (e[:,:,0]<=0).any():raise ValueError('empty paid or unpaid exposure')
        ratios=e[:,:,1]/e[:,:,0];out[s]=ratios.tolist()
        if s!='fit':passed=passed and bool((ratios[:,0]<=.97).all() and (ratios[:,1]<=1.01).all())
    return dict(ratios=out,advance=passed)
