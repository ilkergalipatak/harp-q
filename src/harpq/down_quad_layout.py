"""A compact optional-tail permutation within unchanged 128-channel scale groups."""
import numpy as np


def fit(energy):
    e=np.asarray(energy,dtype=np.float64)
    if e.ndim!=2 or not len(e) or e.shape[1]!=32 or not np.isfinite(e).all() or e.min()<0:
        raise ValueError('expected nonnegative per-group quad energies')
    top=np.argsort(-e,axis=1,kind='stable')[:,:16].astype(np.uint32)
    return np.bitwise_or.reduce(np.uint32(1)<<top,axis=1).astype('<u4')


def _quads(masks):
    m=np.asarray(masks)
    if m.ndim!=1 or not m.size or m.dtype.kind!='u' or m.dtype.itemsize!=4:
        raise ValueError('expected uint32 group masks')
    hot=((m[:,None]>>np.arange(32,dtype=np.uint32))&1).astype(bool)
    if (hot.sum(1)!=16).any():raise ValueError('each leaf must hold exactly sixteen quads')
    return (np.argsort(~hot,axis=1,kind='stable')+32*np.arange(len(m))[:,None]).ravel()


def order(masks):
    """Physical channel position -> original logical column."""
    return (4*_quads(masks)[:,None]+np.arange(4)).ravel()


def repack(body,masks,*,inverse=False):
    b=np.asarray(body);p=_quads(masks)
    if b.ndim!=2 or not len(b) or b.shape[1]!=len(p) or b.dtype!=np.uint8:
        raise ValueError('expected complete rows of packed two-bit quads')
    return np.ascontiguousarray(b[:,np.argsort(p) if inverse else p])


def inspect_bank(raw):
    """Verify on-wire little-endian masks without relying on NumPy's permutation."""
    from struct import iter_unpack
    size=32*112*4
    if len(raw)!=16384 or any(raw[size:]):raise ValueError('invalid aligned table')
    changed=moved=0
    for (word,) in iter_unpack('<I',raw[:size]):
        if word.bit_count()!=16:raise ValueError('non-bisecting mask')
        changed+=word!=0xffff;moved+=(word>>16).bit_count()
    return changed,moved
