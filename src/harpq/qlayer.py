"""Fixed-budget Mistral calibration policies in physical up-page order."""
import math
import numpy as np
from .anchor_packets import paired_gate


def layer_order(control, probes):
    x,y=np.asarray(control),np.asarray(probes)
    if x.shape!=(32,) or y.shape!=(32,32) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("32 paired single-layer probes required")
    return np.argsort((y-x).mean(1),kind="stable").tolist()


def allocation(order,kind):
    if len(order)!=32 or any(type(i)!=int for i in order) or sorted(order)!=list(range(32)):
        raise ValueError("invalid fitted layer ranking")
    if kind=="focus":
        sizes=[0]*32
        for i in order[:4]:sizes[i]=3584
        sizes[order[4]]=768
    elif kind=="spread":
        sizes=[256]*32
        for i in order[:27]:sizes[i]=512
    else:raise ValueError("unknown band policy")
    return sizes


def band_starts(energy,size):
    e=np.asarray(energy,dtype="f8")
    if e.ndim<1 or e.shape[-1]!=14 or not np.isfinite(e).all() or np.any(e<0):
        raise ValueError("expected fourteen nonnegative band energies")
    if size==768:
        e=e[...,:-2]+e[...,1:-1]+e[...,2:]
        return 256*np.argmax(e,axis=-1)[...,None]
    if size not in (256,512):raise ValueError("unsupported partial layer")
    return 256*np.argsort(-e,axis=-1,kind="stable")[...,:size//256]


def verdict(dynamic,static,reference):
    pair=paired_gate(dynamic,reference);matched=paired_gate(dynamic,static)
    return dict(vs_reference=pair,vs_static=matched,
                advance=pair["upper95"]<=math.log(1.005) and matched["delta_nll"]<0)


def micro_choices(scores):
    e=np.asarray(scores)
    if e.ndim<1 or e.shape[-1]!=448 or not np.isfinite(e).all() or (e<0).any():
        raise ValueError("expected 448 nonnegative eight-page band scores")
    selected=np.argsort(-e.astype("f8",copy=False),axis=-1,kind="stable")[...,:59]
    ranges=1+np.count_nonzero(np.diff(np.sort(selected,axis=-1),axis=-1)!=1,axis=-1)
    return selected,ranges


def micro_pages(bands):
    ix=np.asarray(bands)
    if (ix.ndim<1 or ix.shape[-1]!=59 or ix.dtype.kind not in "iu" or ix.min()<0 or ix.max()>=448
            or np.any(np.diff(np.sort(ix,axis=-1),axis=-1)==0)):
        raise ValueError("expected 59 distinct physical eight-page bands")
    return (8*ix.astype("i4")[...,None]+np.arange(8)).reshape(*ix.shape[:-1],472).astype("<u2")
