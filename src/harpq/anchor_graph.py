"""Frozen matched-arm accounting and full-KV drift metrics for the live packet anchor."""
import numpy as np


def register_anchor_paths(allowed,root):
    paths={root/'anchor/base.pack',root/'anchor/low.pack'}
    if any(p.resolve(strict=True)!=p or not p.is_file() for p in paths):
        raise ValueError('expected original regular, non-aliased anchor packs')
    allowed.update(paths)


def expected_io(arm,call):
    if arm not in ('full','partial','warm') or type(call)!=int or not 0<=call<10:
        raise ValueError('unknown arm/call')
    exact=arm=='full' or (arm=='warm' and call>0)
    hits=4 if call else 0
    return (32219136 if exact else 31350784)-hits*217088,(129 if exact else 125)-hits,hits,exact


def drift(ref,actual,tokens):
    shape=(1,8,tokens,128)
    a,b=(np.frombuffer(s,'<f4').reshape(shape) for s in (ref,actual))
    d=b.astype(np.float64)-a
    if not np.isfinite(d).all():raise ValueError('nonfinite cache delta')
    return float(np.square(d).sum()),float(np.square(d[:,:,:8]).sum()),float(np.square(d[:,:,-1]).sum()),float(np.abs(d).max())
