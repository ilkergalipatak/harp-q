"""Admission-only fixed band for the Marian prototype's resident FP32 base."""
import numpy as np

from .marian_band_cache import BANDS,CODE,FRAME_PAIR


def fold_band(reader,band):
    if type(band) is not int or band not in range(BANDS):
        raise ValueError("invalid calibrated band")
    payload,ranges=reader.fetch(band)
    if payload is None:
        if ranges:raise ValueError("missing payload with success receipt")
        return reader.base.T.copy(),[]
    if not isinstance(payload,bytes) or len(payload)!=CODE or ranges!=[(band*FRAME_PAIR,FRAME_PAIR)]:
        raise ValueError("unexpected verified extent")
    w=reader.base.T.copy()
    sl=slice(256*band,256*(band+1))
    q=((np.frombuffer(payload,"u1")[:,None]>>np.arange(0,8,2,dtype="u1"))&3).astype("i1")
    delta=np.where(q>=2,q-4,q).reshape(256,512)
    scale=reader.signed_scale[sl]
    mixed=reader.base[sl]+scale*delta*.25
    # A zero digit sum must retain the authenticated sign bit, as in dense_levels.
    w[:,sl]=np.where(mixed==0,np.copysign(np.float32(0),scale),mixed).T
    return w,ranges
