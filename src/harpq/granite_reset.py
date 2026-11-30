"""Independent audit of both signed prefix-depth choices in a reset-only session."""
import numpy as np


def verify_resets(ordered,applied,sessions,length,*,always_w6=False):
    ids=np.asarray(ordered);bits=np.asarray(applied)
    if (sessions<1 or length<1 or ids.shape!=(sessions*length,24,8) or bits.shape!=(2,sessions*length,24)
            or not all(np.issubdtype(x.dtype,np.integer) for x in (ids,bits))
            or ids.min()<0 or ids.max()>=32 or np.any(np.diff(np.sort(ids,axis=-1),axis=-1)==0)):
        raise ValueError("bad route or projection witness")
    expected=np.zeros((sessions*length,24),dtype=np.uint8)
    if not always_w6:expected[::length]=3
    if not np.all(bits==expected[None]):raise ValueError("unexpected refinement after KV reset")
