"""Independent algebraic oracle, not a packet decoder."""
import numpy as np


def midpoint(weight,depth):
    w=np.asarray(weight,dtype="f4")
    if depth not in range(1,5) or w.ndim!=2 or w.shape[1]%32:
        raise ValueError("invalid group32 midpoint request")
    g=w.reshape(-1,32)
    scale=(abs(g).max(1,keepdims=True)/127).astype("f2").astype("f4")
    idx=np.rint(abs(g)/np.where(scale>0,scale,1)).clip(0,127)
    width=4**(4-depth)
    levels=np.floor(idx/width)*width+(width-1)*.5
    return np.copysign(levels*scale,g).reshape(w.shape)
