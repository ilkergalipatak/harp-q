"""Strict replay check for two independently started dense development workers."""
import numpy as np
from .granite_progressive import quality_delta


def check_repeat(a,b):
    specs={"loss":((64,64),"float64"),"pred":((64,64),"int32"),"routes":((64,64,24,8),"uint8")}
    for k,(shape,dtype) in specs.items():
        x,y=a[k],b[k]
        if x.shape!=shape or x.dtype!=dtype or y.dtype!=x.dtype or not np.array_equal(x,y):
            raise ValueError("independent repeat differs: "+k)
    if (not np.isfinite(a["loss"]).all() or a["loss"].min()<0 or a["pred"].min()<0 or a["pred"].max()>=49152
            or a["routes"].max()>=32 or (np.diff(a["routes"].astype("i2"),axis=-1)<=0).any()):
        raise ValueError("invalid repeated outputs")


def both_margins(pairs):
    if set(pairs)!={"A","B"}:raise ValueError("both development panels required")
    cells={k:dict(ppl=float(np.exp(x.mean())),bf16_ppl=float(np.exp(ref.mean())),
                  vs_bf16=quality_delta(x,ref,64)) for k,(x,ref) in pairs.items()}
    return dict(cells=cells,promising_endpoint=all(c["vs_bf16"]["pass_1pct"] for c in cells.values()))
