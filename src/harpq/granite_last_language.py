"""Development language gates, not a stopping rule based on local activation error."""
import numpy as np
from .granite_progressive import quality_delta

def compare(loss,dynamic,bf16):
    rel=quality_delta(loss,dynamic,64);abs_=quality_delta(loss,bf16,64)
    return dict(ppl=float(np.exp(np.asarray(loss,dtype=float).mean())),vs_dynamic=rel,vs_bf16=abs_,
                passes=rel["upper95_ratio"]<1 and abs_["upper95_ratio"]<=1.01)
