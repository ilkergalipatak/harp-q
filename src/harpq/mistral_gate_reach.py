"""Fixed-W4 lower bounds for the existing HQRA signed-digit decoder, not a new codec."""
import numpy as np
from .anchor_packets import decode_stripe


def measure(weight,parts):
    w=np.asarray(weight)
    if len(parts)!=4 or w.ndim!=2 or w.shape[0]!=128 or w.dtype!=np.float32 or not np.isfinite(w).all():
        raise ValueError('expected one finite BF16-derived FP32 stripe and all four stored stages')
    cols=w.shape[1]
    base=decode_stripe(parts[:2],cols)
    if not np.array_equal(np.signbit(base),np.signbit(w)):raise ValueError('stored anchor sign differs')
    base=np.abs(base.astype('f8')).reshape(-1,128)
    s=np.frombuffer(parts[0],'<f2',cols).astype('f8')[:,None]
    residual=np.abs(w.astype('f8')).reshape(-1,128)-base
    sat=(s>0)&(base==7*s)
    normalized=residual/np.where(s>0,s,1)
    out={k:[] for k in ('actual_sse','oracle_sse','range_sse','max_anchor_range_sse','max_anchor_beyond')}
    def sse(x):return float(np.square(x).sum(dtype='f8'))
    # 4*d6+d8 covers every integer from -10 to +5, without gaps.
    for depth,den,low,high in ((3,4,-2,1),(4,16,-10,5)):
        left=low*s/den;right=high*s/den
        limited=residual-np.clip(residual,left,right)
        chosen=np.rint(normalized*den).clip(low,high)
        optimum=residual-chosen*(s/den)
        actual=np.subtract(w,decode_stripe(parts[:depth],cols),dtype='f8')
        out['actual_sse'].append(sse(actual));out['oracle_sse'].append(sse(optimum))
        out['range_sse'].append(sse(limited))
        beyond=sat&(residual>right)
        out['max_anchor_range_sse'].append(sse(limited[beyond]))
        out['max_anchor_beyond'].append(int(np.count_nonzero(beyond)))
    return out
