"""Offline W4-only research candidate; unchanged v2 decoding, base and scales."""
import numpy as np

from .quantization import ProgressiveQuantizedMatrix, ProgressiveStage, pack_2bit, unpack_2bit


def gram_sweep(error, codes, scale, gram):
    """One coordinate sweep; tensors have axes (input group, output row, column)."""
    e = np.asarray(error, dtype=np.float64)
    q = np.array(codes, copy=True)
    s = np.asarray(scale, dtype=np.float64)
    g = np.asarray(gram, dtype=np.float64)
    if (e.ndim != 3 or 0 in e.shape or e.shape != q.shape or s.shape != q.shape[:2]
            or g.shape != (q.shape[0], q.shape[2], q.shape[2])
            or q.dtype != np.int8 or q.min() < -2 or q.max() > 1
            or not all(np.isfinite(v).all() for v in (e,s,g)) or s.min() < 0
            or not np.allclose(g,g.transpose(0,2,1))):
        raise ValueError("invalid groups, covariance or W4 rounding input")
    grad = e @ g
    for i in range(q.shape[-1]):
        curvature = g[:, i, i, None]
        if np.any(curvature < 0):
            raise ValueError("negative curvature")
        denom = s * curvature
        target = q[:,:,i] + np.divide(grad[:,:,i], denom, out=np.zeros_like(s), where=denom>0)
        new = np.rint(target).clip(-2,1).astype(np.int8)
        delta = (new-q[:,:,i])*s
        better = delta*(2*grad[:,:,i]-delta*curvature)>0
        q[:,:,i] = np.where(better,new,q[:,:,i])
        grad -= np.where(better,delta,0)[:,:,None]*g[:,None,i,:]
    return q


def gram_pair(weight, pair, grams):
    """Repack one stripe at a time. Do not attach the old W6/W8 suffix."""
    if (pair.stage_count != 2 or pair.group_size != 128 or pair.tile_shape != (128,128)
            or weight.shape != pair.original_shape or pair.padded_shape != weight.shape):
        raise ValueError("expected aligned group128 W4")
    rows,cols = weight.shape
    a,b = pair.stages
    e = (weight-pair.dequantize(2)).reshape(rows,cols//128,128)
    q = unpack_2bit(b.packed_codes,rows*cols).reshape(e.shape)
    out = np.empty_like(b.packed_codes).reshape(rows,cols//4)
    for tile in range(rows//128):
        sl = slice(128*tile,128*tile+128)
        fit = gram_sweep(e[sl].transpose(1,0,2),q[sl].transpose(1,0,2),
                         b.scales[tile,:,:,0],grams)
        out[sl] = pack_2bit(fit.transpose(1,0,2)).reshape(128,-1)
    return ProgressiveQuantizedMatrix(weight.shape,weight.shape,(128,128),128,
                                      (a,ProgressiveStage(out.ravel(),b.scales)))


def screen_gate(control, candidate):
    """One ratio per projection; resample whole windows paired across Q, K and V."""
    x,y = map(lambda t: np.asarray(t,dtype=np.float64),(control,candidate))
    if (x.shape not in ((3,64),(3,24)) or y.shape!=x.shape or not np.isfinite(x).all()
            or not np.isfinite(y).all() or x.min()<=0 or y.min()<0):
        raise ValueError("expected three finite paired window error panels")
    ratio = y.mean(1)/x.mean(1)
    ix = np.random.default_rng(620299).integers(x.shape[1],size=(10000,x.shape[1]))
    boot = (y[:,ix].mean(2)/x[:,ix].mean(2)).mean(0)
    ci = np.quantile(boot,[.025,.975])
    return dict(ratios=ratio.tolist(),mean=float(ratio.mean()),ci=ci.tolist(),
                passed=bool(ratio.max()<=1 and ratio.mean()<=.90 and ci[1]<1))


def check_original_replay(reference, actual):
    x,y=(np.asarray(t,dtype=np.float64) for t in (reference,actual))
    if x.shape!=(64,) or y.shape!=x.shape or not np.isfinite([x,y]).all():
        raise ValueError('not the archived 64-window panel')
    delta=float(np.abs(x-y).max())
    if delta>2e-4:
        raise ValueError(f'original checkpoint window NLL mismatch: {delta}')
    return delta


def cpu_window_mse(activations, weight_error):
    """Independent linearity check; process at most four windows at once."""
    x,e=map(np.asarray,(activations,weight_error))
    if x.ndim!=3 or e.ndim!=2 or 0 in x.shape or 0 in e.shape or x.shape[-1]!=e.shape[1]:
        raise ValueError('incompatible activation/error geometry')
    return np.concatenate([np.square(x[i:i+4]@e.T,dtype=np.float64).mean((1,2))
                           for i in range(0,len(x),4)])


def screen_decision(matrices, gates):
    if set(matrices)!={'q_proj','k_proj','v_proj'} or len(gates)!=2:
        raise ValueError('incomplete screen')
    changes={}
    for tag,v in matrices.items():
        a,b=[v[k]['sizes'] for k in ('control','candidate')]
        if set(a)!=set(b) or not a: raise ValueError('container inventory changed')
        changes[tag]={k:b[k]-a[k] for k in a if b[k]!=a[k]}
    quality=all(g['passed'] for g in gates)
    size=not any(changes.values())
    return dict(size_deltas=changes,quality=quality,exact_size=size,passed=quality and size)
