"""Offline W4 rounding experiment. Neither v2 decode nor the serving runtime changes."""
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from .quantization import (ProgressiveQuantizedMatrix, ProgressiveStage, dequantize_prefix,
                           pack_2bit, quantize_progressive, unpack_2bit)

CAL_SHA = 'e98c37407c1b27a40133f53dcd8a8c74ffc58e69baf595b6f8b1416ad4aad576'


def balance_codes(error, codes, scale):
    """One legal int2 move per coefficient, preserving scale and minimizing group DC error.

    error is source minus the actual decoded W4. For fixed direction and count,
    ordering by direction*error descending minimizes the added squared error.
    Stable sorting breaks ties by column. A zero-scale group is left untouched.
    """
    error, codes, scale = map(np.asarray, (error, codes, scale))
    if (codes.ndim != 2 or not codes.size or codes.dtype != np.int8 or error.shape != codes.shape
            or scale.shape != (len(codes), 1) or not np.isfinite(error).all()
            or not np.isfinite(scale).all() or np.any(scale < 0) or codes.min() < -2 or codes.max() > 1):
        raise ValueError("invalid residual groups, scales or signed int2 codes")
    total = error.sum(axis=1, keepdims=True, dtype=np.float64)
    steps = np.rint(np.divide(total, scale, out=np.zeros_like(total), where=scale != 0))
    direction = np.sign(steps).astype(np.int8)
    eligible = np.where(direction > 0, codes < 1, codes > -2)
    count = np.minimum(abs(steps), eligible.sum(axis=1, keepdims=True)).astype(np.intp)
    order = np.argsort(np.where(eligible, -direction*error, np.inf), axis=1, kind="stable")
    moves = np.empty_like(codes)
    np.put_along_axis(moves, order, (np.arange(codes.shape[1]) < count)*direction, axis=1)
    return codes + moves


def balanced_w4(weight, q):
    """Build an isolated two-stage representation, never reuse the old W6/W8 suffix."""
    w = np.asarray(weight)
    if (w.shape != q.original_shape or w.dtype != np.float32 or q.padded_shape != w.shape
            or q.tile_shape != (128,128) or q.group_size != 128 or q.stage_count < 2):
        raise ValueError("expected aligned FP32 source and at least two group128 stages")
    rows, cols = w.shape
    a,b = q.stages[:2]
    packed = np.empty_like(b.packed_codes).reshape(rows, cols//4)

    def stripe(tile_row):
        sl = slice(128*tile_row,128*(tile_row+1))
        def groups(stage):
            raw = stage.packed_codes.reshape(rows,cols//4)[sl]
            codes = unpack_2bit(raw, 128*cols).reshape(-1,128)
            scales = stage.scales[tile_row,:,:,0].T.reshape(-1,1).astype('f4')
            return codes, scales
        c1,s1 = groups(a)
        c2,s2 = groups(b)
        err = w[sl].reshape(-1,128) - (c1*s1 + c2*s2)
        new = balance_codes(err,c2,s2)
        packed[sl] = pack_2bit(new).reshape(128,-1)
        return int(np.count_nonzero(new!=c2))

    with ThreadPoolExecutor(max_workers=4) as pool:
        changed = sum(pool.map(stripe, range(rows//128)))
    result = ProgressiveQuantizedMatrix(q.original_shape, q.padded_shape, q.tile_shape, q.group_size,
                                        (a,ProgressiveStage(packed.ravel(),b.scales)))
    return result, changed


def repair_w4_suffix(weight, pair):
    """Offline only: preserve the frozen pair; fit stages 3 and 4 to source minus its W4."""
    w=np.asarray(weight)
    if (not isinstance(pair,ProgressiveQuantizedMatrix) or pair.stage_count!=2 or pair.group_size!=128
            or pair.tile_shape!=(128,128) or pair.original_shape!=pair.padded_shape
            or w.shape!=pair.original_shape or w.dtype!=np.float32 or not np.isfinite(w).all()):
        raise ValueError("expected aligned FP32 source and a frozen two-stage group128 prefix")
    residual=w-dequantize_prefix(pair,2)
    rows,cols=w.shape
    codes=np.empty((2,rows,cols//4),dtype='u1')
    scales=np.empty((2,*pair.stages[0].scales.shape),dtype='f2')

    def fit(i):
        sl=slice(128*i,128*(i+1))
        tail=quantize_progressive(residual[sl],stage_count=2)
        for j,s in enumerate(tail.stages):
            codes[j,sl]=s.packed_codes.reshape(128,-1)
            scales[j,i]=s.scales[0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(fit,range(rows//128)):pass
    return ProgressiveQuantizedMatrix(pair.original_shape,pair.padded_shape,pair.tile_shape,128,
             (*pair.stages,*(ProgressiveStage(codes[i].ravel(),scales[i]) for i in (0,1))))
