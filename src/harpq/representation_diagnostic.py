"""Private C2 numerical experiment. Never a v2/native representation.

The isolated parameterized solver deliberately preserves calibration.py's arithmetic
and acceptance order; differential A05 tests guard that duplication. No public default
or production codebook is changed. See docs/SPEC_REPRESENTATION_DIAGNOSTIC.md.
"""
from dataclasses import dataclass

import numpy as np

from .quantization import (quantize_progressive, unpack_2bit,
                           _matrix_to_group_blocks, _group_blocks_to_matrix)

CONDITIONS = {'A05': ('A', .05), 'A10': ('A', 1.), 'S05': ('S', .05), 'S10': ('S', 1.)}


@dataclass(frozen=True)
class DiagnosticPair:
    """Owned, read-only numerical arrays, deliberately not a production matrix type.

    Indices have shape (2, groups, 128); scales (2, groups). The 17x2 trace stores
    summed best (joint objective, p2 error) at fallback and after each of 16 updates.
    Neither indices nor the NPZ research artifact are packed signed-int2 payloads.
    """
    condition: str
    original_shape: tuple[int, int]
    indices: np.ndarray
    scales: np.ndarray
    fit_trace: np.ndarray

    def __post_init__(self):
        if self.condition not in CONDITIONS:
            raise ValueError('unknown diagnostic condition')
        shape = tuple(self.original_shape)
        if len(shape) != 2 or any(isinstance(v, (bool, np.bool_)) or not isinstance(
                v, (int, np.integer)) or v <= 0 for v in shape):
            raise ValueError('positive integer matrix shape required')
        object.__setattr__(self, 'original_shape', shape)
        groups = self.padded_shape[0]*self.padded_shape[1]//128
        for name, dtype, expected in [('indices', np.uint8, (2,groups,128)),
                                     ('scales', np.float16, (2,groups)),
                                     ('fit_trace', np.float64, (17,2))]:
            value = np.asarray(getattr(self, name))
            if value.dtype != dtype or value.shape != expected or not np.isfinite(value).all():
                raise ValueError(f'invalid diagnostic {name} dtype/shape/values')
            if np.any(value < 0) or (name == 'indices' and np.any(value > 3)):
                raise ValueError(f'invalid diagnostic {name} range')
            if name == 'fit_trace' and np.any(np.diff(value, axis=0) > 0):
                raise ValueError('diagnostic best objectives must not increase')
            value = np.array(value, copy=True, order='C')
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @property
    def padded_shape(self):
        return tuple((int(v)+127)//128*128 for v in self.original_shape)

    @property
    def diagnostic_only(self):
        return True

    def decode(self, prefix):
        """Decode prefix 1/2 with reference FP32 stage accumulation, not replay FP16."""
        if isinstance(prefix, (bool, np.bool_)) or not isinstance(prefix, (int, np.integer)):
            raise TypeError('integer prefix required')
        if prefix not in (1,2):
            raise ValueError('diagnostic prefix must be 1 or 2')
        rows, cols = self.padded_shape
        output = np.zeros((rows,cols), np.float32)
        offset = 2 if CONDITIONS[self.condition][0] == 'A' else 1.5
        for i in range(prefix):
            levels = self.indices[i].astype(np.float32)-offset
            values = levels*self.scales[i,:,None].astype(np.float32)
            output += _group_blocks_to_matrix(values.reshape(rows//128,cols//128,128,1,128),
                                             (rows,cols), (128,128))
        return np.ascontiguousarray(output[:self.original_shape[0], :self.original_shape[1]])


def nearest(values, scales, grid):
    normalized = np.divide(values, scales[:, None], out=np.zeros_like(values),
                           where=scales[:, None] > 0)
    if grid == 'A':
        return np.clip(np.rint(normalized), -2, 1)
    if grid == 'S':
        return np.clip(np.rint(normalized+1.5), 0, 3)-1.5
    raise ValueError('unknown diagnostic grid')


def assign_pair(values, scale1, scale2, grid, base_weight):
    """Internal validated-array helper; exact conditional 16-pair search."""
    best = np.full(values.shape, np.inf)
    first, second = np.zeros_like(values), np.zeros_like(values)
    for code1 in np.arange(4) - (2 if grid == 'A' else 1.5):
        error1 = values-scale1[:, None]*code1
        code2 = nearest(error1, scale2, grid)
        error2 = error1-scale2[:, None]*code2
        cost = base_weight*error1**2 + error2**2
        better = cost < best
        best[better], first[better], second[better] = cost[better], code1, code2[better]
    return first, second


def objective(w, d, q1, q2, s1, s2, base_weight):
    e1 = w-q1*s1[:, None]
    e2 = e1-q2*s2[:, None]
    loss2 = np.sum(d*e2**2, axis=1)
    return base_weight*np.sum(d*e1**2, axis=1)+loss2, loss2


def fit_scales(w, d, q1, q2, base_weight):
    """Nonnegative 2-variable solve, rounded to the actual stored FP16 scales."""
    a = (1+base_weight)*np.sum(d*q1.astype(np.float64)**2, axis=1)
    b = np.sum(d*q1*q2, axis=1)
    c = np.sum(d*q2.astype(np.float64)**2, axis=1)
    u = (1+base_weight)*np.sum(d*w*q1, axis=1)
    v = np.sum(d*w*q2, axis=1)
    det = a*c-b*b
    valid = det > np.finfo(np.float64).eps*np.maximum(a*c, 1e-300)
    s1 = np.divide(c*u-b*v, det, out=np.zeros_like(u), where=valid)
    s2 = np.divide(a*v-b*u, det, out=np.zeros_like(v), where=valid)
    candidates = [(np.zeros_like(u), np.zeros_like(v)),
        (np.maximum(np.divide(u,a,out=np.zeros_like(u),where=a>0),0), np.zeros_like(v)),
        (np.zeros_like(u), np.maximum(np.divide(v,c,out=np.zeros_like(v),where=c>0),0)),
        (s1, s2)]
    best = np.full(len(w), np.inf)
    result1, result2 = np.zeros_like(u), np.zeros_like(v)
    for x,y in candidates:
        cost = a*x*x+2*b*x*y+c*y*y-2*u*x-2*v*y
        use = (x>=0) & (y>=0) & np.isfinite(cost) & (cost<best)
        best[use], result1[use], result2[use] = cost[use], x[use], y[use]
    if np.any(result1 > 65504) or np.any(result2 > 65504):
        raise OverflowError('diagnostic scales exceed FP16')
    return result1.astype(np.float16).astype(np.float64), result2.astype(np.float16).astype(np.float64)


def fit_pair(weights, condition, *, input_second_moment=None):
    """Fit exactly two diagnostic stages with the frozen C2 budget and C1 p2 guard.

    No probe inputs are accepted. Moment normalization, 512-group chunks, two starts,
    eight updates per start and FP16 scale rounding follow the existing C1 fitter.
    The returned pair cannot be consumed by a production decoder/container writer.
    """
    if condition not in CONDITIONS:
        raise ValueError('unknown diagnostic condition')
    grid, lam = CONDITIONS[condition]
    original = np.asarray(weights)
    if original.ndim != 2 or np.iscomplexobj(original):
        raise ValueError('weights must be a real matrix')
    old = quantize_progressive(original, stage_count=2)
    w = np.asarray(original, dtype=np.float32)
    moment = np.ones(w.shape[1], dtype=np.float64)
    if input_second_moment is not None:
        raw = np.asarray(input_second_moment)
        if raw.shape != (w.shape[1],) or np.iscomplexobj(raw):
            raise ValueError('second moments must match input channels')
        raw = np.asarray(raw, dtype=np.float64)
        if not np.isfinite(raw).all() or np.any(raw < 0):
            raise ValueError('finite nonnegative moments required')
        if raw.max() > 0:
            relative = raw/raw.max()
            moment = relative/relative.mean()+.01
    shape = old.padded_shape
    padded = np.zeros(shape, dtype=np.float32)
    padded[:w.shape[0], :w.shape[1]] = w
    values = _matrix_to_group_blocks(padded, (128,128), 128).reshape(-1,128)
    channel_weights = np.pad(moment, (0,shape[1]-w.shape[1]))
    importance = _matrix_to_group_blocks(np.broadcast_to(channel_weights, shape),
                                         (128,128),128).reshape(-1,128)
    indices = np.stack([_matrix_to_group_blocks(unpack_2bit(s.packed_codes, padded.size).reshape(
        shape), (128,128),128).reshape(-1,128)+2 for s in old.stages]).astype(np.uint8)
    scales = np.stack([s.scales.reshape(-1) for s in old.stages])
    trace = np.zeros((17,2), np.float64)
    for start in range(0,len(values),512):
        part = slice(start,start+512)
        block, d = values[part].astype(np.float64), importance[part]
        bs1, bs2 = scales[:,part].astype(np.float64)
        if grid == 'A':
            best1, best2 = indices[:,part].astype(np.float64)-2
        else:
            best1 = nearest(block, bs1, grid)
            best2 = nearest(block-bs1[:,None]*best1, bs2, grid)
        best_loss, best_e2 = objective(block,d,best1,best2,bs1,bs2,lam)
        trace[0] += [best_loss.sum(), best_e2.sum()]
        span = bs1+bs2
        if np.any(span*.8 > 65504):
            raise OverflowError('diagnostic initial scales exceed FP16')
        initializations = [(bs1.copy(), bs2.copy()),
                           ((span*.8).astype(np.float16).astype(np.float64),
                            (span*.2).astype(np.float16).astype(np.float64))]
        step = 0
        for s1,s2 in initializations:
            for _ in range(8):
                q1,q2 = assign_pair(block,s1,s2,grid,lam)
                loss,e2 = objective(block,d,q1,q2,s1,s2,lam)
                accept = (loss < best_loss) & (e2 <= best_e2)
                best1[accept], best2[accept] = q1[accept], q2[accept]
                bs1[accept], bs2[accept] = s1[accept], s2[accept]
                best_loss[accept], best_e2[accept] = loss[accept], e2[accept]
                step += 1
                trace[step] += [best_loss.sum(), best_e2.sum()]
                s1,s2 = fit_scales(block,d,q1,q2,lam)
        offset = 2 if grid == 'A' else 1.5
        indices[0,part], indices[1,part] = best1+offset, best2+offset
        scales[0,part], scales[1,part] = bs1,bs2
    return DiagnosticPair(condition, old.original_shape, indices, scales, trace)
