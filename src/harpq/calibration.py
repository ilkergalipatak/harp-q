"""Opt-in diagonal-energy joint prefix fitting; not GPTQ and not a format change.

The legacy quantizer is unchanged. Prefixes 1/2 share a small alternating least-squares
objective; stages 3/4 encode the resulting residual using the legacy reference fitter.
"""
from __future__ import annotations

import numpy as np

from .quantization import (
    ProgressiveQuantizedMatrix, ProgressiveStage, quantize_progressive, dequantize_prefix,
    unpack_2bit, pack_2bit, _matrix_to_group_blocks, _group_blocks_to_matrix,
)

BASE_WEIGHT = .05
ITERATIONS = 8


def projection_errors(weights, approximation, inputs) -> dict:
    """Offline diagnostic on teacher inputs; signed bias and full/diagonal error energy."""
    w, q, x = (np.asarray(v, dtype=np.float64) for v in (weights, approximation, inputs))
    if (w.ndim != 2 or q.shape != w.shape or x.ndim != 2 or x.shape[1] != w.shape[1]
            or not w.size or not x.size or not all(np.isfinite(v).all() for v in (w,q,x))):
        raise ValueError('finite matching weights and nonempty teacher inputs required')
    error = q-w
    delta, reference = x@error.T, x@w.T
    reference_energy = float(np.mean(reference**2))
    energy = float(np.mean(delta**2))
    diagonal = float(np.mean(error**2 * np.mean(x**2, axis=0))) * w.shape[1]
    return dict(weight_mse=float(np.mean(error**2)), signed_weight_bias=float(error.mean()),
                positive_weight_mse=float(np.mean(error[w>0]**2)) if np.any(w>0) else 0.,
                negative_weight_mse=float(np.mean(error[w<0]**2)) if np.any(w<0) else 0.,
                output_error_energy=energy, reference_output_energy=reference_energy,
                output_relative_mse=energy/reference_energy if reference_energy>0 else None,
                diagonal_error_energy=diagonal)


def assign_pair(values, scale1, scale2, base_weight):
    """Exact conditional search of 16 int2 pairs; deterministic ties, zero-scale safe.

    Arrays are validated by the quantizer boundary; this helper is also exposed for the
    independent exhaustive-search unit test. Values are (groups, elements).
    """
    best = np.full(values.shape, np.inf)
    first = np.zeros(values.shape, dtype=np.int8)
    second = np.zeros(values.shape, dtype=np.int8)
    for code1 in range(-2, 2):
        error1 = values - scale1[:, None] * code1
        normalized = np.divide(error1, scale2[:, None], out=np.zeros_like(error1),
                               where=scale2[:, None] > 0)
        code2 = np.clip(np.rint(normalized), -2, 1).astype(np.int8)
        error2 = error1 - scale2[:, None] * code2
        cost = base_weight * error1**2 + error2**2
        better = cost < best
        best[better] = cost[better]
        first[better] = code1
        second[better] = code2[better]
    return first, second


def _errors(w, d, q1, q2, s1, s2):
    e1 = w - q1 * s1[:, None]
    e2 = e1 - q2 * s2[:, None]
    loss2 = np.sum(d * e2**2, axis=1)
    return BASE_WEIGHT * np.sum(d * e1**2, axis=1) + loss2, loss2


def _fit_scales(w, d, q1, q2):
    a = (1 + BASE_WEIGHT) * np.sum(d * q1.astype(np.float64)**2, axis=1)
    b = np.sum(d * q1 * q2, axis=1)
    c = np.sum(d * q2.astype(np.float64)**2, axis=1)
    u = (1 + BASE_WEIGHT) * np.sum(d * w * q1, axis=1)
    v = np.sum(d * w * q2, axis=1)
    det = a*c - b*b
    valid = det > np.finfo(np.float64).eps * np.maximum(a*c, 1e-300)
    s1 = np.divide(c*u-b*v, det, out=np.zeros_like(u), where=valid)
    s2 = np.divide(a*v-b*u, det, out=np.zeros_like(v), where=valid)
    candidates = [(np.zeros_like(u), np.zeros_like(v)),
        (np.maximum(np.divide(u,a,out=np.zeros_like(u),where=a>0),0), np.zeros_like(v)),
        (np.zeros_like(u), np.maximum(np.divide(v,c,out=np.zeros_like(v),where=c>0),0)),
        (s1, s2)]
    best = np.full(len(w), np.inf)
    result1, result2 = np.zeros_like(u), np.zeros_like(v)
    for x,y in candidates:
        cost = a*x*x + 2*b*x*y + c*y*y - 2*u*x - 2*v*y
        use = (x >= 0) & (y >= 0) & np.isfinite(cost) & (cost < best)
        best[use], result1[use], result2[use] = cost[use], x[use], y[use]
    if np.any(result1 > 65504) or np.any(result2 > 65504):
        raise OverflowError('calibrated scales exceed FP16')
    return result1.astype(np.float16).astype(np.float64), result2.astype(np.float16).astype(np.float64)


def quantize_calibrated(weights, *, input_second_moment=None) -> ProgressiveQuantizedMatrix:
    """Return four format-compatible stages fitted with a protected first-two-stage objective.

    `input_second_moment` is a finite nonnegative vector, one value per input channel.
    None uses uniform weights (joint-fit ablation). A zero vector also uses uniform
    weights. Otherwise use m2/mean(m2)+0.01. No activation or scale sidecar is needed
    at inference. This diagonal proxy ignores cross-channel covariance.
    """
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
            raise ValueError('second moments must be finite and nonnegative')
        # Normalize through the maximum so summing very large finite moments cannot overflow.
        if raw.max() > 0:
            relative = raw / raw.max()
            moment = relative / relative.mean() + .01
    shape = old.padded_shape
    padded = np.zeros(shape, dtype=np.float32)
    padded[:w.shape[0], :w.shape[1]] = w
    grouped = _matrix_to_group_blocks(padded, (128,128), 128)
    group_shape = grouped.shape
    values = grouped.reshape(-1,128)
    channel_weights = np.pad(moment, (0,shape[1]-w.shape[1]))
    importance = _matrix_to_group_blocks(np.broadcast_to(channel_weights, shape),
                                         (128,128),128).reshape(-1,128)
    codes = [_matrix_to_group_blocks(unpack_2bit(s.packed_codes, padded.size).reshape(shape),
                                     (128,128),128).reshape(-1,128).copy() for s in old.stages]
    scales = [s.scales.reshape(-1).astype(np.float64) for s in old.stages]
    for start in range(0,len(values),512):
        part = slice(start,start+512)
        block, d = values[part].astype(np.float64), importance[part]
        best1, best2 = codes[0][part].copy(), codes[1][part].copy()
        bs1, bs2 = scales[0][part].copy(), scales[1][part].copy()
        best_loss, best_e2 = _errors(block,d,best1,best2,bs1,bs2)
        span = bs1 + bs2
        initializations = [(bs1.copy(), bs2.copy()),
                           ((span*.8).astype(np.float16).astype(np.float64),
                            (span*.2).astype(np.float16).astype(np.float64))]
        for s1,s2 in initializations:
            for _ in range(ITERATIONS):
                q1,q2 = assign_pair(block,s1,s2,BASE_WEIGHT)
                loss,e2 = _errors(block,d,q1,q2,s1,s2)
                accept = (loss < best_loss) & (e2 <= best_e2)
                best1[accept], best2[accept] = q1[accept], q2[accept]
                bs1[accept], bs2[accept] = s1[accept], s2[accept]
                best_loss[accept], best_e2[accept] = loss[accept], e2[accept]
                s1,s2 = _fit_scales(block,d,q1,q2)
        codes[0][part], codes[1][part] = best1,best2
        scales[0][part], scales[1][part] = bs1,bs2
    stages = tuple(ProgressiveStage(pack_2bit(_group_blocks_to_matrix(q.reshape(group_shape),
                    shape,(128,128))), s.astype(np.float16).reshape(group_shape[:-1]))
                   for q,s in zip(codes,scales))
    pair = ProgressiveQuantizedMatrix(old.original_shape,shape,(128,128),128,stages)
    tail = quantize_progressive(w-dequantize_prefix(pair), stage_count=2)
    return ProgressiveQuantizedMatrix(old.original_shape,shape,(128,128),128,stages+tail.stages)
