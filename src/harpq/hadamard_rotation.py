"""Opt-in 128-point Randomized Walsh-Hadamard Transform (RHT-128) for HARP-Q 128x128 tiles.

Applies an exact orthogonal block transform Q = (1/sqrt(128)) * H_128 @ diag(signs) along the
input-feature axis (matching HARP-Q's 128-element tile width) with zero additional stored
weight bytes beyond a 64-bit deterministic seed. Since Q^T Q = I, exact linear algebra gives:

    x @ W.T == (x @ Q.T) @ (W @ Q.T).T

Existing HARP-Q progressive 2+2+2+2 codecs, pack files, and native kernels consume W @ Q.T
unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .calibration import quantize_calibrated
from .quantization import (
    DEFAULT_GROUP_SIZE,
    DEFAULT_STAGE_COUNT,
    DEFAULT_TILE_SHAPE,
    ProgressiveQuantizedMatrix,
    dequantize_prefix,
    progressive_matmul,
    quantize_progressive,
)

BLOCK_SIZE = 128
INV_SQRT_128 = np.float64(1.0 / np.sqrt(128.0))
DEFAULT_RHT_SEED = 20261207


def rht128_signs(padded_in_features: int, seed: int = DEFAULT_RHT_SEED) -> NDArray[np.float64]:
    """Deterministic +/-1 Rademacher sign vector of length *padded_in_features*."""
    if isinstance(padded_in_features, bool) or not isinstance(padded_in_features, (int, np.integer)):
        raise TypeError("padded_in_features must be an integer")
    n = int(padded_in_features)
    if n <= 0 or n % BLOCK_SIZE != 0:
        raise ValueError("padded_in_features must be a positive multiple of 128")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")
    rng = np.random.default_rng(int(seed) & ((1 << 64) - 1))
    bits = rng.integers(0, 2, size=n, dtype=np.int8)
    return (2 * bits - 1).astype(np.float64)


def fwht128(values: ArrayLike) -> NDArray[np.float64]:
    """Exact normalized 128-point Walsh-Hadamard transform along the last axis.

    Input last dimension must be a positive multiple of 128. Computes the orthonormal
    self-inverse transform H_128 / sqrt(128) on each contiguous 128-element block.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] == 0 or arr.shape[-1] % BLOCK_SIZE != 0:
        raise ValueError("last axis must be a positive multiple of 128")
    if not np.isfinite(arr).all():
        raise ValueError("input must be finite")
    orig_shape = arr.shape
    x = arr.reshape(-1, BLOCK_SIZE).copy()
    step = 1
    while step < BLOCK_SIZE:
        x = x.reshape(-1, BLOCK_SIZE // (2 * step), 2, step)
        a = x[:, :, 0, :].copy()
        b = x[:, :, 1, :]
        x[:, :, 0, :] = a + b
        x[:, :, 1, :] = a - b
        step *= 2
    x = x.reshape(orig_shape) * INV_SQRT_128
    return x


def rht128_forward(values: ArrayLike, seed: int = DEFAULT_RHT_SEED) -> NDArray[np.float64]:
    """Apply y = (values * signs) @ (H_128 / sqrt(128)) along the last axis.

    Zero-pads trailing columns up to a multiple of 128 when needed.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] == 0:
        raise ValueError("values must have a positive last dimension")
    if not np.isfinite(arr).all():
        raise ValueError("values must be finite")
    in_dim = arr.shape[-1]
    padded_dim = ceil(in_dim / BLOCK_SIZE) * BLOCK_SIZE
    if padded_dim != in_dim:
        pad_widths = [(0, 0)] * (arr.ndim - 1) + [(0, padded_dim - in_dim)]
        arr = np.pad(arr, pad_widths, mode="constant")
    signs = rht128_signs(padded_dim, seed)
    return fwht128(arr * signs)


def rht128_inverse(values: ArrayLike, original_in_features: int, seed: int = DEFAULT_RHT_SEED) -> NDArray[np.float64]:
    """Exact inverse of :func:`rht128_forward` cropped back to *original_in_features*."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] == 0 or arr.shape[-1] % BLOCK_SIZE != 0:
        raise ValueError("rotated values must have last dimension divisible by 128")
    if not 1 <= original_in_features <= arr.shape[-1]:
        raise ValueError("invalid original_in_features")
    signs = rht128_signs(arr.shape[-1], seed)
    restored = fwht128(arr) * signs
    return restored[..., :original_in_features]


@dataclass(frozen=True)
class RotatedProgressiveMatrix:
    """ProgressiveQuantizedMatrix stored in RHT-128 rotated input coordinates."""

    quantized: ProgressiveQuantizedMatrix
    original_in_features: int
    seed: int = DEFAULT_RHT_SEED

    def __post_init__(self) -> None:
        if not isinstance(self.quantized, ProgressiveQuantizedMatrix):
            raise TypeError("quantized must be a ProgressiveQuantizedMatrix")
        if self.quantized.tile_shape[1] != BLOCK_SIZE:
            raise ValueError("RHT-128 requires tile width 128")
        padded_in = self.quantized.padded_shape[1]
        if not 1 <= self.original_in_features <= padded_in:
            raise ValueError("original_in_features out of bounds")
        if self.quantized.original_shape[1] != padded_in:
            raise ValueError("rotated quantized matrix must retain full padded block width")

    @property
    def payload_bytes(self) -> int:
        return self.quantized.payload_bytes

    def dequantize(self, prefix: int | None = None) -> NDArray[np.float32]:
        """Dequantize and inverse-rotate back to original weight coordinates."""
        w_rot = dequantize_prefix(self.quantized, prefix=prefix)
        return rht128_inverse(w_rot, self.original_in_features, self.seed).astype(np.float32)

    def matmul(
        self,
        inputs: ArrayLike,
        prefix: int | None = None,
        bias: ArrayLike | None = None,
    ) -> NDArray[np.float32]:
        x = np.asarray(inputs, dtype=np.float32)
        if x.ndim not in (1, 2) or x.shape[-1] != self.original_in_features:
            raise ValueError("inputs last dimension must match original_in_features")
        x_rot = rht128_forward(x, self.seed).astype(np.float32)
        return progressive_matmul(x_rot, self.quantized, prefix=prefix, bias=bias)


def quantize_rotated_progressive(
    weights: ArrayLike,
    *,
    seed: int = DEFAULT_RHT_SEED,
    calibrated: bool = False,
    rotated_input_second_moment: ArrayLike | None = None,
    stage_count: int = DEFAULT_STAGE_COUNT,
) -> RotatedProgressiveMatrix:
    """Rotate weights along the input axis with RHT-128, then apply standard HARP-Q quantization."""
    w = np.asarray(weights, dtype=np.float32)
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0 or not np.isfinite(w).all():
        raise ValueError("weights must be a finite nonempty 2D matrix")
    w_rot = rht128_forward(w, seed).astype(np.float32)
    if calibrated:
        if stage_count != DEFAULT_STAGE_COUNT:
            raise ValueError("calibrated quantization produces all four progressive stages")
        q = quantize_calibrated(w_rot, input_second_moment=rotated_input_second_moment)
    else:
        q = quantize_progressive(
            w_rot,
            tile_shape=DEFAULT_TILE_SHAPE,
            group_size=DEFAULT_GROUP_SIZE,
            stage_count=stage_count,
        )
    return RotatedProgressiveMatrix(q, original_in_features=int(w.shape[1]), seed=int(seed))
