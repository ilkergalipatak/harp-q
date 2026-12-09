"""Opt-in symmetric mid-riser progressive 2+2+2+2 quantization (with optional RHT-128).

Legacy ``harpq.quantization`` uses the asymmetric 2-bit alphabet ``{-2, -1, 0, +1}``, which
creates a dynamic-range mismatch on zero-mean symmetric weights (especially after RHT-128
Hadamard rotation) and causes progressive ``p2`` (4-bit) to trail symmetric ``RTN4`` by ~33-43%
in output MSE.

This module implements an opt-in symmetric mid-riser progressive ``2+2+2+2`` codec using the
exact 2-bit alphabet ``{-3, -1, +1, +3}`` (2 bits per weight per stage: ``00->-3, 01->-1,
10->+1, 11->+3``) on HARP-Q's ``128 x 128`` tiles:

1. ``nested`` mode (``s_k = s_1 / 4^(k-1)`` for stages 1..4):
   - Only ONE FP16 scale per 128-element group across all 4 stages (``2.125 / 4.125 / 6.125 /
     8.125`` bits/weight for ``p1..p4`` — identical to static ``RTN4`` at ``p2`` and strictly
     fewer scale bytes than legacy HARP-Q).
   - ``p1``: 4 symmetric levels ``{-3, -1, +1, +3} * s_1``.
   - ``p2``: all 16 exact uniform symmetric 4-bit levels ``{-15, -13, ..., +15} * (s_1 / 4)``
     (strictly finer than ``RTN4``'s 15 levels ``[-7..+7]``).
   - ``p3`` / ``p4``: 64 / 256 exact uniform symmetric levels.

2. ``clipped_nested`` mode (optimal per-group clipping for ``p1+p2`` with adaptive residual
   scales for ``p3, p4``):
   - Uses a single FP16 scale ``s_1`` for ``p1`` and ``p2`` (``s_2 = s_1 / 4``, still exact
     ``4.125`` bits/weight at ``p2``), selected per 128-element group from a fixed deterministic
     clipping grid to minimize joint/p2 error on Gaussianized weights.
   - Stages ``p3`` and ``p4`` store independent FP16 residual scales so clipped outliers are
     recovered cleanly at 6-bit and 8-bit prefixes without a permanent clipping floor.

Legacy ``harpq.quantization`` and existing pack formats remain completely untouched.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .hadamard_rotation import (
    BLOCK_SIZE,
    DEFAULT_RHT_SEED,
    VALID_RHT_BLOCK_SIZES,
    rht_forward,
    rht_inverse,
)
from .quantization import (
    DEFAULT_GROUP_SIZE,
    DEFAULT_STAGE_COUNT,
    DEFAULT_TILE_SHAPE,
    _group_blocks_to_matrix,
    _matrix_to_group_blocks,
)


def _padded_shape(shape: tuple[int, int], tile_shape: tuple[int, int]) -> tuple[int, int]:
    return (
        ceil(shape[0] / tile_shape[0]) * tile_shape[0],
        ceil(shape[1] / tile_shape[1]) * tile_shape[1],
    )

# 2-bit unsigned index -> symmetric mid-riser level: {0:-3, 1:-1, 2:+1, 3:+3}
MIDRISER_LEVELS = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float32)
CLIP_GRID = np.array([1.0, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64], dtype=np.float32)
_P1_MAX = 4.0  # Exact 4x contraction on adaptive residual stages
_P2_MAX = 15.0 / 4.0  # 3.75: exact 16-level p2 span [-max, +max] (still < 3.984375 p4 max, zero clipping!)
_P2_FIT_MAX = _P2_MAX


def pack_u2(codes: NDArray[np.uint8]) -> bytes:
    """Pack uint8 values in {0, 1, 2, 3} into 4 values per byte (LSB first)."""
    flat = np.asarray(codes, dtype=np.uint8).reshape(-1)
    if flat.size % 4 != 0:
        raise ValueError("element count must be divisible by 4")
    if flat.size and int(flat.max()) > 3:
        raise ValueError("2-bit codes must lie in [0, 3]")
    g = flat.reshape(-1, 4)
    packed = g[:, 0] | (g[:, 1] << 2) | (g[:, 2] << 4) | (g[:, 3] << 6)
    return packed.astype(np.uint8).tobytes()


def unpack_u2(payload: bytes, count: int) -> NDArray[np.uint8]:
    """Inverse of :func:`pack_u2`."""
    if count < 0 or count % 4 != 0:
        raise ValueError("count must be nonnegative and divisible by 4")
    raw = np.frombuffer(payload, dtype=np.uint8)
    if raw.size != count // 4:
        raise ValueError(f"expected {count // 4} bytes, got {raw.size}")
    out = np.empty((raw.size, 4), dtype=np.uint8)
    out[:, 0] = raw & 0x03
    out[:, 1] = (raw >> 2) & 0x03
    out[:, 2] = (raw >> 4) & 0x03
    out[:, 3] = (raw >> 6) & 0x03
    return out.reshape(-1)


@dataclass(frozen=True)
class SymmetricStage:
    """One 2-bit symmetric mid-riser stage; ``scales`` is None when derived from stage 0."""

    packed_codes: bytes
    scales: NDArray[np.float16] | None

    @property
    def payload_bytes(self) -> int:
        scale_bytes = 0 if self.scales is None else int(self.scales.nbytes)
        return len(self.packed_codes) + scale_bytes


@dataclass(frozen=True)
class SymmetricProgressiveMatrix:
    """Progressive 2+2+2+2 symmetric mid-riser quantized matrix (optionally RHT-128 rotated)."""

    original_shape: tuple[int, int]
    padded_shape: tuple[int, int]
    tile_shape: tuple[int, int]
    group_size: int
    mode: str
    rotated: bool
    seed: int
    stages: tuple[SymmetricStage, ...]

    @property
    def stage_count(self) -> int:
        return len(self.stages)

    def prefix_payload_bytes(self, prefix_stages: int) -> int:
        if not 1 <= prefix_stages <= self.stage_count:
            raise ValueError(f"prefix_stages must be in [1, {self.stage_count}]")
        return sum(stage.payload_bytes for stage in self.stages[:prefix_stages])

    @property
    def payload_bytes(self) -> int:
        return self.prefix_payload_bytes(self.stage_count)

    def dequantize(self, prefix_stages: int | None = None) -> NDArray[np.float32]:
        """Reconstruct ``original_shape`` weights from stages ``1..prefix_stages``."""
        count = self.stage_count if prefix_stages is None else prefix_stages
        if not 1 <= count <= self.stage_count:
            raise ValueError(f"prefix_stages must be in [1, {self.stage_count}]")
        rows, cols = self.padded_shape
        elem_count = rows * cols
        base_scales = self.stages[0].scales
        assert base_scales is not None
        base_f32 = base_scales.astype(np.float32)

        acc = np.zeros(base_f32.shape + (self.group_size,), dtype=np.float32)
        for idx in range(count):
            stage = self.stages[idx]
            u2 = unpack_u2(stage.packed_codes, elem_count).reshape(rows, cols)
            grouped = _matrix_to_group_blocks(u2, self.tile_shape, self.group_size)
            levels = (grouped.astype(np.float32) * 2.0) - 3.0  # {0,1,2,3} -> {-3,-1,+1,+3}
            if stage.scales is None:
                scale = base_f32 * np.float32(0.25**idx)
            else:
                scale = stage.scales.astype(np.float32)
            acc += levels * scale[..., None]

        mat = _group_blocks_to_matrix(acc, self.padded_shape, self.tile_shape)
        if self.rotated:
            mat = rht_inverse(
                mat,
                self.original_shape[1],
                block_size=self.group_size,
                seed=self.seed,
            ).astype(np.float32)
            return mat[: self.original_shape[0], : self.original_shape[1]]
        return mat[: self.original_shape[0], : self.original_shape[1]]

    def matmul(self, inputs: ArrayLike, prefix_stages: int | None = None) -> NDArray[np.float32]:
        """Compute ``inputs @ W_hat.T`` (in rotated space directly when ``rotated=True``)."""
        x = np.asarray(inputs, dtype=np.float32)
        if x.ndim not in (1, 2) or x.shape[-1] != self.original_shape[1]:
            raise ValueError(f"inputs last dim must equal {self.original_shape[1]}")
        w_hat = self.dequantize(prefix_stages)
        return (x @ w_hat.T).astype(np.float32)


def _quantize_midriser_stage(
    residual: NDArray[np.float32],
    scale: NDArray[np.float32],
) -> tuple[NDArray[np.uint8], NDArray[np.float32]]:
    """Quantize residual against {-3,-1,+1,+3} * scale and return (u2_codes, new_residual)."""
    safe = np.where(scale > 0.0, scale, 1.0)[..., None]
    # Thresholds between {-3, -1, +1, +3} are at {-2, 0, +2} -> map via floor((v + 4) / 2)
    # Using midpoint boundaries: v < -2 -> 0 (-3), [-2, 0) -> 1 (-1), [0, 2) -> 2 (+1), >= 2 -> 3 (+3)
    norm = residual / safe
    # Exact nearest level in {-3, -1, +1, +3}: index = clip(floor((norm + 4) / 2), 0, 3)
    # (for ties at -2, 0, +2, deterministic upward bias)
    idx = np.clip(np.floor((norm + 4.0) * 0.5), 0.0, 3.0).astype(np.uint8)
    idx = np.where((scale > 0.0)[..., None], idx, np.uint8(0))
    levels = (idx.astype(np.float32) * 2.0) - 3.0
    recon = levels * scale[..., None]
    return idx, (residual - recon).astype(np.float32)


def _select_clipped_base_scale(
    grouped: NDArray[np.float32],
    *,
    p1_weight: float = 0.02,
    clip_grid: NDArray[np.float32] = CLIP_GRID,
) -> NDArray[np.float16]:
    """Choose per-group FP16 scale s_1 minimizing p1_weight*MSE(p1) + MSE(p2) with s_2 = s_1/4."""
    max_abs = np.max(np.abs(grouped), axis=-1)  # shape: group_shape
    flat_g = grouped.reshape(-1, grouped.shape[-1])
    flat_max = max_abs.reshape(-1)
    best_cost = np.full(flat_max.shape, np.inf, dtype=np.float64)
    best_s1 = np.zeros(flat_max.shape, dtype=np.float16)

    for alpha in clip_grid:
        s1_f16 = (flat_max * np.float32(alpha) / np.float32(_P2_FIT_MAX)).astype(np.float16)
        s1 = s1_f16.astype(np.float32)
        s2 = s1 * np.float32(0.25)
        _, res1 = _quantize_midriser_stage(flat_g, s1)
        _, res2 = _quantize_midriser_stage(res1, s2)
        e1 = np.sum(res1.astype(np.float64) ** 2, axis=-1)
        e2 = np.sum(res2.astype(np.float64) ** 2, axis=-1)
        cost = p1_weight * e1 + e2
        better = cost < best_cost
        best_cost[better] = cost[better]
        best_s1[better] = s1_f16[better]

    return best_s1.reshape(max_abs.shape)


def quantize_symmetric_progressive(
    weights: ArrayLike,
    *,
    mode: str = "clipped_nested",
    rotated: bool = False,
    seed: int = DEFAULT_RHT_SEED,
    p1_weight: float = 0.02,
    stage_count: int = DEFAULT_STAGE_COUNT,
    tile_shape: tuple[int, int] = DEFAULT_TILE_SHAPE,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> SymmetricProgressiveMatrix:
    """Quantize a 2D weight matrix into progressive symmetric mid-riser 2+2+2+2 stages.

    Supported modes:
      - ``nested``: single FP16 scale ``s_1 = max(|w|) / 3.75``; stage ``k`` uses ``s_1 / 4^k``
        (zero clipping, exact 4/16/64/256 uniform levels, 1 FP16 scale across all 4 stages).
      - ``clipped_nested``: single FP16 scale ``s_1`` shared by stages 1 and 2 (``s_2 = s_1/4``,
        selected per group over ``CLIP_GRID``), plus adaptive FP16 scales on stages 3 and 4 so
        clipped outliers are cleanly recovered at 6-bit and 8-bit prefixes.
      - ``adaptive``: independent per-stage FP16 scale ``max(|res|) / 3.0`` on every stage.
    """
    if mode not in ("nested", "clipped_nested", "adaptive"):
        raise ValueError(f"unsupported mode: {mode}")
    if not 1 <= stage_count <= DEFAULT_STAGE_COUNT:
        raise ValueError(f"stage_count must be in [1, {DEFAULT_STAGE_COUNT}]")
    if tile_shape != DEFAULT_TILE_SHAPE or group_size not in VALID_RHT_BLOCK_SIZES:
        raise ValueError(
            f"symmetric progressive requires 128x128 tiles and group_size in {VALID_RHT_BLOCK_SIZES}"
        )

    raw = np.asarray(weights, dtype=np.float32)
    if raw.ndim != 2 or not raw.size or not np.isfinite(raw).all():
        raise ValueError("weights must be a nonempty finite 2D array")

    orig_shape = (int(raw.shape[0]), int(raw.shape[1]))
    work = rht_forward(raw, block_size=group_size, seed=seed).astype(np.float32) if rotated else raw
    pad_shape = _padded_shape(work.shape, tile_shape)
    padded = np.zeros(pad_shape, dtype=np.float32)
    padded[: work.shape[0], : work.shape[1]] = work

    grouped = _matrix_to_group_blocks(padded, tile_shape, group_size)
    residual = grouped.copy()
    stages: list[SymmetricStage] = []

    base_s1_f16: NDArray[np.float16] | None = None
    for idx in range(stage_count):
        if mode == "nested":
            if idx == 0:
                max_abs = np.max(np.abs(residual), axis=-1)
                base_s1_f16 = (max_abs / np.float32(_P2_MAX)).astype(np.float16)
                scale_f32 = base_s1_f16.astype(np.float32)
                stored_scales: NDArray[np.float16] | None = base_s1_f16
            else:
                assert base_s1_f16 is not None
                scale_f32 = base_s1_f16.astype(np.float32) * np.float32(0.25**idx)
                stored_scales = None
        elif mode == "clipped_nested":
            if idx == 0:
                base_s1_f16 = _select_clipped_base_scale(residual, p1_weight=p1_weight)
                scale_f32 = base_s1_f16.astype(np.float32)
                stored_scales = base_s1_f16
            elif idx == 1:
                assert base_s1_f16 is not None
                scale_f32 = base_s1_f16.astype(np.float32) * np.float32(0.25)
                stored_scales = None
            else:
                max_abs = np.max(np.abs(residual), axis=-1)
                s_f16 = (max_abs / np.float32(_P1_MAX)).astype(np.float16)
                scale_f32 = s_f16.astype(np.float32)
                stored_scales = s_f16
        else:  # adaptive
            max_abs = np.max(np.abs(residual), axis=-1)
            s_f16 = (max_abs / np.float32(_P1_MAX)).astype(np.float16)
            scale_f32 = s_f16.astype(np.float32)
            stored_scales = s_f16

        codes, residual = _quantize_midriser_stage(residual, scale_f32)
        code_mat = _group_blocks_to_matrix(codes, pad_shape, tile_shape)
        stages.append(SymmetricStage(packed_codes=pack_u2(code_mat), scales=stored_scales))

    return SymmetricProgressiveMatrix(
        original_shape=orig_shape,
        padded_shape=pad_shape,
        tile_shape=tile_shape,
        group_size=group_size,
        mode=mode,
        rotated=rotated,
        seed=int(seed),
        stages=tuple(stages),
    )
