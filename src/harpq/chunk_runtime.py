"""Independent synchronous CPU oracle for matrix-wide chunk stage transactions.

Only local chunk weights are dequantized. This is not the CUDA runtime and its
allocations/timings are not evidence for GPU throughput or total-model memory.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .chunk_codec import ChunkCodecError, ChunkLayout, checked_int, decode_chunk
from .quantization import ProgressiveQuantizedMatrix, dequantize_stage


class ChunkReadError(OSError):
    """Expected packet read/integrity failure; optional stages may roll back."""


class ChunkStop(str, Enum):
    TARGET = 'target_prefix'
    UNAVAILABLE = 'unavailable_residual'
    INVALID = 'invalid_residual'


@dataclass(frozen=True)
class ChunkResult:
    output: NDArray[np.float32]
    effective_prefix: int
    stop: ChunkStop
    read_attempts: int
    logical_bytes_read: int
    committed_logical_bytes: int
    computed_chunks: int
    discarded_chunks: int


def _vector(value: ArrayLike, count: int, name: str) -> NDArray[np.float32]:
    array = np.asarray(value)
    if array.shape != (count,) or not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise ValueError(f'invalid {name} shape/type')
    with np.errstate(over='ignore', invalid='ignore'):
        array = np.asarray(array, dtype=np.float32)
    if not np.all(np.isfinite(array)):
        raise ValueError(f'{name} must contain finite FP32 values')
    return array


def run_chunked_reference(
    layout: ChunkLayout, inputs: ArrayLike, prefix: int, *,
    read_chunk: Callable[[int, int], bytes],
    available: Callable[[int, int], bool] | None = None,
    bias: ArrayLike | None = None,
) -> ChunkResult:
    """Execute one matrix using (stage, chunk) callbacks and atomic stage commit.

    Availability is preflight metadata, not a read. read_chunk must check storage
    integrity and raise ChunkReadError for expected I/O/CRC failures. Geometry or
    unexpected source errors must propagate, not masquerade as optional misses.
    Bytes count returned logical payloads (even codec-invalid ones), not physical
    SSD reads or bytes read before a callback raises. The source owns those stats.
    """
    prefix = checked_int(prefix, 'prefix', 1, layout.stage_count)
    x = _vector(inputs, layout.original_shape[1], 'input')
    committed = (np.zeros(layout.original_shape[0], dtype=np.float32) if bias is None
                 else _vector(bias, layout.original_shape[0], 'bias').copy())
    reads = logical = applied = computed = effective = discarded = 0
    stop = ChunkStop.TARGET
    for stage in range(prefix):
        if available is not None and not all(available(stage, c.index) for c in layout.chunks()):
            if stage == 0:
                raise ChunkReadError('required base coverage unavailable')
            stop = ChunkStop.UNAVAILABLE
            break
        candidate = committed.copy()
        stage_logical = stage_computed = 0
        for chunk in layout.chunks():
            reads += 1
            try:
                payload = read_chunk(stage, chunk.index)
                if isinstance(payload, bytes):
                    logical += len(payload)
                decoded = decode_chunk(layout, chunk.index, stage, payload)
            except (ChunkReadError, ChunkCodecError):
                if stage == 0:
                    raise
                stop = ChunkStop.INVALID
                break
            local = ProgressiveQuantizedMatrix(
                (chunk.valid_rows, chunk.valid_columns), (128, chunk.tile_count * 128),
                (128, 128), layout.group_size, (decoded,))
            row, col = chunk.tile_row * 128, chunk.tile_column * 128
            # Candidate and committed storage must not alias: later chunks can fail.
            with np.errstate(over='raise', invalid='raise'):
                candidate[row:row + chunk.valid_rows] += (
                    dequantize_stage(local, 0) @ x[col:col + chunk.valid_columns])
            stage_logical += len(payload)
            stage_computed += 1
            computed += 1
        if stop == ChunkStop.INVALID:
            discarded = stage_computed
            break
        committed = candidate
        applied += stage_logical
        effective += 1
    return ChunkResult(committed, effective, stop, reads, logical, applied, computed, discarded)
