"""Lossless offline tile-row chunks; no container I/O or runtime memory claim."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Mapping

import numpy as np

from .matrix_codec import MatrixCodecError, decode_stage_payload, encode_stage_payload
from .quantization import ProgressiveQuantizedMatrix, ProgressiveStage

MAX_INTEGER = 2**63 - 1
DEFAULT_PACKET_BYTES = 256 * 1024


class ChunkCodecError(MatrixCodecError):
    """Invalid geometry, local payload, or incomplete reconstruction coverage."""


def checked_int(value: object, label: str, minimum: int = 0, maximum: int = MAX_INTEGER) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ChunkCodecError(f"{label} must be an integer")
    value = int(value)
    if not minimum <= value <= maximum:
        raise ChunkCodecError(f"{label} outside supported range")
    return value


@dataclass(frozen=True)
class Chunk:
    index: int
    tile_row: int
    tile_column: int
    tile_count: int
    valid_rows: int
    valid_columns: int
    group_size: int

    @property
    def scale_shape(self) -> tuple[int, int, int, int]:
        return (1, self.tile_count, 128, 128 // self.group_size)

    @property
    def code_bytes(self) -> int:
        return 4096 * self.tile_count

    @property
    def logical_bytes(self) -> int:
        return 20 + self.code_bytes + 2 * self.tile_count * 128 * (128 // self.group_size)

    @property
    def physical_bytes(self) -> int:
        return (self.logical_bytes + 4095) // 4096 * 4096


@dataclass(frozen=True)
class ChunkLayout:
    """Validated O(1) catalog geometry; descriptors are generated lazily."""

    original_shape: tuple[int, int]
    group_size: int
    stage_count: int
    chunk_tile_columns: int

    def __post_init__(self) -> None:
        if not isinstance(self.original_shape, (tuple, list)) or len(self.original_shape) != 2:
            raise ChunkCodecError("original_shape must have two dimensions")
        shape = tuple(checked_int(n, "dimension", 1) for n in self.original_shape)
        group = checked_int(self.group_size, "group size", 1, 128)
        if 128 % group:
            raise ChunkCodecError("group size must divide 128")
        stages = checked_int(self.stage_count, "stage count", 1, 4)
        columns = checked_int(self.chunk_tile_columns, "chunk tile columns", 1)
        padded = tuple((n + 127) // 128 * 128 for n in shape)
        if padded[0] * padded[1] > MAX_INTEGER or columns > padded[1] // 128:
            raise ChunkCodecError("geometry exceeds supported range")
        if max(columns * 4096, columns * 128 * (128 // group)) > 2**32 - 1:
            raise ChunkCodecError("chunk payload exceeds codec count range")
        object.__setattr__(self, "original_shape", shape)
        object.__setattr__(self, "group_size", group)
        object.__setattr__(self, "stage_count", stages)
        object.__setattr__(self, "chunk_tile_columns", columns)

    @property
    def padded_shape(self) -> tuple[int, int]:
        return tuple((n + 127) // 128 * 128 for n in self.original_shape)

    @property
    def chunks_per_row(self) -> int:
        return (self.padded_shape[1] // 128 + self.chunk_tile_columns - 1) // self.chunk_tile_columns

    @property
    def chunk_count(self) -> int:
        return self.padded_shape[0] // 128 * self.chunks_per_row

    def chunk(self, index: int) -> Chunk:
        index = checked_int(index, "chunk index", maximum=self.chunk_count - 1)
        row, position = divmod(index, self.chunks_per_row)
        column = position * self.chunk_tile_columns
        count = min(self.chunk_tile_columns, self.padded_shape[1] // 128 - column)
        return Chunk(index, row, column, count, min(128, self.original_shape[0] - row * 128),
                     min(count * 128, self.original_shape[1] - column * 128), self.group_size)

    def chunks(self) -> Iterator[Chunk]:
        return (self.chunk(index) for index in range(self.chunk_count))


def plan_chunks(original_shape: tuple[int, int], *, group_size: int = 128,
                stage_count: int = 4, max_packet_bytes: int = DEFAULT_PACKET_BYTES) -> ChunkLayout:
    """Choose maximal adjacent tile columns under an aligned physical packet cap."""
    layout = ChunkLayout(original_shape, group_size, stage_count, 1)
    cap = checked_int(max_packet_bytes, "packet capacity", 1)
    if cap % 4096:
        raise ChunkCodecError("packet capacity must be 4096-byte aligned")
    count = min(layout.padded_shape[1] // 128, (cap - 20) // (layout.chunk(0).logical_bytes - 20))
    if count < 1:
        raise ChunkCodecError("packet capacity cannot hold one tile")
    return ChunkLayout(layout.original_shape, layout.group_size, layout.stage_count, count)


def extract_chunk(matrix: ProgressiveQuantizedMatrix, layout: ChunkLayout,
                  chunk_index: int, stage_index: int) -> bytes:
    """Copy packed byte subrows and FP16 bits, never unpack or refit the full stage."""
    chunk = layout.chunk(chunk_index)
    stage_index = checked_int(stage_index, "stage index", maximum=layout.stage_count - 1)
    if not isinstance(matrix, ProgressiveQuantizedMatrix) or (
        matrix.original_shape != layout.original_shape or matrix.padded_shape != layout.padded_shape
        or matrix.tile_shape != (128, 128) or matrix.group_size != layout.group_size
        or matrix.stage_count != layout.stage_count
    ):
        raise ChunkCodecError("matrix disagrees with chunk layout")
    stage = matrix.stages[stage_index]
    row, col, count = chunk.tile_row, chunk.tile_column, chunk.tile_count
    # 128-column boundaries are byte-aligned in the original row-major code stream.
    packed_rows = stage.packed_codes.reshape(layout.padded_shape[0], layout.padded_shape[1] // 4)
    codes = packed_rows[row * 128:(row + 1) * 128, col * 32:(col + count) * 32].copy().ravel()
    scales = stage.scales[row:row + 1, col:col + count].copy()
    return encode_stage_payload(ProgressiveStage(codes, scales), stage_index)


def decode_chunk(layout: ChunkLayout, chunk_index: int, stage_index: int,
                 payload: bytes) -> ProgressiveStage:
    """Validate a single local stage payload; dependency admission belongs to runtime."""
    chunk = layout.chunk(chunk_index)
    stage_index = checked_int(stage_index, "stage index", maximum=layout.stage_count - 1)
    if not isinstance(payload, bytes) or len(payload) != chunk.logical_bytes:
        raise ChunkCodecError("chunk payload length/type disagrees with geometry")
    try:
        decoded = decode_stage_payload(payload, expected_stage=stage_index, scale_shape=chunk.scale_shape)
    except (ValueError, TypeError) as error:
        raise ChunkCodecError("invalid local stage payload") from error
    if decoded.packed_codes.size != chunk.code_bytes:
        raise ChunkCodecError("chunk code byte count disagrees with geometry")
    return decoded


def reassemble_chunks(layout: ChunkLayout, payloads: Mapping[tuple[int, int], bytes], *,
                      prefix: int) -> ProgressiveQuantizedMatrix:
    """Offline/test oracle. Requires exact (stage, chunk) coverage and materializes stages.

    Unlike extraction or runtime, output allocation scales with the entire matrix. Callers
    must budget for that explicitly. Extra, missing or malformed keys are not silently ignored.
    """
    prefix = checked_int(prefix, "prefix", 1, layout.stage_count)
    if not isinstance(payloads, Mapping) or len(payloads) != prefix * layout.chunk_count:
        raise ChunkCodecError("incomplete chunk coverage")
    for key in payloads:
        if not isinstance(key, tuple) or len(key) != 2:
            raise ChunkCodecError("invalid chunk key")
        checked_int(key[0], "stage key", maximum=prefix - 1)
        layout.chunk(key[1])
    rows, cols = layout.padded_shape
    stages = []
    for stage in range(prefix):
        codes = np.empty((rows, cols // 4), dtype=np.uint8)
        scales = np.empty((rows // 128, cols // 128, 128, 128 // layout.group_size), dtype=np.float16)
        for chunk in layout.chunks():
            local = decode_chunk(layout, chunk.index, stage, payloads[stage, chunk.index])
            r, c, n = chunk.tile_row, chunk.tile_column, chunk.tile_count
            codes[r * 128:(r + 1) * 128, c * 32:(c + n) * 32] = local.packed_codes.reshape(128, n * 32)
            scales[r:r + 1, c:c + n] = local.scales
        stages.append(ProgressiveStage(codes.ravel(), scales))
    return ProgressiveQuantizedMatrix(layout.original_shape, layout.padded_shape, (128, 128),
                                      layout.group_size, tuple(stages))
