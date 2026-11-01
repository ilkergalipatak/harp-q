"""Small NumPy/format helpers for the optional pretrained quality-control pilot."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .chunk_codec import reassemble_chunks
from .chunk_container import ChunkedContainerReader
from .quantization import dequantize_prefix


def _positive_integer(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError('expected a positive integer')
    return int(value)


def token_windows(token_ids, targets_per_window: int, count: int) -> np.ndarray:
    """Disjoint windows of targets+1 tokens, with no padding or hidden target overlap."""
    width = _positive_integer(targets_per_window) + 1
    count = _positive_integer(count)
    ids = np.asarray(token_ids)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0):
        raise ValueError('token IDs must be a nonnegative integer vector')
    if ids.size < width * count:
        raise ValueError('insufficient tokens for the predeclared windows')
    return np.ascontiguousarray(ids[:width * count].reshape(count, width), dtype=np.int64)


def next_token_nll(logits, token_ids) -> tuple[float, int]:
    """Independent stable NumPy oracle for logits[t] predicting token_ids[t+1]."""
    values = np.asarray(logits, dtype=np.float64)
    ids = np.asarray(token_ids)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError('expected at least two time steps and a nonempty vocabulary')
    if ids.shape != (values.shape[0],) or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError('token IDs disagree with logits')
    if not np.isfinite(values).all() or np.any(ids < 0) or np.any(ids >= values.shape[1]):
        raise ValueError('nonfinite logits or out-of-vocabulary token')
    shifted = values[:-1] - values[:-1].max(axis=1, keepdims=True)
    losses = np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(ids)-1), ids[1:]]
    return float(losses.sum()), len(ids) - 1


def quality_summary(window_totals) -> dict:
    """Token-weighted NLL; reject invalid evidence rather than emitting NaN/Infinity JSON."""
    if not window_totals:
        raise ValueError('no measured windows')
    for total, count in window_totals:
        _positive_integer(count)
        if not math.isfinite(total) or total < 0:
            raise ValueError('invalid NLL')
    count = sum(n for _, n in window_totals)
    total = math.fsum(v for v, _ in window_totals)
    mean = total / count
    if not math.isfinite(mean) or mean > math.log(np.finfo(np.float64).max):
        raise ValueError('nonfinite perplexity')
    return dict(target_tokens=count, nll_sum=total, mean_nll=mean, perplexity=math.exp(mean))


def _prefix(value):
    value = _positive_integer(value)
    if value > 4:
        raise ValueError('prefix must be in 1..4')
    return value


def load_prefix(path: Path, matrix_id: str, prefix: int) -> np.ndarray:
    """Offline reconstruction, not a bounded-memory native runtime or SSD benchmark."""
    prefix = _prefix(prefix)
    with ChunkedContainerReader(path) as reader:
        layout = reader.layout(matrix_id)
        payloads = {(s, c): reader.read_chunk(matrix_id, s, c)
                    for s in range(prefix) for c in range(layout.chunk_count)}
        matrix = reassemble_chunks(layout, payloads, prefix=prefix)
    return dequantize_prefix(matrix, prefix=prefix)


def storage_bytes(path: Path, prefix: int) -> dict:
    """Selected aligned packs + full shared metadata; validate indexed artifact integrity."""
    prefix = _prefix(prefix)
    path = Path(path)
    with ChunkedContainerReader(path) as reader:
        records = [r for r in reader.records if r.stage < prefix]
        selected = {r.pack_name for r in records}
        metadata = (path / 'manifest.json').stat().st_size + (path / 'index.bin').stat().st_size
        packs = reader.manifest['packs']
        if any(not (path / p['name']).is_file() or (path / p['name']).stat().st_size != p['size']
               for p in packs):
            raise ValueError('pilot accounting requires the complete stored artifact')
        physical = sum(p['size'] for p in packs if p['name'] in selected)
        full = sum(p['size'] for p in packs) + metadata
        logical = sum(r.length for r in records)
    return dict(selected_pack_bytes=physical, metadata_bytes=metadata,
                selected_total_bytes=physical + metadata, selected_logical_bytes=logical,
                full_artifact_bytes=full)


def rtn4(weights, group_size: int = 128) -> tuple[np.ndarray, int]:
    """Simple symmetric RTN, FP16 scales; returned bytes are payload ESTIMATE, not a format."""
    group_size = _positive_integer(group_size)
    if group_size % 2:
        raise ValueError('group size must be even for packed nibbles')
    values = np.asarray(weights, dtype=np.float32)
    if values.ndim != 2 or not all(values.shape) or not np.isfinite(values).all():
        raise ValueError('weights must be a finite nonempty matrix')
    rows, columns = values.shape
    padded = np.pad(values, ((0, 0), (0, (-columns) % group_size)))
    groups = padded.reshape(rows, -1, group_size)
    scales = (np.max(np.abs(groups), axis=-1) / 7).astype(np.float16)
    if not np.isfinite(scales).all():
        raise ValueError('RTN scale exceeds FP16 range')
    denominator = np.where(scales > 0, scales, 1).astype(np.float32)
    codes = np.clip(np.rint(groups / denominator[..., None]), -7, 7)
    decoded = (codes * scales.astype(np.float32)[..., None]).reshape(padded.shape)[:, :columns]
    return np.ascontiguousarray(decoded), padded.size // 2 + scales.nbytes
