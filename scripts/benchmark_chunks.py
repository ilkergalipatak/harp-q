#!/usr/bin/env python3
"""Matched synthetic v2 chunk capacity diagnostic, not model or kernel throughput."""
from __future__ import annotations

import math
import statistics

import numpy as np


def positive(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("timing must be finite and positive")
    return value


def validate_trial(data, expected, output, *, prefix, cap, warmup, iterations):
    """Accept only independently checked outputs, exact counters and declared timing scope."""
    header = dict(schema_version=1, status="ok", acceptance_evidence=False,
                  matrix_id="matrix", input_scheme="coordinate-v1", prefix=prefix,
                  packet_cap_bytes=cap, warmup=warmup, iterations=iterations,
                  **{k: expected[k] for k in ("original_shape", "group_size", "chunks", "startup_hash_bytes")})
    if not isinstance(data, dict) or any(type(data.get(k)) is not type(v) or data[k] != v
                                         for k, v in header.items()):
        raise ValueError("wrong benchmark scope, geometry or startup hash volume")
    if any(type(v) is not int for v in data["original_shape"]):
        raise ValueError("invalid shape integer")
    positive(data.get("cuda_init_ms"))
    positive(data.get("open_validate_ms"))
    counts = expected["counts"]
    for field, count in (("warmups", warmup), ("samples", iterations)):
        samples = data.get(field)
        if not isinstance(samples, list) or len(samples) != count:
            raise ValueError("wrong sample/warmup count")
        for sample in samples:
            if not isinstance(sample, dict) or any(type(sample.get(k)) is not int or sample[k] != v
                                                   for k, v in counts.items()):
                raise ValueError("wrong read/commit/discard/allocation accounting")
            positive(sample.get("elapsed_ms"))
            peak = sample.get("host_validation_peak_bytes")
            if type(peak) is not int or not 0 < peak <= 3 * counts["host_packet_bytes"]:
                raise ValueError("unbounded validation copies")
            actual = sample.get("output")
            if (not isinstance(actual, list) or len(actual) != len(output) or
                    any(type(v) not in (int, float) or not math.isfinite(v) for v in actual)):
                raise ValueError("invalid numerical output")
            if not np.all(np.abs(np.asarray(actual) - output) <= 2e-4 + 2e-4 * np.abs(output)):
                raise ValueError("numerical reference mismatch")
    duration = statistics.median(s["elapsed_ms"] for s in data["samples"])
    return dict(execution_ms=duration, open_validate_ms=data["open_validate_ms"],
                cuda_init_ms=data["cuda_init_ms"],
                sample_min_ms=min(s["elapsed_ms"] for s in data["samples"]),
                sample_max_ms=max(s["elapsed_ms"] for s in data["samples"]),
                read_amplification=counts["physical_bytes"] / counts["logical_bytes_read"],
                physical_per_committed_byte=counts["physical_bytes"] / counts["applied_logical_bytes"],
                physical_gb_s=counts["physical_bytes"] / (duration * 1e6),
                host_validation_peak_bytes=max(s["host_validation_peak_bytes"] for s in data["samples"]),
                **counts)


def summarize_trials(rows, *, repeats):
    groups = {}
    for row in rows:
        key = f"{row['case']}/p{row['prefix']}/{row['cap']}"
        groups.setdefault(key, []).append(row)
    if not groups:
        raise ValueError("no trials")
    result = {}
    for key, group in groups.items():
        if sorted(r["repeat"] for r in group) != list(range(repeats)):
            raise ValueError("missing or duplicate trial")
        result[key] = {}
        for metric in ("execution_ms", "open_validate_ms"):
            values = [positive(r[metric]) for r in group]
            result[key][metric] = dict(median=statistics.median(values), min=min(values),
                                       max=max(values), repeats=repeats)
        result[key]["read_amplification"] = group[0]["read_amplification"]
    return result
