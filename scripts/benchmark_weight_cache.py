#!/usr/bin/env python3
"""Matched serial/persistent/cache synthetic GEMV latency, not LLM throughput."""
from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from harpq.chunk_container import ChunkedContainerReader, write_chunked_container
from harpq.quantization import progressive_matmul, quantize_progressive
from harpq.weight_cache import CacheKey, TierPolicy

CAP = 256 * 1024
MIB = 1024**2
MODES = dict(serial=(0, 0), zero=(0, 0), gpu1=(MIB, 0), gpu32=(32*MIB, 0),
             ram1=(0, MIB), ram32=(0, 32*MIB), mixed=(MIB, 32*MIB))
FACTORS = (1.0, -0.75, 0.5, 1.25, -1.0)
COUNT_KEYS = ("requests", "gpu_hits", "ram_hits", "ssd_attempts", "gpu_bytes", "ram_bytes",
              "logical", "physical", "h2d", "ram_copy", "applied", "computed", "discarded",
              "wasted_logical", "wasted_physical", "wasted_h2d")


def shapes_for(smoke):
    return {"tail": (129, 7)} if smoke else {"tail": (129, 7), "medium": (257, 4097), "wide": (257, 32769)}


def trial_plan(smoke):
    modes = list(MODES)
    return [(name, prefix, trace, mode, repeat) for repeat in range(1 if smoke else 5)
            for name in shapes_for(smoke) for prefix in ((1, 4) if smoke else range(1, 5))
            for trace in ("repeat", "alternate", "cleared")
            for mode in modes[repeat:] + modes[:repeat]]


def prepare_fixture(path, shape):
    matrices, outputs = {}, {}
    digest = hashlib.sha256(json.dumps(shape).encode())
    row, col = np.arange(shape[0])[:, None], np.arange(shape[1])[None, :]
    x = ((np.arange(shape[1]) * 7 % 23 - 11) / 128).astype(np.float32)
    bias = (np.arange(shape[0]) % 7 / 16).astype(np.float32)
    for i, name in enumerate(("A", "B")):
        matrix = quantize_progressive(((row * 17 + col * 11 + i * 7) % 31 - 15).astype(np.float32) / 8,
                                      group_size=32)
        matrices[name] = matrix
        for stage in matrix.stages:
            digest.update(stage.packed_codes.tobytes())
            digest.update(stage.scales.astype("<f2", copy=False).tobytes())
        outputs[name] = {p: [progressive_matmul(x * factor, matrix, prefix=p,
                            bias=bias if step % 2 == 0 else None).tolist()
                            for step, factor in enumerate(FACTORS)] for p in range(1, 5)}
    write_chunked_container(path, matrices, max_packet_bytes=CAP)
    if sum(p.stat().st_size for p in path.iterdir()) > 64 * MIB:
        raise ValueError("fixture exceeds approved 64 MiB serialized ceiling")
    for file in path.iterdir():
        with file.open("rb") as stream:
            os.fsync(stream.fileno())
    return dict(path=path, outputs=outputs, weights_sha256=digest.hexdigest())


def expected_sequence(reader, mode, prefix, trace, calls):
    gpu, ram = (TierPolicy(size, CAP) for size in MODES[mode])
    records = {name: sorted((r for r in reader.records if r.metadata["matrix_id"] == name and r.stage < prefix),
                            key=lambda r: (r.stage, r.metadata["chunk_index"])) for name in ("A", "B")}
    sequence, result = 0, []
    for step in range(calls):
        if trace == "cleared":
            gpu.clear(); ram.clear()
        name = "B" if trace == "alternate" and step % 2 else "A"
        counts = dict.fromkeys(COUNT_KEYS, 0)
        before = [tier.counters for tier in (gpu, ram)]
        for packet in records[name]:
            key = CacheKey(name, packet.metadata["chunk_index"], packet.stage)
            sequence += 1
            counts["requests"] += 1
            if gpu.contains(key):
                counts["gpu_hits"] += 1; counts["gpu_bytes"] += packet.length
            else:
                if ram.contains(key):
                    counts["ram_hits"] += 1; counts["ram_bytes"] += packet.length
                    counts["ram_copy"] += packet.length
                else:
                    counts["ssd_attempts"] += 1; counts["logical"] += packet.length
                    counts["physical"] += (packet.length + 4095) // 4096 * 4096
                counts["h2d"] += packet.length
                if ram.capacity_bytes:
                    ram.commit(ram.plan(key), sequence, packet.length)
            if gpu.capacity_bytes:
                gpu.commit(gpu.plan(key), sequence, packet.length)
            counts["applied"] += packet.length; counts["computed"] += 1
        memory = {}
        for label, tier in (("gpu", gpu), ("ram", ram)):
            snapshot = tier.snapshot()
            for short, field in (("reserved", "reserved_bytes"), ("occupied", "occupied_bytes"), ("peak", "high_water_bytes")):
                memory[label + "_" + short] = snapshot[field]
        layout = reader.layout(name)
        slot = max(c.physical_bytes for c in layout.chunks()) if mode == "serial" else CAP
        memory.update(host=slot, streaming=slot, vectors=(layout.original_shape[1] + 2*layout.original_shape[0] + 128)*4)
        result.append(dict(matrix=name, step=step, counts=counts, memory=memory,
            gpu_policy={k: v-before[0][k] for k, v in gpu.counters.items()},
            ram_policy={k: v-before[1][k] for k, v in ram.counters.items()}))
    return result


def require_equal(actual, expected):
    if type(actual) is not type(expected):
        raise ValueError("wrong report field type")
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError("wrong report keys")
        for key in expected:
            require_equal(actual[key], expected[key])
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError("wrong list length")
        for a, b in zip(actual, expected):
            require_equal(a, b)
    elif actual != expected:
        raise ValueError("report does not match independent expectation")


def finite_time(value, *, zero=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError("invalid timing")
    return value


def validate_trial(data, header, expected, outputs):
    if not isinstance(data, dict):
        raise ValueError("missing report")
    require_equal({k: data.get(k) for k in header}, header)
    for key in ("cuda_init_ms", "construct_ms", "teardown_ms"):
        finite_time(data.get(key))
    device = data.get("device", {})
    for key, value in dict(name="NVIDIA GeForce RTX 4090", ordinal=0, major=8, minor=9).items():
        require_equal(device.get(key), value)
    for key in ("vram_bytes", "driver_api", "runtime"):
        if type(device.get(key)) is not int or device[key] <= 0:
            raise ValueError("missing CUDA device provenance")
    samples = data.get("samples")
    if not isinstance(samples, list) or len(samples) != len(expected):
        raise ValueError("wrong warmup/measurement count")
    totals = dict.fromkeys(COUNT_KEYS, 0)
    for sample, oracle in zip(samples, expected):
        if not isinstance(sample, dict):
            raise ValueError("invalid sample")
        require_equal({k: sample.get(k) for k in oracle}, oracle)
        require_equal(sample.get("effective_prefix"), header["prefix"])
        require_equal(sample.get("stop"), 0)
        finite_time(sample.get("elapsed_ms"))
        finite_time(sample.get("clear_ms"), zero=True)
        if header["trace"] != "cleared" or header["mode"] == "serial":
            require_equal(sample["clear_ms"], 0.0)
        peak = sample.get("validation_peak")
        if type(peak) is not int or not 0 < peak <= 3 * CAP:
            raise ValueError("invalid validation scratch bound")
        actual = sample.get("output")
        output = outputs[oracle["matrix"]][header["prefix"]][oracle["step"]]
        if (not isinstance(actual, list) or len(actual) != len(output) or
                any(type(v) not in (int, float) or not math.isfinite(v) for v in actual) or
                not np.all(np.abs(np.asarray(actual) - output) <= 2e-4 + 2e-4*np.abs(output))):
            raise ValueError("numerical reference mismatch")
        for key, value in sample["counts"].items():
            totals[key] += value
    require_equal(data.get("total"), totals)
    measured = samples[header["warmup"]:]
    counts = {k: sum(s["counts"][k] for s in measured) for k in COUNT_KEYS}
    ratio = lambda denominator: counts["physical"] / denominator if denominator else None
    return dict(execution_ms=statistics.median(s["elapsed_ms"] for s in measured),
                sample_min_ms=min(s["elapsed_ms"] for s in measured), sample_max_ms=max(s["elapsed_ms"] for s in measured),
                clear_ms=statistics.median(s["clear_ms"] for s in measured),
                construct_ms=data["construct_ms"], cuda_init_ms=data["cuda_init_ms"], teardown_ms=data["teardown_ms"],
                physical_per_read_logical=ratio(counts["logical"]),
                physical_per_committed_logical=ratio(counts["applied"]), measured_counts=counts,
                final_memory=samples[-1]["memory"])


def summarize_trials(rows, plan):
    key = lambda row: (row["case"], row["prefix"], row["trace"], row["mode"], row["repeat"])
    if not plan or len(rows) != len(plan) or sorted(map(key, rows)) != sorted(plan):
        raise ValueError("missing, duplicate or unexpected paired trial")
    by_key = {key(row): row for row in rows}
    groups = {}
    for row in rows:
        groups.setdefault(key(row)[:-1], []).append(row)
    spread = lambda values: dict(median=statistics.median(values), min=min(values), max=max(values))
    result = {}
    for (case, prefix, trace, mode), group in groups.items():
        first = group[0]
        for row in group[1:]:
            require_equal(row["measured_counts"], first["measured_counts"])
        item = {metric: spread([finite_time(r[metric]) for r in group]) for metric in ("execution_ms", "construct_ms")}
        for baseline in ("serial", "zero"):
            item["paired_" + baseline + "_speedup"] = spread([
                finite_time(by_key[case, prefix, trace, baseline, row["repeat"]]["execution_ms"]) / row["execution_ms"]
                for row in group])
        item.update({k: first[k] for k in ("measured_counts", "physical_per_read_logical", "physical_per_committed_logical")})
        result[f"{case}/p{prefix}/{trace}/{mode}"] = item
    return result
