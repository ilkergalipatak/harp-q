#!/usr/bin/env python3
"""Matched serial/persistent/cache synthetic GEMV latency, not LLM throughput."""
from __future__ import annotations

import hashlib
import argparse
import json
import math
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_chunks import check_build, file_hash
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


def validate_trial(data, header, expected, outputs, *, expected_validation="owning"):
    if not isinstance(data, dict):
        raise ValueError("missing report")
    if expected_validation not in ("owning", "borrowed"):
        raise ValueError("unknown expected validation variant")
    require_equal(data.get("cached_validation"), expected_validation)
    path = "owning" if header["mode"] == "serial" else expected_validation
    require_equal(data.get("validation_path"), path)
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
    previous_peak = 0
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
        if type(peak) is not int or (peak != 0 if path == "borrowed" else not 0 < peak <= 3 * CAP):
            raise ValueError("invalid validation scratch bound")
        if header["mode"] != "serial" and peak < previous_peak:
            raise ValueError("validation scratch lost session high water")
        previous_peak = peak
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
                final_memory=samples[-1]["memory"], validation_peak_bytes=previous_peak)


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


def check_evidence_build(text):
    check_build(text)
    settings = {line.split(":", 1)[0]: line.split("=", 1)[1] for line in text.splitlines()
                if ":" in line and "=" in line and not line.startswith(("#", "//"))}
    if settings.get("CMAKE_CUDA_ARCHITECTURES") != "89" or Path(settings.get("CMAKE_CUDA_HOST_COMPILER", "")).name != "g++-12":
        raise ValueError("RTX 4090 evidence requires SM89 and g++-12 CUDA host compiler")


def profile_command(repo, output):
    return ["env", "PYTHONPATH=" + str(repo / "src"), sys.executable,
            "-m", "harpq.cli", "profile-host", "--output", str(output)]


def main():
    from benchmark_transfers import record
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new evidence directory; never overwrite")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    binary = args.build.resolve() / "native/cuda/harpq_weight_cache_benchmark"
    if sys.platform != "linux" or not args.scratch.is_dir() or Path.cwd().resolve() != repo or not binary.is_file():
        parser.error("requires Linux, repository-root cwd, existing scratch and CUDA benchmark build")
    cache = (args.build / "CMakeCache.txt").read_text()
    check_evidence_build(cache)
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output.resolve()
    def save(name, value):
        (output / f"{name}.json").write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    snapshot = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,"
                "temperature.gpu,pstate,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current", "--format=csv"]
    record(output, "gpu-before", snapshot, decode=False)
    record(output, "source", ["git", "rev-parse", "HEAD"], decode=False)
    record(output, "source-status", ["git", "status", "--porcelain"], decode=False)
    files = record(output, "source-files", ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--",
                   "native", "src", "scripts", "tests", "requirements", "CMakeLists.txt", "Makefile", "pyproject.toml"], decode=False).splitlines()
    save("source-sha256", {p: file_hash(repo / p) for p in sorted(set(files))})
    save("binary-sha256", {str(binary): file_hash(binary)})
    (output / "CMakeCache.txt").write_text(cache)
    record(output, "compiler", ["g++-12", "--version"], decode=False)
    record(output, "cuda-toolkit", ["nvcc", "--version"], decode=False)
    record(output, "filesystem", ["findmnt", "-T", str(args.scratch.resolve()), "-o", "SOURCE,FSTYPE,OPTIONS", "--json"])
    record(output, "profile-command", profile_command(repo, output / "profile.json"), decode=False)
    warmup, iterations = (1, 1) if args.smoke else (2, 3)
    plan = trial_plan(args.smoke)
    save("plan", dict(trials=plan, warmup=warmup, iterations=iterations, modes=MODES,
                      scope=__doc__, entry_point="benchmark_weight_cache.py"))

    def run(label, path, request, *, invalid=False):
        command = [str(binary), str(path)]
        start = time.monotonic()
        result = subprocess.run(command, input=json.dumps(request)+"\n", text=True, capture_output=True, timeout=60)
        wall_ms = (time.monotonic() - start)*1000
        save(label, dict(command=command, request=request, returncode=result.returncode,
                         stdout=result.stdout, stderr=result.stderr, process_wall_ms=wall_ms))
        if invalid:
            if result.returncode != 1 or "cache benchmark failed:" not in result.stderr:
                raise ValueError("invalid native arguments were not rejected")
            return None
        result.check_returncode()
        return json.loads(result.stdout), wall_ms

    trials = []
    with tempfile.TemporaryDirectory(prefix="harpq-cache-benchmark-", dir=args.scratch.resolve()) as temporary:
        fixtures, oracles, headers, evidence = {}, {}, {}, {}
        for name, shape in shapes_for(args.smoke).items():
            print(f"Preparing {name} synthetic A/B fixture", file=sys.stderr, flush=True)
            item = fixtures[name] = prepare_fixture(Path(temporary)/name, shape)
            with ChunkedContainerReader(item["path"]) as reader:
                for _, prefix, trace, mode, _ in (p for p in plan if p[0] == name and p[4] == 0):
                    key = name, prefix, trace, mode
                    oracles[key] = expected_sequence(reader, mode, prefix, trace, warmup+iterations)
                    headers[key] = dict(schema_version=1, status="ok", acceptance_evidence=False, mode=mode,
                        trace=trace, prefix=prefix, shape=list(shape), cap=CAP, gpu_budget=MODES[mode][0], ram_budget=MODES[mode][1],
                        warmup=warmup, iterations=iterations, startup_hash_bytes=reader.manifest["index"]["size"]+
                        sum(p["size"] for p in reader.manifest["packs"]), input_scheme="coordinate-v1")
                evidence[name] = dict(weights_sha256=item["weights_sha256"], manifest=reader.manifest,
                    outputs=item["outputs"], packet_lengths=[dict(matrix=r.metadata["matrix_id"], stage=r.stage,
                        chunk=r.metadata["chunk_index"], logical=r.length) for r in reader.records])
        save("fixtures", evidence)
        if args.smoke:
            valid = dict(mode="zero", trace="repeat", prefix=1, warmup=1, iterations=1)
            for i, bad in enumerate((dict(mode="unknown"), dict(trace="unknown"), dict(prefix=0), dict(prefix=True),
                    dict(prefix=-1), dict(prefix=5), dict(warmup=0), dict(iterations=999999), dict(iterations=1.5))):
                run(f"invalid-{i}", fixtures["tail"]["path"], valid | bad, invalid=True)
        for index, (name, prefix, trace, mode, repeat) in enumerate(plan):
            item = fixtures[name]
            request = dict(mode=mode, trace=trace, prefix=prefix, warmup=warmup, iterations=iterations)
            data, wall_ms = run(f"trial-{index:04d}", item["path"], request)
            result = validate_trial(data, headers[name, prefix, trace, mode], oracles[name, prefix, trace, mode], item["outputs"])
            trials.append(dict(case=name, prefix=prefix, trace=trace, mode=mode, repeat=repeat,
                               weights_sha256=item["weights_sha256"], process_wall_ms=wall_ms, **result))
            if (index+1) % len(MODES) == 0:
                print(f"Verified {index+1}/{len(plan)}: {name} p{prefix} {trace} trial {repeat+1}", file=sys.stderr, flush=True)
    record(output, "gpu-after", snapshot, decode=False)
    summary = dict(schema_version=1, status="ok", verified=True, acceptance_evidence=False, smoke=args.smoke,
        scope=__doc__, warmup=warmup, iterations=iterations, repeats=1 if args.smoke else 5,
        results=summarize_trials(trials, plan), trials=trials)
    save("summary", summary)
    save("sha256", {p.name: file_hash(p) for p in sorted(output.iterdir()) if p.is_file()})
    print(json.dumps(dict(status="ok", trials=len(trials), summary=str(output/"summary.json"))))


if __name__ == "__main__":
    main()
