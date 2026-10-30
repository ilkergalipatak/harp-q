#!/usr/bin/env python3
"""Matched synthetic v2 chunk capacity diagnostic, not model or kernel throughput."""
from __future__ import annotations

import math
import statistics
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import argparse
import subprocess
import tempfile

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from harpq.chunk_container import ChunkedContainerReader, write_chunked_container
from harpq.quantization import progressive_matmul, quantize_progressive

CAPS = (65536, 262144, 1048576)


def shapes_for(smoke):
    return ({"tail": (129, 7), "wide": (129, 32769)} if smoke else
            {"tail": (129, 7), "medium": (257, 4097), "wide": (257, 32769)})


def trial_plan(smoke):
    cases = [(name, p) for name in shapes_for(smoke) for p in ((1, 4) if smoke else range(1, 5))]
    cases.append(("wide-rollback", 4))
    return [(name, prefix, cap, repeat) for repeat in range(1 if smoke else 5)
            for name, prefix in cases for cap in (CAPS if repeat % 2 == 0 else CAPS[::-1])]


def check_build(text):
    settings = {line.split(":", 1)[0]: line.split("=", 1)[1] for line in text.splitlines()
                if ":" in line and "=" in line and not line.startswith(("#", "//"))}
    if any(settings.get(k) != v for k, v in dict(HARPQ_ENABLE_CUDA="ON", HARPQ_ENABLE_IO_URING="ON",
                                                CMAKE_BUILD_TYPE="Release").items()):
        raise ValueError("evidence requires explicit CUDA/io_uring ON and Release")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_case(reader, prefix, *, failed=False):
    """Independent expected work for our complete packs or last-chunk stage-1 CRC fixture."""
    layout = reader.layout("matrix")
    chunks = list(layout.chunks())
    effective = 1 if failed and prefix > 1 else prefix
    committed = [r for r in reader.records if r.stage < effective]
    wasted = sorted((r for r in reader.records if failed and prefix > 1 and r.stage == 1),
                    key=lambda r: r.metadata["chunk_index"])
    logical = lambda records: sum(r.length for r in records)
    physical = lambda records: sum((r.length + 4095) // 4096 * 4096 for r in records)
    counts = dict(effective_prefix=effective, reads=len(committed) + len(wasted),
                  physical_bytes=physical(committed + wasted), logical_bytes_read=logical(committed + wasted),
                  h2d_bytes=logical(committed + wasted[:-1]), applied_logical_bytes=logical(committed),
                  computed_chunks=len(committed) + max(0, len(wasted) - 1),
                  discarded_chunks=max(0, len(wasted) - 1), discarded_physical_bytes=physical(wasted),
                  discarded_logical_bytes=logical(wasted), discarded_h2d_bytes=logical(wasted[:-1]),
                  host_packet_bytes=max(c.physical_bytes for c in chunks),
                  device_packet_bytes=max(c.physical_bytes for c in chunks),
                  device_vector_bytes=(layout.original_shape[1] + 2 * layout.original_shape[0] + 128) * 4,
                  host_row_scratch_bytes=512, stop=2 if wasted else 0)
    manifest = reader.manifest
    return dict(counts=counts, original_shape=list(layout.original_shape), group_size=layout.group_size,
                chunks=len(chunks), startup_hash_bytes=manifest["index"]["size"] +
                sum(p["size"] for p in manifest["packs"]))


def prepare_fixtures(root, shapes):
    """Quantize each shape once, losslessly repack each cap; all files live under a caller-owned temp root."""
    fixtures = {}
    for name, shape in shapes.items():
        row = np.arange(shape[0])[:, None]
        col = np.arange(shape[1])[None, :]
        matrix = quantize_progressive(((row * 17 + col * 11) % 31 - 15).astype(np.float32) / 8, group_size=32)
        digest = hashlib.sha256(json.dumps(shape).encode())
        for stage in matrix.stages:
            digest.update(stage.packed_codes.tobytes())
            digest.update(stage.scales.astype("<f2", copy=False).tobytes())
        x = ((np.arange(shape[1]) * 7 % 23 - 11) / 128).astype(np.float32)
        bias = (np.arange(shape[0]) % 7 / 16).astype(np.float32)
        outputs = {p: progressive_matmul(x, matrix, prefix=p, bias=bias).tolist() for p in range(1, 5)}
        for cap in CAPS:
            path = root / f"{name}-{cap}"
            write_chunked_container(path, {"matrix": matrix}, max_packet_bytes=cap)
            fixtures[name, cap] = dict(path=path, outputs=outputs, weights_sha256=digest.hexdigest())
            if name == next(reversed(shapes)):
                bad = root / f"{name}-rollback-{cap}"
                shutil.copytree(path, bad)
                with ChunkedContainerReader(bad) as reader:
                    records = [r.to_dict() for r in reader.records]
                last = max(r["metadata"]["chunk_index"] for r in records)
                next(r for r in records if r["stage"] == 1 and r["metadata"]["chunk_index"] == last)["crc32c"] ^= 1
                index = bytearray(struct.pack("<8sHHI", b"HARPQIDX", 2, 0, len(records)))
                for record in records:
                    encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
                    index += struct.pack("<I", len(encoded)) + encoded
                (bad / "index.bin").write_bytes(index)
                manifest = json.loads((bad / "manifest.json").read_text())
                manifest["index"].update(size=len(index), sha256=hashlib.sha256(index).hexdigest())
                (bad / "manifest.json").write_text(json.dumps(manifest))
                fixtures[name + "-rollback", cap] = dict(path=bad, outputs=outputs, weights_sha256=digest.hexdigest())
    for item in fixtures.values():
        for file in item["path"].iterdir():
            with file.open("rb") as stream:
                os.fsync(stream.fileno())
    return fixtures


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


def main():
    from benchmark_transfers import record

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True, help="existing target filesystem directory")
    parser.add_argument("--output", type=Path, required=True, help="new evidence directory; never overwrite")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    binary = args.build.resolve() / "native/cuda/harpq_chunk_benchmark"
    if sys.platform != "linux" or not args.scratch.is_dir() or Path.cwd().resolve() != repo or not binary.is_file():
        parser.error("requires Linux, repository-root cwd, existing scratch and CUDA chunk benchmark build")
    cache = (args.build / "CMakeCache.txt").read_text()
    check_build(cache)
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output.resolve()
    def save(name, value):
        (output / f"{name}.json").write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    snapshot = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,"
                "temperature.gpu,pstate,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current",
                "--format=csv"]
    record(output, "gpu-before", snapshot, decode=False)
    record(output, "source", ["git", "rev-parse", "HEAD"], decode=False)
    record(output, "source-status", ["git", "status", "--porcelain"], decode=False)
    files = record(output, "source-files", ["git", "ls-files", "--cached", "--others", "--exclude-standard",
        "--", "native", "src", "scripts", "tests", "requirements", "CMakeLists.txt", "Makefile", "pyproject.toml"],
        decode=False).splitlines()
    save("source-sha256", {p: file_hash(repo / p) for p in sorted(set(files))})
    save("binary-sha256", {str(binary): file_hash(binary)})
    (output / "CMakeCache.txt").write_text(cache)
    record(output, "compiler", ["g++-12", "--version"], decode=False)
    record(output, "cuda-toolkit", ["nvcc", "--version"], decode=False)
    record(output, "filesystem", ["findmnt", "-T", str(args.scratch.resolve()), "-o", "SOURCE,FSTYPE,OPTIONS", "--json"])
    record(output, "profile-command", ["env", "PYTHONPATH=" + str(repo / "src"), sys.executable,
        "-m", "harpq.cli", "profile-host", "--output", str(output / "profile.json")], decode=False)
    warmup, iterations, repeats = (1, 1, 1) if args.smoke else (2, 3, 5)
    trials = []
    with tempfile.TemporaryDirectory(prefix="harpq-capacity-", dir=args.scratch.resolve()) as temporary:
        print("Preparing bounded synthetic fixtures", file=sys.stderr, flush=True)
        fixtures = prepare_fixtures(Path(temporary), shapes_for(args.smoke))
        evidence = {}
        for (name, cap), item in fixtures.items():
            with ChunkedContainerReader(item["path"]) as reader:
                item["expected"] = {p: expected_case(reader, p, failed=name.endswith("-rollback")) for p in range(1, 5)}
                evidence[f"{name}/{cap}"] = dict(weights_sha256=item["weights_sha256"],
                    manifest=reader.manifest, expected=item["expected"], outputs=item["outputs"])
        save("fixtures", evidence)
        if args.smoke:
            normal = str(fixtures["tail", CAPS[0]]["path"])
            for label, numbers in (("prefix", ["0", "65536", "1", "1"]),
                                   ("cap", ["1", "65535", "1", "1"]),
                                   ("volume", ["1", "65536", "1", "99999999"])):
                try:
                    record(output, "invalid-" + label, [str(binary), normal, *numbers], decode=False)
                except subprocess.CalledProcessError as error:
                    if error.returncode != 1 or "invalid bounded benchmark settings" not in error.stderr:
                        raise
                else:
                    raise ValueError("unbounded benchmark arguments accepted")
        plan = trial_plan(args.smoke)
        for index, (name, prefix, cap, repeat) in enumerate(plan):
            item = fixtures[name, cap]
            expected = item["expected"][prefix]
            data = record(output, f"trial-{index:03d}", [str(binary), str(item["path"]), str(prefix),
                str(cap), str(warmup), str(iterations)])
            result = validate_trial(data, expected, item["outputs"][expected["counts"]["effective_prefix"]],
                                    prefix=prefix, cap=cap, warmup=warmup, iterations=iterations)
            trials.append(dict(case=name, prefix=prefix, cap=cap, repeat=repeat,
                               weights_sha256=item["weights_sha256"], **result))
            print(f"Verified {index + 1}/{len(plan)}: {name} prefix={prefix} cap={cap}", file=sys.stderr, flush=True)
    record(output, "gpu-after", snapshot, decode=False)
    summary = dict(schema_version=1, status="ok", verified=True, acceptance_evidence=False,
                   smoke=args.smoke, scope=__doc__, warmup=warmup, iterations=iterations,
                   repeats=repeats, results=summarize_trials(trials, repeats=repeats), trials=trials)
    save("summary", summary)
    save("sha256", {p.name: file_hash(p) for p in sorted(output.iterdir()) if p.is_file()})
    print(json.dumps({k: v for k, v in summary.items() if k != "trials"}, indent=2))


if __name__ == "__main__":
    main()
