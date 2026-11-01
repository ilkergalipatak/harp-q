#!/usr/bin/env python3
"""Paired default-OFF/diagnostic-ON host attribution; not pure GPU/DMA timings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_weight_cache as baseline
from benchmark_transfers import record
from harpq.chunk_container import ChunkedContainerReader

PHASES = ("other", "workspace", "stage_seed", "policy_ownership", "ssd_source_setup", "ssd_submit_wait",
          "host_validation", "ram_copy", "transfer_enqueue", "compute_wait_finite", "finalization")


def paired_plan(smoke):
    return [(*case, enabled) for case in baseline.trial_plan(smoke) if case[1] in (1, 4)
            for enabled in ((True, False) if case[4] % 2 else (False, True))]


def check_profile_build(cache, enabled):
    baseline.check_evidence_build(cache)
    required = "HARPQ_ENABLE_CACHE_DIAGNOSTICS:BOOL=" + ("ON" if enabled else "OFF")
    if required not in cache.splitlines():
        raise ValueError("diagnostic build flag mismatch or missing")


def uint(value):
    if type(value) is not int or not 0 <= value <= 2**64-1:
        raise ValueError("invalid diagnostic unsigned integer")
    return value


def validate_observation(sample, enabled, prefix):
    if "diagnostics" not in sample:
        raise ValueError("missing diagnostic availability")
    data = sample["diagnostics"]
    if not enabled:
        if data is not None:
            raise ValueError("OFF build emitted active diagnostics")
        return None
    fixed = dict(schema_version=1, clock="steady-host-ns", available=True, valid=True, closed=True, exception=False)
    if not isinstance(data, dict) or data.keys() != fixed.keys() | {
            "storage_bytes", "total_ns", "phase_sum_ns", "unattributed_ns", "phases"}:
        raise ValueError("missing/invalid diagnostic report")
    baseline.require_equal({k: data[k] for k in fixed}, fixed)
    if not 0 < uint(data["storage_bytes"]) <= 16384 or not uint(data["total_ns"]):
        raise ValueError("invalid diagnostic storage/time bound")
    phases = data["phases"]
    if not isinstance(phases, dict) or set(phases) != set(PHASES):
        raise ValueError("wrong diagnostic phases")
    for phase in phases.values():
        if not isinstance(phase, dict) or set(phase) != {"ns", "count"}:
            raise ValueError("wrong phase fields")
        ns, count = uint(phase["ns"]), uint(phase["count"])
        if (not count and ns) or count > sample["counts"]["requests"] * 8 + prefix + 32:
            raise ValueError("missing or unbounded phase count")
    if (sum(p["ns"] for p in phases.values()) != uint(data["phase_sum_ns"]) or
            data["phase_sum_ns"] != data["total_ns"] or
            uint(data["unattributed_ns"]) != phases["other"]["ns"]):
        raise ValueError("inconsistent exclusive phase totals")
    c = sample["counts"]
    expected = dict(workspace=1, stage_seed=prefix, ssd_source_setup=c["ssd_attempts"],
                    ssd_submit_wait=c["ssd_attempts"], host_validation=c["ssd_attempts"]+c["ram_hits"],
                    ram_copy=c["ram_hits"]+sample["ram_policy"]["admissions"],
                    transfer_enqueue=c["requests"]-c["gpu_hits"], compute_wait_finite=c["computed"], finalization=1)
    baseline.require_equal({k: phases[k]["count"] for k in expected}, expected)
    external_ns = baseline.finite_time(sample["elapsed_ms"]) * 1e6
    # Only endpoint quantization tolerance (1 us), never permission to double-count regions.
    if data["total_ns"] > external_ns + 1000:
        raise ValueError("observed interval exceeds external Run timer")
    return dict(phase_ns={k: phases[k]["ns"] for k in PHASES}, total_ns=data["total_ns"],
                external_minus_observed_ns=external_ns-data["total_ns"])


def spread(values):
    return dict(median=statistics.median(values), min=min(values), max=max(values))


def summarize_pairs(rows, plan):
    key = lambda r: (r["case"], r["prefix"], r["trace"], r["mode"], r["repeat"], r["enabled"])
    if not plan or len(rows) != len(plan) or sorted(map(key, rows)) != sorted(plan):
        raise ValueError("missing, duplicate or unexpected OFF/ON pair")
    lookup = {key(r): r for r in rows}
    groups = {}
    for r in rows:
        groups.setdefault(key(r)[:4], []).append(r)
    results = {}
    for (case, prefix, trace, mode), group in groups.items():
        on = [r for r in group if r["enabled"]]
        ratios = [baseline.finite_time(r["execution_ms"]) /
                  baseline.finite_time(lookup[case, prefix, trace, mode, r["repeat"], False]["execution_ms"]) for r in on]
        results[f"{case}/p{prefix}/{trace}/{mode}"] = dict(
            off_execution_ms=spread([r["execution_ms"] for r in group if not r["enabled"]]),
            on_execution_ms=spread([r["execution_ms"] for r in on]), observer_ratio=spread(ratios),
            intrusive=statistics.median(ratios) > 1.05,
            phase_ms={p: spread([r["phase_ms"][p] for r in on]) for p in PHASES})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-build", type=Path, required=True)
    parser.add_argument("--diagnostic-build", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if sys.platform != "linux" or Path.cwd().resolve() != repo or not args.scratch.is_dir():
        parser.error("requires Linux repository-root cwd and existing target-filesystem scratch")
    builds = {False: args.reference_build.resolve(), True: args.diagnostic_build.resolve()}
    binaries, caches = {}, {}
    for enabled, build in builds.items():
        caches[enabled] = (build / "CMakeCache.txt").read_text()
        check_profile_build(caches[enabled], enabled)
        binaries[enabled] = build / "native/cuda/harpq_weight_cache_benchmark"
        if not binaries[enabled].is_file(): parser.error("missing native benchmark")
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output.resolve()
    def save(name, value):
        (output / f"{name}.json").write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    snapshot = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,"
                "temperature.gpu,pstate,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current", "--format=csv"]
    record(output, "gpu-before", snapshot, decode=False)
    record(output, "source", ["git", "rev-parse", "HEAD"], decode=False)
    record(output, "source-status", ["git", "status", "--porcelain"], decode=False)
    files = record(output, "source-files", ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--",
                   "native", "src", "scripts", "tests", "requirements", "CMakeLists.txt", "Makefile", "pyproject.toml"], decode=False).splitlines()
    save("source-sha256", {p: baseline.file_hash(repo/p) for p in sorted(set(files))})
    save("binary-sha256", {str(p): baseline.file_hash(p) for p in binaries.values()})
    for enabled, cache in caches.items(): (output / ("on-CMakeCache.txt" if enabled else "off-CMakeCache.txt")).write_text(cache)
    record(output, "compiler", ["g++-12", "--version"], decode=False)
    record(output, "cuda-toolkit", ["nvcc", "--version"], decode=False)
    record(output, "filesystem", ["findmnt", "-T", str(args.scratch.resolve()), "-o", "SOURCE,FSTYPE,OPTIONS", "--json"])
    record(output, "profile-command", baseline.profile_command(repo, output/"profile.json"), decode=False)
    plan = paired_plan(args.smoke)
    warmup, iterations = (1, 1) if args.smoke else (2, 3)
    save("plan", dict(trials=plan, warmup=warmup, iterations=iterations, modes=baseline.MODES,
                      scope=__doc__, entry_point="profile_weight_cache.py", intrusive_ratio=1.05))
    trials = []
    with tempfile.TemporaryDirectory(prefix="harpq-cache-diagnostic-", dir=args.scratch.resolve()) as temporary:
        fixtures, oracles, headers, evidence = {}, {}, {}, {}
        for name, shape in baseline.shapes_for(args.smoke).items():
            print(f"Preparing {name} fixture", file=sys.stderr, flush=True)
            item = fixtures[name] = baseline.prepare_fixture(Path(temporary)/name, shape)
            with ChunkedContainerReader(item["path"]) as reader:
                for case_name, prefix, trace, mode, repeat, enabled in plan:
                    if case_name != name or repeat or enabled: continue
                    key = name, prefix, trace, mode
                    if key in oracles: continue
                    oracles[key] = baseline.expected_sequence(reader, mode, prefix, trace, warmup+iterations)
                    headers[key] = dict(schema_version=1, status="ok", acceptance_evidence=False, mode=mode,
                        trace=trace, prefix=prefix, shape=list(shape), cap=baseline.CAP,
                        gpu_budget=baseline.MODES[mode][0], ram_budget=baseline.MODES[mode][1],
                        warmup=warmup, iterations=iterations, startup_hash_bytes=reader.manifest["index"]["size"]+
                        sum(p["size"] for p in reader.manifest["packs"]), input_scheme="coordinate-v1")
                evidence[name] = dict(weights_sha256=item["weights_sha256"], manifest=reader.manifest, outputs=item["outputs"],
                    packet_lengths=[dict(matrix=r.metadata["matrix_id"], stage=r.stage,
                        chunk=r.metadata["chunk_index"], logical=r.length) for r in reader.records])
        save("fixtures", evidence)
        for index, (name, prefix, trace, mode, repeat, enabled) in enumerate(plan):
            item = fixtures[name]
            request = dict(mode=mode, trace=trace, prefix=prefix, warmup=warmup, iterations=iterations)
            command = [str(binaries[enabled]), str(item["path"])]
            start = time.monotonic()
            native = subprocess.run(command, input=json.dumps(request)+"\n", text=True, capture_output=True, timeout=60)
            wall_ms = (time.monotonic()-start)*1000
            save(f"trial-{index:04d}", dict(command=command, request=request, enabled=enabled, returncode=native.returncode,
                stdout=native.stdout, stderr=native.stderr, process_wall_ms=wall_ms))
            native.check_returncode()
            data = json.loads(native.stdout)
            result = baseline.validate_trial(data, headers[name, prefix, trace, mode] | dict(diagnostics_enabled=enabled),
                                             oracles[name, prefix, trace, mode], item["outputs"])
            observations = [validate_observation(s, enabled, prefix) for s in data["samples"]]
            phases = {p: statistics.median(o["phase_ns"][p] for o in observations[warmup:])/1e6 for p in PHASES} if enabled else None
            trials.append(dict(case=name, prefix=prefix, trace=trace, mode=mode, repeat=repeat, enabled=enabled,
                phase_ms=phases, weights_sha256=item["weights_sha256"], process_wall_ms=wall_ms, **result))
            if (index+1) % 14 == 0:
                print(f"Verified {index+1}/{len(plan)}: {name} p{prefix} {trace} trial {repeat+1}", file=sys.stderr, flush=True)
    record(output, "gpu-after", snapshot, decode=False)
    save("summary", dict(schema_version=1, status="ok", verified=True, acceptance_evidence=False, smoke=args.smoke,
        entry_point="profile_weight_cache.py", scope=__doc__, warmup=warmup, iterations=iterations,
        results=summarize_pairs(trials, plan), trials=trials))
    save("sha256", {p.name: baseline.file_hash(p) for p in sorted(output.iterdir()) if p.is_file()})
    print(json.dumps(dict(status="ok", trials=len(trials), summary=str(output/"summary.json"))))


if __name__ == "__main__":
    main()
