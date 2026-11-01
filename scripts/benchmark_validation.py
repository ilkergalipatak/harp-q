#!/usr/bin/env python3
"""Matched owning/borrowed validation experiment; synthetic Run latency, not LLM throughput."""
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

PRIMARY = "wide/p4/repeat/ram32"


def paired_plan(smoke):
    return [(*case, variant) for case in baseline.trial_plan(False)
            if not smoke or (case[1] in (1, 4) and case[4] == 0)
            for variant in (("borrowed", "owning") if case[4] % 2 else ("owning", "borrowed"))]


def check_build_pair(control, candidate, control_path, candidate_path, source_path):
    normalized = []
    for text, enabled, path in ((control, "OFF", control_path), (candidate, "ON", candidate_path)):
        baseline.check_evidence_build(text)
        settings = {line.split(":", 1)[0]: line.split("=", 1)[1] for line in text.splitlines()
                    if ":" in line and "=" in line and not line.startswith(("#", "//"))}
        if (settings.get("HARPQ_ENABLE_BORROWED_VALIDATION") != enabled or
                settings.get("HARPQ_ENABLE_CACHE_DIAGNOSTICS") != "OFF" or
                Path(settings.get("CMAKE_CXX_COMPILER", "")).name != "g++-12"):
            raise ValueError("wrong validation/diagnostic/compiler build flag")
        if settings.get("CMAKE_HOME_DIRECTORY") != str(source_path):
            raise ValueError("build does not belong to the reported source checkout")
        def relocate(value):
            return ";".join("<BUILD>" + part[len(str(path)):] if part == str(path) or
                            part.startswith(str(path) + "/") else part for part in value.split(";"))
        normalized.append({k: relocate(v) for k, v in settings.items()
                           if k != "HARPQ_ENABLE_BORROWED_VALIDATION"})
    baseline.require_equal(*normalized)


def spread(values):
    return dict(median=statistics.median(values), min=min(values), max=max(values))


def assess(rows, plan, smoke):
    key = lambda r: (r["case"], r["prefix"], r["trace"], r["mode"], r["repeat"], r["variant"])
    if not plan or len(set(plan)) != len(plan) or len(rows) != len(plan) or sorted(map(key, rows)) != sorted(plan):
        raise ValueError("missing, duplicate or unexpected validation pair")
    for r in rows:
        if type(r["prefix"]) is not int or type(r["repeat"]) is not int:
            raise ValueError("invalid pair index")
        baseline.finite_time(r["execution_ms"])
    lookup = {key(r): r for r in rows}
    groups = {}
    for r in rows: groups.setdefault(key(r)[:4], []).append(r)
    results = {}
    for (case, prefix, trace, mode), group in groups.items():
        for r in group:
            for field in ("measured_counts", "weights_sha256"):
                baseline.require_equal(r[field], group[0][field])
        on = [r for r in group if r["variant"] == "borrowed"]
        speedups = [lookup[case, prefix, trace, mode, r["repeat"], "owning"]["execution_ms"] /
                    r["execution_ms"] for r in on]
        results[f"{case}/p{prefix}/{trace}/{mode}"] = dict(
            control_ms=spread([r["execution_ms"] for r in group if r["variant"] == "owning"]),
            candidate_ms=spread([r["execution_ms"] for r in on]), pairs=len(on),
            control_over_candidate=spread(speedups), candidate_over_control=spread([1/s for s in speedups]),
            all_pairs_faster=all(s > 1 for s in speedups))
    if PRIMARY not in results: raise ValueError("missing primary endpoint")
    primary = results[PRIMARY]
    primary_pass = primary["pairs"] == 5 and primary["all_pairs_faster"] and primary["control_over_candidate"]["median"] >= 1.05
    regressions = [k for k, v in results.items() if k != PRIMARY and v["candidate_over_control"]["median"] > 1.05]
    return dict(results=results, primary=PRIMARY, primary_pass=primary_pass, regressions=regressions,
                decision="smoke_only" if smoke else "reject" if regressions or not primary_pass else "retain_opt_in")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-build", type=Path, required=True)
    parser.add_argument("--candidate-build", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if sys.platform != "linux" or Path.cwd().resolve() != repo or not args.scratch.is_dir():
        parser.error("requires Linux repository-root cwd and existing target-filesystem scratch")
    builds = dict(owning=args.control_build.resolve(), borrowed=args.candidate_build.resolve())
    caches = {v: (p / "CMakeCache.txt").read_text() for v, p in builds.items()}
    check_build_pair(caches["owning"], caches["borrowed"], builds["owning"], builds["borrowed"], repo)
    binaries = {v: p / "native/cuda/harpq_weight_cache_benchmark" for v, p in builds.items()}
    if not all(p.is_file() for p in binaries.values()): parser.error("missing native benchmark")
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output.resolve()
    def save(name, value):
        (output / f"{name}.json").write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    snapshot = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,"
                "temperature.gpu,pstate,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current", "--format=csv"]
    record(output, "gpu-before", snapshot, decode=False)
    record(output, "source", ["git", "rev-parse", "HEAD"], decode=False)
    status = record(output, "source-status", ["git", "status", "--porcelain"], decode=False)
    if status.strip(): raise ValueError("measurement requires clean committed source")
    files = record(output, "source-files", ["git", "ls-files", "--", "native", "src", "scripts", "tests",
                   "requirements", "CMakeLists.txt", "Makefile", "pyproject.toml"], decode=False).splitlines()
    source_hashes = {p: baseline.file_hash(repo/p) for p in files}
    binary_hashes = {str(p): baseline.file_hash(p) for p in binaries.values()}
    save("source-sha256", source_hashes); save("binary-sha256", binary_hashes)
    for variant, cache in caches.items(): (output / f"{variant}-CMakeCache.txt").write_text(cache)
    record(output, "compiler", ["g++-12", "--version"], decode=False)
    record(output, "cuda-toolkit", ["nvcc", "--version"], decode=False)
    record(output, "filesystem", ["findmnt", "-T", str(args.scratch.resolve()), "-o", "SOURCE,FSTYPE,OPTIONS", "--json"])
    record(output, "profile-command", baseline.profile_command(repo, output/"profile.json"), decode=False)
    plan = paired_plan(args.smoke)
    warmup, iterations = (1, 1) if args.smoke else (2, 3)
    save("plan", dict(trials=plan, warmup=warmup, iterations=iterations, modes=baseline.MODES,
                      scope=__doc__, primary=PRIMARY, minimum_speedup=1.05, maximum_regression_ratio=1.05))
    trials = []
    with tempfile.TemporaryDirectory(prefix="harpq-validation-", dir=args.scratch.resolve()) as temporary:
        fixtures, oracles, headers, evidence = {}, {}, {}, {}
        for name, shape in baseline.shapes_for(False).items():
            print(f"Preparing {name} fixture", file=sys.stderr, flush=True)
            item = fixtures[name] = baseline.prepare_fixture(Path(temporary)/name, shape)
            with ChunkedContainerReader(item["path"]) as reader:
                for case, prefix, trace, mode, repeat, variant in plan:
                    if case != name or repeat or variant != "owning": continue
                    key = name, prefix, trace, mode
                    oracles[key] = baseline.expected_sequence(reader, mode, prefix, trace, warmup+iterations)
                    headers[key] = dict(schema_version=1, status="ok", acceptance_evidence=False, mode=mode,
                        trace=trace, prefix=prefix, shape=list(shape), cap=baseline.CAP,
                        gpu_budget=baseline.MODES[mode][0], ram_budget=baseline.MODES[mode][1],
                        warmup=warmup, iterations=iterations, startup_hash_bytes=reader.manifest["index"]["size"]+
                        sum(p["size"] for p in reader.manifest["packs"]), input_scheme="coordinate-v1",
                        diagnostics_enabled=False)
                evidence[name] = dict(weights_sha256=item["weights_sha256"], manifest=reader.manifest,
                    outputs=item["outputs"], packet_lengths=[dict(matrix=r.metadata["matrix_id"], stage=r.stage,
                    chunk=r.metadata["chunk_index"], logical=r.length) for r in reader.records])
        save("fixtures", evidence)
        for index, (name, prefix, trace, mode, repeat, variant) in enumerate(plan):
            item = fixtures[name]
            request = dict(mode=mode, trace=trace, prefix=prefix, warmup=warmup, iterations=iterations)
            command = [str(binaries[variant]), str(item["path"])]
            start = time.monotonic()
            native = subprocess.run(command, input=json.dumps(request)+"\n", text=True, capture_output=True, timeout=60)
            wall_ms = (time.monotonic()-start)*1000
            save(f"trial-{index:04d}", dict(command=command, request=request, variant=variant, returncode=native.returncode,
                stdout=native.stdout, stderr=native.stderr, process_wall_ms=wall_ms))
            native.check_returncode()
            data = json.loads(native.stdout)
            result = baseline.validate_trial(data, headers[name, prefix, trace, mode],
                oracles[name, prefix, trace, mode], item["outputs"], expected_validation=variant)
            if any(s.get("diagnostics", "missing") is not None for s in data["samples"]):
                raise ValueError("timing run has active or missing diagnostic availability")
            trials.append(dict(case=name, prefix=prefix, trace=trace, mode=mode, repeat=repeat, variant=variant,
                weights_sha256=item["weights_sha256"], process_wall_ms=wall_ms, **result))
            if (index+1) % 14 == 0:
                print(f"Verified {index+1}/{len(plan)}: {name} p{prefix} {trace} trial {repeat+1}", file=sys.stderr, flush=True)
    record(output, "gpu-after", snapshot, decode=False)
    baseline.require_equal(source_hashes, {p: baseline.file_hash(repo/p) for p in files})
    baseline.require_equal(binary_hashes, {str(p): baseline.file_hash(p) for p in binaries.values()})
    if record(output, "source-status-after", ["git", "status", "--porcelain"], decode=False).strip():
        raise ValueError("source changed during measurement")
    assessment = assess(trials, plan, args.smoke)
    save("summary", dict(schema_version=1, status="ok", verified=True, acceptance_evidence=False, smoke=args.smoke,
        entry_point="benchmark_validation.py", scope=__doc__, warmup=warmup, iterations=iterations,
        trials=trials, **assessment))
    save("sha256", {p.name: baseline.file_hash(p) for p in sorted(output.iterdir()) if p.is_file()})
    print(json.dumps(dict(status="ok", trials=len(trials), decision=assessment["decision"], summary=str(output/"summary.json"))))


if __name__ == "__main__":
    main()
