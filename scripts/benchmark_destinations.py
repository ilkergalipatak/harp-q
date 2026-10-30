#!/usr/bin/env python3
"""Bounded serial CUDA destination diagnostic; no SSD, compute or runtime-pool claim."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

METRICS = ("mean_transaction_us", "p50_transaction_us", "p95_transaction_us",
           "mean_allocation_us", "mean_copy_wait_us", "mean_free_us")


def validate_and_summarize(data: dict, *, smoke: bool) -> dict:
    if (not isinstance(data, dict) or data.get("status") != "ok" or
            data.get("verified") is not True or data.get("acceptance_evidence") is not False or
            data.get("smoke") is not smoke):
        raise ValueError("unverified, skipped or mis-scoped destination result")
    sizes = [65536] if smoke else [65536, 262144, 1048576]
    expected = [(mode, size, repeat) for repeat in range(1 if smoke else 5)
                for size in (sizes if repeat % 2 == 0 else reversed(sizes))
                for mode in (("fresh", "reuse") if repeat % 2 == 0 else ("reuse", "fresh"))]
    rows = data.get("results")
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("missing or extra destination trial")
    groups: dict[str, list[dict]] = {}
    for row, (mode, size, repeat) in zip(rows, expected):
        iterations = 2 if smoke else 268435456 // size
        counts = {"payload_bytes": size, "repeat": repeat, "iterations": iterations,
                  "warmup": 1 if smoke else 16777216 // size, "verified_bytes": 2 * size,
                  "timed_allocations": iterations if mode == "fresh" else 0,
                  "timed_frees": iterations if mode == "fresh" else 0}
        if (not isinstance(row, dict) or row.get("mode") != mode or
                any(type(row.get(k)) is not int or row[k] != v for k, v in counts.items())):
            raise ValueError("wrong mode/order/volume/allocation accounting")
        for key in METRICS:
            value = row.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("invalid destination timing")
        if (any(row[k] <= 0 for k in METRICS[:3]) or row["mean_copy_wait_us"] <= 0 or
                row["p95_transaction_us"] < row["p50_transaction_us"] or
                sum(row[k] for k in METRICS[3:]) > row["mean_transaction_us"] + 1e-6 or
                (mode == "reuse" and (row["mean_allocation_us"] != 0 or row["mean_free_us"] != 0))):
            raise ValueError("inconsistent timing or hidden reuse allocation")
        groups.setdefault(f"{mode}-{size}", []).append(row)
    return {key: {metric: {"median": statistics.median(r[metric] for r in rows),
                           "min": min(r[metric] for r in rows),
                           "max": max(r[metric] for r in rows), "repeats": len(rows)}
                  for metric in METRICS} for key, rows in groups.items()}


def main() -> None:
    # Reuse the transfer runner's bounded command recorder; pure validation needs no GPU tooling.
    from benchmark_transfers import record

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new evidence directory")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    binary = args.build.resolve() / "native/cuda/harpq_destination_benchmark"
    if sys.platform != "linux" or not binary.is_file():
        parser.error("requires Linux and a CUDA-enabled destination benchmark build")
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output.resolve()
    snapshot = ["nvidia-smi", "--query-gpu=name,driver_version,memory.used,utilization.gpu,"
                "temperature.gpu,pstate,clocks.sm,clocks.mem,pcie.link.gen.current,"
                "pcie.link.width.current", "--format=csv"]
    record(output, "gpu-before", snapshot, decode=False)
    record(output, "source", ["git", "rev-parse", "HEAD"], decode=False)
    record(output, "source-status", ["git", "status", "--porcelain"], decode=False)
    (output / "binary-sha256.json").write_text(json.dumps({
        str(binary): hashlib.sha256(binary.read_bytes()).hexdigest()
    }, indent=2) + "\n", encoding="utf-8")
    if args.smoke:
        try:
            record(output, "invalid-arguments", [str(binary), "--iterations", "999999"], decode=False)
        except subprocess.CalledProcessError as error:
            if error.returncode != 1 or "usage:" not in error.stderr:
                raise
        else:
            raise ValueError("unbounded arguments accepted")
    data = record(output, "native", [str(binary), *(["--smoke"] if args.smoke else [])])
    summary = {"scope": __doc__, "smoke": args.smoke, "acceptance_evidence": False,
               "results": validate_and_summarize(data, smoke=args.smoke)}
    record(output, "gpu-after", snapshot, decode=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.glob("*.json"))}
    (output / "sha256.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
