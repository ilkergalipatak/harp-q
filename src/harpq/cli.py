"""Command-line entry points for the portable HARP-Q reference workflow."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from . import __version__
from .container import open_container
from .hardware import (
    basic_profile,
    collect_active_linux_report,
    collect_hardware_report,
    write_hardware_report,
)
from .hadamard_rotation import DEFAULT_RHT_SEED
from .integrity import ChecksumMismatchError, IntegrityError
from .pipeline import calibrate_matrix, write_calibrated_container
from .scheduler import SchedulerConfig, replay_trace
from .simulation import load_scheduler_trace, simulate_container, write_scheduler_trace
from .symmetric_pack import SymmetricPackReader, write_symmetric_pack
from .symmetric_progressive import quantize_symmetric_progressive
from .synthetic import SyntheticConfig, SyntheticTransformer, prefix_error_curve


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _gpu_bench_status(profile, build: Path | None) -> tuple[str, str]:
    if profile.platform.split()[0] != "Linux":
        return "non-linux", "the native NVIDIA benchmarks target Linux"
    if not profile.cuda_available:
        return "no-cuda-device", "the CUDA driver probe did not enumerate a device in this process"
    if build is None:
        return "build-not-inspected", "CUDA device visible; pass --native-build DIR to inspect the benchmark build"
    cache = build / "CMakeCache.txt"
    try:
        flags = set(cache.read_text(encoding="utf-8").splitlines())
    except (OSError, UnicodeError):
        return "build-not-ready", "cannot read CMakeCache.txt in the supplied native build"
    if not {"HARPQ_ENABLE_CUDA:STRING=ON", "CMAKE_BUILD_TYPE:STRING=Release"} <= flags:
        return "build-not-ready", "the supplied build must specify CUDA=ON and Release"
    for name in ("harpq_gemv_benchmark", "harpq_h2d_benchmark"):
        program = build / "native" / "cuda" / name
        if not program.is_file() or not os.access(program, os.X_OK):
            return "build-not-ready", f"benchmark missing or not executable: {name}"
    return "ready-to-run", "device visible and Release GEMV/H2D executables present; no benchmark was run"


def _doctor(arguments: argparse.Namespace) -> int:
    profile = basic_profile()
    status, reason = _gpu_bench_status(profile, arguments.native_build)
    report = {
        "harpq_version": __version__,
        "profile": profile.to_dict(),
        "numpy": np.__version__,
        "reference_tests_supported": True,
        "cuda_driver_device_available": profile.cuda_available,
        "nvidia_performance_tests_supported": status == "ready-to-run",
        "nvidia_performance_tests_reason": reason,
        "native_gpu_bench_status": status,
        "benchmarks_executed": False,
    }
    if arguments.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        profile = report["profile"]
        print(f"HARP-Q {report['harpq_version']}")
        print(f"Host: {profile['platform']} ({profile['machine']})")
        print(f"Python/NumPy: {profile['python']} / {report['numpy']}")
        print(f"CUDA visible: {profile['cuda_available']}")
        print(f"io_uring visible: {profile['io_uring_available']}")
        print(f"Native GPU microbenchmarks: {status} ({reason})")
    return 0


def _profile(arguments: argparse.Namespace) -> int:
    if arguments.active and not arguments.scratch:
        raise ValueError("--active requires an explicit --scratch directory")
    if arguments.output:
        destination = write_hardware_report(
            arguments.output,
            active_scratch=arguments.scratch if arguments.active else None,
        )
        print(destination)
    else:
        report = (
            collect_active_linux_report(arguments.scratch)
            if arguments.active
            else collect_hardware_report()
        )
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _demo(arguments: argparse.Namespace) -> int:
    output = Path(arguments.output)
    config = SyntheticConfig(seed=arguments.seed)
    dense = SyntheticTransformer.random(config)
    quantized = dense.quantize()
    tokens = np.array([1, 5, 2, 9, 4, 3], dtype=np.int64)
    errors = prefix_error_curve(dense, quantized, tokens)
    for prefix in range(1, quantized.stage_count + 1):
        logits = quantized.forward(tokens, prefix=prefix)
        if not np.all(np.isfinite(logits)):
            raise RuntimeError(f"non-finite output at prefix {prefix}")

    summary = {
        "schema_version": 1,
        "purpose": "functional reference only; not an NVIDIA performance result",
        "seed": arguments.seed,
        "tile_shape": [128, 128],
        "group_size": 128,
        "stage_bits": [2, 2, 2, 2],
        "payload_bytes": quantized.payload_bytes,
        "prefix_logits_mse": list(errors),
        "all_prefixes_finite": True,
    }
    _write_json(output / "demo-summary.json", summary)
    _write_json(output / "hardware.json", collect_hardware_report())
    print(output / "demo-summary.json")
    return 0


def _quantize(arguments: argparse.Namespace) -> int:
    weights = np.load(arguments.weights, allow_pickle=False)
    activations = np.load(arguments.activations, allow_pickle=False)
    calibrated = calibrate_matrix(
        arguments.matrix_id,
        weights,
        activations,
        tile_shape=(arguments.tile_rows, arguments.tile_columns),
        group_size=arguments.group_size,
        stage_count=arguments.stages,
        include_output_kl=arguments.output_kl,
    )
    manifest = write_calibrated_container(
        arguments.output,
        [calibrated],
        metadata={"source": "harpq quantize"},
    )
    result = {
        "container": str(Path(arguments.output)),
        "manifest": manifest.to_dict(),
        "distortion": calibrated.distortion.as_dict(),
        "payload_bytes": calibrated.quantized.payload_bytes,
    }
    if arguments.report:
        _write_json(Path(arguments.report), result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _inspect(arguments: argparse.Namespace) -> int:
    with open_container(arguments.container, verify=not arguments.skip_sha256) as reader:
        result = {
            "manifest": reader.manifest.to_dict(),
            "available_packet_ids": list(reader.available_packet_ids),
            "unavailable_packet_ids": list(reader.unavailable_packet_ids),
            "records": [record.to_dict() for record in reader],
        }
        if arguments.verify_payloads:
            reader.verify_all_payloads()
            result["payload_crc32c"] = "verified"
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _simulate(arguments: argparse.Namespace) -> int:
    config = SchedulerConfig(
        capacity_bytes=arguments.capacity_bytes,
        bandwidth_bytes_per_us=arguments.bandwidth_bytes_per_us,
        fixed_read_latency_us=arguments.fixed_read_latency_us,
        min_residency_tokens=arguments.min_residency_tokens,
        hysteresis=arguments.hysteresis,
    )
    trace = simulate_container(
        arguments.container,
        config,
        token_count=arguments.tokens,
        deadline_us=arguments.deadline_us,
        metric=arguments.metric,
    )
    if arguments.output:
        print(write_scheduler_trace(arguments.output, trace))
    else:
        print(trace.to_json(indent=2))
    return 0


def _replay(arguments: argparse.Namespace) -> int:
    trace = load_scheduler_trace(arguments.trace)
    decisions = replay_trace(trace, verify=True)
    result = {
        "verified": True,
        "events": len(decisions),
        "final_decision": decisions[-1].to_dict() if decisions else None,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _sym_pack(arguments: argparse.Namespace) -> int:
    weights_path = Path(arguments.weights)
    if not weights_path.is_file():
        print(json.dumps({"error": f"weights file not found: {weights_path}"}), file=sys.stderr)
        return 2
    weights = np.load(weights_path, allow_pickle=False)
    if weights.ndim != 2 or not weights.size or not np.isfinite(weights).all():
        print(json.dumps({"error": "weights must be a finite non-empty 2-D array"}), file=sys.stderr)
        return 2
    quantized = quantize_symmetric_progressive(
        weights,
        mode=arguments.mode,
        rotated=not arguments.no_rotate,
        seed=arguments.seed,
        stage_count=arguments.stages,
    )
    manifest = write_symmetric_pack(
        arguments.output,
        {arguments.matrix_id: quantized},
        metadata={"source": "harpq sym-pack"},
    )
    n_weights = int(weights.size)
    bpw_by_prefix = {
        f"p{p}": round(quantized.prefix_payload_bytes(p) * 8.0 / n_weights, 4)
        for p in range(1, quantized.stage_count + 1)
    }
    result = {
        "format": manifest["format"],
        "pack_dir": str(Path(arguments.output)),
        "matrix_id": arguments.matrix_id,
        "shape": list(quantized.original_shape),
        "mode": quantized.mode,
        "rotated": quantized.rotated,
        "stages": quantized.stage_count,
        "bpw_by_prefix": bpw_by_prefix,
        "stage_file_bytes": manifest["stage_file_bytes"],
        "index_sha256": manifest["index_sha256"],
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _sym_inspect(arguments: argparse.Namespace) -> int:
    pack_dir = Path(arguments.pack_dir)
    reader = SymmetricPackReader(pack_dir, use_odirect=False)
    present_files = {
        name: (pack_dir / name).stat().st_size
        for name in reader.manifest["stage_files"]
        if (pack_dir / name).is_file()
    }
    missing_files = [
        name for name in reader.manifest["stage_files"] if not (pack_dir / name).is_file()
    ]
    total_weights = sum(
        int(m["original_shape"][0]) * int(m["original_shape"][1])
        for m in reader.manifest["matrices"].values()
    )
    result = {
        "format": reader.manifest["format"],
        "version": reader.manifest["version"],
        "alignment": reader.manifest["alignment"],
        "matrix_count": reader.manifest["matrix_count"],
        "total_weights": total_weights,
        "bf16_reference_bytes": total_weights * 2,
        "present_stage_files": present_files,
        "missing_stage_files": missing_files,
        "index_sha256": reader.manifest["index_sha256"],
        "matrices": reader.manifest["matrices"],
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _sym_verify(arguments: argparse.Namespace) -> int:
    pack_dir = Path(arguments.pack_dir)
    try:
        reader = SymmetricPackReader(pack_dir, use_odirect=arguments.odirect)
    except (FileNotFoundError, IntegrityError, ChecksumMismatchError, KeyError, json.JSONDecodeError) as exc:
        print(json.dumps({"verified": False, "error": str(exc)}), file=sys.stderr)
        return 1

    reports = []
    for name in reader.matrix_names:
        try:
            _, rep = reader.load_matrix(
                name,
                requested_prefix=arguments.prefix,
                strict=not arguments.resilient,
            )
        except (FileNotFoundError, IntegrityError, ChecksumMismatchError) as exc:
            print(json.dumps({"verified": False, "matrix": name, "error": str(exc)}), file=sys.stderr)
            return 1
        reports.append(
            {
                "matrix": rep.matrix_name,
                "requested_prefix": rep.requested_prefix,
                "achieved_prefix": rep.achieved_prefix,
                "disk_bytes_read": rep.disk_bytes_read,
                "payload_bytes_read": rep.payload_bytes_read,
                "read_calls": rep.read_calls,
                "used_odirect": rep.used_odirect,
                "rejected_stages": [[s, msg] for s, msg in rep.rejected_stages],
            }
        )
    print(json.dumps({"verified": True, "matrices": reports}, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harpq",
        description="HARP-Q deterministic CPU reference tools",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="show host capabilities")
    doctor.add_argument("--json", action="store_true", help="emit machine-readable output")
    doctor.add_argument("--native-build", type=Path, help="inspect an explicit Release CUDA build without running it")
    doctor.set_defaults(handler=_doctor)

    profile = subparsers.add_parser("profile-host", help="capture a handoff hardware profile")
    profile.add_argument("--output", help="write JSON to this path")
    profile.add_argument(
        "--active",
        action="store_true",
        help="run bounded RAM, fio/O_DIRECT, and CUDA sample probes (Linux only)",
    )
    profile.add_argument(
        "--scratch",
        help="existing filesystem directory for the temporary 256 MiB fio probe",
    )
    profile.set_defaults(handler=_profile)

    demo = subparsers.add_parser("demo", help="run a small progressive-prefix correctness demo")
    demo.add_argument("--output", default="artifacts/demo", help="artifact directory")
    demo.add_argument("--seed", type=int, default=7)
    demo.set_defaults(handler=_demo)

    quantize = subparsers.add_parser(
        "quantize",
        help="quantize one .npy linear weight matrix and write a HARP-Q container",
    )
    quantize.add_argument("--weights", required=True, help="2-D .npy weight matrix")
    quantize.add_argument("--activations", required=True, help="calibration .npy array")
    quantize.add_argument("--output", required=True, help="new container directory")
    quantize.add_argument("--matrix-id", default="linear.weight")
    quantize.add_argument("--tile-rows", type=int, default=128)
    quantize.add_argument("--tile-columns", type=int, default=128)
    quantize.add_argument("--group-size", type=int, default=128)
    quantize.add_argument("--stages", type=int, default=4)
    quantize.add_argument("--output-kl", action="store_true")
    quantize.add_argument("--report", help="optional JSON report path")
    quantize.set_defaults(handler=_quantize)

    inspect = subparsers.add_parser("inspect", help="inspect and verify a HARP-Q container")
    inspect.add_argument("container")
    inspect.add_argument("--skip-sha256", action="store_true")
    inspect.add_argument("--verify-payloads", action="store_true")
    inspect.set_defaults(handler=_inspect)

    simulate = subparsers.add_parser(
        "simulate",
        help="run cache/deadline scheduling against a calibrated container",
    )
    simulate.add_argument("container")
    simulate.add_argument("--capacity-bytes", type=int, required=True)
    simulate.add_argument("--tokens", type=int, default=8)
    simulate.add_argument("--deadline-us", type=float, default=5000.0)
    simulate.add_argument("--bandwidth-bytes-per-us", type=float, default=7000.0)
    simulate.add_argument("--fixed-read-latency-us", type=float, default=0.0)
    simulate.add_argument("--min-residency-tokens", type=int, default=8)
    simulate.add_argument("--hysteresis", type=float, default=0.15)
    simulate.add_argument("--metric", default="activation_mse")
    simulate.add_argument("--output", help="write the deterministic trace JSON")
    simulate.set_defaults(handler=_simulate)

    replay = subparsers.add_parser("replay", help="verify a deterministic scheduler trace")
    replay.add_argument("trace")
    replay.set_defaults(handler=_replay)

    sym_pack = subparsers.add_parser(
        "sym-pack",
        help="quantize one or more .npy weight matrices into an HQSP0001 aligned progressive pack",
    )
    sym_pack.add_argument("--weights", required=True, help="2-D .npy weight matrix file")
    sym_pack.add_argument("--matrix-id", default="linear.weight", help="logical tensor name")
    sym_pack.add_argument("--output", required=True, help="output HQSP0001 pack directory")
    sym_pack.add_argument("--mode", choices=("nested", "clipped_nested", "adaptive"), default="nested")
    sym_pack.add_argument("--no-rotate", action="store_true", help="disable RHT-128 input rotation")
    sym_pack.add_argument("--seed", type=int, default=DEFAULT_RHT_SEED)
    sym_pack.add_argument("--stages", type=int, default=4, choices=(1, 2, 3, 4))
    sym_pack.set_defaults(handler=_sym_pack)

    sym_inspect = subparsers.add_parser(
        "sym-inspect",
        help="inspect an HQSP0001 symmetric progressive pack and report stage footprints",
    )
    sym_inspect.add_argument("pack_dir")
    sym_inspect.set_defaults(handler=_sym_inspect)

    sym_verify = subparsers.add_parser(
        "sym-verify",
        help="verify index SHA-256, 4096B alignment, CRC32C, and parent bindings in an HQSP0001 pack",
    )
    sym_verify.add_argument("pack_dir")
    sym_verify.add_argument("--prefix", type=int, default=4, choices=(1, 2, 3, 4))
    sym_verify.add_argument("--odirect", action="store_true", help="use Linux O_DIRECT aligned preadv")
    sym_verify.add_argument(
        "--resilient",
        action="store_true",
        help="fall back cleanly when optional residual stages are absent or corrupt",
    )
    sym_verify.set_defaults(handler=_sym_verify)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    return int(arguments.handler(arguments))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
