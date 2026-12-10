"""Command-line entry points for the portable HARP-Q reference workflow."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .engine_session import NativeEngineSession, SpeculativeEngineSession
from .gguf_tokenizer import TOKENIZER_FILENAME, GgufTokenizer, inspect_gguf_header
from .hardware import (
    basic_profile,
    collect_active_linux_report,
    collect_hardware_report,
    write_hardware_report,
)
from .integrity import ChecksumMismatchError, IntegrityError
from .model_runtime import (
    PreflightError,
    inspect_model_pack,
    plan_execution,
    query_host_resources,
    verify_model_pack,
)
from .server import create_server

_DEFAULT_RHT_SEED = 20261207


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
    try:
        import numpy as np

        numpy_version = np.__version__
    except ImportError:
        numpy_version = "not-installed"
    profile = basic_profile()
    status, reason = _gpu_bench_status(profile, arguments.native_build)
    report = {
        "harpq_version": __version__,
        "profile": profile.to_dict(),
        "numpy": numpy_version,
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
    import numpy as np

    from .synthetic import SyntheticConfig, SyntheticTransformer, prefix_error_curve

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
    import numpy as np

    from .pipeline import calibrate_matrix, write_calibrated_container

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
    from .container import open_container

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
    from .scheduler import SchedulerConfig
    from .simulation import simulate_container, write_scheduler_trace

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
    from .scheduler import replay_trace
    from .simulation import load_scheduler_trace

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
    import numpy as np

    from .symmetric_pack import write_symmetric_pack
    from .symmetric_progressive import quantize_symmetric_progressive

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
    from .symmetric_pack import SymmetricPackReader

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
    from .symmetric_pack import SymmetricPackReader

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


def _load_pack_tokenizer(pack_dir: Path, gguf_fallback: Path | None = None) -> GgufTokenizer:
    tok_path = pack_dir / TOKENIZER_FILENAME
    if tok_path.is_file():
        return GgufTokenizer.load(tok_path)
    if gguf_fallback is not None:
        tok = GgufTokenizer.from_gguf(gguf_fallback)
        tok.save(tok_path)
        return tok
    info = inspect_model_pack(pack_dir)
    if info.source_gguf and Path(info.source_gguf).is_file():
        tok = GgufTokenizer.from_gguf(info.source_gguf)
        tok.save(tok_path)
        return tok
    raise PreflightError(
        f"Tokenizer {tok_path} not found in pack directory. Export it once via:\n"
        f"  harpq pack <model.gguf> --output {pack_dir} --export-tokenizer-only"
    )


def _find_optional_artifact(candidates: Sequence[Path]) -> Path | None:
    for c in candidates:
        if c.is_file():
            return c
    return None


def _pack(arguments: argparse.Namespace) -> int:
    gguf_path = Path(arguments.gguf)
    out_dir = Path(arguments.output)
    try:
        hdr = inspect_gguf_header(gguf_path)
    except (FileNotFoundError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    if arguments.export_tokenizer_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        tok = GgufTokenizer.from_gguf(gguf_path)
        tok_path = tok.save(out_dir / TOKENIZER_FILENAME)
        report = {
            "action": "export_tokenizer_only",
            "gguf": str(gguf_path),
            "tokenizer_path": str(tok_path),
            "model_name": tok.model_name,
            "model_type": tok.model_type,
            "vocab_size": tok.vocab_size,
            "chat_style": tok.detect_chat_style(),
            "stop_token_ids": tok.stop_token_ids,
        }
        if arguments.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(
                f"Exported tokenizer ({tok.model_type}, vocab={tok.vocab_size}, chat={tok.detect_chat_style()}) -> {tok_path}"
            )
        return 0

    if not hdr.supported_for_pack:
        print(json.dumps({"error": hdr.support_note, "gguf": hdr.to_dict()}), file=sys.stderr)
        return 2

    fmt_req = arguments.format
    if fmt_req == "auto":
        target_fmt = hdr.recommended_format
    elif fmt_req == "moe":
        if hdr.architecture == "gptoss":
            target_fmt = "HQGOE001"
        elif hdr.architecture == "glm-dsa":
            target_fmt = "HQGLM001"
        else:
            target_fmt = "HQMOE001"
    elif fmt_req == "gptoss":
        target_fmt = "HQGOE001"
    elif fmt_req == "glm5":
        target_fmt = "HQGLM001"
    elif fmt_req == "dense":
        target_fmt = "HQDN0001"
    elif fmt_req == "dense-neuron":
        if hdr.hidden % 4096 != 0:
            print(
                json.dumps(
                    {"error": f"HQDN0002 requires hidden ({hdr.hidden}) divisible by 4096; use --format dense instead."}
                ),
                file=sys.stderr,
            )
            return 2
        target_fmt = "HQDN0002"
    else:
        print(json.dumps({"error": f"Unknown format {fmt_req}"}), file=sys.stderr)
        return 2

    if target_fmt in ("HQMOE001", "HQGOE001", "HQGLM001") and not hdr.is_moe:
        print(json.dumps({"error": f"{gguf_path} is a dense model ({hdr.architecture}), not MoE."}), file=sys.stderr)
        return 2
    if target_fmt in ("HQDN0001", "HQDN0002") and hdr.is_moe:
        print(
            json.dumps({"error": f"{gguf_path} is an MoE model ({hdr.architecture}, {hdr.n_experts} experts); use --format moe."}),
            file=sys.stderr,
        )
        return 2

    host = query_host_resources(out_dir)
    est_pack_gb = max(1.0, (hdr.file_size_bytes / 1e9) * 1.05)
    if host.free_disk_gb > 0 and host.free_disk_gb < est_pack_gb + 1.0:
        print(
            json.dumps(
                {
                    "error": (
                        f"Insufficient free disk space at {out_dir}: {host.free_disk_gb:.1f} GB free, "
                        f"estimated pack needs ~{est_pack_gb:.1f} GB (+1 GB margin)."
                    )
                }
            ),
            file=sys.stderr,
        )
        return 2

    repo_root = Path(__file__).resolve().parents[2]
    script_map = {
        "HQMOE001": repo_root / "scripts" / "pack_qwen3_moe_gguf_to_hqsp.py",
        "HQGOE001": repo_root / "scripts" / "pack_gptoss_moe_gguf_to_hqsp.py",
        "HQGLM001": repo_root / "scripts" / "pack_glm5_moe_gguf_to_hqsp.py",
        "HQDN0001": repo_root / "scripts" / "pack_dense_llama_gguf_to_hqsp.py",
        "HQDN0002": repo_root / "scripts" / "pack_dense_neuron_hqdn2.py",
    }
    packer_script = script_map[target_fmt]

    plan_report = {
        "action": "pack_plan" if arguments.dry_run else "pack",
        "gguf": hdr.to_dict(),
        "target_format": target_fmt,
        "output_dir": str(out_dir),
        "packer_script": str(packer_script),
        "estimated_pack_gb": round(est_pack_gb, 2),
        "free_disk_gb": round(host.free_disk_gb, 2),
    }
    if arguments.dry_run:
        print(json.dumps(plan_report, indent=2, sort_keys=True))
        return 0

    if not packer_script.is_file():
        print(json.dumps({"error": f"Packer script not found: {packer_script}"}), file=sys.stderr)
        return 2

    libggml = Path(arguments.libggml) if arguments.libggml else _find_optional_artifact(
        [
            repo_root / "build/llama.cpp/build/bin/libggml-base.so",
            Path("/work/llama.cpp/build/bin/libggml-base.so"),
            Path("/usr/local/lib/libggml-base.so"),
        ]
    )
    so_path = Path(arguments.so_path) if arguments.so_path else _find_optional_artifact(
        [
            repo_root / "build/native-cuda/native/cuda/libharpq_sym_gemv.so",
            repo_root / "build/cuda/native/cuda/libharpq_sym_gemv.so",
            Path("/tmp/harpq-build/native/cuda/libharpq_sym_gemv.so"),
        ]
    )
    need_libggml = target_fmt != "HQGOE001"
    if (need_libggml and libggml is None) or so_path is None:
        print(
            json.dumps(
                {
                    "error": (
                        "GPU packing requires libharpq_sym_gemv.so"
                        + (" and libggml-base.so" if need_libggml else "")
                        + ". Pass --so-path PATH"
                        + (" and --libggml PATH" if need_libggml else "")
                        + " (or use --export-tokenizer-only / --dry-run)."
                    )
                }
            ),
            file=sys.stderr,
        )
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(packer_script),
        "--gguf",
        str(gguf_path),
        "--so-path",
        str(so_path),
        "--out-dir",
        str(out_dir),
    ]
    if need_libggml:
        cmd.extend(["--libggml", str(libggml)])
    if target_fmt == "HQDN0002" and arguments.reuse_emb_from:
        cmd.extend(["--reuse-emb-from", str(arguments.reuse_emb_from)])
    rc = subprocess.call(cmd)
    if rc != 0:
        return rc

    tok = GgufTokenizer.from_gguf(gguf_path)
    tok_path = tok.save(out_dir / TOKENIZER_FILENAME)
    plan_report["tokenizer_path"] = str(tok_path)
    if arguments.json:
        print(json.dumps(plan_report, indent=2, sort_keys=True))
    else:
        print(f"HARP-Q pack ready: {out_dir} ({target_fmt}, tokenizer saved -> {tok_path.name})")
    return 0


def _model_inspect(arguments: argparse.Namespace) -> int:
    try:
        info = inspect_model_pack(arguments.pack_dir)
        host = query_host_resources(info.pack_dir)
        plan = plan_execution(
            info.pack_dir,
            vram_budget=arguments.vram,
            max_seq=arguments.max_seq,
            mode=arguments.mode,
            prefix=arguments.prefix,
            spec_mode=arguments.spec_mode,
            active_frac=arguments.active_frac,
            native_build=arguments.native_build,
            host=host,
            require_binary=False,
        )
    except (FileNotFoundError, PreflightError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    payload = {
        "pack": info.to_dict(),
        "host": host.to_dict(),
        "execution_plan": plan.to_dict(),
    }
    if arguments.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"Model:        {info.model_name} ({info.format})")
        print(
            f"Geometry:     {info.n_layers}L | hidden={info.hidden} | inter={info.inter} | "
            f"heads={info.n_heads}:{info.n_kv_heads} | vocab={info.vocab}"
            + (f" | experts={info.n_experts} (top-{info.top_k})" if info.n_experts else "")
        )
        print(f"Disk pack:    {info.disk_bytes / 1e9:.2f} GB | tokenizer={'ready' if info.has_tokenizer else 'MISSING'}")
        print(
            f"Small-PC mem: min VRAM ~{info.min_vram_gb:.2f} GB | recommended ~{info.recommended_vram_gb:.2f} GB | "
            f"Host RAM ~{info.estimated_host_rss_gb:.2f} GB"
        )
        print(
            f"Planned run:  mode={plan.engine_mode} | budget={plan.vram_budget_gb:.2f} GB VRAM | "
            f"max_seq={plan.max_seq} (KV={plan.estimated_kv_gb:.2f} GB) | "
            f"est SSD={plan.estimated_ssd_gb_per_tok:.2f} GB/tok"
        )
        print(f"Native bin:   {plan.binary_path if plan.binary_path else f'NOT FOUND ({plan.binary_name})'}")
        for w in plan.warnings:
            print(f"Warning:      {w}")
    return 0


def _model_verify(arguments: argparse.Namespace) -> int:
    try:
        report = verify_model_pack(
            arguments.pack_dir,
            deep=arguments.deep,
            sample_count=arguments.sample,
            native_build=arguments.native_build,
        )
    except (FileNotFoundError, PreflightError, ValueError) as exc:
        print(json.dumps({"verified": False, "error": str(exc)}), file=sys.stderr)
        return 1

    if arguments.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        status = "VERIFIED" if report.verified else "FAILED"
        print(
            f"[{status}] {report.format} @ {report.pack_dir} | "
            f"trunk_sections={report.trunk_sections_checked} | packets={report.packets_checked}"
            + (f" | neurons={report.neurons_checked}" if report.neurons_checked else "")
            + (" (deep)" if report.deep else " (sampled)")
        )
        for w in report.warnings:
            print(f"  warning: {w}")
        for err in report.errors:
            print(f"  error:   {err}", file=sys.stderr)
    return 0 if report.verified else 1


def _build_session_from_args(arguments: argparse.Namespace) -> NativeEngineSession | SpeculativeEngineSession:
    plan = plan_execution(
        arguments.pack_dir,
        vram_budget=arguments.vram,
        max_seq=arguments.max_seq,
        mode=arguments.mode,
        prefix=getattr(arguments, "prefix", None),
        spec_mode=getattr(arguments, "spec_mode", "none"),
        spec_k=getattr(arguments, "spec_k", 12),
        active_frac=getattr(arguments, "active_frac", 0.4),
        protect_ends=getattr(arguments, "protect_ends", 4),
        max_gap=getattr(arguments, "max_gap", 1),
        native_build=arguments.native_build,
        require_binary=True,
    )
    tok = _load_pack_tokenizer(plan.pack_info.pack_dir, gguf_fallback=getattr(arguments, "gguf", None))
    draft_pack = getattr(arguments, "draft_pack", None)
    if draft_pack is not None:
        draft_plan = plan_execution(
            draft_pack,
            vram_budget=getattr(arguments, "draft_vram", "auto"),
            max_seq=arguments.max_seq,
            prefix=getattr(arguments, "draft_prefix", None),
            native_build=arguments.native_build,
            require_binary=True,
        )
        draft_tok = _load_pack_tokenizer(draft_plan.pack_info.pack_dir)
        return SpeculativeEngineSession(
            plan,
            draft_plan,
            tok,
            draft_tok,
            draft_k=getattr(arguments, "draft_k", 8),
        )
    return NativeEngineSession(plan, tok)


def _run_model(arguments: argparse.Namespace) -> int:
    try:
        session = _build_session_from_args(arguments)
    except (FileNotFoundError, PreflightError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    prompt = arguments.prompt
    if arguments.chat:
        msgs: list[dict[str, str]] = []
        if arguments.system:
            msgs.append({"role": "system", "content": arguments.system})
        msgs.append({"role": "user", "content": prompt})
        prompt_text = session.tokenizer.format_chat_prompt(msgs)
    else:
        prompt_text = prompt

    use_spec_k = arguments.draft_k if getattr(arguments, "draft_pack", None) else arguments.spec_k
    with session:
        if arguments.json:
            res = session.generate(
                prompt_text=prompt_text,
                max_tokens=arguments.max_tokens,
                spec_mode=arguments.spec_mode,
                spec_k=use_spec_k,
            )
            payload = {
                "model": session.plan.pack_info.model_name,
                "format": session.plan.pack_info.format,
                "engine_mode": session.plan.engine_mode,
                "result": res.to_dict(),
                "telemetry": session.telemetry(),
            }
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0

        final_res = None
        for delta, res in session.generate_stream(
            prompt_text=prompt_text,
            max_tokens=arguments.max_tokens,
            spec_mode=arguments.spec_mode,
            spec_k=use_spec_k,
        ):
            if delta:
                sys.stdout.write(delta)
                sys.stdout.flush()
            if res is not None:
                final_res = res
        sys.stdout.write("\n")
        sys.stdout.flush()
        if final_res is not None:
            print(
                f"[HARP-Q {session.plan.pack_info.format} {session.plan.engine_mode}] "
                f"{final_res.steady_tok_s:.2f} tok/s | TTFT {final_res.ttft_ms:.1f} ms | "
                f"VRAM {final_res.gpu_vram_used_gb:.2f} GB | Host RAM {final_res.host_peak_rss_gb:.3f} GB | "
                f"SSD {final_res.steady_odirect_gb_per_tok:.3f} GB/tok | "
                f"tokens {final_res.prompt_tokens}+{final_res.completion_tokens} ({final_res.finish_reason})",
                file=sys.stderr,
            )
    return 0


def _chat_model(arguments: argparse.Namespace) -> int:
    try:
        session = _build_session_from_args(arguments)
    except (FileNotFoundError, PreflightError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    messages: list[dict[str, str]] = []
    if arguments.system:
        messages.append({"role": "system", "content": arguments.system})

    with session:
        tel = session.telemetry()
        print(
            f"HARP-Q chat ready: {tel['model_name']} ({tel['format']}, mode={tel['engine_mode']}) | "
            f"VRAM {tel['gpu_vram_used_gb']:.2f} GB | Host RAM {tel['host_peak_rss_gb']:.3f} GB | "
            f"boot {tel['cold_boot_ms']:.0f} ms",
            file=sys.stderr,
        )
        print("Commands: /stats, /clear, /exit", file=sys.stderr)
        while True:
            try:
                user_line = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("", file=sys.stderr)
                break
            if not user_line:
                continue
            if user_line in ("/exit", "/quit"):
                break
            if user_line == "/clear":
                messages = [{"role": "system", "content": arguments.system}] if arguments.system else []
                print("[Conversation cleared]", file=sys.stderr)
                continue
            if user_line == "/stats":
                print(json.dumps(session.telemetry(), indent=2), file=sys.stderr)
                continue

            messages.append({"role": "user", "content": user_line})
            prompt_text = session.tokenizer.format_chat_prompt(messages)
            sys.stdout.write("Assistant> ")
            sys.stdout.flush()
            final_res = None
            use_spec_k = arguments.draft_k if getattr(arguments, "draft_pack", None) else arguments.spec_k
            for delta, res in session.generate_stream(
                prompt_text=prompt_text,
                max_tokens=arguments.max_tokens,
                spec_mode=arguments.spec_mode,
                spec_k=use_spec_k,
            ):
                if delta:
                    sys.stdout.write(delta)
                    sys.stdout.flush()
                if res is not None:
                    final_res = res
            sys.stdout.write("\n")
            sys.stdout.flush()
            if final_res is not None:
                messages.append({"role": "assistant", "content": final_res.text})
                print(
                    f"  [{final_res.steady_tok_s:.2f} tok/s | TTFT {final_res.ttft_ms:.0f} ms | "
                    f"VRAM {final_res.gpu_vram_used_gb:.2f} GB | RAM {final_res.host_peak_rss_gb:.3f} GB | "
                    f"SSD {final_res.steady_odirect_gb_per_tok:.3f} GB/tok]",
                    file=sys.stderr,
                )
    return 0


def _serve_model(arguments: argparse.Namespace) -> int:
    try:
        session = _build_session_from_args(arguments)
    except (FileNotFoundError, PreflightError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    with session:
        tel = session.telemetry()
        httpd = create_server(arguments.host, arguments.port, session)
        actual_host, actual_port = httpd.server_address[:2]
        print(
            f"HARP-Q OpenAI-compatible server listening on http://{actual_host}:{actual_port}\n"
            f"  Model:     {tel['model_name']} ({tel['format']}, mode={tel['engine_mode']})\n"
            f"  Memory:    VRAM {tel['gpu_vram_used_gb']:.2f} GB | Host RAM {tel['host_peak_rss_gb']:.3f} GB "
            f"(combined {tel['combined_vram_plus_ram_gb']:.2f} GB)\n"
            f"  Endpoints: GET /health | GET /v1/models | GET /v1/harpq/telemetry | "
            f"POST /v1/chat/completions | POST /v1/completions",
            flush=True,
        )
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()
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
    sym_pack.add_argument("--seed", type=int, default=_DEFAULT_RHT_SEED)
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

    # --- Unified Small-PC Product Workflow (S7) ---
    pack_cmd = subparsers.add_parser(
        "pack",
        help="pack a GGUF model into a 4096B-aligned HARP-Q small-PC streaming pack + portable tokenizer",
    )
    pack_cmd.add_argument("gguf", help="path to source .gguf model file")
    pack_cmd.add_argument("--output", "-o", required=True, help="output HARP-Q pack directory")
    pack_cmd.add_argument("--format", choices=("auto", "moe", "gptoss", "glm5", "dense", "dense-neuron"), default="auto")
    pack_cmd.add_argument("--reuse-emb-from", type=Path, help="optional existing pack dir to reuse embeddings (HQDN0002)")
    pack_cmd.add_argument("--libggml", type=Path, help="path to libggml-base.so for GPU packing")
    pack_cmd.add_argument("--so-path", type=Path, help="path to libharpq_sym_gemv.so for GPU packing")
    pack_cmd.add_argument(
        "--export-tokenizer-only",
        action="store_true",
        help="only extract and write tokenizer.hqtok.json into --output without repacking weights",
    )
    pack_cmd.add_argument("--dry-run", action="store_true", help="inspect GGUF and print pack plan without running packer")
    pack_cmd.add_argument("--json", action="store_true", help="emit JSON output")
    pack_cmd.set_defaults(handler=_pack)

    minspect = subparsers.add_parser(
        "model-inspect",
        help="inspect a HARP-Q streaming model pack (HQMOE001/HQDN0001/HQDN0002) and preview VRAM/RAM plan",
    )
    minspect.add_argument("pack_dir", help="HARP-Q model pack directory")
    minspect.add_argument("--vram", default="auto", help="VRAM budget (e.g. 4G, 8G, 12G, 16G, auto)")
    minspect.add_argument("--max-seq", type=int, default=2048, help="context length for KV cache budget")
    minspect.add_argument("--mode", default="auto", help="engine mode override (e.g. resident_p2, prog_p1_hot_p2, paged_p2)")
    minspect.add_argument("--prefix", type=int, choices=(1, 2), default=None, help="dense prefix override (1 or 2)")
    minspect.add_argument("--spec-mode", choices=("none", "lookup"), default="none")
    minspect.add_argument("--active-frac", type=float, default=0.4, help="HQDN0002 active neuron fraction")
    minspect.add_argument("--native-build", type=Path, help="directory containing compiled HARP-Q CUDA binaries")
    minspect.add_argument("--json", action="store_true", help="emit JSON output")
    minspect.set_defaults(handler=_model_inspect)

    mverify = subparsers.add_parser(
        "model-verify",
        help="verify magic headers, 4096B sector alignment, and CRC32C integrity of a HARP-Q model pack",
    )
    mverify.add_argument("pack_dir", help="HARP-Q model pack directory")
    mverify.add_argument("--deep", action="store_true", help="exhaustively verify every packet and neuron on disk")
    mverify.add_argument("--sample", type=int, default=8, help="sampled packet count when --deep is not set")
    mverify.add_argument("--native-build", type=Path, help="optional build dir with libharpq_sym_gemv.so for SSE4.2 CRC32C")
    mverify.add_argument("--json", action="store_true", help="emit JSON output")
    mverify.set_defaults(handler=_model_verify)

    def _add_runtime_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("pack_dir", help="HARP-Q model pack directory")
        p.add_argument("--vram", default="auto", help="VRAM budget (e.g. 4G, 8G, 12G, 16G, auto)")
        p.add_argument("--max-seq", type=int, default=2048, help="maximum sequence context length")
        p.add_argument("--mode", default="auto", help="engine mode override")
        p.add_argument("--prefix", type=int, choices=(1, 2), default=None, help="dense prefix (1 or 2)")
        p.add_argument("--spec-mode", choices=("none", "lookup"), default="none", help="lossless speculative lookup")
        p.add_argument("--spec-k", type=int, default=12, help="speculative lookup draft length")
        p.add_argument("--active-frac", type=float, default=0.4, help="HQDN0002 active neuron fraction")
        p.add_argument("--protect-ends", type=int, default=4, help="HQDN0002 dense end layers")
        p.add_argument("--max-gap", type=int, default=1, help="HQDN0002 io_uring coalescing gap")
        p.add_argument("--gguf", type=Path, help="optional GGUF path to extract tokenizer if missing from pack")
        p.add_argument("--native-build", type=Path, help="directory containing compiled HARP-Q CUDA binaries")
        p.add_argument("--draft-pack", type=Path, default=None, help="optional small resident HQDN0001 draft pack for 100%% lossless open-ended speculative decoding")
        p.add_argument("--draft-k", type=int, default=8, help="tokens drafted per target verification pass (with --draft-pack)")
        p.add_argument("--draft-vram", default="auto", help="VRAM budget for draft pack (e.g. 2G, 5G, auto)")
        p.add_argument("--draft-prefix", type=int, choices=(1, 2), default=None, help="draft precision prefix override (1=2-bit, 2=4-bit)")

    run_cmd = subparsers.add_parser("run", help="run a single prompt against a HARP-Q small-PC model pack")
    _add_runtime_args(run_cmd)
    run_cmd.add_argument("--prompt", "-p", required=True, help="input prompt text")
    run_cmd.add_argument("--max-tokens", "-n", type=int, default=128, help="maximum generated tokens")
    run_cmd.add_argument("--chat", action="store_true", help="wrap prompt in the model's native chat template")
    run_cmd.add_argument("--system", default="", help="optional system prompt (used with --chat)")
    run_cmd.add_argument("--json", action="store_true", help="emit JSON response + metrics")
    run_cmd.set_defaults(handler=_run_model)

    chat_cmd = subparsers.add_parser("chat", help="start an interactive warm terminal chat with a HARP-Q model pack")
    _add_runtime_args(chat_cmd)
    chat_cmd.add_argument("--max-tokens", "-n", type=int, default=256, help="maximum generated tokens per turn")
    chat_cmd.add_argument("--system", default="", help="optional system prompt")
    chat_cmd.set_defaults(handler=_chat_model)

    serve_cmd = subparsers.add_parser(
        "serve",
        help="start an OpenAI-compatible HTTP/SSE API server backed by a warm HARP-Q CUDA engine",
    )
    _add_runtime_args(serve_cmd)
    serve_cmd.add_argument("--host", default="127.0.0.1", help="bind host address")
    serve_cmd.add_argument("--port", type=int, default=8080, help="bind TCP port")
    serve_cmd.set_defaults(handler=_serve_model)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    return int(arguments.handler(arguments))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
