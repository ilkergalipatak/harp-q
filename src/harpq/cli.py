"""Command-line interface for HARP-Q: pack, inspect, verify, run, chat, and serve LLMs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .engine_session import MultiGpuReplicaSession, NativeEngineSession, SpeculativeEngineSession
from .gguf_tokenizer import TOKENIZER_FILENAME, GgufTokenizer, inspect_gguf_header
from .hardware import basic_profile
from .integrity import ChecksumMismatchError, IntegrityError
from .model_runtime import (
    PreflightError,
    find_native_binary,
    find_native_library,
    inspect_model_pack,
    plan_execution,
    query_host_resources,
    verify_model_pack,
)
from .packers import PACKER_MODULES
from .scheduler import SchedulerConfig
from .server import create_server

_DEFAULT_RHT_SEED = 20261207

_NATIVE_ENGINES = (
    "harpq_run",
    "harpq_run_dense_stream",
    "harpq_run_dense_neuron",
    "harpq_run_moe",
    "harpq_run_gptoss",
    "harpq_run_glm5",
    "harpq_run_qwen4",
)


def _doctor(arguments: argparse.Namespace) -> int:
    try:
        import numpy as np

        numpy_version = np.__version__
    except ImportError:
        numpy_version = "not-installed (optional; only needed for packing/quant)"

    profile = basic_profile()
    host_res = query_host_resources()
    engines = {
        name: (str(p) if (p := find_native_binary(name, native_build=arguments.native_build)) else None)
        for name in _NATIVE_ENGINES
    }
    sym_lib = find_native_library("libharpq_sym_gemv.so", native_build=arguments.native_build)
    engines_found = sum(1 for v in engines.values() if v is not None)
    report = {
        "harpq_version": __version__,
        "profile": profile.to_dict(),
        "host": host_res.to_dict(),
        "numpy": numpy_version,
        "cuda_available": host_res.cuda_available,
        "gpu_count": host_res.gpu_count,
        "gpus": [g.to_dict() for g in host_res.effective_gpus],
        "io_uring_available": profile.io_uring_available,
        "native_engines": engines,
        "native_engines_ready": engines_found,
        "native_shared_lib": str(sym_lib) if sym_lib else None,
    }
    if arguments.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        p = report["profile"]
        print(f"HARP-Q {report['harpq_version']}")
        print(f"Host:           {p['platform']} ({p['machine']}) | RAM {host_res.available_ram_gb:.1f}/{host_res.total_ram_gb:.1f} GB")
        print(f"Python / NumPy: {p['python']} / {report['numpy']}")
        print(
            f"CUDA GPUs:      {host_res.gpu_count} detected"
            + (f" ({host_res.total_free_vram_gb:.1f}/{host_res.total_vram_gb:.1f} GB VRAM free)" if host_res.gpu_count else " (none)")
        )
        for g in host_res.effective_gpus:
            print(
                f"  - GPU {g.index}: {g.name} | {g.free_vram_gb:.2f}/{g.total_vram_gb:.2f} GB free "
                f"(used {g.used_vram_gb:.2f} GB, util {g.utilization_pct:.0f}%)"
            )
        print(f"io_uring:       {p['io_uring_available']}")
        print(f"Shared lib:     {report['native_shared_lib'] or 'NOT FOUND (libharpq_sym_gemv.so)'}")
        print(f"CUDA engines:   {engines_found}/{len(_NATIVE_ENGINES)} ready")
        for name, path in engines.items():
            print(f"  - {name:<24} {path or 'not built'}")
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
        elif hdr.architecture in ("qwen4exp", "qwen4_moe"):
            target_fmt = "HQQW4001"
        else:
            target_fmt = "HQMOE001"
    elif fmt_req == "gptoss":
        target_fmt = "HQGOE001"
    elif fmt_req == "glm5":
        target_fmt = "HQGLM001"
    elif fmt_req == "qwen4":
        target_fmt = "HQQW4001"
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

    if target_fmt in ("HQMOE001", "HQGOE001", "HQGLM001", "HQQW4001") and not hdr.is_moe:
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

    packer_module = PACKER_MODULES[target_fmt]

    plan_report = {
        "action": "pack_plan" if arguments.dry_run else "pack",
        "gguf": hdr.to_dict(),
        "target_format": target_fmt,
        "output_dir": str(out_dir),
        "packer_module": packer_module,
        "estimated_pack_gb": round(est_pack_gb, 2),
        "free_disk_gb": round(host.free_disk_gb, 2),
    }
    if arguments.dry_run:
        print(json.dumps(plan_report, indent=2, sort_keys=True))
        return 0

    repo_root = Path(__file__).resolve().parents[2]
    ggml_names = ("ggml-base.dll", "libggml-base.dll", "libggml-base.so") if sys.platform == "win32" else ("libggml-base.so",)
    ggml_cands: list[Path] = []
    for gname in ggml_names:
        ggml_cands.extend(
            [
                Path.cwd() / "build/llama.cpp/build/bin" / gname,
                Path.cwd() / "build/llama.cpp/build/bin/Release" / gname,
                repo_root / "build/llama.cpp/build/bin" / gname,
                Path("/work/llama.cpp/build/bin") / gname,
                Path("/usr/local/lib") / gname,
            ]
        )
    libggml = Path(arguments.libggml) if arguments.libggml else _find_optional_artifact(ggml_cands)
    so_path = (
        Path(arguments.so_path)
        if arguments.so_path
        else find_native_library("libharpq_sym_gemv.so", native_build=arguments.native_build)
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
        "-m",
        packer_module,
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


def _pack_mtp(arguments: argparse.Namespace) -> int:
    so_path = (
        Path(arguments.so_path)
        if arguments.so_path
        else find_native_library("libharpq_sym_gemv.so", native_build=arguments.native_build)
    )
    cmd = [
        sys.executable,
        "-m",
        PACKER_MODULES["HQMTP001"],
        "--gguf-dir",
        str(arguments.gguf_dir),
        "--pack-dir",
        str(arguments.pack_dir),
    ]
    if so_path is not None:
        cmd.extend(["--so-path", str(so_path)])
    if arguments.libggml:
        cmd.extend(["--libggml", str(arguments.libggml)])
    return int(subprocess.call(cmd))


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
            kv_quant=getattr(arguments, "kv_quant", None),
            kv_grow=getattr(arguments, "kv_grow", False),
            dflash2_dir=getattr(arguments, "dflash2_dir", None),
            gpus=getattr(arguments, "gpus", "auto"),
            multi_gpu_strategy=getattr(arguments, "multi_gpu_strategy", "auto"),
            max_gpus=getattr(arguments, "max_gpus", None),
            for_serving=getattr(arguments, "for_serving", False),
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
        gpu_summary = (
            f"{plan.multi_gpu_strategy} on GPUs {list(plan.gpu_ids)}"
            if plan.gpu_ids
            else f"{plan.multi_gpu_strategy} (no CUDA GPU probed)"
        )
        print(
            f"Planned run:  mode={plan.engine_mode} | GPUs={gpu_summary} | budget={plan.vram_budget_gb:.2f} GB VRAM | "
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


def _build_session_from_args(
    arguments: argparse.Namespace,
    *,
    for_serving: bool = False,
) -> NativeEngineSession | SpeculativeEngineSession | MultiGpuReplicaSession:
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
        ple_table=getattr(arguments, "ple_table", None),
        ple_cache_mb=getattr(arguments, "ple_cache_mb", None),
        kv_quant=getattr(arguments, "kv_quant", None),
        kv_grow=getattr(arguments, "kv_grow", False),
        mtp=getattr(arguments, "mtp", 0),
        mtp_tau=getattr(arguments, "mtp_tau", None),
        dflash2_dir=getattr(arguments, "dflash2_dir", None),
        ngram_lookup=getattr(arguments, "ngram_lookup", False),
        trunk_prefix=getattr(arguments, "trunk_prefix", None),
        gpus=getattr(arguments, "gpus", "auto"),
        multi_gpu_strategy=getattr(arguments, "multi_gpu_strategy", "auto"),
        max_gpus=getattr(arguments, "max_gpus", None),
        for_serving=for_serving,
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
            gpus=getattr(arguments, "gpus", "auto"),
            multi_gpu_strategy="single",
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
    if plan.multi_gpu_strategy == "replica" and len(plan.replica_gpu_ids) >= 2:
        return MultiGpuReplicaSession(plan, tok, replica_gpu_ids=plan.replica_gpu_ids)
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
        session = _build_session_from_args(arguments, for_serving=True)
    except (FileNotFoundError, PreflightError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    preset_ports = {"default": 8080, "vllm": 8000, "ollama": 11434}
    port = arguments.port if arguments.port is not None else preset_ports.get(arguments.api_preset, 8080)
    api_key = arguments.api_key or os.environ.get("HARPQ_API_KEY") or None

    with session:
        tel = session.telemetry()
        hw_concurrent = (
            max(1, int(tel.get("active_replicas", tel.get("gpu_count", 1))))
            if tel.get("multi_gpu_strategy") == "replica"
            else 1
        )
        req_concurrent = int(getattr(arguments, "max_concurrent", 0) or 0)
        eff_concurrent = hw_concurrent if req_concurrent <= 0 else min(req_concurrent, hw_concurrent)
        try:
            sched_cfg = SchedulerConfig(
                max_concurrent=eff_concurrent,
                max_queue_size=int(arguments.max_queue_size),
                queue_timeout_s=float(arguments.queue_timeout),
                queue_policy=str(arguments.queue_policy),
                max_per_client=int(arguments.max_per_client),
                max_tokens_cap=int(arguments.max_tokens_cap),
                async_max_jobs=int(arguments.async_max_jobs),
                async_job_ttl_s=float(arguments.async_ttl),
                allow_webhooks=bool(arguments.allow_webhooks),
            )
        except ValueError as exc:
            print(json.dumps({"error": f"Invalid scheduler calibration: {exc}"}), file=sys.stderr)
            return 2

        httpd = create_server(
            arguments.host,
            port,
            session,
            served_model_name=arguments.served_model_name,
            api_key=api_key,
            scheduler_config=sched_cfg,
        )
        actual_host, actual_port = httpd.server_address[:2]
        base_url = f"http://{actual_host}:{actual_port}"
        auth_note = "enabled (Bearer / X-API-Key)" if api_key else "disabled (local open)"
        gpu_note = f"{tel.get('multi_gpu_strategy', 'single')} | GPUs {tel.get('gpu_ids', [])}"
        cap_note = f"{sched_cfg.max_tokens_cap}" if sched_cfg.max_tokens_cap > 0 else "unlimited"
        client_note = f"{sched_cfg.max_per_client}" if sched_cfg.max_per_client > 0 else "unlimited"
        print(
            f"HARP-Q OpenAI/vLLM + Ollama-compatible server listening on {base_url}\n"
            f"  Model:       {httpd.model_id} (Ollama tag: {httpd.ollama_model_name()}) | "
            f"{tel['format']}, mode={tel['engine_mode']}\n"
            f"  GPUs:        {gpu_note}\n"
            f"  Scheduler:   policy={sched_cfg.queue_policy} | max_concurrent={sched_cfg.max_concurrent} | "
            f"max_queue={sched_cfg.max_queue_size} | timeout={sched_cfg.queue_timeout_s:.0f}s | "
            f"max_per_client={client_note} | max_tokens_cap={cap_note}\n"
            f"  Memory:      VRAM {tel['gpu_vram_used_gb']:.2f} GB | Host RAM {tel['host_peak_rss_gb']:.3f} GB "
            f"(combined {tel['combined_vram_plus_ram_gb']:.2f} GB)\n"
            f"  Auth:        {auth_note}\n"
            f"  OpenAI/vLLM: {base_url}/v1  (GET /health, /version, /metrics, /v1/models, /v1/harpq/config | "
            f"POST /v1/chat/completions, /v1/completions, /v1/harpq/config, /tokenize, /detokenize)\n"
            f"  Async Jobs:  {base_url}/v1/async  (POST /v1/async/chat/completions, /v1/async/completions | "
            f"GET/DELETE /v1/async/jobs/{{id}})\n"
            f"  Ollama API:  {base_url}     (GET /, /api/tags, /api/ps, /api/version | "
            f"POST /api/chat, /api/generate, /api/show)",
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
        description="HARP-Q: progressive quantization & small-PC LLM runtime (7B-744B)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="check host capabilities and compiled native CUDA engines")
    doctor.add_argument("--json", action="store_true", help="emit machine-readable output")
    doctor.add_argument("--native-build", type=Path, help="explicit directory containing compiled native binaries")
    doctor.set_defaults(handler=_doctor)

    pack_cmd = subparsers.add_parser(
        "pack",
        help="pack a GGUF model into a 4096B-aligned HARP-Q streaming pack + portable tokenizer",
    )
    pack_cmd.add_argument("gguf", help="path to source .gguf model file")
    pack_cmd.add_argument("--output", "-o", required=True, help="output HARP-Q pack directory")
    pack_cmd.add_argument("--format", choices=("auto", "moe", "gptoss", "glm5", "qwen4", "dense", "dense-neuron"), default="auto")
    pack_cmd.add_argument("--reuse-emb-from", type=Path, help="optional existing pack dir to reuse embeddings (HQDN0002)")
    pack_cmd.add_argument("--libggml", type=Path, help="path to libggml-base.so for GPU packing")
    pack_cmd.add_argument("--so-path", type=Path, help="path to libharpq_sym_gemv.so for GPU packing")
    pack_cmd.add_argument("--native-build", type=Path, help="directory containing libharpq_sym_gemv.so")
    pack_cmd.add_argument(
        "--export-tokenizer-only",
        action="store_true",
        help="only extract and write tokenizer.hqtok.json into --output without repacking weights",
    )
    pack_cmd.add_argument("--dry-run", action="store_true", help="inspect GGUF and print pack plan without running packer")
    pack_cmd.add_argument("--json", action="store_true", help="emit JSON output")
    pack_cmd.set_defaults(handler=_pack)

    pack_mtp = subparsers.add_parser(
        "pack-mtp",
        help="pack optional GLM-5.3 blk.78 native MTP speculative sidecar (HQMTP001) into an existing HQGLM001 pack",
    )
    pack_mtp.add_argument("--gguf-dir", type=Path, required=True, help="directory containing GLM-5.3 GGUF shards")
    pack_mtp.add_argument("--pack-dir", type=Path, required=True, help="existing HQGLM001 pack directory")
    pack_mtp.add_argument("--libggml", type=Path, help="path to libggml-base.so")
    pack_mtp.add_argument("--so-path", type=Path, help="path to libharpq_sym_gemv.so")
    pack_mtp.add_argument("--native-build", type=Path, help="directory containing libharpq_sym_gemv.so")
    pack_mtp.set_defaults(handler=_pack_mtp)

    minspect = subparsers.add_parser(
        "inspect",
        aliases=["model-inspect"],
        help="inspect a HARP-Q model pack and preview its VRAM/RAM/SSD execution plan",
    )
    minspect.add_argument("pack_dir", help="HARP-Q model pack directory")
    minspect.add_argument("--vram", default="auto", help="VRAM budget (e.g. 4G, 8G, 12G, 16G, auto)")
    minspect.add_argument("--max-seq", type=int, default=2048, help="context length for KV cache budget")
    minspect.add_argument("--mode", default="auto", help="engine mode override (e.g. resident_p2, prog_p1_hot_p2, paged_prog_p1_p2)")
    minspect.add_argument("--prefix", type=int, choices=(1, 2), default=None, help="dense prefix override (1 or 2)")
    minspect.add_argument("--spec-mode", choices=("none", "lookup"), default="none")
    minspect.add_argument("--active-frac", type=float, default=0.4, help="HQDN0002 active neuron fraction")
    minspect.add_argument("--kv-quant", choices=("q8_0", "k8v4", "q4_0", "k4v2", "rht2", "seal2"), default=None, help="Qwen4 QSA KV cache quantization (default: q8_0; rht2 fits 1M context)")
    minspect.add_argument("--kv-grow", action="store_true", help="enable CUDA VMM elastic KV slab allocation (Qwen4)")
    minspect.add_argument("--dflash2-dir", type=Path, default=None, help="optional DFlash2 parallel block-diffusion drafter directory (Qwen4)")
    minspect.add_argument("--gpus", default="auto", help="GPU selection: auto (detect all free GPUs), all, or comma-separated IDs (e.g. 0,1,2,3)")
    minspect.add_argument("--multi-gpu-strategy", choices=("auto", "single", "pipeline", "replica"), default="auto", help="multi-GPU execution strategy")
    minspect.add_argument("--max-gpus", type=int, default=None, help="optional cap on auto-selected GPU count")
    minspect.add_argument("--for-serving", action="store_true", help="preview serving plan (enables auto multi-GPU replica pool when model fits on 1 GPU)")
    minspect.add_argument("--native-build", type=Path, help="directory containing compiled HARP-Q CUDA binaries")
    minspect.add_argument("--json", action="store_true", help="emit JSON output")
    minspect.set_defaults(handler=_model_inspect)

    mverify = subparsers.add_parser(
        "verify",
        aliases=["model-verify"],
        help="verify magic headers, 4096B sector alignment, and SSE4.2 CRC32C integrity of a HARP-Q pack",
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
        p.add_argument("--draft-pack", type=Path, default=None, help="optional small resident HQDN0001 draft pack for lossless speculative decoding")
        p.add_argument("--draft-k", type=int, default=8, help="tokens drafted per target verification pass (with --draft-pack)")
        p.add_argument("--draft-vram", default="auto", help="VRAM budget for draft pack (e.g. 2G, 5G, auto)")
        p.add_argument("--draft-prefix", type=int, choices=(1, 2), default=None, help="draft precision prefix override (1=2-bit, 2=4-bit)")
        p.add_argument("--ple-table", type=Path, default=None, help="optional Qwen4 PLE n-gram table path override (O_DIRECT zero-VRAM)")
        p.add_argument("--ple-cache-mb", type=int, default=None, help="Qwen4 per-head host FP16 PLE cache size in MiB (default: 32)")
        p.add_argument("--kv-quant", choices=("q8_0", "k8v4", "q4_0", "k4v2", "rht2", "seal2"), default=None, help="Qwen4 QSA KV cache quantization (q8_0|k8v4|q4_0|k4v2|rht2|seal2)")
        p.add_argument("--kv-grow", action="store_true", help="enable CUDA VMM elastic KV slab allocation up to 1M context (Qwen4)")
        p.add_argument("--mtp", type=int, default=0, help="native MTP draft depth (0..8 for Qwen4 blk.40)")
        p.add_argument("--mtp-tau", type=float, default=None, help="confidence gating threshold for adaptive MTP (default: 0.65)")
        p.add_argument("--dflash2-dir", type=Path, default=None, help="optional DFlash2 parallel block-diffusion drafter directory (Qwen4)")
        p.add_argument("--ngram-lookup", action="store_true", help="enable zero-cost prompt/gen n-gram lookup drafting (Qwen4)")
        p.add_argument("--trunk-prefix", type=int, choices=(1, 2, 3), default=None, help="Qwen4 attention/lm_head prefix override (2 or 3)")
        p.add_argument("--gpus", default="auto", help="GPU selection: auto (detect all free GPUs), all, or comma-separated IDs (e.g. 0,1,2,3)")
        p.add_argument("--multi-gpu-strategy", choices=("auto", "single", "pipeline", "replica"), default="auto", help="multi-GPU strategy: auto | single | pipeline | replica")
        p.add_argument("--max-gpus", type=int, default=None, help="optional cap on auto-selected GPU count")

    run_cmd = subparsers.add_parser("run", help="run a single prompt against a HARP-Q model pack")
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
        help="start an OpenAI/vLLM + Ollama-compatible HTTP/SSE/NDJSON API server backed by a warm HARP-Q CUDA engine",
    )
    _add_runtime_args(serve_cmd)
    serve_cmd.add_argument("--host", default="127.0.0.1", help="bind host address")
    serve_cmd.add_argument(
        "--port",
        type=int,
        default=None,
        help="bind TCP port (defaults to 8080, or 8000 for --api-preset vllm, 11434 for --api-preset ollama)",
    )
    serve_cmd.add_argument(
        "--api-preset",
        choices=("default", "vllm", "ollama"),
        default="default",
        help="default port preset: default=8080, vllm=8000, ollama=11434 (all endpoints are always active)",
    )
    serve_cmd.add_argument(
        "--served-model-name",
        default=None,
        help="custom model ID / Ollama name exposed by the API (same as vLLM --served-model-name)",
    )
    serve_cmd.add_argument(
        "--api-key",
        default=None,
        help="optional Bearer / X-API-Key required for /v1/* and /api/* requests (or set HARPQ_API_KEY)",
    )
    serve_cmd.add_argument(
        "--max-concurrent",
        type=int,
        default=0,
        help="maximum concurrent GPU generation slots (0 = auto-match active replica count)",
    )
    serve_cmd.add_argument(
        "--max-queue-size",
        type=int,
        default=32,
        help="maximum requests allowed to wait in scheduler queue before returning 429 Too Many Requests (default: 32)",
    )
    serve_cmd.add_argument(
        "--queue-timeout",
        type=float,
        default=60.0,
        help="seconds a queued request waits before returning 503 Service Unavailable (default: 60.0)",
    )
    serve_cmd.add_argument(
        "--queue-policy",
        choices=("fifo", "sjf", "fair"),
        default="fifo",
        help="multi-user queue dispatch policy: fifo | sjf (shortest-job-first with aging) | fair (per-client round-robin)",
    )
    serve_cmd.add_argument(
        "--max-per-client",
        type=int,
        default=0,
        help="maximum active+queued requests per client ID/IP (0 = unlimited)",
    )
    serve_cmd.add_argument(
        "--max-tokens-cap",
        type=int,
        default=0,
        help="hard upper cap clamped onto requested max_tokens to prevent GPU monopolization (0 = unlimited)",
    )
    serve_cmd.add_argument(
        "--async-max-jobs",
        type=int,
        default=256,
        help="maximum async jobs retained in memory (default: 256)",
    )
    serve_cmd.add_argument(
        "--async-ttl",
        type=float,
        default=3600.0,
        help="seconds finished async jobs are retained before eviction (default: 3600)",
    )
    serve_cmd.add_argument(
        "--allow-webhooks",
        action="store_true",
        help="allow per-job webhook_url callbacks on /v1/async/* completion (SSRF-guarded)",
    )
    serve_cmd.set_defaults(handler=_serve_model)

    sym_pack = subparsers.add_parser(
        "sym-pack",
        help="quantize a 2-D .npy weight matrix into an HQSP0001 aligned progressive pack",
    )
    sym_pack.add_argument("--weights", required=True, help="2-D .npy weight matrix file")
    sym_pack.add_argument("--matrix-id", default="linear.weight", help="logical tensor name")
    sym_pack.add_argument("--output", required=True, help="output HQSP0001 pack directory")
    sym_pack.add_argument("--mode", choices=("nested", "clipped_nested", "adaptive"), default="nested")
    sym_pack.add_argument("--no-rotate", action="store_true", help="disable RHT-128 input rotation")
    sym_pack.add_argument("--seed", type=int, default=_DEFAULT_RHT_SEED)
    sym_pack.add_argument("--stages", type=int, default=4, choices=(1, 2, 3, 4))
    sym_pack.set_defaults(handler=_sym_pack)

    sym_inspect = subparsers.add_parser("sym-inspect", help="inspect an HQSP0001 matrix pack")
    sym_inspect.add_argument("pack_dir")
    sym_inspect.set_defaults(handler=_sym_inspect)

    sym_verify = subparsers.add_parser("sym-verify", help="verify integrity of an HQSP0001 matrix pack")
    sym_verify.add_argument("pack_dir")
    sym_verify.add_argument("--prefix", type=int, default=4, choices=(1, 2, 3, 4))
    sym_verify.add_argument("--odirect", action="store_true", help="use Linux O_DIRECT aligned preadv")
    sym_verify.add_argument("--resilient", action="store_true", help="fall back cleanly if optional residuals fail")
    sym_verify.set_defaults(handler=_sym_verify)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    return int(arguments.handler(arguments))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
