"""Command-line interface for HARP-Q: pack, inspect, verify, run, chat, and serve LLMs."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .engine_session import MultiGpuReplicaSession, NativeEngineSession, SpeculativeEngineSession
from .gguf_tokenizer import TOKENIZER_FILENAME, GgufTokenizer, inspect_gguf_header
from .hardware import basic_profile
from .hub import (
    DEFAULT_HF_ENDPOINT,
    HubError,
    pull_model_from_hub,
    push_pack_to_hub,
)
from .integrity import ChecksumMismatchError, IntegrityError
from .model_manager import ModelEntry, ModelManager, is_pack_dir, parse_keep_alive
from .model_runtime import (
    PreflightError,
    find_libggml,
    find_native_binary,
    find_native_library,
    inspect_model_pack,
    plan_execution,
    query_host_resources,
    verify_model_pack,
)
from .packers import PACKER_MODULES
from .safetensors_io import inspect_safetensors_dir, is_safetensors_source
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


_SUPPORTED_PACK_FORMATS = (
    "HQMOE001",
    "HQGOE001",
    "HQGLM001",
    "HQQW4001",
    "HQDN0001",
    "HQDN0002",
)

_LIST_SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    "build",
    "dist",
    "manuscript",
    ".mypy_cache",
    ".pytest_cache",
    "appdata",
    "local settings",
    "application data",
    "cookies",
    "nethood",
    "printhood",
    "recent",
    "sendto",
    "start menu",
    "templates",
    "onedrive",
    "windows",
    "program files",
    "program files (x86)",
    "programdata",
}


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            if i < len(widths):
                widths[i] = max(widths[i], len(cell))
    lines = ["  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)).rstrip()]
    for row in rows:
        lines.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip())
    return "\n".join(lines)


def _discover_running_processes() -> list[dict[str, Any]]:
    """Discover local running HARP-Q native engine workers and serve/run/chat processes."""
    my_pid = os.getpid()
    procs: list[dict[str, Any]] = []
    if os.name == "nt":
        ps_cmd = (
            "Get-CimInstance Win32_Process | "
            "Where-Object { $_.Name -like 'harpq*' -or ($_.CommandLine -and $_.CommandLine -match 'harpq') } | "
            "Select-Object ProcessId, Name, WorkingSetSize, CommandLine | ConvertTo-Json -Compress"
        )
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=4.0,
            ).strip()
        except Exception:
            return []
        if not out:
            return []
        try:
            raw = json.loads(out)
        except json.JSONDecodeError:
            return []
        items = raw if isinstance(raw, list) else [raw]
        for item in items:
            if not isinstance(item, dict):
                continue
            pid = int(item.get("ProcessId") or 0)
            if pid <= 0 or pid == my_pid:
                continue
            name = str(item.get("Name") or "")
            cmd = str(item.get("CommandLine") or "")
            low_name = name.lower()
            low_cmd = cmd.lower()
            if "powershell" in low_name or "win32_process" in low_cmd:
                continue
            if not (
                low_name.startswith("harpq_run")
                or low_name in ("harpq.exe", "harpq")
                or ("harpq" in low_cmd and any(k in low_cmd for k in (" serve ", " run ", " chat ", "harpq.cli")))
            ):
                continue
            if " ps" in low_cmd or " list" in low_cmd or " ls" in low_cmd:
                continue
            ws = float(item.get("WorkingSetSize") or 0)
            kind = "engine" if low_name.startswith("harpq_run") else "server" if " serve" in low_cmd else "cli"
            procs.append(
                {
                    "pid": pid,
                    "name": name,
                    "kind": kind,
                    "ram_gb": round(ws / (1024.0**3), 3),
                    "cmdline": cmd,
                }
            )
        return procs

    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid=,rss=,comm=,args="],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        )
    except Exception:
        return []
    for line in out.splitlines():
        parts = line.strip().split(None, 3)
        if len(parts) < 4:
            continue
        try:
            pid = int(parts[0])
            rss_kb = float(parts[1])
        except ValueError:
            continue
        if pid == my_pid:
            continue
        comm, args = parts[2], parts[3]
        low_comm = comm.lower()
        low_args = args.lower()
        if "harpq_run" in low_comm or "harpq_run" in low_args:
            kind = "engine"
        elif ("harpq" in low_args) and any(k in low_args for k in (" serve", " run", " chat")):
            if any(k in low_args for k in (" ps", " list", " ls")):
                continue
            kind = "server" if " serve" in low_args else "cli"
        else:
            continue
        procs.append(
            {
                "pid": pid,
                "name": Path(comm).name,
                "kind": kind,
                "ram_gb": round(rss_kb / (1024.0 * 1024.0), 3),
                "cmdline": args,
            }
        )
    return procs


def _extract_serve_ports(procs: Sequence[dict[str, Any]]) -> list[int]:
    ports: list[int] = []
    for p in procs:
        if p.get("kind") != "server":
            continue
        cmd = str(p.get("cmdline") or "")
        m = re.search(r"--port(?:=|\s+)(\d+)", cmd)
        if m:
            port = int(m.group(1))
        elif "--api-preset vllm" in cmd or "--api-preset=vllm" in cmd:
            port = 8000
        elif "--api-preset ollama" in cmd or "--api-preset=ollama" in cmd:
            port = 11434
        else:
            port = 8080
        if port not in ports:
            ports.append(port)
    return ports


def _http_get_json(url: str, *, api_key: str | None = None, timeout_s: float = 0.8) -> dict[str, Any] | None:
    headers = {"User-Agent": f"harpq-cli/{__version__}"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status != 200:
                return None
            parsed = json.loads(resp.read().decode("utf-8"))
            return parsed if isinstance(parsed, dict) else None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None


def _probe_harpq_server(base_url: str, *, api_key: str | None = None, timeout_s: float = 0.8) -> dict[str, Any] | None:
    clean = base_url.rstrip("/")
    health = _http_get_json(f"{clean}/health", api_key=api_key, timeout_s=timeout_s)
    if not isinstance(health, dict):
        return None
    # Distinguish HARP-Q /health from unrelated local servers (e.g., Ollama / vLLM / generic apps)
    if not any(k in health for k in ("engine_mode", "gpu_vram_used_gb", "scheduler")) or "model" not in health:
        return None
    tel = _http_get_json(f"{clean}/v1/harpq/telemetry", api_key=api_key, timeout_s=timeout_s)
    entry: dict[str, Any] = {
        "endpoint": clean,
        "status": health.get("status", "ok"),
        "model": health.get("model", "unknown"),
        "format": health.get("format", ""),
        "engine_mode": health.get("engine_mode", ""),
        "gpu_ids": health.get("gpu_ids", []),
        "gpu_count": int(health.get("gpu_count", len(health.get("gpu_ids", [])) or 1)),
        "multi_gpu_strategy": health.get("multi_gpu_strategy", "single"),
        "gpu_vram_used_gb": float(health.get("gpu_vram_used_gb", 0.0)),
        "host_peak_rss_gb": float(health.get("host_peak_rss_gb", 0.0)),
        "scheduler": health.get("scheduler") or {},
        "async_jobs": health.get("async_jobs") or {},
        "loaded_models": health.get("loaded_models") or [],
        "available_models": int(health.get("available_models", 1)),
    }
    if isinstance(tel, dict):
        entry["max_seq"] = tel.get("max_seq")
        entry["total_requests"] = int(tel.get("total_requests", 0))
        entry["total_completion_tokens"] = int(tel.get("total_completion_tokens", 0))
        last_req = tel.get("last_request")
        if isinstance(last_req, dict):
            entry["last_tok_s"] = float(last_req.get("steady_tok_s", 0.0))
            entry["last_ttft_ms"] = float(last_req.get("ttft_ms", 0.0))
        if isinstance(tel.get("scheduler"), dict):
            entry["scheduler"] = tel["scheduler"]
        if isinstance(tel.get("async_jobs"), dict):
            entry["async_jobs"] = tel["async_jobs"]
    return entry


def _ps(arguments: argparse.Namespace) -> int:
    api_key = getattr(arguments, "api_key", None) or os.environ.get("HARPQ_API_KEY") or None
    explicit_url = getattr(arguments, "url", None) or os.environ.get("HARPQ_HOST") or None
    timeout_s = float(getattr(arguments, "timeout", 0.8))

    procs = [] if explicit_url else _discover_running_processes()
    candidate_urls: list[str] = []
    if explicit_url:
        candidate_urls.append(explicit_url.rstrip("/"))
    else:
        seen_ports: set[int] = set()
        for port in [*_extract_serve_ports(procs), 8001, 8080, 8000, 11434]:
            if port not in seen_ports:
                seen_ports.add(port)
                candidate_urls.append(f"http://127.0.0.1:{port}")

    servers: list[dict[str, Any]] = []
    for url in candidate_urls:
        info = _probe_harpq_server(url, api_key=api_key, timeout_s=timeout_s if not explicit_url else max(timeout_s, 3.0))
        if info is not None:
            servers.append(info)

    report = {
        "servers": servers,
        "processes": procs,
    }
    if arguments.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    if not servers and not procs:
        if explicit_url:
            print(f"No running HARP-Q server responding at {explicit_url}.")
        else:
            print("No running HARP-Q models or servers detected.")
        return 0

    if servers:
        rows: list[list[str]] = []
        for s in servers:
            gpu_ids = s.get("gpu_ids") or []
            strat = s.get("multi_gpu_strategy", "single")
            gpu_col = f"{strat} {gpu_ids}" if gpu_ids else strat
            sched = s.get("scheduler") or {}
            if sched:
                slots = f"{sched.get('in_flight', 0)}/{sched.get('max_concurrent', 1)}"
                queue = f"{sched.get('queued', 0)}/{sched.get('max_queue_size', 0)}"
                policy = str(sched.get("queue_policy", "fifo"))
            else:
                slots, queue, policy = "-", "-", "-"
            rows.append(
                [
                    str(s["model"]),
                    str(s["format"]),
                    str(s["engine_mode"]),
                    gpu_col,
                    f"{s['gpu_vram_used_gb']:.2f} GB",
                    f"{s['host_peak_rss_gb']:.2f} GB",
                    slots,
                    queue,
                    policy,
                    str(s["endpoint"]),
                ]
            )
        print(
            _format_table(
                ("NAME", "FORMAT", "MODE", "GPUS", "VRAM", "HOST RAM", "SLOTS", "QUEUE", "POLICY", "ENDPOINT"),
                rows,
            )
        )
        for s in servers:
            parts: list[str] = []
            if s.get("available_models", 1) > 1:
                loaded_list = s.get("loaded_models") or []
                parts.append(f"catalog={len(loaded_list)}/{s['available_models']} loaded")
            if s.get("max_seq"):
                parts.append(f"max_seq={s['max_seq']}")
            if "total_requests" in s:
                parts.append(f"requests={s['total_requests']}")
            if s.get("last_tok_s"):
                parts.append(f"last={s['last_tok_s']:.1f} tok/s")
            jobs = s.get("async_jobs") or {}
            if jobs.get("total", 0) > 0:
                parts.append(
                    f"async(run={jobs.get('running', 0)}, queued={jobs.get('queued', 0)}, "
                    f"done={jobs.get('completed', 0)}, canceled={jobs.get('canceled', 0)})"
                )
            if parts:
                print(f"  [{s['model']}] " + " | ".join(parts))

    engine_procs = [p for p in procs if p.get("kind") == "engine"]
    if procs and (arguments.verbose or not servers):
        if servers:
            print("")
        prows = [
            [
                str(p["pid"]),
                str(p["kind"]),
                str(p["name"]),
                f"{p['ram_gb']:.3f} GB",
                (str(p["cmdline"])[:84] + "...") if len(str(p["cmdline"])) > 87 else str(p["cmdline"]),
            ]
            for p in procs
        ]
        print(_format_table(("PID", "KIND", "PROCESS", "RAM", "COMMAND"), prows))
    elif engine_procs:
        total_ram = sum(float(p.get("ram_gb", 0.0)) for p in engine_procs)
        print(f"  Native workers: {len(engine_procs)} active process(es) ({total_ram:.2f} GB RAM; use 'harpq ps -v' for PIDs)")
    return 0


def _default_model_search_dirs() -> list[Path]:
    raw_dirs: list[Path] = []
    env_dirs = os.environ.get("HARPQ_MODELS_DIR", "").strip()
    if env_dirs:
        for chunk in env_dirs.split(os.pathsep):
            if chunk.strip():
                raw_dirs.append(Path(chunk.strip()).expanduser())
    raw_dirs.append(Path.cwd())
    if os.name == "nt":
        raw_dirs.append(Path("C:/harpq_models"))
    else:
        raw_dirs.append(Path("/work"))
    home = Path.home()
    raw_dirs.extend([home / "harpq_models", home / "models", home / ".harpq" / "models"])

    out: list[Path] = []
    seen: set[str] = set()
    for d in raw_dirs:
        try:
            if not d.is_dir():
                continue
            key = str(d.resolve()).lower()
        except OSError:
            continue
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def _detect_pack_extras(pack_dir: Path, fmt: str) -> list[str]:
    extras: list[str] = []
    if (pack_dir / "mtp_qwen4.bin").is_file() or (pack_dir / "mtp_glm5.bin").is_file():
        extras.append("MTP")
    parent = pack_dir.parent
    if fmt == "HQQW4001" and parent.is_dir():
        has_ple = False
        has_dflash = False
        try:
            for item in parent.iterdir():
                lname = item.name.lower()
                if item.is_file() and lname.endswith(".gguf") and ("ngram" in lname or "ple" in lname):
                    has_ple = True
                elif item.is_dir() and "dflash" in lname and (item / "config.json").is_file():
                    has_dflash = True
        except OSError:
            pass
        if has_ple:
            extras.append("PLE")
        if has_dflash:
            extras.append("DFlash2")
    return extras


def _discover_model_packs(roots: Sequence[Path], *, max_depth: int = 3) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    seen_packs: set[str] = set()

    def _scan(cur: Path, depth: int) -> None:
        mpath = cur / "manifest.json"
        try:
            has_manifest = mpath.is_file()
        except OSError:
            has_manifest = False
        if has_manifest:
            try:
                key = str(cur.resolve()).lower()
            except OSError:
                key = str(cur)
            if key not in seen_packs:
                try:
                    raw = json.loads(mpath.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    raw = None
                if isinstance(raw, dict) and raw.get("format") in _SUPPORTED_PACK_FORMATS:
                    try:
                        info = inspect_model_pack(cur)
                        seen_packs.add(key)
                        extras = _detect_pack_extras(cur, info.format)
                        entry = info.to_dict()
                        entry["extras"] = extras
                        found.append(entry)
                        return  # Don't descend inside a valid pack directory
                    except (FileNotFoundError, PreflightError, ValueError, OSError):
                        pass
        if depth >= max_depth:
            return
        try:
            entries = sorted(cur.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        for child in entries:
            name_low = child.name.lower()
            if name_low in _LIST_SKIP_DIRS or child.name.startswith("."):
                continue
            try:
                if child.is_symlink() or not child.is_dir():
                    continue
            except OSError:
                continue
            _scan(child, depth + 1)

    for root in roots:
        try:
            if root.is_dir():
                _scan(root, 0)
        except OSError:
            continue

    found.sort(key=lambda item: (str(item.get("model_name", "")).lower(), str(item.get("pack_dir", ""))))
    return found


def _list_models(arguments: argparse.Namespace) -> int:
    if arguments.dirs:
        roots = [Path(d).expanduser() for d in arguments.dirs]
    else:
        roots = _default_model_search_dirs()

    packs = _discover_model_packs(roots, max_depth=max(0, int(arguments.depth)))
    if arguments.json:
        print(
            json.dumps(
                {
                    "search_dirs": [str(r) for r in roots],
                    "count": len(packs),
                    "models": packs,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if not packs:
        searched = ", ".join(str(r) for r in roots) if roots else "(none)"
        print(f"No HARP-Q model packs found in: {searched}")
        print("Hint: pass a folder ('harpq list <DIR>') or set HARPQ_MODELS_DIR.")
        return 0

    rows: list[list[str]] = []
    for p in packs:
        geom = f"{p['n_layers']}L"
        if p.get("n_experts"):
            geom += f" {p['n_experts']}E (top-{p['top_k']})"
        else:
            geom += f" H={p['hidden']}"
        extras = "+".join(p.get("extras") or []) or "-"
        rows.append(
            [
                str(p["model_name"]),
                str(p["format"]),
                geom,
                f"{p['disk_gb']:.2f} GB",
                f"{p['min_vram_gb']:.2f} GB",
                f"{p['recommended_vram_gb']:.2f} GB",
                "yes" if p.get("has_tokenizer") else "no",
                extras,
                str(p["pack_dir"]),
            ]
        )
    print(
        _format_table(
            ("NAME", "FORMAT", "GEOMETRY", "DISK", "MIN VRAM", "REC VRAM", "TOK", "EXTRAS", "PATH"),
            rows,
        )
    )
    return 0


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


def _pack_safetensors(source_path: Path, out_dir: Path, arguments: argparse.Namespace) -> int:
    try:
        st_info = inspect_safetensors_dir(source_path)
    except (FileNotFoundError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    model_dir = Path(st_info.path)
    if arguments.export_tokenizer_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        tok = GgufTokenizer.from_hf_dir(model_dir)
        tok_path = tok.save(out_dir / TOKENIZER_FILENAME)
        report = {
            "action": "export_tokenizer_only",
            "safetensors": str(model_dir),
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
                f"Exported HF tokenizer ({tok.model_type}, vocab={tok.vocab_size}, chat={tok.detect_chat_style()}) -> {tok_path}"
            )
        return 0

    if not st_info.supported_for_pack:
        print(json.dumps({"error": st_info.support_note, "safetensors": st_info.to_dict()}), file=sys.stderr)
        return 2

    fmt_req = arguments.format
    if fmt_req == "auto":
        target_fmt = st_info.recommended_format
    elif fmt_req in ("qwen4", "moe"):
        target_fmt = "HQQW4001"
    elif fmt_req == "dense":
        target_fmt = "HQDN0001"
    else:
        print(
            json.dumps(
                {
                    "error": f"Format '--format {fmt_req}' is not supported for direct BF16 safetensors packing "
                    f"(recommended: {st_info.recommended_format})."
                }
            ),
            file=sys.stderr,
        )
        return 2

    if target_fmt == "HQQW4001" and not st_info.is_moe:
        print(json.dumps({"error": f"{model_dir} is a dense model ({st_info.model_type}), not Qwen4 MoE."}), file=sys.stderr)
        return 2
    if target_fmt == "HQDN0001" and st_info.is_moe:
        print(json.dumps({"error": f"{model_dir} is an MoE model ({st_info.model_type}); use --format qwen4."}), file=sys.stderr)
        return 2

    host = query_host_resources(out_dir)
    est_pack_gb = max(0.5, (st_info.total_bytes / 1e9) * 0.35)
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
    ple_gguf = getattr(arguments, "ple_gguf", None)
    ple_mode = getattr(arguments, "ple_mode", "reference") or "reference"
    stages = getattr(arguments, "stages", None)
    scale_mode = getattr(arguments, "scale_mode", "mse") or "mse"
    force_cpu = bool(getattr(arguments, "cpu", False))

    plan_report: dict[str, Any] = {
        "action": "pack_plan" if arguments.dry_run else "pack",
        "source_type": "bf16_safetensors",
        "safetensors": st_info.to_dict(),
        "target_format": target_fmt,
        "output_dir": str(out_dir),
        "packer_module": packer_module,
        "ple_gguf": str(ple_gguf) if ple_gguf is not None else None,
        "scale_mode": scale_mode,
        "estimated_pack_gb": round(est_pack_gb, 2),
        "free_disk_gb": round(host.free_disk_gb, 2),
    }
    if arguments.dry_run:
        print(json.dumps(plan_report, indent=2, sort_keys=True))
        return 0

    so_path = (
        Path(arguments.so_path)
        if arguments.so_path
        else find_native_library("libharpq_sym_gemv.so", native_build=arguments.native_build)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        packer_module,
        "--safetensors",
        str(model_dir),
        "--out-dir",
        str(out_dir),
    ]
    if so_path is not None:
        cmd.extend(["--so-path", str(so_path)])
    if target_fmt == "HQQW4001":
        if ple_gguf is not None:
            cmd.extend(["--ple-gguf", str(ple_gguf)])
        if ple_mode:
            cmd.extend(["--ple-mode", str(ple_mode)])
        if stages is not None:
            cmd.extend(["--stages", str(int(stages))])
    if target_fmt in ("HQQW4001", "HQDN0001"):
        cmd.extend(["--scale-mode", str(scale_mode)])
    if force_cpu:
        cmd.append("--cpu")

    rc = subprocess.call(cmd)
    if rc != 0:
        return rc

    tok_path = out_dir / TOKENIZER_FILENAME
    if not tok_path.is_file():
        GgufTokenizer.from_hf_dir(model_dir).save(tok_path)
    plan_report["tokenizer_path"] = str(tok_path)
    if arguments.json:
        print(json.dumps(plan_report, indent=2, sort_keys=True))
    else:
        print(f"HARP-Q BF16 pack ready: {out_dir} ({target_fmt}, tokenizer saved -> {tok_path.name})")
    return 0


def _pack(arguments: argparse.Namespace) -> int:
    gguf_path = Path(arguments.gguf)
    out_dir = Path(arguments.output)
    if is_safetensors_source(gguf_path):
        return _pack_safetensors(gguf_path, out_dir, arguments)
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

    libggml = find_libggml(arguments.libggml, native_build=arguments.native_build)
    so_path = (
        Path(arguments.so_path)
        if arguments.so_path
        else find_native_library("libharpq_sym_gemv.so", native_build=arguments.native_build)
    )
    need_libggml = target_fmt != "HQGOE001"
    if (need_libggml and libggml is None) or so_path is None:
        lib_label = "harpq_sym_gemv.dll" if os.name == "nt" else "libharpq_sym_gemv.so"
        ggml_label = "ggml-base.dll" if os.name == "nt" else "libggml-base.so"
        print(
            json.dumps(
                {
                    "error": (
                        f"GPU packing requires {lib_label}"
                        + (f" and {ggml_label}" if need_libggml else "")
                        + ". Pass --so-path PATH"
                        + (" and --libggml PATH (or set HARPQ_LIBGGML)" if need_libggml else "")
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
    if target_fmt == "HQQW4001":
        if getattr(arguments, "ple_gguf", None):
            cmd.extend(["--ple-gguf", str(arguments.ple_gguf)])
        if getattr(arguments, "ple_mode", None):
            cmd.extend(["--ple-mode", str(arguments.ple_mode)])
        if getattr(arguments, "stages", None) is not None:
            cmd.extend(["--stages", str(int(arguments.stages))])
        if getattr(arguments, "scale_mode", None):
            cmd.extend(["--scale-mode", str(arguments.scale_mode)])
        if getattr(arguments, "cpu", False):
            cmd.append("--cpu")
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
    libggml = find_libggml(arguments.libggml, native_build=arguments.native_build)
    if so_path is not None:
        cmd.extend(["--so-path", str(so_path)])
    if libggml is not None:
        cmd.extend(["--libggml", str(libggml)])
    return int(subprocess.call(cmd))


def _pull_model(arguments: argparse.Namespace) -> int:
    import threading as _threading
    import time as _time

    prog_lock = _threading.Lock()
    last_print: dict[str, float] = {}

    def _progress(fpath: str, done: int, total: int) -> None:
        if arguments.json:
            return
        now = _time.monotonic()
        finished = total > 0 and done >= total
        with prog_lock:
            prev_t = last_print.get(fpath, 0.0)
            if not finished and (now - prev_t) < 2.0:
                return
            last_print[fpath] = now
            if total > 0:
                pct = 100.0 * done / total
                print(
                    f"  [{fpath}] {done / 1e9:.2f} / {total / 1e9:.2f} GB ({pct:.1f}%)",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                print(f"  [{fpath}] {done / 1e6:.1f} MB", file=sys.stderr, flush=True)

    def _pack_cb(source_path: Path, dest_dir: Path) -> int:
        pack_ns = argparse.Namespace(
            gguf=str(source_path),
            output=str(dest_dir),
            format=getattr(arguments, "format", "auto"),
            reuse_emb_from=None,
            ple_gguf=getattr(arguments, "ple_gguf", None),
            ple_mode=getattr(arguments, "ple_mode", "reference"),
            stages=getattr(arguments, "stages", None),
            scale_mode=getattr(arguments, "scale_mode", "mse"),
            cpu=getattr(arguments, "cpu", False),
            libggml=getattr(arguments, "libggml", None),
            so_path=getattr(arguments, "so_path", None),
            native_build=getattr(arguments, "native_build", None),
            export_tokenizer_only=False,
            dry_run=False,
            json=False,
        )
        return _pack(pack_ns)

    try:
        report = pull_model_from_hub(
            arguments.repo_id,
            output_dir=arguments.output,
            models_dir=arguments.models_dir,
            quant=arguments.quant,
            filename=arguments.file,
            ple_gguf=getattr(arguments, "ple_gguf", None),
            revision=arguments.revision,
            token=arguments.token,
            endpoint=arguments.endpoint,
            keep_gguf=arguments.keep_gguf,
            dry_run=arguments.dry_run,
            notify_server=(not arguments.no_rescan),
            server_url=arguments.server_url,
            server_api_key=arguments.api_key,
            pack_callback=_pack_cb,
            progress_cb=_progress,
        )
    except (HubError, FileNotFoundError, PreflightError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    if arguments.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        if arguments.dry_run:
            if report["mode"] == "native_harpq_pack":
                print(
                    f"[DRY-RUN] Native HARP-Q pack detected in {report['repo_id']} "
                    f"({len(report['files'])} files, {report['total_gb']:.2f} GB) -> {report['output_dir']}"
                )
            elif report["mode"] == "safetensors_auto_pack":
                print(
                    f"[DRY-RUN] BF16 safetensors repo detected in {report['repo_id']} -> "
                    f"{len(report['selected_shards'])} shard(s) ({report['download_gb']:.2f} GB; "
                    f"skipped {len(report['skipped_shards'])} shard(s) / {report['skipped_gb']:.2f} GB) -> "
                    f"direct single-pass pack to {report['output_dir']}"
                )
            else:
                print(
                    f"[DRY-RUN] GGUF repo detected in {report['repo_id']} -> selected '{report['selected_gguf_group']}' "
                    f"({len(report['gguf_files'])} file(s), {report['download_gb']:.2f} GB) -> auto-pack to {report['output_dir']}"
                )
        else:
            print(
                f"HARP-Q model ready ({report['mode']}): {report['model_name']} [{report['format']}] -> "
                f"{report['output_dir']} (verified={report['verified']}, {report['elapsed_s']:.1f}s)"
            )
            rescan = report.get("server_rescan")
            if isinstance(rescan, dict):
                print(
                    f"  Live server refreshed ({rescan['endpoint']}): {rescan['total']} model(s) now available."
                )
    return 0


def _push_model(arguments: argparse.Namespace) -> int:
    try:
        report = push_pack_to_hub(
            arguments.pack_dir,
            arguments.repo_id,
            token=arguments.token,
            private=arguments.private,
            base_model=arguments.base_model,
            license_name=arguments.license,
            commit_message=arguments.message,
            skip_verify=arguments.skip_verify,
            deep_verify=arguments.deep_verify,
            overwrite_readme=arguments.overwrite_readme,
            dry_run=arguments.dry_run,
            native_build=arguments.native_build,
        )
    except (HubError, FileNotFoundError, PreflightError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    if arguments.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        if arguments.dry_run:
            print(
                f"[DRY-RUN] Verified HARP-Q {report['format']} pack ({report['disk_gb']:.2f} GB, "
                f"{len(report['files'])} files) ready to push -> {report['repo_url']}"
            )
            print("--- Generated README.md preview (first 20 lines) ---")
            for line in str(report.get("readme_preview", "")).splitlines()[:20]:
                print(f"  {line}")
        else:
            print(
                f"Published HARP-Q {report['format']} pack ({report['model_name']}, {report['disk_gb']:.2f} GB) -> "
                f"{report.get('commit_url', report['repo_url'])}"
            )
            print(f"  Pull anywhere with: harpq pull {report['repo_id']}")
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


def _model_calibrate(arguments: argparse.Namespace) -> int:
    from .calibrate import calibrate_dense_pack

    cal_text = None
    if arguments.text_file:
        cal_text = Path(arguments.text_file).read_text(encoding="utf-8")
    try:
        report = calibrate_dense_pack(
            arguments.pack_dir,
            method=arguments.method,
            output_path=arguments.output,
            calibration_text=cal_text,
            max_tokens=arguments.max_tokens,
            native_build=arguments.native_build,
        )
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 1
    if arguments.json:
        print(json.dumps(report, indent=2))
    else:
        out_p = arguments.output or (Path(arguments.pack_dir) / "sensitivity.json")
        print(
            f"[CALIBRATED] method={report.get('method')} | matrices={report.get('n_matrices')} "
            f"| elapsed={report.get('elapsed_s', 0):.1f}s -> {out_p}"
        )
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


def _build_session_for_pack(
    pack_dir: Path | str,
    arguments: argparse.Namespace,
    *,
    for_serving: bool = False,
    entry: ModelEntry | None = None,
) -> NativeEngineSession | SpeculativeEngineSession | MultiGpuReplicaSession:
    info = entry.pack_info if entry is not None else inspect_model_pack(pack_dir)
    is_qwen4 = info.format == "HQQW4001"
    is_hybrid_swa = info.format == "HQDN0001" and int(info.manifest.get("sliding_window") or 0) > 0
    eff_max_seq = int(arguments.max_seq)
    if not is_qwen4:
        eff_max_seq = min(eff_max_seq, 262144 if is_hybrid_swa else 131072)
        kv_bpt = int(getattr(info, "kv_bytes_per_token", 0) or 0)
        kv_cap_bytes = 3_000_000_000 if info.format == "HQGLM001" else 4_000_000_000
        if kv_bpt > 0 and (kv_bpt * eff_max_seq) > kv_cap_bytes:
            eff_max_seq = max(2048, min(eff_max_seq, int(kv_cap_bytes // kv_bpt)))
        manifest_ctx = info.manifest.get("context_length") or info.manifest.get("max_position_embeddings")
        if isinstance(manifest_ctx, (int, float)) and int(manifest_ctx) >= 64:
            eff_max_seq = min(eff_max_seq, int(manifest_ctx))

    is_dense_stream = info.format == "HQDN0001"
    is_other_pack = False
    if entry is not None and arguments.pack_dir:
        try:
            is_other_pack = Path(entry.pack_dir).resolve() != Path(arguments.pack_dir).resolve()
        except OSError:
            is_other_pack = False

    ple_table = None if is_other_pack else getattr(arguments, "ple_table", None)
    dflash2_dir = None if is_other_pack else getattr(arguments, "dflash2_dir", None)
    if entry is not None:
        if is_qwen4 and ple_table is None:
            ple_table = entry.ple_table
        if (is_qwen4 or is_dense_stream) and dflash2_dir is None:
            dflash2_dir = entry.dflash2_dir

    eff_mode = "auto" if is_other_pack else arguments.mode
    eff_strategy = "auto" if is_other_pack else getattr(arguments, "multi_gpu_strategy", "auto")

    raw_kv_quant = getattr(arguments, "kv_quant", None)
    eff_kv_quant: str | None = None
    if is_qwen4:
        eff_kv_quant = raw_kv_quant if (raw_kv_quant != "fp16" or entry is None) else None
    elif is_dense_stream:
        if raw_kv_quant in (None, "fp16", "q8_0"):
            eff_kv_quant = raw_kv_quant
        elif entry is not None:
            # Multi-model hot-swap: server launched with Qwen4-only compressed KV (e.g. rht2/q4_0) -> use Q8_0 on dense
            eff_kv_quant = "q8_0"
        else:
            eff_kv_quant = raw_kv_quant

    plan = plan_execution(
        pack_dir,
        vram_budget=arguments.vram,
        max_seq=eff_max_seq,
        mode=eff_mode,
        prefix=getattr(arguments, "prefix", None),
        spec_mode=getattr(arguments, "spec_mode", "none"),
        spec_k=getattr(arguments, "spec_k", 12),
        active_frac=getattr(arguments, "active_frac", 0.4),
        protect_ends=getattr(arguments, "protect_ends", 4),
        max_gap=getattr(arguments, "max_gap", 1),
        ple_table=ple_table if is_qwen4 else None,
        ple_cache_mb=getattr(arguments, "ple_cache_mb", None) if is_qwen4 else None,
        kv_quant=eff_kv_quant,
        kv_grow=getattr(arguments, "kv_grow", False) if is_qwen4 else False,
        mtp=getattr(arguments, "mtp", 0) if is_qwen4 else 0,
        mtp_tau=getattr(arguments, "mtp_tau", None) if is_qwen4 else None,
        dflash2_dir=dflash2_dir if (is_qwen4 or is_dense_stream) else None,
        ngram_lookup=getattr(arguments, "ngram_lookup", False) if is_qwen4 else False,
        trunk_prefix=getattr(arguments, "trunk_prefix", None) if is_qwen4 else None,
        gpus=getattr(arguments, "gpus", "auto"),
        multi_gpu_strategy=eff_strategy,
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
            max_seq=eff_max_seq,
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


def _build_session_from_args(
    arguments: argparse.Namespace,
    *,
    for_serving: bool = False,
) -> NativeEngineSession | SpeculativeEngineSession | MultiGpuReplicaSession:
    return _build_session_for_pack(arguments.pack_dir, arguments, for_serving=for_serving)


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


def _parse_model_aliases(raw_aliases: Sequence[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in raw_aliases or ():
        if "=" not in item:
            raise ValueError(f"Invalid --model-alias {item!r}; expected ALIAS=TARGET_MODEL_ID")
        k, v = item.split("=", 1)
        k, v = k.strip(), v.strip()
        if not k or not v:
            raise ValueError(f"Invalid --model-alias {item!r}; expected ALIAS=TARGET_MODEL_ID")
        out[k] = v
    return out


def _serve_model(arguments: argparse.Namespace) -> int:
    models_dirs: list[Path] = [Path(d).expanduser() for d in (getattr(arguments, "models_dir", None) or [])]
    env_mdir = os.environ.get("HARPQ_MODELS_DIR", "").strip()
    if not models_dirs and not arguments.pack_dir and env_mdir:
        for chunk in env_mdir.split(os.pathsep):
            if chunk.strip():
                models_dirs.append(Path(chunk.strip()).expanduser())

    initial_pack: Path | None = None
    if arguments.pack_dir:
        cand = Path(arguments.pack_dir).expanduser()
        if is_pack_dir(cand):
            initial_pack = cand
        elif cand.is_dir():
            # Convenience: `harpq serve C:\harpq_models` treats parent dir as --models-dir!
            models_dirs.insert(0, cand)
        else:
            print(json.dumps({"error": f"Path does not exist: {cand}"}), file=sys.stderr)
            return 2

    if initial_pack is None and not models_dirs:
        print(
            json.dumps({"error": "Provide a pack_dir, --models-dir <DIR>, or set HARPQ_MODELS_DIR."}),
            file=sys.stderr,
        )
        return 2

    try:
        keep_alive_s = parse_keep_alive(getattr(arguments, "keep_alive", "-1"), default_s=-1.0)
        explicit_aliases = _parse_model_aliases(getattr(arguments, "model_alias", None))
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    max_loaded = max(1, int(getattr(arguments, "max_loaded_models", 1) or 1))
    lazy = bool(getattr(arguments, "lazy", False))

    def _dynamic_loader(entry: ModelEntry) -> NativeEngineSession | SpeculativeEngineSession | MultiGpuReplicaSession:
        return _build_session_for_pack(entry.pack_dir, arguments, for_serving=True, entry=entry)

    try:
        if initial_pack is not None and not lazy:
            init_session = _build_session_for_pack(initial_pack, arguments, for_serving=True)
            init_session.start()
            manager = ModelManager.from_existing_session(
                init_session,
                served_model_name=arguments.served_model_name,
                models_dirs=models_dirs,
                loader=_dynamic_loader,
                max_loaded_models=max_loaded,
                default_keep_alive_s=keep_alive_s,
                explicit_aliases=explicit_aliases,
            )
        else:
            init_entries = []
            default_id = None
            if initial_pack is not None:
                from .model_manager import _make_entry

                ent = _make_entry(inspect_model_pack(initial_pack), model_id=arguments.served_model_name)
                init_entries.append(ent)
                default_id = ent.model_id
            manager = ModelManager(
                entries=init_entries,
                models_dirs=models_dirs,
                loader=_dynamic_loader,
                default_model_id=default_id,
                max_loaded_models=max_loaded,
                default_keep_alive_s=keep_alive_s,
                explicit_aliases=explicit_aliases,
            )
    except (FileNotFoundError, PreflightError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    if not manager.list_entries():
        manager.close()
        print(json.dumps({"error": f"No HARP-Q model packs found in {[str(d) for d in models_dirs]}"}), file=sys.stderr)
        return 2

    preset_ports = {"default": 8080, "vllm": 8000, "ollama": 11434}
    port = arguments.port if arguments.port is not None else preset_ports.get(arguments.api_preset, 8080)
    api_key = arguments.api_key or os.environ.get("HARPQ_API_KEY") or None

    try:
        _ent, active_sess = manager.active_entry_and_session()
        tel = active_sess.telemetry() if active_sess is not None else None
        hw_concurrent = (
            max(1, int(tel.get("active_replicas", tel.get("gpu_count", 1))))
            if (tel is not None and tel.get("multi_gpu_strategy") == "replica")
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
            model_manager=manager,
            served_model_name=arguments.served_model_name,
            api_key=api_key,
            scheduler_config=sched_cfg,
            default_max_tokens=getattr(arguments, "default_max_tokens", None),
            auto_match_concurrency=(req_concurrent <= 0),
        )
        actual_host, actual_port = httpd.server_address[:2]
        base_url = f"http://{actual_host}:{actual_port}"
        auth_note = "enabled (Bearer / X-API-Key)" if api_key else "disabled (local open)"
        cap_note = f"{sched_cfg.max_tokens_cap}" if sched_cfg.max_tokens_cap > 0 else "unlimited"
        client_note = f"{sched_cfg.max_per_client}" if sched_cfg.max_per_client > 0 else "unlimited"
        msum = manager.summary()
        catalog_ids = [m["id"] for m in msum["available"]]
        ka_note = "forever (-1)" if keep_alive_s < 0 else f"{keep_alive_s:.0f}s"
        if tel is not None:
            model_line = (
                f"  Active:      {httpd.model_id} (Ollama tag: {httpd.ollama_model_name()}) | "
                f"{tel['format']}, mode={tel['engine_mode']}\n"
                f"  GPUs:        {tel.get('multi_gpu_strategy', 'single')} | GPUs {tel.get('gpu_ids', [])}\n"
                f"  Memory:      VRAM {tel['gpu_vram_used_gb']:.2f} GB | Host RAM {tel['host_peak_rss_gb']:.3f} GB "
                f"(combined {tel['combined_vram_plus_ram_gb']:.2f} GB)\n"
            )
        else:
            model_line = "  Active:      (idle — on-demand lazy load, 0.00 GB VRAM until first request)\n"
        print(
            f"HARP-Q OpenAI/vLLM + Anthropic + Ollama-compatible server listening on {base_url}\n"
            f"{model_line}"
            f"  Catalog:     {len(catalog_ids)} model(s) ready for on-demand load: {', '.join(catalog_ids)} "
            f"(max_loaded={max_loaded}, keep_alive={ka_note})\n"
            f"  Scheduler:   policy={sched_cfg.queue_policy} | max_concurrent={sched_cfg.max_concurrent} | "
            f"max_queue={sched_cfg.max_queue_size} | timeout={sched_cfg.queue_timeout_s:.0f}s | "
            f"max_per_client={client_note} | max_tokens_cap={cap_note}\n"
            f"  Auth:        {auth_note}\n"
            f"  OpenAI/vLLM: {base_url}/v1  (GET /health, /metrics, /v1/models, /v1/harpq/models | "
            f"POST /v1/chat/completions, /v1/completions, /v1/harpq/models/load|unload|rescan)\n"
            f"  Anthropic:   {base_url}/v1  (POST /v1/messages, /v1/messages/count_tokens — universal tool_use ready)\n"
            f"  Async Jobs:  {base_url}/v1/async  (POST /v1/async/chat/completions, /v1/async/completions | "
            f"GET/DELETE /v1/async/jobs/{{id}}, GET /v1/async/jobs/{{id}}/stream)\n"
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
    finally:
        manager.close()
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

    ps_cmd = subparsers.add_parser(
        "ps",
        help="show running HARP-Q API servers, active models, GPU pool, VRAM/RAM usage, and queue state",
    )
    ps_cmd.add_argument("--url", default=None, help="explicit HARP-Q server URL to inspect (or set HARPQ_HOST)")
    ps_cmd.add_argument("--api-key", default=None, help="optional Bearer API key for /v1/harpq/telemetry (or HARPQ_API_KEY)")
    ps_cmd.add_argument("--timeout", type=float, default=0.8, help="HTTP probe timeout in seconds (default: 0.8)")
    ps_cmd.add_argument("--verbose", "-v", action="store_true", help="also list individual native engine worker PIDs")
    ps_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON output")
    ps_cmd.set_defaults(handler=_ps)

    list_cmd = subparsers.add_parser(
        "list",
        aliases=["ls"],
        help="list available HARP-Q model packs on disk (searches HARPQ_MODELS_DIR and standard model folders)",
    )
    list_cmd.add_argument("dirs", nargs="*", help="optional directories to scan for HARP-Q model packs")
    list_cmd.add_argument("--depth", type=int, default=3, help="maximum directory scan depth (default: 3)")
    list_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON output")
    list_cmd.set_defaults(handler=_list_models)

    pack_cmd = subparsers.add_parser(
        "pack",
        help="pack a GGUF file or HF BF16 .safetensors directory into a 4096B-aligned HARP-Q pack + portable tokenizer",
    )
    pack_cmd.add_argument("gguf", help="path to source .gguf model file or Hugging Face BF16 .safetensors directory")
    pack_cmd.add_argument("--output", "-o", required=True, help="output HARP-Q pack directory")
    pack_cmd.add_argument("--format", choices=("auto", "moe", "gptoss", "glm5", "qwen4", "dense", "dense-neuron"), default="auto")
    pack_cmd.add_argument("--reuse-emb-from", type=Path, help="optional existing pack dir to reuse embeddings (HQDN0002)")
    pack_cmd.add_argument("--ple-gguf", type=Path, default=None, help="optional existing Qwen4 PLE n-gram GGUF (e.g. qwen4_ngram_q8.gguf) to reuse")
    pack_cmd.add_argument("--ple-mode", choices=("reference", "copy"), default="reference", help="Qwen4 PLE storage mode: zero-copy reference vs copy")
    pack_cmd.add_argument("--stages", type=int, choices=(2, 3), default=None, help="number of Qwen4 routed expert 2-bit stages (2=p2, 3=p3)")
    pack_cmd.add_argument("--scale-mode", choices=("mse", "absmax"), default="mse", help="per-group scale selection: mse (MSE-optimal clipping + LS, default) or absmax")
    pack_cmd.add_argument("--cpu", action="store_true", help="force CPU packing without CUDA (supported for BF16 safetensors & Qwen4)")
    pack_cmd.add_argument("--libggml", type=Path, help="path to libggml-base.so for GGUF packing (not needed for BF16 safetensors)")
    pack_cmd.add_argument("--so-path", type=Path, help="path to libharpq_sym_gemv.so for SSE4.2 CRC32C")
    pack_cmd.add_argument("--native-build", type=Path, help="directory containing libharpq_sym_gemv.so")
    pack_cmd.add_argument(
        "--export-tokenizer-only",
        action="store_true",
        help="only extract and write tokenizer.hqtok.json into --output without repacking weights",
    )
    pack_cmd.add_argument("--dry-run", action="store_true", help="inspect source model and print pack plan without running packer")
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

    pull_cmd = subparsers.add_parser(
        "pull",
        help="pull a ready HARP-Q pack, BF16 safetensors model, or GGUF model from Hugging Face Hub",
    )
    pull_cmd.add_argument("repo_id", help="Hugging Face repo ID (e.g. Qwen/Qwen4-35B-A3B, org/Model-HARPQ, or org/Model-GGUF)")
    pull_cmd.add_argument("--output", "-o", type=Path, default=None, help="explicit destination pack directory")
    pull_cmd.add_argument("--models-dir", type=Path, default=None, help="base models directory (defaults to HARPQ_MODELS_DIR or C:/harpq_models / ~/.harpq/models)")
    pull_cmd.add_argument("--quant", default=None, help="GGUF quant substring selector when repo has multiple quants (e.g. Q8_0, Q4_K_M, IQ4_XS)")
    pull_cmd.add_argument("--file", default=None, help="exact GGUF filename inside the repo to download and pack")
    pull_cmd.add_argument("--ple-gguf", type=Path, default=None, help="optional existing Qwen4 PLE n-gram GGUF to reuse (skips downloading 40 GB BF16 PLE shards)")
    pull_cmd.add_argument("--ple-mode", choices=("reference", "copy"), default="reference", help="Qwen4 PLE storage mode: zero-copy reference vs copy")
    pull_cmd.add_argument("--stages", type=int, choices=(2, 3), default=None, help="number of Qwen4 routed expert 2-bit stages (2=p2, 3=p3)")
    pull_cmd.add_argument("--scale-mode", choices=("mse", "absmax"), default="mse", help="per-group scale selection: mse (MSE-optimal clipping + LS, default) or absmax")
    pull_cmd.add_argument("--cpu", action="store_true", help="force CPU packing without CUDA")
    pull_cmd.add_argument("--revision", default="main", help="Hugging Face git branch/tag/commit (default: main)")
    pull_cmd.add_argument("--token", default=None, help="Hugging Face token (or set HF_TOKEN / huggingface-cli login)")
    pull_cmd.add_argument("--endpoint", default=DEFAULT_HF_ENDPOINT, help="Hugging Face Hub base URL")
    pull_cmd.add_argument("--format", choices=("auto", "moe", "gptoss", "glm5", "qwen4", "dense", "dense-neuron"), default="auto")
    pull_cmd.add_argument("--libggml", type=Path, default=None, help="optional path to ggml-base.dll / libggml-base.so (auto-detected by default)")
    pull_cmd.add_argument("--so-path", type=Path, default=None, help="optional path to harpq_sym_gemv.dll / libharpq_sym_gemv.so (auto-detected by default)")
    pull_cmd.add_argument("--native-build", type=Path, default=None, help="optional directory containing compiled HARP-Q native libraries")
    pull_cmd.add_argument("--keep-gguf", "--keep-source", dest="keep_gguf", action="store_true", help="keep downloaded source .gguf / .safetensors files after automatic packing")
    pull_cmd.add_argument("--no-rescan", action="store_true", help="do not ping running local HARP-Q servers to rescan models")
    pull_cmd.add_argument("--server-url", default=None, help="explicit running HARP-Q server URL to notify for /v1/harpq/models/rescan")
    pull_cmd.add_argument("--api-key", default=None, help="optional API key for notifying a running HARP-Q server")
    pull_cmd.add_argument("--dry-run", action="store_true", help="inspect repo and print pull/pack plan without downloading")
    pull_cmd.add_argument("--json", action="store_true", help="emit JSON output")
    pull_cmd.set_defaults(handler=_pull_model)

    push_cmd = subparsers.add_parser(
        "push",
        help="verify a local HARP-Q pack (CRC32C), generate a HF model card, and publish to Hugging Face Hub",
    )
    push_cmd.add_argument("pack_dir", help="local HARP-Q model pack directory to publish")
    push_cmd.add_argument("repo_id", help="target Hugging Face repo ID (e.g. username/Model-HARPQ)")
    push_cmd.add_argument("--token", default=None, help="Hugging Face write token (or set HF_TOKEN)")
    push_cmd.add_argument("--private", action="store_true", help="create/update target repository as private")
    push_cmd.add_argument("--base-model", default=None, help="upstream base model repo ID for YAML metadata (e.g. Qwen/Qwen3-30B-A3B)")
    push_cmd.add_argument("--license", default=None, help="SPDX license identifier for YAML metadata (e.g. apache-2.0, mit, llama3.2)")
    push_cmd.add_argument("--message", "-m", default=None, help="custom Hugging Face commit message")
    push_cmd.add_argument("--deep-verify", action="store_true", help="run exhaustive CRC32C verification across every packet before upload")
    push_cmd.add_argument("--skip-verify", action="store_true", help="skip pre-upload CRC32C verification")
    push_cmd.add_argument("--overwrite-readme", action="store_true", help="overwrite existing README.md with newly generated HARP-Q model card")
    push_cmd.add_argument("--native-build", type=Path, default=None, help="optional build dir with harpq_sym_gemv for SSE4.2 CRC32C")
    push_cmd.add_argument("--dry-run", action="store_true", help="verify pack and preview README.md + file list without uploading")
    push_cmd.add_argument("--json", action="store_true", help="emit JSON output")
    push_cmd.set_defaults(handler=_push_model)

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
    minspect.add_argument("--spec-mode", choices=("none", "lookup", "dflash2"), default="none")
    minspect.add_argument("--active-frac", type=float, default=0.4, help="HQDN0002 active neuron fraction")
    minspect.add_argument("--kv-quant", choices=("fp16", "q8_0", "k8v4", "q4_0", "k4v2", "rht2", "seal2"), default=None, help="KV cache quantization (HQDN0001: fp16|q8_0; Qwen4 QSA: q8_0|k8v4|q4_0|k4v2|rht2|seal2)")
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

    mcal = subparsers.add_parser(
        "calibrate",
        help="compute per-(layer, matrix) RCO sensitivity.json for zero-repack 8-12 GB mixed-precision",
    )
    mcal.add_argument("pack_dir", help="HQDN0001 model pack directory")
    mcal.add_argument(
        "--method",
        choices=("auto", "ppl", "energy"),
        default="auto",
        help="calibration method: auto (GPU empirical Delta-NLL if available, else CPU energy), ppl, or energy",
    )
    mcal.add_argument("--output", "-o", type=Path, default=None, help="output path (default: <pack_dir>/sensitivity.json)")
    mcal.add_argument("--text-file", type=Path, default=None, help="optional custom calibration text file for --method ppl")
    mcal.add_argument("--max-tokens", type=int, default=160, help="max calibration tokens for --method ppl (default: 160)")
    mcal.add_argument("--native-build", type=Path, default=None, help="directory containing compiled HARP-Q CUDA binaries")
    mcal.add_argument("--json", action="store_true", help="emit JSON output")
    mcal.set_defaults(handler=_model_calibrate)

    def _add_runtime_args(p: argparse.ArgumentParser, *, optional_pack: bool = False) -> None:
        if optional_pack:
            p.add_argument(
                "pack_dir",
                nargs="?",
                default=None,
                help="HARP-Q model pack directory or parent models folder (optional when --models-dir / HARPQ_MODELS_DIR is set)",
            )
        else:
            p.add_argument("pack_dir", help="HARP-Q model pack directory")
        p.add_argument("--vram", default="auto", help="VRAM budget (e.g. 4G, 8G, 12G, 16G, auto)")
        p.add_argument("--max-seq", type=int, default=2048, help="maximum sequence context length")
        p.add_argument("--mode", default="auto", help="engine mode override")
        p.add_argument("--prefix", type=int, choices=(1, 2), default=None, help="dense prefix (1 or 2)")
        p.add_argument("--spec-mode", choices=("none", "lookup", "dflash2"), default="none", help="lossless speculative decoding (lookup | dflash2)")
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
        p.add_argument("--kv-quant", choices=("fp16", "q8_0", "k8v4", "q4_0", "k4v2", "rht2", "seal2"), default=None, help="KV cache quantization (HQDN0001: fp16|q8_0; Qwen4 QSA: q8_0|k8v4|q4_0|k4v2|rht2|seal2)")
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
        help="start an OpenAI/vLLM + Anthropic + Ollama-compatible HTTP/SSE/NDJSON API server with on-demand multi-model loading",
    )
    _add_runtime_args(serve_cmd, optional_pack=True)
    serve_cmd.add_argument(
        "--models-dir",
        action="append",
        default=[],
        help="directory to scan for HARP-Q model packs for Ollama-style on-demand loading & hot-swap (repeatable; also reads HARPQ_MODELS_DIR)",
    )
    serve_cmd.add_argument(
        "--max-loaded-models",
        type=int,
        default=1,
        help="maximum number of models kept resident in GPU VRAM simultaneously before LRU hot-swap (default: 1)",
    )
    serve_cmd.add_argument(
        "--keep-alive",
        default="-1",
        help="default Ollama-style idle TTL before unloading model from VRAM (e.g. '5m', '300s', '0', or '-1' for forever)",
    )
    serve_cmd.add_argument(
        "--model-alias",
        action="append",
        default=[],
        help="explicit model alias mapping ALIAS=TARGET_MODEL_ID (repeatable, e.g. claude-sonnet-4-6=qwen4-35b-a3b)",
    )
    serve_cmd.add_argument(
        "--lazy",
        action="store_true",
        help="do not preload initial pack at startup; boot instantly at 0 GB VRAM and load on first request",
    )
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
        "--default-max-tokens",
        type=int,
        default=None,
        help="default max generated tokens when client omits max_tokens / num_predict=-1 (default: min(524288, max_seq, max_tokens_cap))",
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
