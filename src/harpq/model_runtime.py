"""Unified HARP-Q model pack inspector, CRC32C integrity verifier, and preflight resource planner.

Handles the standalone small-PC streaming formats:
  - ``HQMOE001`` (zero-Host-RAM-mirror Qwen3 MoE streaming -> ``harpq_run_moe``)
  - ``HQGOE001`` (zero-Host-RAM-mirror gpt-oss MoE g=32    -> ``harpq_run_gptoss``)
  - ``HQGLM001`` (zero-Host-RAM-mirror GLM-5.3 MoE+MLA     -> ``harpq_run_glm5``)
  - ``HQQW4001`` (zero-Host-RAM-mirror Qwen4-35B-A3B hybrid-> ``harpq_run_qwen4``)
  - ``HQDN0001`` (pipelined dense layer streaming          -> ``harpq_run_dense_stream``)
  - ``HQDN0002`` (exact-sector per-neuron io_uring         -> ``harpq_run_dense_neuron``)
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .gguf_tokenizer import TOKENIZER_FILENAME
from .hardware import basic_profile
from .integrity import crc32c

SECTOR_ALIGN = 4096
_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([kmgKMG]?i?[bB]?)\s*$")


class PreflightError(RuntimeError):
    """Raised when a model pack, disk/VRAM/RAM budget, or host lacks a prerequisite."""


def parse_size_gb(spec: str | float | int | None) -> float | None:
    """Parse human memory specifications such as 'auto', '4G', '12GB', '8192M', or numeric GB."""
    if spec is None:
        return None
    if isinstance(spec, (int, float)):
        val = float(spec)
        if val <= 0:
            raise ValueError(f"VRAM budget must be positive, got {spec}")
        return val
    text = str(spec).strip()
    if not text or text.lower() == "auto":
        return None
    m = _SIZE_RE.match(text)
    if not m:
        raise ValueError(f"Invalid size specification {spec!r}; use e.g. '4G', '12GB', '8192M', or 'auto'")
    num = float(m.group(1))
    unit = m.group(2).lower()
    if num <= 0:
        raise ValueError(f"Size must be positive, got {spec!r}")
    if unit in ("", "g", "gb", "gib"):
        return num
    if unit in ("m", "mb", "mib"):
        return num / 1024.0
    if unit in ("k", "kb", "kib"):
        return num / (1024.0 * 1024.0)
    if unit == "b":
        return num / 1e9
    raise ValueError(f"Unsupported size unit in {spec!r}")


@dataclass(frozen=True)
class GpuDevice:
    index: int
    name: str
    total_vram_gb: float
    free_vram_gb: float
    utilization_pct: float = 0.0

    @property
    def used_vram_gb(self) -> float:
        return max(0.0, self.total_vram_gb - self.free_vram_gb)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "total_vram_gb": round(self.total_vram_gb, 3),
            "free_vram_gb": round(self.free_vram_gb, 3),
            "used_vram_gb": round(self.used_vram_gb, 3),
            "utilization_pct": round(self.utilization_pct, 1),
        }


@dataclass(frozen=True)
class HostResources:
    platform_name: str
    machine: str
    total_ram_gb: float
    available_ram_gb: float
    free_disk_gb: float
    cuda_available: bool
    io_uring_available: bool
    gpu_name: str | None = None
    gpu_total_vram_gb: float | None = None
    gpu_free_vram_gb: float | None = None
    gpus: tuple[GpuDevice, ...] = ()

    @property
    def effective_gpus(self) -> tuple[GpuDevice, ...]:
        if self.gpus:
            return self.gpus
        if self.gpu_name is not None or self.gpu_total_vram_gb is not None:
            return (
                GpuDevice(
                    index=0,
                    name=self.gpu_name or "CUDA GPU",
                    total_vram_gb=float(self.gpu_total_vram_gb or 0.0),
                    free_vram_gb=float(self.gpu_free_vram_gb or self.gpu_total_vram_gb or 0.0),
                ),
            )
        return ()

    @property
    def gpu_count(self) -> int:
        return len(self.effective_gpus)

    @property
    def total_vram_gb(self) -> float:
        return sum(g.total_vram_gb for g in self.effective_gpus)

    @property
    def total_free_vram_gb(self) -> float:
        return sum(g.free_vram_gb for g in self.effective_gpus)

    def to_dict(self) -> dict[str, Any]:
        eff = self.effective_gpus
        return {
            "platform": self.platform_name,
            "machine": self.machine,
            "total_ram_gb": round(self.total_ram_gb, 3),
            "available_ram_gb": round(self.available_ram_gb, 3),
            "free_disk_gb": round(self.free_disk_gb, 3),
            "cuda_available": self.cuda_available,
            "io_uring_available": self.io_uring_available,
            "gpu_name": self.gpu_name,
            "gpu_total_vram_gb": round(self.gpu_total_vram_gb, 3) if self.gpu_total_vram_gb is not None else None,
            "gpu_free_vram_gb": round(self.gpu_free_vram_gb, 3) if self.gpu_free_vram_gb is not None else None,
            "gpu_count": len(eff),
            "total_vram_gb": round(sum(g.total_vram_gb for g in eff), 3),
            "total_free_vram_gb": round(sum(g.free_vram_gb for g in eff), 3),
            "gpus": [g.to_dict() for g in eff],
        }


def _query_host_ram_gb() -> tuple[float, float]:
    if os.name == "nt":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                gb = 1024.0 ** 3
                return stat.ullTotalPhys / gb, stat.ullAvailPhys / gb
        except (OSError, AttributeError):
            pass
        return 0.0, 0.0

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        total_kb = avail_kb = 0
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
        if total_kb > 0:
            return total_kb / (1024.0 * 1024.0), (avail_kb or total_kb) / (1024.0 * 1024.0)
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        total_gb = (pages * page_sz) / (1024.0 ** 3)
        return total_gb, total_gb * 0.75
    except (ValueError, OSError, AttributeError):
        return 0.0, 0.0


def _query_nvidia_gpus() -> tuple[GpuDevice, ...]:
    """Auto-detect all visible NVIDIA GPUs via nvidia-smi, honoring CUDA_VISIBLE_DEVICES if set."""
    if shutil.which("nvidia-smi") is None:
        return ()
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        all_gpus: dict[int, GpuDevice] = {}
        ordered_all: list[GpuDevice] = []
        for ln in out.strip().splitlines():
            ln = ln.strip()
            if not ln:
                continue
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) < 4:
                continue
            try:
                idx = int(parts[0])
                name = parts[1]
                tot_gb = float(parts[2]) / 1024.0
                free_gb = float(parts[3]) / 1024.0
                util = float(parts[4]) if len(parts) >= 5 and parts[4].replace(".", "", 1).isdigit() else 0.0
            except ValueError:
                continue
            dev = GpuDevice(index=idx, name=name, total_vram_gb=tot_gb, free_vram_gb=free_gb, utilization_pct=util)
            all_gpus[idx] = dev
            ordered_all.append(dev)
        if not ordered_all:
            return ()

        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if vis:
            if vis in ("-1", "none", "NoDevFiles"):
                return ()
            tokens = [t.strip() for t in vis.split(",") if t.strip()]
            if tokens and all(t.isdigit() for t in tokens):
                selected: list[GpuDevice] = []
                for t in tokens:
                    g = all_gpus.get(int(t))
                    if g is not None and g not in selected:
                        selected.append(g)
                if selected:
                    return tuple(selected)
        return tuple(ordered_all)
    except (OSError, subprocess.SubprocessError, ValueError):
        return ()


def _query_nvidia_vram() -> tuple[str | None, float | None, float | None]:
    gpus = _query_nvidia_gpus()
    if not gpus:
        return None, None, None
    first = gpus[0]
    return first.name, first.total_vram_gb, first.free_vram_gb


def parse_gpu_spec(
    spec: str | Sequence[int] | None,
    available: Sequence[GpuDevice],
) -> tuple[list[GpuDevice], bool]:
    """Resolve ``--gpus`` ('auto', 'all', '0', '0,2,3', or [0, 2]) against detected GPUs.

    Returns ``(selected_gpus, is_explicit)``.
    """
    if spec is None:
        return list(available), False
    if isinstance(spec, str):
        norm = spec.strip().lower()
        if not norm or norm in ("auto", "all"):
            return list(available), (norm == "all")
        raw_tokens = [t.strip() for t in norm.split(",") if t.strip()]
        if not raw_tokens or not all(t.isdigit() for t in raw_tokens):
            raise PreflightError(f"Invalid --gpus specification {spec!r}; use 'auto', 'all', or comma-separated indices (e.g. '0,1,2').")
        wanted = [int(t) for t in raw_tokens]
    else:
        wanted = [int(x) for x in spec]

    # Deduplicate preserving requested order
    dedup: list[int] = []
    for idx in wanted:
        if idx < 0:
            raise PreflightError(f"GPU index must be >= 0, got {idx}")
        if idx not in dedup:
            dedup.append(idx)

    if not available:
        # Offline/CPU planning with explicit GPU indices: synthesize uniform placeholders
        return [GpuDevice(index=idx, name=f"CUDA GPU {idx}", total_vram_gb=0.0, free_vram_gb=0.0) for idx in dedup], True

    by_idx = {g.index: g for g in available}
    chosen: list[GpuDevice] = []
    for idx in dedup:
        if idx not in by_idx:
            avail_csv = ",".join(str(g.index) for g in available)
            raise PreflightError(f"Requested GPU {idx} not found among visible GPUs ({avail_csv}).")
        chosen.append(by_idx[idx])
    return chosen, True


def query_host_resources(disk_path: Path | str | None = None) -> HostResources:
    prof = basic_profile()
    total_ram, avail_ram = _query_host_ram_gb()
    check_path = Path(disk_path) if disk_path else Path.cwd()
    while not check_path.exists() and check_path.parent != check_path:
        check_path = check_path.parent
    try:
        free_disk_gb = shutil.disk_usage(check_path).free / 1e9
    except OSError:
        free_disk_gb = 0.0
    gpus = _query_nvidia_gpus()
    gpu_name = gpus[0].name if gpus else None
    gpu_total = gpus[0].total_vram_gb if gpus else None
    gpu_free = gpus[0].free_vram_gb if gpus else None
    return HostResources(
        platform_name=platform.system(),
        machine=platform.machine(),
        total_ram_gb=total_ram,
        available_ram_gb=avail_ram,
        free_disk_gb=free_disk_gb,
        cuda_available=bool(prof.cuda_available or len(gpus) > 0),
        io_uring_available=bool(prof.io_uring_available),
        gpu_name=gpu_name,
        gpu_total_vram_gb=gpu_total,
        gpu_free_vram_gb=gpu_free,
        gpus=gpus,
    )


def _candidate_dirs(native_build: Path | str | None = None) -> list[Path]:
    dirs: list[Path] = []
    subpaths = (
        "",
        "Release",
        "bin",
        "bin/Release",
        "lib",
        "lib/Release",
        "native",
        "native/Release",
        "native/engines",
        "native/cuda",
        "cuda",
    )
    if native_build is not None:
        nb = Path(native_build)
        for sub in subpaths:
            dirs.append(nb / sub if sub else nb)
    env_dir = os.environ.get("HARPQ_NATIVE_BUILD")
    if env_dir:
        eb = Path(env_dir)
        for sub in subpaths:
            dirs.append(eb / sub if sub else eb)

    repo_root = Path(__file__).resolve().parents[2]
    for base in (Path.cwd(), repo_root):
        for rel in (
            "build/bin",
            "build/bin/Release",
            "build/lib",
            "build/lib/Release",
            "build/Release",
            "build/native",
            "build/native/Release",
            "build/native/cuda",
            "build/native-cuda/bin",
            "build/native-cuda/bin/Release",
            "build/native-cuda/lib",
            "build/native-cuda/native",
            "build/native-cuda/native/cuda",
            "build/cuda/native/cuda",
            "build/release/bin",
            "build/release/native/cuda",
            "build",
        ):
            dirs.append(base / rel)

    home = Path.home()
    dirs.extend(
        [
            home / ".local" / "bin",
            home / ".local" / "lib",
            home / ".local" / "share" / "harpq" / "bin",
            home / ".local" / "share" / "harpq" / "lib",
            Path("/usr/local/bin"),
            Path("/usr/local/lib"),
            Path("/tmp/harpq-build/native/cuda"),
        ]
    )
    return dirs


def find_native_binary(binary_name: str, native_build: Path | str | None = None) -> Path | None:
    """Locate a compiled HARP-Q native CUDA binary across explicit/env/standard build & install paths."""
    is_win = os.name == "nt"
    names = [f"{binary_name}.exe", f"{binary_name}.bat", f"{binary_name}.cmd", binary_name] if is_win else [binary_name]
    for d in _candidate_dirs(native_build):
        for name in names:
            cand = d / name
            if cand.is_file() and (is_win or os.access(cand, os.X_OK)):
                return cand
    for name in names:
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def find_native_library(lib_name: str, native_build: Path | str | None = None) -> Path | None:
    """Locate a compiled HARP-Q shared library (.so on Linux, .dll on Windows, .dylib on macOS)."""
    stem = lib_name
    if stem.startswith("lib"):
        stem = stem[3:]
    for ext in (".so", ".dll", ".dylib"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    if os.name == "nt":
        names = [f"{stem}.dll", f"lib{stem}.dll", lib_name]
    elif platform.system() == "Darwin":
        names = [f"lib{stem}.dylib", lib_name]
    else:
        names = [lib_name, f"lib{stem}.so"]

    for d in _candidate_dirs(native_build):
        for name in names:
            cand = d / name
            if cand.is_file():
                return cand
    return None


def find_libggml(explicit: Path | str | None = None, native_build: Path | str | None = None) -> Path | None:
    """Locate ggml-base shared library (.dll on Windows, .so on Linux, .dylib on macOS) automatically."""
    if explicit is not None:
        p = Path(explicit).expanduser()
        if p.is_file():
            return p
    env_p = os.environ.get("HARPQ_LIBGGML", "").strip()
    if env_p:
        ep = Path(env_p).expanduser()
        if ep.is_file():
            return ep

    is_win = os.name == "nt"
    if is_win:
        names = ("ggml-base.dll", "libggml-base.dll", "libggml-base.so")
    elif platform.system() == "Darwin":
        names = ("libggml-base.dylib", "libggml-base.so")
    else:
        names = ("libggml-base.so", "libggml-base.so.0")

    repo_root = Path(__file__).resolve().parents[2]
    search_dirs: list[Path] = []
    search_dirs.extend(_candidate_dirs(native_build))
    for base in (Path.cwd(), repo_root):
        search_dirs.extend(
            [
                base / "build/llama.cpp/build/bin",
                base / "build/llama.cpp/build/bin/Release",
                base / "llama.cpp/build/bin",
                base / "llama.cpp/build/bin/Release",
            ]
        )
    if is_win:
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            search_dirs.append(Path(local_app) / "Programs" / "Ollama" / "lib" / "ollama")
        prog_files = os.environ.get("ProgramFiles", "").strip()
        if prog_files:
            search_dirs.append(Path(prog_files) / "Ollama" / "lib" / "ollama")
        search_dirs.extend(
            [
                Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "lib" / "ollama",
                Path("C:/Program Files/Ollama/lib/ollama"),
            ]
        )
    else:
        search_dirs.extend(
            [
                Path("/work/llama.cpp/build/bin"),
                Path("/usr/local/lib/ollama"),
                Path("/usr/lib/ollama"),
                Path("/usr/local/lib"),
            ]
        )
    # Also probe Python site-packages (e.g., llama-cpp-python bundled libggml-base)
    for sp in sys.path:
        if not sp:
            continue
        sp_path = Path(sp)
        search_dirs.extend([sp_path / "llama_cpp" / "lib", sp_path / "lib"])

    seen: set[str] = set()
    for d in search_dirs:
        try:
            key = str(d.resolve()).lower()
            if key in seen or not d.is_dir():
                continue
            seen.add(key)
        except OSError:
            continue
        for name in names:
            cand = d / name
            try:
                if cand.is_file():
                    return cand
            except OSError:
                continue
    return None


def _make_fast_crc32c(native_build: Path | str | None = None):
    """Return ``(crc_fn, backend_name)`` using hardware SSE4.2 libharpq_sym_gemv.so when present."""
    lib_path = find_native_library("libharpq_sym_gemv.so", native_build=native_build)
    if lib_path is not None:
        try:
            lib = ctypes.CDLL(str(lib_path))
            fn = lib.harpq_crc32c
            fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
            fn.restype = ctypes.c_uint32
            test_buf = ctypes.create_string_buffer(b"123456789", 9)
            if int(fn(ctypes.addressof(test_buf), 9, 0)) == 0xE3069283:

                def _native_crc(data: bytes | bytearray | memoryview) -> int:
                    n = len(data)
                    if n == 0:
                        return 0
                    if isinstance(data, bytes):
                        return int(fn(ctypes.cast(ctypes.c_char_p(data), ctypes.c_void_p), n, 0))
                    if isinstance(data, memoryview) and data.readonly:
                        b = data.tobytes()
                        return int(fn(ctypes.cast(ctypes.c_char_p(b), ctypes.c_void_p), n, 0))
                    arr = (ctypes.c_char * n).from_buffer(data)
                    return int(fn(ctypes.addressof(arr), n, 0))

                return _native_crc, "native_sse42"
        except (OSError, AttributeError):
            pass
    return crc32c, "python_ref"


@dataclass(frozen=True)
class ModelPackInfo:
    pack_dir: Path
    format: str  # HQMOE001 | HQDN0001 | HQDN0002
    model_name: str
    n_layers: int
    hidden: int
    inter: int
    q_dim: int
    kv_dim: int
    head_dim: int
    n_heads: int
    n_kv_heads: int
    vocab: int
    n_experts: int
    top_k: int
    disk_bytes: int
    trunk_bytes: int
    emb_bytes: int
    stage_files: dict[str, int]
    available_stages: list[int]
    has_tokenizer: bool
    source_gguf: str | None
    min_vram_gb: float
    recommended_vram_gb: float
    estimated_host_rss_gb: float
    kv_bytes_per_token: int
    manifest: dict[str, Any] = field(repr=False)

    @property
    def engine_binary_name(self) -> str:
        if self.format == "HQMOE001":
            return "harpq_run_moe"
        if self.format == "HQGOE001":
            return "harpq_run_gptoss"
        if self.format == "HQGLM001":
            return "harpq_run_glm5"
        if self.format == "HQQW4001":
            return "harpq_run_qwen4"
        if self.format == "HQDN0001":
            return "harpq_run_dense_stream"
        if self.format == "HQDN0002":
            return "harpq_run_dense_neuron"
        raise PreflightError(f"Unsupported HARP-Q pack format: {self.format}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "pack_dir": str(self.pack_dir),
            "format": self.format,
            "model_name": self.model_name,
            "engine_binary": self.engine_binary_name,
            "n_layers": self.n_layers,
            "hidden": self.hidden,
            "inter": self.inter,
            "q_dim": self.q_dim,
            "kv_dim": self.kv_dim,
            "head_dim": self.head_dim,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "vocab": self.vocab,
            "n_experts": self.n_experts,
            "top_k": self.top_k,
            "disk_gb": round(self.disk_bytes / 1e9, 3),
            "disk_bytes": self.disk_bytes,
            "trunk_mb": round(self.trunk_bytes / 1e6, 2),
            "emb_mb": round(self.emb_bytes / 1e6, 2),
            "stage_files": self.stage_files,
            "available_stages": self.available_stages,
            "has_tokenizer": self.has_tokenizer,
            "source_gguf": self.source_gguf,
            "min_vram_gb": round(self.min_vram_gb, 2),
            "recommended_vram_gb": round(self.recommended_vram_gb, 2),
            "estimated_host_rss_gb": round(self.estimated_host_rss_gb, 3),
            "kv_bytes_per_token": self.kv_bytes_per_token,
        }


_QWEN4_KV_BLOCK_BYTES: dict[str, tuple[int, int]] = {
    "q8_0": (34, 34),
    "k8v4": (34, 18),
    "q4_0": (18, 18),
    "k4v2": (18, 10),
    "rht2": (10, 10),
    "seal2": (10, 10),
}


def _qwen4_kv_bytes_per_token(manifest: dict[str, Any], kv_quant: str = "q8_0") -> int:
    qkey = kv_quant.strip().lower()
    if qkey not in _QWEN4_KV_BLOCK_BYTES:
        raise PreflightError(
            f"Unsupported --kv-quant {kv_quant!r}; choose from {sorted(_QWEN4_KV_BLOCK_BYTES)}"
        )
    kb, vb = _QWEN4_KV_BLOCK_BYTES[qkey]
    n_layers = int(manifest["n_layers"])
    n_full_layers = int(manifest.get("n_full_layers", max(1, n_layers // 4)))
    n_kv_heads = int(manifest["n_kv_heads"])
    head_dim = int(manifest["head_dim"])
    n_blocks = max(1, head_dim // 32)
    # Compressed K + V cache plus pooled Q8_128 indexer keys (33 B/tok/layer)
    return n_full_layers * (n_kv_heads * n_blocks * (kb + vb) + 33)


def _dense_kv_bytes(
    manifest: dict[str, Any],
    max_seq: int,
    max_batch: int = 128,
    kv_quant: str = "fp16",
) -> int:
    """Exact K+V cache bytes for HQDN0001 (FP16 or Q8_0, accounting for hybrid SWA + global NoPE layers)."""
    qkey = (kv_quant or "fp16").strip().lower()
    if qkey not in ("fp16", "q8_0"):
        raise PreflightError(
            f"Unsupported HQDN0001 --kv-quant {kv_quant!r}; choose from ['fp16', 'q8_0']"
        )
    n_layers = int(manifest["n_layers"])
    kv_dim = int(manifest["kv_dim"])
    head_dim = int(manifest.get("head_dim") or 128)
    n_kv_heads = int(manifest.get("n_kv_heads") or max(1, kv_dim // max(1, head_dim)))
    sw = int(manifest.get("sliding_window") or 0)
    n_global = int(manifest.get("n_global_layers") or n_layers)
    n_local = int(manifest.get("n_local_layers") or max(0, n_layers - n_global))
    if qkey == "q8_0":
        # Per KV head per token: head_dim int8 + (head_dim // 32) FP16 scales for K and V (1.882x smaller)
        per_layer_tok_b = 2 * n_kv_heads * (head_dim + (head_dim // 32) * 2)
    else:
        per_layer_tok_b = 2 * kv_dim * 2  # FP16 K + FP16 V
    if sw > 0 and n_local > 0:
        local_cap = min(max_seq, sw + max_batch)
        return (n_global * max_seq + n_local * local_cap) * per_layer_tok_b
    return n_layers * max_seq * per_layer_tok_b


def inspect_model_pack(pack_dir: Path | str) -> ModelPackInfo:
    """Inspect a HARP-Q streaming model pack directory and compute memory footprints."""
    pdir = Path(pack_dir)
    if not pdir.is_dir():
        raise FileNotFoundError(f"HARP-Q pack directory not found: {pdir}")
    mpath = pdir / "manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Missing manifest.json in HARP-Q pack directory: {pdir}")

    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreflightError(f"Corrupt manifest.json in {pdir}: {exc}") from exc

    fmt = str(manifest.get("format", ""))
    if fmt not in ("HQMOE001", "HQGOE001", "HQGLM001", "HQQW4001", "HQDN0001", "HQDN0002"):
        raise PreflightError(
            f"Unsupported pack format {fmt!r} in {pdir} "
            "(expected HQMOE001, HQGOE001, HQGLM001, HQQW4001, HQDN0001, or HQDN0002)."
        )

    n_layers = int(manifest["n_layers"])
    hidden = int(manifest["hidden"])
    inter = int(manifest.get("inter", manifest.get("exp_inter", 0)))
    n_heads = int(manifest["n_heads"])
    if fmt == "HQGLM001":
        qk_head = int(manifest["qk_nope_dim"]) + int(manifest["qk_rope_dim"])
        q_dim = n_heads * qk_head
        kv_dim = int(manifest["kv_lora_rank"]) + int(manifest["qk_rope_dim"])
        head_dim = qk_head
        n_kv_heads = 1
        kv_bytes_per_token = n_layers * kv_dim * 2  # Compressed latent MLA K=V cache (FP16)
    elif fmt == "HQQW4001":
        head_dim = int(manifest["head_dim"])
        n_kv_heads = int(manifest["n_kv_heads"])
        q_dim = n_heads * head_dim
        kv_dim = n_kv_heads * head_dim
        kv_bytes_per_token = _qwen4_kv_bytes_per_token(manifest, "q8_0")
    else:
        q_dim = int(manifest["q_dim"])
        kv_dim = int(manifest["kv_dim"])
        head_dim = int(manifest["head_dim"])
        n_kv_heads = int(manifest["n_kv_heads"])
        sw = int(manifest.get("sliding_window") or 0)
        n_global = int(manifest.get("n_global_layers") or n_layers)
        eff_kv_layers = n_global if (fmt == "HQDN0001" and sw > 0 and n_global < n_layers) else n_layers
        kv_bytes_per_token = 2 * eff_kv_layers * kv_dim * 2  # Asymptotic FP16 K + FP16 V per token
    vocab = int(manifest["vocab"])
    n_experts = int(manifest.get("n_experts", 0))
    top_k = int(manifest.get("top_k", 0))
    model_name = str(manifest.get("model_name", pdir.name))

    emb_path = pdir / "token_embd_f16.bin"
    if not emb_path.is_file():
        raise FileNotFoundError(f"Missing required embedding file: {emb_path}")
    emb_bytes = emb_path.stat().st_size

    stage_files: dict[str, int] = {}
    avail_stages: list[int] = []
    if fmt == "HQMOE001":
        trunk_path = pdir / "trunk_moe.bin"
        signs_path = pdir / "rht_signs_4096.bin"
        if not trunk_path.is_file():
            raise FileNotFoundError(f"Missing required trunk file: {trunk_path}")
        if not signs_path.is_file():
            raise FileNotFoundError(f"Missing required RHT sign file: {signs_path}")
        trunk_bytes = trunk_path.stat().st_size
        for st, fname in ((0, "experts_s0.bin"), (1, "experts_s1.bin"), (2, "experts_s2.bin")):
            fp = pdir / fname
            if fp.is_file():
                stage_files[fname] = fp.stat().st_size
                avail_stages.append(st)
        if 0 not in avail_stages:
            raise FileNotFoundError(f"Missing mandatory base stage file: {pdir / 'experts_s0.bin'}")
        kv_2k_gb = (kv_bytes_per_token * 2048) / 1e9
        min_vram_gb = (trunk_bytes / 1e9) + kv_2k_gb + 1.85  # paged mode with >=512MB expert cache + CUDA ctx
        all_p2_bytes = stage_files.get("experts_s0.bin", 0) + stage_files.get("experts_s1.bin", 0)
        rec_vram_gb = (trunk_bytes + all_p2_bytes) / 1e9 + kv_2k_gb + 1.35
        host_rss_gb = 0.22
    elif fmt == "HQGOE001":
        trunk_path = pdir / "trunk_gptoss.bin"
        signs_path = pdir / "rht_signs_4096.bin"
        if not trunk_path.is_file():
            raise FileNotFoundError(f"Missing required trunk file: {trunk_path}")
        if not signs_path.is_file():
            raise FileNotFoundError(f"Missing required RHT sign file: {signs_path}")
        trunk_bytes = trunk_path.stat().st_size
        for st, fname in ((0, "experts_s0.bin"), (1, "experts_s1.bin")):
            fp = pdir / fname
            if fp.is_file():
                stage_files[fname] = fp.stat().st_size
                avail_stages.append(st)
        if 0 not in avail_stages:
            raise FileNotFoundError(f"Missing mandatory base stage file: {pdir / 'experts_s0.bin'}")
        kv_2k_gb = (kv_bytes_per_token * 2048) / 1e9
        min_vram_gb = (trunk_bytes / 1e9) + kv_2k_gb + 1.55  # paged mode with >=512MB expert cache + CUDA ctx
        all_p2_bytes = stage_files.get("experts_s0.bin", 0) + stage_files.get("experts_s1.bin", 0)
        rec_vram_gb = min((trunk_bytes + all_p2_bytes) / 1e9 + kv_2k_gb + 1.35, 16.0)
        host_rss_gb = 0.35
    elif fmt == "HQGLM001":
        trunk_path = pdir / "trunk_glm5.bin"
        signs_path = pdir / "rht_signs.bin"
        if not trunk_path.is_file():
            raise FileNotFoundError(f"Missing required trunk file: {trunk_path}")
        if not signs_path.is_file():
            raise FileNotFoundError(f"Missing required RHT sign file: {signs_path}")
        trunk_bytes = trunk_path.stat().st_size
        for st, fname in ((0, "experts_s0.bin"), (1, "experts_s1.bin")):
            fp = pdir / fname
            if fp.is_file():
                stage_files[fname] = fp.stat().st_size
                avail_stages.append(st)
        if 0 not in avail_stages:
            raise FileNotFoundError(f"Missing mandatory base stage file: {pdir / 'experts_s0.bin'}")
        kv_2k_gb = (kv_bytes_per_token * 2048) / 1e9
        min_vram_gb = (trunk_bytes / 1e9) + kv_2k_gb + 1.50
        all_p2_bytes = stage_files.get("experts_s0.bin", 0) + stage_files.get("experts_s1.bin", 0)
        rec_vram_gb = min((trunk_bytes + all_p2_bytes) / 1e9 + kv_2k_gb + 1.35, 22.0)
        host_rss_gb = 0.40
    elif fmt == "HQQW4001":
        trunk_path = pdir / "trunk_qwen4.bin"
        signs_path = pdir / "rht_signs.bin"
        if not trunk_path.is_file():
            raise FileNotFoundError(f"Missing required trunk file: {trunk_path}")
        if not signs_path.is_file():
            raise FileNotFoundError(f"Missing required RHT sign file: {signs_path}")
        trunk_bytes = trunk_path.stat().st_size
        for st, fname in ((0, "experts_s0.bin"), (1, "experts_s1.bin"), (2, "experts_s2.bin")):
            fp = pdir / fname
            if fp.is_file():
                stage_files[fname] = fp.stat().st_size
                avail_stages.append(st)
        if 0 not in avail_stages:
            raise FileNotFoundError(f"Missing mandatory base stage file: {pdir / 'experts_s0.bin'}")
        kv_2k_gb = (kv_bytes_per_token * 2048) / 1e9
        min_vram_gb = (trunk_bytes / 1e9) + kv_2k_gb + 1.65
        all_p2_bytes = stage_files.get("experts_s0.bin", 0) + stage_files.get("experts_s1.bin", 0)
        rec_vram_gb = min((trunk_bytes + all_p2_bytes) / 1e9 + kv_2k_gb + 1.50, 22.0)
        host_rss_gb = 0.35
    elif fmt == "HQDN0001":
        trunk_path = pdir / "trunk_dense.bin"
        signs_path = pdir / "rht_signs_max.bin"
        if not trunk_path.is_file():
            raise FileNotFoundError(f"Missing required trunk file: {trunk_path}")
        if not signs_path.is_file():
            raise FileNotFoundError(f"Missing required RHT sign file: {signs_path}")
        trunk_bytes = trunk_path.stat().st_size
        for st, fname in ((0, "layers_s0.bin"), (1, "layers_s1.bin")):
            fp = pdir / fname
            if fp.is_file():
                stage_files[fname] = fp.stat().st_size
                avail_stages.append(st)
        if 0 not in avail_stages:
            raise FileNotFoundError(f"Missing mandatory base stage file: {pdir / 'layers_s0.bin'}")
        kv_2k_gb = _dense_kv_bytes(manifest, 2048) / 1e9
        layer_p2_b = int(manifest["layer_s0_pkt_bytes"]) + (
            int(manifest["layer_s1_pkt_bytes"]) if 1 in avail_stages else 0
        )
        min_vram_gb = (trunk_bytes + 2 * layer_p2_b) / 1e9 + kv_2k_gb + 1.25
        rec_vram_gb = min((trunk_bytes + n_layers * layer_p2_b) / 1e9 + kv_2k_gb + 1.35, 22.0)
        host_rss_gb = 0.55 if hidden >= 8192 else 0.25
    else:  # HQDN0002
        trunk_path = pdir / "trunk_dense.bin"
        signs_path = pdir / "rht_signs_max.bin"
        core_path = pdir / "layers_core.bin"
        neur_path = pdir / "layers_neurons.bin"
        for req in (trunk_path, signs_path, core_path, neur_path):
            if not req.is_file():
                raise FileNotFoundError(f"Missing required HQDN0002 file: {req}")
        trunk_bytes = trunk_path.stat().st_size
        stage_files["layers_core.bin"] = core_path.stat().st_size
        stage_files["layers_neurons.bin"] = neur_path.stat().st_size
        avail_stages = [0, 1]
        kv_2k_gb = (kv_bytes_per_token * 2048) / 1e9
        core_pkt = int(manifest["core_pkt_bytes"])
        neur_layer = inter * int(manifest["neuron_rec_bytes"])
        min_vram_gb = (trunk_bytes + 2 * core_pkt + neur_layer) / 1e9 + kv_2k_gb + 0.65
        rec_vram_gb = (trunk_bytes + n_layers * core_pkt + neur_layer) / 1e9 + kv_2k_gb + 0.75
        host_rss_gb = 0.55 if hidden >= 8192 else 0.25

    disk_bytes = trunk_bytes + emb_bytes + sum(stage_files.values())
    return ModelPackInfo(
        pack_dir=pdir,
        format=fmt,
        model_name=model_name,
        n_layers=n_layers,
        hidden=hidden,
        inter=inter,
        q_dim=q_dim,
        kv_dim=kv_dim,
        head_dim=head_dim,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        vocab=vocab,
        n_experts=n_experts,
        top_k=top_k,
        disk_bytes=disk_bytes,
        trunk_bytes=trunk_bytes,
        emb_bytes=emb_bytes,
        stage_files=stage_files,
        available_stages=avail_stages,
        has_tokenizer=(pdir / TOKENIZER_FILENAME).is_file(),
        source_gguf=manifest.get("source_gguf"),
        min_vram_gb=min_vram_gb,
        recommended_vram_gb=rec_vram_gb,
        estimated_host_rss_gb=host_rss_gb,
        kv_bytes_per_token=kv_bytes_per_token,
        manifest=manifest,
    )


@dataclass(frozen=True)
class PackVerificationReport:
    pack_dir: str
    format: str
    verified: bool
    trunk_sections_checked: int
    packets_checked: int
    neurons_checked: int
    deep: bool
    errors: list[str]
    warnings: list[str]
    crc32c_backend: str = "python_ref"

    def to_dict(self) -> dict[str, Any]:
        return {
            "pack_dir": self.pack_dir,
            "format": self.format,
            "verified": self.verified,
            "trunk_sections_checked": self.trunk_sections_checked,
            "packets_checked": self.packets_checked,
            "neurons_checked": self.neurons_checked,
            "deep": self.deep,
            "crc32c_backend": self.crc32c_backend,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def _select_indices(total: int, *, deep: bool, sample_count: int) -> list[int]:
    if total <= 0:
        return []
    if deep or total <= sample_count:
        return list(range(total))
    step = max(1, (total - 1) // max(1, sample_count - 1))
    idxs = sorted(set(list(range(0, total, step)) + [total - 1]))
    return idxs


def verify_model_pack(
    pack_dir: Path | str,
    *,
    deep: bool = False,
    sample_count: int = 8,
    native_build: Path | str | None = None,
) -> PackVerificationReport:
    """Verify binary header magic, 4096B sector alignment, and Castagnoli CRC32C checksums."""
    info = inspect_model_pack(pack_dir)
    pdir = info.pack_dir
    crc_fn, crc_backend = _make_fast_crc32c(native_build=native_build)
    errors: list[str] = []
    warnings: list[str] = []
    trunk_checked = 0
    packets_checked = 0
    neurons_checked = 0

    if not info.has_tokenizer:
        warnings.append(
            f"Missing {TOKENIZER_FILENAME}; run `harpq pack <gguf> --output {pdir} --export-tokenizer-only` "
            "before using `harpq run`, `harpq chat`, or `harpq serve`."
        )

    # Check 4096B sector alignment of packet & embedding files
    for fname, sz in info.stage_files.items():
        if sz % SECTOR_ALIGN != 0:
            errors.append(f"{fname} size ({sz}) is not 4096-byte aligned")
    if info.emb_bytes % SECTOR_ALIGN != 0:
        errors.append(f"token_embd_f16.bin size ({info.emb_bytes}) is not 4096-byte aligned")

    # Verify trunk header & every trunk CRC32C section
    if info.format == "HQMOE001":
        trunk_name = "trunk_moe.bin"
    elif info.format == "HQGOE001":
        trunk_name = "trunk_gptoss.bin"
    elif info.format == "HQGLM001":
        trunk_name = "trunk_glm5.bin"
    elif info.format == "HQQW4001":
        trunk_name = "trunk_qwen4.bin"
    else:
        trunk_name = "trunk_dense.bin"
    trunk_path = pdir / trunk_name
    if trunk_path.stat().st_size % SECTOR_ALIGN != 0:
        errors.append(f"{trunk_name} size ({trunk_path.stat().st_size}) is not 4096-byte aligned")
    with trunk_path.open("rb") as ft:
        hdr = ft.read(SECTOR_ALIGN)
        if len(hdr) != SECTOR_ALIGN:
            errors.append(f"{trunk_name} header truncated ({len(hdr)} bytes)")
        else:
            magic = hdr[:8]
            expected_magic = info.format.encode("ascii")
            if magic != expected_magic:
                errors.append(f"{trunk_name} magic mismatch: got {magic!r}, expected {expected_magic!r}")
            else:
                sec_table_off = 128
                if info.format == "HQMOE001":
                    fields = struct.unpack_from("<8sIIIIIIIIIIIIffIIII", hdr, 0)
                    n_sec = int(fields[18])
                elif info.format == "HQGOE001":
                    fields = struct.unpack_from("<8sIIIIIIIIIIIIIIIfffffIII", hdr, 0)
                    n_sec = int(fields[23])
                elif info.format == "HQGLM001":
                    fields = struct.unpack_from("<8sIIIIIIIIIIIIIIIIIIIIIIffffIIIIIIIIIII", hdr, 0)
                    n_sec = int(fields[37])
                    sec_table_off = 156
                    full_hdr_bytes = ((sec_table_off + n_sec * 24 + SECTOR_ALIGN - 1) // SECTOR_ALIGN) * SECTOR_ALIGN
                    if full_hdr_bytes > SECTOR_ALIGN:
                        ft.seek(0)
                        hdr = ft.read(full_hdr_bytes)
                elif info.format == "HQQW4001":
                    fields = struct.unpack_from("<8s25Ii9I2Q4f5I", hdr, 0)
                    n_sec = int(fields[46])
                    sec_table_off = 640
                else:
                    fields = struct.unpack_from("<8sIIIIIIIIIIffIII", hdr, 0)
                    n_sec = int(fields[15])
                for sidx in range(n_sec):
                    soff, slen, scrc, _ = struct.unpack_from("<QQII", hdr, sec_table_off + sidx * 24)
                    if soff % SECTOR_ALIGN != 0:
                        errors.append(f"{trunk_name} section {sidx} offset {soff} is not 4096B aligned")
                        continue
                    ft.seek(soff)
                    data = ft.read(slen)
                    if len(data) != slen:
                        errors.append(f"{trunk_name} section {sidx} truncated (expected {slen}, got {len(data)})")
                        continue
                    got_crc = crc_fn(data)
                    if got_crc != scrc:
                        errors.append(
                            f"{trunk_name} section {sidx} CRC32C mismatch: got 0x{got_crc:08x}, expected 0x{scrc:08x}"
                        )
                    trunk_checked += 1

    # Verify stage packets (sampled by default; exhaustive when deep=True)
    if info.format in ("HQMOE001", "HQGOE001", "HQGLM001", "HQQW4001"):
        n_dense_lead = int(info.manifest.get("n_dense_layers", 0)) if info.format == "HQGLM001" else 0
        n_moe_layers = int(info.manifest.get("n_moe_layers", info.n_layers - n_dense_lead))
        total_experts = n_moe_layers * info.n_experts
        idxs = _select_indices(total_experts, deep=deep, sample_count=sample_count)
        stage_specs = [
            (0, "experts_s0.bin", b"HQE0", int(info.manifest["exp_s0_pkt_bytes"])),
            (1, "experts_s1.bin", b"HQE1", int(info.manifest["exp_s1_pkt_bytes"])),
        ]
        if info.format in ("HQMOE001", "HQQW4001") and int(info.manifest.get("exp_s2_pkt_bytes", 0)) > 0:
            stage_specs.append((2, "experts_s2.bin", b"HQE2", int(info.manifest["exp_s2_pkt_bytes"])))
        for st, fname, emagic, pkt_bytes in stage_specs:
            fp = pdir / fname
            if not fp.is_file():
                continue
            expected_sz = total_experts * pkt_bytes
            if fp.stat().st_size != expected_sz:
                errors.append(f"{fname} size {fp.stat().st_size} != expected {expected_sz}")
                continue
            with fp.open("rb") as f:
                for gid in idxs:
                    f.seek(gid * pkt_bytes)
                    phdr = f.read(64)
                    pmagic, pgid, pl, pe, pst, plen, pcrc = struct.unpack_from("<4sIIIIII", phdr, 0)
                    exp_l, exp_e = divmod(gid, info.n_experts)
                    exp_l += n_dense_lead
                    if pmagic != emagic or pgid != gid or pl != exp_l or pe != exp_e or pst != st:
                        errors.append(f"{fname}[{gid}] header mismatch")
                        continue
                    if 64 + plen > pkt_bytes:
                        errors.append(f"{fname}[{gid}] payload length {plen} exceeds packet size {pkt_bytes}")
                        continue
                    got = crc_fn(f.read(plen))
                    if got != pcrc:
                        errors.append(f"{fname}[{gid}] CRC32C mismatch: 0x{got:08x} != 0x{pcrc:08x}")
                    packets_checked += 1

    elif info.format == "HQDN0001":
        idxs = _select_indices(info.n_layers, deep=deep, sample_count=sample_count)
        stage_specs = [
            (0, "layers_s0.bin", b"HQL0", int(info.manifest["layer_s0_pkt_bytes"])),
            (1, "layers_s1.bin", b"HQL1", int(info.manifest["layer_s1_pkt_bytes"])),
        ]
        for st, fname, emagic, pkt_bytes in stage_specs:
            fp = pdir / fname
            if not fp.is_file():
                continue
            expected_sz = info.n_layers * pkt_bytes
            if fp.stat().st_size != expected_sz:
                errors.append(f"{fname} size {fp.stat().st_size} != expected {expected_sz}")
                continue
            with fp.open("rb") as f:
                for l in idxs:
                    f.seek(l * pkt_bytes)
                    phdr = f.read(64)
                    pmagic, pl, pst, plen, pcrc = struct.unpack_from("<4sIIII", phdr, 0)
                    if pmagic != emagic or pl != l or pst != st:
                        errors.append(f"{fname}[L{l}] header mismatch")
                        continue
                    if 64 + plen > pkt_bytes:
                        errors.append(f"{fname}[L{l}] payload length {plen} exceeds packet size {pkt_bytes}")
                        continue
                    got = crc_fn(f.read(plen))
                    if got != pcrc:
                        errors.append(f"{fname}[L{l}] CRC32C mismatch: 0x{got:08x} != 0x{pcrc:08x}")
                    packets_checked += 1

    elif info.format == "HQDN0002":
        core_pkt = int(info.manifest["core_pkt_bytes"])
        neur_rec = int(info.manifest["neuron_rec_bytes"])
        core_fp = pdir / "layers_core.bin"
        neur_fp = pdir / "layers_neurons.bin"
        if core_fp.stat().st_size != info.n_layers * core_pkt:
            errors.append(f"layers_core.bin size {core_fp.stat().st_size} != expected {info.n_layers * core_pkt}")
        if neur_fp.stat().st_size != info.n_layers * info.inter * neur_rec:
            errors.append(
                f"layers_neurons.bin size {neur_fp.stat().st_size} != expected {info.n_layers * info.inter * neur_rec}"
            )
        if not errors:
            l_idxs = _select_indices(info.n_layers, deep=deep, sample_count=sample_count)
            n_idxs = _select_indices(info.inter, deep=deep, sample_count=min(16, info.inter))
            with core_fp.open("rb") as fc, neur_fp.open("rb") as fn:
                for l in l_idxs:
                    fc.seek(l * core_pkt)
                    phdr = fc.read(64)
                    pmagic, pl, pst, plen, pcrc = struct.unpack_from("<4sIIII", phdr, 0)
                    if pmagic != b"HQC0" or pl != l or pst != 0:
                        errors.append(f"layers_core.bin[L{l}] header mismatch")
                        continue
                    if 64 + plen > core_pkt or plen < info.inter * 4:
                        errors.append(f"layers_core.bin[L{l}] invalid payload length {plen}")
                        continue
                    pay = fc.read(plen)
                    got = crc_fn(pay)
                    if got != pcrc:
                        errors.append(f"layers_core.bin[L{l}] CRC32C mismatch: 0x{got:08x} != 0x{pcrc:08x}")
                        continue
                    packets_checked += 1
                    crc_table_off = plen - info.inter * 4
                    for j in n_idxs:
                        (expected_ncrc,) = struct.unpack_from("<I", pay, crc_table_off + j * 4)
                        fn.seek((l * info.inter + j) * neur_rec)
                        nrec = fn.read(neur_rec)
                        got_ncrc = crc_fn(nrec)
                        if got_ncrc != expected_ncrc:
                            errors.append(
                                f"layers_neurons.bin[L{l},n={j}] CRC32C mismatch: "
                                f"0x{got_ncrc:08x} != 0x{expected_ncrc:08x}"
                            )
                        neurons_checked += 1

    return PackVerificationReport(
        pack_dir=str(pdir),
        format=info.format,
        verified=(len(errors) == 0),
        trunk_sections_checked=trunk_checked,
        packets_checked=packets_checked,
        neurons_checked=neurons_checked,
        deep=deep,
        errors=errors,
        warnings=warnings,
        crc32c_backend=crc_backend,
    )


_PIPELINE_SUPPORTED_FORMATS = frozenset({"HQGLM001", "HQDN0001", "HQQW4001"})


@dataclass(frozen=True)
class ExecutionPlan:
    pack_info: ModelPackInfo
    binary_path: Path | None
    binary_name: str
    vram_budget_gb: float
    max_seq: int
    engine_mode: str
    engine_args: list[str]
    estimated_vram_gb: float
    estimated_host_rss_gb: float
    estimated_kv_gb: float
    estimated_ssd_gb_per_tok: float
    warnings: list[str]
    gpu_ids: tuple[int, ...] = ()
    multi_gpu_strategy: str = "single"
    replica_gpu_ids: tuple[int, ...] = ()
    per_gpu_vram_gb: tuple[float, ...] = ()
    env_overrides: dict[str, str] = field(default_factory=dict)

    @property
    def gpu_count(self) -> int:
        return max(1, len(self.gpu_ids))

    def to_dict(self) -> dict[str, Any]:
        return {
            "pack_dir": str(self.pack_info.pack_dir),
            "format": self.pack_info.format,
            "model_name": self.pack_info.model_name,
            "binary_name": self.binary_name,
            "binary_path": str(self.binary_path) if self.binary_path else None,
            "vram_budget_gb": round(self.vram_budget_gb, 2),
            "max_seq": self.max_seq,
            "engine_mode": self.engine_mode,
            "engine_args": list(self.engine_args),
            "estimated_vram_gb": round(self.estimated_vram_gb, 2),
            "estimated_host_rss_gb": round(self.estimated_host_rss_gb, 3),
            "estimated_kv_gb": round(self.estimated_kv_gb, 3),
            "estimated_ssd_gb_per_tok": round(self.estimated_ssd_gb_per_tok, 3),
            "gpu_ids": list(self.gpu_ids),
            "gpu_count": self.gpu_count,
            "multi_gpu_strategy": self.multi_gpu_strategy,
            "replica_gpu_ids": list(self.replica_gpu_ids),
            "per_gpu_vram_gb": [round(x, 2) for x in self.per_gpu_vram_gb],
            "env_overrides": dict(self.env_overrides),
            "warnings": list(self.warnings),
        }


def _gpu_actual_free_gb(gpu: GpuDevice, fallback_gb: float) -> float:
    if gpu.free_vram_gb > 0.0:
        return max(0.0, gpu.free_vram_gb - 0.6)
    return fallback_gb


def _gpu_usable_vram_gb(
    gpu: GpuDevice,
    requested_per_gpu: float | None,
    fallback_gb: float,
    *,
    cap_to_free: bool = False,
) -> float:
    actual_free = _gpu_actual_free_gb(gpu, fallback_gb)
    if requested_per_gpu is not None:
        return min(requested_per_gpu, actual_free) if (cap_to_free and gpu.free_vram_gb > 0.0) else requested_per_gpu
    if gpu.free_vram_gb > 1.0:
        # Leave 0.6 GB safety margin below reported free VRAM
        return max(2.0, gpu.free_vram_gb - 0.6)
    return fallback_gb


def plan_execution(
    pack_dir: Path | str,
    *,
    vram_budget: str | float | None = "auto",
    max_seq: int = 2048,
    mode: str = "auto",
    prefix: int | None = None,
    spec_mode: str = "none",
    spec_k: int = 12,
    active_frac: float = 0.4,
    protect_ends: int = 4,
    max_gap: int = 1,
    ple_table: Path | str | None = None,
    ple_cache_mb: int | None = None,
    kv_quant: str | None = None,
    kv_grow: bool = False,
    mtp: int = 0,
    mtp_tau: float | None = None,
    dflash2_dir: Path | str | None = None,
    ngram_lookup: bool = False,
    trunk_prefix: int | None = None,
    gpus: str | Sequence[int] | None = "auto",
    multi_gpu_strategy: str = "auto",
    max_gpus: int | None = None,
    for_serving: bool = False,
    native_build: Path | str | None = None,
    host: HostResources | None = None,
    require_binary: bool = True,
) -> ExecutionPlan:
    """Validate host + pack prerequisites and compute exact small-PC / multi-GPU launch flags."""
    if max_seq < 64 or max_seq > 1048576:
        raise PreflightError(f"--max-seq must be between 64 and 1048576, got {max_seq}")

    norm_strategy = (multi_gpu_strategy or "auto").strip().lower()
    if norm_strategy not in ("auto", "single", "pipeline", "replica"):
        raise PreflightError(
            f"Unsupported --multi-gpu-strategy {multi_gpu_strategy!r}; choose from auto, single, pipeline, replica."
        )
    if max_gpus is not None and max_gpus < 1:
        raise PreflightError(f"--max-gpus must be >= 1, got {max_gpus}")

    info = inspect_model_pack(pack_dir)
    is_hybrid_swa = info.format == "HQDN0001" and int(info.manifest.get("sliding_window") or 0) > 0
    if info.format != "HQQW4001" and not is_hybrid_swa and max_seq > 131072:
        raise PreflightError(f"--max-seq must be between 64 and 131072 for {info.format}, got {max_seq}")
    res = host if host is not None else query_host_resources(info.pack_dir)
    warnings: list[str] = []

    if info.format == "HQDN0002" and not res.io_uring_available:
        raise PreflightError(
            "HQDN0002 per-neuron streaming requires Linux io_uring (unavailable on this host). "
            "Use an HQDN0001 pack or run on Linux with io_uring enabled."
        )

    eff_kv_quant = (kv_quant.strip().lower() if kv_quant else "q8_0")
    dense_kv_quant = "fp16"
    if info.format == "HQQW4001":
        kv_bpt = _qwen4_kv_bytes_per_token(info.manifest, eff_kv_quant)
        kv_gb = (kv_bpt * max_seq) / 1e9
    elif info.format == "HQDN0001":
        if kv_quant is not None:
            dense_kv_quant = kv_quant.strip().lower()
            kv_gb = _dense_kv_bytes(info.manifest, max_seq, kv_quant=dense_kv_quant) / 1e9
        else:
            kv_gb = _dense_kv_bytes(info.manifest, max_seq, kv_quant="fp16") / 1e9
    else:
        kv_bpt = info.kv_bytes_per_token
        kv_gb = (kv_bpt * max_seq) / 1e9
    requested_vram = parse_size_gb(vram_budget)

    # ---- Step 1: Auto-detect / filter GPUs ----
    detected_gpus = res.effective_gpus
    candidates, is_explicit_gpus = parse_gpu_spec(gpus, detected_gpus)
    if not is_explicit_gpus and len(candidates) > 1:
        # In automatic mode, prefer idle GPUs (< 0.5 GB used) when at least one is idle,
        # so HARP-Q never steals VRAM from unrelated workloads (e.g., background services).
        idle_cands = [g for g in candidates if g.used_vram_gb < 0.5 and (g.free_vram_gb == 0.0 or g.free_vram_gb >= 2.0)]
        if idle_cands:
            candidates = idle_cands
        else:
            viable = [g for g in candidates if g.free_vram_gb == 0.0 or g.free_vram_gb >= 2.0]
            if viable:
                candidates = viable
        # Deterministic ordering: most free VRAM first, tie-break by lowest index
        candidates.sort(key=lambda g: (-round(g.free_vram_gb, 2), g.index))
    if max_gpus is not None:
        candidates = candidates[:max_gpus]

    # ---- Step 2: Estimate single-GPU minimum & full-resident footprints ----
    if info.format in ("HQMOE001", "HQGOE001", "HQGLM001", "HQQW4001"):
        trunk_gb = info.trunk_bytes / 1e9
        dflash_gb = 0.65 if (info.format == "HQQW4001" and dflash2_dir is not None) else 0.0
        base_overhead_gb = trunk_gb + kv_gb + dflash_gb + (1.05 if info.format in ("HQGOE001", "HQGLM001") else 1.35)
        s0_gb = info.stage_files.get("experts_s0.bin", 0) / 1e9
        s1_gb = info.stage_files.get("experts_s1.bin", 0) / 1e9
        s2_gb = info.stage_files.get("experts_s2.bin", 0) / 1e9
        has_s1 = 1 in info.available_stages
        has_s2 = 2 in info.available_stages
        full_resident_gb = base_overhead_gb + s0_gb + (s1_gb if has_s1 else 0.0)
        min_single_gb = base_overhead_gb + 0.55
    elif info.format == "HQDN0001":
        use_prefix = prefix if prefix is not None else (2 if 1 in info.available_stages else 1)
        if use_prefix not in (1, 2):
            raise PreflightError(f"HQDN0001 supports --prefix 1 or 2, got {use_prefix}")
        if use_prefix == 2 and 1 not in info.available_stages:
            raise PreflightError(f"--prefix 2 requires layers_s1.bin in {info.pack_dir}")
        s0_pkt = int(info.manifest["layer_s0_pkt_bytes"])
        s1_pkt = int(info.manifest.get("layer_s1_pkt_bytes", 0))
        layer_pkt = s0_pkt + (s1_pkt if use_prefix == 2 else 0)
        per_layer_gb = layer_pkt / 1e9
        per_layer_s0_gb = s0_pkt / 1e9
        per_layer_s1_gb = s1_pkt / 1e9
        v_pad = int(info.manifest.get("vocab_padded") or info.vocab)
        lm_s1_gb = (v_pad * (info.hidden // 4)) / 1e9
        trunk_p2_gb = info.trunk_bytes / 1e9
        trunk_p1_gb = max(0.05, trunk_p2_gb - lm_s1_gb)
        scratch_gb = (128 * (info.vocab + 4 * info.hidden + 2 * info.inter) * 2) / 1e9
        scratch_low_gb = (32 * (info.vocab + 4 * info.hidden + 2 * info.inter) * 2) / 1e9
        # Auto-discover optional <pack_dir>/dflash2 drafter when not explicitly specified
        dense_df_forced = (spec_mode == "dflash2")
        dense_df_cand: Path | None = Path(dflash2_dir) if dflash2_dir is not None else None
        if dense_df_cand is None:
            for sub in ("dflash2", "dflash", "assistant"):
                cand = info.pack_dir / sub
                if cand.is_dir() and (cand / "config.json").is_file() and (cand / "model.safetensors").is_file():
                    dense_df_cand = cand
                    break
        dense_df_vram_gb = 0.0
        if dense_df_cand is not None:
            st_file = dense_df_cand / "model.safetensors"
            try:
                st_sz = st_file.stat().st_size if st_file.is_file() else 0
            except OSError:
                st_sz = 0
            # Q8_128 linear projections + FP16 codebooks + 42 MB KV ring ~= 0.56 * BF16 safetensors size
            dense_df_vram_gb = max(0.35, (st_sz * 0.56) / 1e9 + 0.10) if st_sz > 0 else 3.10
        if kv_quant is None:
            kv_fp16_gb = _dense_kv_bytes(info.manifest, max_seq, kv_quant="fp16") / 1e9
            kv_q8_gb = _dense_kv_bytes(info.manifest, max_seq, kv_quant="q8_0") / 1e9
            if candidates:
                primary_budget_est = _gpu_usable_vram_gb(candidates[0], requested_vram, info.recommended_vram_gb)
            elif requested_vram is not None:
                primary_budget_est = requested_vram
            elif res.gpu_free_vram_gb is not None and res.gpu_free_vram_gb > 1.0:
                primary_budget_est = max(2.0, res.gpu_free_vram_gb - 0.6)
            else:
                primary_budget_est = info.recommended_vram_gb
            full_with_df_fp16_gb = trunk_p2_gb + kv_fp16_gb + info.n_layers * per_layer_gb + scratch_gb + 1.15 + dense_df_vram_gb
            if kv_fp16_gb >= 0.25 and (primary_budget_est <= 12.5 or primary_budget_est < full_with_df_fp16_gb + 1.50):
                dense_kv_quant = "q8_0"
                kv_gb = kv_q8_gb
            else:
                dense_kv_quant = "fp16"
                kv_gb = kv_fp16_gb
        min_req_dn1 = trunk_p2_gb + kv_gb + 2.0 * per_layer_gb + scratch_gb + 1.15
        # Zero-repack 100% VRAM-resident mixed p1+p2 floor: all L layers s0 + lm_head p1 + compact workspace
        mixed_floor_gb = trunk_p1_gb + kv_gb + info.n_layers * per_layer_s0_gb + scratch_low_gb + 0.35
        full_resident_no_df_gb = trunk_p2_gb + kv_gb + info.n_layers * per_layer_gb + scratch_gb + 1.15
        full_resident_gb = full_resident_no_df_gb + (dense_df_vram_gb if dense_df_forced else 0.0)
        min_single_gb = min(min_req_dn1, mixed_floor_gb) if (1 in info.available_stages and prefix is None) else min_req_dn1
    else:  # HQDN0002
        core_pkt = int(info.manifest["core_pkt_bytes"])
        neur_rec = int(info.manifest["neuron_rec_bytes"])
        per_core_gb = core_pkt / 1e9
        neur_layer_gb = (info.inter * neur_rec) / 1e9
        scratch_gb = (128 * (info.vocab + 4 * info.hidden + 2 * info.inter) * 2) / 1e9
        min_req_dn2 = (info.trunk_bytes / 1e9) + kv_gb + 2.0 * per_core_gb + neur_layer_gb + scratch_gb + 1.05
        full_resident_gb = min_req_dn2 + info.n_layers * per_core_gb
        min_single_gb = min_req_dn2

    # ---- Step 3: Select multi-GPU strategy ('single', 'pipeline', or 'replica') ----
    chosen_strategy = "single"
    chosen_gpus: list[GpuDevice] = candidates[:1]

    if len(candidates) >= 2:
        b0 = _gpu_usable_vram_gb(candidates[0], requested_vram, info.recommended_vram_gb)
        if norm_strategy == "single":
            chosen_strategy = "single"
            chosen_gpus = candidates[:1]
        elif norm_strategy == "pipeline":
            if info.format not in _PIPELINE_SUPPORTED_FORMATS:
                raise PreflightError(
                    f"Native multi-GPU layer pipeline is currently supported for {sorted(_PIPELINE_SUPPORTED_FORMATS)}, "
                    f"not {info.format}. Use --multi-gpu-strategy replica or single."
                )
            chosen_strategy = "pipeline"
            chosen_gpus = list(candidates)
        elif norm_strategy == "replica":
            eligible = [
                g for g in candidates
                if _gpu_usable_vram_gb(g, requested_vram, info.recommended_vram_gb) >= min_single_gb
            ]
            if len(eligible) >= 2:
                chosen_strategy = "replica"
                chosen_gpus = eligible
            else:
                warnings.append(
                    f"Only {len(eligible)} GPU(s) have >= {min_single_gb:.2f} GB usable VRAM for independent replicas; "
                    f"falling back to single GPU."
                )
                chosen_strategy = "single"
                chosen_gpus = candidates[:1]
        else:  # norm_strategy == "auto"
            needs_multi_gpu_vram = full_resident_gb > (b0 + 0.25)
            # For HQQW4001 with --kv-grow, a single GPU fits 512K-1M smoothly unless even weights/base exceed 1 GPU
            if info.format == "HQQW4001" and kv_grow and (base_overhead_gb - kv_gb + s0_gb + (s1_gb if has_s1 else 0.0) + 0.5) <= b0:
                # Only trigger auto-pipeline on Qwen4 when full KV + weights exceed 1 GPU AND user isn't serving replicas
                if for_serving:
                    needs_multi_gpu_vram = False
            if needs_multi_gpu_vram and info.format in _PIPELINE_SUPPORTED_FORMATS:
                chosen_strategy = "pipeline"
                if is_explicit_gpus:
                    chosen_gpus = list(candidates)
                else:
                    # Pick the minimum number of GPUs (>= 2) whose aggregate usable VRAM covers full_resident_gb
                    picked: list[GpuDevice] = []
                    agg = 0.0
                    for g in candidates:
                        picked.append(g)
                        agg += _gpu_usable_vram_gb(g, requested_vram, info.recommended_vram_gb) - (0.75 if len(picked) > 1 else 0.0)
                        if len(picked) >= 2 and agg >= full_resident_gb + 0.5:
                            break
                    chosen_gpus = picked if len(picked) >= 2 else list(candidates[:2])
            elif for_serving:
                # Model fits in 1 GPU -> automatically spin up parallel warm replicas across all qualifying free GPUs!
                # Always respect each GPU's ACTUAL free VRAM so --vram 23.5G + --gpus auto never overbooks a busy GPU.
                replica_need_gb = min(full_resident_gb, b0) if not (info.format == "HQQW4001" and kv_grow) else min_single_gb
                if info.format == "HQQW4001" and kv_grow:
                    replica_need_gb = min(b0, (base_overhead_gb - kv_gb) + s0_gb + (s1_gb if has_s1 else 0.0) + 0.25)
                eligible = [
                    g for g in candidates
                    if _gpu_usable_vram_gb(g, requested_vram, info.recommended_vram_gb, cap_to_free=(not is_explicit_gpus))
                    >= max(min_single_gb if not kv_grow else 4.0, replica_need_gb - 0.5)
                ]
                if len(eligible) >= 2:
                    chosen_strategy = "replica"
                    chosen_gpus = eligible
                else:
                    chosen_strategy = "single"
                    chosen_gpus = eligible[:1] if eligible else candidates[:1]
            else:
                chosen_strategy = "single"
                chosen_gpus = candidates[:1]
    elif norm_strategy == "pipeline":
        warnings.append("Only 1 GPU detected; running in single-GPU mode instead of multi-GPU pipeline.")
    elif norm_strategy == "replica":
        warnings.append("Only 1 GPU detected; running 1 worker instead of multi-GPU replica pool.")

    # ---- Step 4: Compute per-GPU budgets, env_overrides, and Host RAM check ----
    if chosen_gpus:
        per_gpu_budgets = tuple(_gpu_usable_vram_gb(g, requested_vram, info.recommended_vram_gb) for g in chosen_gpus)
        primary_gpu = chosen_gpus[0]
        target_vram_gb = per_gpu_budgets[0] if chosen_strategy != "replica" else min(per_gpu_budgets)
        if requested_vram is not None and primary_gpu.free_vram_gb > 0 and target_vram_gb > primary_gpu.free_vram_gb + 0.25:
            warnings.append(
                f"Requested --vram {target_vram_gb:.1f} GB exceeds currently free GPU {primary_gpu.index} VRAM "
                f"({primary_gpu.free_vram_gb:.1f} GB)."
            )
    else:
        per_gpu_budgets = ()
        if requested_vram is None:
            if res.gpu_free_vram_gb is not None and res.gpu_free_vram_gb > 1.0:
                target_vram_gb = max(2.0, res.gpu_free_vram_gb - 0.6)
            else:
                target_vram_gb = info.recommended_vram_gb
        else:
            target_vram_gb = requested_vram
            if res.gpu_free_vram_gb is not None and target_vram_gb > res.gpu_free_vram_gb + 0.25:
                warnings.append(
                    f"Requested --vram {target_vram_gb:.1f} GB exceeds currently free GPU VRAM "
                    f"({res.gpu_free_vram_gb:.1f} GB)."
                )

    rss_mult = len(chosen_gpus) if chosen_strategy == "replica" else (1.0 + 0.35 * max(0, len(chosen_gpus) - 1) if chosen_strategy == "pipeline" else 1.0)
    est_host_rss_gb = info.estimated_host_rss_gb * rss_mult
    if res.available_ram_gb > 0 and res.available_ram_gb < est_host_rss_gb + 0.25:
        raise PreflightError(
            f"Insufficient available Host RAM ({res.available_ram_gb:.2f} GB) for HARP-Q staging "
            f"(needs ~{est_host_rss_gb + 0.25:.2f} GB)."
        )

    binary_name = info.engine_binary_name
    binary_path = find_native_binary(binary_name, native_build=native_build)
    if require_binary and binary_path is None:
        raise PreflightError(
            f"Native CUDA runtime binary '{binary_name}' not found. "
            f"Build with `-DHARPQ_ENABLE_CUDA=ON` and pass `--native-build <dir>` or set `HARPQ_NATIVE_BUILD`."
        )

    args: list[str] = ["--pack-dir", str(info.pack_dir), "--max-seq", str(max_seq)]
    env_overrides: dict[str, str] = {}
    gpu_ids = tuple(g.index for g in chosen_gpus)
    replica_gpu_ids: tuple[int, ...] = gpu_ids if chosen_strategy == "replica" else ()

    is_pipeline = chosen_strategy == "pipeline" and len(chosen_gpus) >= 2
    n_pipe_devs = len(chosen_gpus) if is_pipeline else 1
    peer_vram_gb = min(per_gpu_budgets[1:]) if is_pipeline else 0.0
    # Aggregate usable VRAM across pipeline GPUs (accounting for ~0.75 GB CUDA runtime overhead per peer GPU)
    aggregate_vram_gb = (
        target_vram_gb + sum(max(0.5, b - 0.75) for b in per_gpu_budgets[1:])
        if is_pipeline
        else target_vram_gb
    )

    if is_pipeline:
        env_overrides["CUDA_VISIBLE_DEVICES"] = ",".join(str(idx) for idx in gpu_ids)
        peer_rel_csv = ",".join(str(i) for i in range(1, n_pipe_devs))
        if info.format == "HQGLM001":
            # HQGLM001 splits trunk + KV across all pipeline GPUs; --peer-vram-mb is the expert-only
            # pool budget on each peer GPU (allocated AFTER peer trunk, KV, scratch, and CUDA/WDDM context).
            peer_stage_overhead_gb = ((info.trunk_bytes / 1e9) + kv_gb) / n_pipe_devs + 1.55
            peer_pool_gb = max(0.5, peer_vram_gb - peer_stage_overhead_gb)
        else:
            peer_pool_gb = max(0.5, peer_vram_gb - 1.15)
        args.extend(["--peer-gpus", peer_rel_csv, "--peer-vram-mb", str(max(512, int(peer_pool_gb * 1024)))])
    elif chosen_strategy == "single" and chosen_gpus and (chosen_gpus[0].index != 0 or is_explicit_gpus):
        env_overrides["CUDA_VISIBLE_DEVICES"] = str(chosen_gpus[0].index)

    engine_mode = mode
    est_vram_gb = 0.0
    est_ssd_gb_tok = 0.0

    if info.format in ("HQMOE001", "HQGOE001", "HQGLM001", "HQQW4001"):
        # For pipeline execution, expert/layer memory pools span ALL pipeline GPUs!
        # HQGLM001 splits trunk+KV across all pipeline GPUs (with lm_head + dense layers on GPU 0);
        # HQQW4001 keeps trunk+KV on GPU 0 and offloads L2 experts to peer GPUs.
        avail_exp_gb = aggregate_vram_gb - base_overhead_gb
        if is_pipeline and info.format == "HQGLM001":
            # GPU 0 hosts lm_head (~0.85 GB) + all dense FFN layers + d_logits + its share of MoE trunk/KV
            gpu0_overhead_gb = ((trunk_gb + kv_gb) / n_pipe_devs) + 1.55 + 1.75
        else:
            gpu0_overhead_gb = base_overhead_gb
        avail_exp_gpu0_gb = target_vram_gb - gpu0_overhead_gb

        if avail_exp_gb < 0.50 or (is_pipeline and info.format == "HQQW4001" and avail_exp_gpu0_gb < 0.50):
            raise PreflightError(
                f"VRAM budget ({aggregate_vram_gb:.2f} GB) is too small for {info.model_name} at max_seq={max_seq}. "
                f"Minimum required VRAM is ~{base_overhead_gb + 0.55:.2f} GB (trunk={trunk_gb:.2f} GB, KV={kv_gb:.2f} GB)."
            )

        if mode == "auto":
            if info.format == "HQQW4001" and is_pipeline and has_s1 and avail_exp_gpu0_gb < (s0_gb + s1_gb):
                # Peer-GPU L2 expert VRAM offload: GPU 0 holds trunk + KV + hot L1 pool; Peer GPUs hold all 4-bit experts!
                engine_mode = "paged_p2"
            elif has_s1 and avail_exp_gb >= (s0_gb + s1_gb):
                engine_mode = "resident_p2"
            elif has_s1 and info.format != "HQGLM001" and avail_exp_gb >= (s0_gb + 1.0):
                engine_mode = "prog_p1_hot_p2"
            elif has_s1:
                engine_mode = "paged_prog_p1_p2" if (info.format == "HQGLM001" and is_pipeline) else "paged_p2"
            elif avail_exp_gb >= s0_gb:
                engine_mode = "resident_p1"
            else:
                engine_mode = "paged_p1"
        else:
            if info.format in ("HQGOE001", "HQQW4001"):
                valid_moe_modes = {"resident_p1", "resident_p2", "paged_p1", "paged_p2", "prog_p1_hot_p2", "paged_prog_p1_p2"}
            elif info.format == "HQGLM001":
                valid_moe_modes = {"resident_p1", "resident_p2", "paged_p1", "paged_p2", "paged_prog_p1_p2"}
            else:
                valid_moe_modes = {"resident_p1", "resident_p2", "paged_p1", "paged_p2", "prog_p1_hot_p2", "prog_p2_hot_p3"}
            if mode not in valid_moe_modes:
                raise PreflightError(f"Unsupported {info.format} mode {mode!r}; choose from {sorted(valid_moe_modes)}")
            if "p2" in mode and not has_s1:
                raise PreflightError(f"Mode {mode!r} requires experts_s1.bin (not present in {info.pack_dir})")
            if "p3" in mode and not has_s2:
                raise PreflightError(f"Mode {mode!r} requires experts_s2.bin (not present in {info.pack_dir})")
            engine_mode = mode

        args.extend(["--mode", engine_mode])
        if info.format == "HQGLM001":
            args.append("--batch-prefill")
        if info.format == "HQQW4001":
            if ple_table is not None:
                args.extend(["--ple-table", str(ple_table)])
            if ple_cache_mb is not None:
                args.extend(["--ple-cache-mb", str(int(ple_cache_mb))])
            if kv_quant is not None:
                args.extend(["--kv-quant", eff_kv_quant])
            if kv_grow:
                args.append("--kv-grow")
            if dflash2_dir is not None:
                args.extend(["--dflash2-dir", str(dflash2_dir)])
            elif mtp > 0:
                args.extend(["--mtp", str(mtp)])
            if mtp_tau is not None:
                args.extend(["--mtp-tau", f"{float(mtp_tau):.4g}"])
            if ngram_lookup:
                args.append("--ngram-lookup")
            if trunk_prefix is not None:
                args.extend(["--trunk-prefix", str(trunk_prefix), "--lm-prefix", str(trunk_prefix)])
        vram_expert_mb = max(512, int(max(0.5, avail_exp_gpu0_gb) * 1024))
        if engine_mode == "resident_p2":
            est_vram_gb = base_overhead_gb + s0_gb + s1_gb + (0.75 * (n_pipe_devs - 1))
            est_ssd_gb_tok = 0.0
        elif engine_mode == "resident_p1":
            est_vram_gb = base_overhead_gb + s0_gb + (0.75 * (n_pipe_devs - 1))
            est_ssd_gb_tok = 0.0
        elif engine_mode == "prog_p1_hot_p2":
            if info.format == "HQQW4001":
                s1_mb = max(512, int(max(0.5, avail_exp_gb - s0_gb) * 1024))
                args.extend(["--vram-s1-mb", str(s1_mb)])
            else:
                args.extend(["--vram-expert-mb", str(vram_expert_mb)])
            est_vram_gb = min(aggregate_vram_gb, base_overhead_gb + s0_gb + s1_gb)
            est_ssd_gb_tok = 0.0
        elif engine_mode == "prog_p2_hot_p3":
            args.extend(["--vram-expert-mb", str(vram_expert_mb)])
            est_vram_gb = min(aggregate_vram_gb, base_overhead_gb + s0_gb + s1_gb + s2_gb)
            est_ssd_gb_tok = 0.0
        else:
            args.extend(["--vram-expert-mb", str(vram_expert_mb)])
            est_vram_gb = aggregate_vram_gb
            pkt0 = int(info.manifest["exp_s0_pkt_bytes"])
            pkt1 = int(info.manifest.get("exp_s1_pkt_bytes", 0))
            if engine_mode == "paged_p2":
                pkt = pkt0 + pkt1
            elif engine_mode == "paged_prog_p1_p2":
                pkt = pkt0 + pkt1 // 2
            else:
                pkt = pkt0
            total_pool = s0_gb + (s1_gb if engine_mode in ("paged_p2", "paged_prog_p1_p2") else 0.0)
            miss_est = max(0.05, 1.0 - min(0.95, avail_exp_gb / max(0.1, total_pool)))
            est_ssd_gb_tok = (info.n_layers * info.top_k * pkt * miss_est) / 1e9

    elif info.format == "HQDN0001":
        can_mixed_resident = (
            (mode in ("auto", "mixed"))
            and (use_prefix == 2)
            and (1 in info.available_stages)
            and (aggregate_vram_gb < full_resident_gb)
            and (aggregate_vram_gb >= mixed_floor_gb)
            and (prefix is None or mode == "mixed")
        )
        if can_mixed_resident:
            # 100% VRAM-resident dynamic per-matrix mixed-precision (p1 s0 base + RCO selective s1 refine-1, 0 SSD streaming!)
            low_vram = aggregate_vram_gb <= 10.5
            eff_scratch = scratch_low_gb if low_vram else scratch_gb
            runtime_margin = 0.35 if low_vram else 0.75
            avail_above_s0 = max(0.0, aggregate_vram_gb - (trunk_p1_gb + kv_gb + info.n_layers * per_layer_s0_gb + eff_scratch + runtime_margin + 0.75 * (n_pipe_devs - 1)))
            # Empirical RCO finding: lm_head s1 (321 MB on 30B) has 9x-749x lower dNLL/MB than layer matrices;
            # keep lm_head at p1 until ALL layer s1 matrices fit, then promote lm_head to p2!
            total_layer_s1_gb = info.n_layers * per_layer_s1_gb
            if avail_above_s0 >= total_layer_s1_gb + lm_s1_gb:
                lm_p = 2
                s1_budget_gb = total_layer_s1_gb
            else:
                lm_p = 1
                s1_budget_gb = min(total_layer_s1_gb, avail_above_s0)
            s1_budget_mb = max(0, int(s1_budget_gb * 1024))
            eff_bpw = 2.0 + (2.0 * s1_budget_gb / max(1e-6, info.n_layers * per_layer_s1_gb))
            engine_mode = f"dense_mixed_{eff_bpw:.2f}bpw_res{info.n_layers}" + (f"_pipe{n_pipe_devs}g" if is_pipeline else "")
            args.extend([
                "--prefix", "2",
                "--resident-layers", str(info.n_layers),
                "--s1-budget-mb", str(s1_budget_mb),
                "--lm-head-prefix", str(lm_p),
                "--io-mode", "pipelined",
            ])
            if low_vram:
                args.extend(["--prefill-batch", "32"])
            if dense_kv_quant == "q8_0":
                args.extend(["--kv-quant", "q8_0"])
            if spec_mode and spec_mode != "none":
                args.extend(["--spec-mode", spec_mode, "--spec-k", str(spec_k)])
            est_vram_gb = (
                (trunk_p2_gb if lm_p == 2 else trunk_p1_gb)
                + kv_gb
                + info.n_layers * per_layer_s0_gb
                + s1_budget_gb
                + eff_scratch
                + runtime_margin
                + 0.75 * (n_pipe_devs - 1)
            )
            est_ssd_gb_tok = 0.0
        else:
            enable_dense_df = False
            if dense_df_cand is not None:
                if dense_df_forced:
                    enable_dense_df = True
                elif aggregate_vram_gb >= full_resident_no_df_gb + dense_df_vram_gb - 0.15:
                    enable_dense_df = True
            df_overhead_gb = dense_df_vram_gb if enable_dense_df else 0.0
            full_need_gb = full_resident_no_df_gb + df_overhead_gb + (0.75 * (n_pipe_devs - 1))
            if aggregate_vram_gb >= full_need_gb - 0.25:
                resident_layers = info.n_layers
                est_vram_gb = full_need_gb
            else:
                min_req_eff = min_req_dn1 + df_overhead_gb
                if aggregate_vram_gb < min_req_eff:
                    raise PreflightError(
                        f"VRAM budget ({aggregate_vram_gb:.2f} GB) is below minimum required ({min_req_eff:.2f} GB) "
                        f"for {info.model_name} (prefix=p{use_prefix}, max_seq={max_seq})."
                    )
                resident_layers = max(0, min(info.n_layers, int((aggregate_vram_gb - min_req_eff) / max(1e-6, per_layer_gb))))
                est_vram_gb = min_req_eff + resident_layers * per_layer_gb + (0.75 * (n_pipe_devs - 1))
            engine_mode = (
                f"dense_p{use_prefix}_res{resident_layers}"
                + ("_dflash2" if enable_dense_df else "")
                + (f"_pipe{n_pipe_devs}g" if is_pipeline else "")
            )
            args.extend([
                "--prefix", str(use_prefix),
                "--resident-layers", str(resident_layers),
                "--io-mode", "pipelined",
            ])
            if dense_kv_quant == "q8_0":
                args.extend(["--kv-quant", "q8_0"])
            if enable_dense_df and dense_df_cand is not None:
                args.extend(["--dflash2-dir", str(dense_df_cand)])
            elif spec_mode and spec_mode != "none":
                args.extend(["--spec-mode", spec_mode, "--spec-k", str(spec_k)])
            est_ssd_gb_tok = (info.n_layers - resident_layers) * per_layer_gb

    else:  # HQDN0002
        if not (0.10 <= active_frac <= 1.0):
            raise PreflightError(f"--active-frac must be in [0.10, 1.0], got {active_frac}")
        if target_vram_gb < min_req_dn2:
            raise PreflightError(
                f"VRAM budget ({target_vram_gb:.2f} GB) is below minimum required ({min_req_dn2:.2f} GB) "
                f"for HQDN0002 {info.model_name} (max_seq={max_seq})."
            )
        res_core = max(0, min(info.n_layers, int((target_vram_gb - min_req_dn2) / max(1e-6, per_core_gb))))
        engine_mode = f"neuron_act{int(round(active_frac * 100))}_core{res_core}"
        args.extend([
            "--resident-core-layers", str(res_core),
            "--active-frac", f"{active_frac:.3f}",
            "--protect-ends", str(protect_ends),
            "--max-gap", str(max_gap),
        ])
        if spec_mode and spec_mode != "none":
            args.extend(["--spec-mode", spec_mode, "--spec-k", str(spec_k)])
        est_vram_gb = min_req_dn2 + res_core * per_core_gb
        dense_layers = min(info.n_layers, 2 * protect_ends)
        sparse_layers = max(0, info.n_layers - dense_layers)
        gap_factor = 1.19 if (max_gap >= 1 and active_frac < 0.99) else 1.0
        est_ssd_gb_tok = (
            (info.n_layers - res_core) * per_core_gb
            + (dense_layers + sparse_layers * min(1.0, active_frac * gap_factor)) * neur_layer_gb
        )

    return ExecutionPlan(
        pack_info=info,
        binary_path=binary_path,
        binary_name=binary_name,
        vram_budget_gb=aggregate_vram_gb if is_pipeline else target_vram_gb,
        max_seq=max_seq,
        engine_mode=engine_mode,
        engine_args=args,
        estimated_vram_gb=est_vram_gb,
        estimated_host_rss_gb=est_host_rss_gb,
        estimated_kv_gb=kv_gb,
        estimated_ssd_gb_per_tok=est_ssd_gb_tok,
        warnings=warnings,
        gpu_ids=gpu_ids,
        multi_gpu_strategy=chosen_strategy,
        replica_gpu_ids=replica_gpu_ids,
        per_gpu_vram_gb=per_gpu_budgets,
        env_overrides=env_overrides,
    )
