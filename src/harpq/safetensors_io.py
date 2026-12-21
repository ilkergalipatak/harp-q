"""Zero-torch pure-Python + NumPy Safetensors reader and Hugging Face model directory inspector.

Enables direct single-pass ``BF16 / FP16 / F32 .safetensors -> HARP-Q`` packing with:
  - ZERO double-quantization error (no intermediate Q4_K / IQ3_XXS GGUF required)
  - ZERO ``torch`` or ``ggml-base.dll`` dependency for reading tensors
  - Bounded RAM usage via on-demand offset seeks across sharded ``*.safetensors`` files
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

_ST_DTYPE_ITEMSIZE = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "U64": 8,
    "I32": 4,
    "U32": 4,
    "I16": 2,
    "U16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}

_SUPPORTED_ST_DENSE_TYPES = frozenset({"llama", "mistral", "qwen2", "qwen3", "muse_glimmer", "muse_glimmer_text"})
_SUPPORTED_ST_QWEN4_TYPES = frozenset({"qwen4_moe", "qwen4_moe_text", "qwen4exp"})


@dataclass(frozen=True)
class SafetensorsModelInfo:
    path: str
    model_type: str
    architecture: str
    model_name: str
    n_layers: int
    hidden: int
    inter: int
    n_heads: int
    n_kv_heads: int
    n_experts: int
    top_k: int
    vocab_size: int
    shard_count: int
    total_bytes: int
    is_moe: bool
    recommended_format: str
    supported_for_pack: bool
    support_note: str
    has_hf_tokenizer: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "model_type": self.model_type,
            "architecture": self.architecture,
            "model_name": self.model_name,
            "n_layers": self.n_layers,
            "hidden": self.hidden,
            "inter": self.inter,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "n_experts": self.n_experts,
            "top_k": self.top_k,
            "vocab_size": self.vocab_size,
            "shard_count": self.shard_count,
            "total_bytes": self.total_bytes,
            "is_moe": self.is_moe,
            "recommended_format": self.recommended_format,
            "supported_for_pack": self.supported_for_pack,
            "support_note": self.support_note,
            "has_hf_tokenizer": self.has_hf_tokenizer,
        }


def is_safetensors_source(path: Path | str) -> bool:
    p = Path(path)
    if p.is_file():
        return p.suffix.lower() == ".safetensors" or p.name == "model.safetensors.index.json"
    if p.is_dir():
        if (p / "model.safetensors.index.json").is_file() or (p / "model.safetensors").is_file():
            return True
        try:
            return any(c.is_file() and c.suffix.lower() == ".safetensors" for c in p.iterdir())
        except OSError:
            return False
    return False


def _resolve_model_dir(path: Path | str) -> Path:
    p = Path(path).expanduser().resolve()
    return p.parent if p.is_file() else p


def find_hf_tokenizer_file(model_dir: Path | str) -> Path | None:
    d = _resolve_model_dir(model_dir)
    for rel in ("tokenizer.json", "tokenizer-compat/tokenizer.json"):
        cand = d / rel
        if cand.is_file():
            return cand
    return None


def read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    """Read the JSON header of a single ``.safetensors`` file without loading tensor data."""
    with path.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        if hdr_len == 0 or hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length {hdr_len} in {path}")
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return 8 + int(hdr_len), hdr


def _decode_raw_to_f32(raw: bytes | bytearray | memoryview, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        f32 = (u16.astype(np.uint32) << 16).view(np.float32)
        return f32.reshape(shape).copy()
    if dtype == "F64":
        return np.frombuffer(raw, dtype=np.float64).reshape(shape).astype(np.float32)
    if dtype == "I64":
        return np.frombuffer(raw, dtype=np.int64).reshape(shape).astype(np.float32)
    if dtype == "I32":
        return np.frombuffer(raw, dtype=np.int32).reshape(shape).astype(np.float32)
    raise ValueError(f"Unsupported safetensors dtype for float32 conversion: {dtype}")


def _decode_raw_to_i64(raw: bytes | bytearray | memoryview, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    if dtype == "I64":
        return np.frombuffer(raw, dtype=np.int64).reshape(shape).copy()
    if dtype == "I32":
        return np.frombuffer(raw, dtype=np.int32).reshape(shape).astype(np.int64)
    if dtype == "U64":
        return np.frombuffer(raw, dtype=np.uint64).reshape(shape).astype(np.int64)
    if dtype == "U32":
        return np.frombuffer(raw, dtype=np.uint32).reshape(shape).astype(np.int64)
    raise ValueError(f"Unsupported safetensors dtype for int64 conversion: {dtype}")


class SafetensorsIndex:
    """Random-access zero-mirror reader over single or sharded Hugging Face ``.safetensors`` files."""

    def __init__(self, source: Path | str) -> None:
        self.model_dir = _resolve_model_dir(source)
        self.config: dict[str, Any] = {}
        cfg_path = self.model_dir / "config.json"
        if cfg_path.is_file():
            self.config = json.loads(cfg_path.read_text(encoding="utf-8"))

        # Discover shards from index.json (if present) or directory glob
        idx_path = self.model_dir / "model.safetensors.index.json"
        shard_paths: list[Path] = []
        if idx_path.is_file():
            idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
            wmap = idx_obj.get("weight_map") or {}
            seen: set[str] = set()
            for fname in sorted(wmap.values()):
                if fname not in seen:
                    seen.add(fname)
                    sp = self.model_dir / fname
                    if sp.is_file():
                        shard_paths.append(sp)
        if not shard_paths:
            if Path(source).is_file() and Path(source).suffix.lower() == ".safetensors":
                shard_paths = [Path(source).resolve()]
            else:
                shard_paths = sorted(p for p in self.model_dir.glob("*.safetensors") if p.is_file())
        if not shard_paths:
            raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")

        self.shards: list[Path] = shard_paths
        # tensor_name -> (shard_path, shape_tuple, dtype_str, abs_byte_offset, byte_len)
        self.tensors: dict[str, tuple[Path, tuple[int, ...], str, int, int]] = {}
        self._fhs: dict[Path, Any] = {}

        for sp in self.shards:
            base_off, hdr = read_safetensors_header(sp)
            for name, meta in hdr.items():
                if name == "__metadata__" or not isinstance(meta, dict):
                    continue
                s, e = meta["data_offsets"]
                shp = tuple(int(x) for x in meta["shape"])
                dt = str(meta["dtype"]).upper()
                self.tensors[name] = (sp, shp, dt, base_off + int(s), int(e) - int(s))

    def _fh(self, sp: Path):
        fh = self._fhs.get(sp)
        if fh is None:
            fh = sp.open("rb")
            self._fhs[sp] = fh
        return fh

    def close(self) -> None:
        for fh in self._fhs.values():
            try:
                fh.close()
            except Exception:
                pass
        self._fhs.clear()

    def __enter__(self) -> "SafetensorsIndex":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def has(self, name: str) -> bool:
        return name in self.tensors

    def shape(self, name: str) -> tuple[int, ...]:
        return self.tensors[name][1]

    def dtype(self, name: str) -> str:
        return self.tensors[name][2]

    def read_raw(self, name: str) -> tuple[bytes, tuple[int, ...], str]:
        sp, shp, dt, off, nb = self.tensors[name]
        fh = self._fh(sp)
        fh.seek(off)
        raw = fh.read(nb)
        if len(raw) != nb:
            raise IOError(f"Short read on tensor '{name}' in {sp}: got {len(raw)} != {nb}")
        return raw, shp, dt

    def read_f32(self, name: str) -> np.ndarray:
        raw, shp, dt = self.read_raw(name)
        return _decode_raw_to_f32(raw, dt, shp)

    def read_i64(self, name: str) -> np.ndarray:
        raw, shp, dt = self.read_raw(name)
        return _decode_raw_to_i64(raw, dt, shp)

    def read_f32_gpu_or_np(self, name: str, *, use_cuda: bool = True):
        """Return float32 tensor on CUDA (if ``use_cuda`` and torch.cuda present) or NumPy float32."""
        raw, shp, dt = self.read_raw(name)
        if not use_cuda:
            return _decode_raw_to_f32(raw, dt, shp)
        import torch  # type: ignore

        if dt == "BF16":
            arr = np.frombuffer(raw, dtype=np.uint16).reshape(shp).copy()
            return torch.from_numpy(arr).cuda().view(torch.bfloat16).to(torch.float32)
        if dt == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).reshape(shp).copy()
            return torch.from_numpy(arr).cuda().to(torch.float32)
        if dt == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shp).copy()
            return torch.from_numpy(arr).cuda()
        return torch.from_numpy(_decode_raw_to_f32(raw, dt, shp)).cuda()

    def iter_rows_f32(self, name: str, chunk_rows: int = 8192) -> Iterator[tuple[int, np.ndarray]]:
        """Stream 2D tensor rows in bounded-RAM chunks as float32 NumPy arrays."""
        sp, shp, dt, off, _nb = self.tensors[name]
        if len(shp) != 2:
            raise ValueError(f"Expected 2D tensor for row streaming, got {name} shape {shp}")
        rows, cols = shp
        item_b = _ST_DTYPE_ITEMSIZE[dt]
        row_b = cols * item_b
        fh = self._fh(sp)
        fh.seek(off)
        for r0 in range(0, rows, chunk_rows):
            nr = min(chunk_rows, rows - r0)
            raw = fh.read(nr * row_b)
            if len(raw) != nr * row_b:
                raise IOError(f"Short row read on {name}[{r0}:{r0+nr}] in {sp}")
            yield r0, _decode_raw_to_f32(raw, dt, (nr, cols))


def inspect_safetensors_dir(source: Path | str) -> SafetensorsModelInfo:
    """Inspect a Hugging Face safetensors directory (config.json + shard sizes) without loading weights."""
    model_dir = _resolve_model_dir(source)
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in safetensors directory: {model_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg

    model_type = str(cfg.get("model_type") or tc.get("model_type") or "unknown").lower()
    text_type = str(tc.get("model_type") or model_type).lower()
    archs = cfg.get("architectures") or []
    arch_cls = str(archs[0]) if archs else model_type

    n_layers = int(tc.get("num_hidden_layers", 0))
    hidden = int(tc.get("hidden_size", 0))
    n_heads = int(tc.get("num_attention_heads", 0))
    n_kv_heads = int(tc.get("num_key_value_heads", n_heads))
    n_experts = int(tc.get("num_experts", tc.get("num_local_experts", 0)))
    top_k = int(tc.get("num_experts_per_tok", 0))
    inter = int(tc.get("moe_intermediate_size" if n_experts > 0 else "intermediate_size", tc.get("intermediate_size", 0)))
    vocab_size = int(tc.get("vocab_size", 0))
    is_moe = n_experts > 0 or model_type in _SUPPORTED_ST_QWEN4_TYPES or "moe" in model_type

    shards = sorted(p for p in model_dir.glob("*.safetensors") if p.is_file())
    total_bytes = sum(p.stat().st_size for p in shards)
    model_name = str(cfg.get("_name_or_path") or model_dir.name)
    if "/" in model_name:
        model_name = model_name.rsplit("/", 1)[-1]

    if model_type in _SUPPORTED_ST_QWEN4_TYPES or text_type in _SUPPORTED_ST_QWEN4_TYPES:
        rec_fmt = "HQQW4001"
        supported = True
        note = "Supported Qwen4 BF16 safetensors -> direct single-pass HQQW4001 progressive pack (zero double-quantization)"
    elif not is_moe and (model_type in _SUPPORTED_ST_DENSE_TYPES or text_type in _SUPPORTED_ST_DENSE_TYPES):
        rec_fmt = "HQDN0001"
        supported = True
        if model_type in ("muse_glimmer", "muse_glimmer_text") or text_type in ("muse_glimmer", "muse_glimmer_text"):
            note = (
                "Supported Muse-Glimmer BF16 safetensors (text backbone: SWA+NoPE, QK-Norm, Gated Attn, "
                "Centered Post-Norm, Softcap) -> direct single-pass HQDN0001 v2 progressive pack"
            )
        else:
            note = "Supported dense BF16 safetensors -> direct single-pass HQDN0001 progressive pack (zero double-quantization)"
    else:
        rec_fmt = "unsupported"
        supported = False
        note = (
            f"Direct BF16 safetensors packing is currently validated for Qwen4 ({sorted(_SUPPORTED_ST_QWEN4_TYPES)}) "
            f"and dense Llama/Mistral/Qwen2/Qwen3/Muse-Glimmer ({sorted(_SUPPORTED_ST_DENSE_TYPES)}); got '{model_type}' ({arch_cls})."
        )

    return SafetensorsModelInfo(
        path=str(model_dir),
        model_type=model_type,
        architecture=arch_cls,
        model_name=model_name,
        n_layers=n_layers,
        hidden=hidden,
        inter=inter,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        n_experts=n_experts,
        top_k=top_k,
        vocab_size=vocab_size,
        shard_count=len(shards),
        total_bytes=total_bytes,
        is_moe=is_moe,
        recommended_format=rec_fmt,
        supported_for_pack=supported,
        support_note=note,
        has_hf_tokenizer=(find_hf_tokenizer_file(model_dir) is not None),
    )
