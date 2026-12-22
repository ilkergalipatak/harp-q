"""Zero-dependency pure-Python GGUF metadata inspector & BPE/SentencePiece tokenizer.

Supports GPT-2 byte-level BPE (Llama-3, DeepSeek-R1, Qwen2.5, Qwen3) and SentencePiece
(Mistral-7B) directly from GGUF v2/v3 headers or exported portable ``tokenizer.hqtok.json``
files without requiring ``torch``, ``transformers``, ``tokenizers``, or ``gguf``.
"""

from __future__ import annotations

import codecs
import datetime
import json
import re
import struct
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

TOKENIZER_FILENAME = "tokenizer.hqtok.json"

_GGUF_SCALAR_FMT: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}

_MOE_ARCHS = frozenset({"qwen3moe", "qwen2moe", "qwen4exp", "qwen4_moe", "mixtral", "deepseek2", "glm4moe", "gptoss", "glm-dsa"})
_SUPPORTED_DENSE_ARCHS = frozenset({"llama", "mistral", "qwen2", "qwen3"})
_SUPPORTED_MOE_ARCHS = frozenset({"qwen3moe", "gptoss", "glm-dsa", "qwen4exp", "qwen4_moe"})

_BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
# Pre-tokenizer closely matching Llama-3 / Qwen2 / Qwen3 Tiktoken regex using stdlib `re`
# (splits digits into max 3-digit runs [0-9]{1,3} just like cl100k_base / llama3).
_GPT2_PRETOK_RE = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[ ]?[^\W\d_]+"
    r"|[0-9]{1,3}"
    r"|[ ]?(?:[^\s\w]|_)+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+",
    re.UNICODE,
)

# Lazily constructed exact o200k_base pre-tokenizer regex (used by Meta Muse-Glimmer 1.5 & gpt-oss Harmony).
# Built once from stdlib `unicodedata` so zero third-party regex packages are required.
_O200K_PRETOK_RE: re.Pattern[str] | None = None


def _unicode_cat_ranges(prefixes: tuple[str, ...]) -> str:
    chars = [cp for cp in range(0x110000) if unicodedata.category(chr(cp)).startswith(prefixes)]
    if not chars:
        return ""
    ranges: list[tuple[int, int]] = []
    start = prev = chars[0]
    for cp in chars[1:]:
        if cp == prev + 1:
            prev = cp
        else:
            ranges.append((start, prev))
            start = prev = cp
    ranges.append((start, prev))

    def _esc(cp: int) -> str:
        ch = chr(cp)
        return ("\\" + ch) if ch in "\\-[]^" else ch

    return "".join(f"{_esc(a)}-{_esc(b)}" if a != b else _esc(a) for a, b in ranges)


def _get_o200k_pretok_re() -> re.Pattern[str]:
    global _O200K_PRETOK_RE
    if _O200K_PRETOK_RE is None:
        cat_l = _unicode_cat_ranges(("L",))
        cat_n = _unicode_cat_ranges(("N",))
        cat_u = _unicode_cat_ranges(("Lu", "Lt", "Lm", "Lo", "M"))
        cat_lo = _unicode_cat_ranges(("Ll", "Lm", "Lo", "M"))
        _O200K_PRETOK_RE = re.compile(
            rf"[^\r\n{cat_l}{cat_n}]?[{cat_u}]*[{cat_lo}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
            rf"|[^\r\n{cat_l}{cat_n}]?[{cat_u}]+[{cat_lo}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
            rf"|[{cat_n}]{{1,3}}"
            rf"| ?[^\s{cat_l}{cat_n}]+[\r\n/]*"
            rf"|\s*[\r\n]+"
            rf"|\s+(?!\S)"
            rf"|\s+"
        )
    return _O200K_PRETOK_RE


def _bytes_to_unicode() -> dict[int, str]:
    """Exact GPT-2 bijective byte <-> visible-unicode table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_BYTE_ENCODER: dict[int, str] = _bytes_to_unicode()
_BYTE_DECODER: dict[str, int] = {v: k for k, v in _BYTE_ENCODER.items()}


def _read_gguf_str(f) -> str:
    raw_len = f.read(8)
    if len(raw_len) != 8:
        raise ValueError("Truncated GGUF string length")
    (n,) = struct.unpack("<Q", raw_len)
    data = f.read(n)
    if len(data) != n:
        raise ValueError("Truncated GGUF string payload")
    return data.decode("utf-8", errors="replace")


def _read_gguf_value(f, vtype: int) -> Any:
    if vtype in _GGUF_SCALAR_FMT:
        fmt, sz = _GGUF_SCALAR_FMT[vtype]
        raw = f.read(sz)
        if len(raw) != sz:
            raise ValueError("Truncated GGUF scalar")
        return struct.unpack(fmt, raw)[0]
    if vtype == 8:
        return _read_gguf_str(f)
    if vtype == 9:
        hdr = f.read(12)
        if len(hdr) != 12:
            raise ValueError("Truncated GGUF array header")
        etype, count = struct.unpack("<IQ", hdr)
        if etype in _GGUF_SCALAR_FMT:
            fmt, sz = _GGUF_SCALAR_FMT[etype]
            raw = f.read(sz * count)
            if len(raw) != sz * count:
                raise ValueError("Truncated GGUF scalar array")
            if count == 0:
                return []
            return list(struct.unpack("<" + fmt[1] * count, raw))
        if etype == 8:
            return [_read_gguf_str(f) for _ in range(count)]
        return [_read_gguf_value(f, etype) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _skip_gguf_value(f, vtype: int) -> None:
    if vtype in _GGUF_SCALAR_FMT:
        f.seek(_GGUF_SCALAR_FMT[vtype][1], 1)
        return
    if vtype == 8:
        (n,) = struct.unpack("<Q", f.read(8))
        f.seek(n, 1)
        return
    if vtype == 9:
        etype, count = struct.unpack("<IQ", f.read(12))
        if etype in _GGUF_SCALAR_FMT:
            f.seek(_GGUF_SCALAR_FMT[etype][1] * count, 1)
            return
        if etype == 8:
            for _ in range(count):
                (n,) = struct.unpack("<Q", f.read(8))
                f.seek(n, 1)
            return
        for _ in range(count):
            _skip_gguf_value(f, etype)
        return
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


@dataclass(frozen=True)
class GgufHeaderInfo:
    path: str
    file_size_bytes: int
    gguf_version: int
    tensor_count: int
    architecture: str
    model_name: str
    parameter_count: int
    n_layers: int
    hidden: int
    inter: int
    n_heads: int
    n_kv_heads: int
    n_experts: int
    top_k: int
    vocab_size: int
    tokenizer_model: str
    is_moe: bool
    recommended_format: str
    supported_for_pack: bool
    support_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "file_size_bytes": self.file_size_bytes,
            "gguf_version": self.gguf_version,
            "tensor_count": self.tensor_count,
            "architecture": self.architecture,
            "model_name": self.model_name,
            "parameter_count": self.parameter_count,
            "n_layers": self.n_layers,
            "hidden": self.hidden,
            "inter": self.inter,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "n_experts": self.n_experts,
            "top_k": self.top_k,
            "vocab_size": self.vocab_size,
            "tokenizer_model": self.tokenizer_model,
            "is_moe": self.is_moe,
            "recommended_format": self.recommended_format,
            "supported_for_pack": self.supported_for_pack,
            "support_note": self.support_note,
        }


def inspect_gguf_header(gguf_path: Path | str) -> GgufHeaderInfo:
    """Parse a GGUF v2/v3 header without loading tensor weights or large vocab arrays."""
    path = Path(gguf_path)
    if not path.is_file():
        raise FileNotFoundError(f"GGUF model file not found: {path}")

    kv: dict[str, Any] = {}
    vocab_size = 0
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic {magic!r} in {path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {ver} in {path} (expected 2 or 3)")

        for _ in range(n_kv):
            key = _read_gguf_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            if key == "tokenizer.ggml.tokens" and vtype == 9:
                _et, cnt = struct.unpack("<IQ", f.read(12))
                vocab_size = int(cnt)
                for _ in range(cnt):
                    (n,) = struct.unpack("<Q", f.read(8))
                    f.seek(n, 1)
                continue
            if vtype == 9:
                _skip_gguf_value(f, vtype)
                continue
            kv[key] = _read_gguf_value(f, vtype)

    arch = str(kv.get("general.architecture", "unknown")).lower()
    model_name = str(kv.get("general.name", path.stem))
    n_layers = int(kv.get(f"{arch}.block_count", 0))
    hidden = int(kv.get(f"{arch}.embedding_length", 0))
    inter = int(kv.get(f"{arch}.feed_forward_length", kv.get(f"{arch}.expert_feed_forward_length", 0)))
    n_heads = int(kv.get(f"{arch}.attention.head_count", 0))
    n_kv_heads = int(kv.get(f"{arch}.attention.head_count_kv", n_heads))
    n_experts = int(kv.get(f"{arch}.expert_count", 0))
    top_k = int(kv.get(f"{arch}.expert_used_count", 0))
    param_count = int(kv.get("general.parameter_count", 0))
    tok_model = str(kv.get("tokenizer.ggml.model", "gpt2")).lower()
    is_moe = n_experts > 0 or arch in _MOE_ARCHS

    if is_moe:
        if arch == "gptoss":
            rec_fmt = "HQGOE001"
            supported = True
            note = "Supported gpt-oss MoE architecture -> HQGOE001 zero-Host-RAM-mirror g=32 progressive pack"
        elif arch == "glm-dsa":
            rec_fmt = "HQGLM001"
            supported = True
            note = "Supported GLM-5.3 MoE+MLA architecture -> HQGLM001 zero-Host-RAM-mirror progressive pack (no MTP head)"
        elif arch in ("qwen4exp", "qwen4_moe"):
            rec_fmt = "HQQW4001"
            supported = True
            note = "Supported Qwen4 hybrid DeltaNet+QSA+HC+PLE+MoE architecture -> HQQW4001 progressive pack (with Q8_0 KV & blk.40 MTP)"
        elif arch in _SUPPORTED_MOE_ARCHS:
            rec_fmt = "HQMOE001"
            supported = True
            note = "Supported MoE architecture -> HQMOE001 zero-Host-RAM-mirror streaming pack"
        else:
            rec_fmt = "unsupported"
            supported = False
            note = (
                f"MoE architecture '{arch}' does not yet have a validated HARP-Q packer "
                f"(supported MoE: {sorted(_SUPPORTED_MOE_ARCHS)})."
            )
    else:
        if arch in _SUPPORTED_DENSE_ARCHS:
            rec_fmt = "HQDN0001"
            supported = True
            note = (
                "Supported dense architecture -> HQDN0001 (default dense stream) "
                + ("or HQDN0002 (exact-sector per-neuron io_uring)" if hidden and hidden % 4096 == 0 else "")
            ).strip()
        else:
            rec_fmt = "unsupported"
            supported = False
            note = (
                f"Dense architecture '{arch}' does not yet have a validated HARP-Q packer "
                f"(supported dense: {sorted(_SUPPORTED_DENSE_ARCHS)})."
            )

    return GgufHeaderInfo(
        path=str(path),
        file_size_bytes=path.stat().st_size,
        gguf_version=int(ver),
        tensor_count=int(n_tensors),
        architecture=arch,
        model_name=model_name,
        parameter_count=param_count,
        n_layers=n_layers,
        hidden=hidden,
        inter=inter,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        n_experts=n_experts,
        top_k=top_k,
        vocab_size=vocab_size,
        tokenizer_model=tok_model,
        is_moe=is_moe,
        recommended_format=rec_fmt,
        supported_for_pack=supported,
        support_note=note,
    )


_PRESERVED_STRUCTURAL_TOKENS = frozenset(
    {
        # Qwen2.5 / Qwen3 / Qwen4 / DeepSeek-R1 / GLM-5 reasoning & tool markers
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        # Mistral native tool call marker
        "[TOOL_CALLS]",
        # Llama 3.1+ native python/tool call marker
        "<|python_tag|>",
        # OpenAI Harmony (gpt-oss) channel & function call markers
        "<|channel|>",
        "<|constrain|>",
        "<|message|>",
        "<|call|>",
        # Meta Muse-Glimmer 1.5 multi-message turn separator (pairs with <|message|>)
        "<|eom|>",
    }
)


@dataclass
class GgufTokenizer:
    """Self-contained pure-Python BPE / SentencePiece tokenizer + chat template formatter."""

    model_type: str  # "gpt2" (byte-level BPE) or "llama" (SentencePiece)
    tokens: list[str]
    merges: list[str] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    token_types: list[int] = field(default_factory=list)
    bos_token_id: int | None = None
    eos_token_id: int | None = None
    add_bos_token: bool = True
    add_space_prefix: bool = True
    chat_template: str = ""
    model_name: str = ""
    architecture: str = ""

    def __post_init__(self) -> None:
        self.token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(self.tokens)}
        self._merge_ranks: dict[tuple[str, str], int] = {}
        for rank, line in enumerate(self.merges):
            parts = line.split(" ", 1)
            if len(parts) == 2:
                self._merge_ranks[(parts[0], parts[1])] = rank

        # Collect special/control tokens so encode() never splits chat/BOS/EOS markers.
        specials: set[str] = set()
        for idx, tok in enumerate(self.tokens):
            tt = self.token_types[idx] if idx < len(self.token_types) else 1
            if tt in (3, 4) and len(tok) >= 2:
                specials.add(tok)
        for cand in (
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<think>",
            "</think>",
            "<|startoftext|>",
            "<|return|>",
            "<|constrain|>",
            "<|channel|>",
            "<|start|>",
            "<|end|>",
            "<|eot|>",
            "<|eom|>",
            "<|message|>",
            "<|call|>",
            "<|endofprompt|>",
            "<s>",
            "</s>",
        ):
            if cand in self.token_to_id:
                specials.add(cand)
        self._special_tokens: set[str] = specials
        if specials:
            # Exclude hundreds/thousands of `<|reserved_special_token_*|>` placeholders from the hot regex
            # (keeps encode() ~50x faster on 202K-vocab models like Muse-Glimmer); fall back to full regex
            # automatically if caller text literally contains "reserved_special_token".
            fast_specials = [s for s in specials if "reserved_special_token" not in s]
            ordered_fast = sorted(fast_specials or list(specials), key=len, reverse=True)
            self._special_re: re.Pattern[str] | None = re.compile(
                "(" + "|".join(re.escape(s) for s in ordered_fast) + ")"
            )
            self._has_reserved_specials = len(fast_specials) < len(specials)
            self._full_special_re: re.Pattern[str] | None = None
        else:
            self._special_re = None
            self._has_reserved_specials = False
            self._full_special_re = None

        self._use_o200k_pretok: bool = (
            self.architecture.lower() in ("muse_glimmer", "muse_glimmer_text", "gptoss")
            or self.detect_chat_style() in ("muse_glimmer", "harmony")
        )

        self._bpe_cache: dict[str, list[str]] = {}
        self._spm_byte_ids: dict[int, int] = {}
        if self.model_type == "llama":
            for idx, tok in enumerate(self.tokens):
                m = _BYTE_TOKEN_RE.match(tok)
                if m:
                    self._spm_byte_ids[int(m.group(1), 16)] = idx

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    @property
    def stop_token_ids(self) -> list[int]:
        stops: list[int] = []
        if self.eos_token_id is not None and 0 <= self.eos_token_id < len(self.tokens):
            stops.append(self.eos_token_id)
        for tok in (
            "<|im_end|>",
            "<|eot_id|>",
            "<|eot|>",
            "<|end_of_text|>",
            "<|endoftext|>",
            "<|return|>",
            "<|call|>",
            "<｜end▁of▁sentence｜>",
            "</s>",
        ):
            tid = self.token_to_id.get(tok)
            if tid is not None and tid not in stops:
                stops.append(tid)
        if self.detect_chat_style() == "glm5":
            for tok in ("<|user|>", "<|observation|>"):
                tid = self.token_to_id.get(tok)
                if tid is not None and tid not in stops:
                    stops.append(tid)
        return stops

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        payload = {
            "schema": "harpq_tokenizer_v1",
            "model_type": self.model_type,
            "model_name": self.model_name,
            "architecture": self.architecture,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "add_bos_token": self.add_bos_token,
            "add_space_prefix": self.add_space_prefix,
            "chat_template": self.chat_template,
            "tokens": self.tokens,
            "merges": self.merges,
            "scores": self.scores,
            "token_types": self.token_types,
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(out)
        return out

    @classmethod
    def load(cls, path_or_dir: Path | str) -> "GgufTokenizer":
        p = Path(path_or_dir)
        if p.is_dir():
            p = p / TOKENIZER_FILENAME
        if not p.is_file():
            raise FileNotFoundError(
                f"Tokenizer file not found: {p}. Export it with "
                f"`harpq pack <model.gguf> --output <pack_dir> --export-tokenizer-only`."
            )
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("schema") != "harpq_tokenizer_v1":
            raise ValueError(f"Unsupported tokenizer schema in {p}: {data.get('schema')!r}")
        return cls(
            model_type=str(data["model_type"]),
            tokens=list(data["tokens"]),
            merges=list(data.get("merges", [])),
            scores=[float(x) for x in data.get("scores", [])],
            token_types=[int(x) for x in data.get("token_types", [])],
            bos_token_id=data.get("bos_token_id"),
            eos_token_id=data.get("eos_token_id"),
            add_bos_token=bool(data.get("add_bos_token", True)),
            add_space_prefix=bool(data.get("add_space_prefix", True)),
            chat_template=str(data.get("chat_template", "")),
            model_name=str(data.get("model_name", "")),
            architecture=str(data.get("architecture", "")),
        )

    @classmethod
    def from_gguf(cls, gguf_path: Path | str) -> "GgufTokenizer":
        """Extract complete tokenizer state directly from a GGUF v2/v3 file (zero 3rd-party deps)."""
        path = Path(gguf_path)
        if not path.is_file():
            raise FileNotFoundError(f"GGUF file not found: {path}")

        wanted = {
            "general.architecture",
            "general.name",
            "tokenizer.ggml.model",
            "tokenizer.ggml.tokens",
            "tokenizer.ggml.merges",
            "tokenizer.ggml.scores",
            "tokenizer.ggml.token_type",
            "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.add_bos_token",
            "tokenizer.ggml.add_space_prefix",
            "tokenizer.chat_template",
        }
        kv: dict[str, Any] = {}
        with path.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError(f"Invalid GGUF magic in {path}")
            _ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            for _ in range(n_kv):
                key = _read_gguf_str(f)
                (vtype,) = struct.unpack("<I", f.read(4))
                if key in wanted:
                    kv[key] = _read_gguf_value(f, vtype)
                else:
                    _skip_gguf_value(f, vtype)

        tokens = kv.get("tokenizer.ggml.tokens")
        if not tokens:
            raise ValueError(f"GGUF file {path} does not contain tokenizer.ggml.tokens")
        model_type = str(kv.get("tokenizer.ggml.model", "gpt2")).lower()
        arch = str(kv.get("general.architecture", "")).lower()
        # Qwen ChatML models typically do not prepend BOS automatically.
        default_add_bos = arch not in ("qwen2", "qwen3", "qwen3moe", "qwen2moe", "qwen4exp", "qwen4_moe")
        return cls(
            model_type=model_type,
            tokens=list(tokens),
            merges=list(kv.get("tokenizer.ggml.merges", [])),
            scores=[float(x) for x in kv.get("tokenizer.ggml.scores", [])],
            token_types=[int(x) for x in kv.get("tokenizer.ggml.token_type", [])],
            bos_token_id=int(kv["tokenizer.ggml.bos_token_id"]) if "tokenizer.ggml.bos_token_id" in kv else None,
            eos_token_id=int(kv["tokenizer.ggml.eos_token_id"]) if "tokenizer.ggml.eos_token_id" in kv else None,
            add_bos_token=bool(kv.get("tokenizer.ggml.add_bos_token", default_add_bos)),
            add_space_prefix=bool(kv.get("tokenizer.ggml.add_space_prefix", model_type == "llama")),
            chat_template=str(kv.get("tokenizer.chat_template", "")),
            model_name=str(kv.get("general.name", path.stem)),
            architecture=arch,
        )

    @classmethod
    def from_hf_dir(cls, model_dir: Path | str, *, model_name: str = "", architecture: str = "") -> "GgufTokenizer":
        """Build a standalone HARP-Q tokenizer directly from Hugging Face tokenizer.json (zero dependencies)."""
        d = Path(model_dir).expanduser().resolve()
        if d.is_file():
            d = d.parent

        tok_json_path: Path | None = None
        tok_cfg_path: Path | None = None
        chat_jinja_path: Path | None = None
        for sub in (d, d / "tokenizer-compat"):
            if tok_json_path is None and (sub / "tokenizer.json").is_file():
                tok_json_path = sub / "tokenizer.json"
            if tok_cfg_path is None and (sub / "tokenizer_config.json").is_file():
                tok_cfg_path = sub / "tokenizer_config.json"
            if chat_jinja_path is None and (sub / "chat_template.jinja").is_file():
                chat_jinja_path = sub / "chat_template.jinja"
        if tok_json_path is None:
            raise FileNotFoundError(
                f"Hugging Face tokenizer.json not found in {d} (also checked {d / 'tokenizer-compat'})."
            )

        tj = json.loads(tok_json_path.read_text(encoding="utf-8"))
        tcfg = json.loads(tok_cfg_path.read_text(encoding="utf-8")) if tok_cfg_path is not None else {}
        cfg_path = d / "config.json"
        mcfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        tc = mcfg.get("text_config") if isinstance(mcfg.get("text_config"), dict) else mcfg

        model_sec = tj.get("model") or {}
        raw_vocab = model_sec.get("vocab") or {}
        added = tj.get("added_tokens") or []

        max_id = -1
        if isinstance(raw_vocab, dict):
            for _tok, tid in raw_vocab.items():
                if int(tid) > max_id:
                    max_id = int(tid)
        elif isinstance(raw_vocab, list):
            max_id = len(raw_vocab) - 1
        for item in added:
            if isinstance(item, dict) and item.get("id") is not None:
                max_id = max(max_id, int(item["id"]))
        if max_id < 0:
            raise ValueError(f"Empty vocabulary in {tok_json_path}")

        n_toks = max_id + 1
        tokens = [""] * n_toks
        token_types = [1] * n_toks
        scores: list[float] = []

        if isinstance(raw_vocab, dict):
            for tok_str, tid in raw_vocab.items():
                tokens[int(tid)] = str(tok_str)
        elif isinstance(raw_vocab, list):
            scores = [0.0] * n_toks
            for idx_i, pair in enumerate(raw_vocab):
                if isinstance(pair, list) and len(pair) >= 2:
                    tokens[idx_i] = str(pair[0])
                    scores[idx_i] = float(pair[1])

        for item in added:
            if not isinstance(item, dict) or item.get("id") is None:
                continue
            tid = int(item["id"])
            tokens[tid] = str(item.get("content", ""))
            token_types[tid] = 3 if bool(item.get("special", False)) else 4

        raw_merges = model_sec.get("merges") or []
        merges: list[str] = []
        for m in raw_merges:
            if isinstance(m, str):
                merges.append(m)
            elif isinstance(m, list) and len(m) == 2:
                merges.append(f"{m[0]} {m[1]}")

        # Detect SentencePiece (Unigram / Metaspace) vs GPT-2 Byte-Level BPE
        mtype_raw = str(model_sec.get("type", "BPE")).lower()
        pretok_str = json.dumps(tj.get("pre_tokenizer") or {})
        dec_str = json.dumps(tj.get("decoder") or {})
        if mtype_raw == "unigram" or ("Metaspace" in pretok_str and "ByteLevel" not in pretok_str and "ByteLevel" not in dec_str):
            model_type = "llama"
        else:
            model_type = "gpt2"

        t2i = {t: i for i, t in enumerate(tokens)}

        def _resolve_tok_id(val: Any) -> int | None:
            if val is None:
                return None
            if isinstance(val, int):
                return val
            if isinstance(val, list) and val:
                return _resolve_tok_id(val[0])
            if isinstance(val, dict) and isinstance(val.get("content"), str):
                return t2i.get(val["content"])
            if isinstance(val, str):
                return t2i.get(val)
            return None

        bos_id = _resolve_tok_id(tcfg.get("bos_token"))
        if bos_id is None:
            bos_id = _resolve_tok_id(tc.get("bos_token_id"))
        eos_id = _resolve_tok_id(tcfg.get("eos_token"))
        if eos_id is None:
            eos_id = _resolve_tok_id(tc.get("eos_token_id"))

        arch = (architecture or str(tc.get("model_type") or mcfg.get("model_type") or "")).lower()
        default_add_bos = arch not in ("qwen2", "qwen3", "qwen3moe", "qwen2moe", "qwen4exp", "qwen4_moe", "qwen4_moe_text")
        add_bos = bool(tcfg.get("add_bos_token", default_add_bos))
        add_space = bool(tcfg.get("add_prefix_space", model_type == "llama"))

        chat_tmpl = ""
        if chat_jinja_path is not None:
            chat_tmpl = chat_jinja_path.read_text(encoding="utf-8")
        elif isinstance(tcfg.get("chat_template"), str):
            chat_tmpl = tcfg["chat_template"]

        mname = model_name or str(mcfg.get("_name_or_path") or d.name)
        if "/" in mname:
            mname = mname.rsplit("/", 1)[-1]

        return cls(
            model_type=model_type,
            tokens=tokens,
            merges=merges,
            scores=scores,
            token_types=token_types,
            bos_token_id=bos_id,
            eos_token_id=eos_id,
            add_bos_token=add_bos,
            add_space_prefix=add_space,
            chat_template=chat_tmpl,
            model_name=mname,
            architecture=arch,
        )

    def _bpe_word(self, word_encoded: str) -> list[str]:
        cached = self._bpe_cache.get(word_encoded)
        if cached is not None:
            return cached
        if not word_encoded:
            return []
        symbols = list(word_encoded)
        if len(symbols) == 1:
            return symbols
        ranks = self._merge_ranks
        if not ranks:
            # Greedy longest-match fallback when merges were omitted.
            out: list[str] = []
            i = 0
            n = len(word_encoded)
            while i < n:
                matched = False
                for length in range(min(32, n - i), 0, -1):
                    sub = word_encoded[i : i + length]
                    if sub in self.token_to_id:
                        out.append(sub)
                        i += length
                        matched = True
                        break
                if not matched:
                    out.append(word_encoded[i])
                    i += 1
            self._bpe_cache[word_encoded] = out
            return out

        while len(symbols) > 1:
            best_rank = 1 << 60
            best_pair: tuple[str, str] | None = None
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                r = ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            merged: list[str] = []
            i = 0
            n = len(symbols)
            while i < n:
                if i + 1 < n and symbols[i] == first and symbols[i + 1] == second:
                    merged.append(first + second)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged

        self._bpe_cache[word_encoded] = symbols
        return symbols

    def _encode_gpt2_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        pretok = _get_o200k_pretok_re() if self._use_o200k_pretok else _GPT2_PRETOK_RE
        for chunk in pretok.findall(text):
            encoded = "".join(_BYTE_ENCODER[b] for b in chunk.encode("utf-8"))
            for piece in self._bpe_word(encoded):
                tid = self.token_to_id.get(piece)
                if tid is not None:
                    ids.append(tid)
                else:
                    for ch in piece:
                        cid = self.token_to_id.get(ch)
                        if cid is not None:
                            ids.append(cid)
        return ids

    def _encode_spm_plain(self, text: str, prepend_space: bool) -> list[int]:
        if not text:
            return []
        norm = ((" " + text) if (prepend_space and not text.startswith(" ")) else text).replace(" ", "▁")
        symbols = list(norm)
        t2i = self.token_to_id
        scores = self.scores
        while len(symbols) > 1:
            best_score = -1e30
            best_idx = -1
            for i in range(len(symbols) - 1):
                cand = symbols[i] + symbols[i + 1]
                tid = t2i.get(cand)
                if tid is not None:
                    sc = scores[tid] if tid < len(scores) else 0.0
                    if sc > best_score:
                        best_score = sc
                        best_idx = i
            if best_idx < 0:
                break
            symbols[best_idx : best_idx + 2] = [symbols[best_idx] + symbols[best_idx + 1]]

        ids: list[int] = []
        for sym in symbols:
            tid = t2i.get(sym)
            if tid is not None:
                ids.append(tid)
            else:
                for b in sym.encode("utf-8"):
                    bid = self._spm_byte_ids.get(b)
                    if bid is not None:
                        ids.append(bid)
        return ids

    def encode(self, text: str, *, add_bos: bool | None = None) -> list[int]:
        """Encode ``text`` into exact token IDs, preserving special tokens."""
        use_bos = self.add_bos_token if add_bos is None else add_bos
        ids: list[int] = []
        if use_bos and self.bos_token_id is not None:
            bos_tok = self.tokens[self.bos_token_id] if 0 <= self.bos_token_id < len(self.tokens) else ""
            if not (bos_tok and text.startswith(bos_tok)):
                ids.append(self.bos_token_id)

        special_re = self._special_re
        if self._has_reserved_specials and "reserved_special_token" in text:
            if self._full_special_re is None:
                ordered_all = sorted(self._special_tokens, key=len, reverse=True)
                self._full_special_re = re.compile("(" + "|".join(re.escape(s) for s in ordered_all) + ")")
            special_re = self._full_special_re
        if special_re is not None:
            segments = special_re.split(text)
        else:
            segments = [text]

        first_plain = True
        for seg in segments:
            if not seg:
                continue
            if seg in self._special_tokens:
                ids.append(self.token_to_id[seg])
                first_plain = False
            elif self.model_type == "llama":
                ids.extend(self._encode_spm_plain(seg, prepend_space=(first_plain and self.add_space_prefix)))
                first_plain = False
            else:
                ids.extend(self._encode_gpt2_plain(seg))
                first_plain = False
        return ids

    def token_to_bytes(self, token_id: int, *, skip_special_tokens: bool = True) -> bytes:
        if token_id < 0 or token_id >= len(self.tokens):
            return b""
        tok = self.tokens[token_id]
        if skip_special_tokens and tok in self._special_tokens and tok not in _PRESERVED_STRUCTURAL_TOKENS:
            return b""
        if self.model_type == "llama":
            m = _BYTE_TOKEN_RE.match(tok)
            if m:
                return bytes([int(m.group(1), 16)])
            return tok.replace("▁", " ").encode("utf-8")
        # GPT-2 byte-level BPE
        out = bytearray()
        for ch in tok:
            b = _BYTE_DECODER.get(ch)
            if b is not None:
                out.append(b)
            else:
                out.extend(ch.encode("utf-8"))
        return bytes(out)

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        raw = b"".join(self.token_to_bytes(tid, skip_special_tokens=skip_special_tokens) for tid in token_ids)
        return raw.decode("utf-8", errors="replace")

    def create_streaming_decoder(self, *, skip_special_tokens: bool = True) -> "StreamingDecoder":
        return StreamingDecoder(self, skip_special_tokens=skip_special_tokens)

    def detect_chat_style(self) -> str:
        t2i = self.token_to_id
        name = self.model_name.lower()
        arch = self.architecture.lower()
        if (
            arch in ("muse_glimmer", "muse_glimmer_text")
            or ("<|start|>" in t2i and "<|message|>" in t2i and "<|eot|>" in t2i and "<|end|>" not in t2i)
        ):
            return "muse_glimmer"
        if "<|start|>" in t2i and "<|message|>" in t2i and "<|end|>" in t2i:
            return "harmony"
        if "[gMASK]" in t2i and "<sop>" in t2i and "<|user|>" in t2i and "<|assistant|>" in t2i:
            return "glm5"
        if "<｜User｜>" in t2i and "<｜Assistant｜>" in t2i:
            return "deepseek_r1"
        if "<|im_start|>" in t2i and "<|im_end|>" in t2i:
            return "chatml"
        if "<|start_header_id|>" in t2i and "<|eot_id|>" in t2i:
            return "llama3"
        if self.model_type == "llama" or "mistral" in name:
            return "mistral"
        return "plain"

    def format_chat_prompt(self, messages: Sequence[dict[str, str]]) -> str:
        """Render OpenAI-style chat messages into the model's native chat prompt format."""
        style = self.detect_chat_style()
        if style == "muse_glimmer":
            t2i = self.token_to_id
            bos = "<|begin_of_text|>" if "<|begin_of_text|>" in t2i else ""
            sys_parts = [
                "You are an open source large language model trained by Meta Superintelligence Labs",
                "Knowledge cutoff: 2026-02-28.",
                f"Current date: {datetime.date.today().isoformat()}.",
            ]
            caller_sys = [
                str(m.get("content", "")).strip()
                for m in messages
                if str(m.get("role", "")).strip() in ("system", "developer") and str(m.get("content", "")).strip()
            ]
            if caller_sys:
                sys_parts.extend(caller_sys)
            sys_parts.append("Reasoning strength: 256.")
            sys_parts.append(
                'Use the appropriate recipient for each message:\n\n'
                '- "self": private reasoning and tool planning.\n'
                '- "commentary": user-visible intermediate updates while the assistant will continue working, '
                'including messages sent to the user before or between tool calls.\n'
                '- "user": messages that end the assistant turn, such as a completed response or clarification '
                'question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n\n'
                '# Valid recipients: "self", "commentary", "user".'
            )
            parts = [f"{bos}<|start|>system<|message|>" + "\n\n".join(sys_parts) + "<|eot|>"]
            for msg in messages:
                role = str(msg.get("role", "user")).strip()
                content = str(msg.get("content", ""))
                if role in ("system", "developer"):
                    continue
                if role == "assistant":
                    parts.append(f"<|start|>assistant to=user<|message|>{content}<|eot|>")
                else:
                    parts.append(f"<|start|>user<|message|>{content}<|eot|>")
            parts.append("<|start|>assistant")
            return "".join(parts)

        if style == "harmony":
            parts: list[str] = []
            has_sys = any(str(m.get("role", "")).strip() == "system" for m in messages)
            if not has_sys:
                parts.append("<|start|>system<|message|>Reasoning: low<|end|>")
            for msg in messages:
                role = str(msg.get("role", "user")).strip()
                content = str(msg.get("content", ""))
                if role == "assistant":
                    parts.append(f"<|start|>assistant<|channel|>final<|message|>{content}<|end|>")
                else:
                    parts.append(f"<|start|>{role}<|message|>{content}<|end|>")
            parts.append("<|start|>assistant")
            return "".join(parts)

        if style == "glm5":
            parts = ["[gMASK]<sop>"]
            has_sys = any(str(m.get("role", "")).strip() == "system" for m in messages)
            if not has_sys:
                parts.append("<|system|>Reasoning Effort: Low")
            for msg in messages:
                role = str(msg.get("role", "user")).strip()
                content = str(msg.get("content", ""))
                if role == "system":
                    parts.append(f"<|system|>{content}")
                elif role == "user":
                    parts.append(f"<|user|>{content}")
                elif role == "assistant":
                    parts.append(f"<|assistant|><think></think>{content}")
            parts.append("<|assistant|><think>")
            return "".join(parts)

        if style == "chatml":
            parts: list[str] = []
            for msg in messages:
                role = str(msg.get("role", "user")).strip()
                content = str(msg.get("content", ""))
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            parts.append("<|im_start|>assistant\n")
            return "".join(parts)

        if style == "deepseek_r1":
            sys_parts = [str(m.get("content", "")) for m in messages if m.get("role") == "system"]
            out = ["<｜begin▁of▁sentence｜>"]
            if sys_parts:
                out.append("\n\n".join(sys_parts).strip() + "\n\n")
            for msg in messages:
                role = str(msg.get("role", "user")).strip()
                content = str(msg.get("content", ""))
                if role == "user":
                    out.append(f"<｜User｜>{content}")
                elif role == "assistant":
                    out.append(f"<｜Assistant｜>{content}<｜end▁of▁sentence｜>")
            out.append("<｜Assistant｜>")
            return "".join(out)

        if style == "llama3":
            out = ["<|begin_of_text|>"]
            for msg in messages:
                role = str(msg.get("role", "user")).strip()
                content = str(msg.get("content", ""))
                out.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>")
            out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
            return "".join(out)

        if style == "mistral":
            sys_parts = [str(m.get("content", "")) for m in messages if m.get("role") == "system"]
            sys_prefix = ("\n\n".join(sys_parts).strip() + "\n\n") if sys_parts else ""
            out = []
            first_user = True
            for msg in messages:
                role = str(msg.get("role", "user")).strip()
                content = str(msg.get("content", ""))
                if role == "user":
                    prefix = sys_prefix if first_user else ""
                    first_user = False
                    out.append(f"[INST] {prefix}{content} [/INST]")
                elif role == "assistant":
                    out.append(f" {content}</s> ")
            return "".join(out)

        # Plain fallback
        lines: list[str] = []
        for msg in messages:
            role = str(msg.get("role", "user")).strip().capitalize()
            lines.append(f"{role}: {msg.get('content', '')}")
        lines.append("Assistant:")
        return "\n".join(lines)


class StreamingDecoder:
    """UTF-8-safe incremental token decoder (cleanly handles multi-byte chars across tokens)."""

    def __init__(self, tokenizer: GgufTokenizer, *, skip_special_tokens: bool = True) -> None:
        self._tok = tokenizer
        self._skip_special = skip_special_tokens
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, token_id: int) -> str:
        chunk = self._tok.token_to_bytes(token_id, skip_special_tokens=self._skip_special)
        if not chunk:
            return ""
        return self._utf8.decode(chunk, final=False)

    def flush(self) -> str:
        return self._utf8.decode(b"", final=True)
