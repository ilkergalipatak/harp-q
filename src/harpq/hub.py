"""Hugging Face Hub integration for HARP-Q: smart ``harpq pull`` and verified ``harpq push``.

``harpq pull`` works with zero mandatory third-party dependencies (pure Python stdlib
resumable HTTP download):
  - If the Hugging Face repository already contains a pre-packed HARP-Q model
    (``manifest.json`` + ``trunk_*.bin``), it downloads the pack directly and
    verifies 4096B alignment + CRC32C integrity.
  - If the repository contains standard ``.gguf`` weights (single or sharded),
    it downloads the chosen quant, automatically runs ``harpq pack`` to produce a
    verified HARP-Q pack, optionally removes the temporary GGUF, and notifies any
    running local HARP-Q server via ``POST /v1/harpq/models/rescan``.

``harpq push`` validates a local HARP-Q pack (CRC32C), generates a clean Hugging Face
model card (``README.md`` with YAML metadata & quickstart), and publishes the pack
via ``huggingface_hub`` (supporting multi-GB LFS/Xet uploads).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .model_manager import slugify_model_id
from .model_runtime import ModelPackInfo, inspect_model_pack, verify_model_pack

DEFAULT_HF_ENDPOINT = "https://huggingface.co"

_HARPQ_TRUNK_FILES = frozenset(
    {
        "trunk_qwen4.bin",
        "trunk_glm5.bin",
        "trunk_gptoss.bin",
        "trunk_moe.bin",
        "trunk_dense.bin",
        "trunk_neurons.bin",
    }
)

_HARPQ_PACK_EXTS = (".bin", ".json", ".txt", ".md")
_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_SAFETENSORS_META_FILES = frozenset(
    {
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
        "tokenizer-compat/tokenizer.json",
        "tokenizer-compat/tokenizer_config.json",
        "tokenizer-compat/chat_template.jinja",
        "tokenizer-compat/special_tokens_map.json",
    }
)

# Prefer higher-precision source GGUFs when re-quantizing into HARP-Q 2+2 bit progressive packs
_QUANT_PRIORITY = (
    "q8_0",
    "bf16",
    "f16",
    "q6_k",
    "q5_k_m",
    "q5_k_s",
    "q4_k_m",
    "ud-q4_k_xl",
    "iq4_xs",
    "ud-iq4_xs",
    "q4_k_s",
    "q4_0",
    "iq3_xxs",
)


class HubError(RuntimeError):
    """Raised when a Hugging Face Hub inspect, download, or upload operation fails."""


@dataclass(frozen=True)
class HubFileEntry:
    path: str
    size: int = 0
    oid: str = ""


@dataclass(frozen=True)
class HubRepoInspection:
    repo_id: str
    revision: str
    kind: str  # "harpq_pack" | "gguf" | "safetensors" | "unknown"
    files: list[HubFileEntry]
    pack_subdir: str = ""  # "" if manifest.json is at repo root, else subdir prefix
    gguf_groups: dict[str, list[HubFileEntry]] = field(default_factory=dict)
    safetensors_files: list[HubFileEntry] = field(default_factory=list)
    safetensors_meta_files: list[HubFileEntry] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_id": self.repo_id,
            "revision": self.revision,
            "kind": self.kind,
            "pack_subdir": self.pack_subdir,
            "file_count": len(self.files),
            "gguf_choices": {
                k: {
                    "files": [f.path for f in flist],
                    "total_gb": round(sum(f.size for f in flist) / 1e9, 3),
                }
                for k, flist in self.gguf_groups.items()
            },
            "safetensors_shards": len(self.safetensors_files),
            "safetensors_total_gb": round(sum(f.size for f in self.safetensors_files) / 1e9, 3),
        }


def resolve_hf_token(explicit: str | None = None) -> str | None:
    if explicit and explicit.strip():
        return explicit.strip()
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    hf_home = os.environ.get("HF_HOME", "").strip()
    candidates = []
    if hf_home:
        candidates.append(Path(hf_home) / "token")
    candidates.append(Path.home() / ".cache" / "huggingface" / "token")
    for p in candidates:
        try:
            if p.is_file():
                tok = p.read_text(encoding="utf-8").strip()
                if tok:
                    return tok
        except OSError:
            continue
    return None


def _hf_headers(token: str | None) -> dict[str, str]:
    hdrs = {"User-Agent": "harpq-hub/0.1.0"}
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    return hdrs


def list_hf_repo_files(
    repo_id: str,
    *,
    revision: str = "main",
    token: str | None = None,
    endpoint: str = DEFAULT_HF_ENDPOINT,
    timeout_s: float = 30.0,
) -> list[HubFileEntry]:
    """List all files in a Hugging Face model repository via pure stdlib HTTP."""
    base = endpoint.rstrip("/")
    quoted_repo = urllib.parse.quote(repo_id.strip("/"), safe="/")
    quoted_rev = urllib.parse.quote(revision, safe="")
    url: str | None = f"{base}/api/models/{quoted_repo}/tree/{quoted_rev}?recursive=true"
    hdrs = _hf_headers(token)
    out: list[HubFileEntry] = []

    while url:
        req = urllib.request.Request(url, headers=hdrs, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                link_hdr = resp.headers.get("Link", "")
        except urllib.error.HTTPError as exc:
            msg = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code in (401, 403):
                raise HubError(
                    f"Authentication required or denied for '{repo_id}' (HTTP {exc.code}). "
                    f"Pass --token <HF_TOKEN> or set HF_TOKEN."
                ) from exc
            if exc.code == 404:
                raise HubError(f"Hugging Face repository '{repo_id}' (revision '{revision}') not found (HTTP 404).") from exc
            raise HubError(f"Hugging Face API error for '{repo_id}' (HTTP {exc.code}): {msg}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise HubError(f"Failed to contact Hugging Face Hub ({url}): {exc}") from exc

        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict) or item.get("type") != "file":
                    continue
                fpath = str(item.get("path", "")).strip()
                if not fpath:
                    continue
                sz = int(item.get("size") or (item.get("lfs") or {}).get("size") or 0)
                oid = str(item.get("oid") or (item.get("lfs") or {}).get("oid") or "")
                out.append(HubFileEntry(path=fpath, size=sz, oid=oid))

        # Follow RFC 5988 pagination Link: <...>; rel="next" if present
        next_url = None
        for part in link_hdr.split(","):
            if 'rel="next"' in part:
                m = re.search(r"<([^>]+)>", part)
                if m:
                    next_url = m.group(1)
                    break
        url = next_url
    return out


def classify_hf_files(repo_id: str, files: list[HubFileEntry], *, revision: str = "main") -> HubRepoInspection:
    """Classify a repo's file tree as a native HARP-Q pack, a GGUF repo, or unknown."""
    by_dir: dict[str, set[str]] = {}
    for f in files:
        p = f.path.strip("/")
        if "/" in p:
            parent, name = p.rsplit("/", 1)
        else:
            parent, name = "", p
        by_dir.setdefault(parent, set()).add(name)

    # 1. Check for ready HARP-Q pack (manifest.json + trunk_*.bin in root or a subfolder)
    for subdir in sorted(by_dir.keys(), key=lambda s: (s.count("/"), len(s), s)):
        names = by_dir[subdir]
        if "manifest.json" in names and any(tr in names for tr in _HARPQ_TRUNK_FILES):
            return HubRepoInspection(
                repo_id=repo_id,
                revision=revision,
                kind="harpq_pack",
                files=files,
                pack_subdir=subdir,
            )

    # 2. Check for GGUF files (grouping multi-shard bundles cleanly, skipping vision/PLE sidecars)
    gguf_groups: dict[str, list[HubFileEntry]] = {}
    for f in files:
        if not f.path.lower().endswith(".gguf"):
            continue
        low_path = f.path.lower()
        base_name = low_path.rsplit("/", 1)[-1]
        if any(skip in base_name for skip in ("mmproj", "ngram", "-ple-", "_ple_")) or low_path.startswith("ngram/"):
            continue
        m = _SHARD_RE.match(f.path)
        if m:
            group_key = m.group(1)
        else:
            group_key = f.path[:-5]
        gguf_groups.setdefault(group_key, []).append(f)

    for k in gguf_groups:
        gguf_groups[k].sort(key=lambda e: e.path.lower())

    if gguf_groups:
        return HubRepoInspection(
            repo_id=repo_id,
            revision=revision,
            kind="gguf",
            files=files,
            gguf_groups=gguf_groups,
        )

    # 3. Check for HF BF16/FP16 safetensors model (config.json + root *.safetensors)
    root_names = by_dir.get("", set())
    st_files = sorted(
        (f for f in files if "/" not in f.path.strip("/") and f.path.lower().endswith(".safetensors")),
        key=lambda e: e.path.lower(),
    )
    if "config.json" in root_names and st_files:
        st_meta = sorted(
            (f for f in files if f.path.strip("/") in _SAFETENSORS_META_FILES),
            key=lambda e: e.path.lower(),
        )
        return HubRepoInspection(
            repo_id=repo_id,
            revision=revision,
            kind="safetensors",
            files=files,
            safetensors_files=st_files,
            safetensors_meta_files=st_meta,
        )

    return HubRepoInspection(repo_id=repo_id, revision=revision, kind="unknown", files=files)


def inspect_hf_repo(
    repo_id: str,
    *,
    revision: str = "main",
    token: str | None = None,
    endpoint: str = DEFAULT_HF_ENDPOINT,
) -> HubRepoInspection:
    files = list_hf_repo_files(repo_id, revision=revision, token=token, endpoint=endpoint)
    return classify_hf_files(repo_id, files, revision=revision)


def select_gguf_group(
    inspection: HubRepoInspection,
    *,
    quant: str | None = None,
    filename: str | None = None,
) -> tuple[str, list[HubFileEntry]]:
    """Select the exact GGUF file (or shard bundle) to download from a GGUF repo."""
    groups = inspection.gguf_groups
    if not groups:
        raise HubError(f"No .gguf weight files found in '{inspection.repo_id}'.")

    if filename:
        fn_low = filename.strip().lower()
        for gk, flist in groups.items():
            for fe in flist:
                if fe.path.lower() == fn_low or fe.path.rsplit("/", 1)[-1].lower() == fn_low:
                    return gk, flist
        raise HubError(
            f"GGUF file '{filename}' not found in '{inspection.repo_id}'. "
            f"Available: {sorted(groups.keys())}"
        )

    if quant:
        q_low = quant.strip().lower()
        hits = [(gk, flist) for gk, flist in groups.items() if q_low in gk.lower()]
        if not hits:
            raise HubError(
                f"Quant '{quant}' not found in '{inspection.repo_id}'. "
                f"Available choices: {sorted(groups.keys())}"
            )
        # Prefer exact token boundary or shortest match
        hits.sort(key=lambda item: (len(item[0]), item[0].lower()))
        return hits[0]

    if len(groups) == 1:
        gk = next(iter(groups))
        return gk, groups[gk]

    # Automatic best-quant choice for HARP-Q progressive packing
    for pref in _QUANT_PRIORITY:
        cands = [(gk, flist) for gk, flist in groups.items() if pref in gk.lower()]
        if cands:
            cands.sort(key=lambda item: (len(item[0]), item[0].lower()))
            return cands[0]

    # Fallback: first sorted group
    first_key = sorted(groups.keys())[0]
    return first_key, groups[first_key]


def download_hf_file(
    repo_id: str,
    file_path: str,
    dest_path: Path,
    *,
    expected_size: int = 0,
    revision: str = "main",
    token: str | None = None,
    endpoint: str = DEFAULT_HF_ENDPOINT,
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> Path:
    """Download a single file from Hugging Face Hub with HTTP Range resume support."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file() and expected_size > 0 and dest_path.stat().st_size == expected_size:
        if progress_cb is not None:
            progress_cb(file_path, expected_size, expected_size)
        return dest_path

    part_path = dest_path.with_name(dest_path.name + ".part")
    resume_pos = part_path.stat().st_size if part_path.is_file() else 0
    if expected_size > 0 and resume_pos > expected_size:
        resume_pos = 0
        part_path.unlink(missing_ok=True)

    base = endpoint.rstrip("/")
    quoted_repo = urllib.parse.quote(repo_id.strip("/"), safe="/")
    quoted_rev = urllib.parse.quote(revision, safe="")
    quoted_file = urllib.parse.quote(file_path.lstrip("/"), safe="/")
    url = f"{base}/{quoted_repo}/resolve/{quoted_rev}/{quoted_file}"

    hdrs = _hf_headers(token)
    if resume_pos > 0:
        hdrs["Range"] = f"bytes={resume_pos}-"

    req = urllib.request.Request(url, headers=hdrs, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            status = getattr(resp, "status", 200)
            if status == 206 and resume_pos > 0:
                mode = "ab"
                downloaded = resume_pos
            else:
                mode = "wb"
                downloaded = 0
            clen = resp.headers.get("Content-Length")
            total = (downloaded + int(clen)) if (clen and clen.isdigit()) else expected_size
            with part_path.open(mode) as fout:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fout.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        progress_cb(file_path, downloaded, total)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and expected_size > 0 and resume_pos == expected_size:
            part_path.replace(dest_path)
            return dest_path
        raise HubError(f"Download failed for '{file_path}' from '{repo_id}' (HTTP {exc.code})") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise HubError(f"Network error downloading '{file_path}' from '{repo_id}': {exc}") from exc

    part_path.replace(dest_path)
    return dest_path


def default_pull_root() -> Path:
    env_dir = os.environ.get("HARPQ_MODELS_DIR", "").strip()
    if env_dir:
        first = env_dir.split(os.pathsep)[0].strip()
        if first:
            return Path(first).expanduser()
    if os.name == "nt":
        c_models = Path("C:/harpq_models")
        if c_models.is_dir():
            return c_models
    return Path.home() / ".harpq" / "models"


def fetch_hf_json_file(
    repo_id: str,
    file_path: str,
    *,
    revision: str = "main",
    token: str | None = None,
    endpoint: str = DEFAULT_HF_ENDPOINT,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Fetch and parse a small JSON file (e.g. model.safetensors.index.json) from Hugging Face Hub."""
    base = endpoint.rstrip("/")
    quoted_repo = urllib.parse.quote(repo_id.strip("/"), safe="/")
    quoted_rev = urllib.parse.quote(revision, safe="")
    quoted_file = urllib.parse.quote(file_path.lstrip("/"), safe="/")
    url = f"{base}/{quoted_repo}/resolve/{quoted_rev}/{quoted_file}"
    req = urllib.request.Request(url, headers=_hf_headers(token), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise HubError(f"Failed to fetch '{file_path}' from '{repo_id}': {exc}") from exc


_VISUAL_TENSOR_PREFIXES = (
    "visual.",
    "model.visual.",
    "vision_tower.",
    "model.vision_tower.",
    "vision_adapter.",
    "model.vision_adapter.",
    "vision_projection.",
    "model.vision_projection.",
    "vision_model.",
    "model.vision_model.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
)


def select_safetensors_shards(
    inspection: HubRepoInspection,
    weight_map: dict[str, str] | None = None,
    *,
    skip_visual: bool = True,
    skip_ple_shards: bool = False,
) -> tuple[list[HubFileEntry], list[HubFileEntry]]:
    """Return ``(selected_shards, skipped_shards)`` filtering out unused visual-only / PLE-only shards."""
    if not weight_map:
        return list(inspection.safetensors_files), []
    needed_names: set[str] = set()
    for tensor_name, shard_name in weight_map.items():
        if skip_visual and (".visual." in tensor_name or tensor_name.startswith(_VISUAL_TENSOR_PREFIXES)):
            continue
        if skip_ple_shards and "ngram_embedding.shard_" in tensor_name:
            continue
        needed_names.add(str(shard_name))
    selected: list[HubFileEntry] = []
    skipped: list[HubFileEntry] = []
    for fe in inspection.safetensors_files:
        if fe.path in needed_names or fe.path.rsplit("/", 1)[-1] in needed_names:
            selected.append(fe)
        else:
            skipped.append(fe)
    if not selected:
        return list(inspection.safetensors_files), []
    return selected, skipped


def select_harpq_pack_files(inspection: HubRepoInspection) -> list[tuple[HubFileEntry, str]]:
    """Return list of (HubFileEntry, relative_dest_path) for a native HARP-Q repo."""
    prefix = (inspection.pack_subdir.strip("/") + "/") if inspection.pack_subdir else ""
    out: list[tuple[HubFileEntry, str]] = []
    for fe in inspection.files:
        p = fe.path.strip("/")
        if prefix and not p.startswith(prefix):
            continue
        rel = p[len(prefix) :] if prefix else p
        if not rel or rel.startswith(".") or rel.startswith(".git"):
            continue
        low = rel.lower()
        if low.endswith(_HARPQ_PACK_EXTS) or low.endswith(".safetensors") or low.endswith(".gguf"):
            out.append((fe, rel))
    return out


def notify_server_rescan(
    *,
    server_url: str | None = None,
    api_key: str | None = None,
    timeout_s: float = 1.5,
) -> dict[str, Any] | None:
    """Ping a running HARP-Q HTTP server to rescan --models-dir without restarting."""
    urls = [server_url.rstrip("/")] if server_url else ["http://127.0.0.1:8001", "http://127.0.0.1:8080", "http://127.0.0.1:8000", "http://127.0.0.1:11434"]
    hdrs: dict[str, str] = {"Content-Type": "application/json"}
    tok = api_key or os.environ.get("HARPQ_API_KEY", "").strip()
    if tok:
        hdrs["Authorization"] = f"Bearer {tok}"
    for base in urls:
        req = urllib.request.Request(f"{base}/v1/harpq/models/rescan", data=b"{}", headers=hdrs, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if isinstance(data, dict) and "available_models" in data:
                        return {"endpoint": base, **data}
        except Exception:
            continue
    return None


def generate_model_card(
    pack_info: ModelPackInfo,
    repo_id: str,
    *,
    base_model: str | None = None,
    license_name: str | None = None,
    extra_notes: str = "",
) -> str:
    """Generate a Hugging Face-compatible README.md model card for a HARP-Q pack."""
    arch = str((pack_info.manifest or {}).get("architecture") or pack_info.format.lower())
    tags = [
        "harp-q",
        "progressive-quantization",
        "4-bit",
        "2+2-bit",
        "llm",
        pack_info.format.lower(),
        arch.lower(),
    ]
    yaml_lines = [
        "---",
        "library_name: harpq",
        "pipeline_tag: text-generation",
    ]
    if license_name:
        yaml_lines.append(f"license: {license_name.strip()}")
    if base_model:
        yaml_lines.append(f"base_model: {base_model.strip()}")
    yaml_lines.append("tags:")
    for t in dict.fromkeys(tags):
        yaml_lines.append(f"  - {t}")
    yaml_lines.append("---")

    geom = (
        f"{pack_info.n_layers} layers | hidden={pack_info.hidden} | inter={pack_info.inter} | "
        f"heads={pack_info.n_heads}:{pack_info.n_kv_heads} | vocab={pack_info.vocab}"
    )
    if pack_info.n_experts > 0:
        geom += f" | MoE {pack_info.n_experts} experts (top-{pack_info.top_k})"

    stages_str = ", ".join(f"s{s}" for s in sorted(pack_info.available_stages)) or "s0"
    body = [
        *yaml_lines,
        "",
        f"# {pack_info.model_name} - HARP-Q Pack (`{pack_info.format}`)",
        "",
        "Pre-packed **HARP-Q** (Hierarchy-Aware Residual Progressive Quantization) model ready for "
        "zero-Host-RAM-mirror execution on consumer GPUs with 4096-byte aligned NVMe streaming and "
        "inline SSE4.2 CRC32C packet verification.",
        "",
        "## Model Summary",
        "",
        "| Property | Value |",
        "| :--- | :--- |",
        f"| **Model Name** | `{pack_info.model_name}` |",
        f"| **HARP-Q Format** | `{pack_info.format}` (stages: `{stages_str}`) |",
        f"| **Architecture** | `{arch}` |",
        f"| **Geometry** | {geom} |",
        f"| **Pack Size on Disk** | `{pack_info.disk_bytes / 1e9:.2f} GB` |",
        f"| **Minimum VRAM** | `~{pack_info.min_vram_gb:.2f} GB` |",
        f"| **Recommended VRAM** | `~{pack_info.recommended_vram_gb:.2f} GB` |",
        f"| **Host RAM RSS** | `~{pack_info.estimated_host_rss_gb:.2f} GB` (zero Host-RAM weight mirror) |",
        f"| **Portable Tokenizer** | `{'included (tokenizer.hqtok.json)' if pack_info.has_tokenizer else 'external'}` |",
    ]
    if base_model:
        body.append(f"| **Base Model** | `{base_model.strip()}` |")
    if license_name:
        body.append(f"| **License** | `{license_name.strip()}` |")

    model_slug = slugify_model_id(pack_info.model_name)
    body.extend(
        [
            "",
            "## Quickstart with HARP-Q",
            "",
            "```bash",
            "# 1. Pull directly (no re-quantization required)",
            f"harpq pull {repo_id}",
            "",
            "# 2. Serve via OpenAI, Anthropic (Claude Code), and Ollama APIs",
            f"harpq serve --models-dir ~/.harpq/models",
            "",
            "# 3. Or run a single prompt directly",
            f"harpq run ~/.harpq/models/{model_slug}_pack --chat -p \"Explain progressive quantization.\"",
            "```",
            "",
            "## Integrity & Verification",
            "",
            "Every weight packet in this pack is 4096-byte sector aligned and protected by CRC32C checksums:",
            "",
            "```bash",
            f"harpq verify ~/.harpq/models/{model_slug}_pack --deep",
            "```",
        ]
    )
    if extra_notes.strip():
        body.extend(["", "## Notes", "", extra_notes.strip()])
    body.append("")
    return "\n".join(body)


def push_pack_to_hub(
    pack_dir: Path | str,
    repo_id: str,
    *,
    token: str | None = None,
    private: bool = False,
    base_model: str | None = None,
    license_name: str | None = None,
    commit_message: str | None = None,
    skip_verify: bool = False,
    deep_verify: bool = False,
    overwrite_readme: bool = False,
    dry_run: bool = False,
    native_build: Path | str | None = None,
) -> dict[str, Any]:
    """Validate a HARP-Q pack, generate README.md model card, and upload to Hugging Face Hub."""
    pdir = Path(pack_dir).expanduser().resolve()
    info = inspect_model_pack(pdir)

    verify_summary: dict[str, Any] = {"skipped": True}
    if not skip_verify:
        rep = verify_model_pack(pdir, deep=deep_verify, native_build=native_build)
        verify_summary = rep.to_dict()
        if not rep.verified:
            raise HubError(
                f"Pack integrity verification FAILED before upload ({len(rep.errors)} error(s)): "
                + "; ".join(rep.errors[:3])
            )

    readme_path = pdir / "README.md"
    generated_readme = generate_model_card(info, repo_id, base_model=base_model, license_name=license_name)
    readme_written = False
    if overwrite_readme or not readme_path.is_file():
        if not dry_run:
            readme_path.write_text(generated_readme, encoding="utf-8")
            readme_written = True

    upload_files = sorted(
        [str(p.relative_to(pdir)).replace("\\", "/") for p in pdir.rglob("*") if p.is_file() and not p.name.endswith(".part")]
    )
    if "README.md" not in upload_files:
        upload_files.insert(0, "README.md")

    report: dict[str, Any] = {
        "action": "push_plan" if dry_run else "push",
        "repo_id": repo_id,
        "repo_url": f"{DEFAULT_HF_ENDPOINT}/{repo_id}",
        "pack_dir": str(pdir),
        "format": info.format,
        "model_name": info.model_name,
        "disk_gb": round(info.disk_bytes / 1e9, 3),
        "private": private,
        "files": upload_files,
        "readme_generated": readme_written or dry_run,
        "verification": verify_summary,
    }
    if dry_run:
        report["readme_preview"] = generated_readme
        return report

    hf_tok = resolve_hf_token(token)
    if not hf_tok:
        raise HubError("Hugging Face write token required for 'harpq push'. Pass --token <HF_TOKEN> or set HF_TOKEN.")

    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HubError(
            "Uploading multi-GB HARP-Q packs to Hugging Face Hub requires 'huggingface_hub'. "
            "Install it with: pip install huggingface_hub"
        ) from exc

    api = HfApi(token=hf_tok)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    msg = commit_message or f"Upload HARP-Q {info.format} pack ({info.model_name})"
    commit_info = api.upload_folder(
        folder_path=str(pdir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=msg,
        ignore_patterns=["*.part", ".gguf_download/*", ".safetensors_download/*", "__pycache__/*"],
    )
    report["commit_url"] = str(getattr(commit_info, "commit_url", f"{DEFAULT_HF_ENDPOINT}/{repo_id}"))
    return report


def pull_model_from_hub(
    repo_id: str,
    *,
    output_dir: Path | str | None = None,
    models_dir: Path | str | None = None,
    quant: str | None = None,
    filename: str | None = None,
    ple_gguf: Path | str | None = None,
    revision: str = "main",
    token: str | None = None,
    endpoint: str = DEFAULT_HF_ENDPOINT,
    keep_gguf: bool = False,
    dry_run: bool = False,
    notify_server: bool = True,
    server_url: str | None = None,
    server_api_key: str | None = None,
    pack_callback: Callable[[Path, Path], int] | None = None,
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> dict[str, Any]:
    """Pull a HARP-Q pack, BF16 safetensors repo, or GGUF repo from Hugging Face Hub."""
    hf_tok = resolve_hf_token(token)
    insp = inspect_hf_repo(repo_id, revision=revision, token=hf_tok, endpoint=endpoint)
    if insp.kind == "unknown":
        raise HubError(
            f"Repository '{repo_id}' contains neither a HARP-Q pack (manifest.json + trunk_*.bin), "
            f"BF16 .safetensors weights (config.json + *.safetensors), nor .gguf weight files."
        )

    repo_slug = slugify_model_id(repo_id.rsplit("/", 1)[-1])
    if output_dir is not None:
        dest_dir = Path(output_dir).expanduser().resolve()
    else:
        root = Path(models_dir).expanduser() if models_dir is not None else default_pull_root()
        dir_name = repo_slug if repo_slug.endswith("_pack") else f"{repo_slug}_pack"
        dest_dir = (root / dir_name).resolve()

    if insp.kind == "harpq_pack":
        plan_files = select_harpq_pack_files(insp)
        total_bytes = sum(fe.size for fe, _ in plan_files)
        report: dict[str, Any] = {
            "action": "pull_plan" if dry_run else "pull",
            "mode": "native_harpq_pack",
            "repo_id": repo_id,
            "revision": revision,
            "output_dir": str(dest_dir),
            "files": [rel for _, rel in plan_files],
            "total_gb": round(total_bytes / 1e9, 3),
        }
        if dry_run:
            return report

        t0 = time.monotonic()
        dest_dir.mkdir(parents=True, exist_ok=True)
        for fe, rel in plan_files:
            download_hf_file(
                repo_id,
                fe.path,
                dest_dir / rel,
                expected_size=fe.size,
                revision=revision,
                token=hf_tok,
                endpoint=endpoint,
                progress_cb=progress_cb,
            )
        rep = verify_model_pack(dest_dir, deep=False)
        info = inspect_model_pack(dest_dir)
        report["elapsed_s"] = round(time.monotonic() - t0, 2)
        report["format"] = info.format
        report["model_name"] = info.model_name
        report["verified"] = rep.verified
        if not rep.verified:
            report["verify_errors"] = rep.errors
            raise HubError(f"Downloaded HARP-Q pack failed integrity verification: {'; '.join(rep.errors[:3])}")
        if notify_server:
            rescan = notify_server_rescan(server_url=server_url, api_key=server_api_key)
            if rescan is not None:
                report["server_rescan"] = rescan
        return report

    if insp.kind == "safetensors":
        weight_map: dict[str, str] | None = None
        if any(fe.path == "model.safetensors.index.json" for fe in insp.safetensors_meta_files):
            idx_json = fetch_hf_json_file(
                repo_id,
                "model.safetensors.index.json",
                revision=revision,
                token=hf_tok,
                endpoint=endpoint,
            )
            if isinstance(idx_json.get("weight_map"), dict):
                weight_map = idx_json["weight_map"]
        selected_shards, skipped_shards = select_safetensors_shards(
            insp,
            weight_map,
            skip_visual=True,
            skip_ple_shards=(ple_gguf is not None),
        )
        dl_files = [*insp.safetensors_meta_files, *selected_shards]
        total_bytes = sum(fe.size for fe in dl_files)
        skipped_bytes = sum(fe.size for fe in skipped_shards)
        report = {
            "action": "pull_plan" if dry_run else "pull",
            "mode": "safetensors_auto_pack",
            "repo_id": repo_id,
            "revision": revision,
            "meta_files": [fe.path for fe in insp.safetensors_meta_files],
            "selected_shards": [fe.path for fe in selected_shards],
            "skipped_shards": [fe.path for fe in skipped_shards],
            "download_gb": round(total_bytes / 1e9, 3),
            "skipped_gb": round(skipped_bytes / 1e9, 3),
            "ple_gguf": str(ple_gguf) if ple_gguf is not None else None,
            "output_dir": str(dest_dir),
            "keep_source": keep_gguf,
        }
        if dry_run:
            return report

        if pack_callback is None:
            raise HubError("Internal error: pack_callback is required for safetensors auto-pack pull.")

        t0 = time.monotonic()
        stage_dir = dest_dir / ".safetensors_download"
        stage_dir.mkdir(parents=True, exist_ok=True)
        for fe in insp.safetensors_meta_files:
            download_hf_file(
                repo_id,
                fe.path,
                stage_dir / fe.path,
                expected_size=fe.size,
                revision=revision,
                token=hf_tok,
                endpoint=endpoint,
                progress_cb=progress_cb,
            )
        if len(selected_shards) <= 1:
            for fe in selected_shards:
                download_hf_file(
                    repo_id,
                    fe.path,
                    stage_dir / fe.path,
                    expected_size=fe.size,
                    revision=revision,
                    token=hf_tok,
                    endpoint=endpoint,
                    progress_cb=progress_cb,
                )
        else:
            workers = min(4, len(selected_shards))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {
                    pool.submit(
                        download_hf_file,
                        repo_id,
                        fe.path,
                        stage_dir / fe.path,
                        expected_size=fe.size,
                        revision=revision,
                        token=hf_tok,
                        endpoint=endpoint,
                        progress_cb=progress_cb,
                    ): fe.path
                    for fe in selected_shards
                }
                for fut in as_completed(futs):
                    fut.result()

        rc = int(pack_callback(stage_dir, dest_dir))
        if rc != 0:
            raise HubError(f"Automatic BF16 'harpq pack' failed with exit code {rc} for {stage_dir}")

        if not keep_gguf:
            shutil.rmtree(stage_dir, ignore_errors=True)

        rep = verify_model_pack(dest_dir, deep=False)
        info = inspect_model_pack(dest_dir)
        report["elapsed_s"] = round(time.monotonic() - t0, 2)
        report["format"] = info.format
        report["model_name"] = info.model_name
        report["pack_gb"] = round(info.disk_bytes / 1e9, 3)
        report["verified"] = rep.verified
        if not rep.verified:
            report["verify_errors"] = rep.errors
            raise HubError(f"Packed model failed integrity verification: {'; '.join(rep.errors[:3])}")
        if notify_server:
            rescan = notify_server_rescan(server_url=server_url, api_key=server_api_key)
            if rescan is not None:
                report["server_rescan"] = rescan
        return report

    # GGUF auto-download -> auto-pack flow!
    group_key, gguf_files = select_gguf_group(insp, quant=quant, filename=filename)
    total_bytes = sum(fe.size for fe in gguf_files)
    report = {
        "action": "pull_plan" if dry_run else "pull",
        "mode": "gguf_auto_pack",
        "repo_id": repo_id,
        "revision": revision,
        "selected_gguf_group": group_key,
        "gguf_files": [fe.path for fe in gguf_files],
        "download_gb": round(total_bytes / 1e9, 3),
        "output_dir": str(dest_dir),
        "keep_gguf": keep_gguf,
    }
    if dry_run:
        return report

    if pack_callback is None:
        raise HubError("Internal error: pack_callback is required for GGUF auto-pack pull.")

    t0 = time.monotonic()
    stage_dir = dest_dir / ".gguf_download"
    stage_dir.mkdir(parents=True, exist_ok=True)
    local_ggufs: list[Path] = []
    for fe in gguf_files:
        fname = fe.path.rsplit("/", 1)[-1]
        local_ggufs.append(
            download_hf_file(
                repo_id,
                fe.path,
                stage_dir / fname,
                expected_size=fe.size,
                revision=revision,
                token=hf_tok,
                endpoint=endpoint,
                progress_cb=progress_cb,
            )
        )

    entry_gguf = local_ggufs[0]
    rc = int(pack_callback(entry_gguf, dest_dir))
    if rc != 0:
        raise HubError(f"Automatic 'harpq pack' failed with exit code {rc} for {entry_gguf}")

    if not keep_gguf:
        shutil.rmtree(stage_dir, ignore_errors=True)

    rep = verify_model_pack(dest_dir, deep=False)
    info = inspect_model_pack(dest_dir)
    report["elapsed_s"] = round(time.monotonic() - t0, 2)
    report["format"] = info.format
    report["model_name"] = info.model_name
    report["pack_gb"] = round(info.disk_bytes / 1e9, 3)
    report["verified"] = rep.verified
    if not rep.verified:
        report["verify_errors"] = rep.errors
        raise HubError(f"Packed model failed integrity verification: {'; '.join(rep.errors[:3])}")
    if notify_server:
        rescan = notify_server_rescan(server_url=server_url, api_key=server_api_key)
        if rescan is not None:
            report["server_rescan"] = rescan
    return report
