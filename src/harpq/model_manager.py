"""Ollama-style dynamic multi-model registry, on-demand loader, hot-swapper, and keep_alive reaper.

Allows a single HARP-Q API server to advertise every packed model in one or more
model directories (/v1/models, /api/tags) and dynamically load/swap/unload models
in GPU VRAM on demand — draining in-flight requests safely before freeing VRAM.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .model_runtime import ModelPackInfo, inspect_model_pack

_PACK_MARKERS = (
    "manifest.json",
    "trunk_qwen4.bin",
    "trunk_glm5.bin",
    "trunk_gptoss.bin",
    "trunk_moe.bin",
    "trunk_dense.bin",
    "trunk_neurons.bin",
)

_SCAN_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        ".cache",
        "build",
        "dist",
        ".pytest_cache",
        ".mypy_cache",
        "AppData",
        "Application Data",
        "Local Settings",
        "Cookies",
        "NetHood",
        "PrintHood",
        "Recent",
        "SendTo",
        "Start Menu",
        "Templates",
        "My Documents",
    }
)


class ModelNotFoundError(KeyError):
    """Raised when a client requests a model ID that is not registered."""

    def __init__(self, requested: str, available: list[str]) -> None:
        self.requested = requested
        self.available = available
        super().__init__(
            f"Model '{requested}' not found. Available models: {', '.join(available) if available else '(none)'}"
        )


def _utc_iso_now(offset_s: float = 0.0) -> str:
    dt = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=offset_s)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_keep_alive(raw: Any, default_s: float = -1.0) -> float:
    """Parse Ollama-style keep_alive values into seconds (-1 = forever, 0 = immediate unload)."""
    if raw is None:
        return default_s
    if isinstance(raw, bool):
        return default_s if raw else 0.0
    if isinstance(raw, (int, float)):
        v = float(raw)
        return -1.0 if v < 0 else v
    s = str(raw).strip().lower()
    if not s:
        return default_s
    if s in ("-1", "forever", "infinite", "inf", "never"):
        return -1.0
    if s in ("0", "0s", "0m", "0h", "none", "false"):
        return 0.0
    # Composite Go-style durations such as "1h30m", "5m", "120s", "2.5m"
    m = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?", s)
    if m and any(m.groups()):
        hours = float(m.group(1) or 0.0)
        mins = float(m.group(2) or 0.0)
        secs = float(m.group(3) or 0.0)
        return max(0.0, hours * 3600.0 + mins * 60.0 + secs)
    try:
        v = float(s)
        return -1.0 if v < 0 else v
    except ValueError as exc:
        raise ValueError(f"Invalid keep_alive duration: {raw!r} (expected e.g. '5m', '300s', 0, or -1)") from exc


def slugify_model_id(raw_name: str) -> str:
    """Turn a raw GGUF/pack display name into a clean lowercase API/Ollama model ID."""
    s = raw_name.strip().lower()
    s = re.sub(r"[^a-z0-9.:_-]+", "-", s)
    s = re.sub(r"-{2,}", "-", s).strip("-._:")
    return s or "harpq-model"


def _norm_key(name: str) -> str:
    s = name.strip().lower()
    if s.endswith(":latest"):
        s = s[:-7]
    return re.sub(r"[^a-z0-9]+", "", s)


def is_pack_dir(path: Path) -> bool:
    try:
        if not path.is_dir():
            return False
        for marker in _PACK_MARKERS:
            if (path / marker).is_file():
                return True
        return False
    except OSError:
        return False


def detect_dense_dflash2_asset(pack_dir: Path) -> Path | None:
    """Auto-discover a DFlash-2 drafter directory inside `<pack_dir>/dflash2` (config.json + model.safetensors)."""
    for sub in ("dflash2", "dflash", "assistant"):
        cand = pack_dir / sub
        try:
            if cand.is_dir() and (cand / "config.json").is_file() and (cand / "model.safetensors").is_file():
                return cand.resolve()
        except OSError:
            continue
    return None


def detect_qwen4_sibling_assets(pack_dir: Path) -> tuple[Path | None, Path | None]:
    """Auto-discover sibling Qwen4 PLE n-gram GGUF table and DFlash2 drafter directory."""
    ple_path: Path | None = None
    dflash_dir: Path | None = None
    parent = pack_dir.parent
    try:
        if not parent.is_dir():
            return None, None
        for sibling in sorted(parent.iterdir()):
            try:
                low = sibling.name.lower()
                if ple_path is None and sibling.is_file() and low.endswith(".gguf") and ("ngram" in low or "ple" in low):
                    ple_path = sibling.resolve()
                elif dflash_dir is None and sibling.is_dir() and "dflash" in low and (sibling / "config.json").is_file():
                    dflash_dir = sibling.resolve()
            except OSError:
                continue
    except OSError:
        pass
    return ple_path, dflash_dir


def discover_pack_dirs(search_dirs: list[Path], *, max_depth: int = 3) -> list[Path]:
    """Recursively discover HARP-Q pack directories (hardened against Windows junctions/symlinks)."""
    found: list[Path] = []
    seen: set[str] = set()

    def _scan(cur: Path, depth: int) -> None:
        try:
            if cur.is_symlink() or not cur.is_dir():
                return
            resolved = str(cur.resolve()).lower()
        except OSError:
            return
        if resolved in seen:
            return
        if is_pack_dir(cur):
            seen.add(resolved)
            found.append(cur.resolve())
            return
        if depth >= max_depth:
            return
        try:
            entries = sorted(cur.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        for child in entries:
            if child.name in _SCAN_SKIP_DIRS or child.name.startswith("."):
                continue
            try:
                if child.is_symlink() or not child.is_dir():
                    continue
            except OSError:
                continue
            _scan(child, depth + 1)

    for root in search_dirs:
        _scan(root, 0)
    return found


@dataclass
class ModelEntry:
    """Catalog metadata for a single HARP-Q model pack (loaded or unloaded)."""

    model_id: str
    pack_info: ModelPackInfo
    pack_dir: Path
    digest: str
    created_at: int
    modified_iso: str
    aliases: set[str] = field(default_factory=set)
    ple_table: Path | None = None
    dflash2_dir: Path | None = None

    def ollama_name(self) -> str:
        return self.model_id if ":" in self.model_id else f"{self.model_id}:latest"

    def all_match_keys(self) -> set[str]:
        keys: set[str] = set()
        for cand in (
            self.model_id,
            self.ollama_name(),
            self.pack_info.model_name,
            self.pack_dir.name,
            self.pack_dir.parent.name if self.pack_dir.name.lower().endswith("_pack") else "",
            *self.aliases,
        ):
            c = str(cand).strip().lower()
            if c:
                keys.add(c)
                nk = _norm_key(c)
                if nk:
                    keys.add(nk)
        return keys

    def default_max_seq(self, override: int | None = None) -> int:
        if override and override > 0:
            return int(override)
        manifest = self.pack_info.manifest or {}
        for k in ("max_seq", "context_length", "max_position_embeddings"):
            v = manifest.get(k)
            if isinstance(v, (int, float)) and int(v) > 0:
                return int(v)
        return 4096

    def family_name(self) -> str:
        manifest = self.pack_info.manifest or {}
        return str(manifest.get("architecture") or self.pack_info.format.lower())

    def parameter_size_label(self) -> str:
        pack = self.pack_info
        if pack.n_experts > 0 and pack.hidden > 0:
            approx = pack.n_layers * (4 * pack.hidden * pack.hidden + pack.n_experts * 3 * pack.hidden * max(pack.inter, 1))
        else:
            approx = pack.n_layers * (4 * pack.hidden * pack.hidden + 3 * pack.hidden * max(pack.inter, 1))
        if approx >= 1e9:
            return f"{approx / 1e9:.1f}B"
        if approx >= 1e6:
            return f"{approx / 1e6:.0f}M"
        return "unknown"


@dataclass
class _LoadedSlot:
    entry: ModelEntry
    session: Any
    loaded_at: float
    last_used_at: float
    keep_alive_s: float
    active_uses: int = 0

    def expires_iso(self) -> str:
        if self.keep_alive_s < 0:
            return _utc_iso_now(24 * 3600.0)
        rem = max(0.0, self.keep_alive_s - max(0.0, time.monotonic() - self.last_used_at))
        return _utc_iso_now(rem)


class ModelUseLease:
    """Context manager pinning a loaded model session for the lifetime of an HTTP request."""

    def __init__(self, manager: "ModelManager", entry: ModelEntry, session: Any) -> None:
        self._manager = manager
        self.entry = entry
        self.session = session
        self._released = False

    def __enter__(self) -> "ModelUseLease":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._manager._release_use(self.entry.model_id)


def _make_entry(
    pack_info: ModelPackInfo,
    *,
    model_id: str | None = None,
    extra_aliases: set[str] | None = None,
) -> ModelEntry:
    pack_dir = Path(pack_info.pack_dir)
    cid = (model_id or "").strip() or slugify_model_id(pack_info.model_name or pack_dir.name)
    digest_src = f"{cid}:{pack_info.format}:{pack_info.disk_bytes}:{pack_info.n_layers}:{pack_info.hidden}"
    digest = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()
    now_ts = int(time.time())
    try:
        mtime = pack_dir.stat().st_mtime
        mod_iso = datetime.datetime.fromtimestamp(mtime, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    except OSError:
        mod_iso = _utc_iso_now()
    ple_path, dflash_dir = (None, None)
    if pack_info.format == "HQQW4001":
        ple_path, dflash_dir = detect_qwen4_sibling_assets(pack_dir)
    elif pack_info.format == "HQDN0001":
        dflash_dir = detect_dense_dflash2_asset(pack_dir)
    aliases = set(extra_aliases or ())
    if cid.startswith("qwen4-35b-a3b"):
        aliases.update({"qwen4:35b-a3b", "qwen4-35b-a3b", "qwen4"})
    elif cid.startswith("muse-glimmer"):
        aliases.update({"muse-glimmer", "muse-glimmer-1.5", "muse-glimmer-1.5-30b", "muse-glimmer:30b", "muse-glimmer-1.5:30b"})
    return ModelEntry(
        model_id=cid,
        pack_info=pack_info,
        pack_dir=pack_dir,
        digest=digest,
        created_at=now_ts,
        modified_iso=mod_iso,
        aliases=aliases,
        ple_table=ple_path,
        dflash2_dir=dflash_dir,
    )


class ModelManager:
    """Thread-safe Ollama-style multi-model registry, on-demand loader, hot-swapper, and TTL reaper."""

    def __init__(
        self,
        *,
        entries: list[ModelEntry] | None = None,
        models_dirs: list[Path] | None = None,
        loader: Callable[[ModelEntry], Any] | None = None,
        default_model_id: str | None = None,
        max_loaded_models: int = 1,
        default_keep_alive_s: float = -1.0,
        explicit_aliases: dict[str, str] | None = None,
        on_active_changed: Callable[[ModelEntry | None, Any | None], None] | None = None,
        on_model_swap: Callable[..., None] | None = None,
    ) -> None:
        self._cond = threading.Condition(threading.RLock())
        self._models_dirs: list[Path] = [Path(d).expanduser() for d in (models_dirs or [])]
        self._loader = loader
        self._max_loaded_models = max(1, int(max_loaded_models))
        self._default_keep_alive_s = float(default_keep_alive_s)
        self._explicit_aliases: dict[str, str] = {
            k.strip().lower(): v.strip() for k, v in (explicit_aliases or {}).items() if k.strip() and v.strip()
        }
        self._on_active_changed = on_active_changed
        self._on_model_swap = on_model_swap

        self._catalog: dict[str, ModelEntry] = {}
        self._loaded: dict[str, _LoadedSlot] = {}
        self._default_model_id: str | None = default_model_id
        self._last_active_id: str | None = None
        self._switching = False
        self._closed = False
        self._load_count = 0
        self._swap_count = 0

        for ent in entries or []:
            self._register_entry_unlocked(ent)
        if self._models_dirs:
            self._scan_dirs_unlocked()
        if self._default_model_id not in self._catalog and self._catalog:
            self._default_model_id = next(iter(self._catalog))

        self._stop_event = threading.Event()
        self._reaper_thread = threading.Thread(
            target=self._reaper_loop,
            name="harpq-model-reaper",
            daemon=True,
        )
        self._reaper_thread.start()

    @classmethod
    def from_existing_session(
        cls,
        session: Any,
        *,
        served_model_name: str | None = None,
        models_dirs: list[Path] | None = None,
        loader: Callable[[ModelEntry], Any] | None = None,
        max_loaded_models: int = 1,
        default_keep_alive_s: float = -1.0,
        explicit_aliases: dict[str, str] | None = None,
        on_active_changed: Callable[[ModelEntry | None, Any | None], None] | None = None,
        on_model_swap: Callable[..., None] | None = None,
    ) -> "ModelManager":
        pack_info = session.plan.pack_info
        explicit_id = (served_model_name or "").strip() or pack_info.model_name
        entry = _make_entry(pack_info, model_id=explicit_id)
        mgr = cls(
            entries=[entry],
            models_dirs=models_dirs,
            loader=loader,
            default_model_id=entry.model_id,
            max_loaded_models=max_loaded_models,
            default_keep_alive_s=default_keep_alive_s,
            explicit_aliases=explicit_aliases,
            on_active_changed=on_active_changed,
            on_model_swap=on_model_swap,
        )
        now = time.monotonic()
        with mgr._cond:
            mgr._loaded[entry.model_id] = _LoadedSlot(
                entry=entry,
                session=session,
                loaded_at=now,
                last_used_at=now,
                keep_alive_s=mgr._default_keep_alive_s,
            )
            mgr._last_active_id = entry.model_id
        return mgr

    def _register_entry_unlocked(self, entry: ModelEntry) -> None:
        # Deduplicate by resolved pack_dir first so preloaded + scanned pack merge cleanly
        try:
            target_dir = str(entry.pack_dir.resolve()).lower()
        except OSError:
            target_dir = str(entry.pack_dir).lower()
        for existing in self._catalog.values():
            try:
                ex_dir = str(existing.pack_dir.resolve()).lower()
            except OSError:
                ex_dir = str(existing.pack_dir).lower()
            if ex_dir == target_dir:
                existing.aliases.update(entry.aliases)
                return

        cid = entry.model_id
        if cid in self._catalog:
            suffix = 2
            while f"{cid}-{suffix}" in self._catalog:
                suffix += 1
            entry.model_id = f"{cid}-{suffix}"
        self._catalog[entry.model_id] = entry

    def _scan_dirs_unlocked(self) -> list[str]:
        added: list[str] = []
        if not self._models_dirs:
            return added
        for pack_dir in discover_pack_dirs(self._models_dirs, max_depth=3):
            try:
                info = inspect_model_pack(pack_dir)
            except Exception:
                continue
            before = set(self._catalog.keys())
            ent = _make_entry(info)
            self._register_entry_unlocked(ent)
            for new_id in set(self._catalog.keys()) - before:
                added.append(new_id)
        if self._default_model_id not in self._catalog and self._catalog:
            self._default_model_id = next(iter(self._catalog))
        return sorted(added)

    def rescan(self) -> dict[str, Any]:
        with self._cond:
            added = self._scan_dirs_unlocked()
            return {
                "models_dirs": [str(d) for d in self._models_dirs],
                "added": added,
                "available_models": list(self._catalog.keys()),
                "total": len(self._catalog),
            }

    @property
    def max_loaded_models(self) -> int:
        return self._max_loaded_models

    @property
    def default_keep_alive_s(self) -> float:
        return self._default_keep_alive_s

    @property
    def models_dirs(self) -> list[Path]:
        return list(self._models_dirs)

    def list_entries(self) -> list[ModelEntry]:
        with self._cond:
            return list(self._catalog.values())

    def loaded_slots_snapshot(self) -> list[tuple[ModelEntry, Any, str, int]]:
        """Return list of (entry, session, expires_iso, active_uses) for currently loaded models."""
        with self._cond:
            return [
                (slot.entry, slot.session, slot.expires_iso(), slot.active_uses)
                for slot in self._loaded.values()
            ]

    def is_loaded(self, model_id: str) -> bool:
        with self._cond:
            return model_id in self._loaded

    def active_entry_and_session(self) -> tuple[ModelEntry | None, Any | None]:
        with self._cond:
            if self._last_active_id and self._last_active_id in self._loaded:
                sl = self._loaded[self._last_active_id]
                return sl.entry, sl.session
            if self._loaded:
                sl = max(self._loaded.values(), key=lambda s: s.last_used_at)
                return sl.entry, sl.session
            if self._default_model_id and self._default_model_id in self._catalog:
                return self._catalog[self._default_model_id], None
            if self._catalog:
                return next(iter(self._catalog.values())), None
            return None, None

    def resolve_entry(
        self,
        requested: str | None,
        *,
        allow_claude_fallback: bool = False,
    ) -> ModelEntry:
        """Resolve a user/API model string to a catalog ModelEntry."""
        with self._cond:
            if not self._catalog:
                raise ModelNotFoundError(str(requested or ""), [])

            req = (requested or "").strip()
            if not req or req.lower() == "default":
                if self._last_active_id and self._last_active_id in self._loaded:
                    return self._loaded[self._last_active_id].entry
                if self._loaded:
                    return max(self._loaded.values(), key=lambda s: s.last_used_at).entry
                if self._default_model_id and self._default_model_id in self._catalog:
                    return self._catalog[self._default_model_id]
                return next(iter(self._catalog.values()))

            req_low = req.lower()
            # 1. Explicit configured alias override
            mapped = self._explicit_aliases.get(req_low)
            if mapped and mapped in self._catalog:
                return self._catalog[mapped]

            # 2. Exact / alias match (case-insensitive)
            if req in self._catalog:
                return self._catalog[req]
            for ent in self._catalog.values():
                if req_low in ent.all_match_keys():
                    return ent

            # 3. Normalized punctuation-insensitive exact match (e.g. qwen4:35b-a3b -> qwen4-35b-a3b)
            nk = _norm_key(req)
            if nk:
                for ent in self._catalog.values():
                    if nk in ent.all_match_keys():
                        return ent
                # Unique prefix match (e.g. "qwen4:35b-a3b" -> "qwen4-35b-a3b-gsq-rco")
                prefix_hits = [ent for ent in self._catalog.values() if _norm_key(ent.model_id).startswith(nk)]
                if len(prefix_hits) == 1:
                    return prefix_hits[0]

            # 4. Single-model backward compatibility (classic 1-pack serve accepts arbitrary client model ID)
            if len(self._catalog) == 1:
                return next(iter(self._catalog.values()))

            # 5. Claude Code convenience: if client left model="claude-*" and no claude pack exists, use active/default
            if allow_claude_fallback and req_low.startswith("claude-"):
                return self.resolve_entry(None)

            raise ModelNotFoundError(req, list(self._catalog.keys()))

    def acquire_model(
        self,
        requested: str | None = None,
        *,
        keep_alive: Any = None,
        allow_claude_fallback: bool = False,
    ) -> ModelUseLease:
        """Ensure ``requested`` model is loaded in VRAM (hot-swapping if needed) and pin it for a request."""
        entry = self.resolve_entry(requested, allow_claude_fallback=allow_claude_fallback)
        ka_s = parse_keep_alive(keep_alive, default_s=self._default_keep_alive_s)
        evicted_session: Any = None

        with self._cond:
            if self._closed:
                raise RuntimeError("ModelManager is closed")

            while True:
                # Wait while another thread is performing a model load/swap
                while self._switching and not self._closed:
                    self._cond.wait(timeout=0.5)
                if self._closed:
                    raise RuntimeError("ModelManager is closed")

                slot = self._loaded.get(entry.model_id)
                if slot is not None:
                    slot.active_uses += 1
                    slot.last_used_at = time.monotonic()
                    if keep_alive is not None:
                        slot.keep_alive_s = ka_s
                    self._last_active_id = entry.model_id
                    return ModelUseLease(self, entry, slot.session)

                # Need to load entry on demand!
                if self._loader is None:
                    raise RuntimeError(
                        f"Model '{entry.model_id}' is not loaded and no dynamic session loader is configured"
                    )

                self._switching = True
                break

        # Perform eviction (waiting for in-flight uses on victim to finish) + new model load outside lock
        new_session: Any = None
        evicted_entry: ModelEntry | None = None
        evicted_gids: list[int] = []
        evicted_vram: float = 0.0
        try:
            with self._cond:
                while len(self._loaded) >= self._max_loaded_models:
                    # Pick LRU model (preferring one with active_uses == 0)
                    candidates = sorted(self._loaded.values(), key=lambda s: (s.active_uses > 0, s.last_used_at))
                    victim = candidates[0]
                    if victim.active_uses > 0:
                        self._cond.wait(timeout=0.25)
                        continue
                    self._loaded.pop(victim.entry.model_id, None)
                    evicted_session = victim.session
                    evicted_entry = victim.entry
                    try:
                        vtel = victim.session.telemetry()
                        evicted_gids = list(vtel.get("gpu_ids") or [])
                        evicted_vram = float(vtel.get("gpu_vram_used_gb") or 0.0)
                    except Exception:
                        pass
                    self._swap_count += 1
                    break

            if evicted_session is not None:
                try:
                    evicted_session.close()
                except Exception:
                    pass
                if os.name == "nt":
                    # Give Windows WDDM a brief moment to reclaim multi-GPU VRAM pages before next process allocates
                    time.sleep(0.5)
                if evicted_entry is not None and self._on_model_swap is not None:
                    try:
                        self._on_model_swap(
                            "model_ejected",
                            model_id=evicted_entry.model_id,
                            format_id=evicted_entry.pack_info.format,
                            disk_gb=float(getattr(evicted_entry.pack_info, "disk_bytes", 0)) / 1e9,
                            vram_gb=evicted_vram,
                            gpu_ids=evicted_gids,
                            reason="lru_eviction",
                        )
                    except Exception:
                        pass

            if self._on_model_swap is not None:
                try:
                    self._on_model_swap(
                        "model_mount_start",
                        model_id=entry.model_id,
                        format_id=entry.pack_info.format,
                        disk_gb=float(getattr(entry.pack_info, "disk_bytes", 0)) / 1e9,
                        reason="on_demand",
                    )
                except Exception:
                    pass

            new_session = self._loader(entry)
            if hasattr(new_session, "start"):
                new_session.start()

            now = time.monotonic()
            with self._cond:
                slot = _LoadedSlot(
                    entry=entry,
                    session=new_session,
                    loaded_at=now,
                    last_used_at=now,
                    keep_alive_s=ka_s,
                    active_uses=1,
                )
                self._loaded[entry.model_id] = slot
                self._last_active_id = entry.model_id
                self._load_count += 1
                self._switching = False
                self._cond.notify_all()
        except Exception:
            if new_session is not None:
                try:
                    new_session.close()
                except Exception:
                    pass
            with self._cond:
                self._switching = False
                self._cond.notify_all()
            raise

        if self._on_model_swap is not None:
            try:
                ntel = new_session.telemetry() if hasattr(new_session, "telemetry") else {}
                self._on_model_swap(
                    "model_mounted",
                    model_id=entry.model_id,
                    format_id=entry.pack_info.format,
                    disk_gb=float(getattr(entry.pack_info, "disk_bytes", 0)) / 1e9,
                    vram_gb=float(ntel.get("gpu_vram_used_gb") or 0.0),
                    gpu_ids=list(ntel.get("gpu_ids") or []),
                    reason="on_demand",
                )
            except Exception:
                pass

        if self._on_active_changed is not None:
            try:
                self._on_active_changed(entry, new_session)
            except Exception:
                pass

        return ModelUseLease(self, entry, new_session)

    def _release_use(self, model_id: str) -> None:
        to_close: Any = None
        closed_entry: ModelEntry | None = None
        closed_gids: list[int] = []
        closed_vram: float = 0.0
        notify_empty = False
        with self._cond:
            slot = self._loaded.get(model_id)
            if slot is None:
                return
            slot.active_uses = max(0, slot.active_uses - 1)
            slot.last_used_at = time.monotonic()
            if slot.active_uses == 0:
                self._cond.notify_all()
                if slot.keep_alive_s == 0.0 and not self._switching:
                    self._loaded.pop(model_id, None)
                    to_close = slot.session
                    closed_entry = slot.entry
                    try:
                        tel = slot.session.telemetry()
                        closed_gids = list(tel.get("gpu_ids") or [])
                        closed_vram = float(tel.get("gpu_vram_used_gb") or 0.0)
                    except Exception:
                        pass
                    notify_empty = not self._loaded
        if to_close is not None:
            try:
                to_close.close()
            except Exception:
                pass
            if closed_entry is not None and self._on_model_swap is not None:
                try:
                    self._on_model_swap(
                        "model_ejected",
                        model_id=closed_entry.model_id,
                        format_id=closed_entry.pack_info.format,
                        disk_gb=float(getattr(closed_entry.pack_info, "disk_bytes", 0)) / 1e9,
                        vram_gb=closed_vram,
                        gpu_ids=closed_gids,
                        reason="keep_alive_zero",
                    )
                except Exception:
                    pass
            if notify_empty and self._on_active_changed is not None:
                try:
                    self._on_active_changed(None, None)
                except Exception:
                    pass

    def load_model(self, requested: str | None = None, *, keep_alive: Any = None) -> tuple[ModelEntry, Any]:
        """Explicitly load (or swap to) a model and keep it warm."""
        with self.acquire_model(requested, keep_alive=keep_alive) as lease:
            return lease.entry, lease.session

    def unload_model(self, requested: str | None = None) -> list[str]:
        """Unload a specific model (or all loaded models if requested is None/empty) and free VRAM."""
        sessions_to_close: list[tuple[ModelEntry, Any, list[int], float]] = []
        with self._cond:
            while self._switching and not self._closed:
                self._cond.wait(timeout=0.5)
            self._switching = True

        try:
            with self._cond:
                if requested:
                    ent = self.resolve_entry(requested)
                    target_ids = [ent.model_id] if ent.model_id in self._loaded else []
                else:
                    target_ids = list(self._loaded.keys())

                for mid in target_ids:
                    while mid in self._loaded and self._loaded[mid].active_uses > 0:
                        self._cond.wait(timeout=0.25)
                    sl = self._loaded.pop(mid, None)
                    if sl is not None:
                        gids: list[int] = []
                        vram = 0.0
                        try:
                            tel = sl.session.telemetry()
                            gids = list(tel.get("gpu_ids") or [])
                            vram = float(tel.get("gpu_vram_used_gb") or 0.0)
                        except Exception:
                            pass
                        sessions_to_close.append((sl.entry, sl.session, gids, vram))
        finally:
            with self._cond:
                self._switching = False
                self._cond.notify_all()

        unloaded_ids: list[str] = []
        for ent, sess, gids, vram in sessions_to_close:
            unloaded_ids.append(ent.model_id)
            try:
                sess.close()
            except Exception:
                pass
            if self._on_model_swap is not None:
                try:
                    self._on_model_swap(
                        "model_ejected",
                        model_id=ent.model_id,
                        format_id=ent.pack_info.format,
                        disk_gb=float(getattr(ent.pack_info, "disk_bytes", 0)) / 1e9,
                        vram_gb=vram,
                        gpu_ids=gids,
                        reason="manual_unload",
                    )
                except Exception:
                    pass

        if unloaded_ids and self._on_active_changed is not None:
            ent_now, sess_now = self.active_entry_and_session()
            try:
                self._on_active_changed(ent_now, sess_now)
            except Exception:
                pass
        return unloaded_ids

    def _reaper_loop(self) -> None:
        while not self._stop_event.wait(timeout=1.0):
            expired_sessions: list[tuple[ModelEntry, Any, list[int], float]] = []
            now = time.monotonic()
            with self._cond:
                if self._switching:
                    continue
                for mid in list(self._loaded.keys()):
                    sl = self._loaded[mid]
                    if sl.keep_alive_s >= 0.0 and sl.active_uses == 0:
                        if (now - sl.last_used_at) >= sl.keep_alive_s:
                            self._loaded.pop(mid, None)
                            gids: list[int] = []
                            vram = 0.0
                            try:
                                tel = sl.session.telemetry()
                                gids = list(tel.get("gpu_ids") or [])
                                vram = float(tel.get("gpu_vram_used_gb") or 0.0)
                            except Exception:
                                pass
                            expired_sessions.append((sl.entry, sl.session, gids, vram))
            for ent, sess, gids, vram in expired_sessions:
                try:
                    sess.close()
                except Exception:
                    pass
                if self._on_model_swap is not None:
                    try:
                        self._on_model_swap(
                            "model_ejected",
                            model_id=ent.model_id,
                            format_id=ent.pack_info.format,
                            disk_gb=float(getattr(ent.pack_info, "disk_bytes", 0)) / 1e9,
                            vram_gb=vram,
                            gpu_ids=gids,
                            reason="ttl_expired",
                        )
                    except Exception:
                        pass
            if expired_sessions and self._on_active_changed is not None:
                ent_now, sess_now = self.active_entry_and_session()
                try:
                    self._on_active_changed(ent_now, sess_now)
                except Exception:
                    pass

    def summary(self) -> dict[str, Any]:
        with self._cond:
            loaded_info: list[dict[str, Any]] = []
            for mid, sl in self._loaded.items():
                tel = sl.session.telemetry()
                loaded_info.append(
                    {
                        "id": mid,
                        "format": sl.entry.pack_info.format,
                        "engine_mode": tel.get("engine_mode", ""),
                        "gpu_ids": tel.get("gpu_ids", []),
                        "gpu_count": tel.get("gpu_count", 1),
                        "multi_gpu_strategy": tel.get("multi_gpu_strategy", "single"),
                        "gpu_vram_used_gb": tel.get("gpu_vram_used_gb", 0.0),
                        "host_peak_rss_gb": tel.get("host_peak_rss_gb", 0.0),
                        "active_uses": sl.active_uses,
                        "keep_alive_s": sl.keep_alive_s,
                        "expires_at": sl.expires_iso(),
                    }
                )
            return {
                "available_count": len(self._catalog),
                "loaded_count": len(self._loaded),
                "max_loaded_models": self._max_loaded_models,
                "default_keep_alive_s": self._default_keep_alive_s,
                "load_count": self._load_count,
                "swap_count": self._swap_count,
                "models_dirs": [str(d) for d in self._models_dirs],
                "loaded": loaded_info,
                "available": [
                    {
                        "id": ent.model_id,
                        "ollama_name": ent.ollama_name(),
                        "model_name": ent.pack_info.model_name,
                        "format": ent.pack_info.format,
                        "disk_gb": round(float(getattr(ent.pack_info, "disk_bytes", 0)) / 1e9, 3),
                        "min_vram_gb": round(float(getattr(ent.pack_info, "min_vram_gb", 0.0)), 2),
                        "recommended_vram_gb": round(float(getattr(ent.pack_info, "recommended_vram_gb", 0.0)), 2),
                        "pack_dir": str(ent.pack_dir),
                        "loaded": ent.model_id in self._loaded,
                    }
                    for ent in self._catalog.values()
                ],
            }

    def close(self) -> None:
        self._stop_event.set()
        sessions: list[Any] = []
        with self._cond:
            self._closed = True
            for sl in self._loaded.values():
                sessions.append(sl.session)
            self._loaded.clear()
            self._cond.notify_all()
        for sess in sessions:
            try:
                sess.close()
            except Exception:
                pass
