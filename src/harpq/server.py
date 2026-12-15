"""Zero-dependency OpenAI/vLLM + Anthropic + Ollama-compatible HTTP server for HARP-Q streaming packs.

Uses Python's stdlib ``ThreadingHTTPServer`` (zero FastAPI/uvicorn dependency bloat,
minimal Host RSS) so the exact same warm GPU engine works as a drop-in backend for
OpenAI SDK, vLLM clients, Anthropic / Claude Code, Ollama clients, Open WebUI,
LangChain, Continue.dev, and Cline.

Supports:
  - Universal native tool calling across ALL HARP-Q model families (Qwen4, Qwen3/2.5,
    GLM-5.3, gpt-oss Harmony, Llama 3.x, DeepSeek-R1, Mistral) on Anthropic /v1/messages,
    OpenAI /v1/chat/completions, and Ollama /api/chat.
  - Ollama-style dynamic multi-model registry, on-demand loading, safe in-flight draining
    hot-swaps, and keep_alive idle TTL unloading (--models-dir).

Exposed endpoints:
  OpenAI / vLLM compatible:
    - ``GET/HEAD /health``
    - ``GET      /version``
    - ``GET      /metrics``               (Prometheus exposition text)
    - ``GET      /v1/models``             (All registered models, loaded + on-disk)
    - ``GET      /v1/models/{model_id}``
    - ``GET      /v1/harpq/telemetry``
    - ``GET/POST /v1/harpq/config``       (Live multi-user concurrency calibration)
    - ``GET      /v1/harpq/models``       (Catalog + loaded VRAM status)
    - ``POST     /v1/harpq/models/load``  (On-demand load / hot-swap)
    - ``POST     /v1/harpq/models/unload`` (Unload & free VRAM)
    - ``POST     /v1/harpq/models/rescan`` (Rescan --models-dir without restart)
    - ``POST     /v1/chat/completions``   (JSON & ``stream: true`` SSE + full tool_calls)
    - ``POST     /v1/completions``        (JSON & ``stream: true`` SSE)
    - ``POST     /v1/async/chat/completions`` (``202 Accepted`` non-blocking job)
    - ``POST     /v1/async/completions``      (``202 Accepted`` non-blocking job)
    - ``GET      /v1/async/jobs``
    - ``GET      /v1/async/jobs/{job_id}``
    - ``GET      /v1/async/jobs/{job_id}/stream``
    - ``DELETE   /v1/async/jobs/{job_id}``
    - ``POST     /tokenize``
    - ``POST     /detokenize``

  Anthropic Messages API compatible (Claude Code / Anthropic SDK):
    - ``POST     /v1/messages``           (JSON & SSE: thinking + text + tool_use; ?beta=true)
    - ``POST     /v1/messages/count_tokens``

  Ollama compatible:
    - ``GET/HEAD /``                      ("Ollama is running")
    - ``GET      /api/version``
    - ``GET      /api/tags``              (All registered models on disk)
    - ``GET      /api/ps``                (Currently VRAM-loaded models & expires_at)
    - ``POST     /api/show``              (Inspect any registered model)
    - ``POST     /api/generate``          (NDJSON/JSON + keep_alive load/unload)
    - ``POST     /api/chat``              (NDJSON/JSON + tool_calls + keep_alive)
"""

from __future__ import annotations

import datetime
import json
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .engine_session import GenerationResult, MultiGpuReplicaSession, NativeEngineSession, SpeculativeEngineSession
from .gguf_tokenizer import TOKENIZER_FILENAME, GgufTokenizer
from .model_manager import ModelEntry, ModelManager, ModelNotFoundError, ModelUseLease, parse_keep_alive
from .scheduler import (
    AsyncJobManager,
    AsyncJobRecord,
    ExecutionLease,
    RequestScheduler,
    SchedulerConfig,
    SchedulerError,
)
from .tool_calling import (
    ToolCallStreamParser,
    blocks_to_ollama_message,
    blocks_to_openai_message,
    build_tool_aware_prompt,
    parse_output_to_structured,
)

_SERVER_VERSION = "0.1.0"


def _utc_iso_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _normalize_stop_strings(raw_stop: Any) -> list[str]:
    if raw_stop is None:
        return []
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else []
    if isinstance(raw_stop, list):
        return [str(s) for s in raw_stop if isinstance(s, str) and s]
    return []


def _extract_message_text(content: Any) -> str:
    """Normalize OpenAI/Ollama message content (plain string or list of content parts)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "".join(parts)
    return str(content)


def _normalize_messages(raw_messages: Any) -> list[dict[str, str]]:
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("'messages' must be a non-empty list of {role, content} objects")
    out: list[dict[str, str]] = []
    for msg in raw_messages:
        if not isinstance(msg, dict):
            raise ValueError("Each item in 'messages' must be an object")
        role = str(msg.get("role", "user")).strip() or "user"
        out.append({"role": role, "content": _extract_message_text(msg.get("content"))})
    return out


def _has_tool_messages(raw_messages: Any) -> bool:
    if not isinstance(raw_messages, list):
        return False
    for msg in raw_messages:
        if not isinstance(msg, dict):
            continue
        if str(msg.get("role", "")).strip().lower() == "tool":
            return True
        if msg.get("tool_calls"):
            return True
        content = msg.get("content")
        if isinstance(content, list):
            for blk in content:
                if isinstance(blk, dict) and str(blk.get("type", "")).lower() in ("tool_use", "tool_result"):
                    return True
    return False


def _resolve_max_tokens(body: dict[str, Any], default: int) -> int:
    for key in ("max_completion_tokens", "max_tokens"):
        val = body.get(key)
        if val is not None:
            out = int(val)
            if out < 0:
                raise ValueError(f"'{key}' must be >= 0")
            return out
    options = body.get("options")
    if isinstance(options, dict) and options.get("num_predict") is not None:
        num_pred = int(options["num_predict"])
        return default if num_pred < 0 else num_pred
    return default


def _map_anthropic_stop_reason(finish_reason: str, *, has_tool_use: bool = False) -> str:
    if has_tool_use:
        return "tool_use"
    if finish_reason == "length":
        return "max_tokens"
    if finish_reason == "stop_sequence":
        return "stop_sequence"
    return "end_turn"


def _parse_priority(body: dict[str, Any]) -> int:
    raw = body.get("priority")
    if raw is None:
        return 0
    if isinstance(raw, bool):
        raise ValueError("'priority' must be an integer, not bool")
    val = int(raw)
    return max(-100, min(100, val))


def _format_param_size(pack_info: Any) -> str:
    n_layers = int(getattr(pack_info, "n_layers", 0))
    hidden = int(getattr(pack_info, "hidden", 0))
    inter = int(getattr(pack_info, "inter", 0))
    n_experts = int(getattr(pack_info, "n_experts", 0))
    vocab = int(getattr(pack_info, "vocab", 0))
    if not n_layers or not hidden:
        return "unknown"
    ffn_mult = max(1, n_experts)
    est = (2 * vocab * hidden) + n_layers * (4 * hidden * hidden + 3 * hidden * inter * ffn_mult)
    if est >= 1_000_000_000:
        return f"{est / 1e9:.1f}B"
    if est >= 1_000_000:
        return f"{est / 1e6:.0f}M"
    return str(est)


def _ollama_timing_fields(res: GenerationResult, wall_ns: int) -> dict[str, Any]:
    prompt_ns = max(1, int(res.ttft_ms * 1_000_000))
    if res.completion_tokens > 0 and res.steady_tok_s > 0:
        eval_ns = max(1, int((res.completion_tokens / res.steady_tok_s) * 1_000_000_000))
    else:
        eval_ns = max(1, wall_ns - prompt_ns)
    total_ns = max(wall_ns, prompt_ns + eval_ns)
    return {
        "total_duration": total_ns,
        "load_duration": 0,
        "prompt_eval_count": res.prompt_tokens,
        "prompt_eval_duration": prompt_ns,
        "eval_count": res.completion_tokens,
        "eval_duration": eval_ns,
    }


def _session_hw_concurrency(session: Any) -> int:
    if session is None:
        return 1
    tel = session.telemetry()
    if tel.get("multi_gpu_strategy") == "replica":
        return max(1, int(tel.get("active_replicas", tel.get("gpu_count", 1))))
    return 1


class HarpqHttpServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        session: NativeEngineSession | SpeculativeEngineSession | MultiGpuReplicaSession | None = None,
        *,
        model_manager: ModelManager | None = None,
        served_model_name: str | None = None,
        api_key: str | None = None,
        scheduler_config: SchedulerConfig | None = None,
        default_max_tokens: int | None = None,
        auto_match_concurrency: bool = False,
    ) -> None:
        if model_manager is None and session is None:
            raise ValueError("Provide either 'session' or 'model_manager'")

        self.api_key = (api_key or "").strip() or None
        self._explicit_default_max_tokens = (
            int(default_max_tokens) if default_max_tokens and default_max_tokens > 0 else None
        )
        self._auto_match_concurrency = bool(auto_match_concurrency)
        self._owns_manager = model_manager is None
        self.created_at = int(time.time())
        self.created_iso = _utc_iso_now()

        if model_manager is not None:
            self.model_manager = model_manager
        else:
            assert session is not None
            self.model_manager = ModelManager.from_existing_session(
                session,
                served_model_name=served_model_name,
            )

        _ent, active_sess = self.model_manager.active_entry_and_session()
        hw_concurrent = _session_hw_concurrency(active_sess)
        cfg = scheduler_config if scheduler_config is not None else SchedulerConfig(max_concurrent=hw_concurrent)
        self.scheduler = RequestScheduler(cfg, max_hw_concurrent=max(hw_concurrent, cfg.max_concurrent))
        self.async_jobs = AsyncJobManager(self.scheduler)

        # Keep scheduler hardware concurrency in sync when ModelManager hot-swaps models
        prev_cb = self.model_manager._on_active_changed

        def _on_swap(entry: ModelEntry | None, new_sess: Any | None) -> None:
            if new_sess is not None:
                self.scheduler.set_hw_concurrency(
                    _session_hw_concurrency(new_sess),
                    auto_match=self._auto_match_concurrency,
                )
            if prev_cb is not None:
                prev_cb(entry, new_sess)

        self.model_manager._on_active_changed = _on_swap
        super().__init__(server_address, _HarpqRequestHandler)

    def server_close(self) -> None:
        try:
            self.model_manager._stop_event.set()
            if not self._owns_manager:
                # Caller owns ModelManager lifecycle; stop background reaper cleanly
                pass
        finally:
            super().server_close()

    @property
    def session(self) -> Any:
        _ent, sess = self.model_manager.active_entry_and_session()
        return sess

    @property
    def model_id(self) -> str:
        ent, _sess = self.model_manager.active_entry_and_session()
        return ent.model_id if ent is not None else "none"

    @property
    def model_digest(self) -> str:
        ent, _sess = self.model_manager.active_entry_and_session()
        return ent.digest if ent is not None else ""

    def default_max_tokens(self, session: Any = None, entry: ModelEntry | None = None) -> int:
        """Default generation budget when client omits max_tokens or sends Ollama num_predict=-1."""
        sess = session if session is not None else self.session
        if sess is not None:
            max_seq = max(1, int(getattr(sess.plan, "max_seq", 4096) or 4096))
        elif entry is not None:
            max_seq = entry.default_max_seq()
        else:
            max_seq = 4096
        cap = int(self.scheduler.config.max_tokens_cap)
        if self._explicit_default_max_tokens is not None:
            base = min(self._explicit_default_max_tokens, max_seq)
        elif cap > 0:
            base = min(cap, max_seq)
        else:
            base = min(524288, max_seq)
        return self.scheduler.clamp_max_tokens(max(1, base))

    def ollama_model_name(self, entry: ModelEntry | None = None) -> str:
        if entry is not None:
            return entry.ollama_name()
        ent, _ = self.model_manager.active_entry_and_session()
        if ent is not None:
            return ent.ollama_name()
        return "none:latest"

    def ollama_model_details(self, entry: ModelEntry | None = None, session: Any = None) -> dict[str, Any]:
        ent = entry
        sess = session
        if ent is None:
            ent, cur_sess = self.model_manager.active_entry_and_session()
            if sess is None:
                sess = cur_sess
        assert ent is not None
        pack = ent.pack_info
        if sess is not None:
            family = (
                getattr(sess.tokenizer, "architecture", None)
                or pack.manifest.get("architecture")
                or pack.format.lower()
            )
            q_level = f"{pack.format}:{sess.plan.engine_mode}"
        else:
            family = ent.family_name()
            q_level = pack.format
        return {
            "parent_model": "",
            "format": "harpq",
            "family": str(family),
            "families": [str(family)],
            "parameter_size": _format_param_size(pack),
            "quantization_level": q_level,
        }

    def openai_model_object(self, entry: ModelEntry | None = None) -> dict[str, Any]:
        ent = entry
        if ent is None:
            ent, _ = self.model_manager.active_entry_and_session()
        assert ent is not None

        loaded_sess = None
        for slot_ent, slot_sess, _exp, _uses in self.model_manager.loaded_slots_snapshot():
            if slot_ent.model_id == ent.model_id:
                loaded_sess = slot_sess
                break

        if loaded_sess is not None:
            tel = loaded_sess.telemetry()
            max_seq = int(tel["max_seq"])
            max_out = self.default_max_tokens(loaded_sess, ent)
            return {
                "id": ent.model_id,
                "object": "model",
                "type": "model",
                "display_name": ent.model_id,
                "created": ent.created_at,
                "owned_by": "harpq",
                "max_model_len": max_seq,
                "max_input_tokens": max_seq,
                "max_tokens": max_out,
                "harpq": {
                    "loaded": True,
                    "format": tel["format"],
                    "engine_mode": tel["engine_mode"],
                    "vram_budget_gb": tel["vram_budget_gb"],
                    "max_seq": max_seq,
                    "max_tokens": max_out,
                    "gpu_ids": tel.get("gpu_ids", []),
                    "gpu_count": tel.get("gpu_count", 1),
                    "multi_gpu_strategy": tel.get("multi_gpu_strategy", "single"),
                    "gpu_vram_used_gb": tel["gpu_vram_used_gb"],
                    "host_peak_rss_gb": tel["host_peak_rss_gb"],
                    "disk_gb": round(ent.pack_info.disk_bytes / 1e9, 3),
                },
            }

        max_seq_u = ent.default_max_seq()
        max_out_u = self.default_max_tokens(None, ent)
        return {
            "id": ent.model_id,
            "object": "model",
            "type": "model",
            "display_name": ent.model_id,
            "created": ent.created_at,
            "owned_by": "harpq",
            "max_model_len": max_seq_u,
            "max_input_tokens": max_seq_u,
            "max_tokens": max_out_u,
            "harpq": {
                "loaded": False,
                "format": ent.pack_info.format,
                "engine_mode": "unloaded",
                "min_vram_gb": round(float(getattr(ent.pack_info, "min_vram_gb", 0.0)), 2),
                "recommended_vram_gb": round(float(getattr(ent.pack_info, "recommended_vram_gb", 0.0)), 2),
                "disk_gb": round(float(getattr(ent.pack_info, "disk_bytes", 0)) / 1e9, 3),
                "pack_dir": str(ent.pack_dir),
            },
        }


class _HarpqRequestHandler(BaseHTTPRequestHandler):
    server: HarpqHttpServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send_cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type, Authorization, X-API-Key, X-Client-ID, anthropic-version, anthropic-beta",
        )
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, HEAD, OPTIONS")

    def _client_id(self) -> str:
        for hdr in ("X-Client-ID", "CF-Connecting-IP", "X-Real-IP"):
            val = self.headers.get(hdr, "").strip()
            if val:
                return val
        xff = self.headers.get("X-Forwarded-For", "").strip()
        if xff:
            first = xff.split(",", 1)[0].strip()
            if first:
                return first
        if self.client_address and self.client_address[0]:
            return str(self.client_address[0])
        return "anonymous"

    @staticmethod
    def _estimate_cost(prompt_text: str, max_tokens: int) -> int:
        return max(1, (len(prompt_text) // 4) + max(0, int(max_tokens)))

    def _scheduler_headers(self, lease: ExecutionLease) -> dict[str, str]:
        st = self.server.scheduler.telemetry()
        return {
            "X-HARPQ-Queue-Wait-Ms": f"{lease.queue_wait_ms:.2f}",
            "X-HARPQ-Queue-Policy": str(st["queue_policy"]),
            "X-HARPQ-In-Flight": f"{st['in_flight']}/{st['max_concurrent']}",
        }

    def _send_scheduler_error(
        self,
        exc: SchedulerError,
        *,
        ollama: bool = False,
        anthropic: bool = False,
    ) -> None:
        headers = {"Retry-After": str(exc.retry_after_s)}
        if ollama:
            self._send_json(exc.http_status, {"error": str(exc)}, extra_headers=headers)
        elif anthropic:
            a_type = "rate_limit_error" if exc.http_status == 429 else "overloaded_error"
            self._send_json(
                exc.http_status,
                {"type": "error", "error": {"type": a_type, "message": str(exc)}},
                extra_headers=headers,
            )
        else:
            self._send_json(
                exc.http_status,
                {"error": {"message": str(exc), "type": exc.error_type}},
                extra_headers=headers,
            )

    def _acquire_model_lease(
        self,
        body: dict[str, Any],
        *,
        allow_claude_fallback: bool = False,
        ollama: bool = False,
        anthropic: bool = False,
    ) -> ModelUseLease | None:
        req_model = body.get("model")
        model_str = str(req_model).strip() if req_model is not None else None
        keep_alive = body.get("keep_alive")
        try:
            return self.server.model_manager.acquire_model(
                model_str,
                keep_alive=keep_alive,
                allow_claude_fallback=allow_claude_fallback,
            )
        except ModelNotFoundError as exc:
            if ollama:
                self._send_ollama_error(404, str(exc))
            elif anthropic:
                self._send_anthropic_error(404, str(exc), "not_found_error")
            else:
                self._send_error_json(404, str(exc), "not_found_error")
            return None
        except ValueError as exc:
            if ollama:
                self._send_ollama_error(400, str(exc))
            elif anthropic:
                self._send_anthropic_error(400, str(exc), "invalid_request_error")
            else:
                self._send_error_json(400, str(exc), "invalid_request_error")
            return None
        except Exception as exc:
            if ollama:
                self._send_ollama_error(500, f"Failed to load model: {exc}")
            elif anthropic:
                self._send_anthropic_error(500, f"Failed to load model: {exc}", "api_error")
            else:
                self._send_error_json(500, f"Failed to load model: {exc}", "engine_error")
            return None

    def _check_auth(self) -> bool:
        expected = self.server.api_key
        if not expected:
            return True
        auth = self.headers.get("Authorization", "").strip()
        if auth.lower().startswith("bearer ") and auth[7:].strip() == expected:
            return True
        if self.headers.get("X-API-Key", "").strip() == expected:
            return True
        self._send_error_json(401, "Invalid or missing API key", "authentication_error")
        return False

    def _send_text(self, status: int, text: str, content_type: str = "text/plain; charset=utf-8") -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self._send_cors()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(status)
        self._send_cors()
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str, err_type: str = "invalid_request_error") -> None:
        self._send_json(status, {"error": {"message": message, "type": err_type}})

    def _send_ollama_error(self, status: int, message: str) -> None:
        self._send_json(status, {"error": message})

    def _send_anthropic_error(
        self,
        status: int,
        message: str,
        err_type: str = "invalid_request_error",
    ) -> None:
        self._send_json(status, {"type": "error", "error": {"type": err_type, "message": message}})

    def _read_json_body(self, *, allow_empty: bool = False) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            if allow_empty:
                return {}
            raise ValueError("Missing Content-Length header")
        length = int(raw_len)
        if length == 0 and allow_empty:
            return {}
        if length <= 0 or length > 16 * 1024 * 1024:
            raise ValueError(f"Invalid Content-Length: {length}")
        raw = self.rfile.read(length)
        if not raw.strip() and allow_empty:
            return {}
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors()
        self.end_headers()

    def do_HEAD(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/health", "/version", "/api/version"):
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(404)
        self._send_cors()
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]

        # Open liveness & version probes (never gated by API key)
        if path == "/":
            self._send_text(200, "Ollama is running")
            return
        if path == "/health":
            ent, sess = self.server.model_manager.active_entry_and_session()
            sched = self.server.scheduler.telemetry()
            loaded_snaps = self.server.model_manager.loaded_slots_snapshot()
            all_entries = self.server.model_manager.list_entries()
            if sess is not None:
                tel = sess.telemetry()
                status_str = "ok" if tel["ready"] else "starting"
                fmt_str = tel["format"]
                mode_str = tel["engine_mode"]
                gpu_ids = tel.get("gpu_ids", [])
                gpu_count = tel.get("gpu_count", 1)
                strat = tel.get("multi_gpu_strategy", "single")
                vram_gb = tel["gpu_vram_used_gb"]
                ram_gb = tel["host_peak_rss_gb"]
            else:
                status_str = "ok"
                fmt_str = ent.pack_info.format if ent is not None else ""
                mode_str = "idle (on-demand)"
                gpu_ids = []
                gpu_count = 0
                strat = "idle"
                vram_gb = 0.0
                ram_gb = 0.0
            self._send_json(
                200,
                {
                    "status": status_str,
                    "model": ent.model_id if ent is not None else "none",
                    "format": fmt_str,
                    "engine_mode": mode_str,
                    "gpu_ids": gpu_ids,
                    "gpu_count": gpu_count,
                    "multi_gpu_strategy": strat,
                    "gpu_vram_used_gb": vram_gb,
                    "host_peak_rss_gb": ram_gb,
                    "loaded_models": [sl_e.model_id for sl_e, _, _, _ in loaded_snaps],
                    "available_models": len(all_entries),
                    "scheduler": {
                        "max_concurrent": sched["max_concurrent"],
                        "in_flight": sched["in_flight"],
                        "queued": sched["queued"],
                        "max_queue_size": sched["max_queue_size"],
                        "queue_policy": sched["queue_policy"],
                        "queue_timeout_s": sched["queue_timeout_s"],
                        "max_per_client": sched["max_per_client"],
                        "max_tokens_cap": sched["max_tokens_cap"],
                    },
                    "async_jobs": self.server.async_jobs.summary(),
                },
            )
            return
        if path == "/version":
            self._send_json(200, {"version": _SERVER_VERSION, "backend": "harpq"})
            return
        if path == "/api/version":
            self._send_json(200, {"version": f"{_SERVER_VERSION}-harpq"})
            return

        if not self._check_auth():
            return

        if path == "/metrics":
            self._handle_prometheus_metrics()
            return
        if path == "/v1/models":
            data = [self.server.openai_model_object(e) for e in self.server.model_manager.list_entries()]
            self._send_json(200, {"object": "list", "data": data})
            return
        if path.startswith("/v1/models/"):
            req_id = urllib.parse.unquote(path[len("/v1/models/") :]).strip("/")
            # In /v1/models/{id}, require an actual registered match (unless req_id == "default")
            if req_id.lower() == "default":
                ent, _ = self.server.model_manager.active_entry_and_session()
                if ent is not None:
                    self._send_json(200, self.server.openai_model_object(ent))
                else:
                    self._send_error_json(404, "No models registered", "not_found_error")
                return
            matched: ModelEntry | None = None
            req_low = req_id.lower()
            for cand in self.server.model_manager.list_entries():
                if req_low in cand.all_match_keys():
                    matched = cand
                    break
            if matched is not None:
                self._send_json(200, self.server.openai_model_object(matched))
            else:
                self._send_error_json(404, f"Model '{req_id}' not found", "not_found_error")
            return
        if path == "/v1/harpq/models":
            self._send_json(200, self.server.model_manager.summary())
            return
        if path == "/v1/harpq/telemetry":
            ent, sess = self.server.model_manager.active_entry_and_session()
            if sess is not None:
                tel = dict(sess.telemetry())
            else:
                tel = {
                    "ready": False,
                    "model_name": ent.model_id if ent is not None else "none",
                    "format": ent.pack_info.format if ent is not None else "",
                    "engine_mode": "idle (on-demand)",
                    "gpu_ids": [],
                    "gpu_count": 0,
                    "multi_gpu_strategy": "idle",
                    "gpu_vram_used_gb": 0.0,
                    "host_peak_rss_gb": 0.0,
                    "combined_vram_plus_ram_gb": 0.0,
                    "total_requests": 0,
                    "total_prompt_tokens": 0,
                    "total_completion_tokens": 0,
                }
            tel["models"] = self.server.model_manager.summary()
            tel["scheduler"] = self.server.scheduler.telemetry()
            tel["async_jobs"] = self.server.async_jobs.summary()
            self._send_json(200, tel)
            return
        if path == "/v1/harpq/config":
            self._send_json(200, self.server.scheduler.config.to_dict())
            return
        if path == "/v1/async/jobs":
            qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            try:
                limit = int(qs.get("limit", ["50"])[0])
            except ValueError:
                limit = 50
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": self.server.async_jobs.list_jobs(limit=limit),
                    "summary": self.server.async_jobs.summary(),
                },
            )
            return
        if path.startswith("/v1/async/jobs/"):
            rel = path[len("/v1/async/jobs/") :].strip("/")
            if rel.endswith("/stream"):
                job_id = urllib.parse.unquote(rel[: -len("/stream")]).strip("/")
                self._handle_async_job_stream(job_id)
                return
            job_id = urllib.parse.unquote(rel)
            snap = self.server.async_jobs.get_snapshot(job_id)
            if snap is None:
                self._send_error_json(404, f"Async job '{job_id}' not found", "not_found_error")
            else:
                self._send_json(200, snap)
            return
        if path == "/api/tags":
            self._handle_ollama_tags()
            return
        if path == "/api/ps":
            self._handle_ollama_ps()
            return

        self._send_error_json(404, f"Unknown endpoint: {path}", "not_found_error")

    def do_DELETE(self) -> None:
        path = self.path.split("?", 1)[0]
        if not self._check_auth():
            return
        if path.startswith("/v1/async/jobs/"):
            job_id = urllib.parse.unquote(path[len("/v1/async/jobs/") :]).strip("/")
            snap = self.server.async_jobs.cancel(job_id)
            if snap is None:
                self._send_error_json(404, f"Async job '{job_id}' not found", "not_found_error")
            else:
                self._send_json(200, snap)
            return
        self._send_error_json(404, f"Unknown endpoint: {path}", "not_found_error")

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if not self._check_auth():
            return

        allow_empty = path in ("/api/show", "/v1/harpq/models/unload", "/v1/harpq/models/rescan")
        try:
            body = self._read_json_body(allow_empty=allow_empty)
        except (ValueError, json.JSONDecodeError) as exc:
            if path.startswith("/api/"):
                self._send_ollama_error(400, f"Invalid JSON request body: {exc}")
            elif path.startswith("/v1/messages"):
                self._send_anthropic_error(400, f"Invalid JSON request body: {exc}")
            else:
                self._send_error_json(400, f"Invalid JSON request body: {exc}")
            return

        # Dynamic model lifecycle endpoints
        if path == "/v1/harpq/models/load":
            self._handle_model_load(body)
            return
        if path == "/v1/harpq/models/unload":
            self._handle_model_unload(body)
            return
        if path == "/v1/harpq/models/rescan":
            self._send_json(200, self.server.model_manager.rescan())
            return

        # OpenAI / vLLM endpoints
        if path == "/v1/completions":
            self._handle_completions(body)
            return
        if path == "/v1/chat/completions":
            self._handle_chat_completions(body)
            return
        if path == "/v1/messages":
            self._handle_anthropic_messages(body)
            return
        if path == "/v1/messages/count_tokens":
            self._handle_anthropic_count_tokens(body)
            return
        if path == "/v1/async/chat/completions":
            self._handle_async_chat_completions(body)
            return
        if path == "/v1/async/completions":
            self._handle_async_completions(body)
            return
        if path == "/v1/harpq/config":
            self._handle_update_config(body)
            return
        if path == "/tokenize":
            self._handle_vllm_tokenize(body)
            return
        if path == "/detokenize":
            self._handle_vllm_detokenize(body)
            return

        # Ollama endpoints
        if path == "/api/generate":
            self._handle_ollama_generate(body)
            return
        if path == "/api/chat":
            self._handle_ollama_chat(body)
            return
        if path == "/api/show":
            self._handle_ollama_show(body)
            return

        self._send_error_json(404, f"Unknown endpoint: {path}", "not_found_error")

    # ------------------------------------------------------------------
    # Streaming helpers
    # ------------------------------------------------------------------
    def _write_sse(self, obj: dict[str, Any] | str) -> None:
        if isinstance(obj, str):
            chunk = f"data: {obj}\n\n".encode("utf-8")
        else:
            chunk = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
        self.wfile.write(chunk)
        self.wfile.flush()

    def _write_sse_event(self, event_name: str, obj: dict[str, Any]) -> None:
        chunk = f"event: {event_name}\ndata: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
        self.wfile.write(chunk)
        self.wfile.flush()

    def _write_sse_comment(self, text: str = "keepalive") -> None:
        self.wfile.write(f": {text}\n\n".encode("utf-8"))
        self.wfile.flush()

    def _write_ndjson(self, obj: dict[str, Any]) -> None:
        chunk = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        self.wfile.write(chunk)
        self.wfile.flush()

    # ------------------------------------------------------------------
    # Dynamic model management endpoints (/v1/harpq/models/*)
    # ------------------------------------------------------------------
    def _handle_model_load(self, body: dict[str, Any]) -> None:
        req_model = body.get("model") or body.get("name")
        keep_alive = body.get("keep_alive")
        t0 = time.monotonic()
        try:
            entry, sess = self.server.model_manager.load_model(
                str(req_model).strip() if req_model is not None else None,
                keep_alive=keep_alive,
            )
        except ModelNotFoundError as exc:
            self._send_error_json(404, str(exc), "not_found_error")
            return
        except ValueError as exc:
            self._send_error_json(400, str(exc))
            return
        except Exception as exc:
            self._send_error_json(500, f"Failed to load model: {exc}", "engine_error")
            return
        self._send_json(
            200,
            {
                "status": "loaded",
                "model": entry.model_id,
                "load_ms": round((time.monotonic() - t0) * 1000.0, 2),
                "telemetry": sess.telemetry(),
                "models": self.server.model_manager.summary(),
            },
        )

    def _handle_model_unload(self, body: dict[str, Any]) -> None:
        req_model = body.get("model") or body.get("name")
        try:
            unloaded = self.server.model_manager.unload_model(
                str(req_model).strip() if req_model is not None else None
            )
        except ModelNotFoundError as exc:
            self._send_error_json(404, str(exc), "not_found_error")
            return
        self._send_json(
            200,
            {
                "status": "unloaded",
                "unloaded": unloaded,
                "models": self.server.model_manager.summary(),
            },
        )

    # ------------------------------------------------------------------
    # vLLM / Prometheus utility endpoints
    # ------------------------------------------------------------------
    def _handle_prometheus_metrics(self) -> None:
        ent, sess = self.server.model_manager.active_entry_and_session()
        sched = self.server.scheduler.telemetry()
        jobs = self.server.async_jobs.summary()
        msum = self.server.model_manager.summary()
        model_lbl = (ent.model_id if ent is not None else "none").replace("\\", "\\\\").replace('"', '\\"')
        pol_lbl = str(sched["queue_policy"]).replace('"', '\\"')
        if sess is not None:
            tel = sess.telemetry()
            last = tel.get("last_request") or {}
            fmt_lbl = str(tel["format"]).replace('"', '\\"')
            vram_b = tel["gpu_vram_used_gb"] * 1e9
            ram_b = tel["host_peak_rss_gb"] * 1e9
            tot_req = int(tel["total_requests"])
            tot_pt = int(tel["total_prompt_tokens"])
            tot_ct = int(tel["total_completion_tokens"])
            last_tps = float(last.get("steady_tok_s", 0.0))
            last_ttft = float(last.get("ttft_ms", 0.0)) / 1000.0
            gpu_cnt = int(tel.get("gpu_count", 1))
            strat = str(tel.get("multi_gpu_strategy", "single"))
        else:
            fmt_lbl = str(ent.pack_info.format if ent is not None else "").replace('"', '\\"')
            vram_b = ram_b = last_tps = last_ttft = 0.0
            tot_req = tot_pt = tot_ct = gpu_cnt = 0
            strat = "idle"
        lines = [
            "# HELP harpq_models_available Total HARP-Q model packs registered on disk.",
            "# TYPE harpq_models_available gauge",
            f"harpq_models_available {int(msum['available_count'])}",
            "# HELP harpq_models_loaded Number of HARP-Q models currently resident in GPU VRAM.",
            "# TYPE harpq_models_loaded gauge",
            f"harpq_models_loaded {int(msum['loaded_count'])}",
            "# HELP harpq_gpu_vram_used_bytes Active GPU VRAM allocated by HARP-Q engine.",
            "# TYPE harpq_gpu_vram_used_bytes gauge",
            f'harpq_gpu_vram_used_bytes{{model="{model_lbl}",format="{fmt_lbl}"}} {vram_b:.0f}',
            "# HELP harpq_host_peak_rss_bytes Peak Host RAM RSS of HARP-Q engine.",
            "# TYPE harpq_host_peak_rss_bytes gauge",
            f'harpq_host_peak_rss_bytes{{model="{model_lbl}",format="{fmt_lbl}"}} {ram_b:.0f}',
            "# HELP harpq_requests_total Total completed generation requests.",
            "# TYPE harpq_requests_total counter",
            f'harpq_requests_total{{model="{model_lbl}"}} {tot_req}',
            "# HELP harpq_prompt_tokens_total Total processed prompt tokens.",
            "# TYPE harpq_prompt_tokens_total counter",
            f'harpq_prompt_tokens_total{{model="{model_lbl}"}} {tot_pt}',
            "# HELP harpq_generation_tokens_total Total generated completion tokens.",
            "# TYPE harpq_generation_tokens_total counter",
            f'harpq_generation_tokens_total{{model="{model_lbl}"}} {tot_ct}',
            "# HELP harpq_last_decode_tokens_per_second Decode speed of last request (tok/s).",
            "# TYPE harpq_last_decode_tokens_per_second gauge",
            f'harpq_last_decode_tokens_per_second{{model="{model_lbl}"}} {last_tps:.4f}',
            "# HELP harpq_gpu_count Active GPUs allocated by HARP-Q engine.",
            "# TYPE harpq_gpu_count gauge",
            f'harpq_gpu_count{{model="{model_lbl}",strategy="{strat}"}} {gpu_cnt}',
            "# HELP harpq_last_ttft_seconds Time to first token of last request (seconds).",
            "# TYPE harpq_last_ttft_seconds gauge",
            f'harpq_last_ttft_seconds{{model="{model_lbl}"}} {last_ttft:.6f}',
            "# HELP harpq_requests_in_flight Currently executing generation requests.",
            "# TYPE harpq_requests_in_flight gauge",
            f'harpq_requests_in_flight{{model="{model_lbl}",policy="{pol_lbl}"}} {int(sched["in_flight"])}',
            "# HELP harpq_requests_queued Requests currently waiting in the scheduler queue.",
            "# TYPE harpq_requests_queued gauge",
            f'harpq_requests_queued{{model="{model_lbl}",policy="{pol_lbl}"}} {int(sched["queued"])}',
            "# HELP harpq_requests_max_concurrent Maximum parallel requests admitted by scheduler.",
            "# TYPE harpq_requests_max_concurrent gauge",
            f'harpq_requests_max_concurrent{{model="{model_lbl}"}} {int(sched["max_concurrent"])}',
            "# HELP harpq_requests_rejected_total Requests rejected by backpressure or timeout.",
            "# TYPE harpq_requests_rejected_total counter",
            f'harpq_requests_rejected_total{{model="{model_lbl}",reason="queue_full"}} {int(sched["rejected_queue_full_total"])}',
            f'harpq_requests_rejected_total{{model="{model_lbl}",reason="client_limit"}} {int(sched["rejected_client_limit_total"])}',
            f'harpq_requests_rejected_total{{model="{model_lbl}",reason="timeout"}} {int(sched["timed_out_total"])}',
            "# HELP harpq_queue_wait_milliseconds_avg Mean scheduler wait time in milliseconds.",
            "# TYPE harpq_queue_wait_milliseconds_avg gauge",
            f'harpq_queue_wait_milliseconds_avg{{model="{model_lbl}"}} {float(sched["avg_queue_wait_ms"]):.3f}',
            "# HELP harpq_async_jobs_active Active (queued + running) asynchronous jobs.",
            "# TYPE harpq_async_jobs_active gauge",
            f'harpq_async_jobs_active{{model="{model_lbl}"}} {int(jobs["queued"] + jobs["running"])}',
        ]
        self._send_text(200, "\n".join(lines) + "\n", content_type="text/plain; version=0.0.4; charset=utf-8")

    def _handle_update_config(self, body: dict[str, Any]) -> None:
        if not body:
            self._send_json(200, {"status": "unchanged", "config": self.server.scheduler.config.to_dict()})
            return
        try:
            updated = self.server.scheduler.update_config(body)
        except (ValueError, TypeError) as exc:
            self._send_error_json(400, str(exc))
            return
        self._send_json(200, {"status": "updated", "config": updated})

    def _tokenizer_for_entry(self, entry: ModelEntry) -> tuple[Any, int]:
        for slot_ent, slot_sess, _exp, _uses in self.server.model_manager.loaded_slots_snapshot():
            if slot_ent.model_id == entry.model_id:
                return slot_sess.tokenizer, int(getattr(slot_sess.plan, "max_seq", entry.default_max_seq()))
        tok_path = Path(entry.pack_dir) / TOKENIZER_FILENAME
        if tok_path.is_file():
            return GgufTokenizer.load(tok_path), entry.default_max_seq()
        raise ValueError(f"Tokenizer file not found for unloaded model '{entry.model_id}'")

    def _handle_vllm_tokenize(self, body: dict[str, Any]) -> None:
        req_model = body.get("model")
        try:
            entry = self.server.model_manager.resolve_entry(str(req_model) if req_model is not None else None)
            tok, max_seq = self._tokenizer_for_entry(entry)
        except ModelNotFoundError as exc:
            self._send_error_json(404, str(exc), "not_found_error")
            return
        except ValueError as exc:
            self._send_error_json(400, str(exc))
            return
        add_special = body.get("add_special_tokens")
        if "messages" in body:
            try:
                if body.get("tools") or _has_tool_messages(body.get("messages")):
                    text, _, _, _ = build_tool_aware_prompt(body, tok, pack_format=entry.pack_info.format)
                else:
                    msgs = _normalize_messages(body["messages"])
                    text = tok.format_chat_prompt(msgs)
            except ValueError as exc:
                self._send_error_json(400, str(exc))
                return
        elif isinstance(body.get("prompt"), str):
            text = body["prompt"]
        else:
            self._send_error_json(400, "Provide either 'prompt' (string) or 'messages' (list)")
            return
        ids = tok.encode(text, add_bos=bool(add_special) if add_special is not None else None)
        self._send_json(200, {"count": len(ids), "max_model_len": max_seq, "tokens": ids})

    def _handle_vllm_detokenize(self, body: dict[str, Any]) -> None:
        tokens = body.get("tokens")
        if not isinstance(tokens, list) or not all(isinstance(t, int) for t in tokens):
            self._send_error_json(400, "'tokens' must be a list of integer token IDs")
            return
        req_model = body.get("model")
        try:
            entry = self.server.model_manager.resolve_entry(str(req_model) if req_model is not None else None)
            tok, _ = self._tokenizer_for_entry(entry)
        except ModelNotFoundError as exc:
            self._send_error_json(404, str(exc), "not_found_error")
            return
        except ValueError as exc:
            self._send_error_json(400, str(exc))
            return
        text = tok.decode(tokens, skip_special_tokens=False)
        self._send_json(200, {"prompt": text})

    # ------------------------------------------------------------------
    # OpenAI / vLLM generation endpoints
    # ------------------------------------------------------------------
    def _handle_completions(self, body: dict[str, Any]) -> None:
        raw_prompt = body.get("prompt")
        if isinstance(raw_prompt, list) and len(raw_prompt) == 1 and isinstance(raw_prompt[0], str):
            prompt = raw_prompt[0]
        elif isinstance(raw_prompt, str):
            prompt = raw_prompt
        else:
            self._send_error_json(400, "'prompt' must be a non-empty string (or single-element list)")
            return
        if not prompt:
            self._send_error_json(400, "'prompt' must be a non-empty string")
            return

        model_lease = self._acquire_model_lease(body)
        if model_lease is None:
            return

        with model_lease:
            sess = model_lease.session
            entry = model_lease.entry
            try:
                max_tokens = _resolve_max_tokens(body, default=self.server.default_max_tokens(sess, entry))
                priority = _parse_priority(body)
            except ValueError as exc:
                self._send_error_json(400, str(exc))
                return
            max_tokens = self.server.scheduler.clamp_max_tokens(max_tokens)
            stream = bool(body.get("stream", False))
            spec_mode = str(body.get("spec_mode", "default"))
            raw_spec_k = body.get("spec_k")
            spec_k = int(raw_spec_k) if raw_spec_k is not None else 0
            stop_strs = _normalize_stop_strings(body.get("stop"))
            comp_id = f"cmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            fingerprint = f"fp_harpq_{entry.pack_info.format.lower()}"

            try:
                lease = self.server.scheduler.acquire(
                    client_id=self._client_id(),
                    est_cost=self._estimate_cost(prompt, max_tokens),
                    priority=priority,
                )
            except SchedulerError as exc:
                self._send_scheduler_error(exc)
                return

            with lease:
                sched_headers = self._scheduler_headers(lease)
                if not stream:
                    try:
                        res = sess.generate(
                            prompt_text=prompt,
                            max_tokens=max_tokens,
                            stop_strings=stop_strs,
                            spec_mode=spec_mode,
                            spec_k=spec_k,
                        )
                    except Exception as exc:
                        self._send_error_json(500, str(exc), "engine_error")
                        return
                    metrics = res.to_dict()
                    metrics["queue_wait_ms"] = round(lease.queue_wait_ms, 2)
                    self._send_json(
                        200,
                        {
                            "id": comp_id,
                            "object": "text_completion",
                            "created": created,
                            "model": entry.model_id,
                            "system_fingerprint": fingerprint,
                            "choices": [{"index": 0, "text": res.text, "logprobs": None, "finish_reason": res.finish_reason}],
                            "usage": {
                                "prompt_tokens": res.prompt_tokens,
                                "completion_tokens": res.completion_tokens,
                                "total_tokens": res.prompt_tokens + res.completion_tokens,
                            },
                            "harpq_metrics": metrics,
                        },
                        extra_headers=sched_headers,
                    )
                    return

                self.send_response(200)
                self._send_cors()
                for hk, hv in sched_headers.items():
                    self.send_header(hk, hv)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    final_res: GenerationResult | None = None
                    for delta, res in sess.generate_stream(
                        prompt_text=prompt,
                        max_tokens=max_tokens,
                        stop_strings=stop_strs,
                        spec_mode=spec_mode,
                        spec_k=spec_k,
                    ):
                        if delta:
                            self._write_sse(
                                {
                                    "id": comp_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": entry.model_id,
                                    "system_fingerprint": fingerprint,
                                    "choices": [{"index": 0, "text": delta, "logprobs": None, "finish_reason": None}],
                                }
                            )
                        if res is not None:
                            final_res = res
                    if final_res is not None:
                        metrics = final_res.to_dict()
                        metrics["queue_wait_ms"] = round(lease.queue_wait_ms, 2)
                        self._write_sse(
                            {
                                "id": comp_id,
                                "object": "text_completion",
                                "created": created,
                                "model": entry.model_id,
                                "system_fingerprint": fingerprint,
                                "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": final_res.finish_reason}],
                                "usage": {
                                    "prompt_tokens": final_res.prompt_tokens,
                                    "completion_tokens": final_res.completion_tokens,
                                    "total_tokens": final_res.prompt_tokens + final_res.completion_tokens,
                                },
                                "harpq_metrics": metrics,
                            }
                        )
                    self._write_sse("[DONE]")
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as exc:
                    try:
                        self._write_sse({"error": {"message": str(exc), "type": "engine_error"}})
                    except (BrokenPipeError, ConnectionResetError):
                        return

    def _handle_chat_completions(self, body: dict[str, Any]) -> None:
        model_lease = self._acquire_model_lease(body)
        if model_lease is None:
            return

        with model_lease:
            sess = model_lease.session
            entry = model_lease.entry
            use_tools = bool(body.get("tools")) or _has_tool_messages(body.get("messages"))
            use_structured = use_tools or (entry.pack_info.format in ("HQQW4001", "HQGLM001", "HQGOE001"))
            try:
                if use_structured:
                    prompt_text, tool_schemas, prefilled_thinking, family = build_tool_aware_prompt(
                        body,
                        sess.tokenizer,
                        pack_format=entry.pack_info.format,
                    )
                else:
                    messages = _normalize_messages(body.get("messages"))
                    prompt_text = sess.tokenizer.format_chat_prompt(messages)
                    tool_schemas, prefilled_thinking, family = {}, False, "plain"
                max_tokens = _resolve_max_tokens(body, default=self.server.default_max_tokens(sess, entry))
                priority = _parse_priority(body)
            except ValueError as exc:
                self._send_error_json(400, str(exc))
                return

            max_tokens = self.server.scheduler.clamp_max_tokens(max_tokens)
            stream = bool(body.get("stream", False))
            spec_mode = str(body.get("spec_mode", "default"))
            raw_spec_k = body.get("spec_k")
            spec_k = int(raw_spec_k) if raw_spec_k is not None else 0
            stop_strs = _normalize_stop_strings(body.get("stop"))
            chat_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            fingerprint = f"fp_harpq_{entry.pack_info.format.lower()}"

            try:
                lease = self.server.scheduler.acquire(
                    client_id=self._client_id(),
                    est_cost=self._estimate_cost(prompt_text, max_tokens),
                    priority=priority,
                )
            except SchedulerError as exc:
                self._send_scheduler_error(exc)
                return

            with lease:
                sched_headers = self._scheduler_headers(lease)
                if not stream:
                    try:
                        res = sess.generate(
                            prompt_text=prompt_text,
                            max_tokens=max_tokens,
                            stop_strings=stop_strs,
                            spec_mode=spec_mode,
                            spec_k=spec_k,
                        )
                    except Exception as exc:
                        self._send_error_json(500, str(exc), "engine_error")
                        return
                    if use_structured:
                        blocks, _ = parse_output_to_structured(
                            res.text,
                            tool_schemas=tool_schemas,
                            prefilled_thinking=prefilled_thinking,
                            enable_tool_parsing=bool(tool_schemas),
                            family=family,
                        )
                        msg_obj, has_tc = blocks_to_openai_message(blocks)
                        if (
                            not use_tools
                            and not has_tc
                            and not msg_obj.get("content")
                            and msg_obj.get("reasoning_content")
                            and res.finish_reason == "stop"
                            and "</think>" not in res.text
                        ):
                            msg_obj = {"role": "assistant", "content": msg_obj["reasoning_content"]}
                        finish_reason = "tool_calls" if has_tc else res.finish_reason
                    else:
                        msg_obj = {"role": "assistant", "content": res.text}
                        finish_reason = res.finish_reason
                    metrics = res.to_dict()
                    metrics["queue_wait_ms"] = round(lease.queue_wait_ms, 2)
                    self._send_json(
                        200,
                        {
                            "id": chat_id,
                            "object": "chat.completion",
                            "created": created,
                            "model": entry.model_id,
                            "system_fingerprint": fingerprint,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": msg_obj,
                                    "logprobs": None,
                                    "finish_reason": finish_reason,
                                }
                            ],
                            "usage": {
                                "prompt_tokens": res.prompt_tokens,
                                "completion_tokens": res.completion_tokens,
                                "total_tokens": res.prompt_tokens + res.completion_tokens,
                            },
                            "harpq_metrics": metrics,
                        },
                        extra_headers=sched_headers,
                    )
                    return

                self.send_response(200)
                self._send_cors()
                for hk, hv in sched_headers.items():
                    self.send_header(hk, hv)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    self._write_sse(
                        {
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": entry.model_id,
                            "system_fingerprint": fingerprint,
                            "choices": [{"index": 0, "delta": {"role": "assistant"}, "logprobs": None, "finish_reason": None}],
                        }
                    )
                    final_res: GenerationResult | None = None
                    if use_structured:
                        parser = ToolCallStreamParser(
                            tool_schemas=tool_schemas,
                            prefilled_thinking=prefilled_thinking,
                            enable_tool_parsing=bool(tool_schemas),
                            family=family,
                        )
                        tc_index = 0

                        def _emit_openai_events(ev_list: list[tuple[str, Any]]) -> None:
                            nonlocal tc_index
                            for kind, piece in ev_list:
                                if kind == "thinking" and piece:
                                    self._write_sse(
                                        {
                                            "id": chat_id,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": entry.model_id,
                                            "system_fingerprint": fingerprint,
                                            "choices": [
                                                {
                                                    "index": 0,
                                                    "delta": {"reasoning_content": piece},
                                                    "logprobs": None,
                                                    "finish_reason": None,
                                                }
                                            ],
                                        }
                                    )
                                elif kind == "text" and piece:
                                    self._write_sse(
                                        {
                                            "id": chat_id,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": entry.model_id,
                                            "system_fingerprint": fingerprint,
                                            "choices": [
                                                {
                                                    "index": 0,
                                                    "delta": {"content": piece},
                                                    "logprobs": None,
                                                    "finish_reason": None,
                                                }
                                            ],
                                        }
                                    )
                                elif kind == "tool_use":
                                    call_id = (
                                        piece["id"].replace("toolu_", "call_", 1)
                                        if piece["id"].startswith("toolu_")
                                        else piece["id"]
                                    )
                                    self._write_sse(
                                        {
                                            "id": chat_id,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": entry.model_id,
                                            "system_fingerprint": fingerprint,
                                            "choices": [
                                                {
                                                    "index": 0,
                                                    "delta": {
                                                        "tool_calls": [
                                                            {
                                                                "index": tc_index,
                                                                "id": call_id,
                                                                "type": "function",
                                                                "function": {
                                                                    "name": piece["name"],
                                                                    "arguments": json.dumps(
                                                                        piece["input"], ensure_ascii=False
                                                                    ),
                                                                },
                                                            }
                                                        ]
                                                    },
                                                    "logprobs": None,
                                                    "finish_reason": None,
                                                }
                                            ],
                                        }
                                    )
                                    tc_index += 1

                        for delta, res in sess.generate_stream(
                            prompt_text=prompt_text,
                            max_tokens=max_tokens,
                            stop_strings=stop_strs,
                            spec_mode=spec_mode,
                            spec_k=spec_k,
                        ):
                            if delta:
                                _emit_openai_events(parser.feed(delta))
                            if res is not None:
                                final_res = res
                        _emit_openai_events(parser.flush())
                        end_reason = (
                            "tool_calls"
                            if tc_index > 0
                            else (final_res.finish_reason if final_res is not None else "stop")
                        )
                    else:
                        for delta, res in sess.generate_stream(
                            prompt_text=prompt_text,
                            max_tokens=max_tokens,
                            stop_strings=stop_strs,
                            spec_mode=spec_mode,
                            spec_k=spec_k,
                        ):
                            if delta:
                                self._write_sse(
                                    {
                                        "id": chat_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": entry.model_id,
                                        "system_fingerprint": fingerprint,
                                        "choices": [{"index": 0, "delta": {"content": delta}, "logprobs": None, "finish_reason": None}],
                                    }
                                )
                            if res is not None:
                                final_res = res
                        end_reason = final_res.finish_reason if final_res is not None else "stop"

                    if final_res is not None:
                        metrics = final_res.to_dict()
                        metrics["queue_wait_ms"] = round(lease.queue_wait_ms, 2)
                        self._write_sse(
                            {
                                "id": chat_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": entry.model_id,
                                "system_fingerprint": fingerprint,
                                "choices": [{"index": 0, "delta": {}, "logprobs": None, "finish_reason": end_reason}],
                                "usage": {
                                    "prompt_tokens": final_res.prompt_tokens,
                                    "completion_tokens": final_res.completion_tokens,
                                    "total_tokens": final_res.prompt_tokens + final_res.completion_tokens,
                                },
                                "harpq_metrics": metrics,
                            }
                        )
                    self._write_sse("[DONE]")
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as exc:
                    try:
                        self._write_sse({"error": {"message": str(exc), "type": "engine_error"}})
                    except (BrokenPipeError, ConnectionResetError):
                        return

    # ------------------------------------------------------------------
    # Asynchronous non-blocking job endpoints (/v1/async/*)
    # ------------------------------------------------------------------
    def _handle_async_completions(self, body: dict[str, Any]) -> None:
        raw_prompt = body.get("prompt")
        if isinstance(raw_prompt, list) and len(raw_prompt) == 1 and isinstance(raw_prompt[0], str):
            prompt = raw_prompt[0]
        elif isinstance(raw_prompt, str):
            prompt = raw_prompt
        else:
            self._send_error_json(400, "'prompt' must be a non-empty string (or single-element list)")
            return
        if not prompt:
            self._send_error_json(400, "'prompt' must be a non-empty string")
            return

        req_model = body.get("model")
        keep_alive = body.get("keep_alive")
        try:
            entry = self.server.model_manager.resolve_entry(str(req_model) if req_model is not None else None)
            max_tokens = _resolve_max_tokens(body, default=self.server.default_max_tokens(entry=entry))
            priority = _parse_priority(body)
        except ModelNotFoundError as exc:
            self._send_error_json(404, str(exc), "not_found_error")
            return
        except ValueError as exc:
            self._send_error_json(400, str(exc))
            return

        max_tokens = self.server.scheduler.clamp_max_tokens(max_tokens)
        spec_mode = str(body.get("spec_mode", "default"))
        raw_spec_k = body.get("spec_k")
        spec_k = int(raw_spec_k) if raw_spec_k is not None else 0
        stop_strs = _normalize_stop_strings(body.get("stop"))
        webhook_url = body.get("webhook_url")
        if webhook_url is not None and not isinstance(webhook_url, str):
            self._send_error_json(400, "'webhook_url' must be a string")
            return
        metadata = body.get("metadata") if isinstance(body.get("metadata"), dict) else None
        comp_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        fingerprint = f"fp_harpq_{entry.pack_info.format.lower()}"
        model_manager = self.server.model_manager
        async_jobs = self.server.async_jobs
        model_id = entry.model_id

        def _runner(rec: AsyncJobRecord, lease: ExecutionLease) -> dict[str, Any]:
            with model_manager.acquire_model(model_id, keep_alive=keep_alive) as mlease:
                sess = mlease.session
                final_res: GenerationResult | None = None
                chunks: list[str] = []
                for delta, res in sess.generate_stream(
                    prompt_text=prompt,
                    max_tokens=max_tokens,
                    stop_strings=stop_strs,
                    spec_mode=spec_mode,
                    spec_k=spec_k,
                ):
                    if delta:
                        chunks.append(delta)
                        async_jobs.record_progress(rec, delta, 1)
                    if res is not None:
                        final_res = res
                    if rec.cancel_event.is_set():
                        break
            text = final_res.text if final_res is not None else "".join(chunks)
            prompt_toks = final_res.prompt_tokens if final_res is not None else 0
            comp_toks = final_res.completion_tokens if final_res is not None else rec.generated_tokens
            finish_reason = final_res.finish_reason if final_res is not None else "stop"
            metrics = final_res.to_dict() if final_res is not None else {}
            metrics["queue_wait_ms"] = round(lease.queue_wait_ms, 2)
            return {
                "id": comp_id,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "system_fingerprint": fingerprint,
                "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_toks + comp_toks,
                },
                "harpq_metrics": metrics,
            }

        try:
            rec = async_jobs.submit(
                kind="completion",
                model=model_id,
                client_id=self._client_id(),
                est_cost=self._estimate_cost(prompt, max_tokens),
                priority=priority,
                webhook_url=webhook_url,
                metadata=metadata,
                runner=_runner,
            )
        except SchedulerError as exc:
            self._send_scheduler_error(exc)
            return
        except ValueError as exc:
            self._send_error_json(400, str(exc))
            return

        snap = async_jobs.get_snapshot(rec.job_id) or rec.to_dict()
        self._send_json(202, snap, extra_headers={"Location": f"/v1/async/jobs/{rec.job_id}"})

    def _handle_async_chat_completions(self, body: dict[str, Any]) -> None:
        req_model = body.get("model")
        keep_alive = body.get("keep_alive")
        use_tools = bool(body.get("tools")) or _has_tool_messages(body.get("messages"))
        try:
            entry = self.server.model_manager.resolve_entry(str(req_model) if req_model is not None else None)
            if not use_tools:
                messages = _normalize_messages(body.get("messages"))
            else:
                messages = []
            max_tokens = _resolve_max_tokens(body, default=self.server.default_max_tokens(entry=entry))
            priority = _parse_priority(body)
        except ModelNotFoundError as exc:
            self._send_error_json(404, str(exc), "not_found_error")
            return
        except ValueError as exc:
            self._send_error_json(400, str(exc))
            return

        max_tokens = self.server.scheduler.clamp_max_tokens(max_tokens)
        spec_mode = str(body.get("spec_mode", "default"))
        raw_spec_k = body.get("spec_k")
        spec_k = int(raw_spec_k) if raw_spec_k is not None else 0
        stop_strs = _normalize_stop_strings(body.get("stop"))
        webhook_url = body.get("webhook_url")
        if webhook_url is not None and not isinstance(webhook_url, str):
            self._send_error_json(400, "'webhook_url' must be a string")
            return
        metadata = body.get("metadata") if isinstance(body.get("metadata"), dict) else None
        chat_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        fingerprint = f"fp_harpq_{entry.pack_info.format.lower()}"
        model_manager = self.server.model_manager
        async_jobs = self.server.async_jobs
        model_id = entry.model_id
        body_copy = dict(body)

        def _runner(rec: AsyncJobRecord, lease: ExecutionLease) -> dict[str, Any]:
            with model_manager.acquire_model(model_id, keep_alive=keep_alive) as mlease:
                sess = mlease.session
                if use_tools:
                    prompt_text, tool_schemas, prefilled_thinking, family = build_tool_aware_prompt(
                        body_copy,
                        sess.tokenizer,
                        pack_format=entry.pack_info.format,
                    )
                else:
                    prompt_text = sess.tokenizer.format_chat_prompt(messages)
                    tool_schemas, prefilled_thinking, family = {}, False, "plain"

                final_res: GenerationResult | None = None
                chunks: list[str] = []
                for delta, res in sess.generate_stream(
                    prompt_text=prompt_text,
                    max_tokens=max_tokens,
                    stop_strings=stop_strs,
                    spec_mode=spec_mode,
                    spec_k=spec_k,
                ):
                    if delta:
                        chunks.append(delta)
                        async_jobs.record_progress(rec, delta, 1)
                    if res is not None:
                        final_res = res
                    if rec.cancel_event.is_set():
                        break

            text = final_res.text if final_res is not None else "".join(chunks)
            prompt_toks = final_res.prompt_tokens if final_res is not None else 0
            comp_toks = final_res.completion_tokens if final_res is not None else rec.generated_tokens
            if use_tools:
                blocks, _ = parse_output_to_structured(
                    text,
                    tool_schemas=tool_schemas,
                    prefilled_thinking=prefilled_thinking,
                    enable_tool_parsing=bool(tool_schemas),
                    family=family,
                )
                msg_obj, has_tc = blocks_to_openai_message(blocks)
                finish_reason = "tool_calls" if has_tc else (final_res.finish_reason if final_res is not None else "stop")
            else:
                msg_obj = {"role": "assistant", "content": text}
                finish_reason = final_res.finish_reason if final_res is not None else "stop"
            metrics = final_res.to_dict() if final_res is not None else {}
            metrics["queue_wait_ms"] = round(lease.queue_wait_ms, 2)
            return {
                "id": chat_id,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "system_fingerprint": fingerprint,
                "choices": [{"index": 0, "message": msg_obj, "logprobs": None, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_toks + comp_toks,
                },
                "harpq_metrics": metrics,
            }

        est_txt = json.dumps(body.get("messages", ""), ensure_ascii=False)
        try:
            rec = async_jobs.submit(
                kind="chat_completion",
                model=model_id,
                client_id=self._client_id(),
                est_cost=self._estimate_cost(est_txt, max_tokens),
                priority=priority,
                webhook_url=webhook_url,
                metadata=metadata,
                runner=_runner,
            )
        except SchedulerError as exc:
            self._send_scheduler_error(exc)
            return
        except ValueError as exc:
            self._send_error_json(400, str(exc))
            return

        snap = async_jobs.get_snapshot(rec.job_id) or rec.to_dict()
        self._send_json(202, snap, extra_headers={"Location": f"/v1/async/jobs/{rec.job_id}"})

    def _handle_async_job_stream(self, job_id: str) -> None:
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        try:
            from_index = max(0, int(qs.get("from_index", ["0"])[0]))
        except ValueError:
            from_index = 0

        stream_iter = self.server.async_jobs.iter_stream(job_id, from_index=from_index)
        if stream_iter is None:
            self._send_error_json(404, f"Async job '{job_id}' not found", "not_found_error")
            return

        self.send_response(200)
        self._send_cors()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for item in stream_iter:
                ev = item["event"]
                if ev == "keepalive":
                    self._write_sse_comment("keepalive")
                else:
                    self._write_sse_event(ev, item["data"])
            self._write_sse("[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            return

    # ------------------------------------------------------------------
    # Anthropic Messages API endpoints (/v1/messages, /v1/messages/count_tokens)
    # ------------------------------------------------------------------
    def _handle_anthropic_count_tokens(self, body: dict[str, Any]) -> None:
        req_model = body.get("model")
        try:
            entry = self.server.model_manager.resolve_entry(
                str(req_model) if req_model is not None else None,
                allow_claude_fallback=True,
            )
            tok, _ = self._tokenizer_for_entry(entry)
            prompt_text, _schemas, _prefilled, _family = build_tool_aware_prompt(
                body,
                tok,
                pack_format=entry.pack_info.format,
            )
        except ModelNotFoundError as exc:
            self._send_anthropic_error(404, str(exc), "not_found_error")
            return
        except ValueError as exc:
            self._send_anthropic_error(400, str(exc))
            return
        ids = tok.encode(prompt_text)
        self._send_json(200, {"input_tokens": len(ids)})

    def _handle_anthropic_messages(self, body: dict[str, Any]) -> None:
        model_lease = self._acquire_model_lease(body, allow_claude_fallback=True, anthropic=True)
        if model_lease is None:
            return

        with model_lease:
            sess = model_lease.session
            entry = model_lease.entry
            tok = sess.tokenizer
            try:
                prompt_text, tool_schemas, prefilled_thinking, family = build_tool_aware_prompt(
                    body,
                    tok,
                    pack_format=entry.pack_info.format,
                )
                max_tokens = _resolve_max_tokens(body, default=self.server.default_max_tokens(sess, entry))
                priority = _parse_priority(body)
            except ValueError as exc:
                self._send_anthropic_error(400, str(exc))
                return

            max_tokens = self.server.scheduler.clamp_max_tokens(max_tokens)
            stream = bool(body.get("stream", False))
            spec_mode = str(body.get("spec_mode", "default"))
            raw_spec_k = body.get("spec_k")
            spec_k = int(raw_spec_k) if raw_spec_k is not None else 0
            stop_strs = _normalize_stop_strings(body.get("stop_sequences") or body.get("stop"))
            enable_tools = bool(tool_schemas)
            msg_id = f"msg_{uuid.uuid4().hex[:24]}"
            resp_model = str(body.get("model") or entry.model_id)

            try:
                lease = self.server.scheduler.acquire(
                    client_id=self._client_id(),
                    est_cost=self._estimate_cost(prompt_text, max_tokens),
                    priority=priority,
                )
            except SchedulerError as exc:
                self._send_scheduler_error(exc, anthropic=True)
                return

            with lease:
                sched_headers = self._scheduler_headers(lease)
                if not stream:
                    try:
                        res = sess.generate(
                            prompt_text=prompt_text,
                            max_tokens=max_tokens,
                            stop_strings=stop_strs,
                            spec_mode=spec_mode,
                            spec_k=spec_k,
                        )
                    except Exception as exc:
                        self._send_anthropic_error(500, str(exc), "api_error")
                        return
                    blocks, has_tool_use = parse_output_to_structured(
                        res.text,
                        tool_schemas=tool_schemas,
                        prefilled_thinking=prefilled_thinking,
                        enable_tool_parsing=enable_tools,
                        family=family,
                    )
                    metrics = res.to_dict()
                    metrics["queue_wait_ms"] = round(lease.queue_wait_ms, 2)
                    self._send_json(
                        200,
                        {
                            "id": msg_id,
                            "type": "message",
                            "role": "assistant",
                            "model": resp_model,
                            "content": blocks,
                            "stop_reason": _map_anthropic_stop_reason(res.finish_reason, has_tool_use=has_tool_use),
                            "stop_sequence": None,
                            "usage": {
                                "input_tokens": res.prompt_tokens,
                                "output_tokens": res.completion_tokens,
                            },
                            "harpq_metrics": metrics,
                        },
                        extra_headers=sched_headers,
                    )
                    return

                est_in_tokens = len(tok.encode(prompt_text))
                self.send_response(200)
                self._send_cors()
                for hk, hv in sched_headers.items():
                    self.send_header(hk, hv)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    self._write_sse_event(
                        "message_start",
                        {
                            "type": "message_start",
                            "message": {
                                "id": msg_id,
                                "type": "message",
                                "role": "assistant",
                                "model": resp_model,
                                "content": [],
                                "stop_reason": None,
                                "stop_sequence": None,
                                "usage": {"input_tokens": est_in_tokens, "output_tokens": 0},
                            },
                        },
                    )
                    parser = ToolCallStreamParser(
                        tool_schemas=tool_schemas,
                        prefilled_thinking=prefilled_thinking,
                        enable_tool_parsing=enable_tools,
                        family=family,
                    )
                    block_index = -1
                    active_block_type: str | None = None
                    emitted_tool_use = False

                    def _close_active_block() -> None:
                        nonlocal active_block_type
                        if active_block_type is not None:
                            self._write_sse_event(
                                "content_block_stop",
                                {"type": "content_block_stop", "index": block_index},
                            )
                            active_block_type = None

                    def _emit_events(ev_list: list[tuple[str, Any]]) -> None:
                        nonlocal block_index, active_block_type, emitted_tool_use
                        for kind, piece in ev_list:
                            if kind == "tool_use":
                                _close_active_block()
                                block_index += 1
                                emitted_tool_use = True
                                self._write_sse_event(
                                    "content_block_start",
                                    {
                                        "type": "content_block_start",
                                        "index": block_index,
                                        "content_block": {
                                            "type": "tool_use",
                                            "id": piece["id"],
                                            "name": piece["name"],
                                            "input": {},
                                        },
                                    },
                                )
                                args_json = json.dumps(piece["input"], ensure_ascii=False)
                                self._write_sse_event(
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": block_index,
                                        "delta": {"type": "input_json_delta", "partial_json": args_json},
                                    },
                                )
                                self._write_sse_event(
                                    "content_block_stop",
                                    {"type": "content_block_stop", "index": block_index},
                                )
                                continue
                            if not piece:
                                continue
                            if active_block_type != kind:
                                _close_active_block()
                                block_index += 1
                                active_block_type = kind
                                cb = {"type": "thinking", "thinking": ""} if kind == "thinking" else {"type": "text", "text": ""}
                                self._write_sse_event(
                                    "content_block_start",
                                    {"type": "content_block_start", "index": block_index, "content_block": cb},
                                )
                            delta_obj = (
                                {"type": "thinking_delta", "thinking": piece}
                                if kind == "thinking"
                                else {"type": "text_delta", "text": piece}
                            )
                            self._write_sse_event(
                                "content_block_delta",
                                {"type": "content_block_delta", "index": block_index, "delta": delta_obj},
                            )

                    final_res: GenerationResult | None = None
                    for delta, res in sess.generate_stream(
                        prompt_text=prompt_text,
                        max_tokens=max_tokens,
                        stop_strings=stop_strs,
                        spec_mode=spec_mode,
                        spec_k=spec_k,
                    ):
                        if delta:
                            _emit_events(parser.feed(delta))
                        if res is not None:
                            final_res = res

                    _emit_events(parser.flush())
                    _close_active_block()
                    if block_index < 0:
                        self._write_sse_event(
                            "content_block_start",
                            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                        )
                        self._write_sse_event(
                            "content_block_stop",
                            {"type": "content_block_stop", "index": 0},
                        )

                    stop_reason = (
                        _map_anthropic_stop_reason(final_res.finish_reason, has_tool_use=emitted_tool_use)
                        if final_res is not None
                        else ("tool_use" if emitted_tool_use else "end_turn")
                    )
                    out_tokens = final_res.completion_tokens if final_res is not None else 0
                    metrics = final_res.to_dict() if final_res is not None else {}
                    metrics["queue_wait_ms"] = round(lease.queue_wait_ms, 2)
                    self._write_sse_event(
                        "message_delta",
                        {
                            "type": "message_delta",
                            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                            "usage": {"output_tokens": out_tokens},
                            "harpq_metrics": metrics,
                        },
                    )
                    self._write_sse_event("message_stop", {"type": "message_stop"})
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as exc:
                    try:
                        self._write_sse_event(
                            "error",
                            {"type": "error", "error": {"type": "api_error", "message": str(exc)}},
                        )
                    except (BrokenPipeError, ConnectionResetError):
                        return

    # ------------------------------------------------------------------
    # Ollama REST API endpoints (/api/tags, /api/ps, /api/show, /api/generate, /api/chat)
    # ------------------------------------------------------------------
    def _handle_ollama_tags(self) -> None:
        loaded_map = {e.model_id: s for e, s, _, _ in self.server.model_manager.loaded_slots_snapshot()}
        models: list[dict[str, Any]] = []
        for ent in self.server.model_manager.list_entries():
            name = ent.ollama_name()
            models.append(
                {
                    "name": name,
                    "model": name,
                    "modified_at": ent.modified_iso,
                    "size": ent.pack_info.disk_bytes,
                    "digest": ent.digest,
                    "details": self.server.ollama_model_details(ent, session=loaded_map.get(ent.model_id)),
                }
            )
        self._send_json(200, {"models": models})

    def _handle_ollama_ps(self) -> None:
        models: list[dict[str, Any]] = []
        for ent, sess, expires_iso, _uses in self.server.model_manager.loaded_slots_snapshot():
            tel = sess.telemetry()
            if tel.get("ready", True):
                name = ent.ollama_name()
                models.append(
                    {
                        "name": name,
                        "model": name,
                        "size": ent.pack_info.disk_bytes,
                        "digest": ent.digest,
                        "details": self.server.ollama_model_details(ent, session=sess),
                        "expires_at": expires_iso,
                        "size_vram": int(tel["gpu_vram_used_gb"] * (1024**3)),
                    }
                )
        self._send_json(200, {"models": models})

    def _handle_ollama_show(self, body: dict[str, Any]) -> None:
        req_name = body.get("name") or body.get("model")
        try:
            ent = self.server.model_manager.resolve_entry(str(req_name) if req_name is not None else None)
        except ModelNotFoundError as exc:
            self._send_ollama_error(404, str(exc))
            return
        loaded_sess = None
        for slot_ent, slot_sess, _, _ in self.server.model_manager.loaded_slots_snapshot():
            if slot_ent.model_id == ent.model_id:
                loaded_sess = slot_sess
                break
        pack = ent.pack_info
        details = self.server.ollama_model_details(ent, session=loaded_sess)
        arch = details["family"]
        if loaded_sess is not None:
            tel = loaded_sess.telemetry()
            max_seq = tel["max_seq"]
            mode_str = tel["engine_mode"]
            vram_gb = tel["gpu_vram_used_gb"]
            ram_gb = tel["host_peak_rss_gb"]
            tmpl = loaded_sess.tokenizer.detect_chat_style()
        else:
            max_seq = ent.default_max_seq()
            mode_str = "unloaded"
            vram_gb = 0.0
            ram_gb = 0.0
            try:
                tok, _ = self._tokenizer_for_entry(ent)
                tmpl = tok.detect_chat_style()
            except Exception:
                tmpl = "unknown"
        self._send_json(
            200,
            {
                "modelfile": f"FROM {pack.pack_dir}\n",
                "parameters": f"num_ctx {max_seq}\n",
                "template": tmpl,
                "details": details,
                "model_info": {
                    "general.architecture": arch,
                    "general.file_type": pack.format,
                    f"{arch}.context_length": max_seq,
                    f"{arch}.block_count": pack.n_layers,
                    f"{arch}.embedding_length": pack.hidden,
                    "harpq.format": pack.format,
                    "harpq.loaded": loaded_sess is not None,
                    "harpq.engine_mode": mode_str,
                    "harpq.gpu_vram_used_gb": vram_gb,
                    "harpq.host_peak_rss_gb": ram_gb,
                },
            },
        )

    def _handle_ollama_load_or_unload(self, body: dict[str, Any], *, is_chat: bool) -> None:
        req_model = body.get("model")
        model_str = str(req_model).strip() if req_model is not None else None
        keep_alive = body.get("keep_alive")
        try:
            ka_s = parse_keep_alive(keep_alive, default_s=self.server.model_manager.default_keep_alive_s)
        except ValueError as exc:
            self._send_ollama_error(400, str(exc))
            return

        if keep_alive is not None and ka_s == 0.0:
            try:
                ent = self.server.model_manager.resolve_entry(model_str)
                self.server.model_manager.unload_model(ent.model_id)
            except ModelNotFoundError as exc:
                self._send_ollama_error(404, str(exc))
                return
            lbl = str(req_model or ent.ollama_name())
            payload: dict[str, Any] = {
                "model": lbl,
                "created_at": _utc_iso_now(),
                "done": True,
                "done_reason": "unload",
            }
            if is_chat:
                payload["message"] = {"role": "assistant", "content": ""}
            else:
                payload["response"] = ""
            self._send_json(200, payload)
            return

        # Preload / hot-swap into VRAM
        try:
            ent, _sess = self.server.model_manager.load_model(model_str, keep_alive=keep_alive)
        except ModelNotFoundError as exc:
            self._send_ollama_error(404, str(exc))
            return
        except Exception as exc:
            self._send_ollama_error(500, f"Failed to load model: {exc}")
            return

        lbl = str(req_model or ent.ollama_name())
        payload = {
            "model": lbl,
            "created_at": _utc_iso_now(),
            "done": True,
            "done_reason": "load",
        }
        if is_chat:
            payload["message"] = {"role": "assistant", "content": ""}
        else:
            payload["response"] = ""
        self._send_json(200, payload)

    def _handle_ollama_generate(self, body: dict[str, Any]) -> None:
        prompt = body.get("prompt")
        if prompt is None or prompt == "":
            # Ollama allows missing/empty prompt as a warm-load or keep_alive=0 unload control call
            self._handle_ollama_load_or_unload(body, is_chat=False)
            return
        if not isinstance(prompt, str):
            self._send_ollama_error(400, "'prompt' must be a string")
            return

        model_lease = self._acquire_model_lease(body, ollama=True)
        if model_lease is None:
            return

        with model_lease:
            sess = model_lease.session
            entry = model_lease.entry
            options = body.get("options") if isinstance(body.get("options"), dict) else {}
            try:
                max_tokens = _resolve_max_tokens(body, default=self.server.default_max_tokens(sess, entry))
                priority = _parse_priority(body)
            except ValueError as exc:
                self._send_ollama_error(400, str(exc))
                return

            max_tokens = self.server.scheduler.clamp_max_tokens(max_tokens)
            stream = bool(body.get("stream", True))
            raw_mode = bool(body.get("raw", False))
            system_prompt = body.get("system")
            if not raw_mode and isinstance(system_prompt, str) and system_prompt.strip():
                prompt_text = sess.tokenizer.format_chat_prompt(
                    [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
                )
            else:
                prompt_text = prompt

            stop_strs = _normalize_stop_strings(body.get("stop") or options.get("stop"))
            spec_mode = str(body.get("spec_mode", "default"))
            raw_spec_k = body.get("spec_k")
            spec_k = int(raw_spec_k) if raw_spec_k is not None else 0
            model_label = str(body.get("model") or entry.ollama_name())
            t0 = time.monotonic_ns()

            try:
                lease = self.server.scheduler.acquire(
                    client_id=self._client_id(),
                    est_cost=self._estimate_cost(prompt_text, max_tokens),
                    priority=priority,
                )
            except SchedulerError as exc:
                self._send_scheduler_error(exc, ollama=True)
                return

            with lease:
                sched_headers = self._scheduler_headers(lease)
                if not stream:
                    try:
                        res = sess.generate(
                            prompt_text=prompt_text,
                            max_tokens=max_tokens,
                            stop_strings=stop_strs,
                            spec_mode=spec_mode,
                            spec_k=spec_k,
                        )
                    except Exception as exc:
                        self._send_ollama_error(500, str(exc))
                        return
                    metrics = res.to_dict()
                    metrics["queue_wait_ms"] = round(lease.queue_wait_ms, 2)
                    payload: dict[str, Any] = {
                        "model": model_label,
                        "created_at": _utc_iso_now(),
                        "response": res.text,
                        "done": True,
                        "done_reason": res.finish_reason,
                        **_ollama_timing_fields(res, time.monotonic_ns() - t0),
                        "harpq_metrics": metrics,
                    }
                    self._send_json(200, payload, extra_headers=sched_headers)
                    return

                self.send_response(200)
                self._send_cors()
                for hk, hv in sched_headers.items():
                    self.send_header(hk, hv)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    final_res: GenerationResult | None = None
                    for delta, res in sess.generate_stream(
                        prompt_text=prompt_text,
                        max_tokens=max_tokens,
                        stop_strings=stop_strs,
                        spec_mode=spec_mode,
                        spec_k=spec_k,
                    ):
                        if delta:
                            self._write_ndjson(
                                {
                                    "model": model_label,
                                    "created_at": _utc_iso_now(),
                                    "response": delta,
                                    "done": False,
                                }
                            )
                        if res is not None:
                            final_res = res
                    if final_res is not None:
                        metrics = final_res.to_dict()
                        metrics["queue_wait_ms"] = round(lease.queue_wait_ms, 2)
                        self._write_ndjson(
                            {
                                "model": model_label,
                                "created_at": _utc_iso_now(),
                                "response": "",
                                "done": True,
                                "done_reason": final_res.finish_reason,
                                **_ollama_timing_fields(final_res, time.monotonic_ns() - t0),
                                "harpq_metrics": metrics,
                            }
                        )
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as exc:
                    try:
                        self._write_ndjson({"error": str(exc), "done": True})
                    except (BrokenPipeError, ConnectionResetError):
                        return

    def _handle_ollama_chat(self, body: dict[str, Any]) -> None:
        raw_messages = body.get("messages")
        if raw_messages is None or (isinstance(raw_messages, list) and len(raw_messages) == 0):
            # Ollama warm-load or keep_alive=0 unload ping when messages=[]
            self._handle_ollama_load_or_unload(body, is_chat=True)
            return

        model_lease = self._acquire_model_lease(body, ollama=True)
        if model_lease is None:
            return

        with model_lease:
            sess = model_lease.session
            entry = model_lease.entry
            options = body.get("options") if isinstance(body.get("options"), dict) else {}
            use_tools = bool(body.get("tools")) or _has_tool_messages(raw_messages)
            use_structured = use_tools or (entry.pack_info.format in ("HQQW4001", "HQGLM001", "HQGOE001"))
            try:
                if use_structured:
                    prompt_text, tool_schemas, prefilled_thinking, family = build_tool_aware_prompt(
                        body,
                        sess.tokenizer,
                        pack_format=entry.pack_info.format,
                    )
                else:
                    messages = _normalize_messages(raw_messages)
                    prompt_text = sess.tokenizer.format_chat_prompt(messages)
                    tool_schemas, prefilled_thinking, family = {}, False, "plain"
                max_tokens = _resolve_max_tokens(body, default=self.server.default_max_tokens(sess, entry))
                priority = _parse_priority(body)
            except ValueError as exc:
                self._send_ollama_error(400, str(exc))
                return

            max_tokens = self.server.scheduler.clamp_max_tokens(max_tokens)
            stream = bool(body.get("stream", True))
            stop_strs = _normalize_stop_strings(body.get("stop") or options.get("stop"))
            spec_mode = str(body.get("spec_mode", "default"))
            raw_spec_k = body.get("spec_k")
            spec_k = int(raw_spec_k) if raw_spec_k is not None else 0
            model_label = str(body.get("model") or entry.ollama_name())
            t0 = time.monotonic_ns()

            try:
                lease = self.server.scheduler.acquire(
                    client_id=self._client_id(),
                    est_cost=self._estimate_cost(prompt_text, max_tokens),
                    priority=priority,
                )
            except SchedulerError as exc:
                self._send_scheduler_error(exc, ollama=True)
                return

            with lease:
                sched_headers = self._scheduler_headers(lease)
                if not stream:
                    try:
                        res = sess.generate(
                            prompt_text=prompt_text,
                            max_tokens=max_tokens,
                            stop_strings=stop_strs,
                            spec_mode=spec_mode,
                            spec_k=spec_k,
                        )
                    except Exception as exc:
                        self._send_ollama_error(500, str(exc))
                        return
                    if use_structured:
                        blocks, _ = parse_output_to_structured(
                            res.text,
                            tool_schemas=tool_schemas,
                            prefilled_thinking=prefilled_thinking,
                            enable_tool_parsing=bool(tool_schemas),
                            family=family,
                        )
                        msg_obj, has_tc = blocks_to_ollama_message(blocks)
                        if (
                            not use_tools
                            and not has_tc
                            and not msg_obj.get("content")
                            and msg_obj.get("thinking")
                            and res.finish_reason == "stop"
                            and "</think>" not in res.text
                        ):
                            msg_obj = {"role": "assistant", "content": msg_obj["thinking"]}
                    else:
                        msg_obj = {"role": "assistant", "content": res.text}
                    metrics = res.to_dict()
                    metrics["queue_wait_ms"] = round(lease.queue_wait_ms, 2)
                    self._send_json(
                        200,
                        {
                            "model": model_label,
                            "created_at": _utc_iso_now(),
                            "message": msg_obj,
                            "done": True,
                            "done_reason": res.finish_reason,
                            **_ollama_timing_fields(res, time.monotonic_ns() - t0),
                            "harpq_metrics": metrics,
                        },
                        extra_headers=sched_headers,
                    )
                    return

                self.send_response(200)
                self._send_cors()
                for hk, hv in sched_headers.items():
                    self.send_header(hk, hv)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    final_res: GenerationResult | None = None
                    if use_structured:
                        parser = ToolCallStreamParser(
                            tool_schemas=tool_schemas,
                            prefilled_thinking=prefilled_thinking,
                            enable_tool_parsing=bool(tool_schemas),
                            family=family,
                        )

                        def _emit_ollama_events(ev_list: list[tuple[str, Any]]) -> None:
                            for kind, piece in ev_list:
                                if kind == "thinking" and piece:
                                    self._write_ndjson(
                                        {
                                            "model": model_label,
                                            "created_at": _utc_iso_now(),
                                            "message": {"role": "assistant", "content": "", "thinking": piece},
                                            "done": False,
                                        }
                                    )
                                elif kind == "text" and piece:
                                    self._write_ndjson(
                                        {
                                            "model": model_label,
                                            "created_at": _utc_iso_now(),
                                            "message": {"role": "assistant", "content": piece},
                                            "done": False,
                                        }
                                    )
                                elif kind == "tool_use":
                                    self._write_ndjson(
                                        {
                                            "model": model_label,
                                            "created_at": _utc_iso_now(),
                                            "message": {
                                                "role": "assistant",
                                                "content": "",
                                                "tool_calls": [
                                                    {"function": {"name": piece["name"], "arguments": piece["input"]}}
                                                ],
                                            },
                                            "done": False,
                                        }
                                    )

                        for delta, res in sess.generate_stream(
                            prompt_text=prompt_text,
                            max_tokens=max_tokens,
                            stop_strings=stop_strs,
                            spec_mode=spec_mode,
                            spec_k=spec_k,
                        ):
                            if delta:
                                _emit_ollama_events(parser.feed(delta))
                            if res is not None:
                                final_res = res
                        _emit_ollama_events(parser.flush())
                    else:
                        for delta, res in sess.generate_stream(
                            prompt_text=prompt_text,
                            max_tokens=max_tokens,
                            stop_strings=stop_strs,
                            spec_mode=spec_mode,
                            spec_k=spec_k,
                        ):
                            if delta:
                                self._write_ndjson(
                                    {
                                        "model": model_label,
                                        "created_at": _utc_iso_now(),
                                        "message": {"role": "assistant", "content": delta},
                                        "done": False,
                                    }
                                )
                            if res is not None:
                                final_res = res
                    if final_res is not None:
                        metrics = final_res.to_dict()
                        metrics["queue_wait_ms"] = round(lease.queue_wait_ms, 2)
                        self._write_ndjson(
                            {
                                "model": model_label,
                                "created_at": _utc_iso_now(),
                                "message": {"role": "assistant", "content": ""},
                                "done": True,
                                "done_reason": final_res.finish_reason,
                                **_ollama_timing_fields(final_res, time.monotonic_ns() - t0),
                                "harpq_metrics": metrics,
                            }
                        )
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as exc:
                    try:
                        self._write_ndjson({"error": str(exc), "done": True})
                    except (BrokenPipeError, ConnectionResetError):
                        return


def create_server(
    host: str,
    port: int,
    session: NativeEngineSession | SpeculativeEngineSession | MultiGpuReplicaSession | None = None,
    *,
    model_manager: ModelManager | None = None,
    served_model_name: str | None = None,
    api_key: str | None = None,
    scheduler_config: SchedulerConfig | None = None,
    default_max_tokens: int | None = None,
    auto_match_concurrency: bool = False,
) -> HarpqHttpServer:
    return HarpqHttpServer(
        (host, port),
        session,
        model_manager=model_manager,
        served_model_name=served_model_name,
        api_key=api_key,
        scheduler_config=scheduler_config,
        default_max_tokens=default_max_tokens,
        auto_match_concurrency=auto_match_concurrency,
    )
