"""Zero-dependency OpenAI/vLLM + Ollama-compatible HTTP server for HARP-Q streaming packs.

Uses Python's stdlib ``ThreadingHTTPServer`` (zero FastAPI/uvicorn dependency bloat,
minimal Host RSS) so the exact same warm GPU engine works as a drop-in backend for
OpenAI SDK, vLLM clients, Ollama clients, Open WebUI, LangChain, Continue.dev, and Cline.

Exposed endpoints:
  OpenAI / vLLM compatible:
    - ``GET/HEAD /health``
    - ``GET      /version``
    - ``GET      /metrics``               (Prometheus exposition text)
    - ``GET      /v1/models``
    - ``GET      /v1/models/{model_id}``
    - ``GET      /v1/harpq/telemetry``
    - ``GET/POST /v1/harpq/config``       (Live multi-user concurrency calibration)
    - ``POST     /v1/chat/completions``   (JSON & ``stream: true`` SSE)
    - ``POST     /v1/completions``        (JSON & ``stream: true`` SSE)
    - ``POST     /v1/async/chat/completions`` (``202 Accepted`` non-blocking job)
    - ``POST     /v1/async/completions``      (``202 Accepted`` non-blocking job)
    - ``GET      /v1/async/jobs``             (List async jobs & counts)
    - ``GET      /v1/async/jobs/{job_id}``    (Poll async job status / partial / result)
    - ``GET      /v1/async/jobs/{job_id}/stream`` (Live SSE tail + replay of async job)
    - ``DELETE   /v1/async/jobs/{job_id}``    (Cancel queued or running async job)
    - ``POST     /tokenize``              (vLLM tokenize prompt or messages)
    - ``POST     /detokenize``            (vLLM detokenize token IDs)

  Anthropic Messages API compatible (Claude Code / Anthropic SDK):
    - ``POST     /v1/messages``           (JSON & ``stream: true`` SSE with ``thinking`` + ``text`` blocks; supports ``?beta=true``)
    - ``POST     /v1/messages/count_tokens`` (Token counting for Anthropic messages)

  Ollama compatible:
    - ``GET/HEAD /``                      ("Ollama is running")
    - ``GET      /api/version``
    - ``GET      /api/tags``
    - ``GET      /api/ps``
    - ``POST     /api/show``
    - ``POST     /api/generate``          (NDJSON ``stream: true`` default, or JSON)
    - ``POST     /api/chat``              (NDJSON ``stream: true`` default, or JSON)
"""

from __future__ import annotations

import datetime
import hashlib
import json
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .engine_session import GenerationResult, MultiGpuReplicaSession, NativeEngineSession, SpeculativeEngineSession
from .scheduler import (
    AsyncJobManager,
    AsyncJobRecord,
    ExecutionLease,
    RequestScheduler,
    SchedulerConfig,
    SchedulerError,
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


def _extract_anthropic_blocks_text(content: Any) -> str:
    """Flatten Anthropic content (str or list of text/tool_use/tool_result blocks) into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if not isinstance(item, dict):
                continue
            btype = str(item.get("type", "text")).strip().lower()
            if btype == "text":
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
            elif btype == "thinking":
                # Skip historical thinking blocks in prior assistant turns to keep prompt compact
                continue
            elif btype == "tool_use":
                name = str(item.get("name", "tool"))
                t_in = item.get("input", {})
                parts.append(f"[Tool Call: {name}({json.dumps(t_in, ensure_ascii=False)})]")
            elif btype == "tool_result":
                tid = str(item.get("tool_use_id", ""))
                inner = _extract_anthropic_blocks_text(item.get("content"))
                parts.append(f"[Tool Result ({tid}): {inner}]" if tid else f"[Tool Result: {inner}]")
            elif btype == "image":
                parts.append("[Image]")
            elif isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(p for p in parts if p)
    return str(content)


def _normalize_anthropic_messages(body: dict[str, Any]) -> list[dict[str, str]]:
    """Convert an Anthropic /v1/messages payload into standard [{role, content}] chat messages."""
    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("'messages' must be a non-empty list of {role, content} objects")

    out: list[dict[str, str]] = []
    sys_parts: list[str] = []
    raw_sys = body.get("system")
    if raw_sys is not None:
        sys_txt = _extract_anthropic_blocks_text(raw_sys).strip()
        if sys_txt:
            sys_parts.append(sys_txt)

    raw_tools = body.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        tool_lines: list[str] = []
        for t in raw_tools[:32]:
            if isinstance(t, dict) and t.get("name"):
                desc = str(t.get("description", "")).strip()
                tool_lines.append(f"- {t['name']}: {desc[:180]}" if desc else f"- {t['name']}")
        if tool_lines:
            sys_parts.append("Available tools:\n" + "\n".join(tool_lines))

    if sys_parts:
        out.append({"role": "system", "content": "\n\n".join(sys_parts)})

    for msg in raw_messages:
        if not isinstance(msg, dict):
            raise ValueError("Each item in 'messages' must be an object")
        role = str(msg.get("role", "user")).strip() or "user"
        out.append({"role": role, "content": _extract_anthropic_blocks_text(msg.get("content"))})
    return out


def _split_think_to_anthropic_blocks(text: str) -> list[dict[str, Any]]:
    """Split model output containing <think>...</think> into Anthropic thinking + text content blocks."""
    open_tag = "<think>"
    close_tag = "</think>"
    stripped = text.lstrip()
    if stripped.startswith(open_tag):
        after_open = stripped[len(open_tag) :]
        close_idx = after_open.find(close_tag)
        if close_idx != -1:
            think_txt = after_open[:close_idx].strip()
            ans_txt = after_open[close_idx + len(close_tag) :].lstrip("\r\n")
            blocks: list[dict[str, Any]] = []
            if think_txt:
                blocks.append({"type": "thinking", "thinking": think_txt})
            blocks.append({"type": "text", "text": ans_txt})
            return blocks
        # Hit max_tokens while still inside <think>
        return [{"type": "thinking", "thinking": after_open.strip()}]
    return [{"type": "text", "text": text}]


class _AnthropicThinkStreamSplitter:
    """Incremental chunk splitter mapping <think>...</think> into ('thinking'|'text', delta) events."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._state = "start"  # start | thinking | text
        self._buf = ""
        self._strip_leading_nl = False

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        if not chunk:
            return []
        events: list[tuple[str, str]] = []
        if self._state == "start":
            self._buf += chunk
            # Ignore leading whitespace before deciding if <think> opens
            lstrip_buf = self._buf.lstrip()
            if not lstrip_buf:
                return events
            if lstrip_buf.startswith(self._OPEN):
                rem = lstrip_buf[len(self._OPEN) :]
                self._buf = ""
                self._state = "thinking"
                if rem:
                    events.extend(self.feed(rem))
                return events
            if self._OPEN.startswith(lstrip_buf):
                return events
            # Definitely plain text (no opening <think>)
            out = self._buf
            self._buf = ""
            self._state = "text"
            events.append(("text", out))
            return events

        if self._state == "thinking":
            self._buf += chunk
            idx = self._buf.find(self._CLOSE)
            if idx != -1:
                before = self._buf[:idx]
                after = self._buf[idx + len(self._CLOSE) :]
                self._buf = ""
                self._state = "text"
                self._strip_leading_nl = True
                if before:
                    events.append(("thinking", before))
                if after:
                    events.extend(self.feed(after))
                return events
            # Keep only the longest suffix that could start "</think>"
            hold = 0
            max_check = min(len(self._buf), len(self._CLOSE) - 1)
            for k in range(max_check, 0, -1):
                if self._CLOSE.startswith(self._buf[-k:]):
                    hold = k
                    break
            emit_len = len(self._buf) - hold
            if emit_len > 0:
                events.append(("thinking", self._buf[:emit_len]))
                self._buf = self._buf[emit_len:]
            return events

        # self._state == "text"
        if self._strip_leading_nl:
            chunk = chunk.lstrip("\r\n")
            if chunk:
                self._strip_leading_nl = False
        if chunk:
            events.append(("text", chunk))
        return events

    def flush(self) -> list[tuple[str, str]]:
        if not self._buf:
            return []
        out = self._buf
        self._buf = ""
        if self._state == "thinking":
            return [("thinking", out)]
        return [("text", out)]


def _map_anthropic_stop_reason(finish_reason: str) -> str:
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
    # Rough human parameter estimate from geometry (used for Ollama `details.parameter_size`)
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


class HarpqHttpServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        session: NativeEngineSession | SpeculativeEngineSession | MultiGpuReplicaSession,
        *,
        served_model_name: str | None = None,
        api_key: str | None = None,
        scheduler_config: SchedulerConfig | None = None,
        default_max_tokens: int | None = None,
    ) -> None:
        self.session = session
        self.model_id = (served_model_name or "").strip() or session.plan.pack_info.model_name
        self.api_key = (api_key or "").strip() or None
        self._explicit_default_max_tokens = int(default_max_tokens) if default_max_tokens and default_max_tokens > 0 else None
        self.created_at = int(time.time())
        self.created_iso = _utc_iso_now()
        pack = session.plan.pack_info
        digest_src = f"{self.model_id}:{pack.format}:{pack.disk_bytes}:{pack.n_layers}:{pack.hidden}"
        self.model_digest = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()

        tel = session.telemetry()
        hw_concurrent = (
            max(1, int(tel.get("active_replicas", tel.get("gpu_count", 1))))
            if tel.get("multi_gpu_strategy") == "replica"
            else 1
        )
        cfg = scheduler_config if scheduler_config is not None else SchedulerConfig(max_concurrent=hw_concurrent)
        self.scheduler = RequestScheduler(cfg, max_hw_concurrent=max(hw_concurrent, cfg.max_concurrent))
        self.async_jobs = AsyncJobManager(self.scheduler)
        super().__init__(server_address, _HarpqRequestHandler)

    def default_max_tokens(self) -> int:
        """Default generation budget when client omits max_tokens or sends Ollama num_predict=-1."""
        max_seq = max(1, int(getattr(self.session.plan, "max_seq", 4096) or 4096))
        cap = int(self.scheduler.config.max_tokens_cap)
        if self._explicit_default_max_tokens is not None:
            base = min(self._explicit_default_max_tokens, max_seq)
        elif cap > 0:
            base = min(cap, max_seq)
        else:
            base = min(262144, max_seq)
        return self.scheduler.clamp_max_tokens(max(1, base))

    def ollama_model_name(self) -> str:
        return self.model_id if ":" in self.model_id else f"{self.model_id}:latest"

    def ollama_model_details(self) -> dict[str, Any]:
        pack = self.session.plan.pack_info
        family = (
            getattr(self.session.tokenizer, "architecture", None)
            or pack.manifest.get("architecture")
            or pack.format.lower()
        )
        return {
            "parent_model": "",
            "format": "harpq",
            "family": str(family),
            "families": [str(family)],
            "parameter_size": _format_param_size(pack),
            "quantization_level": f"{pack.format}:{self.session.plan.engine_mode}",
        }

    def openai_model_object(self) -> dict[str, Any]:
        tel = self.session.telemetry()
        return {
            "id": self.model_id,
            "object": "model",
            "created": self.created_at,
            "owned_by": "harpq",
            "max_model_len": tel["max_seq"],
            "harpq": {
                "format": tel["format"],
                "engine_mode": tel["engine_mode"],
                "vram_budget_gb": tel["vram_budget_gb"],
                "max_seq": tel["max_seq"],
                "gpu_ids": tel.get("gpu_ids", []),
                "gpu_count": tel.get("gpu_count", 1),
                "multi_gpu_strategy": tel.get("multi_gpu_strategy", "single"),
                "gpu_vram_used_gb": tel["gpu_vram_used_gb"],
                "host_peak_rss_gb": tel["host_peak_rss_gb"],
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
            tel = self.server.session.telemetry()
            sched = self.server.scheduler.telemetry()
            self._send_json(
                200,
                {
                    "status": "ok" if tel["ready"] else "starting",
                    "model": self.server.model_id,
                    "format": tel["format"],
                    "engine_mode": tel["engine_mode"],
                    "gpu_ids": tel.get("gpu_ids", []),
                    "gpu_count": tel.get("gpu_count", 1),
                    "multi_gpu_strategy": tel.get("multi_gpu_strategy", "single"),
                    "gpu_vram_used_gb": tel["gpu_vram_used_gb"],
                    "host_peak_rss_gb": tel["host_peak_rss_gb"],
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
            self._send_json(200, {"object": "list", "data": [self.server.openai_model_object()]})
            return
        if path.startswith("/v1/models/"):
            req_id = urllib.parse.unquote(path[len("/v1/models/") :]).strip("/")
            valid_ids = {self.server.model_id, self.server.ollama_model_name(), "default"}
            if req_id in valid_ids:
                self._send_json(200, self.server.openai_model_object())
            else:
                self._send_error_json(404, f"Model '{req_id}' not found", "not_found_error")
            return
        if path == "/v1/harpq/telemetry":
            tel = dict(self.server.session.telemetry())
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

        allow_empty = path in ("/api/show",)
        try:
            body = self._read_json_body(allow_empty=allow_empty)
        except (ValueError, json.JSONDecodeError) as exc:
            if path.startswith("/api/"):
                self._send_ollama_error(400, f"Invalid JSON request body: {exc}")
            else:
                self._send_error_json(400, f"Invalid JSON request body: {exc}")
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
    # vLLM / Prometheus utility endpoints
    # ------------------------------------------------------------------
    def _handle_prometheus_metrics(self) -> None:
        tel = self.server.session.telemetry()
        sched = self.server.scheduler.telemetry()
        jobs = self.server.async_jobs.summary()
        last = tel.get("last_request") or {}
        model_lbl = self.server.model_id.replace("\\", "\\\\").replace('"', '\\"')
        fmt_lbl = str(tel["format"]).replace('"', '\\"')
        pol_lbl = str(sched["queue_policy"]).replace('"', '\\"')
        lines = [
            "# HELP harpq_gpu_vram_used_bytes Active GPU VRAM allocated by HARP-Q engine.",
            "# TYPE harpq_gpu_vram_used_bytes gauge",
            f'harpq_gpu_vram_used_bytes{{model="{model_lbl}",format="{fmt_lbl}"}} {tel["gpu_vram_used_gb"] * 1e9:.0f}',
            "# HELP harpq_host_peak_rss_bytes Peak Host RAM RSS of HARP-Q engine.",
            "# TYPE harpq_host_peak_rss_bytes gauge",
            f'harpq_host_peak_rss_bytes{{model="{model_lbl}",format="{fmt_lbl}"}} {tel["host_peak_rss_gb"] * 1e9:.0f}',
            "# HELP harpq_requests_total Total completed generation requests.",
            "# TYPE harpq_requests_total counter",
            f'harpq_requests_total{{model="{model_lbl}"}} {int(tel["total_requests"])}',
            "# HELP harpq_prompt_tokens_total Total processed prompt tokens.",
            "# TYPE harpq_prompt_tokens_total counter",
            f'harpq_prompt_tokens_total{{model="{model_lbl}"}} {int(tel["total_prompt_tokens"])}',
            "# HELP harpq_generation_tokens_total Total generated completion tokens.",
            "# TYPE harpq_generation_tokens_total counter",
            f'harpq_generation_tokens_total{{model="{model_lbl}"}} {int(tel["total_completion_tokens"])}',
            "# HELP harpq_last_decode_tokens_per_second Decode speed of last request (tok/s).",
            "# TYPE harpq_last_decode_tokens_per_second gauge",
            f'harpq_last_decode_tokens_per_second{{model="{model_lbl}"}} {float(last.get("steady_tok_s", 0.0)):.4f}',
            "# HELP harpq_gpu_count Active GPUs allocated by HARP-Q engine.",
            "# TYPE harpq_gpu_count gauge",
            f'harpq_gpu_count{{model="{model_lbl}",strategy="{tel.get("multi_gpu_strategy", "single")}"}} {int(tel.get("gpu_count", 1))}',
            "# HELP harpq_last_ttft_seconds Time to first token of last request (seconds).",
            "# TYPE harpq_last_ttft_seconds gauge",
            f'harpq_last_ttft_seconds{{model="{model_lbl}"}} {float(last.get("ttft_ms", 0.0)) / 1000.0:.6f}',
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

    def _handle_vllm_tokenize(self, body: dict[str, Any]) -> None:
        tok = self.server.session.tokenizer
        add_special = body.get("add_special_tokens")
        if "messages" in body:
            try:
                msgs = _normalize_messages(body["messages"])
            except ValueError as exc:
                self._send_error_json(400, str(exc))
                return
            text = tok.format_chat_prompt(msgs)
        elif isinstance(body.get("prompt"), str):
            text = body["prompt"]
        else:
            self._send_error_json(400, "Provide either 'prompt' (string) or 'messages' (list)")
            return
        ids = tok.encode(text, add_bos=bool(add_special) if add_special is not None else None)
        self._send_json(
            200,
            {
                "count": len(ids),
                "max_model_len": self.server.session.plan.max_seq,
                "tokens": ids,
            },
        )

    def _handle_vllm_detokenize(self, body: dict[str, Any]) -> None:
        tokens = body.get("tokens")
        if not isinstance(tokens, list) or not all(isinstance(t, int) for t in tokens):
            self._send_error_json(400, "'tokens' must be a list of integer token IDs")
            return
        text = self.server.session.tokenizer.decode(tokens, skip_special_tokens=False)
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

        try:
            max_tokens = _resolve_max_tokens(body, default=self.server.default_max_tokens())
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
        fingerprint = f"fp_harpq_{self.server.session.plan.pack_info.format.lower()}"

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
                    res = self.server.session.generate(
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
                        "model": self.server.model_id,
                        "system_fingerprint": fingerprint,
                        "choices": [
                            {
                                "index": 0,
                                "text": res.text,
                                "logprobs": None,
                                "finish_reason": res.finish_reason,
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
                final_res: GenerationResult | None = None
                for delta, res in self.server.session.generate_stream(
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
                                "model": self.server.model_id,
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
                            "model": self.server.model_id,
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
        try:
            messages = _normalize_messages(body.get("messages"))
            max_tokens = _resolve_max_tokens(body, default=self.server.default_max_tokens())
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
        prompt_text = self.server.session.tokenizer.format_chat_prompt(messages)
        chat_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        fingerprint = f"fp_harpq_{self.server.session.plan.pack_info.format.lower()}"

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
                    res = self.server.session.generate(
                        prompt_text=prompt_text,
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
                        "id": chat_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": self.server.model_id,
                        "system_fingerprint": fingerprint,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": res.text},
                                "logprobs": None,
                                "finish_reason": res.finish_reason,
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
                        "model": self.server.model_id,
                        "system_fingerprint": fingerprint,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "logprobs": None, "finish_reason": None}],
                    }
                )
                final_res: GenerationResult | None = None
                for delta, res in self.server.session.generate_stream(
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
                                "model": self.server.model_id,
                                "system_fingerprint": fingerprint,
                                "choices": [{"index": 0, "delta": {"content": delta}, "logprobs": None, "finish_reason": None}],
                            }
                        )
                    if res is not None:
                        final_res = res
                if final_res is not None:
                    metrics = final_res.to_dict()
                    metrics["queue_wait_ms"] = round(lease.queue_wait_ms, 2)
                    self._write_sse(
                        {
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": self.server.model_id,
                            "system_fingerprint": fingerprint,
                            "choices": [{"index": 0, "delta": {}, "logprobs": None, "finish_reason": final_res.finish_reason}],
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

        try:
            max_tokens = _resolve_max_tokens(body, default=self.server.default_max_tokens())
            priority = _parse_priority(body)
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
        fingerprint = f"fp_harpq_{self.server.session.plan.pack_info.format.lower()}"
        session = self.server.session
        async_jobs = self.server.async_jobs
        model_id = self.server.model_id

        def _runner(rec: AsyncJobRecord, lease: ExecutionLease) -> dict[str, Any]:
            final_res: GenerationResult | None = None
            chunks: list[str] = []
            for delta, res in session.generate_stream(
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
        try:
            messages = _normalize_messages(body.get("messages"))
            max_tokens = _resolve_max_tokens(body, default=self.server.default_max_tokens())
            priority = _parse_priority(body)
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
        prompt_text = self.server.session.tokenizer.format_chat_prompt(messages)
        chat_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        fingerprint = f"fp_harpq_{self.server.session.plan.pack_info.format.lower()}"
        session = self.server.session
        async_jobs = self.server.async_jobs
        model_id = self.server.model_id

        def _runner(rec: AsyncJobRecord, lease: ExecutionLease) -> dict[str, Any]:
            final_res: GenerationResult | None = None
            chunks: list[str] = []
            for delta, res in session.generate_stream(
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
            finish_reason = final_res.finish_reason if final_res is not None else "stop"
            metrics = final_res.to_dict() if final_res is not None else {}
            metrics["queue_wait_ms"] = round(lease.queue_wait_ms, 2)
            return {
                "id": chat_id,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "system_fingerprint": fingerprint,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "logprobs": None,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_toks + comp_toks,
                },
                "harpq_metrics": metrics,
            }

        try:
            rec = async_jobs.submit(
                kind="chat_completion",
                model=model_id,
                client_id=self._client_id(),
                est_cost=self._estimate_cost(prompt_text, max_tokens),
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
        try:
            messages = _normalize_anthropic_messages(body)
        except ValueError as exc:
            self._send_anthropic_error(400, str(exc))
            return
        tok = self.server.session.tokenizer
        prompt_text = tok.format_chat_prompt(messages)
        ids = tok.encode(prompt_text)
        self._send_json(200, {"input_tokens": len(ids)})

    def _handle_anthropic_messages(self, body: dict[str, Any]) -> None:
        try:
            messages = _normalize_anthropic_messages(body)
            max_tokens = _resolve_max_tokens(body, default=self.server.default_max_tokens())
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
        tok = self.server.session.tokenizer
        prompt_text = tok.format_chat_prompt(messages)
        msg_id = f"msg_{uuid.uuid4().hex[:24]}"
        resp_model = str(body.get("model") or self.server.model_id)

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
                    res = self.server.session.generate(
                        prompt_text=prompt_text,
                        max_tokens=max_tokens,
                        stop_strings=stop_strs,
                        spec_mode=spec_mode,
                        spec_k=spec_k,
                    )
                except Exception as exc:
                    self._send_anthropic_error(500, str(exc), "api_error")
                    return
                metrics = res.to_dict()
                metrics["queue_wait_ms"] = round(lease.queue_wait_ms, 2)
                self._send_json(
                    200,
                    {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": resp_model,
                        "content": _split_think_to_anthropic_blocks(res.text),
                        "stop_reason": _map_anthropic_stop_reason(res.finish_reason),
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
                splitter = _AnthropicThinkStreamSplitter()
                block_index = -1
                active_block_type: str | None = None

                def _emit_events(ev_list: list[tuple[str, str]]) -> None:
                    nonlocal block_index, active_block_type
                    for kind, piece in ev_list:
                        if not piece:
                            continue
                        if active_block_type != kind:
                            if active_block_type is not None:
                                self._write_sse_event(
                                    "content_block_stop",
                                    {"type": "content_block_stop", "index": block_index},
                                )
                            block_index += 1
                            active_block_type = kind
                            if kind == "thinking":
                                cb = {"type": "thinking", "thinking": ""}
                            else:
                                cb = {"type": "text", "text": ""}
                            self._write_sse_event(
                                "content_block_start",
                                {"type": "content_block_start", "index": block_index, "content_block": cb},
                            )
                        if kind == "thinking":
                            delta_obj = {"type": "thinking_delta", "thinking": piece}
                        else:
                            delta_obj = {"type": "text_delta", "text": piece}
                        self._write_sse_event(
                            "content_block_delta",
                            {"type": "content_block_delta", "index": block_index, "delta": delta_obj},
                        )

                final_res: GenerationResult | None = None
                for delta, res in self.server.session.generate_stream(
                    prompt_text=prompt_text,
                    max_tokens=max_tokens,
                    stop_strings=stop_strs,
                    spec_mode=spec_mode,
                    spec_k=spec_k,
                ):
                    if delta:
                        _emit_events(splitter.feed(delta))
                    if res is not None:
                        final_res = res

                _emit_events(splitter.flush())
                if active_block_type is not None:
                    self._write_sse_event(
                        "content_block_stop",
                        {"type": "content_block_stop", "index": block_index},
                    )
                else:
                    self._write_sse_event(
                        "content_block_start",
                        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                    )
                    self._write_sse_event(
                        "content_block_stop",
                        {"type": "content_block_stop", "index": 0},
                    )

                stop_reason = _map_anthropic_stop_reason(final_res.finish_reason) if final_res is not None else "end_turn"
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
        pack = self.server.session.plan.pack_info
        name = self.server.ollama_model_name()
        self._send_json(
            200,
            {
                "models": [
                    {
                        "name": name,
                        "model": name,
                        "modified_at": self.server.created_iso,
                        "size": pack.disk_bytes,
                        "digest": self.server.model_digest,
                        "details": self.server.ollama_model_details(),
                    }
                ]
            },
        )

    def _handle_ollama_ps(self) -> None:
        tel = self.server.session.telemetry()
        pack = self.server.session.plan.pack_info
        name = self.server.ollama_model_name()
        expires = (
            datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=24)
        ).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        models = []
        if tel["ready"]:
            models.append(
                {
                    "name": name,
                    "model": name,
                    "size": pack.disk_bytes,
                    "digest": self.server.model_digest,
                    "details": self.server.ollama_model_details(),
                    "expires_at": expires,
                    "size_vram": int(tel["gpu_vram_used_gb"] * (1024**3)),
                }
            )
        self._send_json(200, {"models": models})

    def _handle_ollama_show(self, body: dict[str, Any]) -> None:
        tel = self.server.session.telemetry()
        pack = self.server.session.plan.pack_info
        details = self.server.ollama_model_details()
        arch = details["family"]
        self._send_json(
            200,
            {
                "modelfile": f"FROM {pack.pack_dir}\n",
                "parameters": f"num_ctx {tel['max_seq']}\n",
                "template": self.server.session.tokenizer.detect_chat_style(),
                "details": details,
                "model_info": {
                    "general.architecture": arch,
                    "general.file_type": pack.format,
                    f"{arch}.context_length": tel["max_seq"],
                    f"{arch}.block_count": pack.n_layers,
                    f"{arch}.embedding_length": pack.hidden,
                    "harpq.format": pack.format,
                    "harpq.engine_mode": tel["engine_mode"],
                    "harpq.gpu_vram_used_gb": tel["gpu_vram_used_gb"],
                    "harpq.host_peak_rss_gb": tel["host_peak_rss_gb"],
                },
            },
        )

    def _handle_ollama_generate(self, body: dict[str, Any]) -> None:
        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            self._send_ollama_error(400, "'prompt' must be a string")
            return
        # Ollama allows empty prompt as a warm-load ping (keep_alive)
        if not prompt:
            self._send_json(
                200,
                {
                    "model": body.get("model") or self.server.ollama_model_name(),
                    "created_at": _utc_iso_now(),
                    "response": "",
                    "done": True,
                    "done_reason": "load",
                },
            )
            return

        options = body.get("options") if isinstance(body.get("options"), dict) else {}
        try:
            max_tokens = _resolve_max_tokens(body, default=self.server.default_max_tokens())
            priority = _parse_priority(body)
        except ValueError as exc:
            self._send_ollama_error(400, str(exc))
            return

        max_tokens = self.server.scheduler.clamp_max_tokens(max_tokens)
        # Ollama defaults stream=True when omitted
        stream = bool(body.get("stream", True))
        raw_mode = bool(body.get("raw", False))
        system_prompt = body.get("system")
        if not raw_mode and isinstance(system_prompt, str) and system_prompt.strip():
            prompt_text = self.server.session.tokenizer.format_chat_prompt(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ]
            )
        else:
            prompt_text = prompt

        stop_strs = _normalize_stop_strings(body.get("stop") or options.get("stop"))
        spec_mode = str(body.get("spec_mode", "default"))
        raw_spec_k = body.get("spec_k")
        spec_k = int(raw_spec_k) if raw_spec_k is not None else 0
        model_label = str(body.get("model") or self.server.ollama_model_name())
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
                    res = self.server.session.generate(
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
                for delta, res in self.server.session.generate_stream(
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
            # Ollama warm-load ping when messages=[]
            self._send_json(
                200,
                {
                    "model": str(body.get("model") or self.server.ollama_model_name()),
                    "created_at": _utc_iso_now(),
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "done_reason": "load",
                },
            )
            return

        options = body.get("options") if isinstance(body.get("options"), dict) else {}
        try:
            messages = _normalize_messages(raw_messages)
            max_tokens = _resolve_max_tokens(body, default=self.server.default_max_tokens())
            priority = _parse_priority(body)
        except ValueError as exc:
            self._send_ollama_error(400, str(exc))
            return

        max_tokens = self.server.scheduler.clamp_max_tokens(max_tokens)
        # Ollama defaults stream=True when omitted
        stream = bool(body.get("stream", True))
        stop_strs = _normalize_stop_strings(body.get("stop") or options.get("stop"))
        spec_mode = str(body.get("spec_mode", "default"))
        raw_spec_k = body.get("spec_k")
        spec_k = int(raw_spec_k) if raw_spec_k is not None else 0
        prompt_text = self.server.session.tokenizer.format_chat_prompt(messages)
        model_label = str(body.get("model") or self.server.ollama_model_name())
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
                    res = self.server.session.generate(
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
                self._send_json(
                    200,
                    {
                        "model": model_label,
                        "created_at": _utc_iso_now(),
                        "message": {"role": "assistant", "content": res.text},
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
                for delta, res in self.server.session.generate_stream(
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
    session: NativeEngineSession | SpeculativeEngineSession | MultiGpuReplicaSession,
    *,
    served_model_name: str | None = None,
    api_key: str | None = None,
    scheduler_config: SchedulerConfig | None = None,
    default_max_tokens: int | None = None,
) -> HarpqHttpServer:
    return HarpqHttpServer(
        (host, port),
        session,
        served_model_name=served_model_name,
        api_key=api_key,
        scheduler_config=scheduler_config,
        default_max_tokens=default_max_tokens,
    )
