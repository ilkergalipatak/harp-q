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
    - ``POST     /v1/chat/completions``   (JSON & ``stream: true`` SSE)
    - ``POST     /v1/completions``        (JSON & ``stream: true`` SSE)
    - ``POST     /tokenize``              (vLLM tokenize prompt or messages)
    - ``POST     /detokenize``            (vLLM detokenize token IDs)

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
    ) -> None:
        self.session = session
        self.model_id = (served_model_name or "").strip() or session.plan.pack_info.model_name
        self.api_key = (api_key or "").strip() or None
        self.created_at = int(time.time())
        self.created_iso = _utc_iso_now()
        pack = session.plan.pack_info
        digest_src = f"{self.model_id}:{pack.format}:{pack.disk_bytes}:{pack.n_layers}:{pack.hidden}"
        self.model_digest = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()
        super().__init__(server_address, _HarpqRequestHandler)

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
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS")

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

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(status)
        self._send_cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str, err_type: str = "invalid_request_error") -> None:
        self._send_json(status, {"error": {"message": message, "type": err_type}})

    def _send_ollama_error(self, status: int, message: str) -> None:
        self._send_json(status, {"error": message})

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
            self._send_json(200, self.server.session.telemetry())
            return
        if path == "/api/tags":
            self._handle_ollama_tags()
            return
        if path == "/api/ps":
            self._handle_ollama_ps()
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

    def _write_ndjson(self, obj: dict[str, Any]) -> None:
        chunk = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        self.wfile.write(chunk)
        self.wfile.flush()

    # ------------------------------------------------------------------
    # vLLM / Prometheus utility endpoints
    # ------------------------------------------------------------------
    def _handle_prometheus_metrics(self) -> None:
        tel = self.server.session.telemetry()
        last = tel.get("last_request") or {}
        model_lbl = self.server.model_id.replace("\\", "\\\\").replace('"', '\\"')
        fmt_lbl = str(tel["format"]).replace('"', '\\"')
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
        ]
        self._send_text(200, "\n".join(lines) + "\n", content_type="text/plain; version=0.0.4; charset=utf-8")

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
            max_tokens = _resolve_max_tokens(body, default=128)
        except ValueError as exc:
            self._send_error_json(400, str(exc))
            return
        stream = bool(body.get("stream", False))
        spec_mode = str(body.get("spec_mode", "default"))
        raw_spec_k = body.get("spec_k")
        spec_k = int(raw_spec_k) if raw_spec_k is not None else 0
        stop_strs = _normalize_stop_strings(body.get("stop"))
        comp_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        fingerprint = f"fp_harpq_{self.server.session.plan.pack_info.format.lower()}"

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
                    "harpq_metrics": res.to_dict(),
                },
            )
            return

        self.send_response(200)
        self._send_cors()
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
                        "harpq_metrics": final_res.to_dict(),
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
            max_tokens = _resolve_max_tokens(body, default=256)
        except ValueError as exc:
            self._send_error_json(400, str(exc))
            return

        stream = bool(body.get("stream", False))
        spec_mode = str(body.get("spec_mode", "default"))
        raw_spec_k = body.get("spec_k")
        spec_k = int(raw_spec_k) if raw_spec_k is not None else 0
        stop_strs = _normalize_stop_strings(body.get("stop"))
        prompt_text = self.server.session.tokenizer.format_chat_prompt(messages)
        chat_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        fingerprint = f"fp_harpq_{self.server.session.plan.pack_info.format.lower()}"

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
                    "harpq_metrics": res.to_dict(),
                },
            )
            return

        self.send_response(200)
        self._send_cors()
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
                        "harpq_metrics": final_res.to_dict(),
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
            max_tokens = _resolve_max_tokens(body, default=256)
        except ValueError as exc:
            self._send_ollama_error(400, str(exc))
            return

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
            payload: dict[str, Any] = {
                "model": model_label,
                "created_at": _utc_iso_now(),
                "response": res.text,
                "done": True,
                "done_reason": res.finish_reason,
                **_ollama_timing_fields(res, time.monotonic_ns() - t0),
                "harpq_metrics": res.to_dict(),
            }
            self._send_json(200, payload)
            return

        self.send_response(200)
        self._send_cors()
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
                self._write_ndjson(
                    {
                        "model": model_label,
                        "created_at": _utc_iso_now(),
                        "response": "",
                        "done": True,
                        "done_reason": final_res.finish_reason,
                        **_ollama_timing_fields(final_res, time.monotonic_ns() - t0),
                        "harpq_metrics": final_res.to_dict(),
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
            max_tokens = _resolve_max_tokens(body, default=256)
        except ValueError as exc:
            self._send_ollama_error(400, str(exc))
            return

        # Ollama defaults stream=True when omitted
        stream = bool(body.get("stream", True))
        stop_strs = _normalize_stop_strings(body.get("stop") or options.get("stop"))
        spec_mode = str(body.get("spec_mode", "default"))
        raw_spec_k = body.get("spec_k")
        spec_k = int(raw_spec_k) if raw_spec_k is not None else 0
        prompt_text = self.server.session.tokenizer.format_chat_prompt(messages)
        model_label = str(body.get("model") or self.server.ollama_model_name())
        t0 = time.monotonic_ns()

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
            self._send_json(
                200,
                {
                    "model": model_label,
                    "created_at": _utc_iso_now(),
                    "message": {"role": "assistant", "content": res.text},
                    "done": True,
                    "done_reason": res.finish_reason,
                    **_ollama_timing_fields(res, time.monotonic_ns() - t0),
                    "harpq_metrics": res.to_dict(),
                },
            )
            return

        self.send_response(200)
        self._send_cors()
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
                self._write_ndjson(
                    {
                        "model": model_label,
                        "created_at": _utc_iso_now(),
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                        "done_reason": final_res.finish_reason,
                        **_ollama_timing_fields(final_res, time.monotonic_ns() - t0),
                        "harpq_metrics": final_res.to_dict(),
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
) -> HarpqHttpServer:
    return HarpqHttpServer(
        (host, port),
        session,
        served_model_name=served_model_name,
        api_key=api_key,
    )
