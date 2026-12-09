"""Zero-dependency OpenAI-compatible HTTP/SSE server for HARP-Q small-PC streaming packs.

Uses Python's stdlib ``ThreadingHTTPServer`` (zero FastAPI/uvicorn dependency bloat,
minimal Host RSS) to expose:
  - ``GET  /health``
  - ``GET  /v1/models``
  - ``GET  /v1/harpq/telemetry``
  - ``POST /v1/completions``       (JSON and ``stream: true`` SSE)
  - ``POST /v1/chat/completions``  (JSON and ``stream: true`` SSE)
"""

from __future__ import annotations

import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .engine_session import GenerationResult, NativeEngineSession


def _normalize_stop_strings(raw_stop: Any) -> list[str]:
    if raw_stop is None:
        return []
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else []
    if isinstance(raw_stop, list):
        return [str(s) for s in raw_stop if isinstance(s, str) and s]
    return []


class HarpqHttpServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], session: NativeEngineSession) -> None:
        self.session = session
        self.model_id = session.plan.pack_info.model_name
        super().__init__(server_address, _HarpqRequestHandler)


class _HarpqRequestHandler(BaseHTTPRequestHandler):
    server: HarpqHttpServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: object) -> None:
        # Suppress default noisy per-request stderr logs unless explicitly enabled.
        return

    def _send_cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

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

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 16 * 1024 * 1024:
            raise ValueError(f"Invalid Content-Length: {length}")
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors()
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/health":
            tel = self.server.session.telemetry()
            self._send_json(
                200,
                {
                    "status": "ok" if tel["ready"] else "starting",
                    "model": self.server.model_id,
                    "format": tel["format"],
                    "engine_mode": tel["engine_mode"],
                    "gpu_vram_used_gb": tel["gpu_vram_used_gb"],
                    "host_peak_rss_gb": tel["host_peak_rss_gb"],
                },
            )
            return

        if path == "/v1/models":
            tel = self.server.session.telemetry()
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.server.model_id,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "harpq",
                            "harpq": {
                                "format": tel["format"],
                                "engine_mode": tel["engine_mode"],
                                "vram_budget_gb": tel["vram_budget_gb"],
                                "max_seq": tel["max_seq"],
                                "gpu_vram_used_gb": tel["gpu_vram_used_gb"],
                                "host_peak_rss_gb": tel["host_peak_rss_gb"],
                            },
                        }
                    ],
                },
            )
            return

        if path == "/v1/harpq/telemetry":
            self._send_json(200, self.server.session.telemetry())
            return

        self._send_error_json(404, f"Unknown endpoint: {path}", "not_found_error")

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_error_json(400, f"Invalid JSON request body: {exc}")
            return

        if path == "/v1/completions":
            self._handle_completions(body)
            return
        if path == "/v1/chat/completions":
            self._handle_chat_completions(body)
            return
        self._send_error_json(404, f"Unknown endpoint: {path}", "not_found_error")

    def _write_sse(self, obj: dict[str, Any] | str) -> None:
        if isinstance(obj, str):
            chunk = f"data: {obj}\n\n".encode("utf-8")
        else:
            chunk = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
        self.wfile.write(chunk)
        self.wfile.flush()

    def _handle_completions(self, body: dict[str, Any]) -> None:
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            self._send_error_json(400, "'prompt' must be a non-empty string")
            return
        max_tokens = int(body.get("max_tokens", 128))
        stream = bool(body.get("stream", False))
        spec_mode = str(body.get("spec_mode", "default"))
        raw_spec_k = body.get("spec_k")
        spec_k = int(raw_spec_k) if raw_spec_k is not None else 0
        stop_strs = _normalize_stop_strings(body.get("stop"))
        comp_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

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
                    "choices": [
                        {
                            "index": 0,
                            "text": res.text,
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
                            "choices": [{"index": 0, "text": delta, "finish_reason": None}],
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
                        "choices": [{"index": 0, "text": "", "finish_reason": final_res.finish_reason}],
                        "usage": {
                            "prompt_tokens": final_res.prompt_tokens,
                            "completion_tokens": final_res.completion_tokens,
                            "total_tokens": final_res.prompt_tokens + final_res.completion_tokens,
                        },
                        "harpq_metrics": final_res.to_dict(),
                    }
                )
            self._write_sse("[DONE]")
        except Exception as exc:
            self._write_sse({"error": {"message": str(exc), "type": "engine_error"}})

    def _handle_chat_completions(self, body: dict[str, Any]) -> None:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_error_json(400, "'messages' must be a non-empty list of {role, content} objects")
            return
        max_tokens = int(body.get("max_tokens", 256))
        stream = bool(body.get("stream", False))
        spec_mode = str(body.get("spec_mode", "default"))
        raw_spec_k = body.get("spec_k")
        spec_k = int(raw_spec_k) if raw_spec_k is not None else 0
        stop_strs = _normalize_stop_strings(body.get("stop"))
        prompt_text = self.server.session.tokenizer.format_chat_prompt(messages)
        chat_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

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
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": res.text},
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
            # First OpenAI SSE delta announces assistant role
            self._write_sse(
                {
                    "id": chat_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": self.server.model_id,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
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
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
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
                        "choices": [{"index": 0, "delta": {}, "finish_reason": final_res.finish_reason}],
                        "usage": {
                            "prompt_tokens": final_res.prompt_tokens,
                            "completion_tokens": final_res.completion_tokens,
                            "total_tokens": final_res.prompt_tokens + final_res.completion_tokens,
                        },
                        "harpq_metrics": final_res.to_dict(),
                    }
                )
            self._write_sse("[DONE]")
        except Exception as exc:
            self._write_sse({"error": {"message": str(exc), "type": "engine_error"}})


def create_server(host: str, port: int, session: NativeEngineSession) -> HarpqHttpServer:
    return HarpqHttpServer((host, port), session)
