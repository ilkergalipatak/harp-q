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
import re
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


_XML_FN_RE = re.compile(r"<function=([^\r\n>]+)>([\s\S]*?)(?:</function>|$)")
_XML_PARAM_RE = re.compile(r"<parameter=([^\r\n>]+)>([\s\S]*?)</parameter>")


def _render_qwen4_tool_call_xml(name: str, arguments: Any) -> str:
    """Format a tool call in Qwen4's exact native <tool_call><function=...><parameter=...> syntax."""
    parts = [f"<tool_call>\n<function={name}>\n"]
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
            if isinstance(parsed, dict):
                arguments = parsed
        except (ValueError, TypeError):
            pass
    if isinstance(arguments, dict):
        for arg_name, arg_val in arguments.items():
            val_str = arg_val if isinstance(arg_val, str) else json.dumps(arg_val, ensure_ascii=False)
            parts.append(f"<parameter={arg_name}>\n{val_str}\n</parameter>\n")
    parts.append("</function>\n</tool_call>")
    return "".join(parts)


def _extract_tool_schemas(raw_tools: Any) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Normalize Anthropic or OpenAI tool definitions into Qwen4 OpenAI-function dicts + name->schema map."""
    if not isinstance(raw_tools, list) or not raw_tools:
        return [], {}
    normalized: list[dict[str, Any]] = []
    schemas: dict[str, dict[str, Any]] = {}
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function" and isinstance(item.get("function"), dict):
            fn = item["function"]
            name = str(fn.get("name", "")).strip()
            if not name:
                continue
            params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {"type": "object", "properties": {}}
            fn_entry: dict[str, Any] = {"name": name, "parameters": params}
            if fn.get("description") is not None:
                fn_entry["description"] = str(fn["description"])
            normalized.append({"type": "function", "function": fn_entry})
            schemas[name] = params
        elif item.get("name"):
            name = str(item["name"]).strip()
            if not name:
                continue
            raw_schema = item.get("input_schema") if isinstance(item.get("input_schema"), dict) else item.get("parameters")
            params = raw_schema if isinstance(raw_schema, dict) else {"type": "object", "properties": {}}
            fn_entry = {"name": name, "parameters": params}
            if item.get("description") is not None:
                fn_entry["description"] = str(item["description"])
            normalized.append({"type": "function", "function": fn_entry})
            schemas[name] = params
    return normalized, schemas


def _render_qwen4_tools_section(normalized_tools: list[dict[str, Any]], tool_choice: Any = None) -> str:
    """Render Qwen4's official trained # Tools + <tools>...</tools> + <tool_call> format block."""
    if not normalized_tools:
        return ""
    lines = [
        "# Tools",
        "",
        "You may call one or more functions to assist with the user query.",
        "",
        "You are provided with function signatures within <tools></tools> XML tags:",
        "<tools>",
    ]
    for tool in normalized_tools:
        lines.append(json.dumps(tool, ensure_ascii=False))
    lines.append("</tools>")
    lines.append("")
    lines.append("If you choose to call a function, use exactly this format:")
    lines.append("<tool_call>")
    lines.append("<function={function-name}>")
    lines.append("<parameter={parameter-name}>")
    lines.append("{parameter-value}")
    lines.append("</parameter>")
    lines.append("</function>")
    lines.append("</tool_call>")
    if isinstance(tool_choice, dict):
        ctype = str(tool_choice.get("type", "")).strip().lower()
        if ctype == "tool" and tool_choice.get("name"):
            lines.append("")
            lines.append(
                f"You MUST invoke the function `{tool_choice['name']}` in this response using the <tool_call> format."
            )
        elif ctype in ("any", "required"):
            lines.append("")
            lines.append("You MUST invoke at least one of the provided functions using the <tool_call> format.")
        elif ctype == "function" and isinstance(tool_choice.get("function"), dict) and tool_choice["function"].get("name"):
            lines.append("")
            lines.append(
                f"You MUST invoke the function `{tool_choice['function']['name']}` in this response using the <tool_call> format."
            )
    elif isinstance(tool_choice, str) and tool_choice.strip().lower() == "required":
        lines.append("")
        lines.append("You MUST invoke at least one of the provided functions using the <tool_call> format.")
    return "\n".join(lines)


def _strip_single_edge_newline(val: str) -> str:
    if val.startswith("\r\n"):
        val = val[2:]
    elif val.startswith("\n"):
        val = val[1:]
    if val.endswith("\r\n"):
        val = val[:-2]
    elif val.endswith("\n"):
        val = val[:-1]
    return val


def _schema_expected_types(prop_schema: dict[str, Any]) -> set[str]:
    types: set[str] = set()
    t = prop_schema.get("type")
    if isinstance(t, str):
        types.add(t.lower())
    elif isinstance(t, list):
        for x in t:
            if isinstance(x, str):
                types.add(x.lower())
    for key in ("anyOf", "oneOf"):
        alts = prop_schema.get(key)
        if isinstance(alts, list):
            for alt in alts:
                if isinstance(alt, dict) and isinstance(alt.get("type"), str):
                    types.add(alt["type"].lower())
    return types


def _coerce_tool_param_value(raw_val: str, prop_schema: dict[str, Any] | None) -> Any:
    val = _strip_single_edge_newline(raw_val)
    expected = _schema_expected_types(prop_schema) if isinstance(prop_schema, dict) else set()
    # Keep string-typed parameters strictly as strings so numeric/boolean-looking strings stay valid
    if expected and expected <= {"string", "null"}:
        if "null" in expected and val.strip() == "null":
            return None
        return val
    stripped = val.strip()
    if expected & {"integer", "number", "boolean", "array", "object"}:
        try:
            return json.loads(stripped)
        except (ValueError, TypeError):
            return val
    # No explicit schema hint: parse clear JSON structures/booleans/null/numbers safely
    if stripped in ("true", "false", "null") or (stripped.startswith(("{", "[")) and stripped.endswith(("}", "]"))):
        try:
            return json.loads(stripped)
        except (ValueError, TypeError):
            return val
    return val


def _parse_tool_call_inner(inner: str, tool_schemas: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
    """Parse inner text of <tool_call>...</tool_call> in either Qwen4 XML or JSON format."""
    text = inner.strip()
    if not text:
        return None
    # 1. Qwen4 native XML: <function=Name><parameter=k>v</parameter></function>
    m_fn = _XML_FN_RE.search(text)
    if m_fn is not None:
        fn_name = m_fn.group(1).strip()
        fn_body = m_fn.group(2)
        if not fn_name:
            return None
        props = (tool_schemas.get(fn_name) or {}).get("properties")
        prop_map = props if isinstance(props, dict) else {}
        args: dict[str, Any] = {}
        for pm in _XML_PARAM_RE.finditer(fn_body):
            pname = pm.group(1).strip()
            pval = pm.group(2)
            args[pname] = _coerce_tool_param_value(pval, prop_map.get(pname))
        return fn_name, args

    # 2. JSON fallback: {"name": "...", "arguments": {...}}
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except (ValueError, TypeError):
            return None
        if isinstance(obj, dict) and obj.get("name"):
            fn_name = str(obj["name"]).strip()
            raw_args = obj.get("arguments", obj.get("input", {}))
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except (ValueError, TypeError):
                    raw_args = {}
            return fn_name, (raw_args if isinstance(raw_args, dict) else {})
    return None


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
                continue
            elif btype == "tool_use":
                name = str(item.get("name", "tool"))
                parts.append(_render_qwen4_tool_call_xml(name, item.get("input", {})))
            elif btype == "tool_result":
                inner = _extract_anthropic_blocks_text(item.get("content"))
                if item.get("is_error"):
                    inner = f"[Error] {inner}"
                parts.append(inner)
            elif btype == "image":
                parts.append("[Image]")
            elif isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(p for p in parts if p)
    return str(content)


def _build_anthropic_prompt(
    body: dict[str, Any],
    tokenizer: Any,
    *,
    is_qwen4: bool = False,
) -> tuple[str, dict[str, dict[str, Any]], bool]:
    """Render an Anthropic /v1/messages request into a native prompt (exact Qwen4 template when Qwen4).

    Returns ``(prompt_text, tool_schemas_by_name, prefilled_thinking)``.
    """
    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("'messages' must be a non-empty list of {role, content} objects")

    tool_choice = body.get("tool_choice")
    tool_choice_none = (isinstance(tool_choice, str) and tool_choice.strip().lower() == "none") or (
        isinstance(tool_choice, dict) and str(tool_choice.get("type", "")).strip().lower() == "none"
    )
    if tool_choice_none:
        norm_tools, tool_schemas = [], {}
    else:
        norm_tools, tool_schemas = _extract_tool_schemas(body.get("tools"))
    raw_sys = body.get("system")
    caller_sys = _extract_anthropic_blocks_text(raw_sys).strip() if raw_sys is not None else ""

    thinking_cfg = body.get("thinking")
    thinking_disabled = isinstance(thinking_cfg, dict) and str(thinking_cfg.get("type", "")).lower() == "disabled"
    effort = "off" if thinking_disabled else "high"
    if not thinking_disabled:
        output_cfg = body.get("output_config")
        if isinstance(output_cfg, dict) and isinstance(output_cfg.get("effort"), str):
            req_eff = output_cfg["effort"].strip().lower()
            if req_eff == "low":
                effort = "low"
            elif req_eff == "max":
                effort = "xhigh"
            elif req_eff in ("medium", "high"):
                effort = "high"
        if isinstance(thinking_cfg, dict) and thinking_cfg.get("budget_tokens") is not None:
            try:
                bt = int(thinking_cfg["budget_tokens"])
                effort = "low" if bt <= 2048 else "high"
            except (ValueError, TypeError):
                pass

    chat_style = tokenizer.detect_chat_style()
    if chat_style == "chatml":
        parts: list[str] = []
        if is_qwen4:
            # Exact Qwen4 trained preamble + native <tools>...</tools> XML block
            preamble = f"Reasoning effort is set to {effort}."
            tools_sec = _render_qwen4_tools_section(norm_tools, tool_choice=tool_choice)
            if tools_sec:
                preamble = preamble + "\n\n" + tools_sec
            parts.append(f"<|im_start|>system\n{preamble}<|im_end|>\n")
            if caller_sys:
                parts.append(f"<|im_start|>system\n{caller_sys}<|im_end|>\n")
        else:
            sys_chunks = [c for c in (caller_sys, _render_qwen4_tools_section(norm_tools, tool_choice=tool_choice)) if c]
            if sys_chunks:
                parts.append("<|im_start|>system\n" + "\n\n".join(sys_chunks) + "<|im_end|>\n")

        last_call_ids: list[str] = []
        for msg in raw_messages:
            if not isinstance(msg, dict):
                raise ValueError("Each item in 'messages' must be an object")
            role = str(msg.get("role", "user")).strip() or "user"
            content = msg.get("content")
            if role == "assistant":
                think_parts: list[str] = []
                text_parts: list[str] = []
                call_parts: list[str] = []
                last_call_ids = []
                if isinstance(content, str):
                    text_parts.append(content)
                elif isinstance(content, list):
                    for blk in content:
                        if isinstance(blk, str):
                            text_parts.append(blk)
                        elif isinstance(blk, dict):
                            bt = str(blk.get("type", "text")).lower()
                            if bt == "thinking":
                                t_txt = str(blk.get("thinking", "")).strip()
                                if t_txt:
                                    think_parts.append(t_txt)
                            elif bt == "text":
                                t_txt = str(blk.get("text", ""))
                                if t_txt:
                                    text_parts.append(t_txt)
                            elif bt == "tool_use" and blk.get("name"):
                                if blk.get("id") is not None:
                                    last_call_ids.append(str(blk["id"]))
                                call_parts.append(_render_qwen4_tool_call_xml(str(blk["name"]), blk.get("input", {})))
                body_str = "".join(text_parts).strip() + "".join(call_parts)
                if is_qwen4:
                    th_str = "\n".join(think_parts).strip()
                    parts.append(f"<|im_start|>assistant\n<think>{th_str}</think>{body_str}<|im_end|>\n")
                else:
                    parts.append(f"<|im_start|>assistant\n{body_str}<|im_end|>\n")
            elif role == "user":
                # Split tool_result blocks into Qwen4's native <|im_start|>tool turns, sorted by prior tool_use order!
                if isinstance(content, list):
                    tool_results: list[tuple[str | None, str]] = []
                    user_text_parts: list[str] = []
                    for blk in content:
                        if isinstance(blk, dict) and str(blk.get("type", "")).lower() == "tool_result":
                            res_txt = _extract_anthropic_blocks_text(blk.get("content"))
                            if blk.get("is_error"):
                                res_txt = f"[Error] {res_txt}"
                            tid = str(blk["tool_use_id"]) if blk.get("tool_use_id") is not None else None
                            tool_results.append((tid, res_txt))
                        else:
                            t_txt = _extract_anthropic_blocks_text([blk])
                            if t_txt:
                                user_text_parts.append(t_txt)
                    if tool_results:
                        if last_call_ids and all(tid is not None and tid in last_call_ids for tid, _ in tool_results):
                            id_rank = {cid: idx for idx, cid in enumerate(last_call_ids)}
                            tool_results.sort(key=lambda item: id_rank[item[0]])  # type: ignore[index]
                        for _, res_txt in tool_results:
                            parts.append(f"<|im_start|>tool\n{res_txt}\n<|im_end|>\n")
                    if user_text_parts:
                        parts.append("<|im_start|>user\n" + "\n".join(user_text_parts) + "<|im_end|>\n")
                else:
                    parts.append(f"<|im_start|>user\n{_extract_anthropic_blocks_text(content)}<|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{_extract_anthropic_blocks_text(content)}<|im_end|>\n")

        if is_qwen4:
            if thinking_disabled:
                parts.append("<|im_start|>assistant\n<think></think>")
                return "".join(parts), tool_schemas, False
            parts.append("<|im_start|>assistant\n<think>")
            return "".join(parts), tool_schemas, True

        parts.append("<|im_start|>assistant\n")
        return "".join(parts), tool_schemas, False

    # Generic fallback for non-ChatML architectures (Llama3, Mistral, Harmony, GLM-5, DeepSeek-R1)
    flat_msgs: list[dict[str, str]] = []
    sys_chunks = [c for c in (caller_sys, _render_qwen4_tools_section(norm_tools, tool_choice=tool_choice)) if c]
    if sys_chunks:
        flat_msgs.append({"role": "system", "content": "\n\n".join(sys_chunks)})
    for msg in raw_messages:
        if not isinstance(msg, dict):
            raise ValueError("Each item in 'messages' must be an object")
        role = str(msg.get("role", "user")).strip() or "user"
        flat_msgs.append({"role": role, "content": _extract_anthropic_blocks_text(msg.get("content"))})
    return tokenizer.format_chat_prompt(flat_msgs), tool_schemas, False


def _longest_tag_prefix_suffix(buf: str, tag: str) -> int:
    max_check = min(len(buf), len(tag) - 1)
    for k in range(max_check, 0, -1):
        if tag.startswith(buf[-k:]):
            return k
    return 0


class _AnthropicStreamParser:
    """Real-time parser mapping <think>...</think>, <tool_call>...</tool_call>, and text into typed events.

    Emits tuples of:
      - ``("thinking", delta_str)``
      - ``("text", delta_str)``
      - ``("tool_use", {"id": "toolu_...", "name": str, "input": dict})``
    """

    _THINK_OPEN = "<think>"
    _THINK_CLOSE = "</think>"
    _TC_OPEN = "<tool_call>"
    _TC_CLOSE = "</tool_call>"

    def __init__(
        self,
        *,
        tool_schemas: dict[str, dict[str, Any]] | None = None,
        prefilled_thinking: bool = False,
        enable_tool_parsing: bool = True,
    ) -> None:
        self._tool_schemas = tool_schemas or {}
        self._enable_tools = enable_tool_parsing
        self._state = "thinking" if prefilled_thinking else "start"  # start | thinking | text | tool_call
        self._buf = ""
        self._strip_leading_nl = False
        self._strip_redundant_think_open = prefilled_thinking

    def feed(self, chunk: str) -> list[tuple[str, Any]]:
        if not chunk:
            return []
        events: list[tuple[str, Any]] = []
        if self._state == "start":
            self._buf += chunk
            lstrip_buf = self._buf.lstrip()
            if not lstrip_buf:
                return events
            if lstrip_buf.startswith(self._THINK_OPEN):
                rem = lstrip_buf[len(self._THINK_OPEN) :]
                self._buf = ""
                self._state = "thinking"
                if rem:
                    events.extend(self.feed(rem))
                return events
            if self._enable_tools and lstrip_buf.startswith(self._TC_OPEN):
                rem = lstrip_buf[len(self._TC_OPEN) :]
                self._buf = ""
                self._state = "tool_call"
                if rem:
                    events.extend(self.feed(rem))
                return events
            if self._THINK_OPEN.startswith(lstrip_buf) or (self._enable_tools and self._TC_OPEN.startswith(lstrip_buf)):
                return events
            out = self._buf
            self._buf = ""
            self._state = "text"
            events.extend(self.feed(out))
            return events

        if self._state == "thinking":
            self._buf += chunk
            if self._strip_redundant_think_open:
                ls = self._buf.lstrip()
                if ls.startswith(self._THINK_OPEN):
                    self._buf = ls[len(self._THINK_OPEN) :]
                    self._strip_redundant_think_open = False
                elif ls and not self._THINK_OPEN.startswith(ls):
                    self._strip_redundant_think_open = False
                else:
                    return events
            idx = self._buf.find(self._THINK_CLOSE)
            if idx != -1:
                before = self._buf[:idx]
                after = self._buf[idx + len(self._THINK_CLOSE) :]
                self._buf = ""
                self._state = "text"
                self._strip_leading_nl = True
                if before:
                    events.append(("thinking", before))
                if after:
                    events.extend(self.feed(after))
                return events
            hold = _longest_tag_prefix_suffix(self._buf, self._THINK_CLOSE)
            emit_len = len(self._buf) - hold
            if emit_len > 0:
                events.append(("thinking", self._buf[:emit_len]))
                self._buf = self._buf[emit_len:]
            return events

        if self._state == "tool_call":
            self._buf += chunk
            idx = self._buf.find(self._TC_CLOSE)
            if idx != -1:
                inner = self._buf[:idx]
                after = self._buf[idx + len(self._TC_CLOSE) :]
                self._buf = ""
                self._state = "text"
                self._strip_leading_nl = True
                parsed = _parse_tool_call_inner(inner, self._tool_schemas)
                if parsed is not None:
                    fn_name, fn_args = parsed
                    events.append(
                        (
                            "tool_use",
                            {
                                "id": f"toolu_{uuid.uuid4().hex[:24]}",
                                "name": fn_name,
                                "input": fn_args,
                            },
                        )
                    )
                else:
                    # Unparseable tool_call fallback -> preserve as text so nothing is lost
                    events.append(("text", f"{self._TC_OPEN}{inner}{self._TC_CLOSE}"))
                if after:
                    events.extend(self.feed(after))
            return events

        # self._state == "text"
        self._buf += chunk
        if self._strip_leading_nl:
            if not self._buf.strip():
                return events
            ls = self._buf.lstrip()
            if self._enable_tools:
                if ls.startswith(self._TC_OPEN):
                    rem = ls[len(self._TC_OPEN) :]
                    self._buf = ""
                    self._strip_leading_nl = False
                    self._state = "tool_call"
                    if rem:
                        events.extend(self.feed(rem))
                    return events
                if self._TC_OPEN.startswith(ls):
                    return events
            self._buf = self._buf.lstrip("\r\n")
            self._strip_leading_nl = False
        if self._enable_tools:
            idx = self._buf.find(self._TC_OPEN)
            if idx != -1:
                before = self._buf[:idx]
                after = self._buf[idx + len(self._TC_OPEN) :]
                self._buf = ""
                self._state = "tool_call"
                if before.strip():
                    events.append(("text", before))
                if after:
                    events.extend(self.feed(after))
                return events
            hold = _longest_tag_prefix_suffix(self._buf, self._TC_OPEN)
            emit_len = len(self._buf) - hold
            if emit_len > 0:
                events.append(("text", self._buf[:emit_len]))
                self._buf = self._buf[emit_len:]
            return events
        out = self._buf
        self._buf = ""
        if out:
            events.append(("text", out))
        return events

    def flush(self) -> list[tuple[str, Any]]:
        if not self._buf:
            return []
        out = self._buf
        self._buf = ""
        if self._state == "thinking":
            return [("thinking", out)]
        if self._state == "tool_call":
            parsed = _parse_tool_call_inner(out, self._tool_schemas)
            if parsed is not None:
                fn_name, fn_args = parsed
                return [
                    (
                        "tool_use",
                        {
                            "id": f"toolu_{uuid.uuid4().hex[:24]}",
                            "name": fn_name,
                            "input": fn_args,
                        },
                    )
                ]
            return [("text", f"{self._TC_OPEN}{out}")]
        if self._strip_leading_nl and not out.strip():
            return []
        return [("text", out)]


def _split_qwen_output_to_anthropic_blocks(
    text: str,
    *,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
    prefilled_thinking: bool = False,
    enable_tool_parsing: bool = True,
) -> tuple[list[dict[str, Any]], bool]:
    """Parse full model output into Anthropic content blocks and return ``(blocks, has_tool_use)``."""
    parser = _AnthropicStreamParser(
        tool_schemas=tool_schemas,
        prefilled_thinking=prefilled_thinking,
        enable_tool_parsing=enable_tool_parsing,
    )
    raw_events = parser.feed(text) + parser.flush()
    blocks: list[dict[str, Any]] = []
    has_tool_use = False
    for kind, val in raw_events:
        if kind == "thinking":
            if blocks and blocks[-1]["type"] == "thinking":
                blocks[-1]["thinking"] += val
            else:
                blocks.append({"type": "thinking", "thinking": val})
        elif kind == "text":
            if blocks and blocks[-1]["type"] == "text":
                blocks[-1]["text"] += val
            else:
                blocks.append({"type": "text", "text": val})
        elif kind == "tool_use":
            has_tool_use = True
            blocks.append({"type": "tool_use", "id": val["id"], "name": val["name"], "input": val["input"]})
    # Trim whitespace-only trailing/leading text blocks if tool_use exists
    cleaned: list[dict[str, Any]] = []
    for b in blocks:
        if b["type"] == "thinking":
            t = b["thinking"].strip()
            if t:
                cleaned.append({"type": "thinking", "thinking": t})
        elif b["type"] == "text":
            if has_tool_use and not b["text"].strip():
                continue
            cleaned.append(b)
        else:
            cleaned.append(b)
    if not cleaned:
        cleaned.append({"type": "text", "text": ""})
    return cleaned, has_tool_use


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
    def _is_qwen4_pack(self) -> bool:
        return getattr(self.server.session.plan.pack_info, "format", "") == "HQQW4001"

    def _handle_anthropic_count_tokens(self, body: dict[str, Any]) -> None:
        tok = self.server.session.tokenizer
        try:
            prompt_text, _schemas, _prefilled = _build_anthropic_prompt(body, tok, is_qwen4=self._is_qwen4_pack())
        except ValueError as exc:
            self._send_anthropic_error(400, str(exc))
            return
        ids = tok.encode(prompt_text)
        self._send_json(200, {"input_tokens": len(ids)})

    def _handle_anthropic_messages(self, body: dict[str, Any]) -> None:
        tok = self.server.session.tokenizer
        is_qwen4 = self._is_qwen4_pack()
        try:
            prompt_text, tool_schemas, prefilled_thinking = _build_anthropic_prompt(body, tok, is_qwen4=is_qwen4)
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
        enable_tools = bool(tool_schemas)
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
                blocks, has_tool_use = _split_qwen_output_to_anthropic_blocks(
                    res.text,
                    tool_schemas=tool_schemas,
                    prefilled_thinking=prefilled_thinking,
                    enable_tool_parsing=enable_tools,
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
                parser = _AnthropicStreamParser(
                    tool_schemas=tool_schemas,
                    prefilled_thinking=prefilled_thinking,
                    enable_tool_parsing=enable_tools,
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
                for delta, res in self.server.session.generate_stream(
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
