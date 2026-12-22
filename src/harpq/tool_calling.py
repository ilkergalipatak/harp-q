"""Universal multi-architecture tool calling and reasoning parser for HARP-Q.

Supports every model family backed by HARP-Q across Anthropic (/v1/messages),
OpenAI (/v1/chat/completions), and Ollama (/api/chat) APIs:
  - Qwen4 (HQQW4001): exact official XML <tool_call><function=...><parameter=...> + <|im_start|>tool
  - Qwen2.5 / Qwen3 / Qwen3-MoE (ChatML): <tools> + JSON/XML <tool_call> + <tool_response>
  - GLM-5.3 (HQGLM001): [gMASK]<sop><|system|>...# Tools... + <|observation|> / <tool_response>
  - gpt-oss (HQGOE001 Harmony): developer tools + <|channel|>commentary to=functions.NAME <|constrain|>json<|message|>{...}<|call|>
  - Meta Muse-Glimmer-1.5 (HQDN0001 v2): <|start|>assistant to=self/commentary/user/FUNC<|message|> + <atem:function_calls>
  - Llama 3 / 3.1 / 3.2 / 3.3 (HQDN0001/2): <|start_header_id|> + <tools> + JSON/XML <tool_call> or <|python_tag|>
  - Mistral / Mixtral: [AVAILABLE_TOOLS] / [INST] # Tools + [TOOL_CALLS] or <tool_call>
  - DeepSeek-R1: <｜begin▁of▁sentence｜> + <tools> + <think> + JSON/XML <tool_call>
"""

from __future__ import annotations

import datetime
import html
import json
import re
import uuid
from typing import Any

# Tolerant XML/JSON/GLM tool call matchers (aligned with vLLM qwen3_xml/glm45, SGLang, llama.cpp):
# 1. Qwen4 / Qwen3-Coder / GLM XML: <function=Name> or <function name="Name"> or <invoke name="Name">
#    Closing tag </function> / </invoke> is optional (falls back to next <function= / <invoke / </tool_call> / EOF).
_XML_FN_RE = re.compile(
    r"<(?:function\s*=\s*['\"]?([^\r\n>'\"]+)['\"]?|(?:function|invoke)\s+name\s*=\s*['\"]([^\r\n'\"]+)['\"])\s*>"
    r"([\s\S]*?)"
    r"(?:</(?:function|invoke)>|(?=<(?:function\s*=|(?:function|invoke)\s+name\s*=))|(?=</tool_call>)|$)"
)
# 2. Parameters: <parameter=key> or <parameter name="key">
#    Closing tag </parameter> is optional (falls back to next <parameter, </function>, </invoke>, </tool_call>, or EOF).
_XML_PARAM_RE = re.compile(
    r"<parameter(?:\s*=\s*['\"]?([^\r\n>'\"]+)['\"]?|\s+name\s*=\s*['\"]([^\r\n'\"]+)['\"])\s*>"
    r"([\s\S]*?)"
    r"(</parameter>|(?=<parameter(?:\s*=|\s+name\s*=))|(?=</(?:function|invoke)>)|(?=</tool_call>)|$)"
)
# 3. GLM-4.5 / GLM-5 native XML: fn_name<arg_key>k</arg_key><arg_value>v</arg_value>
_GLM_ARG_PAIR_RE = re.compile(
    r"<arg_key>([\s\S]*?)</arg_key>\s*<arg_value>([\s\S]*?)(?:</arg_value>|(?=<arg_key>)|(?=</tool_call>)|$)"
)
_BARE_FN_OPEN_RE = re.compile(r"<(?:function\s*=|(?:function|invoke)\s+name\s*=)")
_THINK_TOOL_LEAK_RE = re.compile(r"<tool_call>\s*(?:<(?:function|invoke)\b|[\{\[])")
_HARMONY_HEADER_RE = re.compile(
    r"^(?P<channel>[a-zA-Z0-9_]+)(?:\s+to=(?P<recipient>[^\s<]+))?(?:\s*<\|constrain\|>(?P<constrain>[^\s<]+))?\s*$"
)
# 4. Meta Muse-Glimmer 1.5 ATEM XML tool calls & recipient headers
_ATEM_INVOKE_RE = re.compile(
    r"<atem:invoke\s+name\s*=\s*['\"]([^\r\n'\"]+)['\"]\s*>"
    r"([\s\S]*?)"
    r"(?:</atem:invoke>|(?=<atem:invoke\b)|(?=</atem:function_calls>)|$)"
)
_ATEM_PARAM_RE = re.compile(
    r"<atem:parameter\s+name\s*=\s*['\"]([^\r\n'\"]+)['\"]\s*>"
    r"([\s\S]*?)"
    r"(?:</atem:parameter>|(?=<atem:parameter\b)|(?=</atem:invoke>)|(?=</atem:function_calls>)|$)"
)
_MUSE_HEADER_RE = re.compile(
    r"^(?:<\|start\|>)?\s*(?:assistant\s+)?to=(?P<recipient>[^\s<]+)\s*$"
)
_MUSE_INLINE_HEADER_RE = re.compile(
    r"^(?:<\|start\|>)?\s*(?:assistant\s+)?to=(?P<recipient>[^\s<]+)(?:\s*\r?\n+)(?P<rest>[\s\S]*)$"
)


def detect_tool_family(tokenizer: Any, pack_format: str = "") -> str:
    """Return canonical tool-calling family for a loaded tokenizer + pack format."""
    fmt = str(pack_format or "").upper()
    style = str(tokenizer.detect_chat_style())
    arch = str(getattr(tokenizer, "architecture", "") or "").lower()
    if style == "muse_glimmer" or arch in ("muse_glimmer", "muse_glimmer_text"):
        return "muse_glimmer"
    if fmt == "HQQW4001" and style == "chatml":
        return "qwen4"
    if fmt == "HQGLM001" or style == "glm5":
        return "glm5"
    if fmt == "HQGOE001" or style == "harmony":
        return "harmony"
    if style in ("chatml", "llama3", "mistral", "deepseek_r1"):
        return style
    return "plain"


def _muse_esc(value: Any) -> str:
    return str(value).replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")


def _muse_esc_header(value: Any) -> str:
    return _muse_esc(value).replace("\r", " ").replace("\n", " ")


def _muse_esc_attr(value: Any) -> str:
    return (
        _muse_esc_header(value)
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _render_atem_tool_call(name: str, arguments: Any) -> str:
    """Format a tool call in Muse-Glimmer 1.5 native <atem:function_calls> XML syntax."""
    args_obj = arguments
    if isinstance(args_obj, str):
        try:
            parsed = json.loads(args_obj)
            if isinstance(parsed, dict):
                args_obj = parsed
        except (ValueError, TypeError):
            args_obj = {}
    if not isinstance(args_obj, dict):
        args_obj = {}
    parts = [f'<atem:function_calls>\n<atem:invoke name="{_muse_esc_attr(name)}">\n']
    for k, v in args_obj.items():
        if isinstance(v, bool):
            val_str = "true" if v else "false"
        elif v is None:
            val_str = "null"
        elif isinstance(v, (dict, list)):
            val_str = _muse_esc(json.dumps(v, ensure_ascii=False))
        else:
            val_str = _muse_esc(v)
        parts.append(f'<atem:parameter name="{_muse_esc_attr(k)}">{val_str}</atem:parameter>\n')
    parts.append("</atem:invoke>\n</atem:function_calls>")
    return "".join(parts)


def _render_muse_valid_recipients(
    normalized_tools: list[dict[str, Any]],
    *,
    raw_tools: Any = None,
) -> str:
    recipients = ['"self"', '"commentary"']
    lines = [
        "Use the appropriate recipient for each message:",
        "",
        '- "self": private reasoning and tool planning.',
        '- "commentary": user-visible intermediate updates while the assistant will continue working, '
        "including messages sent to the user before or between tool calls.",
    ]
    if normalized_tools:
        tool_recips: list[str] = []
        first_loose: str | None = None
        if isinstance(raw_tools, list):
            for item in raw_tools:
                if isinstance(item, dict) and item.get("type") == "namespace" and item.get("name"):
                    ns_pat = f"{str(item['name']).strip()}.*"
                    if ns_pat not in tool_recips:
                        tool_recips.append(ns_pat)
                elif isinstance(item, dict):
                    fn = item.get("function") if isinstance(item.get("function"), dict) else item
                    nm = str(fn.get("name", "")).strip()
                    if nm and first_loose is None:
                        first_loose = nm
                        tool_recips.append(f"[func_name] (e.g., {nm})")
        if not tool_recips:
            first_fn = normalized_tools[0]["function"]["name"]
            tool_recips.append(f"[func_name] (e.g., {first_fn})")
        for rname in sorted(set(tool_recips)):
            recipients.append(f'"{_muse_esc_header(rname)}"')
        lines.append('- "tool" or "[tool name]": the name of the tool to call.')
    recipients.append('"user"')
    lines.append(
        '- "user": messages that end the assistant turn, such as a completed response or clarification '
        "question that waits for the user's reply; do not use for pre-tool updates or partial responses."
    )
    lines.append("")
    lines.append(f"# Valid recipients: {', '.join(recipients)}.")
    return "\n".join(lines)


def _render_xml_tool_call(name: str, arguments: Any) -> str:
    """Format a tool call in Qwen4 / GLM-5 native <tool_call><function=...><parameter=...> syntax."""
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


def _render_json_tool_call(name: str, arguments: Any) -> str:
    """Format a tool call in Qwen2.5/Qwen3/Llama3/DeepSeek JSON <tool_call> syntax."""
    args_obj: Any = arguments
    if isinstance(args_obj, str):
        try:
            args_obj = json.loads(args_obj)
        except (ValueError, TypeError):
            args_obj = {}
    if not isinstance(args_obj, dict):
        args_obj = {}
    payload = json.dumps({"name": name, "arguments": args_obj}, ensure_ascii=False)
    return f"<tool_call>\n{payload}\n</tool_call>"


def extract_tool_schemas(raw_tools: Any) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Normalize Anthropic, OpenAI, Ollama, or Muse-Glimmer namespace tool definitions into standard function dicts."""
    if not isinstance(raw_tools, list) or not raw_tools:
        return [], {}
    normalized: list[dict[str, Any]] = []
    schemas: dict[str, dict[str, Any]] = {}

    def _add_fn(name: str, desc: Any, raw_params: Any) -> None:
        clean_name = name.strip()
        if not clean_name:
            return
        params = raw_params if isinstance(raw_params, dict) else {"type": "object", "properties": {}}
        fn_entry: dict[str, Any] = {"name": clean_name, "parameters": params}
        if desc is not None:
            fn_entry["description"] = str(desc)
        normalized.append({"type": "function", "function": fn_entry})
        schemas[clean_name] = params

    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "namespace" and item.get("name") and isinstance(item.get("tools"), list):
            ns = str(item["name"]).strip()
            for member in item["tools"]:
                if not isinstance(member, dict):
                    continue
                mfn = member.get("function") if isinstance(member.get("function"), dict) else member
                mname = str(mfn.get("name", "")).strip()
                if not mname:
                    continue
                full_name = f"{ns}.{mname}" if ns and "." not in mname else mname
                raw_schema = mfn.get("input_schema") if isinstance(mfn.get("input_schema"), dict) else mfn.get("parameters")
                _add_fn(full_name, mfn.get("description"), raw_schema)
        elif item.get("type") == "function" and isinstance(item.get("function"), dict):
            fn = item["function"]
            _add_fn(str(fn.get("name", "")), fn.get("description"), fn.get("parameters"))
        elif item.get("name"):
            raw_schema = item.get("input_schema") if isinstance(item.get("input_schema"), dict) else item.get("parameters")
            _add_fn(str(item["name"]), item.get("description"), raw_schema)
    return normalized, schemas


def is_tool_choice_none(tool_choice: Any) -> bool:
    return (isinstance(tool_choice, str) and tool_choice.strip().lower() == "none") or (
        isinstance(tool_choice, dict) and str(tool_choice.get("type", "")).strip().lower() == "none"
    )


def _tool_choice_directive(tool_choice: Any, *, fmt_hint: str) -> str:
    if isinstance(tool_choice, dict):
        ctype = str(tool_choice.get("type", "")).strip().lower()
        if ctype == "tool" and tool_choice.get("name"):
            return f"You MUST invoke the function `{tool_choice['name']}` in this response using {fmt_hint}."
        if ctype in ("any", "required"):
            return f"You MUST invoke at least one of the provided functions using {fmt_hint}."
        if ctype == "function" and isinstance(tool_choice.get("function"), dict) and tool_choice["function"].get("name"):
            return f"You MUST invoke the function `{tool_choice['function']['name']}` in this response using {fmt_hint}."
    elif isinstance(tool_choice, str) and tool_choice.strip().lower() in ("required", "any"):
        return f"You MUST invoke at least one of the provided functions using {fmt_hint}."
    return ""


def render_tools_section(
    normalized_tools: list[dict[str, Any]],
    *,
    family: str = "qwen4",
    tool_choice: Any = None,
) -> str:
    """Render the # Tools block in the exact format trained for ``family``."""
    if not normalized_tools:
        return ""

    if family == "muse_glimmer":
        lines = [
            "In this environment you have access to a set of tools you can use to answer the user's question.",
            "",
            'You can invoke a function by writing a "<atem:function_calls>" block like the following:',
            "<atem:function_calls>",
            '<atem:invoke name="$FUNCTION_NAME">',
            '<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>',
            "...",
            "</atem:invoke>",
            "</atem:function_calls>",
            "",
            "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
            "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is "
            "parsed with regular expressions.",
            "Here are the functions available in JSONSchema format:",
            "// Tool metadata",
            '{"name": "", "description": ""}',
            "// Function schemas",
        ]
        for tool in normalized_tools:
            fn = tool["function"]
            raw_params = fn.get("parameters")
            if not isinstance(raw_params, dict) or not raw_params:
                params: dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": False}
            else:
                params = dict(raw_params)
                if "additionalProperties" not in params:
                    params["additionalProperties"] = False
            fn_obj = {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": params,
            }
            lines.append(_muse_esc(json.dumps(fn_obj, ensure_ascii=False)))
        lines.extend(
            [
                "",
                "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each "
                "call as its own message (one tool call per message) in consecutive messages, as shown below:",
                "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` "
                "rather than `example_tool_name_1.example_function_name_1`)",
                "",
                "to=example_tool_name_1.example_function_name_1",
                "",
                "<atem:function_calls>",
                '<atem:invoke name="example_tool_name_1.example_function_name_1">',
                '<atem:parameter name="example_parameter_1">value_1</atem:parameter>',
                "</atem:invoke>",
                "</atem:function_calls>",
                "",
                "to=example_tool_name_2.example_function_name_2",
                "",
                "<atem:function_calls>",
                '<atem:invoke name="example_tool_name_2.example_function_name_2">',
                '<atem:parameter name="example_parameter_2">This is the value for the second parameter',
                "that can span",
                '"multiple" lines',
                "</atem:parameter>",
                '<atem:parameter name="example_parameter_3">value_3</atem:parameter>',
                "</atem:invoke>",
                "</atem:function_calls>",
                "",
                "Tool Use Constraints:",
                "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, "
                "emit them across separate messages in the same assistant turn, one per message.",
            ]
        )
        directive = _tool_choice_directive(
            tool_choice,
            fmt_hint="recipient `to=<function_name>` followed by a <atem:function_calls> block",
        )
        if directive:
            lines.extend(["", directive])
        return "\n".join(lines)

    if family == "harmony":
        lines = [
            "# Tools",
            "",
            "## functions",
            "namespace functions {",
        ]
        for tool in normalized_tools:
            fn = tool["function"]
            desc = fn.get("description", "")
            if desc:
                lines.append(f"// {desc}")
            schema_json = json.dumps(fn.get("parameters", {"type": "object", "properties": {}}), ensure_ascii=False)
            lines.append(f"type {fn['name']} = (_: {schema_json}) => any;")
        lines.append("} // namespace functions")
        lines.append("")
        lines.append(
            "To invoke a function, emit a commentary channel to `functions.<name>` with JSON arguments "
            "or a <tool_call>{\"name\": \"<name>\", \"arguments\": {...}}</tool_call> block."
        )
        directive = _tool_choice_directive(tool_choice, fmt_hint="a function call")
        if directive:
            lines.extend(["", directive])
        return "\n".join(lines)

    if family in ("qwen4", "glm5"):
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
        lines.extend(
            [
                "</tools>",
                "",
                "If you choose to call a function, use exactly this format:",
                "<tool_call>",
                "<function={function-name}>",
                "<parameter={parameter-name}>",
                "{parameter-value}",
                "</parameter>",
                "</function>",
                "</tool_call>",
            ]
        )
        directive = _tool_choice_directive(tool_choice, fmt_hint="the <tool_call> format")
        if directive:
            lines.extend(["", directive])
        return "\n".join(lines)

    # ChatML (Qwen2.5 / Qwen3), Llama 3, Mistral, DeepSeek-R1, Plain -> JSON inside <tool_call>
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
    lines.extend(
        [
            "</tools>",
            "",
            "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:",
            "<tool_call>",
            '{"name": <function-name>, "arguments": <args-json-object>}',
            "</tool_call>",
        ]
    )
    directive = _tool_choice_directive(tool_choice, fmt_hint="the <tool_call> format")
    if directive:
        lines.extend(["", directive])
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


def coerce_tool_param_value(
    raw_val: str,
    prop_schema: dict[str, Any] | None,
    *,
    unclosed: bool = False,
) -> Any:
    # Preserve multiline code indentation (vLLM issue: aggressive .strip() breaks old_string edits!),
    # while trimming single-line inline padding (e.g. "<parameter=path> foo.php </tool_call>").
    if "\n" not in raw_val and "\r" not in raw_val:
        val = raw_val.strip()
    else:
        val = _strip_single_edge_newline(raw_val)
        if unclosed:
            val = val.rstrip("\r\n")
            if "\n" not in val and "\r" not in val:
                val = val.strip()
    expected = _schema_expected_types(prop_schema) if isinstance(prop_schema, dict) else set()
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
    if stripped in ("true", "false", "null") or (stripped.startswith(("{", "[")) and stripped.endswith(("}", "]"))):
        try:
            return json.loads(stripped)
        except (ValueError, TypeError):
            return val
    return val


def _coerce_args_dict(args: dict[str, Any], fn_name: str, tool_schemas: dict[str, dict[str, Any]]) -> dict[str, Any]:
    props = (tool_schemas.get(fn_name) or {}).get("properties")
    if not isinstance(props, dict):
        return args
    out: dict[str, Any] = {}
    for k, v in args.items():
        if isinstance(v, str) and k in props and isinstance(props[k], dict):
            expected = _schema_expected_types(props[k])
            if expected and not (expected <= {"string", "null"}):
                out[k] = coerce_tool_param_value(v, props[k])
                continue
        out[k] = v
    return out


def _extract_json_objects_tolerant(text: str) -> list[Any]:
    """Decode one or more JSON objects/arrays, tolerating markdown fences and trailing commas."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    if not cleaned:
        return []
    # Strip trailing commas before '}' or ']' (common LLM JSON drift)
    repaired = re.sub(r",\s*([}\]])", r"\1", cleaned)
    dec = json.JSONDecoder()
    objs: list[Any] = []
    pos = 0
    n = len(repaired)
    while pos < n:
        while pos < n and repaired[pos] in " \t\r\n,":
            pos += 1
        if pos >= n:
            break
        if repaired[pos] not in "{[":
            nxt_obj = repaired.find("{", pos)
            nxt_arr = repaired.find("[", pos)
            cands = [i for i in (nxt_obj, nxt_arr) if i != -1]
            if not cands:
                break
            pos = min(cands)
        try:
            obj, end = dec.raw_decode(repaired, pos)
            objs.append(obj)
            pos = end
        except (ValueError, TypeError):
            break
    return objs


def _resolve_declared_tool_name(raw_name: str, tool_schemas: dict[str, dict[str, Any]]) -> str:
    """Resolve model-emitted function name (including optional namespace prefixes) against declared tool schemas."""
    name = raw_name.strip()
    if not name or not tool_schemas:
        return name
    if name in tool_schemas:
        return name
    # Strip spurious namespace prefixes like `functions.Read`, `default.Read`, `tool.Read`
    if "." in name:
        tail = name.rsplit(".", 1)[-1]
        if tail in tool_schemas:
            return tail
    # Unique case-insensitive fallback (e.g. `read` -> `Read`)
    low = name.lower()
    ci_matches = [k for k in tool_schemas if k.lower() == low]
    if len(ci_matches) == 1:
        return ci_matches[0]
    if "." in low:
        tail_low = low.rsplit(".", 1)[-1]
        ci_tail = [k for k in tool_schemas if k.lower() == tail_low]
        if len(ci_tail) == 1:
            return ci_tail[0]
    return name


def _parse_atem_calls(
    text: str,
    tool_schemas: dict[str, dict[str, Any]],
) -> list[tuple[str, dict[str, Any]]]:
    """Parse Meta Muse-Glimmer 1.5 <atem:function_calls><atem:invoke name="..."><atem:parameter name="..."> blocks."""
    inv_matches = list(_ATEM_INVOKE_RE.finditer(text))
    if not inv_matches:
        return []
    calls: list[tuple[str, dict[str, Any]]] = []
    for im in inv_matches:
        raw_fn_name = html.unescape(im.group(1)).strip()
        fn_body = im.group(2)
        if not raw_fn_name:
            continue
        fn_name = _resolve_declared_tool_name(raw_fn_name, tool_schemas)
        schema = tool_schemas.get(fn_name) or {}
        props = schema.get("properties")
        prop_map = props if isinstance(props, dict) else {}
        args: dict[str, Any] = {}
        for pm in _ATEM_PARAM_RE.finditer(fn_body):
            pname = html.unescape(pm.group(1)).strip()
            raw_val = pm.group(2)
            if not pname:
                continue
            pschema = prop_map.get(pname) if isinstance(prop_map.get(pname), dict) else None
            expected = _schema_expected_types(pschema) if pschema is not None else set()
            stripped = raw_val.strip()
            if expected and expected <= {"string", "null"}:
                args[pname] = None if ("null" in expected and stripped == "null") else raw_val
            elif expected & {"integer", "number", "boolean", "array", "object"}:
                try:
                    args[pname] = json.loads(stripped)
                except (ValueError, TypeError):
                    args[pname] = raw_val
            elif stripped in ("true", "false", "null") or (
                stripped.startswith(("{", "[")) and stripped.endswith(("}", "]"))
            ):
                try:
                    args[pname] = json.loads(stripped)
                except (ValueError, TypeError):
                    args[pname] = raw_val
            else:
                args[pname] = raw_val
        calls.append((fn_name, args))
    return calls


def parse_tool_calls_inner(inner: str, tool_schemas: dict[str, dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """Parse one or more tool calls from ATEM XML, Qwen4/Qwen3-Coder XML, GLM <arg_key>, or JSON (with recovery)."""
    text = inner.strip()
    if not text:
        return []
    # Strip stray nested <tool_call> / </tool_call> wrappers (happens when model omits an intermediate </tool_call>)
    text = text.replace("<tool_call>", "\n").replace("</tool_call>", "\n").strip()
    if not text:
        return []

    # 0. Meta Muse-Glimmer 1.5 ATEM XML: <atem:invoke name="..."><atem:parameter name="...">v</atem:parameter></atem:invoke>
    if "<atem:invoke" in text:
        atem_calls = _parse_atem_calls(text, tool_schemas)
        if atem_calls:
            return atem_calls

    # 1. Qwen4 / Qwen3-Coder / Claude-XML: <function=Name><parameter=k>v</parameter></function>
    #    Handles missing </parameter>, missing </function>, inline whitespace, and quoted attributes.
    fn_matches = list(_XML_FN_RE.finditer(text))
    if fn_matches:
        calls: list[tuple[str, dict[str, Any]]] = []
        for m_fn in fn_matches:
            fn_name = (m_fn.group(1) or m_fn.group(2) or "").strip()
            fn_body = m_fn.group(3)
            if not fn_name:
                continue
            schema = tool_schemas.get(fn_name) or {}
            props = schema.get("properties")
            prop_map = props if isinstance(props, dict) else {}
            zero_arg_schema = isinstance(props, dict) and len(props) == 0 and schema.get("additionalProperties") is not True
            args: dict[str, Any] = {}
            param_matches = list(_XML_PARAM_RE.finditer(fn_body))
            if param_matches:
                for pm in param_matches:
                    pname = (pm.group(1) or pm.group(2) or "").strip()
                    pval = pm.group(3)
                    closed = pm.group(4) == "</parameter>"
                    if not pname:
                        continue
                    if zero_arg_schema and not pval.strip():
                        continue
                    args[pname] = coerce_tool_param_value(pval, prop_map.get(pname), unclosed=not closed)
            else:
                # Fallback: model wrote JSON object inside <function=Name>{...}</function>
                body_s = fn_body.strip()
                if body_s.startswith("{"):
                    objs = _extract_json_objects_tolerant(body_s)
                    if objs and isinstance(objs[0], dict):
                        args = _coerce_args_dict(objs[0], fn_name, tool_schemas)
                elif "<arg_key>" in fn_body:
                    for gm in _GLM_ARG_PAIR_RE.finditer(fn_body):
                        k = gm.group(1).strip()
                        v = gm.group(2)
                        if k:
                            args[k] = coerce_tool_param_value(v, prop_map.get(k))
            calls.append((fn_name, args))
        return calls

    # 2. GLM-4.5 / GLM-5 native XML: tool_name\n<arg_key>k</arg_key><arg_value>v</arg_value>
    if "<arg_key>" in text:
        first_ak = text.find("<arg_key>")
        fn_name = text[:first_ak].strip().strip("`'\"")
        if fn_name and "\n" not in fn_name and " " not in fn_name:
            props = (tool_schemas.get(fn_name) or {}).get("properties")
            prop_map = props if isinstance(props, dict) else {}
            args = {}
            for gm in _GLM_ARG_PAIR_RE.finditer(text[first_ak:]):
                k = gm.group(1).strip()
                v = gm.group(2)
                if k:
                    args[k] = coerce_tool_param_value(v, prop_map.get(k))
            return [(fn_name, args)]

    # 3. JSON object, JSON array, or multiple concatenated JSON objects (Qwen2.5/3, Llama 3, Mistral, DeepSeek-R1)
    if "{" in text or "[" in text:
        decoded = _extract_json_objects_tolerant(text)
        raw_list: list[Any] = []
        for obj in decoded:
            if isinstance(obj, list):
                raw_list.extend(obj)
            else:
                raw_list.append(obj)
        calls = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            fn_obj = item.get("function") if isinstance(item.get("function"), dict) else item
            raw_name = fn_obj.get("name")
            if not raw_name:
                continue
            fn_name = str(raw_name).strip()
            raw_args = fn_obj.get("arguments", fn_obj.get("parameters", fn_obj.get("input", {})))
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except (ValueError, TypeError):
                    objs = _extract_json_objects_tolerant(raw_args)
                    raw_args = objs[0] if (objs and isinstance(objs[0], dict)) else {}
            args_dict = raw_args if isinstance(raw_args, dict) else {}
            calls.append((fn_name, _coerce_args_dict(args_dict, fn_name, tool_schemas)))
        if calls:
            return calls
    return []


def flatten_content_blocks(content: Any) -> str:
    """Flatten Anthropic/OpenAI/Ollama content (str or list of content blocks) into plain text."""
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
                parts.append(_render_xml_tool_call(name, item.get("input", {})))
            elif btype == "tool_result":
                inner = flatten_content_blocks(item.get("content"))
                if item.get("is_error"):
                    inner = f"[Error] {inner}"
                parts.append(inner)
            elif btype == "image":
                parts.append("[Image]")
            elif isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(p for p in parts if p)
    return str(content)


def _normalize_universal_turns(
    raw_messages: list[Any],
    *,
    system_text: str = "",
) -> tuple[str, list[dict[str, Any]]]:
    """Convert Anthropic, OpenAI, or Ollama messages into a unified turn list.

    Each turn is one of:
      - {"role": "user", "text": str}
      - {"role": "assistant", "thinking": str, "text": str, "tool_calls": [{"id": str|None, "name": str, "arguments": dict}]}
      - {"role": "tool", "tool_call_id": str|None, "name": str|None, "content": str}
    """
    sys_parts: list[str] = []
    if system_text.strip():
        sys_parts.append(system_text.strip())

    turns: list[dict[str, Any]] = []
    last_call_ids: list[str] = []
    all_call_names: dict[str, str] = {}
    pending_call_names: list[str] = []

    for msg in raw_messages:
        if not isinstance(msg, dict):
            raise ValueError("Each item in 'messages' must be an object")
        role = str(msg.get("role", "user")).strip().lower() or "user"
        content = msg.get("content")

        if role in ("system", "developer"):
            txt = flatten_content_blocks(content).strip()
            if txt:
                sys_parts.append(txt)
            continue

        if role == "assistant":
            think_parts: list[str] = []
            text_parts: list[str] = []
            calls: list[dict[str, Any]] = []
            if isinstance(msg.get("reasoning_content"), str) and msg["reasoning_content"].strip():
                think_parts.append(msg["reasoning_content"].strip())
            if isinstance(content, str):
                if content:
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
                            cid = str(blk["id"]) if blk.get("id") is not None else None
                            cname = str(blk["name"])
                            cargs = blk.get("input", {})
                            calls.append({"id": cid, "name": cname, "arguments": cargs if isinstance(cargs, dict) else {}})
            # OpenAI / Ollama tool_calls list on assistant message
            raw_tcs = msg.get("tool_calls")
            if isinstance(raw_tcs, list):
                for tc in raw_tcs:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    cname = str(fn.get("name", "")).strip()
                    if not cname:
                        continue
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            raw_args = json.loads(raw_args)
                        except (ValueError, TypeError):
                            raw_args = {}
                    cid = str(tc["id"]) if tc.get("id") is not None else None
                    calls.append({"id": cid, "name": cname, "arguments": raw_args if isinstance(raw_args, dict) else {}})

            if calls:
                last_call_ids = [c["id"] for c in calls if c.get("id")]
                for c in calls:
                    if c.get("id"):
                        all_call_names[c["id"]] = c["name"]
                pending_call_names = [c["name"] for c in calls]
            turns.append(
                {
                    "role": "assistant",
                    "thinking": "\n".join(think_parts).strip(),
                    "text": "".join(text_parts),
                    "tool_calls": calls,
                }
            )
            continue

        if role == "tool":
            cid = str(msg["tool_call_id"]) if msg.get("tool_call_id") is not None else None
            explicit_name = msg.get("name") or msg.get("tool_name")
            if explicit_name:
                cname: str | None = str(explicit_name).strip() or None
            elif cid and cid in all_call_names:
                cname = all_call_names[cid]
            elif pending_call_names:
                cname = pending_call_names.pop(0)
            else:
                cname = None
            turns.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": cname,
                    "content": flatten_content_blocks(content),
                }
            )
            continue

        # role == "user" (may contain Anthropic tool_result blocks!)
        if isinstance(content, list):
            tool_results: list[dict[str, Any]] = []
            user_text_parts: list[str] = []
            for blk in content:
                if isinstance(blk, dict) and str(blk.get("type", "")).lower() == "tool_result":
                    res_txt = flatten_content_blocks(blk.get("content"))
                    if blk.get("is_error"):
                        res_txt = f"[Error] {res_txt}"
                    cid = str(blk["tool_use_id"]) if blk.get("tool_use_id") is not None else None
                    tname = all_call_names.get(cid) if cid else None
                    if not tname and pending_call_names:
                        tname = pending_call_names.pop(0)
                    tool_results.append(
                        {
                            "role": "tool",
                            "tool_call_id": cid,
                            "name": tname,
                            "content": res_txt,
                        }
                    )
                else:
                    t_txt = flatten_content_blocks([blk])
                    if t_txt:
                        user_text_parts.append(t_txt)
            if tool_results:
                if last_call_ids and all(r["tool_call_id"] in last_call_ids for r in tool_results):
                    rank = {cid: idx for idx, cid in enumerate(last_call_ids)}
                    tool_results.sort(key=lambda r: rank[r["tool_call_id"]])
                turns.extend(tool_results)
            if user_text_parts:
                turns.append({"role": "user", "text": "\n".join(user_text_parts)})
        else:
            turns.append({"role": "user", "text": flatten_content_blocks(content)})

    return "\n\n".join(sys_parts), turns


def build_tool_aware_prompt(
    body: dict[str, Any],
    tokenizer: Any,
    *,
    pack_format: str = "",
) -> tuple[str, dict[str, dict[str, Any]], bool, str]:
    """Render an Anthropic, OpenAI, or Ollama chat request into the model's native tool-aware prompt.

    Returns ``(prompt_text, tool_schemas_by_name, prefilled_thinking, family)``.
    """
    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("'messages' must be a non-empty list of {role, content} objects")

    tool_choice = body.get("tool_choice")
    if is_tool_choice_none(tool_choice):
        norm_tools, tool_schemas = [], {}
    else:
        norm_tools, tool_schemas = extract_tool_schemas(body.get("tools"))

    raw_sys = body.get("system")
    top_sys = flatten_content_blocks(raw_sys).strip() if raw_sys is not None else ""
    caller_sys, turns = _normalize_universal_turns(raw_messages, system_text=top_sys)

    thinking_cfg = body.get("thinking")
    think_flag = body.get("think")
    thinking_disabled = (
        (isinstance(thinking_cfg, dict) and str(thinking_cfg.get("type", "")).lower() == "disabled")
        or (think_flag is False)
        or (isinstance(think_flag, str) and think_flag.strip().lower() in ("false", "0", "off", "disabled"))
    )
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
        if isinstance(body.get("reasoning_effort"), str):
            re_val = body["reasoning_effort"].strip().lower()
            if re_val in ("off", "low", "medium", "high", "xhigh"):
                effort = re_val

    family = detect_tool_family(tokenizer, pack_format=pack_format)
    tools_sec = render_tools_section(norm_tools, family=family, tool_choice=tool_choice)
    t2i = getattr(tokenizer, "token_to_id", {}) or {}

    # 1. Qwen4 (HQQW4001) — exact official Qwen4 Jinja chat template
    if family == "qwen4":
        parts: list[str] = []
        preamble = f"Reasoning effort is set to {effort}."
        if tools_sec:
            preamble = preamble + "\n\n" + tools_sec
        parts.append(f"<|im_start|>system\n{preamble}<|im_end|>\n")
        if caller_sys:
            parts.append(f"<|im_start|>system\n{caller_sys}<|im_end|>\n")
        for turn in turns:
            role = turn["role"]
            if role == "assistant":
                call_str = "".join(_render_xml_tool_call(c["name"], c["arguments"]) for c in turn["tool_calls"])
                body_str = turn["text"].strip() + call_str
                parts.append(f"<|im_start|>assistant\n<think>{turn['thinking']}</think>{body_str}<|im_end|>\n")
            elif role == "tool":
                parts.append(f"<|im_start|>tool\n{turn['content']}\n<|im_end|>\n")
            else:
                parts.append(f"<|im_start|>user\n{turn['text']}<|im_end|>\n")
        if thinking_disabled or effort == "off":
            parts.append("<|im_start|>assistant\n<think></think>")
            return "".join(parts), tool_schemas, False, family
        parts.append("<|im_start|>assistant\n<think>")
        return "".join(parts), tool_schemas, True, family

    # 2. ChatML (Qwen2.5, Qwen3, Qwen3-MoE, Granite-ChatML)
    if family == "chatml":
        parts = []
        sys_chunks = [c for c in (caller_sys, tools_sec) if c]
        if sys_chunks:
            parts.append("<|im_start|>system\n" + "\n\n".join(sys_chunks) + "<|im_end|>\n")
        for turn in turns:
            role = turn["role"]
            if role == "assistant":
                call_str = "".join(_render_json_tool_call(c["name"], c["arguments"]) for c in turn["tool_calls"])
                th = f"<think>\n{turn['thinking']}\n</think>\n" if turn["thinking"] else ""
                body_str = (turn["text"].strip() + ("\n" if turn["text"].strip() and call_str else "") + call_str).strip()
                parts.append(f"<|im_start|>assistant\n{th}{body_str}<|im_end|>\n")
            elif role == "tool":
                parts.append(f"<|im_start|>user\n<tool_response>\n{turn['content']}\n</tool_response><|im_end|>\n")
            else:
                parts.append(f"<|im_start|>user\n{turn['text']}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts), tool_schemas, False, family

    # 3. GLM-5.3 (HQGLM001)
    if family == "glm5":
        parts = ["[gMASK]<sop>"]
        eff_lbl = "Low" if effort in ("low", "off") else "High"
        sys_chunks = [c for c in (caller_sys or f"Reasoning Effort: {eff_lbl}", tools_sec) if c]
        parts.append("<|system|>" + "\n\n".join(sys_chunks))
        has_obs_tok = "<|observation|>" in t2i
        for turn in turns:
            role = turn["role"]
            if role == "assistant":
                call_str = "".join(_render_xml_tool_call(c["name"], c["arguments"]) for c in turn["tool_calls"])
                body_str = turn["text"].strip() + call_str
                parts.append(f"<|assistant|><think>{turn['thinking']}</think>{body_str}")
            elif role == "tool":
                if has_obs_tok:
                    parts.append(f"<|observation|>{turn['content']}")
                else:
                    parts.append(f"<|user|><tool_response>\n{turn['content']}\n</tool_response>")
            else:
                parts.append(f"<|user|>{turn['text']}")
        if thinking_disabled or effort == "off":
            parts.append("<|assistant|><think></think>")
            return "".join(parts), tool_schemas, False, family
        parts.append("<|assistant|><think>")
        return "".join(parts), tool_schemas, True, family

    # 4. OpenAI Harmony (gpt-oss 120B HQGOE001)
    if family == "harmony":
        parts = []
        h_eff = "low" if effort in ("low", "off") else "high"
        parts.append(f"<|start|>system<|message|>Reasoning: {h_eff}<|end|>")
        dev_chunks = [c for c in (caller_sys, tools_sec) if c]
        if dev_chunks:
            parts.append("<|start|>developer<|message|>" + "\n\n".join(dev_chunks) + "<|end|>")
        for turn in turns:
            role = turn["role"]
            if role == "assistant":
                if turn["thinking"]:
                    parts.append(f"<|start|>assistant<|channel|>analysis<|message|>{turn['thinking']}<|end|>")
                if turn["text"].strip():
                    parts.append(f"<|start|>assistant<|channel|>final<|message|>{turn['text'].strip()}<|end|>")
                for tc in turn["tool_calls"]:
                    args_j = json.dumps(tc["arguments"], ensure_ascii=False)
                    parts.append(
                        f"<|start|>assistant<|channel|>commentary to=functions.{tc['name']} "
                        f"<|constrain|>json<|message|>{args_j}<|call|>"
                    )
            elif role == "tool":
                fn_label = f"functions.{turn['name']}" if turn.get("name") else "functions.tool"
                parts.append(f"<|start|>{fn_label} to=assistant<|channel|>commentary<|message|>{turn['content']}<|end|>")
            else:
                parts.append(f"<|start|>user<|message|>{turn['text']}<|end|>")
        parts.append("<|start|>assistant")
        return "".join(parts), tool_schemas, False, family

    # 4b. Meta Muse-Glimmer 1.5 (HQDN0001 v2) — official chat_template.jinja format
    if family == "muse_glimmer":
        bos = "<|begin_of_text|>" if "<|begin_of_text|>" in t2i else ""
        strength_map = {"off": 8, "low": 8, "medium": 32, "high": 256, "xhigh": 512}
        strength = strength_map.get(effort, 256)
        cur_date = str(body.get("current_date") or datetime.date.today().isoformat()).strip()
        sys_parts = [
            "You are an open source large language model trained by Meta Superintelligence Labs",
            "Knowledge cutoff: 2026-02-28.",
        ]
        if cur_date:
            sys_parts.append(f"Current date: {cur_date}.")
        if caller_sys:
            norm_sys = (
                _muse_esc(caller_sys)
                .replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH")
            )
            sys_parts.append(norm_sys)
        if tools_sec:
            sys_parts.append(tools_sec.strip())
        resp_fmt = body.get("response_format")
        if (
            isinstance(resp_fmt, dict)
            and resp_fmt.get("type") == "json_schema"
            and isinstance(resp_fmt.get("json_schema"), dict)
            and isinstance(resp_fmt["json_schema"].get("schema"), dict)
        ):
            sys_parts.append(
                "In your final response to the user's latest message the output must adhere to the following "
                "json schema: " + _muse_esc(json.dumps(resp_fmt["json_schema"]["schema"], ensure_ascii=False))
            )
        if "reasoning strength:" not in caller_sys.lower():
            sys_parts.append(f"Reasoning strength: {strength}.")
        sys_parts.append(_render_muse_valid_recipients(norm_tools, raw_tools=body.get("tools")).strip())
        parts = [f"{bos}<|start|>system<|message|>" + "\n\n".join(sys_parts) + "<|eot|>"]
        for t_idx, turn in enumerate(turns):
            role = turn["role"]
            same_next = (t_idx + 1 < len(turns)) and (turns[t_idx + 1]["role"] == role)
            end_tok = "<|eom|>" if same_next else "<|eot|>"
            if role == "assistant":
                if turn["thinking"]:
                    parts.append(f"<|start|>assistant to=self<|message|>{_muse_esc(turn['thinking'])}<|eom|>")
                body_str = _muse_esc(turn["text"])
                if turn["tool_calls"]:
                    if body_str.strip():
                        parts.append(f"<|start|>assistant to=commentary<|message|>{body_str}<|eom|>")
                    for tc_i, tc in enumerate(turn["tool_calls"]):
                        tc_end = end_tok if (tc_i + 1 == len(turn["tool_calls"])) else "<|eom|>"
                        parts.append(
                            f"<|start|>assistant to={_muse_esc_header(tc['name'])}<|message|>"
                            f"{_render_atem_tool_call(tc['name'], tc['arguments'])}{tc_end}"
                        )
                elif body_str or not turn["thinking"]:
                    parts.append(f"<|start|>assistant to=user<|message|>{body_str}<|eot|>")
            elif role == "tool":
                tname = turn.get("name") or turn.get("tool_call_id") or "tool"
                parts.append(
                    f'<|start|>tool {_muse_esc_header(tname)}<|message|><tool_output name="{_muse_esc_attr(tname)}">\n'
                    f"{_muse_esc(turn['content'])}\n</tool_output><|eot|>"
                )
            else:
                parts.append(f"<|start|>user<|message|>{_muse_esc(turn['text'])}<|eot|>")
        if (thinking_disabled or effort == "off") and not norm_tools:
            parts.append("<|start|>assistant to=user<|message|>")
        else:
            parts.append("<|start|>assistant")
        return "".join(parts), tool_schemas, False, family

    # 5. Llama 3 / 3.1 / 3.2 / 3.3 & DeepSeek-R1-Distill-Llama
    if family == "llama3":
        parts = ["<|begin_of_text|>"]
        sys_chunks = [c for c in (caller_sys, tools_sec) if c]
        if sys_chunks:
            parts.append("<|start_header_id|>system<|end_header_id|>\n\n" + "\n\n".join(sys_chunks) + "<|eot_id|>")
        for turn in turns:
            role = turn["role"]
            if role == "assistant":
                call_str = "".join(_render_json_tool_call(c["name"], c["arguments"]) for c in turn["tool_calls"])
                th = f"<think>\n{turn['thinking']}\n</think>\n" if turn["thinking"] else ""
                body_str = (turn["text"].strip() + ("\n" if turn["text"].strip() and call_str else "") + call_str).strip()
                parts.append(f"<|start_header_id|>assistant<|end_header_id|>\n\n{th}{body_str}<|eot_id|>")
            elif role == "tool":
                parts.append(f"<|start_header_id|>ipython<|end_header_id|>\n\n{turn['content']}<|eot_id|>")
            else:
                parts.append(f"<|start_header_id|>user<|end_header_id|>\n\n{turn['text']}<|eot_id|>")
        parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(parts), tool_schemas, False, family

    # 6. DeepSeek-R1 native
    if family == "deepseek_r1":
        parts = ["<｜begin▁of▁sentence｜>"]
        sys_chunks = [c for c in (caller_sys, tools_sec) if c]
        if sys_chunks:
            parts.append("\n\n".join(sys_chunks) + "\n\n")
        for turn in turns:
            role = turn["role"]
            if role == "assistant":
                call_str = "".join(_render_json_tool_call(c["name"], c["arguments"]) for c in turn["tool_calls"])
                th = f"<think>\n{turn['thinking']}\n</think>\n" if turn["thinking"] else ""
                body_str = (turn["text"].strip() + ("\n" if turn["text"].strip() and call_str else "") + call_str).strip()
                parts.append(f"<｜Assistant｜>{th}{body_str}<｜end▁of▁sentence｜>")
            elif role == "tool":
                parts.append(f"<｜User｜><tool_response>\n{turn['content']}\n</tool_response>")
            else:
                parts.append(f"<｜User｜>{turn['text']}")
        parts.append("<｜Assistant｜>")
        return "".join(parts), tool_schemas, False, family

    # 7. Mistral / Mixtral
    if family == "mistral":
        has_native_avail = "[AVAILABLE_TOOLS]" in t2i and "[/AVAILABLE_TOOLS]" in t2i
        parts = []
        if has_native_avail and norm_tools:
            parts.append("[AVAILABLE_TOOLS] " + json.dumps(norm_tools, ensure_ascii=False) + " [/AVAILABLE_TOOLS]")
            sys_prefix = (caller_sys + "\n\n") if caller_sys else ""
        else:
            sys_chunks = [c for c in (caller_sys, tools_sec) if c]
            sys_prefix = ("\n\n".join(sys_chunks) + "\n\n") if sys_chunks else ""
        first_user = True
        for turn in turns:
            role = turn["role"]
            if role == "user":
                pref = sys_prefix if first_user else ""
                first_user = False
                parts.append(f"[INST] {pref}{turn['text']} [/INST]")
            elif role == "tool":
                if "[TOOL_RESULTS]" in t2i:
                    tr = json.dumps([{"content": turn["content"], "call_id": turn["tool_call_id"] or ""}], ensure_ascii=False)
                    parts.append(f"[TOOL_RESULTS] {tr} [/TOOL_RESULTS]")
                else:
                    parts.append(f"[INST] <tool_response>\n{turn['content']}\n</tool_response> [/INST]")
            elif role == "assistant":
                if has_native_avail and turn["tool_calls"] and "[TOOL_CALLS]" in t2i:
                    tc_list = [{"name": c["name"], "arguments": c["arguments"]} for c in turn["tool_calls"]]
                    parts.append(f"[TOOL_CALLS] {json.dumps(tc_list, ensure_ascii=False)}</s> ")
                else:
                    call_str = "".join(_render_json_tool_call(c["name"], c["arguments"]) for c in turn["tool_calls"])
                    body_str = (turn["text"].strip() + ("\n" if turn["text"].strip() and call_str else "") + call_str).strip()
                    parts.append(f" {body_str}</s> ")
        return "".join(parts), tool_schemas, False, family

    # 8. Plain fallback
    flat_msgs: list[dict[str, str]] = []
    sys_chunks = [c for c in (caller_sys, tools_sec) if c]
    if sys_chunks:
        flat_msgs.append({"role": "system", "content": "\n\n".join(sys_chunks)})
    for turn in turns:
        if turn["role"] == "assistant":
            call_str = "".join(_render_json_tool_call(c["name"], c["arguments"]) for c in turn["tool_calls"])
            flat_msgs.append({"role": "assistant", "content": (turn["text"].strip() + "\n" + call_str).strip()})
        elif turn["role"] == "tool":
            flat_msgs.append({"role": "user", "content": f"<tool_response>\n{turn['content']}\n</tool_response>"})
        else:
            flat_msgs.append({"role": "user", "content": turn["text"]})
    return tokenizer.format_chat_prompt(flat_msgs), tool_schemas, False, family


def _longest_tag_prefix_suffix(buf: str, tag: str) -> int:
    max_check = min(len(buf), len(tag) - 1)
    for k in range(max_check, 0, -1):
        if tag.startswith(buf[-k:]):
            return k
    return 0


def _longest_any_tag_prefix_suffix(buf: str, tags: tuple[str, ...]) -> int:
    best = 0
    for tag in tags:
        k = _longest_tag_prefix_suffix(buf, tag)
        if k > best:
            best = k
    return best


def _make_tool_event(fn_name: str, fn_args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return (
        "tool_use",
        {
            "id": f"toolu_{uuid.uuid4().hex[:24]}",
            "name": fn_name,
            "input": fn_args,
        },
    )


class ToolCallStreamParser:
    """Real-time parser mapping reasoning + tool calls across ALL HARP-Q model families into typed events.

    Emits tuples of:
      - ``("thinking", delta_str)``
      - ``("text", delta_str)``
      - ``("tool_use", {"id": "toolu_...", "name": str, "input": dict})``
    """

    _THINK_OPEN = "<think>"
    _THINK_CLOSE = "</think>"
    _TC_OPEN = "<tool_call>"
    _TC_CLOSE = "</tool_call>"
    _BARE_FN = "<function="
    _FN_CLOSE = "</function>"
    _MISTRAL_TC = "[TOOL_CALLS]"
    _LLAMA_PY = "<|python_tag|>"
    _H_CHAN = "<|channel|>"
    _H_MSG = "<|message|>"
    _H_CALL = "<|call|>"
    _MG_START = "<|start|>"
    _MG_EOM = "<|eom|>"
    _MG_ATEM_OPEN = "<atem:function_calls>"
    _MG_ATEM_INVOKE = "<atem:invoke"
    _MG_ATEM_CLOSE = "</atem:function_calls>"

    def __init__(
        self,
        *,
        tool_schemas: dict[str, dict[str, Any]] | None = None,
        prefilled_thinking: bool = False,
        enable_tool_parsing: bool = True,
        family: str = "qwen4",
    ) -> None:
        self._tool_schemas = tool_schemas or {}
        self._enable_tools = enable_tool_parsing
        self._family = family
        if family == "muse_glimmer" and not prefilled_thinking:
            self._state = "mg_header"
        else:
            self._state = "thinking" if prefilled_thinking else "start"
        # States: start | thinking | text | tool_call | raw_json_tool | h_header | h_analysis | h_tool | h_final
        #         | mg_header | mg_self | mg_final | mg_tool
        self._buf = ""
        self._strip_leading_nl = False
        self._strip_redundant_think_open = prefilled_thinking
        self._h_tool_name = ""
        self._mg_tool_name = ""

    def _open_tool_tags(self) -> tuple[str, ...]:
        if not self._enable_tools:
            return ()
        tags = [self._TC_OPEN, self._BARE_FN, self._MISTRAL_TC, self._LLAMA_PY]
        if self._family == "harmony":
            tags.append(self._H_CHAN)
        return tuple(tags)

    def _enter_open_tag(self, tag: str, rem: str) -> list[tuple[str, Any]]:
        if tag == self._TC_OPEN:
            self._state = "tool_call"
            self._buf = ""
            return self.feed(rem) if rem else []
        if tag == self._BARE_FN:
            self._state = "bare_xml_fn"
            self._buf = self._BARE_FN
            return self.feed(rem) if rem else []
        if tag == self._H_CHAN:
            self._state = "h_header"
            self._buf = ""
            return self.feed(rem) if rem else []
        self._state = "raw_json_tool"
        self._buf = ""
        return self.feed(rem) if rem else []

    def _emit_bare_xml_fn(self, raw_block: str) -> list[tuple[str, Any]]:
        parsed_calls = parse_tool_calls_inner(raw_block, self._tool_schemas)
        if parsed_calls:
            # Guard against false positives on ordinary prose when tool schemas are declared
            if not self._tool_schemas or any(fn_name in self._tool_schemas for fn_name, _ in parsed_calls):
                valid = (
                    [c for c in parsed_calls if c[0] in self._tool_schemas]
                    if self._tool_schemas
                    else parsed_calls
                )
                return [_make_tool_event(fn_name, fn_args) for fn_name, fn_args in valid]
        return [("text", raw_block)]

    def _find_earliest(self, text: str, tags: tuple[str, ...]) -> tuple[int, str]:
        best_idx = -1
        best_tag = ""
        for tag in tags:
            idx = text.find(tag)
            if idx != -1 and (best_idx == -1 or idx < best_idx):
                best_idx = idx
                best_tag = tag
        return best_idx, best_tag

    def _emit_mg_tool_block(self, raw_block: str) -> list[tuple[str, Any]]:
        fn_hint = self._mg_tool_name
        self._mg_tool_name = ""
        parsed_calls = _parse_atem_calls(raw_block, self._tool_schemas)
        if not parsed_calls:
            parsed_calls = parse_tool_calls_inner(raw_block, self._tool_schemas)
        if parsed_calls:
            resolved_calls = [
                (_resolve_declared_tool_name(fn_name, self._tool_schemas), fn_args)
                for fn_name, fn_args in parsed_calls
            ]
            return [_make_tool_event(fn_name, fn_args) for fn_name, fn_args in resolved_calls]
        # Fallback when model emitted JSON args directly under `to=<func_name>` (or zero-arg tool call)
        resolved_hint = _resolve_declared_tool_name(fn_hint, self._tool_schemas) if fn_hint else ""
        is_valid_hint = bool(
            resolved_hint
            and resolved_hint.lower() not in ("tool", "self", "user", "commentary", "assistant")
            and (not self._tool_schemas or resolved_hint in self._tool_schemas)
        )
        if is_valid_hint:
            objs = _extract_json_objects_tolerant(raw_block)
            if objs and isinstance(objs[0], dict):
                return [
                    _make_tool_event(
                        resolved_hint,
                        _coerce_args_dict(objs[0], resolved_hint, self._tool_schemas),
                    )
                ]
            if not raw_block.strip():
                return [_make_tool_event(resolved_hint, {})]
        return [("text", raw_block)] if raw_block else []

    def _enter_mg_recipient(self, recip: str) -> None:
        r = recip.strip()
        if r == "self":
            self._state = "mg_self"
        elif r in ("user", "commentary"):
            self._state = "mg_final"
        elif self._enable_tools:
            self._mg_tool_name = r
            self._state = "mg_tool"
        else:
            self._state = "mg_final"

    def feed(self, chunk: str) -> list[tuple[str, Any]]:
        if not chunk:
            return []
        events: list[tuple[str, Any]] = []

        if self._state == "mg_header":
            self._buf += chunk
            idx = self._buf.find(self._H_MSG)
            if idx != -1:
                hdr = self._buf[:idx].strip()
                after = self._buf[idx + len(self._H_MSG) :]
                self._buf = ""
                m = _MUSE_HEADER_RE.match(hdr)
                if m:
                    self._enter_mg_recipient(m.group("recipient"))
                else:
                    self._state = "mg_final"
                if after:
                    events.extend(self.feed(after))
                return events
            # Fallback: model followed the few-shot example `to=func_name\n\n<atem:function_calls>` without <|message|>
            if self._enable_tools:
                t_idx, t_tag = self._find_earliest(
                    self._buf,
                    (self._MG_ATEM_OPEN, self._MG_ATEM_INVOKE, self._TC_OPEN),
                )
                if t_idx != -1:
                    prefix_hdr = self._buf[:t_idx].strip()
                    rest = self._buf[t_idx:]
                    self._buf = ""
                    m_pre = _MUSE_HEADER_RE.match(prefix_hdr)
                    self._mg_tool_name = m_pre.group("recipient").strip() if m_pre else ""
                    if t_tag == self._TC_OPEN:
                        self._state = "tool_call"
                        rest = rest[len(self._TC_OPEN) :]
                    else:
                        self._state = "mg_tool"
                    if rest:
                        events.extend(self.feed(rest))
                    return events
            # Fallback: model wrote `to=self\n...`, `to=user\n...`, `to=commentary\n...`, or `to=FUNC\n...` without <|message|>
            m_inl = _MUSE_INLINE_HEADER_RE.match(self._buf)
            if m_inl is not None:
                recip = m_inl.group("recipient").strip()
                rest = m_inl.group("rest")
                if rest.strip():
                    self._buf = ""
                    self._enter_mg_recipient(recip)
                    events.extend(self.feed(rest))
                    return events
            ls = self._buf.lstrip()
            if not ls:
                return events
            # Check if buffer could still be a Muse-Glimmer header ("to=...", "assistant to=...", "<|start|>assistant to=...")
            hdr_prefixes = (self._MG_START, "assistant", "to=")
            could_be_hdr = (
                any(ls.startswith(p) or p.startswith(ls) for p in hdr_prefixes)
                and len(self._buf) <= 256
            )
            if could_be_hdr:
                return events
            out = self._buf
            self._buf = ""
            self._state = "mg_final"
            events.extend(self.feed(out))
            return events

        if self._state == "mg_self":
            self._buf += chunk
            self_cands = (
                (self._MG_EOM, self._MG_START, self._MG_ATEM_OPEN, self._MG_ATEM_INVOKE)
                if self._enable_tools
                else (self._MG_EOM, self._MG_START)
            )
            idx, tag = self._find_earliest(self._buf, self_cands)
            if idx != -1:
                before = self._buf[:idx]
                after = self._buf[idx + len(tag) :]
                self._buf = ""
                if before:
                    events.append(("thinking", before))
                if tag in (self._MG_EOM, self._MG_START):
                    self._state = "mg_header"
                else:
                    self._mg_tool_name = ""
                    self._state = "mg_tool"
                    self._buf = tag
                if after:
                    events.extend(self.feed(after))
                return events
            hold = _longest_any_tag_prefix_suffix(self._buf, self_cands)
            emit_len = len(self._buf) - hold
            if emit_len > 0:
                events.append(("thinking", self._buf[:emit_len]))
                self._buf = self._buf[emit_len:]
            return events

        if self._state == "mg_tool":
            self._buf += chunk
            end_idx, end_tag = self._find_earliest(
                self._buf,
                (self._MG_EOM, self._MG_ATEM_CLOSE, self._MG_START),
            )
            if end_idx != -1:
                if end_tag == self._MG_ATEM_CLOSE:
                    raw_block = self._buf[: end_idx + len(end_tag)]
                    after = self._buf[end_idx + len(end_tag) :]
                    self._buf = ""
                    events.extend(self._emit_mg_tool_block(raw_block))
                    self._state = "mg_final"
                    self._strip_leading_nl = True
                else:
                    raw_block = self._buf[:end_idx]
                    after = self._buf[end_idx + len(end_tag) :]
                    self._buf = ""
                    events.extend(self._emit_mg_tool_block(raw_block))
                    self._state = "mg_header"
                if after:
                    events.extend(self.feed(after))
            return events

        if self._state == "mg_final":
            self._buf += chunk
            cands = (
                (self._MG_EOM, self._MG_START, self._MG_ATEM_OPEN, self._MG_ATEM_INVOKE, self._TC_OPEN, self._BARE_FN)
                if self._enable_tools
                else (self._MG_EOM, self._MG_START)
            )
            if self._strip_leading_nl:
                if not self._buf.strip():
                    return events
                ls = self._buf.lstrip()
                for tag in cands:
                    if ls.startswith(tag):
                        rem = ls[len(tag) :]
                        self._strip_leading_nl = False
                        self._buf = ""
                        if tag in (self._MG_EOM, self._MG_START):
                            self._state = "mg_header"
                        elif tag in (self._MG_ATEM_OPEN, self._MG_ATEM_INVOKE):
                            self._mg_tool_name = ""
                            self._state = "mg_tool"
                            self._buf = tag
                        elif tag == self._BARE_FN:
                            self._state = "bare_xml_fn"
                            self._buf = self._BARE_FN
                        else:
                            self._state = "tool_call"
                        if rem:
                            events.extend(self.feed(rem))
                        return events
                if any(tag.startswith(ls) for tag in cands):
                    return events
                self._buf = self._buf.lstrip("\r\n")
                self._strip_leading_nl = False
            idx, tag = self._find_earliest(self._buf, cands)
            if idx != -1:
                before = self._buf[:idx]
                after = self._buf[idx + len(tag) :]
                self._buf = ""
                if before:
                    events.append(("text", before))
                if tag in (self._MG_EOM, self._MG_START):
                    self._state = "mg_header"
                elif tag in (self._MG_ATEM_OPEN, self._MG_ATEM_INVOKE):
                    self._mg_tool_name = ""
                    self._state = "mg_tool"
                    self._buf = tag
                elif tag == self._BARE_FN:
                    self._state = "bare_xml_fn"
                    self._buf = self._BARE_FN
                else:
                    self._state = "tool_call"
                if after:
                    events.extend(self.feed(after))
                return events
            hold = _longest_any_tag_prefix_suffix(self._buf, cands)
            emit_len = len(self._buf) - hold
            if emit_len > 0:
                events.append(("text", self._buf[:emit_len]))
                self._buf = self._buf[emit_len:]
            return events

        if self._state == "start":
            self._buf += chunk
            ls = self._buf.lstrip()
            if not ls:
                return events
            if ls.startswith(self._THINK_OPEN):
                rem = ls[len(self._THINK_OPEN) :]
                self._buf = ""
                self._state = "thinking"
                if rem:
                    events.extend(self.feed(rem))
                return events
            if self._family == "harmony" and ls.startswith(self._H_CHAN):
                rem = ls[len(self._H_CHAN) :]
                self._buf = ""
                self._state = "h_header"
                if rem:
                    events.extend(self.feed(rem))
                return events
            if self._enable_tools:
                for tag in (self._TC_OPEN, self._BARE_FN, self._MISTRAL_TC, self._LLAMA_PY):
                    if ls.startswith(tag):
                        rem = ls[len(tag) :]
                        events.extend(self._enter_open_tag(tag, rem))
                        return events
            # Check prefix of any start tag
            start_cands = [self._THINK_OPEN]
            if self._family == "harmony":
                start_cands.append(self._H_CHAN)
            if self._enable_tools:
                start_cands.extend([self._TC_OPEN, self._BARE_FN, self._MISTRAL_TC, self._LLAMA_PY])
            if any(tag.startswith(ls) for tag in start_cands):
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
            leak_m = _THINK_TOOL_LEAK_RE.search(self._buf) if self._enable_tools else None
            if leak_m is not None and (idx == -1 or leak_m.start() < idx):
                # Model emitted <tool_call><function= / <tool_call>{ without closing </think> first
                before = self._buf[: leak_m.start()]
                after = self._buf[leak_m.start() + len(self._TC_OPEN) :]
                self._buf = ""
                self._state = "tool_call"
                if before:
                    events.append(("thinking", before))
                if after:
                    events.extend(self.feed(after))
                return events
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
            if self._enable_tools:
                tc_idx = self._buf.find(self._TC_OPEN)
                if tc_idx != -1:
                    after_tc = self._buf[tc_idx + len(self._TC_OPEN) :]
                    # Hold while deciding whether <tool_call> is followed by <function / <invoke / { / [
                    stripped_after = after_tc.lstrip()
                    if not stripped_after or any(
                        p.startswith(stripped_after) for p in ("<function", "<invoke")
                    ):
                        if tc_idx > 0:
                            events.append(("thinking", self._buf[:tc_idx]))
                            self._buf = self._buf[tc_idx:]
                        return events
            cands = (self._THINK_CLOSE, self._TC_OPEN) if self._enable_tools else (self._THINK_CLOSE,)
            hold = _longest_any_tag_prefix_suffix(self._buf, cands)
            emit_len = len(self._buf) - hold
            if emit_len > 0:
                events.append(("thinking", self._buf[:emit_len]))
                self._buf = self._buf[emit_len:]
            return events

        if self._state == "h_header":
            self._buf += chunk
            idx = self._buf.find(self._H_MSG)
            if idx != -1:
                hdr = self._buf[:idx].strip()
                after = self._buf[idx + len(self._H_MSG) :]
                self._buf = ""
                m = _HARMONY_HEADER_RE.match(hdr)
                chan = m.group("channel").lower() if m else hdr.lower()
                recip = (m.group("recipient") or "") if m else ""
                if chan == "analysis":
                    self._state = "h_analysis"
                elif self._enable_tools and recip.startswith("functions."):
                    self._h_tool_name = recip[len("functions.") :]
                    self._state = "h_tool"
                else:
                    self._state = "h_final"
                if after:
                    events.extend(self.feed(after))
            return events

        if self._state == "h_analysis":
            self._buf += chunk
            idx = self._buf.find(self._H_CHAN)
            if idx != -1:
                before = self._buf[:idx]
                after = self._buf[idx + len(self._H_CHAN) :]
                self._buf = ""
                self._state = "h_header"
                if before:
                    events.append(("thinking", before))
                if after:
                    events.extend(self.feed(after))
                return events
            hold = _longest_tag_prefix_suffix(self._buf, self._H_CHAN)
            emit_len = len(self._buf) - hold
            if emit_len > 0:
                events.append(("thinking", self._buf[:emit_len]))
                self._buf = self._buf[emit_len:]
            return events

        if self._state == "h_tool":
            self._buf += chunk
            end_idx, end_tag = self._find_earliest(self._buf, (self._H_CALL, self._H_CHAN))
            if end_idx != -1:
                payload = self._buf[:end_idx].strip()
                after = self._buf[end_idx + len(end_tag) :]
                self._buf = ""
                fn_name = self._h_tool_name
                self._h_tool_name = ""
                try:
                    parsed_obj = json.loads(payload) if payload else {}
                except (ValueError, TypeError):
                    parsed_obj = {}
                args = _coerce_args_dict(parsed_obj if isinstance(parsed_obj, dict) else {}, fn_name, self._tool_schemas)
                events.append(_make_tool_event(fn_name, args))
                if end_tag == self._H_CHAN:
                    self._state = "h_header"
                else:
                    self._state = "text"
                    self._strip_leading_nl = True
                if after:
                    events.extend(self.feed(after))
            return events

        if self._state == "h_final":
            self._buf += chunk
            cands = (self._H_CHAN, self._TC_OPEN) if self._enable_tools else (self._H_CHAN,)
            idx, tag = self._find_earliest(self._buf, cands)
            if idx != -1:
                before = self._buf[:idx]
                after = self._buf[idx + len(tag) :]
                self._buf = ""
                if before:
                    events.append(("text", before))
                self._state = "h_header" if tag == self._H_CHAN else "tool_call"
                if after:
                    events.extend(self.feed(after))
                return events
            hold = _longest_any_tag_prefix_suffix(self._buf, cands)
            emit_len = len(self._buf) - hold
            if emit_len > 0:
                events.append(("text", self._buf[:emit_len]))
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
                parsed_calls = parse_tool_calls_inner(inner, self._tool_schemas)
                if parsed_calls:
                    for fn_name, fn_args in parsed_calls:
                        events.append(_make_tool_event(fn_name, fn_args))
                else:
                    events.append(("text", f"{self._TC_OPEN}{inner}{self._TC_CLOSE}"))
                if after:
                    events.extend(self.feed(after))
            return events

        if self._state == "bare_xml_fn":
            self._buf += chunk
            end_idx, end_tag = self._find_earliest(self._buf, (self._FN_CLOSE, self._TC_CLOSE))
            if end_idx != -1:
                raw_block = self._buf[: end_idx + len(end_tag)]
                after = self._buf[end_idx + len(end_tag) :]
                self._buf = ""
                self._state = "text"
                self._strip_leading_nl = True
                events.extend(self._emit_bare_xml_fn(raw_block))
                if after:
                    events.extend(self.feed(after))
            return events

        if self._state == "raw_json_tool":
            # Accumulates Mistral [TOOL_CALLS] [...] or Llama <|python_tag|>{...} until end of turn
            self._buf += chunk
            return events

        # self._state == "text"
        self._buf += chunk
        open_tags = self._open_tool_tags()
        if self._strip_leading_nl:
            if not self._buf.strip():
                return events
            ls = self._buf.lstrip()
            if open_tags:
                for tag in open_tags:
                    if ls.startswith(tag):
                        rem = ls[len(tag) :]
                        self._strip_leading_nl = False
                        events.extend(self._enter_open_tag(tag, rem))
                        return events
                if any(tag.startswith(ls) for tag in open_tags):
                    return events
            self._buf = self._buf.lstrip("\r\n")
            self._strip_leading_nl = False

        if open_tags:
            idx, tag = self._find_earliest(self._buf, open_tags)
            if idx != -1:
                before = self._buf[:idx]
                after = self._buf[idx + len(tag) :]
                if before.strip():
                    events.append(("text", before))
                events.extend(self._enter_open_tag(tag, after))
                return events
            hold = _longest_any_tag_prefix_suffix(self._buf, open_tags)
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
            if self._state == "h_tool" and self._h_tool_name:
                fn_name = self._h_tool_name
                self._h_tool_name = ""
                return [_make_tool_event(fn_name, {})]
            if self._state == "mg_tool" and self._mg_tool_name:
                return self._emit_mg_tool_block("")
            return []
        out = self._buf
        self._buf = ""
        if self._state in ("thinking", "h_analysis", "mg_self"):
            return [("thinking", out)]
        if self._state == "mg_header":
            stripped = out.strip()
            if not stripped or _MUSE_HEADER_RE.match(stripped) or stripped in ("assistant", "<|start|>", "to="):
                return []
            if self._enable_tools and ("<atem:invoke" in out or "<atem:function_calls>" in out or "<tool_call>" in out):
                return self._emit_mg_tool_block(out)
            m_inl = _MUSE_INLINE_HEADER_RE.match(out)
            if m_inl is not None:
                recip = m_inl.group("recipient").strip()
                rest = m_inl.group("rest")
                if recip == "self":
                    return [("thinking", rest)] if rest else []
                if recip in ("user", "commentary"):
                    return [("text", rest)] if rest else []
                if self._enable_tools:
                    self._mg_tool_name = recip
                    return self._emit_mg_tool_block(rest)
            return [("text", out)]
        if self._state == "mg_tool":
            return self._emit_mg_tool_block(out)
        if self._state == "h_tool" and self._h_tool_name:
            fn_name = self._h_tool_name
            self._h_tool_name = ""
            try:
                parsed_obj = json.loads(out.strip()) if out.strip() else {}
            except (ValueError, TypeError):
                parsed_obj = {}
            args = _coerce_args_dict(parsed_obj if isinstance(parsed_obj, dict) else {}, fn_name, self._tool_schemas)
            return [_make_tool_event(fn_name, args)]
        if self._state == "bare_xml_fn":
            return self._emit_bare_xml_fn(out)
        if self._state in ("tool_call", "raw_json_tool"):
            parsed_calls = parse_tool_calls_inner(out, self._tool_schemas)
            if parsed_calls:
                return [_make_tool_event(fn_name, fn_args) for fn_name, fn_args in parsed_calls]
            prefix = self._TC_OPEN if self._state == "tool_call" else ""
            return [("text", f"{prefix}{out}")]
        if self._strip_leading_nl and not out.strip():
            return []
        return [("text", out)]


def parse_output_to_structured(
    text: str,
    *,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
    prefilled_thinking: bool = False,
    enable_tool_parsing: bool = True,
    family: str = "qwen4",
) -> tuple[list[dict[str, Any]], bool]:
    """Parse complete model output into Anthropic-style blocks (thinking/text/tool_use) + has_tool_use."""
    parser = ToolCallStreamParser(
        tool_schemas=tool_schemas,
        prefilled_thinking=prefilled_thinking,
        enable_tool_parsing=enable_tool_parsing,
        family=family,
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


def blocks_to_openai_message(blocks: list[dict[str, Any]]) -> tuple[dict[str, Any], bool]:
    """Convert structured blocks into an OpenAI assistant message dict + has_tool_calls."""
    text_parts: list[str] = []
    think_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for b in blocks:
        bt = b["type"]
        if bt == "thinking" and b.get("thinking"):
            think_parts.append(b["thinking"])
        elif bt == "text" and b.get("text"):
            text_parts.append(b["text"])
        elif bt == "tool_use":
            tool_calls.append(
                {
                    "id": b["id"].replace("toolu_", "call_", 1) if b["id"].startswith("toolu_") else b["id"],
                    "type": "function",
                    "function": {
                        "name": b["name"],
                        "arguments": json.dumps(b["input"], ensure_ascii=False),
                    },
                }
            )
    content = "".join(text_parts)
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": content if (content or not tool_calls) else None,
    }
    if think_parts:
        msg["reasoning_content"] = "\n".join(think_parts)
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg, bool(tool_calls)


def blocks_to_ollama_message(blocks: list[dict[str, Any]]) -> tuple[dict[str, Any], bool]:
    """Convert structured blocks into an Ollama assistant message dict + has_tool_calls."""
    text_parts: list[str] = []
    think_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for b in blocks:
        bt = b["type"]
        if bt == "thinking" and b.get("thinking"):
            think_parts.append(b["thinking"])
        elif bt == "text" and b.get("text"):
            text_parts.append(b["text"])
        elif bt == "tool_use":
            call_id = b["id"].replace("toolu_", "call_", 1) if str(b.get("id", "")).startswith("toolu_") else b.get("id")
            tool_calls.append(
                {
                    "id": call_id,
                    "function": {
                        "name": b["name"],
                        "arguments": b["input"],
                    },
                }
            )
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(text_parts),
    }
    if think_parts:
        msg["thinking"] = "\n".join(think_parts)
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg, bool(tool_calls)
