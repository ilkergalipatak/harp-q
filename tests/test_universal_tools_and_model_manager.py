"""Deterministic unit & HTTP tests for universal multi-family tool calling and Ollama-style ModelManager."""

from __future__ import annotations

import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from harpq import cli
from harpq.engine_session import GenerationResult
from harpq.gguf_tokenizer import GgufTokenizer
from harpq.model_manager import ModelEntry, ModelManager, _make_entry, parse_keep_alive
from harpq.scheduler import SchedulerConfig
from harpq.server import create_server
from harpq.tool_calling import (
    ToolCallStreamParser,
    build_tool_aware_prompt,
    detect_tool_family,
    parse_output_to_structured,
)


def _http_req(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], Any]:
    hdrs = dict(headers or {})
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            raw = resp.read().decode("utf-8")
            ctype = resp.headers.get("Content-Type", "")
            out_hdrs = {k.lower(): v for k, v in resp.headers.items()}
            if "application/json" in ctype:
                return resp.status, out_hdrs, json.loads(raw)
            return resp.status, out_hdrs, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        out_hdrs = {k.lower(): v for k, v in exc.headers.items()}
        try:
            body: Any = json.loads(raw)
        except Exception:
            body = raw
        return exc.code, out_hdrs, body


@dataclass
class _FakePack:
    pack_dir: Path
    format: str
    model_name: str
    disk_bytes: int = 2_000_000_000
    n_layers: int = 8
    hidden: int = 512
    inter: int = 1024
    n_heads: int = 8
    n_kv_heads: int = 2
    vocab: int = 1024
    n_experts: int = 0
    top_k: int = 0
    min_vram_gb: float = 2.0
    recommended_vram_gb: float = 4.0
    manifest: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.manifest is None:
            self.manifest = {"architecture": self.format.lower(), "max_seq": 8192}


@dataclass
class _FakePlan:
    pack_info: _FakePack
    engine_mode: str = "resident_p2"
    vram_budget_gb: float = 8.0
    max_seq: int = 8192


class _FakeModelSession:
    def __init__(
        self,
        pack: _FakePack,
        tokenizer: GgufTokenizer,
        *,
        replicas: int = 1,
        output_text: str = "hello",
        stream_chunks: list[str] | None = None,
    ) -> None:
        self.plan = _FakePlan(pack_info=pack)
        self.tokenizer = tokenizer
        self.replicas = replicas
        self.output_text = output_text
        self.stream_chunks = stream_chunks
        self.started = False
        self.closed = False
        self.calls: list[str] = []
        self.hold_event = threading.Event()
        self.hold_event.set()
        self.in_generate = threading.Event()

    def start(self) -> None:
        self.started = True

    def close(self) -> None:
        self.closed = True

    def telemetry(self) -> dict[str, Any]:
        return {
            "ready": not self.closed,
            "model_name": self.plan.pack_info.model_name,
            "format": self.plan.pack_info.format,
            "engine_mode": self.plan.engine_mode,
            "vram_budget_gb": self.plan.vram_budget_gb,
            "max_seq": self.plan.max_seq,
            "gpu_ids": list(range(self.replicas)),
            "gpu_count": self.replicas,
            "active_replicas": self.replicas,
            "multi_gpu_strategy": "replica" if self.replicas > 1 else "single",
            "gpu_vram_used_gb": 4.0 * self.replicas,
            "host_peak_rss_gb": 0.25,
            "combined_vram_plus_ram_gb": 4.0 * self.replicas + 0.25,
            "total_requests": len(self.calls),
            "total_prompt_tokens": len(self.calls) * 12,
            "total_completion_tokens": len(self.calls) * 6,
            "last_request": {"steady_tok_s": 210.0, "ttft_ms": 10.0},
        }

    def generate(
        self,
        *,
        prompt_text: str,
        max_tokens: int = 128,
        stop_strings: list[str] | None = None,
        spec_mode: str = "default",
        spec_k: int = 0,
    ) -> GenerationResult:
        self.calls.append(prompt_text)
        self.in_generate.set()
        self.hold_event.wait(timeout=5.0)
        return GenerationResult(
            request_id="req-1",
            text=self.output_text,
            token_ids=[1, 2, 3],
            prompt_tokens=12,
            completion_tokens=6,
            finish_reason="stop",
            ttft_ms=10.0,
            steady_tok_s=210.0,
            gpu_vram_used_gb=4.0 * self.replicas,
            host_peak_rss_gb=0.25,
            steady_odirect_gb_per_tok=0.0,
        )

    def generate_stream(
        self,
        *,
        prompt_text: str,
        max_tokens: int = 128,
        stop_strings: list[str] | None = None,
        spec_mode: str = "default",
        spec_k: int = 0,
    ) -> Iterator[tuple[str, GenerationResult | None]]:
        self.calls.append(prompt_text)
        self.in_generate.set()
        self.hold_event.wait(timeout=5.0)
        chunks = self.stream_chunks if self.stream_chunks is not None else [self.output_text]
        for ch in chunks:
            yield ch, None
        yield "", GenerationResult(
            request_id="req-stream",
            text="".join(chunks),
            token_ids=[1, 2, 3],
            prompt_tokens=12,
            completion_tokens=len(chunks),
            finish_reason="stop",
            ttft_ms=10.0,
            steady_tok_s=210.0,
            gpu_vram_used_gb=4.0 * self.replicas,
            host_peak_rss_gb=0.25,
            steady_odirect_gb_per_tok=0.0,
        )


def _tok_for_family(family: str) -> GgufTokenizer:
    if family == "harmony":
        toks = [
            "<|endoftext|>", "<|return|>", "<|call|>", "<|start|>", "<|end|>",
            "<|message|>", "<|channel|>", "<|constrain|>", "hi",
        ]
        return GgufTokenizer(model_type="gpt2", tokens=toks, token_types=[3] * 8 + [1], model_name="gpt-oss-120b")
    if family == "glm5":
        toks = ["[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "hi"]
        return GgufTokenizer(model_type="gpt2", tokens=toks, token_types=[3] * 10 + [1], model_name="GLM-5.3")
    if family == "llama3":
        toks = ["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|python_tag|>", "<tool_call>", "</tool_call>", "hi"]
        return GgufTokenizer(model_type="gpt2", tokens=toks, token_types=[3] * 7 + [1], model_name="Llama-3.2-1B-Instruct")
    if family == "mistral":
        toks = ["<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "hi"]
        return GgufTokenizer(model_type="llama", tokens=toks, token_types=[3] * 9 + [1], model_name="Mistral-7B-Instruct")
    if family == "deepseek_r1":
        toks = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "<think>", "</think>", "<tool_call>", "</tool_call>", "hi"]
        return GgufTokenizer(model_type="gpt2", tokens=toks, token_types=[3] * 8 + [1], model_name="DeepSeek-R1")
    # chatml / qwen4
    toks = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "hi"]
    return GgufTokenizer(model_type="gpt2", tokens=toks, token_types=[3] * 9 + [1], model_name="Qwen-Model")


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Run shell command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


class UniversalToolCallingTests(unittest.TestCase):
    def test_tokenizer_preserves_all_family_structural_tool_tokens(self) -> None:
        tok = GgufTokenizer(
            model_type="gpt2",
            tokens=[
                "<|endoftext|>",
                "<tool_call>",
                "</tool_call>",
                "[TOOL_CALLS]",
                "<|python_tag|>",
                "<|channel|>",
                "<|constrain|>",
                "<|message|>",
                "<|call|>",
                "ok",
            ],
            token_types=[3] * 9 + [1],
            eos_token_id=0,
            add_bos_token=False,
        )
        decoded = tok.decode(list(range(10)), skip_special_tokens=True)
        self.assertNotIn("<|endoftext|>", decoded)
        for marker in ("<tool_call>", "</tool_call>", "[TOOL_CALLS]", "<|python_tag|>", "<|channel|>", "<|constrain|>", "<|message|>", "<|call|>"):
            self.assertIn(marker, decoded)

    def test_all_seven_model_families_prompt_rendering_and_parsing(self) -> None:
        base_body = {
            "tools": SAMPLE_TOOLS,
            "messages": [
                {"role": "system", "content": "Be exact."},
                {"role": "user", "content": "Read /app/a.py"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "Read", "arguments": '{"file_path": "/app/a.py", "offset": 5}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "name": "Read", "content": "line 5 content"},
            ],
        }

        # 1. GLM-5.3 (HQGLM001)
        tok_glm = _tok_for_family("glm5")
        self.assertEqual(detect_tool_family(tok_glm, "HQGLM001"), "glm5")
        p_glm, sch_glm, pre_glm, fam_glm = build_tool_aware_prompt(base_body, tok_glm, pack_format="HQGLM001")
        self.assertTrue(p_glm.startswith("[gMASK]<sop><|system|>"))
        self.assertIn("<|observation|>line 5 content", p_glm)
        self.assertTrue(p_glm.endswith("<|assistant|><think>"))
        self.assertTrue(pre_glm)
        blks, has_tu = parse_output_to_structured(
            "checking</think>\n<tool_call>\n<function=Read>\n<parameter=file_path>\n/app/b.py\n</parameter>\n<parameter=offset>\n12\n</parameter>\n</function>\n</tool_call>",
            tool_schemas=sch_glm,
            prefilled_thinking=pre_glm,
            family=fam_glm,
        )
        self.assertTrue(has_tu)
        self.assertEqual(blks[0], {"type": "thinking", "thinking": "checking"})
        self.assertEqual(blks[1]["name"], "Read")
        self.assertEqual(blks[1]["input"], {"file_path": "/app/b.py", "offset": 12})
        self.assertIs(type(blks[1]["input"]["offset"]), int)

        # 2. gpt-oss Harmony (HQGOE001) — streaming channel parser
        tok_h = _tok_for_family("harmony")
        p_h, sch_h, pre_h, fam_h = build_tool_aware_prompt(base_body, tok_h, pack_format="HQGOE001")
        self.assertIn("namespace functions {", p_h)
        self.assertIn("<|start|>functions.Read to=assistant<|channel|>commentary<|message|>line 5 content<|end|>", p_h)
        parser_h = ToolCallStreamParser(tool_schemas=sch_h, prefilled_thinking=pre_h, family=fam_h)
        evs = []
        for ch in [
            "<|cha",
            "nnel|>analysis<|mes",
            "sage|>plan bash<|channel|>commentary to=functions.Bash <|constrain|>json<|message|>",
            '{"command": "ls -la"}<|call|>',
        ]:
            evs.extend(parser_h.feed(ch))
        evs.extend(parser_h.flush())
        think_s = "".join(v for k, v in evs if k == "thinking")
        tcalls = [v for k, v in evs if k == "tool_use"]
        self.assertEqual(think_s, "plan bash")
        self.assertEqual(len(tcalls), 1)
        self.assertEqual(tcalls[0]["name"], "Bash")
        self.assertEqual(tcalls[0]["input"], {"command": "ls -la"})

        # 3. Llama 3 / 3.1 / 3.2 (<|python_tag|> + ipython role + integer coercion)
        tok_l3 = _tok_for_family("llama3")
        p_l3, sch_l3, pre_l3, fam_l3 = build_tool_aware_prompt(base_body, tok_l3, pack_format="HQDN0001")
        self.assertIn("<|start_header_id|>ipython<|end_header_id|>\n\nline 5 content<|eot_id|>", p_l3)
        blks_l3, has_l3 = parse_output_to_structured(
            '<|python_tag|>{"name": "Read", "parameters": {"file_path": "/x.py", "offset": "20"}}',
            tool_schemas=sch_l3,
            prefilled_thinking=pre_l3,
            family=fam_l3,
        )
        self.assertTrue(has_l3)
        self.assertEqual(blks_l3[0]["input"], {"file_path": "/x.py", "offset": 20})
        self.assertIs(type(blks_l3[0]["input"]["offset"]), int)

        # 4. Mistral ([AVAILABLE_TOOLS] + [TOOL_CALLS] array + [TOOL_RESULTS])
        tok_m = _tok_for_family("mistral")
        p_m, sch_m, pre_m, fam_m = build_tool_aware_prompt(base_body, tok_m, pack_format="HQDN0001")
        self.assertIn("[AVAILABLE_TOOLS]", p_m)
        self.assertIn("[TOOL_RESULTS]", p_m)
        blks_m, has_m = parse_output_to_structured(
            '[TOOL_CALLS] [{"name": "Bash", "arguments": {"command": "pwd"}}, {"name": "Read", "arguments": {"file_path": "/z.py", "limit": "5"}}]',
            tool_schemas=sch_m,
            prefilled_thinking=pre_m,
            family=fam_m,
        )
        self.assertTrue(has_m)
        self.assertEqual([b["name"] for b in blks_m], ["Bash", "Read"])
        self.assertEqual(blks_m[1]["input"], {"file_path": "/z.py", "limit": 5})

        # 5. Qwen3 / ChatML (<tool_response> + JSON <tool_call>)
        tok_q3 = _tok_for_family("chatml")
        p_q3, sch_q3, pre_q3, fam_q3 = build_tool_aware_prompt(base_body, tok_q3, pack_format="HQMOE001")
        self.assertEqual(fam_q3, "chatml")
        self.assertIn("<tool_response>\nline 5 content\n</tool_response>", p_q3)
        blks_q3, has_q3 = parse_output_to_structured(
            '<think>ok</think>\n<tool_call>\n{"name": "Bash", "arguments": {"command": "uname -a"}}\n</tool_call>',
            tool_schemas=sch_q3,
            prefilled_thinking=pre_q3,
            family=fam_q3,
        )
        self.assertTrue(has_q3)
        self.assertEqual(blks_q3[0]["type"], "thinking")
        self.assertEqual(blks_q3[1]["input"], {"command": "uname -a"})

        # 6. DeepSeek-R1
        tok_ds = _tok_for_family("deepseek_r1")
        p_ds, sch_ds, pre_ds, fam_ds = build_tool_aware_prompt(base_body, tok_ds, pack_format="HQDN0001")
        self.assertTrue(p_ds.startswith("<｜begin▁of▁sentence｜>"))
        self.assertIn("<｜User｜><tool_response>\nline 5 content\n</tool_response>", p_ds)
        blks_ds, has_ds = parse_output_to_structured(
            '<think>step</think><tool_call>{"name": "Bash", "arguments": {"command": "id"}}</tool_call>',
            tool_schemas=sch_ds,
            prefilled_thinking=pre_ds,
            family=fam_ds,
        )
        self.assertTrue(has_ds)
        self.assertEqual(blks_ds[1]["name"], "Bash")

    def test_tolerant_xml_and_json_tool_recovery_vllm_sglang_llamacpp_patterns(self) -> None:
        schemas = {
            "read_file": {
                "type": "object",
                "properties": {"relative_workspace_path": {"type": "string"}},
                "required": ["relative_workspace_path"],
            },
            "edit_file": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "line": {"type": "integer"},
                    "old_string": {"type": "string"},
                },
            },
            "ping": {"type": "object", "properties": {}},
        }

        def _stream_chunks(text: str, *, prefilled: bool = False, step: int = 5) -> list[tuple[str, Any]]:
            p = ToolCallStreamParser(
                tool_schemas=schemas,
                prefilled_thinking=prefilled,
                enable_tool_parsing=True,
                family="qwen4",
            )
            evs: list[tuple[str, Any]] = []
            for i in range(0, len(text), step):
                evs.extend(p.feed(text[i : i + step]))
            evs.extend(p.flush())
            return evs

        # 1. Exact production failure: missing </parameter> AND </function> with inline spaces
        raw1 = "<tool_call> <function=read_file> <parameter=relative_workspace_path> grossToPurchaseForNettoSuppliers.php </tool_call>"
        blks1, has1 = parse_output_to_structured(raw1, tool_schemas=schemas, prefilled_thinking=False, family="qwen4")
        self.assertTrue(has1)
        self.assertEqual(blks1[0]["type"], "tool_use")
        self.assertEqual(blks1[0]["name"], "read_file")
        self.assertEqual(blks1[0]["input"], {"relative_workspace_path": "grossToPurchaseForNettoSuppliers.php"})
        # Also verify token-by-token streaming!
        s1 = [v for k, v in _stream_chunks(raw1, step=3) if k == "tool_use"]
        self.assertEqual(len(s1), 1)
        self.assertEqual(s1[0]["input"], {"relative_workspace_path": "grossToPurchaseForNettoSuppliers.php"})

        # 2. Multi-parameter missing </parameter> + integer coercion
        raw2 = "<tool_call>\n<function=edit_file>\n<parameter=path>a.php\n<parameter=line>42\n</tool_call>"
        blks2, has2 = parse_output_to_structured(raw2, tool_schemas=schemas, prefilled_thinking=False, family="qwen4")
        self.assertTrue(has2)
        self.assertEqual(blks2[0]["name"], "edit_file")
        self.assertEqual(blks2[0]["input"], {"path": "a.php", "line": 42})
        self.assertIs(type(blks2[0]["input"]["line"]), int)

        # 3. Multiline code indentation MUST NOT be stripped (both closed & unclosed </parameter>)
        code_body = "    if ($x) {\n        return 1;\n    }"
        for tail in ("</parameter>\n</function>\n</tool_call>", "\n</tool_call>"):
            raw3 = f"<tool_call>\n<function=edit_file>\n<parameter=old_string>\n{code_body}\n{tail}"
            blks3, has3 = parse_output_to_structured(raw3, tool_schemas=schemas, prefilled_thinking=False, family="qwen4")
            self.assertTrue(has3)
            self.assertEqual(blks3[0]["input"]["old_string"], code_body)

        # 4. Bare <function=...> without outer <tool_call> wrapper (llama.cpp lazy trigger) + prose safety
        raw4 = "Checking file.\n<function=read_file>\n<parameter=relative_workspace_path>grossToPurchaseForNettoSuppliers.php</parameter>\n</function>"
        s4 = _stream_chunks(raw4, step=4)
        t4 = [v for k, v in s4 if k == "tool_use"]
        self.assertEqual(len(t4), 1)
        self.assertEqual(t4[0]["name"], "read_file")
        self.assertEqual(t4[0]["input"], {"relative_workspace_path": "grossToPurchaseForNettoSuppliers.php"})
        # Undeclared <function=demo> stays plain text (no false positive!)
        blks4_prose, has4_prose = parse_output_to_structured(
            "Example: <function=demo><parameter=x>1</parameter></function>",
            tool_schemas=schemas,
            prefilled_thinking=False,
            family="qwen4",
        )
        self.assertFalse(has4_prose)
        self.assertIn("<function=demo>", blks4_prose[0]["text"])

        # 5. Missing </think> before <tool_call><function=...> + thinking prose safety
        raw5 = "Need to inspect php file.<tool_call>\n<function=read_file>\n<parameter=relative_workspace_path>grossToPurchaseForNettoSuppliers.php\n</tool_call>"
        s5 = _stream_chunks(raw5, prefilled=True, step=4)
        think5 = "".join(v for k, v in s5 if k == "thinking")
        tools5 = [v for k, v in s5 if k == "tool_use"]
        self.assertEqual(think5, "Need to inspect php file.")
        self.assertEqual(len(tools5), 1)
        self.assertEqual(tools5[0]["name"], "read_file")
        self.assertEqual(tools5[0]["input"], {"relative_workspace_path": "grossToPurchaseForNettoSuppliers.php"})
        # Mentioning <tool_call> in thinking prose does NOT break thinking!
        s5_prose = _stream_chunks("Remember to use <tool_call> tags properly.</think>All good.", prefilled=True, step=4)
        self.assertIn("<tool_call> tags properly.", "".join(v for k, v in s5_prose if k == "thinking"))
        self.assertEqual("".join(v for k, v in s5_prose if k == "text"), "All good.")

        # 6. GLM-4.5 / GLM-5 native <arg_key>/<arg_value>
        raw6 = "<tool_call>read_file<arg_key>relative_workspace_path</arg_key><arg_value>grossToPurchaseForNettoSuppliers.php</arg_value></tool_call>"
        blks6, has6 = parse_output_to_structured(raw6, tool_schemas=schemas, prefilled_thinking=False, family="glm5")
        self.assertTrue(has6)
        self.assertEqual(blks6[0]["name"], "read_file")
        self.assertEqual(blks6[0]["input"], {"relative_workspace_path": "grossToPurchaseForNettoSuppliers.php"})

        # 7. Claude-style <invoke name="..."><parameter name="..."> + markdown fenced JSON with trailing comma
        raw7 = '<tool_call><invoke name="read_file"><parameter name="relative_workspace_path">a.php</parameter></invoke></tool_call>'
        blks7, has7 = parse_output_to_structured(raw7, tool_schemas=schemas, prefilled_thinking=False, family="qwen4")
        self.assertTrue(has7)
        self.assertEqual(blks7[0]["input"], {"relative_workspace_path": "a.php"})

        raw8 = '<tool_call>\n```json\n{"name": "edit_file", "arguments": {"path": "b.php", "line": "7",},}\n```\n</tool_call>'
        blks8, has8 = parse_output_to_structured(raw8, tool_schemas=schemas, prefilled_thinking=False, family="chatml")
        self.assertTrue(has8)
        self.assertEqual(blks8[0]["input"], {"path": "b.php", "line": 7})

        # 8. Zero-arg tool ignores empty hallucinated parameter
        raw9 = "<tool_call><function=ping><parameter=sql></parameter></function></tool_call>"
        blks9, has9 = parse_output_to_structured(raw9, tool_schemas=schemas, prefilled_thinking=False, family="qwen4")
        self.assertTrue(has9)
        self.assertEqual(blks9[0]["name"], "ping")
        self.assertEqual(blks9[0]["input"], {})


class DynamicModelManagerAndMultiApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.packs = {
            "qwen4-35b-a3b": _FakePack(Path("/tmp/m/qwen4_pack"), "HQQW4001", "Qwen4 35B A3B"),
            "llama-3.2-1b": _FakePack(Path("/tmp/m/llama_pack"), "HQDN0001", "Llama-3.2-1B"),
            "gpt-oss-120b": _FakePack(Path("/tmp/m/gptoss_pack"), "HQGOE001", "gpt-oss-120b"),
        }
        self.tokenizers = {
            "qwen4-35b-a3b": _tok_for_family("chatml"),
            "llama-3.2-1b": _tok_for_family("llama3"),
            "gpt-oss-120b": _tok_for_family("harmony"),
        }
        self.outputs = {
            "qwen4-35b-a3b": (
                "plan bash</think>\n<tool_call>\n<function=Bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>",
                ["plan bash</th", "ink>\n<tool_call>\n<function=Bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>"],
                4,
            ),
            "llama-3.2-1b": (
                '<|python_tag|>{"name": "Read", "parameters": {"file_path": "/etc/hosts", "offset": "2"}}',
                ['<|python_tag|>{"name": "Read", ', '"parameters": {"file_path": "/etc/hosts", "offset": "2"}}'],
                2,
            ),
            "gpt-oss-120b": (
                '<|channel|>analysis<|message|>need ls<|channel|>commentary to=functions.Bash <|constrain|>json<|message|>{"command": "whoami"}<|call|>',
                ['<|channel|>analysis<|message|>need ls', '<|channel|>commentary to=functions.Bash <|constrain|>json<|message|>{"command": "whoami"}<|call|>'],
                1,
            ),
        }
        self.created_sessions: list[tuple[str, _FakeModelSession]] = []
        self.load_lock = threading.Lock()
        self.load_delay_s = 0.0

        def _loader(entry: ModelEntry) -> _FakeModelSession:
            if self.load_delay_s > 0:
                time.sleep(self.load_delay_s)
            out_txt, chunks, reps = self.outputs[entry.model_id]
            sess = _FakeModelSession(
                self.packs[entry.model_id],
                self.tokenizers[entry.model_id],
                replicas=reps,
                output_text=out_txt,
                stream_chunks=chunks,
            )
            with self.load_lock:
                self.created_sessions.append((entry.model_id, sess))
            return sess

        entries = [_make_entry(pk, model_id=mid) for mid, pk in self.packs.items()]
        self.manager = ModelManager(
            entries=entries,
            loader=_loader,
            default_model_id="qwen4-35b-a3b",
            max_loaded_models=1,
            default_keep_alive_s=-1.0,
        )
        self.server = create_server(
            "127.0.0.1",
            0,
            model_manager=self.manager,
            scheduler_config=SchedulerConfig(max_concurrent=1, max_queue_size=16),
            auto_match_concurrency=True,
        )
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thr = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thr.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.manager.close()
        self.thr.join(timeout=2.0)

    def test_lazy_catalog_ondemand_load_hot_swap_coalescing_and_keep_alive(self) -> None:
        # 1. Server boots lazy with 0 loaded models, yet /v1/models and /api/tags advertise ALL 3!
        st, _, health = _http_req(f"{self.base}/health")
        self.assertEqual(st, 200)
        self.assertEqual(health["loaded_models"], [])
        self.assertEqual(health["available_models"], 3)

        st, _, v1m = _http_req(f"{self.base}/v1/models")
        self.assertEqual(st, 200)
        self.assertEqual([m["id"] for m in v1m["data"]], ["qwen4-35b-a3b", "llama-3.2-1b", "gpt-oss-120b"])
        self.assertTrue(all(not m["harpq"]["loaded"] for m in v1m["data"]))
        self.assertTrue(all(m["type"] == "model" and m["max_tokens"] >= 4096 and m["max_input_tokens"] >= 4096 for m in v1m["data"]))

        st, _, tags = _http_req(f"{self.base}/api/tags")
        self.assertEqual(st, 200)
        self.assertEqual(len(tags["models"]), 3)

        st, _, ps0 = _http_req(f"{self.base}/api/ps")
        self.assertEqual(st, 200)
        self.assertEqual(ps0["models"], [])

        # 2. Requesting llama-3.2-1b on OpenAI /v1/chat/completions loads it on-demand + returns OpenAI tool_calls!
        st, _, oai = _http_req(
            f"{self.base}/v1/chat/completions",
            method="POST",
            payload={
                "model": "llama-3.2-1b:latest",
                "tools": SAMPLE_TOOLS,
                "messages": [{"role": "user", "content": "Read /etc/hosts"}],
            },
        )
        self.assertEqual(st, 200)
        self.assertEqual(oai["model"], "llama-3.2-1b")
        self.assertEqual(oai["choices"][0]["finish_reason"], "tool_calls")
        tc = oai["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "Read")
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"file_path": "/etc/hosts", "offset": 2})

        # Scheduler concurrency automatically synced to llama's 2 replicas!
        self.assertEqual(self.server.scheduler.config.max_concurrent, 2)
        st, _, ps1 = _http_req(f"{self.base}/api/ps")
        self.assertEqual([m["name"] for m in ps1["models"]], ["llama-3.2-1b:latest"])

        # 3. Safe in-flight drain during hot-swap: hold request on llama-3.2-1b while gpt-oss-120b swap waits!
        llama_sess = self.created_sessions[-1][1]
        llama_sess.hold_event.clear()
        llama_sess.in_generate.clear()
        inflight_res: list[tuple[int, Any]] = []

        def _hold_llama() -> None:
            st_l, _, b_l = _http_req(
                f"{self.base}/v1/completions",
                method="POST",
                payload={"model": "llama-3.2-1b", "prompt": "hold me"},
            )
            inflight_res.append((st_l, b_l))

        t_hold = threading.Thread(target=_hold_llama)
        t_hold.start()
        self.assertTrue(llama_sess.in_generate.wait(timeout=2.0))

        swap_res: list[tuple[int, Any]] = []

        def _swap_gptoss() -> None:
            st_a, _, b_a = _http_req(
                f"{self.base}/v1/messages?beta=true",
                method="POST",
                payload={
                    "model": "gpt-oss-120b",
                    "tools": [
                        {"name": "Bash", "description": "Run shell", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}
                    ],
                    "messages": [{"role": "user", "content": "Run whoami"}],
                },
            )
            swap_res.append((st_a, b_a))

        t_swap = threading.Thread(target=_swap_gptoss)
        t_swap.start()
        time.sleep(0.08)
        # llama_sess MUST NOT be closed while its in-flight request is still running!
        self.assertFalse(llama_sess.closed)
        llama_sess.hold_event.set()
        t_hold.join(timeout=5.0)
        t_swap.join(timeout=5.0)
        self.assertEqual(inflight_res[0][0], 200)
        st, ant = swap_res[0]
        self.assertEqual(st, 200)
        self.assertTrue(llama_sess.closed)  # Old model VRAM freed cleanly AFTER in-flight request finished!
        self.assertEqual(ant["stop_reason"], "tool_use")
        self.assertEqual(ant["content"][0], {"type": "thinking", "thinking": "need ls"})
        self.assertEqual(ant["content"][1]["name"], "Bash")
        self.assertEqual(ant["content"][1]["input"], {"command": "whoami"})
        self.assertEqual(self.server.scheduler.config.max_concurrent, 1)

        # 4. Concurrent coalesced hot-swap to qwen4:35b-a3b (alias!) via OpenAI streaming + Ollama /api/chat!
        self.load_delay_s = 0.08
        before_loads = len(self.created_sessions)
        results: list[tuple[int, Any]] = []

        def _hit_ollama() -> None:
            st_ol, _, resp_ol = _http_req(
                f"{self.base}/api/chat",
                method="POST",
                payload={
                    "model": "qwen4:35b-a3b",
                    "stream": False,
                    "tools": SAMPLE_TOOLS,
                    "messages": [{"role": "user", "content": "list dir"}],
                },
            )
            results.append((st_ol, resp_ol))

        threads = [threading.Thread(target=_hit_ollama) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        self.load_delay_s = 0.0

        self.assertEqual(len(results), 3)
        self.assertEqual(len(self.created_sessions) - before_loads, 1)  # Loaded ONCE despite 3 concurrent callers!
        for st_r, body_r in results:
            self.assertEqual(st_r, 200)
            self.assertEqual(body_r["message"]["tool_calls"][0]["function"], {"name": "Bash", "arguments": {"command": "ls -la"}})
        self.assertEqual(self.server.scheduler.config.max_concurrent, 4)

        # 5. OpenAI streaming SSE tool_calls on qwen4
        req = urllib.request.Request(
            f"{self.base}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "qwen4:35b-a3b",
                    "stream": True,
                    "tools": SAMPLE_TOOLS,
                    "messages": [{"role": "user", "content": "run ls"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        sse_chunks = []
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if line.startswith("data: ") and line != "data: [DONE]":
                    sse_chunks.append(json.loads(line[6:]))
        tc_deltas = [c["choices"][0]["delta"]["tool_calls"][0] for c in sse_chunks if "tool_calls" in c["choices"][0]["delta"]]
        self.assertEqual(len(tc_deltas), 1)
        self.assertEqual(tc_deltas[0]["function"]["name"], "Bash")
        self.assertEqual(json.loads(tc_deltas[0]["function"]["arguments"]), {"command": "ls -la"})
        self.assertEqual(sse_chunks[-1]["choices"][0]["finish_reason"], "tool_calls")

        # 6. Unknown model returns 404 on OpenAI, while Claude Code 'claude-*' falls back cleanly on /v1/messages!
        st_404, _, err_404 = _http_req(
            f"{self.base}/v1/chat/completions",
            method="POST",
            payload={"model": "does-not-exist", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st_404, 404)
        self.assertIn("qwen4-35b-a3b", err_404["error"]["message"])

        st_cl, _, cl_resp = _http_req(
            f"{self.base}/v1/messages",
            method="POST",
            payload={
                "model": "claude-sonnet-4-6",
                "tools": [{"name": "Bash", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}],
                "messages": [{"role": "user", "content": "ls"}],
            },
        )
        self.assertEqual(st_cl, 200)
        self.assertEqual(cl_resp["stop_reason"], "tool_use")

        # 7. Ollama keep_alive=0 unloads cleanly & /api/ps becomes empty!
        st_un, _, un_resp = _http_req(
            f"{self.base}/api/generate",
            method="POST",
            payload={"model": "qwen4-35b-a3b", "prompt": "", "keep_alive": 0},
        )
        self.assertEqual(st_un, 200)
        self.assertEqual(un_resp["done_reason"], "unload")
        st, _, ps_empty = _http_req(f"{self.base}/api/ps")
        self.assertEqual(ps_empty["models"], [])

        # 8. Explicit /v1/harpq/models/load & /unload endpoints + keep_alive duration parsing
        self.assertEqual(parse_keep_alive("5m"), 300.0)
        self.assertEqual(parse_keep_alive("1h30m"), 5400.0)
        self.assertEqual(parse_keep_alive(0), 0.0)
        self.assertEqual(parse_keep_alive("-1"), -1.0)

        st_ld, _, ld_resp = _http_req(
            f"{self.base}/v1/harpq/models/load",
            method="POST",
            payload={"model": "llama-3.2-1b", "keep_alive": "5m"},
        )
        self.assertEqual(st_ld, 200)
        self.assertEqual(ld_resp["model"], "llama-3.2-1b")
        st_ul, _, ul_resp = _http_req(f"{self.base}/v1/harpq/models/unload", method="POST", payload={})
        self.assertEqual(st_ul, 200)
        self.assertEqual(ul_resp["unloaded"], ["llama-3.2-1b"])

    def test_cli_serve_multi_model_flags_parse(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(
            [
                "serve",
                "--models-dir",
                "/models/a",
                "--models-dir",
                "/models/b",
                "--max-loaded-models",
                "2",
                "--keep-alive",
                "10m",
                "--model-alias",
                "claude-sonnet-4-6=qwen4-35b-a3b",
                "--lazy",
            ]
        )
        self.assertIsNone(args.pack_dir)
        self.assertEqual(args.models_dir, ["/models/a", "/models/b"])
        self.assertEqual(args.max_loaded_models, 2)
        self.assertEqual(args.keep_alive, "10m")
        self.assertEqual(args.model_alias, ["claude-sonnet-4-6=qwen4-35b-a3b"])
        self.assertTrue(args.lazy)

    def test_non_tool_reasoning_chat_splits_thinking_for_continue_and_openwebui(self) -> None:
        self.outputs["qwen4-35b-a3b"] = (
            "check details</think>Final concise answer.",
            ["check det", "ails</th", "ink>Final concise answer."],
            4,
        )
        # OpenAI /v1/chat/completions without tools -> splits reasoning_content vs content
        st, _, oai = _http_req(
            f"{self.base}/v1/chat/completions",
            method="POST",
            payload={
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "Explain HARP-Q"}],
                "max_tokens": 1024,
            },
        )
        self.assertEqual(st, 200)
        msg = oai["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "check details")
        self.assertEqual(msg["content"], "Final concise answer.")

        # Ollama /api/chat without tools -> splits message.thinking vs message.content
        st2, _, ol = _http_req(
            f"{self.base}/api/chat",
            method="POST",
            payload={
                "model": "qwen4-35b-a3b",
                "stream": False,
                "messages": [{"role": "user", "content": "Explain HARP-Q"}],
            },
        )
        self.assertEqual(st2, 200)
        self.assertEqual(ol["message"]["thinking"], "check details")
        self.assertEqual(ol["message"]["content"], "Final concise answer.")

        # Ollama think=False disables prefilled thinking
        p_off, _, pre_off, _ = build_tool_aware_prompt(
            {"messages": [{"role": "user", "content": "hi"}], "think": False},
            self.tokenizers["qwen4-35b-a3b"],
            pack_format="HQQW4001",
        )
        self.assertFalse(pre_off)
        self.assertIn("Reasoning effort is set to off.", p_off)
        self.assertTrue(p_off.endswith("<|im_start|>assistant\n<think></think>"))


if __name__ == "__main__":
    unittest.main()
