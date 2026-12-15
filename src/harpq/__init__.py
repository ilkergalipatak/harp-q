"""HARP-Q: Hierarchy-Aware Residual Progressive Quantization & Small-PC LLM Runtime.

Run 7B to 744B LLMs (dense & MoE) on constrained VRAM budgets with zero Host-RAM weight
mirroring, 4096-byte aligned O_DIRECT streaming, SSE4.2 CRC32C verification, and zero
mandatory Python runtime dependencies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Sequence

from .engine_session import (
    GenerationResult,
    MultiGpuReplicaSession,
    NativeEngineSession,
    SpeculativeEngineSession,
)
from .gguf_tokenizer import TOKENIZER_FILENAME, GgufHeaderInfo, GgufTokenizer, inspect_gguf_header
from .hub import HubError, generate_model_card, pull_model_from_hub, push_pack_to_hub
from .model_manager import ModelEntry, ModelManager, ModelNotFoundError
from .model_runtime import (
    ExecutionPlan,
    GpuDevice,
    HostResources,
    ModelPackInfo,
    PackVerificationReport,
    PreflightError,
    find_libggml,
    find_native_binary,
    find_native_library,
    inspect_model_pack,
    plan_execution,
    query_host_resources,
    verify_model_pack,
)
from .safetensors_io import (
    SafetensorsIndex,
    SafetensorsModelInfo,
    inspect_safetensors_dir,
    is_safetensors_source,
)
from .scheduler import AsyncJobManager, RequestScheduler, SchedulerConfig
from .server import HarpqHttpServer, create_server

__version__ = "0.1.0"


class HarpqModel:
    """High-level context manager for running any packed HARP-Q model from Python.

    Example::

        from harpq import HarpqModel

        with HarpqModel("./qwen3-coder-30b.hqsp", vram="12G") as model:
            reply = model.chat("Write a Python is_prime(n) function.")
            print(reply.text)
    """

    def __init__(
        self,
        pack_dir: Path | str,
        *,
        vram: str | float = "auto",
        max_seq: int = 2048,
        mode: str = "auto",
        prefix: int | None = None,
        spec_mode: str = "none",
        spec_k: int = 12,
        active_frac: float = 0.4,
        protect_ends: int = 4,
        max_gap: int = 1,
        ple_table: Path | str | None = None,
        ple_cache_mb: int | None = None,
        kv_quant: str | None = None,
        kv_grow: bool = False,
        mtp: int = 0,
        mtp_tau: float | None = None,
        dflash2_dir: Path | str | None = None,
        ngram_lookup: bool = False,
        trunk_prefix: int | None = None,
        native_build: Path | str | None = None,
        draft_pack: Path | str | None = None,
        draft_vram: str | float = "auto",
        draft_k: int = 8,
        draft_prefix: int | None = None,
        gguf_fallback: Path | str | None = None,
    ) -> None:
        self.plan = plan_execution(
            pack_dir,
            vram_budget=vram,
            max_seq=max_seq,
            mode=mode,
            prefix=prefix,
            spec_mode=spec_mode,
            spec_k=spec_k,
            active_frac=active_frac,
            protect_ends=protect_ends,
            max_gap=max_gap,
            ple_table=ple_table,
            ple_cache_mb=ple_cache_mb,
            kv_quant=kv_quant,
            kv_grow=kv_grow,
            mtp=mtp,
            mtp_tau=mtp_tau,
            dflash2_dir=dflash2_dir,
            ngram_lookup=ngram_lookup,
            trunk_prefix=trunk_prefix,
            native_build=native_build,
            require_binary=True,
        )
        tok_path = self.plan.pack_info.pack_dir / TOKENIZER_FILENAME
        if tok_path.is_file():
            self.tokenizer = GgufTokenizer.load(tok_path)
        elif gguf_fallback is not None:
            self.tokenizer = GgufTokenizer.from_gguf(gguf_fallback)
        elif self.plan.pack_info.source_gguf and Path(self.plan.pack_info.source_gguf).is_file():
            self.tokenizer = GgufTokenizer.from_gguf(self.plan.pack_info.source_gguf)
        else:
            raise PreflightError(
                f"Tokenizer {tok_path} not found in pack directory. Run:\n"
                f"  harpq pack <model.gguf> -o {self.plan.pack_info.pack_dir} --export-tokenizer-only"
            )

        self._session: NativeEngineSession | SpeculativeEngineSession
        if draft_pack is not None:
            draft_plan = plan_execution(
                draft_pack,
                vram_budget=draft_vram,
                max_seq=max_seq,
                prefix=draft_prefix,
                native_build=native_build,
                require_binary=True,
            )
            draft_tok_path = draft_plan.pack_info.pack_dir / TOKENIZER_FILENAME
            draft_tok = GgufTokenizer.load(draft_tok_path) if draft_tok_path.is_file() else self.tokenizer
            self._session = SpeculativeEngineSession(
                self.plan, draft_plan, self.tokenizer, draft_tok, draft_k=draft_k
            )
        else:
            self._session = NativeEngineSession(self.plan, self.tokenizer)

    @property
    def session(self) -> NativeEngineSession | SpeculativeEngineSession:
        return self._session

    def start(self) -> dict[str, Any]:
        return self._session.start()

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> "HarpqModel":
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def telemetry(self) -> dict[str, Any]:
        return self._session.telemetry()

    def create_http_server(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        served_model_name: str | None = None,
        api_key: str | None = None,
        scheduler_config: SchedulerConfig | None = None,
    ) -> HarpqHttpServer:
        """Create a ready-to-serve OpenAI/vLLM + Ollama-compatible HTTP server for this model."""
        return create_server(
            host,
            port,
            self._session,
            served_model_name=served_model_name,
            api_key=api_key,
            scheduler_config=scheduler_config,
        )

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 128,
        stop_strings: Sequence[str] | None = None,
    ) -> GenerationResult:
        return self._session.generate(
            prompt_text=prompt,
            max_tokens=max_tokens,
            stop_strings=stop_strings,
        )

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int = 128,
        stop_strings: Sequence[str] | None = None,
    ) -> Iterator[str]:
        for delta, _res in self._session.generate_stream(
            prompt_text=prompt,
            max_tokens=max_tokens,
            stop_strings=stop_strings,
        ):
            if delta:
                yield delta

    def chat(
        self,
        messages: str | Sequence[dict[str, str]],
        *,
        system: str | None = None,
        max_tokens: int = 256,
        stop_strings: Sequence[str] | None = None,
    ) -> GenerationResult:
        formatted = self._format_messages(messages, system=system)
        return self.generate(formatted, max_tokens=max_tokens, stop_strings=stop_strings)

    def stream_chat(
        self,
        messages: str | Sequence[dict[str, str]],
        *,
        system: str | None = None,
        max_tokens: int = 256,
        stop_strings: Sequence[str] | None = None,
    ) -> Iterator[str]:
        formatted = self._format_messages(messages, system=system)
        yield from self.stream(formatted, max_tokens=max_tokens, stop_strings=stop_strings)

    def _format_messages(
        self,
        messages: str | Sequence[dict[str, str]],
        *,
        system: str | None = None,
    ) -> str:
        if isinstance(messages, str):
            msg_list: list[dict[str, str]] = []
            if system:
                msg_list.append({"role": "system", "content": system})
            msg_list.append({"role": "user", "content": messages})
        else:
            msg_list = list(messages)
            if system and not any(m.get("role") == "system" for m in msg_list):
                msg_list.insert(0, {"role": "system", "content": system})
        return self.tokenizer.format_chat_prompt(msg_list)


__all__ = [
    "__version__",
    "HarpqModel",
    "NativeEngineSession",
    "MultiGpuReplicaSession",
    "SpeculativeEngineSession",
    "GenerationResult",
    "GgufTokenizer",
    "GgufHeaderInfo",
    "inspect_gguf_header",
    "SafetensorsIndex",
    "SafetensorsModelInfo",
    "inspect_safetensors_dir",
    "is_safetensors_source",
    "TOKENIZER_FILENAME",
    "ModelPackInfo",
    "ExecutionPlan",
    "GpuDevice",
    "HostResources",
    "PackVerificationReport",
    "PreflightError",
    "inspect_model_pack",
    "verify_model_pack",
    "plan_execution",
    "query_host_resources",
    "find_native_binary",
    "find_native_library",
    "SchedulerConfig",
    "RequestScheduler",
    "AsyncJobManager",
    "HarpqHttpServer",
    "create_server",
]
