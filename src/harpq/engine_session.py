"""Persistent warm subprocess session manager for HARP-Q native C++17/CUDA engines.

Drives ``harpq_run_moe``, ``harpq_run_dense_stream``, and ``harpq_run_dense_neuron``
in ``--serve-stdio`` mode so the GPU model & caches boot ONCE and stream tokens
in real time across CLI chat turns and OpenAI-compatible HTTP/SSE requests.
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

from .gguf_tokenizer import GgufTokenizer
from .model_runtime import ExecutionPlan, PreflightError


@dataclass(frozen=True)
class GenerationResult:
    request_id: str
    text: str
    token_ids: list[int]
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    ttft_ms: float
    steady_tok_s: float
    steady_odirect_gb_per_tok: float
    gpu_vram_used_gb: float
    host_peak_rss_gb: float
    vram_hit_pct: float = 100.0
    neurons_skipped_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "request_id": self.request_id,
            "text": self.text,
            "token_ids": list(self.token_ids),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "finish_reason": self.finish_reason,
            "ttft_ms": round(self.ttft_ms, 3),
            "steady_tok_s": round(self.steady_tok_s, 3),
            "steady_odirect_gb_per_tok": round(self.steady_odirect_gb_per_tok, 5),
            "gpu_vram_used_gb": round(self.gpu_vram_used_gb, 4),
            "host_peak_rss_gb": round(self.host_peak_rss_gb, 4),
            "combined_vram_plus_ram_gb": round(self.gpu_vram_used_gb + self.host_peak_rss_gb, 4),
            "vram_hit_pct": round(self.vram_hit_pct, 2),
        }
        if self.neurons_skipped_pct is not None:
            out["neurons_skipped_pct"] = round(self.neurons_skipped_pct, 2)
        return out


class NativeEngineSession:
    """Thread-safe warm session wrapping a HARP-Q C++17/CUDA ``--serve-stdio`` binary."""

    def __init__(
        self,
        plan: ExecutionPlan,
        tokenizer: GgufTokenizer,
        *,
        boot_timeout_s: float = 180.0,
    ) -> None:
        if plan.binary_path is None:
            raise PreflightError(f"ExecutionPlan has no native binary path for {plan.binary_name}")
        self.plan = plan
        self.tokenizer = tokenizer
        self.boot_timeout_s = boot_timeout_s

        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._ready_event: dict[str, Any] = {}
        self._started_at: float | None = None
        self._total_requests = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._last_metrics: dict[str, Any] | None = None

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self.is_running:
                return dict(self._ready_event)
            cmd = [str(self.plan.binary_path), *self.plan.engine_args, "--serve-stdio"]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            assert self._proc.stdout is not None
            assert self._proc.stderr is not None

            # Read stdout lines until JSONL {"event":"ready",...}
            deadline = time.monotonic() + self.boot_timeout_s
            while True:
                if time.monotonic() > deadline:
                    self._terminate_unlocked()
                    raise TimeoutError(f"Timed out waiting for {self.plan.binary_name} to boot")
                line = self._proc.stdout.readline()
                if not line:
                    err = self._proc.stderr.read().strip()
                    rc = self._proc.wait()
                    self._proc = None
                    raise RuntimeError(
                        f"{self.plan.binary_name} exited during boot (rc={rc}): {err or 'no stderr'}"
                    )
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if ev.get("event") == "ready":
                    self._ready_event = ev
                    self._started_at = time.time()
                    return dict(ev)
                if ev.get("event") == "error":
                    self._terminate_unlocked()
                    raise RuntimeError(f"Engine boot error: {ev.get('error')}")

    def _terminate_unlocked(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                try:
                    self._proc.stdin.write("QUIT\n")
                    self._proc.stdin.flush()
                except OSError:
                    pass
                try:
                    self._proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait()
        finally:
            for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
            self._proc = None

    def close(self) -> None:
        with self._lock:
            self._terminate_unlocked()

    def __enter__(self) -> "NativeEngineSession":
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def generate_stream(
        self,
        *,
        prompt_text: str | None = None,
        prompt_ids: Sequence[int] | None = None,
        max_tokens: int = 128,
        stop_ids: Sequence[int] | None = None,
        stop_strings: Sequence[str] | None = None,
        spec_mode: str = "default",
        spec_k: int = 12,
        add_bos: bool | None = None,
    ) -> Iterator[tuple[str, GenerationResult | None]]:
        """Stream ``(text_delta, None)`` chunks and finish with ``(tail_text, GenerationResult)``."""
        if prompt_ids is None:
            if prompt_text is None:
                raise ValueError("Either prompt_text or prompt_ids must be provided")
            ids = self.tokenizer.encode(prompt_text, add_bos=add_bos)
        else:
            ids = [int(x) for x in prompt_ids]
        if not ids:
            raise ValueError("Prompt tokenized to 0 tokens")
        if max_tokens < 0:
            raise ValueError(f"max_tokens must be >= 0, got {max_tokens}")

        stops = list(self.tokenizer.stop_token_ids) if stop_ids is None else [int(x) for x in stop_ids]
        stop_csv = ",".join(str(x) for x in stops) if stops else "none"
        prompt_csv = ",".join(str(x) for x in ids)
        req_id = f"hq-{uuid.uuid4().hex[:10]}"
        use_spec = spec_mode.strip() if spec_mode else "default"

        if not self.is_running:
            self.start()

        with self._lock:
            if not self.is_running or self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
                raise RuntimeError("Native engine process is not running")
            req_line = f"REQ {req_id} {max_tokens} {use_spec} {spec_k} {stop_csv} {prompt_csv}\n"
            self._proc.stdin.write(req_line)
            self._proc.stdin.flush()

            decoder = self.tokenizer.create_streaming_decoder(skip_special_tokens=True)
            generated_ids: list[int] = []
            emitted_text_parts: list[str] = []
            stop_strs = [s for s in (stop_strings or ()) if s]
            stopped_by_str = False
            done_ev: dict[str, Any] | None = None

            while True:
                raw_line = self._proc.stdout.readline()
                if not raw_line:
                    err = self._proc.stderr.read().strip() if self._proc.stderr else ""
                    rc = self._proc.wait()
                    self._proc = None
                    raise RuntimeError(f"Native engine terminated unexpectedly (rc={rc}): {err}")
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                ev = json.loads(raw_line)
                kind = ev.get("event")
                if kind == "error":
                    raise RuntimeError(str(ev.get("error", "unknown native engine error")))
                if kind == "token":
                    tid = int(ev["token_id"])
                    generated_ids.append(tid)
                    if not stopped_by_str:
                        delta = decoder.push(tid)
                        if delta:
                            emitted_text_parts.append(delta)
                            if stop_strs:
                                joined = "".join(emitted_text_parts)
                                cut_idx = -1
                                for ss in stop_strs:
                                    idx = joined.find(ss)
                                    if idx >= 0 and (cut_idx < 0 or idx < cut_idx):
                                        cut_idx = idx
                                if cut_idx >= 0:
                                    already = len(joined) - len(delta)
                                    keep = max(0, cut_idx - already)
                                    if keep > 0:
                                        yield delta[:keep], None
                                    emitted_text_parts = [joined[:cut_idx]]
                                    stopped_by_str = True
                                    continue
                            yield delta, None
                elif kind == "done":
                    done_ev = ev
                    break

            tail = "" if stopped_by_str else decoder.flush()
            if tail:
                emitted_text_parts.append(tail)
            full_text = "".join(emitted_text_parts)
            assert done_ev is not None
            finish_reason = "stop" if stopped_by_str else str(done_ev.get("finish_reason", "length"))
            res = GenerationResult(
                request_id=req_id,
                text=full_text,
                token_ids=generated_ids,
                prompt_tokens=int(done_ev.get("prompt_tokens", len(ids))),
                completion_tokens=int(done_ev.get("gen_tokens", len(generated_ids))),
                finish_reason=finish_reason,
                ttft_ms=float(done_ev.get("ttft_ms", 0.0)),
                steady_tok_s=float(done_ev.get("steady_tok_s", 0.0)),
                steady_odirect_gb_per_tok=float(done_ev.get("steady_odirect_gb_per_tok", 0.0)),
                gpu_vram_used_gb=float(done_ev.get("gpu_vram_used_gb", self._ready_event.get("gpu_vram_used_gb", 0.0))),
                host_peak_rss_gb=float(done_ev.get("host_peak_rss_gb", self._ready_event.get("host_peak_rss_gb", 0.0))),
                vram_hit_pct=float(done_ev.get("vram_hit_pct", 100.0)),
                neurons_skipped_pct=(
                    float(done_ev["neurons_skipped_pct"]) if "neurons_skipped_pct" in done_ev else None
                ),
            )
            self._total_requests += 1
            self._total_prompt_tokens += res.prompt_tokens
            self._total_completion_tokens += res.completion_tokens
            self._last_metrics = res.to_dict()
            yield tail, res

    def generate(self, **kwargs: Any) -> GenerationResult:
        final: GenerationResult | None = None
        for _delta, res in self.generate_stream(**kwargs):
            if res is not None:
                final = res
        assert final is not None
        return final

    def telemetry(self) -> dict[str, Any]:
        ready = dict(self._ready_event)
        vram = (
            self._last_metrics["gpu_vram_used_gb"]
            if self._last_metrics is not None
            else float(ready.get("gpu_vram_used_gb", self.plan.estimated_vram_gb))
        )
        rss = (
            self._last_metrics["host_peak_rss_gb"]
            if self._last_metrics is not None
            else float(ready.get("host_peak_rss_gb", self.plan.estimated_host_rss_gb))
        )
        return {
            "ready": self.is_running,
            "model_name": self.plan.pack_info.model_name,
            "format": self.plan.pack_info.format,
            "engine_mode": self.plan.engine_mode,
            "binary_name": self.plan.binary_name,
            "vram_budget_gb": round(self.plan.vram_budget_gb, 2),
            "max_seq": self.plan.max_seq,
            "cold_boot_ms": round(float(ready.get("cold_boot_ms", 0.0)), 2),
            "gpu_vram_used_gb": round(vram, 4),
            "host_peak_rss_gb": round(rss, 4),
            "combined_vram_plus_ram_gb": round(vram + rss, 4),
            "uptime_s": round(time.time() - self._started_at, 2) if self._started_at else 0.0,
            "total_requests": self._total_requests,
            "total_prompt_tokens": self._total_prompt_tokens,
            "total_completion_tokens": self._total_completion_tokens,
            "last_request": self._last_metrics,
        }
