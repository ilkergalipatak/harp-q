"""Persistent warm subprocess session manager for HARP-Q native C++17/CUDA engines.

Drives ``harpq_run_moe``, ``harpq_run_dense_stream``, and ``harpq_run_dense_neuron``
in ``--serve-stdio`` mode so the GPU model & caches boot ONCE and stream tokens
in real time across CLI chat turns and OpenAI-compatible HTTP/SSE requests.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterator, Sequence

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
    spec_passes: int | None = None
    spec_drafted_total: int | None = None
    spec_accepted_total: int | None = None
    avg_tokens_per_pass: float | None = None
    draft_elapsed_ms: float | None = None
    gpu_id: int | None = None
    ple_odirect_mb: float = 0.0
    kv_committed_gb: float = 0.0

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
        if self.gpu_id is not None:
            out["gpu_id"] = int(self.gpu_id)
        if self.ple_odirect_mb > 0.0:
            out["ple_odirect_mb"] = round(self.ple_odirect_mb, 4)
        if self.kv_committed_gb > 0.0:
            out["kv_committed_gb"] = round(self.kv_committed_gb, 4)
        if self.neurons_skipped_pct is not None:
            out["neurons_skipped_pct"] = round(self.neurons_skipped_pct, 2)
        if self.spec_passes is not None:
            out["spec_passes"] = self.spec_passes
            out["spec_drafted_total"] = self.spec_drafted_total
            out["spec_accepted_total"] = self.spec_accepted_total
            out["avg_tokens_per_pass"] = round(self.avg_tokens_per_pass or 0.0, 3)
            out["draft_elapsed_ms"] = round(self.draft_elapsed_ms or 0.0, 3)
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
            env_overrides = getattr(self.plan, "env_overrides", None)
            proc_env = {**os.environ, **env_overrides} if env_overrides else None
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=proc_env,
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
                    raise RuntimeError(f"Engine boot error: {ev.get('error') or ev.get('message')}")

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
        trace_callback: Callable[[int, dict[str, Any]], None] | None = None,
        gpu_id_override: int | None = None,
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

        eff_gpu_id = (
            int(gpu_id_override)
            if gpu_id_override is not None
            else (int(self.plan.gpu_ids[0]) if getattr(self.plan, "gpu_ids", ()) else 0)
        )

        with self._lock:
            if not self.is_running or self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
                raise RuntimeError("Native engine process is not running")
            if trace_callback is not None:
                try:
                    trace_callback(
                        {
                            "event": "trace",
                            "gpu_id": eff_gpu_id,
                            "phase": "prefill",
                            "pos": len(ids),
                            "max_seq": int(getattr(self.plan, "max_seq", 0) or 0),
                            "token_id": int(ids[-1]),
                            "drafter": "prefill",
                            "n_draft": 0,
                            "n_acc": 0,
                        },
                    )
                except Exception:
                    pass
            req_line = f"REQ {req_id} {max_tokens} {use_spec} {spec_k} {stop_csv} {prompt_csv}\n"
            self._proc.stdin.write(req_line)
            self._proc.stdin.flush()

            decoder = self.tokenizer.create_streaming_decoder(skip_special_tokens=True)
            generated_ids: list[int] = []
            emitted_text_parts: list[str] = []
            stop_strs = [s for s in (stop_strings or ()) if s]
            stopped_by_str = False
            done_ev: dict[str, Any] | None = None
            got_error = False
            saw_native_trace = False
            t_decode_start = 0.0

            try:
                while True:
                    raw_line = self._proc.stdout.readline()
                    if not raw_line:
                        err = self._proc.stderr.read().strip() if self._proc.stderr else ""
                        rc = self._proc.wait()
                        self._proc = None
                        got_error = True
                        raise RuntimeError(f"Native engine terminated unexpectedly (rc={rc}): {err}")
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    ev = json.loads(raw_line)
                    kind = ev.get("event")
                    if kind == "error":
                        got_error = True
                        raise RuntimeError(str(ev.get("error") or ev.get("message") or "unknown native engine error"))
                    if kind == "trace":
                        saw_native_trace = True
                        if trace_callback is not None:
                            dt_dec = (time.monotonic() - t_decode_start) if t_decode_start > 0 else 0.0
                            live_tps = (len(generated_ids) / dt_dec) if (dt_dec > 0.02 and generated_ids) else 0.0
                            ev["gpu_id"] = eff_gpu_id
                            ev["live_tok_s"] = round(live_tps, 1)
                            ev["gen_tokens"] = len(generated_ids)
                            try:
                                trace_callback(ev)
                            except Exception:
                                pass
                        continue
                    if kind == "token":
                        if t_decode_start == 0.0:
                            t_decode_start = time.monotonic()
                        tid = int(ev["token_id"])
                        generated_ids.append(tid)
                        if trace_callback is not None and not saw_native_trace and (len(generated_ids) == 1 or len(generated_ids) % 8 == 0):
                            dt_dec = max(0.001, time.monotonic() - t_decode_start)
                            try:
                                trace_callback(
                                    {
                                        "event": "trace",
                                        "gpu_id": eff_gpu_id,
                                        "phase": "decode",
                                        "pos": len(ids) + len(generated_ids),
                                        "max_seq": int(getattr(self.plan, "max_seq", 0) or 0),
                                        "token_id": tid,
                                        "drafter": "base",
                                        "n_draft": 0,
                                        "n_acc": 0,
                                        "live_tok_s": round(len(generated_ids) / dt_dec, 1),
                                        "gen_tokens": len(generated_ids),
                                    },
                                )
                            except Exception:
                                pass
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
            finally:
                # If the caller aborts mid-stream (e.g., SSE client disconnect),
                # drain stdout until the current REQ emits its terminal event so
                # leftover tokens never bleed into the next request.
                if done_ev is None and not got_error and self._proc is not None and self._proc.stdout is not None:
                    try:
                        while True:
                            drain_line = self._proc.stdout.readline()
                            if not drain_line:
                                break
                            drain_line = drain_line.strip()
                            if not drain_line:
                                continue
                            drain_ev = json.loads(drain_line)
                            if drain_ev.get("event") in ("done", "error"):
                                break
                    except Exception:
                        self._terminate_unlocked()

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
                spec_drafted_total=(
                    int(done_ev["spec_proposed"]) if "spec_proposed" in done_ev else None
                ),
                spec_accepted_total=(
                    int(done_ev["spec_accepted"]) if "spec_accepted" in done_ev else None
                ),
                gpu_id=eff_gpu_id,
                ple_odirect_mb=float(done_ev.get("ple_odirect_mb", 0.0)),
                kv_committed_gb=float(done_ev.get("kv_committed_gb", 0.0)),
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

    def verify_tokens(
        self,
        req_id: str,
        pos0: int,
        token_ids: Sequence[int],
        *,
        dense_flag: int = 0,
    ) -> dict[str, Any]:
        """Run a low-level VERIFY batch pass at KV offset ``pos0`` and return predictions + metrics."""
        if not token_ids:
            raise ValueError("verify_tokens requires at least 1 token")
        if not self.is_running:
            self.start()
        tok_csv = ",".join(str(int(x)) for x in token_ids)
        with self._lock:
            if not self.is_running or self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
                raise RuntimeError("Native engine process is not running")
            self._proc.stdin.write(f"VERIFY {req_id} {pos0} {dense_flag} {tok_csv}\n")
            self._proc.stdin.flush()
            while True:
                raw_line = self._proc.stdout.readline()
                if not raw_line:
                    err = self._proc.stderr.read().strip() if self._proc.stderr else ""
                    rc = self._proc.wait()
                    self._proc = None
                    raise RuntimeError(f"Native engine exited during VERIFY (rc={rc}): {err}")
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                ev = json.loads(raw_line)
                if ev.get("event") == "error":
                    raise RuntimeError(str(ev.get("error", "VERIFY error")))
                if ev.get("event") == "verify":
                    return ev

    def draft_tokens(
        self,
        req_id: str,
        pos0: int,
        k: int,
        stop_ids: Sequence[int],
        input_token_ids: Sequence[int],
    ) -> dict[str, Any]:
        """Run a low-level DRAFT pass on a resident draft engine and return up to ``k`` token IDs."""
        if not input_token_ids:
            raise ValueError("draft_tokens requires at least 1 input token")
        if not self.is_running:
            self.start()
        stop_csv = ",".join(str(int(x)) for x in stop_ids) if stop_ids else "none"
        in_csv = ",".join(str(int(x)) for x in input_token_ids)
        with self._lock:
            if not self.is_running or self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
                raise RuntimeError("Draft engine process is not running")
            self._proc.stdin.write(f"DRAFT {req_id} {pos0} {k} {stop_csv} {in_csv}\n")
            self._proc.stdin.flush()
            while True:
                raw_line = self._proc.stdout.readline()
                if not raw_line:
                    err = self._proc.stderr.read().strip() if self._proc.stderr else ""
                    rc = self._proc.wait()
                    self._proc = None
                    raise RuntimeError(f"Draft engine exited during DRAFT (rc={rc}): {err}")
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                ev = json.loads(raw_line)
                if ev.get("event") == "error":
                    raise RuntimeError(str(ev.get("error", "DRAFT error")))
                if ev.get("event") == "draft":
                    return ev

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
            "gpu_ids": list(getattr(self.plan, "gpu_ids", ())),
            "gpu_count": int(getattr(self.plan, "gpu_count", 1)),
            "multi_gpu_strategy": str(getattr(self.plan, "multi_gpu_strategy", "single")),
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


class SpeculativeEngineSession:
    """100% lossless open-ended speculative decoding pairing a small resident HARP-Q draft pack
    with a large streamed target pack (HQDN0001 or HQDN0002) sharing the same tokenizer.

    Implements the exact same interface as ``NativeEngineSession`` so ``harpq run``,
    ``harpq chat``, and ``harpq serve`` (including OpenAI SSE streaming) work seamlessly.
    """

    def __init__(
        self,
        target_plan: ExecutionPlan,
        draft_plan: ExecutionPlan,
        tokenizer: GgufTokenizer,
        draft_tokenizer: GgufTokenizer | None = None,
        *,
        draft_k: int = 8,
    ) -> None:
        if target_plan.pack_info.format not in ("HQDN0001", "HQDN0002"):
            raise PreflightError(
                f"Draft-model speculative verification requires an HQDN0001 or HQDN0002 target pack "
                f"(got {target_plan.pack_info.format})."
            )
        if draft_plan.pack_info.format != "HQDN0001":
            raise PreflightError(
                f"Draft model pack must be HQDN0001 (got {draft_plan.pack_info.format})."
            )
        if draft_tokenizer is not None and draft_tokenizer.vocab_size != tokenizer.vocab_size:
            raise PreflightError(
                f"Target vocab ({tokenizer.vocab_size}) and draft vocab ({draft_tokenizer.vocab_size}) "
                "must match for lossless speculative decoding."
            )
        if target_plan.pack_info.vocab != draft_plan.pack_info.vocab:
            raise PreflightError(
                f"Target manifest vocab ({target_plan.pack_info.vocab}) != draft manifest vocab "
                f"({draft_plan.pack_info.vocab})."
            )
        self.plan = target_plan
        self.draft_plan = draft_plan
        self.tokenizer = tokenizer
        self.draft_k = max(1, int(draft_k))

        self.target = NativeEngineSession(target_plan, tokenizer)
        self.draft = NativeEngineSession(draft_plan, draft_tokenizer or tokenizer)
        self._lock = threading.Lock()
        self._started_at: float | None = None
        self._total_requests = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._last_metrics: dict[str, Any] | None = None

    @property
    def is_running(self) -> bool:
        return self.target.is_running and self.draft.is_running

    def start(self) -> dict[str, Any]:
        with self._lock:
            d_ready = self.draft.start()
            t_ready = self.target.start()
            if self._started_at is None:
                self._started_at = time.time()
            return {"target": t_ready, "draft": d_ready}

    def close(self) -> None:
        with self._lock:
            self.draft.close()
            self.target.close()

    def __enter__(self) -> "SpeculativeEngineSession":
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
        spec_mode: str = "draft",
        spec_k: int | None = None,
        add_bos: bool | None = None,
        trace_callback: Any = None,
        gpu_id_override: int | None = None,
    ) -> Iterator[tuple[str, GenerationResult | None]]:
        """Stream 100% lossless target-verified tokens drafted by the small resident draft engine."""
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

        max_seq = min(self.plan.max_seq, self.draft_plan.max_seq)
        if len(ids) >= max_seq:
            raise ValueError(f"Prompt length ({len(ids)}) exceeds max_seq ({max_seq})")

        stops = list(self.tokenizer.stop_token_ids) if stop_ids is None else [int(x) for x in stop_ids]
        stop_set = set(stops)
        stop_strs = [s for s in (stop_strings or ()) if s]
        k_cfg = self.draft_k if (spec_k is None or spec_k <= 0) else int(spec_k)
        req_id = f"hqspec-{uuid.uuid4().hex[:8]}"

        if not self.is_running:
            self.start()

        with self._lock:
            decoder = self.tokenizer.create_streaming_decoder(skip_special_tokens=True)
            generated_ids: list[int] = []
            emitted_parts: list[str] = []
            stopped_by_str = False
            finish_reason = "length"

            def _emit_token(tid: int) -> str | None:
                nonlocal emitted_parts, stopped_by_str
                generated_ids.append(tid)
                if stopped_by_str:
                    return None
                delta = decoder.push(tid)
                if not delta:
                    return None
                emitted_parts.append(delta)
                if stop_strs:
                    joined = "".join(emitted_parts)
                    cut_idx = -1
                    for ss in stop_strs:
                        idx = joined.find(ss)
                        if idx >= 0 and (cut_idx < 0 or idx < cut_idx):
                            cut_idx = idx
                    if cut_idx >= 0:
                        already = len(joined) - len(delta)
                        keep = max(0, cut_idx - already)
                        emitted_parts = [joined[:cut_idx]]
                        stopped_by_str = True
                        return delta[:keep] if keep > 0 else None
                return delta

            # 1. Exact target prompt prefill (dense_flag=1 for HQDN0002 exact prompt KV!)
            t_pref0 = time.perf_counter()
            v0 = self.target.verify_tokens(req_id, 0, ids, dense_flag=1)
            ttft_ms = (time.perf_counter() - t_pref0) * 1000.0
            cur_tok = int(v0["pred_ids"][-1])
            pos = len(ids)
            active_gid = (
                int(gpu_id_override)
                if gpu_id_override is not None
                else (int(self.plan.gpu_ids[0]) if getattr(self.plan, "gpu_ids", None) else 0)
            )
            if trace_callback is not None:
                try:
                    trace_callback(
                        {
                            "event": "trace",
                            "gpu_id": active_gid,
                            "phase": "prefill",
                            "pos": pos,
                            "max_seq": max_seq,
                            "token_id": cur_tok,
                            "drafter": "draft",
                            "n_draft": 0,
                            "n_acc": 0,
                            "ssd_mb": round(float(v0.get("odirect_gb", 0.0)) * 1000.0, 3),
                            "live_tok_s": 0.0,
                        }
                    )
                except Exception:
                    pass

            t_dec0 = time.perf_counter()
            steady_od_gb = 0.0
            draft_ms_total = 0.0
            spec_passes = 0
            drafted_total = 0
            accepted_total = 0
            last_t_vram = float(v0.get("gpu_vram_used_gb", 0.0))
            last_d_vram = float(self.draft._ready_event.get("gpu_vram_used_gb", 0.0))
            last_t_rss = float(v0.get("host_peak_rss_gb", 0.0))
            last_d_rss = float(self.draft._ready_event.get("host_peak_rss_gb", 0.0))
            skip_vals: list[float] = []

            if max_tokens > 0:
                if cur_tok in stop_set:
                    finish_reason = "stop"
                else:
                    delta = _emit_token(cur_tok)
                    if delta:
                        yield delta, None
                    if stopped_by_str:
                        finish_reason = "stop"
                    elif len(generated_ids) < max_tokens and pos < max_seq - 1:
                        # Initial draft prefill + first k draft tokens
                        rem = min(max_tokens - len(generated_ids), (max_seq - 1) - pos)
                        k_lim = min(k_cfg, max(0, rem - 1))
                        d0 = self.draft.draft_tokens(req_id, 0, k_lim, stops, [*ids, cur_tok])
                        draft_ms_total += float(d0.get("elapsed_ms", 0.0))
                        last_d_vram = float(d0.get("gpu_vram_used_gb", last_d_vram))
                        last_d_rss = float(d0.get("host_peak_rss_gb", last_d_rss))
                        draft_ids = [int(x) for x in d0["draft_ids"]][:k_lim]

                        while len(generated_ids) < max_tokens and pos < max_seq - 1:
                            old_pos = pos
                            m = len(draft_ids)
                            batch_in = [cur_tok, *draft_ids]
                            vr = self.target.verify_tokens(req_id, old_pos, batch_in, dense_flag=0)
                            preds = [int(x) for x in vr["pred_ids"]]
                            steady_od_gb += float(vr.get("odirect_gb", 0.0))
                            last_t_vram = float(vr.get("gpu_vram_used_gb", last_t_vram))
                            last_t_rss = float(vr.get("host_peak_rss_gb", last_t_rss))
                            if "neurons_skipped_pct" in vr:
                                skip_vals.append(float(vr["neurons_skipped_pct"]))
                            spec_passes += 1
                            drafted_total += m

                            accepted = 0
                            while accepted < m and preds[accepted] == draft_ids[accepted]:
                                accepted += 1
                            accepted_total += accepted

                            hit_stop = False
                            for j in range(accepted + 1):
                                if len(generated_ids) >= max_tokens:
                                    break
                                tok = preds[j]
                                if tok in stop_set:
                                    finish_reason = "stop"
                                    hit_stop = True
                                    break
                                delta = _emit_token(tok)
                                if delta:
                                    yield delta, None
                                if stopped_by_str:
                                    finish_reason = "stop"
                                    hit_stop = True
                                    break

                            bonus_tok = preds[accepted]
                            pos = old_pos + accepted + 1
                            cur_tok = bonus_tok
                            if trace_callback is not None:
                                try:
                                    el_s = max(1e-6, time.perf_counter() - t_dec0)
                                    trace_callback(
                                        {
                                            "event": "trace",
                                            "gpu_id": active_gid,
                                            "phase": "decode",
                                            "pos": pos,
                                            "max_seq": max_seq,
                                            "token_id": cur_tok,
                                            "drafter": "draft",
                                            "n_draft": m,
                                            "n_acc": accepted,
                                            "ssd_mb": round(steady_od_gb * 1000.0, 3),
                                            "live_tok_s": round(len(generated_ids) / el_s, 1),
                                        }
                                    )
                                except Exception:
                                    pass
                            if hit_stop or len(generated_ids) >= max_tokens or pos >= max_seq - 1:
                                break

                            # Exact KV-synchronized draft continuation!
                            rem = min(max_tokens - len(generated_ids), (max_seq - 1) - pos)
                            k_lim = min(k_cfg, max(0, rem - 1))
                            if m > 0 and accepted == m:
                                d_pos = old_pos + m
                                d_in = [draft_ids[m - 1], bonus_tok]
                            else:
                                d_pos = pos
                                d_in = [bonus_tok]
                            if k_lim > 0:
                                dr = self.draft.draft_tokens(req_id, d_pos, k_lim, stops, d_in)
                                draft_ms_total += float(dr.get("elapsed_ms", 0.0))
                                last_d_vram = float(dr.get("gpu_vram_used_gb", last_d_vram))
                                last_d_rss = float(dr.get("host_peak_rss_gb", last_d_rss))
                                draft_ids = [int(x) for x in dr["draft_ids"]][:k_lim]
                            else:
                                draft_ids = []

            dec_ms = (time.perf_counter() - t_dec0) * 1000.0
            tail = "" if stopped_by_str else decoder.flush()
            if tail:
                emitted_parts.append(tail)
            full_text = "".join(emitted_parts)
            emitted = len(generated_ids)
            decode_steps = max(0, emitted - 1)
            tok_s = (
                (decode_steps * 1000.0 / dec_ms)
                if (decode_steps > 0 and dec_ms > 0.0)
                else ((1000.0 / ttft_ms) if (emitted > 0 and ttft_ms > 0.0) else 0.0)
            )
            od_gb_tok = (steady_od_gb / decode_steps) if decode_steps > 0 else 0.0
            avg_tok_pass = (decode_steps / spec_passes) if spec_passes > 0 else 0.0
            res = GenerationResult(
                request_id=req_id,
                text=full_text,
                token_ids=generated_ids,
                prompt_tokens=len(ids),
                completion_tokens=emitted,
                finish_reason=finish_reason,
                ttft_ms=ttft_ms,
                steady_tok_s=tok_s,
                steady_odirect_gb_per_tok=od_gb_tok,
                gpu_vram_used_gb=last_t_vram + last_d_vram,
                host_peak_rss_gb=last_t_rss + last_d_rss,
                vram_hit_pct=100.0,
                neurons_skipped_pct=(sum(skip_vals) / len(skip_vals)) if skip_vals else None,
                spec_passes=spec_passes,
                spec_drafted_total=drafted_total,
                spec_accepted_total=accepted_total,
                avg_tokens_per_pass=avg_tok_pass,
                draft_elapsed_ms=draft_ms_total,
                gpu_id=active_gid,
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
        t_tel = self.target.telemetry()
        d_tel = self.draft.telemetry()
        vram = (
            self._last_metrics["gpu_vram_used_gb"]
            if self._last_metrics is not None
            else (t_tel["gpu_vram_used_gb"] + d_tel["gpu_vram_used_gb"])
        )
        rss = (
            self._last_metrics["host_peak_rss_gb"]
            if self._last_metrics is not None
            else (t_tel["host_peak_rss_gb"] + d_tel["host_peak_rss_gb"])
        )
        return {
            "ready": self.is_running,
            "model_name": self.plan.pack_info.model_name,
            "draft_model_name": self.draft_plan.pack_info.model_name,
            "format": f"{self.plan.pack_info.format}+spec_draft({self.draft_plan.pack_info.format})",
            "engine_mode": f"{self.plan.engine_mode}+draft_{self.draft_plan.engine_mode}_k{self.draft_k}",
            "binary_name": self.plan.binary_name,
            "vram_budget_gb": round(self.plan.vram_budget_gb + self.draft_plan.vram_budget_gb, 2),
            "max_seq": min(self.plan.max_seq, self.draft_plan.max_seq),
            "gpu_ids": list(getattr(self.plan, "gpu_ids", ())),
            "gpu_count": int(getattr(self.plan, "gpu_count", 1)),
            "multi_gpu_strategy": str(getattr(self.plan, "multi_gpu_strategy", "single")),
            "cold_boot_ms": round(t_tel["cold_boot_ms"] + d_tel["cold_boot_ms"], 2),
            "gpu_vram_used_gb": round(vram, 4),
            "host_peak_rss_gb": round(rss, 4),
            "combined_vram_plus_ram_gb": round(vram + rss, 4),
            "uptime_s": round(time.time() - self._started_at, 2) if self._started_at else 0.0,
            "total_requests": self._total_requests,
            "total_prompt_tokens": self._total_prompt_tokens,
            "total_completion_tokens": self._total_completion_tokens,
            "last_request": self._last_metrics,
        }


class MultiGpuReplicaSession:
    """Thread-safe parallel multi-GPU worker pool wrapping one warm ``NativeEngineSession`` per GPU.

    Implements the exact same interface as ``NativeEngineSession`` so ``harpq serve``
    automatically scales concurrent OpenAI/vLLM and Ollama requests across every detected GPU
    with zero cross-GPU communication overhead.
    """

    def __init__(
        self,
        plan: ExecutionPlan,
        tokenizer: GgufTokenizer,
        *,
        replica_gpu_ids: Sequence[int] | None = None,
        boot_timeout_s: float = 180.0,
    ) -> None:
        raw_ids = tuple(int(g) for g in (replica_gpu_ids if replica_gpu_ids is not None else (plan.replica_gpu_ids or plan.gpu_ids)))
        if len(raw_ids) < 2:
            raise PreflightError(f"MultiGpuReplicaSession requires at least 2 GPUs, got {raw_ids}")
        self.plan = plan
        self.tokenizer = tokenizer
        self.replica_gpu_ids = raw_ids
        self.boot_timeout_s = boot_timeout_s

        self._workers: list[tuple[int, NativeEngineSession]] = []
        for idx, gpu_id in enumerate(raw_ids):
            vram_i = plan.per_gpu_vram_gb[idx] if idx < len(plan.per_gpu_vram_gb) else plan.vram_budget_gb
            child_env = dict(plan.env_overrides)
            child_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            child_plan = replace(
                plan,
                vram_budget_gb=vram_i,
                gpu_ids=(gpu_id,),
                multi_gpu_strategy="single",
                replica_gpu_ids=(),
                per_gpu_vram_gb=(vram_i,),
                env_overrides=child_env,
            )
            self._workers.append((gpu_id, NativeEngineSession(child_plan, tokenizer, boot_timeout_s=boot_timeout_s)))

        self._pool: queue.Queue[tuple[int, NativeEngineSession]] = queue.Queue()
        self._state_lock = threading.Lock()
        self._started = False
        self._started_at: float | None = None
        self._total_requests = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._last_metrics: dict[str, Any] | None = None

    @property
    def is_running(self) -> bool:
        return self._started and all(w.is_running for _, w in self._workers)

    def start(self) -> dict[str, Any]:
        with self._state_lock:
            if self.is_running:
                return self.telemetry()

            def _boot(item: tuple[int, NativeEngineSession]) -> tuple[int, dict[str, Any]]:
                gid, sess = item
                return gid, sess.start()

            boot_results: dict[int, dict[str, Any]] = {}
            try:
                with ThreadPoolExecutor(max_workers=len(self._workers)) as ex:
                    futs = [ex.submit(_boot, item) for item in self._workers]
                    for fut in futs:
                        gid, ev = fut.result()
                        boot_results[gid] = ev
            except Exception:
                for _, sess in self._workers:
                    try:
                        sess.close()
                    except Exception:
                        pass
                raise

            while not self._pool.empty():
                try:
                    self._pool.get_nowait()
                except queue.Empty:
                    break
            for item in self._workers:
                self._pool.put(item)
            self._started = True
            self._started_at = time.time()
            return {"event": "ready", "replicas": len(self._workers), "gpu_ids": list(self.replica_gpu_ids), "per_gpu": boot_results}

    def close(self) -> None:
        with self._state_lock:
            self._started = False
            with ThreadPoolExecutor(max_workers=len(self._workers)) as ex:
                list(ex.map(lambda item: item[1].close(), self._workers))

    def __enter__(self) -> "MultiGpuReplicaSession":
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def generate_stream(self, **kwargs: Any) -> Iterator[tuple[str, GenerationResult | None]]:
        if not self._started:
            self.start()
        gpu_id, worker = self._pool.get()
        gen = worker.generate_stream(gpu_id_override=gpu_id, **kwargs)
        try:
            for delta, res in gen:
                if res is not None:
                    with self._state_lock:
                        self._total_requests += 1
                        self._total_prompt_tokens += res.prompt_tokens
                        self._total_completion_tokens += res.completion_tokens
                        m = res.to_dict()
                        m["gpu_id"] = gpu_id
                        self._last_metrics = m
                yield delta, res
        finally:
            try:
                gen.close()
            finally:
                self._pool.put((gpu_id, worker))

    def generate(self, **kwargs: Any) -> GenerationResult:
        final: GenerationResult | None = None
        for _delta, res in self.generate_stream(**kwargs):
            if res is not None:
                final = res
        assert final is not None
        return final

    def telemetry(self) -> dict[str, Any]:
        per_gpu = []
        tot_vram = 0.0
        tot_rss = 0.0
        max_boot_ms = 0.0
        for gid, w in self._workers:
            wt = w.telemetry()
            tot_vram += float(wt["gpu_vram_used_gb"])
            tot_rss += float(wt["host_peak_rss_gb"])
            max_boot_ms = max(max_boot_ms, float(wt["cold_boot_ms"]))
            per_gpu.append(
                {
                    "gpu_id": gid,
                    "ready": wt["ready"],
                    "gpu_vram_used_gb": wt["gpu_vram_used_gb"],
                    "host_peak_rss_gb": wt["host_peak_rss_gb"],
                    "total_requests": wt["total_requests"],
                }
            )
        return {
            "ready": self.is_running,
            "model_name": self.plan.pack_info.model_name,
            "format": self.plan.pack_info.format,
            "engine_mode": f"{self.plan.engine_mode} (x{len(self._workers)} GPUs)",
            "binary_name": self.plan.binary_name,
            "vram_budget_gb": round(sum(self.plan.per_gpu_vram_gb) if self.plan.per_gpu_vram_gb else self.plan.vram_budget_gb * len(self._workers), 2),
            "max_seq": self.plan.max_seq,
            "gpu_ids": list(self.replica_gpu_ids),
            "gpu_count": len(self._workers),
            "active_replicas": len(self._workers),
            "idle_replicas": self._pool.qsize(),
            "multi_gpu_strategy": "replica",
            "per_gpu": per_gpu,
            "cold_boot_ms": round(max_boot_ms, 2),
            "gpu_vram_used_gb": round(tot_vram, 4),
            "host_peak_rss_gb": round(tot_rss, 4),
            "combined_vram_plus_ram_gb": round(tot_vram + tot_rss, 4),
            "uptime_s": round(time.time() - self._started_at, 2) if self._started_at else 0.0,
            "total_requests": self._total_requests,
            "total_prompt_tokens": self._total_prompt_tokens,
            "total_completion_tokens": self._total_completion_tokens,
            "last_request": self._last_metrics,
        }
