"""Deterministic unit & HTTP integration tests for HARP-Q multi-user scheduler, calibration, and async job API."""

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
from harpq.scheduler import (
    ClientLimitError,
    QueueFullError,
    QueueTimeoutError,
    RequestCanceledError,
    RequestScheduler,
    SchedulerConfig,
)
from harpq.server import create_server


def _http_req(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict[str, Any] | str]:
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
            body: dict[str, Any] | str = json.loads(raw)
        except Exception:
            body = raw
        return exc.code, out_hdrs, body


@dataclass
class _FakePackInfo:
    pack_dir: Path = Path("/tmp/fake_pack")
    format: str = "HQQW4001"
    model_name: str = "Qwen4-Test"
    disk_bytes: int = 123456
    n_layers: int = 4
    hidden: int = 256
    inter: int = 512
    n_heads: int = 4
    n_kv_heads: int = 2
    vocab: int = 1024
    n_experts: int = 8
    top_k: int = 2
    manifest: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.manifest is None:
            self.manifest = {"architecture": "qwen4exp"}


@dataclass
class _FakePlan:
    pack_info: _FakePackInfo
    engine_mode: str = "resident_p2"
    vram_budget_gb: float = 20.0
    max_seq: int = 8192


class _FakeTokenizer:
    architecture = "qwen4exp"

    def format_chat_prompt(self, messages: list[dict[str, str]]) -> str:
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

    def encode(self, text: str, add_bos: bool | None = None) -> list[int]:
        return [ord(c) % 256 for c in text]

    def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(t) for t in tokens)

    def detect_chat_style(self) -> str:
        return "chatml"


class _ControllableFakeSession:
    """Thread-safe fake warm session allowing exact deterministic gating of generation steps."""

    def __init__(self, *, gpu_count: int = 1, strategy: str = "single") -> None:
        self.plan = _FakePlan(pack_info=_FakePackInfo())
        self.tokenizer = _FakeTokenizer()
        self.gpu_count = gpu_count
        self.strategy = strategy
        self.lock = threading.Lock()
        self.calls: list[dict[str, Any]] = []
        self.started_event = threading.Event()
        self.release_event = threading.Event()
        self.release_event.set()
        self.stream_mid_event = threading.Event()
        self.stream_continue_event = threading.Event()
        self.stream_continue_event.set()
        self.custom_generate_text: str | None = None
        self.custom_stream_chunks: list[str] | None = None
        self.total_requests = 0

    def telemetry(self) -> dict[str, Any]:
        return {
            "ready": True,
            "model_name": self.plan.pack_info.model_name,
            "format": self.plan.pack_info.format,
            "engine_mode": self.plan.engine_mode,
            "vram_budget_gb": self.plan.vram_budget_gb,
            "max_seq": self.plan.max_seq,
            "gpu_ids": list(range(self.gpu_count)),
            "gpu_count": self.gpu_count,
            "active_replicas": self.gpu_count if self.strategy == "replica" else 1,
            "multi_gpu_strategy": self.strategy,
            "gpu_vram_used_gb": 19.5,
            "host_peak_rss_gb": 0.29,
            "combined_vram_plus_ram_gb": 19.79,
            "total_requests": self.total_requests,
            "total_prompt_tokens": self.total_requests * 10,
            "total_completion_tokens": self.total_requests * 4,
            "last_request": {"steady_tok_s": 250.0, "ttft_ms": 12.0},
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
        with self.lock:
            self.calls.append({"prompt": prompt_text, "max_tokens": max_tokens})
        self.started_event.set()
        self.release_event.wait(timeout=5.0)
        with self.lock:
            self.total_requests += 1
        return GenerationResult(
            request_id="req-test",
            text=self.custom_generate_text if self.custom_generate_text is not None else f"ok(max={max_tokens})",
            token_ids=[1, 2, 3],
            prompt_tokens=10,
            completion_tokens=3,
            finish_reason="stop",
            ttft_ms=10.0,
            steady_tok_s=240.0,
            steady_odirect_gb_per_tok=0.0,
            gpu_vram_used_gb=19.5,
            host_peak_rss_gb=0.29,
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
        with self.lock:
            self.calls.append({"prompt": prompt_text, "max_tokens": max_tokens, "stream": True})
        self.started_event.set()
        chunks = self.custom_stream_chunks if self.custom_stream_chunks is not None else ["Hello ", "HARP-Q!"]
        if chunks:
            yield chunks[0], None
        self.stream_mid_event.set()
        self.stream_continue_event.wait(timeout=5.0)
        for ch in chunks[1:]:
            yield ch, None
        with self.lock:
            self.total_requests += 1
        final = GenerationResult(
            request_id="req-stream",
            text="".join(chunks),
            token_ids=[1, 2],
            prompt_tokens=8,
            completion_tokens=len(chunks),
            finish_reason="stop",
            ttft_ms=9.0,
            steady_tok_s=260.0,
            steady_odirect_gb_per_tok=0.0,
            gpu_vram_used_gb=19.5,
            host_peak_rss_gb=0.29,
        )
        yield "", final


class SchedulerUnitTests(unittest.TestCase):
    def test_scheduler_backpressure_queue_full_client_limit_and_timeout(self) -> None:
        sched = RequestScheduler(
            SchedulerConfig(
                max_concurrent=1,
                max_queue_size=2,
                queue_timeout_s=0.12,
                max_per_client=2,
            )
        )
        lease0 = sched.acquire(client_id="alice", est_cost=100)
        try:
            queued_alice = threading.Event()
            alice_err: list[BaseException] = []

            def _wait_alice() -> None:
                try:
                    with sched.acquire(
                        client_id="alice",
                        est_cost=100,
                        timeout_s=1.0,
                        on_admitted_or_queued=queued_alice.set,
                    ):
                        pass
                except BaseException as exc:
                    alice_err.append(exc)

            t1 = threading.Thread(target=_wait_alice)
            t1.start()
            self.assertTrue(queued_alice.wait(timeout=2.0))

            # Alice already has 2 (1 in_flight + 1 queued) -> 3rd hits ClientLimitError (429)
            with self.assertRaises(ClientLimitError) as cm_client:
                sched.acquire(client_id="alice", est_cost=10)
            self.assertEqual(cm_client.exception.http_status, 429)

            # Bob can still take queue slot #2 (with cancel event)
            cancel_bob = threading.Event()
            queued_bob = threading.Event()
            bob_err: list[BaseException] = []

            def _wait_bob() -> None:
                try:
                    with sched.acquire(
                        client_id="bob",
                        est_cost=100,
                        timeout_s=2.0,
                        cancel_event=cancel_bob,
                        on_admitted_or_queued=queued_bob.set,
                    ):
                        pass
                except BaseException as exc:
                    bob_err.append(exc)

            t2 = threading.Thread(target=_wait_bob)
            t2.start()
            self.assertTrue(queued_bob.wait(timeout=2.0))

            # Queue is now full (2/2) -> Carol hits QueueFullError (429) immediately
            with self.assertRaises(QueueFullError) as cm_full:
                sched.acquire(client_id="carol", est_cost=10)
            self.assertEqual(cm_full.exception.http_status, 429)
            self.assertGreaterEqual(cm_full.exception.retry_after_s, 1)

            # Cancel Bob while queued -> raises RequestCanceledError cleanly and frees a queue slot
            cancel_bob.set()
            sched.wake_waiters()
            t2.join(timeout=2.0)
            self.assertEqual(len(bob_err), 1)
            self.assertIsInstance(bob_err[0], RequestCanceledError)

            # Carol can now enqueue and hits QueueTimeoutError (503) after 0.12s
            with self.assertRaises(QueueTimeoutError) as cm_to:
                sched.acquire(client_id="carol", est_cost=10)
            self.assertEqual(cm_to.exception.http_status, 503)
        finally:
            lease0.release()

        t1.join(timeout=2.0)
        self.assertEqual(alice_err, [])
        tel = sched.telemetry()
        self.assertEqual(tel["in_flight"], 0)
        self.assertEqual(tel["queued"], 0)
        self.assertEqual(tel["rejected_client_limit_total"], 1)
        self.assertEqual(tel["rejected_queue_full_total"], 1)
        self.assertEqual(tel["timed_out_total"], 1)
        self.assertEqual(tel["canceled_queued_total"], 1)

    def test_scheduler_sjf_priority_and_fair_policies(self) -> None:
        # 1. SJF + explicit priority ordering
        sjf = RequestScheduler(SchedulerConfig(max_concurrent=1, max_queue_size=8, queue_policy="sjf"))
        order: list[str] = []
        holder = sjf.acquire(client_id="init", est_cost=10)

        specs = [
            ("huge_normal", "u1", 4096, 0),
            ("med_normal", "u2", 512, 0),
            ("tiny_normal", "u3", 32, 0),
            ("huge_vip", "u4", 8192, 10),
        ]
        threads = []
        for label, cid, cost, prio in specs:
            qev = threading.Event()

            def _run(lbl: str = label, c: str = cid, ec: int = cost, p: int = prio, ev: threading.Event = qev) -> None:
                with sjf.acquire(client_id=c, est_cost=ec, priority=p, on_admitted_or_queued=ev.set):
                    order.append(lbl)

            th = threading.Thread(target=_run)
            th.start()
            self.assertTrue(qev.wait(timeout=2.0))
            threads.append(th)

        holder.release()
        for th in threads:
            th.join(timeout=2.0)

        self.assertEqual(order, ["huge_vip", "tiny_normal", "med_normal", "huge_normal"])

        # 2. Fair round-robin across clients (Client B beats Client A's stacked burst)
        fair = RequestScheduler(SchedulerConfig(max_concurrent=1, max_queue_size=8, queue_policy="fair"))
        fair_order: list[str] = []
        hold_a = fair.acquire(client_id="client_a", est_cost=100)
        fair_specs = [("a1", "client_a"), ("a2", "client_a"), ("b1", "client_b")]
        fthreads = []
        for label, cid in fair_specs:
            qev = threading.Event()

            def _run_f(lbl: str = label, c: str = cid, ev: threading.Event = qev) -> None:
                with fair.acquire(client_id=c, est_cost=100, on_admitted_or_queued=ev.set):
                    fair_order.append(lbl)

            th = threading.Thread(target=_run_f)
            th.start()
            self.assertTrue(qev.wait(timeout=2.0))
            fthreads.append(th)

        hold_a.release()
        for th in fthreads:
            th.join(timeout=2.0)

        # Client B has never been served (last_served=0 < client_a's 1) so b1 jumps ahead of a1, a2!
        self.assertEqual(fair_order[0], "b1")
        self.assertEqual(set(fair_order[1:]), {"a1", "a2"})

    def test_scheduler_hot_recalibration_and_validation(self) -> None:
        sched = RequestScheduler(SchedulerConfig(max_concurrent=2, max_queue_size=16), max_hw_concurrent=3)
        updated = sched.update_config(
            {
                "max_concurrent": 3,
                "max_queue_size": 8,
                "queue_timeout_s": 15.5,
                "queue_policy": "fair",
                "max_per_client": 2,
                "max_tokens_cap": 1024,
            }
        )
        self.assertEqual(updated["max_concurrent"], 3)
        self.assertEqual(updated["max_queue_size"], 8)
        self.assertEqual(updated["queue_policy"], "fair")
        self.assertEqual(sched.clamp_max_tokens(4096), 1024)
        self.assertEqual(sched.clamp_max_tokens(256), 256)

        with self.assertRaises(ValueError):
            sched.update_config({"max_concurrent": 4})  # exceeds hw_concurrent=3
        with self.assertRaises(ValueError):
            sched.update_config({"queue_policy": "invalid"})
        with self.assertRaises(ValueError):
            sched.update_config({"max_queue_size": True})
        with self.assertRaises(ValueError):
            sched.update_config({"unknown_knob": 1})


class HttpServerCalibrationAndAsyncTests(unittest.TestCase):
    def setUp(self) -> None:
        self.session = _ControllableFakeSession(gpu_count=1, strategy="single")
        self.server = create_server(
            "127.0.0.1",
            0,
            self.session,  # type: ignore[arg-type]
            served_model_name="qwen4-test",
            api_key="secret-tok",
            scheduler_config=SchedulerConfig(
                max_concurrent=1,
                max_queue_size=2,
                queue_timeout_s=2.0,
                queue_policy="sjf",
                max_tokens_cap=64,
            ),
        )
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.auth = {"Authorization": "Bearer secret-tok"}
        self.thr = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thr.start()

    def tearDown(self) -> None:
        self.session.release_event.set()
        self.session.stream_continue_event.set()
        self.server.shutdown()
        self.server.server_close()
        self.thr.join(timeout=2.0)

    def test_http_calibration_backpressure_headers_and_metrics(self) -> None:
        # 1. GET /health exposes scheduler & async_jobs summaries without auth
        st, _h, health = _http_req(f"{self.base}/health")
        self.assertEqual(st, 200)
        assert isinstance(health, dict)
        self.assertEqual(health["scheduler"]["queue_policy"], "sjf")
        self.assertEqual(health["scheduler"]["max_tokens_cap"], 64)
        self.assertEqual(health["async_jobs"]["total"], 0)

        # 2. GET /v1/harpq/config requires auth & returns exact config
        st_unauth, _, _ = _http_req(f"{self.base}/v1/harpq/config")
        self.assertEqual(st_unauth, 401)
        st, _, cfg = _http_req(f"{self.base}/v1/harpq/config", headers=self.auth)
        self.assertEqual(st, 200)
        assert isinstance(cfg, dict)
        self.assertEqual(cfg["max_tokens_cap"], 64)

        # 3. max_tokens_cap clamping + scheduler headers on /v1/chat/completions
        st, hdrs, resp = _http_req(
            f"{self.base}/v1/chat/completions",
            method="POST",
            headers=self.auth,
            payload={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 9999},
        )
        self.assertEqual(st, 200)
        assert isinstance(resp, dict)
        self.assertEqual(resp["choices"][0]["message"]["content"], "ok(max=64)")
        self.assertIn("x-harpq-queue-wait-ms", hdrs)
        self.assertEqual(hdrs["x-harpq-queue-policy"], "sjf")
        self.assertIn("queue_wait_ms", resp["harpq_metrics"])

        # 3b. Omitted max_tokens & Ollama num_predict=-1 inherit default_max_tokens (clamped by cap, NOT hardcoded 256)
        st_om, _, resp_om = _http_req(
            f"{self.base}/v1/chat/completions",
            method="POST",
            headers=self.auth,
            payload={"messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st_om, 200)
        assert isinstance(resp_om, dict)
        self.assertEqual(resp_om["choices"][0]["message"]["content"], "ok(max=64)")

        # With cap raised to 0 (unlimited), Ollama num_predict=-1 uses min(262144, max_seq=8192) -> 8192
        _http_req(f"{self.base}/v1/harpq/config", method="POST", headers=self.auth, payload={"max_tokens_cap": 0})
        st_ol, _, resp_ol = _http_req(
            f"{self.base}/api/chat",
            method="POST",
            headers=self.auth,
            payload={"messages": [{"role": "user", "content": "hi"}], "stream": False, "options": {"num_predict": -1}},
        )
        self.assertEqual(st_ol, 200)
        assert isinstance(resp_ol, dict)
        self.assertEqual(resp_ol["message"]["content"], "ok(max=8192)")
        _http_req(f"{self.base}/v1/harpq/config", method="POST", headers=self.auth, payload={"max_tokens_cap": 64})

        # 4. Hot-recalibrate max_queue_size=0 via POST /v1/harpq/config and verify 429 + Retry-After
        st, _, upd = _http_req(
            f"{self.base}/v1/harpq/config",
            method="POST",
            headers=self.auth,
            payload={"max_queue_size": 0, "max_tokens_cap": 32},
        )
        self.assertEqual(st, 200)
        assert isinstance(upd, dict)
        self.assertEqual(upd["config"]["max_queue_size"], 0)
        self.assertEqual(upd["config"]["max_tokens_cap"], 32)

        self.session.started_event.clear()
        self.session.release_event.clear()
        res1: list[tuple[int, dict[str, str], Any]] = []

        def _req1() -> None:
            res1.append(
                _http_req(
                    f"{self.base}/v1/completions",
                    method="POST",
                    headers={**self.auth, "X-Client-ID": "user-1"},
                    payload={"prompt": "hello", "max_tokens": 500},
                )
            )

        t1 = threading.Thread(target=_req1)
        t1.start()
        self.assertTrue(self.session.started_event.wait(timeout=2.0))

        # Second concurrent request must fail fast with 429 + Retry-After
        st2, hdrs2, body2 = _http_req(
            f"{self.base}/v1/completions",
            method="POST",
            headers={**self.auth, "X-Client-ID": "user-2"},
            payload={"prompt": "hello2", "max_tokens": 16},
        )
        self.assertEqual(st2, 429)
        self.assertIn("retry-after", hdrs2)
        assert isinstance(body2, dict)
        self.assertEqual(body2["error"]["type"], "rate_limit_error")

        # Restore queue=2 and timeout=0.08 to verify 503 timeout while req1 still holds GPU
        st, _, _ = _http_req(
            f"{self.base}/v1/harpq/config",
            method="POST",
            headers=self.auth,
            payload={"max_queue_size": 2, "queue_timeout_s": 0.08},
        )
        self.assertEqual(st, 200)

        st3, hdrs3, body3 = _http_req(
            f"{self.base}/v1/completions",
            method="POST",
            headers={**self.auth, "X-Client-ID": "user-3"},
            payload={"prompt": "hello3", "max_tokens": 16},
        )
        self.assertEqual(st3, 503)
        self.assertIn("retry-after", hdrs3)
        assert isinstance(body3, dict)
        self.assertEqual(body3["error"]["type"], "server_overloaded_error")

        # Release req1 and check Prometheus /metrics
        self.session.release_event.set()
        t1.join(timeout=2.0)
        self.assertEqual(res1[0][0], 200)
        self.assertEqual(res1[0][2]["choices"][0]["text"], "ok(max=32)")

        st_m, _, metrics_txt = _http_req(f"{self.base}/metrics", headers=self.auth)
        self.assertEqual(st_m, 200)
        assert isinstance(metrics_txt, str)
        self.assertIn("harpq_requests_in_flight", metrics_txt)
        self.assertIn('reason="queue_full"} 1', metrics_txt)
        self.assertIn('reason="timeout"} 1', metrics_txt)
        self.assertIn("harpq_async_jobs_active", metrics_txt)

    def test_http_async_jobs_submit_poll_live_partial_and_cancel(self) -> None:
        # Hold stream midway so we can inspect live running partial_text and cancel a queued second job
        self.session.stream_mid_event.clear()
        self.session.stream_continue_event.clear()

        # Webhook disabled by default -> 400
        st_wh, _, _ = _http_req(
            f"{self.base}/v1/async/chat/completions",
            method="POST",
            headers=self.auth,
            payload={
                "messages": [{"role": "user", "content": "hi"}],
                "webhook_url": "https://example.com/hook",
            },
        )
        self.assertEqual(st_wh, 400)

        # Submit Job 1 -> 202 Accepted
        st1, hdrs1, job1 = _http_req(
            f"{self.base}/v1/async/chat/completions",
            method="POST",
            headers={**self.auth, "X-Client-ID": "async-u1"},
            payload={
                "messages": [{"role": "user", "content": "Merhaba"}],
                "max_tokens": 128,
                "metadata": {"trace": "t1"},
            },
        )
        self.assertEqual(st1, 202)
        assert isinstance(job1, dict)
        j1_id = job1["id"]
        self.assertEqual(hdrs1.get("location"), f"/v1/async/jobs/{j1_id}")
        self.assertEqual(job1["metadata"], {"trace": "t1"})

        # Wait until Job 1 emits first chunk
        self.assertTrue(self.session.stream_mid_event.wait(timeout=2.0))
        st_p, _, snap1 = _http_req(f"{self.base}/v1/async/jobs/{j1_id}", headers=self.auth)
        self.assertEqual(st_p, 200)
        assert isinstance(snap1, dict)
        self.assertEqual(snap1["status"], "running")
        self.assertEqual(snap1["partial_text"], "Hello ")
        self.assertGreaterEqual(snap1["generated_tokens"], 1)

        # Submit Job 2 while Job 1 is running -> 202 Accepted (queued)
        st2, _, job2 = _http_req(
            f"{self.base}/v1/async/completions",
            method="POST",
            headers={**self.auth, "X-Client-ID": "async-u2"},
            payload={"prompt": "queued job", "max_tokens": 16},
        )
        self.assertEqual(st2, 202)
        assert isinstance(job2, dict)
        j2_id = job2["id"]
        self.assertEqual(job2["status"], "queued")

        # Cancel Job 2 via DELETE -> canceled immediately and never runs
        st_del, _, del_snap = _http_req(
            f"{self.base}/v1/async/jobs/{j2_id}",
            method="DELETE",
            headers=self.auth,
        )
        self.assertEqual(st_del, 200)
        assert isinstance(del_snap, dict)
        self.assertEqual(del_snap["status"], "canceled")

        # Release Job 1 -> polls to completed with full OpenAI response
        calls_before = len(self.session.calls)
        self.session.stream_continue_event.set()
        final_snap: dict[str, Any] = {}
        for _ in range(50):
            _, _, cur = _http_req(f"{self.base}/v1/async/jobs/{j1_id}", headers=self.auth)
            assert isinstance(cur, dict)
            final_snap = cur
            if cur["status"] == "completed":
                break
            time.sleep(0.02)
        self.assertEqual(final_snap.get("status"), "completed")
        self.assertEqual(final_snap["response"]["object"], "chat.completion")
        self.assertEqual(final_snap["response"]["choices"][0]["message"]["content"], "Hello HARP-Q!")
        self.assertIn("queue_wait_ms", final_snap["response"]["harpq_metrics"])
        # Job 2 never touched the engine!
        self.assertEqual(len(self.session.calls), calls_before)

        # GET /v1/async/jobs lists both jobs with accurate summary
        st_lst, _, lst = _http_req(f"{self.base}/v1/async/jobs", headers=self.auth)
        self.assertEqual(st_lst, 200)
        assert isinstance(lst, dict)
        self.assertEqual(lst["summary"]["completed"], 1)
        self.assertEqual(lst["summary"]["canceled"], 1)

        # SSRF guard blocks loopback webhook even when allow_webhooks is enabled
        from harpq.scheduler import _validate_webhook_url

        with self.assertRaises(ValueError):
            _validate_webhook_url("http://127.0.0.1:8080/internal")
        with self.assertRaises(ValueError):
            _validate_webhook_url("http://169.254.169.254/latest/meta-data/")

    def test_async_job_live_sse_stream_and_reconnect_replay(self) -> None:
        self.session.stream_mid_event.clear()
        self.session.stream_continue_event.clear()

        st_nf, _, _ = _http_req(f"{self.base}/v1/async/jobs/job-missing/stream", headers=self.auth)
        self.assertEqual(st_nf, 404)

        st, _, job = _http_req(
            f"{self.base}/v1/async/chat/completions",
            method="POST",
            headers=self.auth,
            payload={"messages": [{"role": "user", "content": "stream async"}], "max_tokens": 32},
        )
        self.assertEqual(st, 202)
        assert isinstance(job, dict)
        jid = job["id"]
        self.assertEqual(job["stream_url"], f"/v1/async/jobs/{jid}/stream")
        self.assertTrue(self.session.stream_mid_event.wait(timeout=2.0))

        # Attach live SSE consumer while job is midway, then release remainder
        received: list[tuple[str, Any]] = []

        def _consume() -> None:
            req = urllib.request.Request(f"{self.base}/v1/async/jobs/{jid}/stream", headers=self.auth)
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                cur_ev = "message"
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if line.startswith("event: "):
                        cur_ev = line[7:].strip()
                    elif line.startswith("data: "):
                        d = line[6:].strip()
                        if d == "[DONE]":
                            received.append(("eof", "[DONE]"))
                            break
                        received.append((cur_ev, json.loads(d)))
                        cur_ev = "message"

        thr = threading.Thread(target=_consume)
        thr.start()
        time.sleep(0.05)
        self.session.stream_continue_event.set()
        thr.join(timeout=3.0)

        deltas = [d["delta"] for ev, d in received if ev == "delta"]
        self.assertEqual(deltas, ["Hello ", "HARP-Q!"])
        done_evs = [d for ev, d in received if ev == "done"]
        self.assertEqual(len(done_evs), 1)
        self.assertEqual(done_evs[0]["status"], "completed")
        self.assertEqual(done_evs[0]["response"]["choices"][0]["message"]["content"], "Hello HARP-Q!")

        # Re-attaching with ?from_index=1 replays only chunk 1 + done
        req2 = urllib.request.Request(f"{self.base}/v1/async/jobs/{jid}/stream?from_index=1", headers=self.auth)
        replay_deltas: list[str] = []
        with urllib.request.urlopen(req2, timeout=5.0) as resp2:
            cur_ev = "message"
            for raw_line in resp2:
                line = raw_line.decode("utf-8").strip()
                if line.startswith("event: "):
                    cur_ev = line[7:].strip()
                elif line.startswith("data: "):
                    d = line[6:].strip()
                    if d == "[DONE]":
                        break
                    if cur_ev == "delta":
                        replay_deltas.append(json.loads(d)["delta"])
        self.assertEqual(replay_deltas, ["HARP-Q!"])

    def test_anthropic_messages_beta_thinking_stream_and_count_tokens(self) -> None:
        x_auth = {"x-api-key": "secret-tok", "anthropic-version": "2023-06-01"}

        # 1. POST /v1/messages/count_tokens
        st_ct, _, ct = _http_req(
            f"{self.base}/v1/messages/count_tokens",
            method="POST",
            headers=x_auth,
            payload={
                "model": "qwen4:35b-a3b",
                "system": [{"type": "text", "text": "You are helpful."}],
                "messages": [{"role": "user", "content": [{"type": "text", "text": "Merhaba"}]}],
            },
        )
        self.assertEqual(st_ct, 200)
        assert isinstance(ct, dict)
        self.assertGreater(ct["input_tokens"], 0)

        # 2. Non-streaming POST /v1/messages?beta=true with <think>...</think> splitting & tools
        self.session.custom_generate_text = "<think>Check 2+2.</think>\n4"
        st_ns, hdrs_ns, body_ns = _http_req(
            f"{self.base}/v1/messages?beta=true",
            method="POST",
            headers=x_auth,
            payload={
                "model": "qwen4:35b-a3b",
                "max_tokens": 128,
                "system": [{"type": "text", "text": "Be concise."}],
                "tools": [{"name": "bash", "description": "Run shell commands"}],
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "2+2?"}]},
                    {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "bash", "input": {"cmd": "echo 4"}}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "4"}]},
                ],
            },
        )
        self.assertEqual(st_ns, 200)
        self.assertIn("x-harpq-queue-wait-ms", hdrs_ns)
        assert isinstance(body_ns, dict)
        self.assertEqual(body_ns["type"], "message")
        self.assertEqual(body_ns["model"], "qwen4:35b-a3b")
        self.assertEqual(body_ns["stop_reason"], "end_turn")
        self.assertEqual(
            body_ns["content"],
            [{"type": "thinking", "thinking": "Check 2+2."}, {"type": "text", "text": "4"}],
        )
        self.assertEqual(body_ns["usage"], {"input_tokens": 10, "output_tokens": 3})

        # 3. Streaming POST /v1/messages?beta=true with split <think> / </think> boundaries
        self.session.custom_stream_chunks = ["<thi", "nk>plan", " step</thi", "nk>\nAnswer ", "OK!"]
        req = urllib.request.Request(
            f"{self.base}/v1/messages?beta=true",
            data=json.dumps(
                {
                    "model": "qwen4:35b-a3b",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Test stream"}],
                }
            ).encode("utf-8"),
            headers={**x_auth, "Content-Type": "application/json"},
            method="POST",
        )
        ev_seq: list[tuple[str, dict[str, Any]]] = []
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            self.assertEqual(resp.status, 200)
            cur_ev = ""
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if line.startswith("event: "):
                    cur_ev = line[7:].strip()
                elif line.startswith("data: "):
                    ev_seq.append((cur_ev, json.loads(line[6:])))

        ev_names = [e for e, _ in ev_seq]
        self.assertEqual(ev_names[0], "message_start")
        self.assertEqual(ev_names[-2], "message_delta")
        self.assertEqual(ev_names[-1], "message_stop")
        think_text = "".join(
            d["delta"]["thinking"]
            for e, d in ev_seq
            if e == "content_block_delta" and d["delta"]["type"] == "thinking_delta"
        )
        ans_text = "".join(
            d["delta"]["text"]
            for e, d in ev_seq
            if e == "content_block_delta" and d["delta"]["type"] == "text_delta"
        )
        self.assertEqual(think_text, "plan step")
        self.assertEqual(ans_text, "Answer OK!")

    def test_anthropic_qwen4_native_tool_calling_stream_and_multi_turn(self) -> None:
        x_auth = {"x-api-key": "secret-tok", "anthropic-version": "2023-06-01"}
        tools = [
            {
                "name": "Read",
                "description": "Read lines from a file",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string"},
                        "offset": {"type": "integer"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["file_path"],
                },
            },
            {
                "name": "Write",
                "description": "Write file contents",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string"},
                        "content": {"type": "string"},
                        "create_dirs": {"type": "boolean"},
                    },
                    "required": ["file_path", "content"],
                },
            },
            {
                "name": "SubmitResult",
                "description": "Deliver final structured result",
                "input_schema": {
                    "type": "object",
                    "properties": {"summary": {"type": "string"}},
                    "required": ["summary"],
                },
            },
        ]

        # 1. Non-streaming XML <tool_call> with integer coercion & forced tool_choice
        self.session.custom_generate_text = (
            "Need to read main.py.</think>\n"
            "<tool_call>\n"
            "<function=Read>\n"
            "<parameter=file_path>\n/app/main.py\n</parameter>\n"
            "<parameter=offset>\n10\n</parameter>\n"
            "<parameter=limit>\n50\n</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        st, _, resp = _http_req(
            f"{self.base}/v1/messages?beta=true",
            method="POST",
            headers=x_auth,
            payload={
                "model": "qwen4:35b-a3b",
                "max_tokens": 128,
                "system": "You are Claude Code.",
                "tools": tools,
                "tool_choice": {"type": "tool", "name": "Read"},
                "messages": [{"role": "user", "content": "Inspect /app/main.py lines 10-60"}],
            },
        )
        self.assertEqual(st, 200)
        assert isinstance(resp, dict)
        self.assertEqual(resp["stop_reason"], "tool_use")
        self.assertEqual(len(resp["content"]), 2)
        self.assertEqual(resp["content"][0], {"type": "thinking", "thinking": "Need to read main.py."})
        tu = resp["content"][1]
        self.assertEqual(tu["type"], "tool_use")
        self.assertTrue(tu["id"].startswith("toolu_"))
        self.assertEqual(tu["name"], "Read")
        self.assertEqual(tu["input"], {"file_path": "/app/main.py", "offset": 10, "limit": 50})
        self.assertIs(type(tu["input"]["offset"]), int)
        self.assertIs(type(tu["input"]["limit"]), int)

        prompt_sent = self.session.calls[-1]["prompt"]
        self.assertIn("<|im_start|>system\nReasoning effort is set to high.", prompt_sent)
        self.assertIn("# Tools", prompt_sent)
        self.assertIn("<tools>", prompt_sent)
        self.assertIn('"parameters": {"type": "object", "properties": {"file_path": {"type": "string"}', prompt_sent)
        self.assertIn("You MUST invoke the function `Read`", prompt_sent)
        self.assertTrue(prompt_sent.endswith("<|im_start|>assistant\n<think>"))

        # 2. Streaming SSE with TWO parallel tool calls (XML w/ preserved indentation + JSON fallback) split across chunks
        self.session.custom_stream_chunks = [
            "plan",
            " edit</th",
            "ink>\n  <to",
            "ol_ca",
            "ll>\n<function=Write>\n<parameter=file_path>\n/tmp/a.py\n</parameter>\n"
            "<parameter=content>\n    def f():\n        return 42\n</parameter>\n"
            "<parameter=create_dirs>\ntrue\n</parameter>\n</function>\n</to",
            'ol_call>\n\n<tool_call>{"name": "SubmitResult", "arguments": {"summary": "done"}}</tool_call>\n',
        ]
        req = urllib.request.Request(
            f"{self.base}/v1/messages?beta=true",
            data=json.dumps(
                {
                    "model": "qwen4:35b-a3b",
                    "stream": True,
                    "tools": tools,
                    "messages": [{"role": "user", "content": "Write /tmp/a.py and submit"}],
                }
            ).encode("utf-8"),
            headers={**x_auth, "Content-Type": "application/json"},
            method="POST",
        )
        ev_seq: list[tuple[str, dict[str, Any]]] = []
        with urllib.request.urlopen(req, timeout=5.0) as sresp:
            self.assertEqual(sresp.status, 200)
            cur_ev = ""
            for raw_line in sresp:
                line = raw_line.decode("utf-8").strip()
                if line.startswith("event: "):
                    cur_ev = line[7:].strip()
                elif line.startswith("data: "):
                    ev_seq.append((cur_ev, json.loads(line[6:])))

        block_starts = [d for e, d in ev_seq if e == "content_block_start"]
        self.assertEqual([b["content_block"]["type"] for b in block_starts], ["thinking", "tool_use", "tool_use"])
        self.assertEqual(block_starts[1]["content_block"]["name"], "Write")
        self.assertEqual(block_starts[2]["content_block"]["name"], "SubmitResult")
        json_deltas = [
            json.loads(d["delta"]["partial_json"])
            for e, d in ev_seq
            if e == "content_block_delta" and d["delta"]["type"] == "input_json_delta"
        ]
        self.assertEqual(
            json_deltas[0],
            {"file_path": "/tmp/a.py", "content": "    def f():\n        return 42", "create_dirs": True},
        )
        self.assertIs(json_deltas[0]["create_dirs"], True)
        self.assertEqual(json_deltas[1], {"summary": "done"})
        msg_deltas = [d for e, d in ev_seq if e == "message_delta"]
        self.assertEqual(msg_deltas[-1]["delta"]["stop_reason"], "tool_use")

        # 3. Multi-turn tool_result ordering matches prior tool_use IDs + tool_choice=none + thinking=disabled
        self.session.custom_generate_text = "All set."
        st3, _, resp3 = _http_req(
            f"{self.base}/v1/messages?beta=true",
            method="POST",
            headers=x_auth,
            payload={
                "model": "qwen4:35b-a3b",
                "tools": tools,
                "tool_choice": {"type": "none"},
                "thinking": {"type": "disabled"},
                "messages": [
                    {"role": "user", "content": "Check two files"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": "tu_a", "name": "Read", "input": {"file_path": "a.py"}},
                            {"type": "tool_use", "id": "tu_b", "name": "Read", "input": {"file_path": "b.py"}},
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": "tu_b", "content": "RES_B"},
                            {"type": "tool_result", "tool_use_id": "tu_a", "content": "RES_A"},
                            {"type": "text", "text": "Now summarize"},
                        ],
                    },
                ],
            },
        )
        self.assertEqual(st3, 200)
        assert isinstance(resp3, dict)
        self.assertEqual(resp3["stop_reason"], "end_turn")
        self.assertEqual(resp3["content"], [{"type": "text", "text": "All set."}])
        p3 = self.session.calls[-1]["prompt"]
        self.assertIn("Reasoning effort is set to off.", p3)
        self.assertNotIn("<tools>", p3)
        idx_a = p3.index("<|im_start|>tool\nRES_A\n<|im_end|>")
        idx_b = p3.index("<|im_start|>tool\nRES_B\n<|im_end|>")
        idx_u = p3.index("<|im_start|>user\nNow summarize<|im_end|>")
        self.assertLess(idx_a, idx_b)
        self.assertLess(idx_b, idx_u)
        self.assertTrue(p3.endswith("<|im_start|>assistant\n<think></think>"))

    def test_cli_serve_calibration_flags_parse(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(
            [
                "serve",
                "/tmp/pack",
                "--max-concurrent",
                "3",
                "--max-queue-size",
                "48",
                "--queue-timeout",
                "45",
                "--queue-policy",
                "sjf",
                "--max-per-client",
                "4",
                "--max-tokens-cap",
                "4096",
                "--async-max-jobs",
                "512",
                "--async-ttl",
                "1800",
                "--allow-webhooks",
            ]
        )
        self.assertEqual(args.max_concurrent, 3)
        self.assertEqual(args.max_queue_size, 48)
        self.assertEqual(args.queue_timeout, 45.0)
        self.assertEqual(args.queue_policy, "sjf")
        self.assertEqual(args.max_per_client, 4)
        self.assertEqual(args.max_tokens_cap, 4096)
        self.assertEqual(args.async_max_jobs, 512)
        self.assertEqual(args.async_ttl, 1800.0)
        self.assertTrue(args.allow_webhooks)


if __name__ == "__main__":
    unittest.main()
