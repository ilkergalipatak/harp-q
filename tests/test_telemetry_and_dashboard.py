"""Deterministic tests for live request/IP audit telemetry, optical hierarchy tracing, SSE, and dashboard UI."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from harpq.engine_session import GenerationResult
from harpq.model_manager import ModelEntry, ModelManager
from harpq.model_runtime import ExecutionPlan, ModelPackInfo
from harpq.scheduler import SchedulerConfig
from harpq.server import create_server
from harpq.telemetry_bus import LiveTelemetryBus


class _FakeTokenizer:
    architecture = "qwen4"
    stop_token_ids = [2]

    def encode(self, text: str, add_bos: bool | None = None) -> list[int]:
        return [10 + (i % 97) for i in range(max(1, len(text.split())))]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"t{i}" for i in ids)

    def format_chat_prompt(self, messages: list[dict[str, str]]) -> str:
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

    def detect_chat_style(self) -> str:
        return "chatml"

    def create_streaming_decoder(self, skip_special_tokens: bool = True) -> Any:
        class _Dec:
            def push(self, tid: int) -> str:
                return f"tok{tid} "

            def flush(self) -> str:
                return ""

        return _Dec()


class _TracingFakeSession:
    """Fake inference session emitting real-shaped native trace dicts on GPU 2."""

    def __init__(self, pack_dir: Path, *, model_name: str = "qwen4-35b-a3b", gpu_ids: tuple[int, ...] = (0, 1, 2, 3), delay_s: float = 0.0) -> None:
        self.pack_info = ModelPackInfo(
            pack_dir=pack_dir,
            format="HQQW4001",
            model_name=model_name,
            n_layers=40,
            hidden=2048,
            inter=512,
            q_dim=2048,
            kv_dim=512,
            head_dim=256,
            n_heads=16,
            n_kv_heads=2,
            vocab=262144,
            n_experts=256,
            top_k=8,
            disk_bytes=16_500_000_000,
            trunk_bytes=1_200_000_000,
            emb_bytes=1_024_000_000,
            stage_files={"s0": 7_000_000_000, "s1": 7_000_000_000},
            available_stages=[0, 1],
            has_tokenizer=True,
            source_gguf=None,
            min_vram_gb=18.0,
            recommended_vram_gb=20.5,
            estimated_host_rss_gb=0.35,
            kv_bytes_per_token=1024,
            manifest={"architecture": "qwen4", "max_seq": 524288},
        )
        self.plan = ExecutionPlan(
            pack_info=self.pack_info,
            binary_path=None,
            binary_name="harpq_run_qwen4",
            vram_budget_gb=20.0,
            max_seq=524288,
            engine_mode="qwen4_dflash2_vmm",
            engine_args=[],
            estimated_vram_gb=19.8,
            estimated_host_rss_gb=0.35,
            estimated_kv_gb=0.5,
            estimated_ssd_gb_per_tok=0.0,
            warnings=[],
            gpu_ids=gpu_ids,
            multi_gpu_strategy="replica" if len(gpu_ids) > 1 else "single",
        )
        self.tokenizer = _FakeTokenizer()
        self.delay_s = delay_s
        self.closed = False
        self._last_metrics: dict[str, Any] | None = None

    def start(self) -> dict[str, Any]:
        return {"event": "ready"}

    def close(self) -> None:
        self.closed = True

    def generate_stream(
        self,
        *,
        prompt_text: str = "",
        max_tokens: int = 32,
        stop_strings: Any = None,
        spec_mode: str = "default",
        spec_k: int = 0,
        trace_callback: Any = None,
        **kwargs: Any,
    ):
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        if trace_callback is not None:
            trace_callback(
                {
                    "event": "trace",
                    "gpu_id": 2,
                    "phase": "prefill",
                    "pos": 18,
                    "max_seq": 524288,
                    "token_id": 1442,
                    "experts": [12, 48, 77, 103, 145, 199, 211, 250],
                    "drafter": "dflash2",
                    "n_draft": 0,
                    "n_acc": 0,
                    "ple_odirect_mb": 0.64,
                    "ple_rows": 18,
                    "ple_cache_hits": 4,
                    "ple_dedup_hits": 2,
                    "ssd_mb": 0.0,
                    "evictions": 0,
                    "vram_hit_pct": 100.0,
                    "crc_ok": 18,
                    "kv_mb": 2.4,
                    "kv_slabs": 1,
                    "live_tok_s": 0.0,
                }
            )
            trace_callback(
                {
                    "event": "trace",
                    "gpu_id": 2,
                    "phase": "decode",
                    "pos": 24,
                    "max_seq": 524288,
                    "token_id": 8831,
                    "experts": [5, 19, 64, 128, 160, 200, 224, 255],
                    "drafter": "dflash2",
                    "n_draft": 8,
                    "n_acc": 5,
                    "ple_odirect_mb": 1.12,
                    "ple_rows": 24,
                    "ple_cache_hits": 8,
                    "ple_dedup_hits": 5,
                    "ssd_mb": 0.0,
                    "evictions": 0,
                    "vram_hit_pct": 100.0,
                    "crc_ok": 24,
                    "kv_mb": 2.8,
                    "kv_slabs": 1,
                    "live_tok_s": 215.4,
                    "gen_tokens": 6,
                }
            )
        res = GenerationResult(
            request_id="fake-req",
            text="Hello from HARP-Q optical telemetry test.",
            token_ids=[11, 12, 13, 14, 15, 16],
            prompt_tokens=18,
            completion_tokens=6,
            finish_reason="stop",
            ttft_ms=14.5,
            steady_tok_s=215.4,
            steady_odirect_gb_per_tok=0.0,
            gpu_vram_used_gb=19.8,
            host_peak_rss_gb=0.35,
            vram_hit_pct=100.0,
            gpu_id=2,
            ple_odirect_mb=1.12,
            kv_committed_gb=0.0028,
        )
        self._last_metrics = res.to_dict()
        yield "Hello from HARP-Q ", None
        yield "optical telemetry test.", res

    def generate(self, **kwargs: Any) -> GenerationResult:
        final = None
        for _d, r in self.generate_stream(**kwargs):
            if r is not None:
                final = r
        assert final is not None
        return final

    def telemetry(self) -> dict[str, Any]:
        return {
            "ready": not self.closed,
            "model_name": self.pack_info.model_name,
            "format": self.pack_info.format,
            "engine_mode": self.plan.engine_mode,
            "vram_budget_gb": self.plan.vram_budget_gb,
            "max_seq": self.plan.max_seq,
            "gpu_ids": list(self.plan.gpu_ids),
            "gpu_count": len(self.plan.gpu_ids),
            "multi_gpu_strategy": self.plan.multi_gpu_strategy,
            "active_replicas": len(self.plan.gpu_ids),
            "gpu_vram_used_gb": 19.8,
            "host_peak_rss_gb": 0.35,
            "combined_vram_plus_ram_gb": 20.15,
            "total_requests": 1,
            "total_prompt_tokens": 18,
            "total_completion_tokens": 6,
            "last_request": self._last_metrics,
        }


def _http_req(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers.items()), err.read()


class TestTelemetryBusUnit(unittest.TestCase):
    def test_log_ring_ip_summary_and_nonblocking_sse(self) -> None:
        bus = LiveTelemetryBus(max_logs=40, max_disc_ops=40)
        sub_id, q = bus.subscribe()

        # Fill subscriber queue far beyond maxsize (128) — must never block!
        for i in range(160):
            bus.broadcast("ping", {"i": i})
        self.assertGreater(q.qsize(), 0)
        bus.unsubscribe(sub_id)
        self.assertEqual(bus.subscriber_count(), 0)

        r1 = bus.begin_request(ip="10.1.2.3", raw_ip="127.0.0.1", path="/v1/chat/completions", api_flavor="openai", model="qwen4")
        bus.update_request(r1["req_id"], state="done", status=200, prompt_tokens=100, completion_tokens=50, gpu_id=1)
        bus.record_instant_request(ip="10.1.2.3", path="/v1/messages", api_flavor="anthropic", model="qwen4", status=429, state="rejected", error="limit")

        data = bus.list_logs(limit=10)
        self.assertEqual(len(data["logs"]), 2)
        self.assertEqual(data["stats"]["total_requests"], 2)
        self.assertEqual(data["stats"]["total_429"], 1)
        self.assertEqual(data["stats"]["unique_ips"], 1)
        self.assertEqual(data["stats"]["total_prompt_tokens"], 100)
        self.assertEqual(data["stats"]["total_completion_tokens"], 50)
        self.assertEqual(data["ip_summary"][0]["ip"], "10.1.2.3")
        self.assertEqual(data["ip_summary"][0]["rate_limited"], 1)

        # Trace recording and deltas
        bus.ensure_gpu_slots([0, 1], model="qwen4", format_id="HQQW4001", mode="qwen4_dflash2_vmm")
        op1 = bus.record_engine_trace(
            1,
            {"phase": "prefill", "pos": 10, "max_seq": 4096, "token_id": 500, "experts": [1, 2, 3, 4, 5, 6, 7, 8], "ple_odirect_mb": 0.5, "kv_mb": 1.2, "kv_slabs": 1},
            req_id=r1["req_id"],
            client_ip="10.1.2.3",
            live_tok_s=180.0,
        )
        op2 = bus.record_engine_trace(
            1,
            {"phase": "decode", "pos": 14, "max_seq": 4096, "token_id": 501, "experts": [9, 10], "ple_odirect_mb": 0.75, "kv_mb": 1.4, "kv_slabs": 1},
            req_id=r1["req_id"],
            client_ip="10.1.2.3",
            live_tok_s=210.0,
        )
        self.assertEqual(op1["embd_sector_hex"], f"0x{500 * 4096:08x}")
        self.assertAlmostEqual(op2["ple_delta_kb"], 250.0, places=1)
        self.assertEqual(op2["experts_in"], [9, 10])
        self.assertEqual(op2["experts_out"], [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(op2["experts_kept"], [])
        bus.mark_gpu_idle(1, req_id=r1["req_id"], steady_tok_s=210.0)
        hier = bus.hierarchy_snapshot()
        self.assertEqual(hier["gpu_slots"][1]["state"], "idle")


class TestServerLiveObservability(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.pack_dir = Path(self._tmp.name) / "qwen4_pack"
        self.pack_dir.mkdir(parents=True)
        # Create small real dummy pack files so compartment inspection reports actual byte sizes
        (self.pack_dir / "trunk_qwen4.bin").write_bytes(b"\x00" * 4096)
        (self.pack_dir / "experts_s0.bin").write_bytes(b"\x00" * 8192)
        (self.pack_dir / "token_embd_f16.bin").write_bytes(b"\x00" * 4096)

        self.session = _TracingFakeSession(self.pack_dir)
        self.server = create_server(
            "127.0.0.1",
            0,
            self.session,
            served_model_name="qwen4-35b-a3b",
            scheduler_config=SchedulerConfig(max_concurrent=4, max_per_client=16, max_queue_size=16),
        )
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=3.0)
        self._tmp.cleanup()

    def test_root_ollama_compat_and_dashboard_html(self) -> None:
        # API clients without text/html still receive exact Ollama liveness string
        st, _h, body = _http_req(f"{self.base}/")
        self.assertEqual(st, 200)
        self.assertEqual(body.decode("utf-8"), "Ollama is running")

        # Browsers requesting text/html on / OR hitting /ui and /dashboard receive the live UI
        for path, hdrs in (
            ("/", {"Accept": "text/html,application/xhtml+xml"}),
            ("/ui", {}),
            ("/dashboard", {}),
        ):
            st, h, body = _http_req(f"{self.base}{path}", headers=hdrs)
            self.assertEqual(st, 200)
            self.assertIn("text/html", h.get("Content-Type", ""))
            html = body.decode("utf-8")
            self.assertIn('name="color-scheme" content="dark light"', html)
            self.assertIn('tabindex="0" role="region"', html)
            self.assertIn('id="motion-toggle">Pause Motion</button>', html)
            self.assertIn('id="expert-matrix"', html)
            self.assertIn('id="expert-tray"', html)
            self.assertIn('id="sim-wires"', html)
            self.assertNotIn("aria-pressed", html)

    def test_real_ip_logging_traces_hierarchy_and_sse(self) -> None:
        # 1. OpenAI chat completion via nginx X-Forwarded-For
        st, _h, _b = _http_req(
            f"{self.base}/v1/chat/completions",
            method="POST",
            headers={"X-Forwarded-For": "203.0.113.42, 10.0.0.1", "User-Agent": "ContinueDev/1.0"},
            body={"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
        )
        self.assertEqual(st, 200)

        # 2. Anthropic messages via Cloudflare CF-Connecting-IP
        st, _h, _b = _http_req(
            f"{self.base}/v1/messages",
            method="POST",
            headers={"CF-Connecting-IP": "198.51.100.7", "User-Agent": "ClaudeCode/2.1"},
            body={"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 16},
        )
        self.assertEqual(st, 200)

        # 3. Ollama chat via X-Real-IP
        st, _h, _b = _http_req(
            f"{self.base}/api/chat",
            method="POST",
            headers={"X-Real-IP": "192.0.2.99"},
            body={"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "selam"}], "stream": False},
        )
        self.assertEqual(st, 200)

        # Inspect /v1/harpq/logs
        st, _h, body = _http_req(f"{self.base}/v1/harpq/logs?limit=50")
        self.assertEqual(st, 200)
        logs_data = json.loads(body.decode("utf-8"))
        self.assertEqual(logs_data["stats"]["total_requests"], 3)
        self.assertEqual(logs_data["stats"]["unique_ips"], 3)
        ips = {r["ip"] for r in logs_data["logs"]}
        self.assertEqual(ips, {"203.0.113.42", "198.51.100.7", "192.0.2.99"})
        flavors = {r["api_flavor"] for r in logs_data["logs"]}
        self.assertEqual(flavors, {"openai", "anthropic", "ollama"})
        for r in logs_data["logs"]:
            self.assertEqual(r["gpu_id"], 2)
            self.assertEqual(r["status"], 200)
            self.assertEqual(r["prompt_tokens"], 18)
            self.assertEqual(r["completion_tokens"], 6)
            self.assertAlmostEqual(r["ple_odirect_mb"], 1.12, places=2)

        # Verify IP & API filtering
        st, _h, body = _http_req(f"{self.base}/v1/harpq/logs?ip=198.51.100.7&api=anthropic")
        self.assertEqual(st, 200)
        flt = json.loads(body.decode("utf-8"))
        self.assertEqual(len(flt["logs"]), 1)
        self.assertEqual(flt["logs"][0]["ip"], "198.51.100.7")

        # Inspect /v1/harpq/hierarchy (real optical compartments, GPU slots, live trace ops)
        st, _h, body = _http_req(f"{self.base}/v1/harpq/hierarchy")
        self.assertEqual(st, 200)
        hier = json.loads(body.decode("utf-8"))
        self.assertEqual(hier["active_model"], "qwen4-35b-a3b")
        self.assertEqual(len(hier["gpu_slots"]), 4)
        gpu2 = hier["gpu_slots"][2]
        self.assertEqual(gpu2["state"], "idle")
        self.assertEqual(gpu2["experts"], [5, 19, 64, 128, 160, 200, 224, 255])
        self.assertEqual(gpu2["kv_slabs"], 1)
        self.assertGreaterEqual(len(hier["recent_ops"]), 6)
        self.assertTrue(any(c["name"].startswith("Trunk 6-bit") for c in hier["compartments"]))

        # Verify SSE /v1/harpq/events?once=1 snapshot frame & proxy no-buffering header
        st, h, body = _http_req(f"{self.base}/v1/harpq/events?once=1")
        self.assertEqual(st, 200)
        self.assertIn("text/event-stream", h.get("Content-Type", ""))
        self.assertEqual(h.get("X-Accel-Buffering"), "no")
        txt = body.decode("utf-8")
        self.assertIn("event: snapshot\n", txt)
        data_line = next(ln for ln in txt.splitlines() if ln.startswith("data: "))
        snap = json.loads(data_line[6:])
        self.assertEqual(snap["logs_data"]["stats"]["total_requests"], 3)
        self.assertEqual(snap["hierarchy"]["active_model"], "qwen4-35b-a3b")

    def test_rate_limit_429_is_logged_and_sse_auth_works(self) -> None:
        # Spin up a strict auth + 1-per-client server to verify 429 audit logging & ?api_key= SSE auth
        slow_sess = _TracingFakeSession(self.pack_dir, delay_s=0.35)
        srv = create_server(
            "127.0.0.1",
            0,
            slow_sess,
            served_model_name="qwen4-35b-a3b",
            api_key="topsecret",
            scheduler_config=SchedulerConfig(max_concurrent=1, max_per_client=1, max_queue_size=4),
        )
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            # Unauthorized SSE fails with 401; ?api_key=topsecret succeeds with 200
            st_no, _, _ = _http_req(f"{base}/v1/harpq/events?once=1")
            self.assertEqual(st_no, 401)
            st_ok, _, _ = _http_req(f"{base}/v1/harpq/events?once=1&api_key=topsecret")
            self.assertEqual(st_ok, 200)

            # Fire two concurrent requests from same IP -> second hits 429 client_limit
            statuses: list[int] = []

            def _hit() -> None:
                code, _, _ = _http_req(
                    f"{base}/v1/completions",
                    method="POST",
                    headers={"Authorization": "Bearer topsecret", "X-Forwarded-For": "198.51.100.88"},
                    body={"model": "qwen4-35b-a3b", "prompt": "hi", "max_tokens": 8},
                )
                statuses.append(code)

            t1 = threading.Thread(target=_hit)
            t2 = threading.Thread(target=_hit)
            t1.start()
            time.sleep(0.05)
            t2.start()
            t1.join(timeout=5)
            t2.join(timeout=5)
            self.assertIn(200, statuses)
            self.assertIn(429, statuses)

            st, _, body = _http_req(f"{base}/v1/harpq/logs", headers={"Authorization": "Bearer topsecret"})
            self.assertEqual(st, 200)
            logs_data = json.loads(body.decode("utf-8"))
            self.assertEqual(logs_data["stats"]["total_429"], 1)
            self.assertEqual(logs_data["ip_summary"][0]["ip"], "198.51.100.88")
            self.assertEqual(logs_data["ip_summary"][0]["rate_limited"], 1)
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=3.0)

    def test_model_swap_emits_optical_cartridge_events(self) -> None:
        # Unload and reload via API and verify model_ejected + model_mounted in recent_ops
        def _loader(ent: ModelEntry) -> Any:
            return _TracingFakeSession(self.pack_dir, model_name=ent.model_id)

        self.server.model_manager._loader = _loader
        st_u, _, _ = _http_req(f"{self.base}/v1/harpq/models/unload", method="POST", body={"model": "qwen4-35b-a3b"})
        self.assertEqual(st_u, 200)
        st_l, _, _ = _http_req(f"{self.base}/v1/harpq/models/load", method="POST", body={"model": "qwen4-35b-a3b"})
        self.assertEqual(st_l, 200)

        st_h, _, body = _http_req(f"{self.base}/v1/harpq/hierarchy")
        self.assertEqual(st_h, 200)
        hier = json.loads(body.decode("utf-8"))
        kinds = [op["kind"] for op in hier["recent_ops"]]
        self.assertIn("model_ejected", kinds)
        self.assertIn("model_mount_start", kinds)
        self.assertIn("model_mounted", kinds)

    def test_native_engine_session_forwards_single_dict_trace_with_gpu_id(self) -> None:
        import io
        from dataclasses import replace
        from harpq.engine_session import NativeEngineSession

        fake_bin = self.pack_dir / "fake_bin"
        fake_bin.write_bytes(b"")
        plan_with_bin = replace(self.session.plan, binary_path=fake_bin)
        sess = NativeEngineSession(plan_with_bin, self.session.tokenizer)

        class _FakeProc:
            def __init__(self) -> None:
                self.stdin = io.StringIO()
                self.stdout = io.StringIO(
                    json.dumps(
                        {
                            "event": "trace",
                            "phase": "decode",
                            "pos": 42,
                            "max_seq": 524288,
                            "token_id": 777,
                            "experts": [3, 17, 45, 88, 120, 155, 201, 240],
                            "drafter": "dflash2",
                            "n_draft": 8,
                            "n_acc": 4,
                            "ple_odirect_mb": 2.5,
                            "kv_mb": 8.0,
                            "kv_slabs": 1,
                        }
                    )
                    + "\n"
                    + json.dumps({"event": "token", "token_id": 777, "step": 0})
                    + "\n"
                    + json.dumps(
                        {
                            "event": "done",
                            "finish_reason": "stop",
                            "prompt_tokens": 5,
                            "gen_tokens": 1,
                            "ttft_ms": 12.0,
                            "steady_tok_s": 250.0,
                            "ple_odirect_mb": 2.5,
                            "kv_committed_gb": 0.008,
                        }
                    )
                    + "\n"
                )
                self.stderr = io.StringIO("")

            def poll(self) -> None:
                return None

        sess._proc = _FakeProc()  # type: ignore[assignment]
        sess._ready_event = {"event": "ready"}
        received: list[dict[str, Any]] = []
        final = sess.generate(prompt_text="hello world", max_tokens=4, gpu_id_override=3, trace_callback=lambda ev: received.append(dict(ev)))
        self.assertEqual(final.gpu_id, 3)
        self.assertAlmostEqual(final.ple_odirect_mb, 2.5, places=2)
        decode_traces = [ev for ev in received if ev.get("phase") == "decode"]
        self.assertEqual(len(decode_traces), 1)
        self.assertEqual(decode_traces[0]["gpu_id"], 3)
        self.assertEqual(decode_traces[0]["experts"], [3, 17, 45, 88, 120, 155, 201, 240])

    def test_dense_muse_glimmer_telemetry_hierarchy_and_dashboard_ui(self) -> None:
        # 1. LiveTelemetryBus dense HQDN0001 trace ingestion (16 KiB aligned embd sectors, SWA/Global KV, CRC32C)
        bus = LiveTelemetryBus(max_logs=32, max_disc_ops=32)
        bus.ensure_gpu_slots([0, 1], model="muse-glimmer-1.5-30b", format_id="HQDN0001", mode="dense_p2_res52")
        op1 = bus.record_engine_trace(
            0,
            {
                "arch": "dense",
                "format": "HQDN0001",
                "phase": "prefill",
                "pos": 128,
                "max_seq": 262144,
                "token_id": 512,
                "emb_row_align": 16384,
                "emb_odirect_mb": 2.097,
                "emb_reads": 128,
                "ssd_mb": 0.0,
                "evictions": 0,
                "vram_hit_pct": 100.0,
                "crc_ok": 114,
                "kv_mb": 6.81,
                "kv_swa_mb": 5.11,
                "kv_global_mb": 1.70,
                "kv_slabs": 1,
                "swa_ring_pos": 128,
                "n_layers": 52,
                "resident_layers": 52,
                "streamed_layers": 0,
                "n_local_layers": 39,
                "n_global_layers": 13,
                "sliding_window": 2048,
                "prefix": 2,
                "arch_flags": 63,
                "drafter": "prefill",
                "n_draft": 0,
                "n_acc": 0,
            },
            req_id="req-dense-1",
            client_ip="192.168.1.104",
            model="muse-glimmer-1.5-30b",
            format_id="HQDN0001",
            mode="dense_p2_res52",
            live_tok_s=47.2,
        )
        self.assertEqual(op1["kind"], "dense_step")
        self.assertEqual(op1["arch"], "dense")
        self.assertEqual(op1["embd_sector_hex"], f"0x{512 * 16384:08x}")
        self.assertAlmostEqual(op1["emb_delta_kb"], 2097.0, places=0)
        self.assertEqual(op1["n_layers"], 52)
        self.assertEqual(op1["n_local_layers"], 39)
        self.assertEqual(op1["n_global_layers"], 13)
        self.assertEqual(op1["crc_ok"], 114)
        logs_snap = bus.list_logs(limit=10)
        self.assertAlmostEqual(logs_snap["stats"]["total_emb_odirect_mb"], 2.097, places=2)
        self.assertAlmostEqual(logs_snap["stats"]["total_nvme_odirect_mb"], 2.097, places=2)

        # 2. Server /v1/harpq/hierarchy returns rich HQDN0001 arch_profile + NVMe/VRAM compartments
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td) / "muse_pack"
            pdir.mkdir(parents=True)
            (pdir / "trunk_dense.bin").write_bytes(b"\x00" * 4096)
            (pdir / "token_embd_f16.bin").write_bytes(b"\x00" * 16384)
            (pdir / "layers_s0.bin").write_bytes(b"\x00" * 8192)
            (pdir / "layers_s1.bin").write_bytes(b"\x00" * 8192)

            dense_sess = _TracingFakeSession(pdir, model_name="muse-glimmer-1.5-30b")
            dense_sess.pack_info = ModelPackInfo(
                pack_dir=pdir,
                format="HQDN0001",
                model_name="muse-glimmer-1.5-30b",
                n_layers=52,
                hidden=6656,
                inter=19968,
                q_dim=4096,
                kv_dim=256,
                head_dim=128,
                n_heads=32,
                n_kv_heads=2,
                vocab=202048,
                n_experts=0,
                top_k=0,
                disk_bytes=17_319_000_000,
                trunk_bytes=1_032_757_248,
                emb_bytes=3_310_354_432,
                stage_files={"s0": 6_684_327_936, "s1": 6_291_144_704},
                available_stages=[0, 1],
                has_tokenizer=True,
                source_gguf=None,
                min_vram_gb=2.89,
                recommended_vram_gb=15.47,
                estimated_host_rss_gb=0.43,
                kv_bytes_per_token=1024,
                manifest={
                    "architecture": "muse_glimmer_text",
                    "n_layers": 52,
                    "n_local_layers": 39,
                    "n_global_layers": 13,
                    "sliding_window": 2048,
                    "global_layer_period": 4,
                    "global_layer_offset": 3,
                    "has_attn_gate": True,
                    "final_logit_softcapping": 20.0,
                    "emb_row_align": 16384,
                },
            )
            dense_sess.plan = ExecutionPlan(
                pack_info=dense_sess.pack_info,
                binary_path=None,
                binary_name="harpq_run_dense_stream",
                vram_budget_gb=22.0,
                max_seq=262144,
                engine_mode="dense_p2_res52",
                engine_args=["--prefix", "2", "--resident-layers", "52"],
                estimated_vram_gb=17.7,
                estimated_host_rss_gb=0.43,
                estimated_kv_gb=3.58,
                estimated_ssd_gb_per_tok=0.0,
                warnings=[],
                gpu_ids=(0, 1, 2, 3),
                multi_gpu_strategy="replica",
            )
            srv = create_server("127.0.0.1", 0, dense_sess, served_model_name="muse-glimmer-1.5-30b")
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                st, _h, body = _http_req(f"http://127.0.0.1:{port}/v1/harpq/hierarchy")
                self.assertEqual(st, 200)
                hier = json.loads(body.decode("utf-8"))
                self.assertEqual(hier["active_format"], "HQDN0001")
                ap = hier["arch_profile"]
                self.assertEqual(ap["kind"], "dense")
                self.assertEqual(ap["n_layers"], 52)
                self.assertEqual(ap["n_local_layers"], 39)
                self.assertEqual(ap["n_global_layers"], 13)
                self.assertEqual(ap["sliding_window"], 2048)
                self.assertEqual(ap["resident_layers"], 52)
                self.assertEqual(ap["emb_row_align"], 16384)
                self.assertTrue(ap["has_attn_gate"])
                self.assertTrue(any("token_embd_f16.bin" == d["name"] for d in hier["nvme_discs"]))
                self.assertTrue(any("layers_s0.bin" in d["name"] for d in hier["nvme_discs"]))

                st_ui, _h_ui, html_b = _http_req(f"http://127.0.0.1:{port}/ui")
                self.assertEqual(st_ui, 200)
                html_txt = html_b.decode("utf-8")
                self.assertIn("syncArchitectureMode", html_txt)
                self.assertIn("buildDenseLayerMatrix", html_txt)
                self.assertIn("renderDenseModuleTray", html_txt)
                self.assertIn("dense_step", html_txt)
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=3.0)


if __name__ == "__main__":
    unittest.main()
