"""Deterministic Mac/Linux tests for HARP-Q automatic multi-GPU discovery, planning, and parallel replica serving."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from harpq.engine_session import MultiGpuReplicaSession
from harpq.gguf_tokenizer import GgufTokenizer
from harpq.model_runtime import (
    GpuDevice,
    HostResources,
    PreflightError,
    parse_gpu_spec,
    plan_execution,
)
from harpq.server import create_server


def _write_fake_pack(
    pack_dir: Path,
    *,
    fmt: str,
    model_name: str,
    n_layers: int,
    hidden: int,
    inter: int,
    vocab: int = 32000,
    n_heads: int = 32,
    n_kv_heads: int = 8,
    n_experts: int = 0,
    top_k: int = 0,
    trunk_bytes: int = 1_000_000_000,
    s0_bytes: int = 0,
    s1_bytes: int = 0,
    extra_manifest: dict | None = None,
) -> None:
    pack_dir.mkdir(parents=True, exist_ok=True)
    # Create tiny sparse placeholder files whose sizes are read from manifest / stat
    head_dim = hidden // n_heads
    manifest: dict = {
        "format": fmt,
        "model_name": model_name,
        "n_layers": n_layers,
        "hidden": hidden,
        "inter": inter,
        "vocab": vocab,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "q_dim": n_heads * head_dim,
        "kv_dim": n_kv_heads * head_dim,
        "n_experts": n_experts,
        "top_k": top_k,
        "trunk_bytes": trunk_bytes,
    }
    if extra_manifest:
        manifest.update(extra_manifest)
    (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def _make_sparse(name: str, sz: int) -> None:
        if sz <= 0:
            return
        with (pack_dir / name).open("wb") as fp:
            fp.truncate(sz)

    _make_sparse("token_embd_f16.bin", 4096)
    _make_sparse("rht_signs_max.bin", 4096)
    _make_sparse("rht_signs.bin", 4096)
    if fmt == "HQDN0001":
        _make_sparse("trunk_dense.bin", trunk_bytes)
        _make_sparse("layers_s0.bin", s0_bytes)
        _make_sparse("layers_s1.bin", s1_bytes)
    elif fmt == "HQGLM001":
        _make_sparse("trunk_glm5.bin", trunk_bytes)
        _make_sparse("experts_s0.bin", s0_bytes)
        _make_sparse("experts_s1.bin", s1_bytes)
    elif fmt == "HQQW4001":
        _make_sparse("trunk_qwen4.bin", trunk_bytes)
        _make_sparse("experts_s0.bin", s0_bytes)
        _make_sparse("experts_s1.bin", s1_bytes)


class MultiGpuTests(unittest.TestCase):
    def _four_4090_host(self) -> HostResources:
        # Mirrors the real 4x RTX 4090 workstation: GPU 1 has 0.9 GB occupied by another service; 0, 2, 3 are idle.
        gpus = (
            GpuDevice(index=0, name="NVIDIA GeForce RTX 4090", total_vram_gb=24.0, free_vram_gb=23.95, utilization_pct=0.0),
            GpuDevice(index=1, name="NVIDIA GeForce RTX 4090", total_vram_gb=24.0, free_vram_gb=23.05, utilization_pct=1.0),
            GpuDevice(index=2, name="NVIDIA GeForce RTX 4090", total_vram_gb=24.0, free_vram_gb=23.95, utilization_pct=0.0),
            GpuDevice(index=3, name="NVIDIA GeForce RTX 4090", total_vram_gb=24.0, free_vram_gb=23.90, utilization_pct=0.0),
        )
        return HostResources(
            platform_name="Linux",
            machine="x86_64",
            total_ram_gb=96.0,
            available_ram_gb=88.0,
            free_disk_gb=500.0,
            cuda_available=True,
            io_uring_available=True,
            gpu_name=gpus[0].name,
            gpu_total_vram_gb=gpus[0].total_vram_gb,
            gpu_free_vram_gb=gpus[0].free_vram_gb,
            gpus=gpus,
        )

    def test_gpu_discovery_and_spec_parsing(self) -> None:
        host = self._four_4090_host()
        self.assertEqual(host.gpu_count, 4)
        self.assertAlmostEqual(host.total_vram_gb, 96.0, places=2)
        chosen_auto, exp = parse_gpu_spec("auto", host.effective_gpus)
        self.assertFalse(exp)
        self.assertEqual([g.index for g in chosen_auto], [0, 1, 2, 3])
        chosen_exp, exp2 = parse_gpu_spec("2,0,2", host.effective_gpus)
        self.assertTrue(exp2)
        self.assertEqual([g.index for g in chosen_exp], [2, 0])
        with self.assertRaises(PreflightError):
            parse_gpu_spec("0,9", host.effective_gpus)
        with self.assertRaises(PreflightError):
            parse_gpu_spec("bad", host.effective_gpus)

    def test_auto_pipeline_on_dense_70b_and_glm5_744b(self) -> None:
        host = self._four_4090_host()
        with tempfile.TemporaryDirectory() as td:
            # 1. Dense 70.6B (35.3 GB across 80 layers): exceeds 1x 24 GB -> auto selects 2-GPU pipeline!
            p70 = Path(td) / "dense70"
            layer_s0 = 221_000_000
            layer_s1 = 220_000_000
            _write_fake_pack(
                p70,
                fmt="HQDN0001",
                model_name="DeepSeek-R1-Distill-Llama-70B",
                n_layers=80,
                hidden=8192,
                inter=28672,
                vocab=128256,
                n_heads=64,
                n_kv_heads=8,
                trunk_bytes=600_000_000,
                s0_bytes=80 * layer_s0,
                s1_bytes=80 * layer_s1,
                extra_manifest={"layer_s0_pkt_bytes": layer_s0, "layer_s1_pkt_bytes": layer_s1},
            )
            plan70 = plan_execution(p70, host=host, max_seq=2048, require_binary=False)
            self.assertEqual(plan70.multi_gpu_strategy, "pipeline")
            self.assertEqual(len(plan70.gpu_ids), 2)
            # Skips busy GPU 1 and uses idle GPUs 0 and 2!
            self.assertEqual(plan70.gpu_ids, (0, 2))
            self.assertEqual(plan70.env_overrides.get("CUDA_VISIBLE_DEVICES"), "0,2")
            self.assertIn("--peer-gpus", plan70.engine_args)
            self.assertIn("1", plan70.engine_args)
            # Fits ALL 80/80 layers resident across 2x RTX 4090 -> 0.00 GB/tok SSD!
            self.assertIn("--resident-layers", plan70.engine_args)
            res_idx = plan70.engine_args.index("--resident-layers") + 1
            self.assertEqual(int(plan70.engine_args[res_idx]), 80)
            self.assertAlmostEqual(plan70.estimated_ssd_gb_per_tok, 0.0, places=3)

            # 2. 744B GLM-5.3 with explicit --gpus all -> 4-GPU pipeline across 0,1,2,3!
            p744 = Path(td) / "glm744"
            _write_fake_pack(
                p744,
                fmt="HQGLM001",
                model_name="GLM-5.3-744B",
                n_layers=78,
                hidden=6144,
                inter=2048,
                vocab=154880,
                n_heads=64,
                n_kv_heads=1,
                n_experts=256,
                top_k=8,
                trunk_bytes=8_200_000_000,
                s0_bytes=190_000_000_000,
                s1_bytes=190_000_000_000,
                extra_manifest={
                    "exp_s0_pkt_bytes": 9_500_000,
                    "exp_s1_pkt_bytes": 9_500_000,
                    "qk_nope_dim": 192,
                    "qk_rope_dim": 64,
                    "kv_lora_rank": 512,
                },
            )
            plan744 = plan_execution(p744, host=host, gpus="all", max_seq=2048, require_binary=False)
            self.assertEqual(plan744.multi_gpu_strategy, "pipeline")
            self.assertEqual(plan744.gpu_ids, (0, 1, 2, 3))
            self.assertEqual(plan744.env_overrides.get("CUDA_VISIBLE_DEVICES"), "0,1,2,3")
            self.assertIn("1,2,3", plan744.engine_args)
            self.assertEqual(plan744.engine_mode, "paged_prog_p1_p2")

            # Regression test: 744B HQGLM001 at 32K ctx on 4x 24 GB RTX 4090 must subtract per-GPU
            # trunk + KV + lm_head/dense + CUDA/WDDM overhead from --vram-expert-mb and --peer-vram-mb
            # so peer GPUs never OOM!
            plan744_32k = plan_execution(
                p744,
                host=host,
                vram_budget="21.5G",
                gpus="0,1,2,3",
                max_seq=32768,
                require_binary=False,
            )
            p_idx = plan744_32k.engine_args.index("--peer-vram-mb") + 1
            e_idx = plan744_32k.engine_args.index("--vram-expert-mb") + 1
            peer_mb = int(plan744_32k.engine_args[p_idx])
            exp0_mb = int(plan744_32k.engine_args[e_idx])
            self.assertLess(peer_mb, 18000)
            self.assertGreater(peer_mb, 12000)
            self.assertLess(exp0_mb, peer_mb)
            self.assertGreater(exp0_mb, 10000)

    def test_auto_replica_serving_and_qwen4_1m_q8_pipeline(self) -> None:
        host = self._four_4090_host()
        with tempfile.TemporaryDirectory() as td:
            pq = Path(td) / "qwen4"
            _write_fake_pack(
                pq,
                fmt="HQQW4001",
                model_name="Qwen4-35B-A3B",
                n_layers=40,
                hidden=2048,
                inter=512,
                vocab=248320,
                n_heads=16,
                n_kv_heads=2,
                n_experts=256,
                top_k=8,
                trunk_bytes=2_300_000_000,
                s0_bytes=8_400_000_000,
                s1_bytes=8_400_000_000,
                extra_manifest={
                    "n_qsa_layers": 10,
                    "qsa_head_dim": 512,
                    "exp_s0_pkt_bytes": 823_296,
                    "exp_s1_pkt_bytes": 823_296,
                },
            )
            # Serving mode on 4x RTX 4090: fits 1 GPU -> auto selects 3 idle GPUs (0, 2, 3) as parallel replicas!
            plan_srv = plan_execution(
                pq,
                host=host,
                max_seq=524288,
                kv_quant="rht2",
                kv_grow=True,
                for_serving=True,
                require_binary=False,
            )
            self.assertEqual(plan_srv.multi_gpu_strategy, "replica")
            self.assertEqual(plan_srv.replica_gpu_ids, (0, 2, 3))
            self.assertEqual(plan_srv.engine_mode, "resident_p2")

            # Single-stream CLI run on 1M q8_0 (~11 GB KV + 19 GB weights = 30 GB > 24 GB):
            # Auto selects 2-GPU Peer L2 expert pipeline!
            plan_1m_q8 = plan_execution(
                pq,
                host=host,
                max_seq=1048576,
                kv_quant="q8_0",
                kv_grow=False,
                for_serving=False,
                require_binary=False,
            )
            self.assertEqual(plan_1m_q8.multi_gpu_strategy, "pipeline")
            self.assertEqual(plan_1m_q8.gpu_ids, (0, 2))
            self.assertEqual(plan_1m_q8.engine_mode, "paged_p2")
            self.assertIn("--peer-gpus", plan_1m_q8.engine_args)

            # Safety guard: when GPUs 1, 2, 3 are partially occupied by another workload (Ollama),
            # --vram 23.5G + --gpus auto MUST NOT overbook busy GPUs — selects ONLY clean GPU 0!
            busy_host = HostResources(
                platform_name="Linux",
                machine="x86_64",
                total_ram_gb=96.0,
                available_ram_gb=88.0,
                free_disk_gb=500.0,
                cuda_available=True,
                io_uring_available=True,
                gpu_name="NVIDIA GeForce RTX 4090",
                gpu_total_vram_gb=24.0,
                gpu_free_vram_gb=23.9,
                gpus=(
                    GpuDevice(0, "NVIDIA GeForce RTX 4090", 24.0, 23.9, 0.0),
                    GpuDevice(1, "NVIDIA GeForce RTX 4090", 24.0, 0.2, 0.0),
                    GpuDevice(2, "NVIDIA GeForce RTX 4090", 24.0, 8.7, 0.0),
                    GpuDevice(3, "NVIDIA GeForce RTX 4090", 24.0, 15.6, 0.0),
                ),
            )
            plan_safe = plan_execution(
                pq,
                host=busy_host,
                vram_budget="23.5G",
                mode="resident_p2",
                max_seq=524288,
                kv_quant="rht2",
                kv_grow=True,
                for_serving=True,
                require_binary=False,
            )
            self.assertEqual(plan_safe.multi_gpu_strategy, "single")
            self.assertEqual(plan_safe.gpu_ids, (0,))

    def test_multi_gpu_replica_session_parallel_dispatch_and_server_telemetry(self) -> None:
        host = self._four_4090_host()
        with tempfile.TemporaryDirectory() as td:
            pq = Path(td) / "qwen4"
            _write_fake_pack(
                pq,
                fmt="HQQW4001",
                model_name="Qwen4-Replica-Test",
                n_layers=40,
                hidden=2048,
                inter=512,
                vocab=16,
                n_heads=16,
                n_kv_heads=2,
                n_experts=256,
                top_k=8,
                trunk_bytes=2_300_000_000,
                s0_bytes=8_400_000_000,
                s1_bytes=8_400_000_000,
                extra_manifest={
                    "n_qsa_layers": 10,
                    "qsa_head_dim": 512,
                    "exp_s0_pkt_bytes": 823_296,
                    "exp_s1_pkt_bytes": 823_296,
                },
            )
            fake_bin = Path(td) / "harpq_run_qwen4"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            plan = plan_execution(
                pq,
                host=host,
                max_seq=4096,
                for_serving=True,
                max_gpus=2,
                native_build=td,
                require_binary=True,
            )
            self.assertEqual(plan.multi_gpu_strategy, "replica")
            self.assertEqual(plan.replica_gpu_ids, (0, 2))

            tok = GgufTokenizer(
                model_type="gpt2",
                model_name="qwen4-test",
                tokens=["<|endoftext|>", "G0", "G2"],
                token_types=[3, 1, 1],
                merges=[],
                scores=None,
                bos_token_id=0,
                eos_token_id=0,
                add_bos_token=False,
            )
            pool_sess = MultiGpuReplicaSession(plan, tok)

            # Inject deterministic fake native processes per replica GPU (verifying true concurrent dispatch!)
            active_now = 0
            peak_concurrent = 0
            conc_lock = threading.Lock()

            class _SlowFakeProc:
                def __init__(self, out_tid: int) -> None:
                    self._out_tid = out_tid
                    self._buf = io.StringIO()
                    self.stdout = self._buf
                    self.stderr = io.StringIO()
                    self.stdin = self

                def poll(self) -> None:
                    return None

                def write(self, line: str) -> int:
                    nonlocal active_now, peak_concurrent
                    if line.startswith("REQ "):
                        req_id = line.split()[1]
                        with conc_lock:
                            active_now += 1
                            peak_concurrent = max(peak_concurrent, active_now)
                        time.sleep(0.08)
                        with conc_lock:
                            active_now -= 1
                        pos = self._buf.tell()
                        self._buf.seek(0, io.SEEK_END)
                        self._buf.write(
                            json.dumps({"event": "token", "id": req_id, "token_id": self._out_tid, "step": 0}) + "\n"
                        )
                        self._buf.write(
                            json.dumps({
                                "event": "done",
                                "id": req_id,
                                "prompt_tokens": 1,
                                "gen_tokens": 1,
                                "finish_reason": "stop",
                                "gpu_vram_used_gb": 20.0,
                                "host_peak_rss_gb": 0.30,
                            }) + "\n"
                        )
                        self._buf.seek(pos)
                    return len(line)

                def flush(self) -> None:
                    pass

                def wait(self, timeout: float | None = None) -> int:
                    return 0

                def close(self) -> None:
                    pass

            for (gid, worker), out_tid in zip(pool_sess._workers, (1, 2)):
                self.assertEqual(worker.plan.env_overrides.get("CUDA_VISIBLE_DEVICES"), str(gid))
                worker._proc = _SlowFakeProc(out_tid)  # type: ignore[assignment]
                worker._ready_event = {"event": "ready", "gpu_vram_used_gb": 20.0, "host_peak_rss_gb": 0.30}
                worker._started_at = time.time()
                pool_sess._pool.put((gid, worker))
            pool_sess._started = True
            pool_sess._started_at = time.time()

            # Fire 2 concurrent requests -> MUST execute in parallel across both replicas (peak_concurrent == 2)!
            results: list[str] = []

            def _run_req() -> None:
                res = pool_sess.generate(prompt_ids=[1], max_tokens=4)
                results.append(res.text)

            t1 = threading.Thread(target=_run_req)
            t2 = threading.Thread(target=_run_req)
            t1.start()
            t2.start()
            t1.join()
            t2.join()

            self.assertEqual(peak_concurrent, 2)
            self.assertEqual(sorted(results), ["G0", "G2"])

            tel = pool_sess.telemetry()
            self.assertEqual(tel["multi_gpu_strategy"], "replica")
            self.assertEqual(tel["gpu_count"], 2)
            self.assertEqual(tel["gpu_ids"], [0, 2])
            self.assertEqual(tel["total_requests"], 2)
            self.assertAlmostEqual(tel["gpu_vram_used_gb"], 40.0, places=2)

            # Verify HarpqHttpServer initializes cleanly with MultiGpuReplicaSession
            srv = create_server("127.0.0.1", 0, pool_sess, served_model_name="qwen4-multi")
            try:
                model_obj = srv.openai_model_object()
                self.assertEqual(model_obj["harpq"]["gpu_count"], 2)
                self.assertEqual(model_obj["harpq"]["multi_gpu_strategy"], "replica")
                self.assertEqual(model_obj["harpq"]["gpu_ids"], [0, 2])
            finally:
                srv.server_close()
                for _, w in pool_sess._workers:
                    w._proc = None


if __name__ == "__main__":
    unittest.main()
