"""Deterministic unit tests for `harpq ps` and `harpq list` (`harpq ls`) CLI commands."""

from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest import mock

from harpq import cli
from harpq.scheduler import SchedulerConfig
from harpq.server import create_server


@dataclass
class _FakePackInfo:
    pack_dir: Path = Path("/tmp/qwen4_pack")
    format: str = "HQQW4001"
    model_name: str = "Qwen4-35B-A3B"
    disk_bytes: int = 19_710_000_000
    n_layers: int = 40
    hidden: int = 2048
    inter: int = 512
    n_heads: int = 16
    n_kv_heads: int = 2
    vocab: int = 248320
    n_experts: int = 256
    top_k: int = 8
    manifest: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.manifest is None:
            self.manifest = {"architecture": "qwen4exp"}


@dataclass
class _FakePlan:
    pack_info: _FakePackInfo
    engine_mode: str = "resident_p2"
    vram_budget_gb: float = 21.5
    max_seq: int = 524288


class _FakeTokenizer:
    architecture = "qwen4exp"

    def format_chat_prompt(self, messages: list[dict[str, str]]) -> str:
        return str(messages)

    def detect_chat_style(self) -> str:
        return "chatml"


class _FakeMultiGpuSession:
    def __init__(self) -> None:
        self.plan = _FakePlan(pack_info=_FakePackInfo())
        self.tokenizer = _FakeTokenizer()

    def telemetry(self) -> dict[str, Any]:
        return {
            "ready": True,
            "model_name": "Qwen4-35B-A3B",
            "format": "HQQW4001",
            "engine_mode": "resident_p2",
            "vram_budget_gb": 21.5,
            "max_seq": 524288,
            "gpu_ids": [0, 1, 2, 3],
            "gpu_count": 4,
            "active_replicas": 4,
            "multi_gpu_strategy": "replica",
            "gpu_vram_used_gb": 81.39,
            "host_peak_rss_gb": 1.16,
            "combined_vram_plus_ram_gb": 82.55,
            "total_requests": 12,
            "total_prompt_tokens": 240,
            "total_completion_tokens": 1536,
            "last_request": {"steady_tok_s": 255.4, "ttft_ms": 115.0},
        }


def _write_minimal_qwen4_pack(pack_dir: Path, *, with_extras: bool = False) -> None:
    pack_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "HQQW4001",
        "model_name": "Qwen4 35B A3B GSQ-RCO",
        "architecture": "qwen4exp",
        "n_layers": 40,
        "n_full_layers": 10,
        "hidden": 2048,
        "inter": 512,
        "head_dim": 256,
        "n_heads": 16,
        "n_kv_heads": 2,
        "vocab": 248320,
        "n_experts": 256,
        "top_k": 8,
    }
    (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (pack_dir / "token_embd_f16.bin").write_bytes(b"\x00" * 4096)
    (pack_dir / "trunk_qwen4.bin").write_bytes(b"\x00" * 4096)
    (pack_dir / "rht_signs.bin").write_bytes(b"\x00" * 4096)
    (pack_dir / "experts_s0.bin").write_bytes(b"\x00" * 4096)
    (pack_dir / "tokenizer.hqtok.json").write_text("{}", encoding="utf-8")
    if with_extras:
        (pack_dir / "mtp_qwen4.bin").write_bytes(b"\x00" * 4096)
        (pack_dir.parent / "qwen4_ngram_q8.gguf").write_bytes(b"GGUF")
        df_dir = pack_dir.parent / "dflash2_qwen4"
        df_dir.mkdir(exist_ok=True)
        (df_dir / "config.json").write_text("{}", encoding="utf-8")


def _write_minimal_dense_pack(pack_dir: Path) -> None:
    pack_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "HQDN0001",
        "model_name": "Mistral-7B-Test",
        "architecture": "llama",
        "n_layers": 32,
        "hidden": 4096,
        "inter": 14336,
        "q_dim": 4096,
        "kv_dim": 1024,
        "head_dim": 128,
        "n_heads": 32,
        "n_kv_heads": 8,
        "vocab": 32000,
        "layer_s0_pkt_bytes": 4096,
        "layer_s1_pkt_bytes": 4096,
    }
    (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (pack_dir / "token_embd_f16.bin").write_bytes(b"\x00" * 4096)
    (pack_dir / "trunk_dense.bin").write_bytes(b"\x00" * 4096)
    (pack_dir / "rht_signs_max.bin").write_bytes(b"\x00" * 4096)
    (pack_dir / "layers_s0.bin").write_bytes(b"\x00" * 4096)


class CliPsAndListTests(unittest.TestCase):
    def test_list_and_ls_discover_packs_extras_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_minimal_qwen4_pack(root / "qwen4" / "qwen4_pack", with_extras=True)
            _write_minimal_dense_pack(root / "mistral_7b")
            # Non-HARP-Q manifest should be ignored cleanly
            other = root / "unrelated"
            other.mkdir()
            (other / "manifest.json").write_text('{"format":"OTHER"}', encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["list", str(root)])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("Qwen4 35B A3B GSQ-RCO", out)
            self.assertIn("HQQW4001", out)
            self.assertIn("MTP+PLE+DFlash2", out)
            self.assertIn("Mistral-7B-Test", out)
            self.assertIn("HQDN0001", out)

            # Alias `ls` + `--json` + `HARPQ_MODELS_DIR`
            jbuf = io.StringIO()
            with mock.patch.dict(os.environ, {"HARPQ_MODELS_DIR": str(root)}):
                with redirect_stdout(jbuf):
                    rc2 = cli.main(["ls", str(root), "--json"])
            self.assertEqual(rc2, 0)
            data = json.loads(jbuf.getvalue())
            self.assertEqual(data["count"], 2)
            names = [m["model_name"] for m in data["models"]]
            self.assertEqual(names, ["Mistral-7B-Test", "Qwen4 35B A3B GSQ-RCO"])

            # Empty directory prints clean message
            empty_dir = root / "empty"
            empty_dir.mkdir()
            ebuf = io.StringIO()
            with redirect_stdout(ebuf):
                rc3 = cli.main(["list", str(empty_dir)])
            self.assertEqual(rc3, 0)
            self.assertIn("No HARP-Q model packs found", ebuf.getvalue())

    def test_ps_probes_live_harpq_server_table_and_json(self) -> None:
        session = _FakeMultiGpuSession()
        httpd = create_server(
            "127.0.0.1",
            0,
            session,  # type: ignore[arg-type]
            served_model_name="qwen4-35b-a3b",
            api_key="tok-ps",
            scheduler_config=SchedulerConfig(
                max_concurrent=4,
                max_queue_size=32,
                queue_policy="sjf",
            ),
        )
        port = httpd.server_address[1]
        thr = threading.Thread(target=httpd.serve_forever, daemon=True)
        thr.start()
        try:
            url = f"http://127.0.0.1:{port}"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["ps", "--url", url, "--api-key", "tok-ps"])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("qwen4-35b-a3b", out)
            self.assertIn("HQQW4001", out)
            self.assertIn("replica [0, 1, 2, 3]", out)
            self.assertIn("81.39 GB", out)
            self.assertIn("0/4", out)
            self.assertIn("0/32", out)
            self.assertIn("sjf", out)
            self.assertIn("255.4 tok/s", out)

            jbuf = io.StringIO()
            with redirect_stdout(jbuf):
                rc2 = cli.main(["ps", "--url", url, "--api-key", "tok-ps", "--json"])
            self.assertEqual(rc2, 0)
            payload = json.loads(jbuf.getvalue())
            self.assertEqual(len(payload["servers"]), 1)
            srv = payload["servers"][0]
            self.assertEqual(srv["model"], "qwen4-35b-a3b")
            self.assertEqual(srv["gpu_ids"], [0, 1, 2, 3])
            self.assertEqual(srv["scheduler"]["max_concurrent"], 4)
            self.assertEqual(srv["total_requests"], 12)
        finally:
            httpd.shutdown()
            httpd.server_close()
            thr.join(timeout=2.0)

        # After shutdown -> graceful empty message
        nbuf = io.StringIO()
        with redirect_stdout(nbuf):
            rc3 = cli.main(["ps", "--url", f"http://127.0.0.1:{port}", "--timeout", "0.2"])
        self.assertEqual(rc3, 0)
        self.assertIn("No running HARP-Q server responding", nbuf.getvalue())


if __name__ == "__main__":
    unittest.main()
