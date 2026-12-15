"""Deterministic tests for Hugging Face Hub pull/push, resumable downloads, model cards, and libggml discovery."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from harpq import cli
from harpq.hub import (
    HubError,
    HubFileEntry,
    classify_hf_files,
    generate_model_card,
    pull_model_from_hub,
    push_pack_to_hub,
    select_gguf_group,
)
from harpq.model_runtime import find_libggml, inspect_model_pack
from harpq.packers.qwen4_moe import pack_qwen4_gguf
from tests.test_qwen4_small_pc import build_synthetic_qwen4_gguf


class _MockHubServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, repos: dict[str, Path]) -> None:
        self.repos = repos
        self.range_hits: list[tuple[str, int]] = []
        self.rescan_hits = 0
        super().__init__(("127.0.0.1", 0), _MockHubHandler)


class _MockHubHandler(BaseHTTPRequestHandler):
    server: _MockHubServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_POST(self) -> None:
        if self.path == "/v1/harpq/models/rescan":
            self.server.rescan_hits += 1
            body = json.dumps({"available_models": ["pulled-model"], "added": ["pulled-model"], "total": 1}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path.startswith("/api/models/") and "/tree/" in path:
            repo_id = path[len("/api/models/") :].split("/tree/", 1)[0]
            root = self.server.repos.get(repo_id)
            if root is None:
                self.send_response(404)
                self.end_headers()
                return
            items = []
            for fp in sorted(root.rglob("*")):
                if fp.is_file():
                    rel = str(fp.relative_to(root)).replace("\\", "/")
                    items.append({"type": "file", "path": rel, "size": fp.stat().st_size, "oid": "abc"})
            raw = json.dumps(items).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if "/resolve/" in path:
            repo_part, rest = path.lstrip("/").split("/resolve/", 1)
            _rev, rel_path = rest.split("/", 1)
            root = self.server.repos.get(repo_part)
            if root is None or not (root / rel_path).is_file():
                self.send_response(404)
                self.end_headers()
                return
            data = (root / rel_path).read_bytes()
            rng = self.headers.get("Range", "")
            if rng.startswith("bytes=") and rng.endswith("-"):
                start = int(rng[6:-1])
                self.server.range_hits.append((rel_path, start))
                slice_data = data[start:]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(data)-1}/{len(data)}")
                self.send_header("Content-Length", str(len(slice_data)))
                self.end_headers()
                self.wfile.write(slice_data)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_response(404)
        self.end_headers()


class HubPullPushAndDllTests(unittest.TestCase):
    def test_classify_repo_and_select_sharded_gguf_quant(self) -> None:
        harpq_insp = classify_hf_files(
            "org/Qwen4-HARPQ",
            [
                HubFileEntry("README.md", 1200),
                HubFileEntry("pack/manifest.json", 5000),
                HubFileEntry("pack/trunk_qwen4.bin", 2_000_000),
                HubFileEntry("pack/experts_s0.bin", 4_000_000),
            ],
        )
        self.assertEqual(harpq_insp.kind, "harpq_pack")
        self.assertEqual(harpq_insp.pack_subdir, "pack")

        gguf_insp = classify_hf_files(
            "org/Model-GGUF",
            [
                HubFileEntry("mmproj-BF16.gguf", 500_000),
                HubFileEntry("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", 21_000_000),
                HubFileEntry("model-Q4_K_M.gguf", 4_000_000),
                HubFileEntry("model-Q8_0-00001-of-00002.gguf", 4_500_000),
                HubFileEntry("model-Q8_0-00002-of-00002.gguf", 4_200_000),
            ],
        )
        self.assertEqual(gguf_insp.kind, "gguf")
        self.assertNotIn("mmproj-BF16", gguf_insp.gguf_groups)
        self.assertNotIn("ngram/Qwen4-35B-A3B-ngram-Q8_0", gguf_insp.gguf_groups)
        # Auto-select prefers Q8_0 over Q4_K_M and keeps both shards together!
        gk_auto, files_auto = select_gguf_group(gguf_insp)
        self.assertEqual(gk_auto, "model-Q8_0")
        self.assertEqual([f.path for f in files_auto], ["model-Q8_0-00001-of-00002.gguf", "model-Q8_0-00002-of-00002.gguf"])
        # Explicit --quant Q4_K_M selects Q4_K_M
        gk_q4, files_q4 = select_gguf_group(gguf_insp, quant="Q4_K_M")
        self.assertEqual(gk_q4, "model-Q4_K_M")
        self.assertEqual([f.path for f in files_q4], ["model-Q4_K_M.gguf"])

    def test_pull_native_harpq_with_resume_gguf_autopack_and_push_verify(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gguf_repo = root / "repo_gguf"
            gguf_repo.mkdir()
            src_gguf = build_synthetic_qwen4_gguf(gguf_repo / "Qwen4-Synth-Q8_0.gguf", with_mtp=True)

            pack_repo = root / "repo_harpq"
            pack_qwen4_gguf(gguf_path=src_gguf, out_dir=pack_repo, ple_mode="copy", stages=2, use_cuda=False)

            hub_srv = _MockHubServer({"harpq/Qwen4-Synth-HARPQ": pack_repo, "someone/Qwen4-Synth-GGUF": gguf_repo})
            hub_url = f"http://127.0.0.1:{hub_srv.server_address[1]}"
            thr = threading.Thread(target=hub_srv.serve_forever, daemon=True)
            thr.start()
            try:
                # 1. Native HARP-Q pack pull WITH HTTP Range resume on trunk_qwen4.bin + rescan ping!
                dest_native = root / "models" / "pulled_native"
                dest_native.mkdir(parents=True)
                trunk_raw = (pack_repo / "trunk_qwen4.bin").read_bytes()
                (dest_native / "trunk_qwen4.bin.part").write_bytes(trunk_raw[:4096])

                rep1 = pull_model_from_hub(
                    "harpq/Qwen4-Synth-HARPQ",
                    output_dir=dest_native,
                    endpoint=hub_url,
                    notify_server=True,
                    server_url=hub_url,
                )
                self.assertEqual(rep1["mode"], "native_harpq_pack")
                self.assertTrue(rep1["verified"])
                self.assertEqual(rep1["format"], "HQQW4001")
                self.assertIn(("trunk_qwen4.bin", 4096), hub_srv.range_hits)
                self.assertEqual(hub_srv.rescan_hits, 1)
                self.assertEqual((dest_native / "trunk_qwen4.bin").read_bytes(), trunk_raw)

                # 2. GGUF auto-download -> auto-pack -> cleanup temporary GGUF!
                dest_gguf = root / "models" / "pulled_from_gguf"

                def _auto_pack_cb(local_gguf: Path, out_dir: Path) -> int:
                    pack_qwen4_gguf(gguf_path=local_gguf, out_dir=out_dir, ple_mode="copy", stages=2, use_cuda=False)
                    return 0

                rep2 = pull_model_from_hub(
                    "someone/Qwen4-Synth-GGUF",
                    output_dir=dest_gguf,
                    endpoint=hub_url,
                    keep_gguf=False,
                    notify_server=True,
                    server_url=hub_url,
                    pack_callback=_auto_pack_cb,
                )
                self.assertEqual(rep2["mode"], "gguf_auto_pack")
                self.assertTrue(rep2["verified"])
                self.assertFalse((dest_gguf / ".gguf_download").exists())
                self.assertEqual(hub_srv.rescan_hits, 2)

                # 3. Push dry-run: CRC32C verification + YAML model card generation
                push_rep = push_pack_to_hub(
                    dest_native,
                    "myorg/Qwen4-Synth-HARPQ",
                    base_model="Qwen/Qwen4-35B-A3B",
                    license_name="apache-2.0",
                    dry_run=True,
                )
                self.assertEqual(push_rep["action"], "push_plan")
                self.assertTrue(push_rep["verification"]["verified"])
                readme = push_rep["readme_preview"]
                self.assertIn("library_name: harpq", readme)
                self.assertIn("license: apache-2.0", readme)
                self.assertIn("base_model: Qwen/Qwen4-35B-A3B", readme)
                self.assertIn("harpq pull myorg/Qwen4-Synth-HARPQ", readme)

                # 4. Tamper guard: corrupted pack MUST be rejected before upload!
                s1_p = dest_native / "experts_s1.bin"
                raw_s1 = bytearray(s1_p.read_bytes())
                raw_s1[128] ^= 0xFF
                s1_p.write_bytes(raw_s1)
                with self.assertRaises(HubError):
                    push_pack_to_hub(dest_native, "myorg/Qwen4-Synth-HARPQ", deep_verify=True, dry_run=True)

                # 5. Direct model card check
                info = inspect_model_pack(dest_gguf)
                card = generate_model_card(info, "myorg/Test-HARPQ")
                self.assertIn("HQQW4001", card)
            finally:
                hub_srv.shutdown()
                hub_srv.server_close()
                thr.join(timeout=2.0)

    def test_find_libggml_env_and_cli_pull_push_args(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_dll = Path(td) / "ggml-base.dll"
            fake_dll.write_bytes(b"MZ")
            prev = os.environ.get("HARPQ_LIBGGML")
            os.environ["HARPQ_LIBGGML"] = str(fake_dll)
            try:
                found = find_libggml()
                self.assertEqual(found, fake_dll)
            finally:
                if prev is None:
                    os.environ.pop("HARPQ_LIBGGML", None)
                else:
                    os.environ["HARPQ_LIBGGML"] = prev

        parser = cli.build_parser()
        a_pull = parser.parse_args(
            ["pull", "org/Model-GGUF", "--quant", "Q8_0", "--models-dir", "/tmp/m", "--keep-gguf", "--dry-run", "--json"]
        )
        self.assertEqual(a_pull.repo_id, "org/Model-GGUF")
        self.assertEqual(a_pull.quant, "Q8_0")
        self.assertTrue(a_pull.keep_gguf)
        self.assertTrue(a_pull.dry_run)

        a_push = parser.parse_args(
            ["push", "/tmp/pack", "org/Model-HARPQ", "--private", "--base-model", "Qwen/Qwen3", "--license", "apache-2.0", "--dry-run"]
        )
        self.assertEqual(a_push.pack_dir, "/tmp/pack")
        self.assertEqual(a_push.repo_id, "org/Model-HARPQ")
        self.assertTrue(a_push.private)
        self.assertEqual(a_push.license, "apache-2.0")


if __name__ == "__main__":
    unittest.main()
