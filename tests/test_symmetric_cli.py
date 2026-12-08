"""Unit tests for harpq sym-pack, sym-inspect, and sym-verify CLI workflow."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from harpq.cli import main


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = main(argv)
    return rc, out.getvalue(), err.getvalue()


class SymmetricCliTests(unittest.TestCase):
    def test_pack_inspect_verify_and_resilient_fault_workflow(self) -> None:
        rng = np.random.default_rng(48)
        w = rng.normal(0.0, 0.05, size=(130, 256)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            npy_path = tmp_path / "w.npy"
            pack_dir = tmp_path / "hqsp_pack"
            np.save(npy_path, w, allow_pickle=False)

            # 1. Pack
            rc, out, err = _run_cli(
                [
                    "sym-pack",
                    "--weights",
                    str(npy_path),
                    "--matrix-id",
                    "layer0.q_proj",
                    "--output",
                    str(pack_dir),
                ]
            )
            self.assertEqual(rc, 0, err)
            packed = json.loads(out)
            self.assertEqual(packed["format"], "HQSP0001")
            self.assertEqual(packed["shape"], [130, 256])

            # 2. Inspect
            rc, out, err = _run_cli(["sym-inspect", str(pack_dir)])
            self.assertEqual(rc, 0, err)
            info = json.loads(out)
            self.assertEqual(info["matrix_count"], 1)
            self.assertEqual(info["missing_stage_files"], [])

            # 3. Strict verify passes
            rc, out, err = _run_cli(["sym-verify", str(pack_dir), "--prefix", "4"])
            self.assertEqual(rc, 0, err)
            ver = json.loads(out)
            self.assertTrue(ver["verified"])
            self.assertEqual(ver["matrices"][0]["achieved_prefix"], 4)

            # 4. Corrupt refine-2.pack -> strict fails (rc=1), resilient falls back cleanly to p2!
            r2 = pack_dir / "refine-2.pack"
            raw = bytearray(r2.read_bytes())
            raw[100] ^= 0x01
            r2.write_bytes(bytes(raw))

            rc_strict, _, err_strict = _run_cli(["sym-verify", str(pack_dir), "--prefix", "4"])
            self.assertEqual(rc_strict, 1)
            self.assertIn("CRC32C", err_strict)

            rc_res, out_res, err_res = _run_cli(
                ["sym-verify", str(pack_dir), "--prefix", "4", "--resilient"]
            )
            self.assertEqual(rc_res, 0, err_res)
            ver_res = json.loads(out_res)
            self.assertTrue(ver_res["verified"])
            self.assertEqual(ver_res["matrices"][0]["achieved_prefix"], 2)


if __name__ == "__main__":
    unittest.main()
