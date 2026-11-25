from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from harpq.cli import main
from harpq.types import HardwareProfile


class CliTests(unittest.TestCase):
    def test_doctor_json(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = main(["doctor", "--json"])
        report = json.loads(output.getvalue())
        self.assertEqual(result, 0)
        self.assertTrue(report["reference_tests_supported"])
        self.assertFalse(report["nvidia_performance_tests_supported"])
        self.assertIn(report["native_gpu_bench_status"], {"non-linux","no-cuda-device","build-not-inspected"})
        self.assertFalse(report["benchmarks_executed"])

    def test_linux_gpu_visibility_is_independent_of_benchmark_build(self):
        profile=HardwareProfile("Linux 6.8","x86_64","3.12",16,True,True,False)
        def doctor(*args):
            out=io.StringIO()
            with patch("harpq.cli.basic_profile",return_value=profile),contextlib.redirect_stdout(out):
                self.assertEqual(main(["doctor","--json",*args]),0)
            r=json.loads(out.getvalue())
            self.assertTrue(r["cuda_driver_device_available"])
            self.assertFalse(r["benchmarks_executed"])
            return r["native_gpu_bench_status"],r["nvidia_performance_tests_supported"]
        self.assertEqual(doctor(),("build-not-inspected",False))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            args=["--native-build",d]
            self.assertEqual(doctor(*args),("build-not-ready",False))
            cache=root/"CMakeCache.txt"
            cache.write_text("HARPQ_ENABLE_CUDA:STRING=AUTO\nCMAKE_BUILD_TYPE:STRING=Release\n")
            bindir=root/"native/cuda";bindir.mkdir(parents=True)
            for name in ("harpq_gemv_benchmark","harpq_h2d_benchmark"):
                f=bindir/name;f.touch();f.chmod(0o700)
            self.assertEqual(doctor(*args),("build-not-ready",False))
            cache.write_text("HARPQ_ENABLE_CUDA:STRING=ON\nCMAKE_BUILD_TYPE:STRING=Release\n")
            self.assertEqual(doctor(*args),("ready-to-run",True))
            f.chmod(0o600)
            self.assertEqual(doctor(*args),("build-not-ready",False))

    def test_demo_writes_functional_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = main(["demo", "--output", directory, "--seed", "11"])
            summary = json.loads(
                (Path(directory) / "demo-summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(result, 0)
            self.assertTrue(summary["all_prefixes_finite"])
            self.assertEqual(summary["stage_bits"], [2, 2, 2, 2])
            self.assertIn("not an NVIDIA performance result", summary["purpose"])

    def test_quantize_and_inspect_npy_matrix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(41)
            weights_path = root / "weights.npy"
            activations_path = root / "activations.npy"
            np.save(weights_path, rng.standard_normal((9, 7), dtype=np.float32))
            np.save(activations_path, rng.standard_normal((12, 7), dtype=np.float32))
            container = root / "linear.harpq"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = main(
                    [
                        "quantize",
                        "--weights",
                        str(weights_path),
                        "--activations",
                        str(activations_path),
                        "--output",
                        str(container),
                        "--tile-rows",
                        "8",
                        "--tile-columns",
                        "8",
                        "--group-size",
                        "4",
                    ]
                )
            report = json.loads(output.getvalue())
            self.assertEqual(result, 0)
            self.assertEqual(report["manifest"]["packet_count"], 4)

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = main(["inspect", str(container), "--verify-payloads"])
            inspection = json.loads(output.getvalue())
            self.assertEqual(result, 0)
            self.assertEqual(inspection["payload_crc32c"], "verified")

            trace = root / "trace.json"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = main(
                    [
                        "simulate",
                        str(container),
                        "--capacity-bytes",
                        "100000",
                        "--tokens",
                        "2",
                        "--output",
                        str(trace),
                    ]
                )
            self.assertEqual(result, 0)
            self.assertTrue(trace.exists())

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = main(["replay", str(trace)])
            replay = json.loads(output.getvalue())
            self.assertEqual(result, 0)
            self.assertTrue(replay["verified"])
            self.assertEqual(replay["events"], 2)


if __name__ == "__main__":
    unittest.main()
