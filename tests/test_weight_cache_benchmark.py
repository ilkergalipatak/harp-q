from __future__ import annotations

import copy
import runpy
import tempfile
import unittest
from pathlib import Path

from harpq.chunk_container import ChunkedContainerReader


class WeightCacheBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/benchmark_weight_cache.py"))

    def test_plan_pairs_modes_rotates_order_and_bounds_work(self):
        plan = self.m["trial_plan"](False)
        self.assertEqual(len(plan), 1260)
        self.assertEqual(len(set(plan)), 1260)
        self.assertEqual({p[1] for p in plan}, {1, 2, 3, 4})
        self.assertEqual({p[2] for p in plan}, {"repeat", "alternate", "cleared"})
        self.assertNotEqual([p[3] for p in plan[:7]], [p[3] for p in plan[252:259]])
        for gpu, ram in self.m["MODES"].values():
            self.assertTrue(0 <= gpu <= 64 * 1024**2 and 0 <= ram <= 64 * 1024**2)
            self.assertEqual(gpu % self.m["CAP"], 0)
            self.assertEqual(ram % self.m["CAP"], 0)

    def test_real_fixture_oracle_separates_sources_and_clear(self):
        with tempfile.TemporaryDirectory() as root:
            item = self.m["prepare_fixture"](Path(root) / "fixture", (129, 7))
            self.assertEqual(set(item["outputs"]), {"A", "B"})
            with ChunkedContainerReader(item["path"]) as reader:
                sequence = self.m["expected_sequence"]
                gpu = sequence(reader, "gpu32", 4, "repeat", 5)
                ram = sequence(reader, "ram32", 4, "repeat", 5)
                zero = sequence(reader, "zero", 4, "repeat", 5)
                self.assertGreater(gpu[0]["counts"]["physical"], 0)
                for row in gpu[1:]:
                    self.assertEqual(row["counts"]["physical"], 0)
                    self.assertEqual(row["counts"]["h2d"], 0)
                self.assertEqual(ram[1]["counts"]["physical"], 0)
                self.assertEqual(ram[1]["counts"]["ram_copy"], zero[1]["counts"]["h2d"])
                cleared = sequence(reader, "gpu32", 4, "cleared", 5)
                self.assertEqual([r["counts"] for r in cleared], [r["counts"] for r in zero])
                alternate = sequence(reader, "gpu32", 4, "alternate", 5)
                self.assertEqual([r["matrix"] for r in alternate], ["A", "B", "A", "B", "A"])
                self.assertEqual(alternate[2]["counts"]["physical"], 0)
                pressure = sequence(reader, "gpu1", 4, "alternate", 5)
                self.assertTrue(all(r["counts"]["physical"] > 0 for r in pressure))

    def report(self):
        counts = dict.fromkeys(self.m["COUNT_KEYS"], 0)
        counts.update(requests=1, gpu_hits=1, gpu_bytes=20, applied=20, computed=1)
        policy = dict(admissions=0, evictions=0, cascade_victims=0, capacity_bypasses=0, dependency_bypasses=0)
        memory = dict(gpu_reserved=32*1024**2, gpu_occupied=262144, gpu_peak=262144,
                      ram_reserved=0, ram_occupied=0, ram_peak=0, host=262144, streaming=262144, vectors=532)
        expected = [dict(matrix="A", step=i, counts=counts, memory=memory,
                         gpu_policy=policy, ram_policy=policy) for i in range(5)]
        header = dict(schema_version=1, status="ok", acceptance_evidence=False, mode="gpu32", prefix=4,
                      trace="repeat", shape=[2, 1], cap=262144, gpu_budget=32*1024**2, ram_budget=0,
                      warmup=2, iterations=3, startup_hash_bytes=65536, input_scheme="coordinate-v1")
        data = dict(header, cached_validation="owning", validation_path="owning",
                    cuda_init_ms=10., construct_ms=1., teardown_ms=0.1,
                    device=dict(name="NVIDIA GeForce RTX 4090", ordinal=0, major=8, minor=9,
                                vram_bytes=24*1024**3, driver_api=13000, runtime=12000),
                    samples=[dict(copy.deepcopy(row), output=[1., 2.], elapsed_ms=float(i+1),
                                  clear_ms=0., effective_prefix=4, stop=0, validation_peak=40)
                             for i, row in enumerate(expected)],
                    total={k: 5*v for k, v in counts.items()})
        outputs = {"A": {4: [[1., 2.]]*5}}
        return data, header, expected, outputs

    def test_report_keeps_startup_warmups_clear_and_ratios_distinct(self):
        result = self.m["validate_trial"](*self.report())
        self.assertEqual(result["execution_ms"], 4.)
        self.assertEqual(result["sample_min_ms"], 3.)
        self.assertEqual(result["sample_max_ms"], 5.)
        self.assertEqual(result["construct_ms"], 1.)
        self.assertIsNone(result["physical_per_read_logical"])
        self.assertEqual(result["physical_per_committed_logical"], 0.)

    def test_validation_variant_is_explicit_and_serial_stays_owning(self):
        for mode in ("gpu32", "serial"):
            data, header, expected, outputs = self.report()
            data["mode"] = header["mode"] = mode
            data["cached_validation"] = "borrowed"
            data["validation_path"] = "owning" if mode == "serial" else "borrowed"
            for sample in data["samples"]:
                sample["validation_peak"] = 40 if mode == "serial" else 0
            self.m["validate_trial"](data, header, expected, outputs, expected_validation="borrowed")
            with self.assertRaises(ValueError):
                self.m["validate_trial"](data, header, expected, outputs)
            for field, value in (("cached_validation", None), ("cached_validation", True),
                                 ("validation_path", "borrowed" if mode == "serial" else "owning")):
                bad = copy.deepcopy(data); bad[field] = value
                with self.subTest(mode=mode, field=field), self.assertRaises(ValueError):
                    self.m["validate_trial"](bad, header, expected, outputs, expected_validation="borrowed")
            data["samples"][-1]["validation_peak"] = 0 if mode == "serial" else 1
            with self.assertRaises(ValueError):
                self.m["validate_trial"](data, header, expected, outputs, expected_validation="borrowed")

    def test_owning_scratch_cannot_be_zero_or_lose_session_high_water(self):
        for peak in (0, True, 39):
            data, header, expected, outputs = self.report()
            data["samples"][-1]["validation_peak"] = peak
            with self.subTest(peak=peak), self.assertRaises(ValueError):
                self.m["validate_trial"](data, header, expected, outputs)
        data, header, expected, outputs = self.report()
        del data["cached_validation"]
        with self.assertRaises(ValueError): self.m["validate_trial"](data, header, expected, outputs)
        with self.assertRaises(ValueError):
            self.m["validate_trial"](*self.report(), expected_validation="unknown")

    def test_rejects_false_or_incomplete_measurement_and_counter_mutants(self):
        for collection, key, value in ((None, "mode", "serial"), (None, "acceptance_evidence", True),
                 (None, "schema_version", True), (None, "construct_ms", float("nan")),
                 (None, "samples", []), (None, "total", {}), ("device", "minor", 0),
                 ("sample", "elapsed_ms", -1.), ("sample", "clear_ms", 1.),
                 ("sample", "output", [2., 3.]), ("sample", "effective_prefix", 3),
                 ("sample", "output", [True, 2.]), ("sample", "validation_peak", 999999),
                 ("counts", "h2d", 20), ("counts", "requests", True),
                 ("memory", "gpu_occupied", 20), ("gpu_policy", "evictions", 1)):
            data, header, expected, outputs = self.report()
            target = data if collection is None else (data["device"] if collection == "device" else
                     data["samples"][0] if collection == "sample" else data["samples"][0][collection])
            target[key] = value
            with self.subTest(collection=collection, key=key), self.assertRaises(ValueError):
                self.m["validate_trial"](data, header, expected, outputs)

    def test_summary_requires_complete_pairs_and_reports_ranges(self):
        plan = [("tail", 4, "repeat", m, r) for r in range(5) for m in ("serial", "zero", "gpu32")]
        rows = [dict(case=case, prefix=p, trace=t, mode=m, repeat=r, execution_ms=10+r,
                     construct_ms=2+r, physical_per_read_logical=None, physical_per_committed_logical=0.,
                     measured_counts={"physical": 0}) for case, p, t, m, r in plan]
        summary = self.m["summarize_trials"](rows, plan)
        self.assertEqual(summary["tail/p4/repeat/gpu32"]["execution_ms"], dict(median=12., min=10., max=14.))
        self.assertEqual(summary["tail/p4/repeat/gpu32"]["paired_serial_speedup"]["median"], 1.)
        for bad in (rows[:-1], rows+[rows[0]], rows[:-1]+[rows[0]]):
            with self.assertRaises(ValueError):
                self.m["summarize_trials"](bad, plan)

    def test_measurements_require_explicit_cuda_io_release_and_sm89_build(self):
        text = ("HARPQ_ENABLE_CUDA:STRING=ON\nHARPQ_ENABLE_IO_URING:STRING=ON\nCMAKE_BUILD_TYPE:STRING=Release\n"
                "CMAKE_CUDA_ARCHITECTURES:STRING=89\nCMAKE_CUDA_HOST_COMPILER:STRING=g++-12\n")
        self.m["check_evidence_build"](text)
        for bad in ("", text.replace("=ON", "=AUTO"), text.replace("Release", "Debug"), text.replace("=89", "=86")):
            with self.assertRaises(ValueError):
                self.m["check_evidence_build"](bad)

    def test_profile_subprocess_gets_explicit_source_import_path(self):
        command = self.m["profile_command"](Path("/repo"), Path("/evidence/profile.json"))
        self.assertEqual(command[:2], ["env", "PYTHONPATH=/repo/src"])
        self.assertEqual(command[3:], ["-m", "harpq.cli", "profile-host", "--output", "/evidence/profile.json"])


if __name__ == "__main__":
    unittest.main()
