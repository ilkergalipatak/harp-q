from __future__ import annotations

import copy
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np
from harpq.chunk_container import ChunkedContainerReader
from harpq.chunk_codec import decode_chunk
from harpq.chunk_runtime import ChunkReadError


def fixture():
    counts = dict(effective_prefix=1, reads=2, physical_bytes=16384, logical_bytes_read=10280,
                  h2d_bytes=10280, applied_logical_bytes=10280, computed_chunks=2,
                  discarded_chunks=0, discarded_physical_bytes=0, discarded_logical_bytes=0,
                  discarded_h2d_bytes=0, host_packet_bytes=8192, device_packet_bytes=8192,
                  device_vector_bytes=580, host_row_scratch_bytes=512, stop=0)
    expected = dict(counts=counts, original_shape=[2, 13], group_size=32, chunks=2,
                    startup_hash_bytes=65536)
    sample = dict(counts, host_validation_peak_bytes=15000, output=[1.0, 2.0], elapsed_ms=2.0)
    data = dict(schema_version=1, status="ok", acceptance_evidence=False,
                original_shape=[2, 13], group_size=32, chunks=2, matrix_id="matrix",
                input_scheme="coordinate-v1", prefix=1, packet_cap_bytes=65536,
                warmup=1, iterations=1, startup_hash_bytes=65536, open_validate_ms=1.0,
                cuda_init_ms=10.0, warmups=[copy.deepcopy(sample)], samples=[sample])
    return data, expected


class ChunkBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/benchmark_chunks.py"))

    def validate(self, data, expected):
        return self.module["validate_trial"](data, expected, [1.0, 2.0], prefix=1,
                                             cap=65536, warmup=1, iterations=1)

    def test_verified_timings_keep_startup_separate_and_count_padding(self):
        data, expected = fixture()
        result = self.validate(data, expected)
        self.assertEqual(result["execution_ms"], 2.0)
        self.assertEqual(result["open_validate_ms"], 1.0)
        self.assertAlmostEqual(result["read_amplification"], 16384 / 10280)

    def test_wrong_scope_shape_prefix_hash_volume_or_sample_count_rejects(self):
        for change in ({"status": "skipped"}, {"acceptance_evidence": True}, {"schema_version": True},
                       {"prefix": 2}, {"original_shape": [3, 13]}, {"group_size": 64},
                       {"packet_cap_bytes": 262144}, {"startup_hash_bytes": 0}, {"chunks": 1},
                       {"warmups": []}, {"samples": []}, {"input_scheme": "unknown"}):
            data, expected = fixture()
            data.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.validate(data, expected)

    def test_wrong_output_hidden_work_allocation_and_nonfinite_time_rejects(self):
        for change in ({"output": [1.1, 2]}, {"output": [1, float("nan")]}, {"output": [1]},
                       {"physical_bytes": 10280}, {"effective_prefix": True}, {"reads": 1},
                       {"discarded_chunks": 1}, {"host_packet_bytes": 65536},
                       {"device_packet_bytes": 65536}, {"host_validation_peak_bytes": 999999},
                       {"elapsed_ms": 0}, {"elapsed_ms": float("nan")}, {"h2d_bytes": 0}):
            for collection in ("samples", "warmups"):
                data, expected = fixture()
                data[collection][0].update(change)
                with self.subTest(change=change, collection=collection), self.assertRaises(ValueError):
                    self.validate(data, expected)

    def test_aggregate_reports_full_range_and_rejects_missing_or_duplicate_trials(self):
        rows = [dict(case="tail", prefix=1, cap=65536, repeat=i, execution_ms=2.0+i,
                     open_validate_ms=1.0+i, read_amplification=1.5) for i in range(5)]
        result = self.module["summarize_trials"](rows, repeats=5)
        self.assertEqual(result["tail/p1/65536"]["execution_ms"],
                         {"median": 4.0, "min": 2.0, "max": 6.0, "repeats": 5})
        for bad in (rows[:-1], rows + [rows[0]], [rows[0]] * 5):
            with self.assertRaises(ValueError):
                self.module["summarize_trials"](bad, repeats=5)

    def test_real_fixture_caps_share_weights_and_rollback_counts_include_failed_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixtures = self.module["prepare_fixtures"](Path(temporary), {"tail": (129, 7)})
            self.assertEqual(len(fixtures), 6)
            self.assertEqual(len({v["weights_sha256"] for v in fixtures.values()}), 1)
            for key, fixture in fixtures.items():
                with ChunkedContainerReader(fixture["path"]) as reader:
                    expected = self.module["expected_case"](reader, 4, failed=key[0].endswith("-rollback"))
                    counts = expected["counts"]
                    self.assertEqual(expected["chunks"], 2)
                    self.assertEqual(counts["host_packet_bytes"], 8192)
                    if key[0].endswith("-rollback"):
                        self.assertEqual(counts["effective_prefix"], 1)
                        self.assertEqual(counts["reads"], 4)
                        self.assertEqual(counts["computed_chunks"], 3)
                        self.assertEqual(counts["discarded_chunks"], 1)
                        self.assertEqual(counts["discarded_physical_bytes"], 16384)
                        self.assertEqual(counts["discarded_h2d_bytes"], 5140)
                        with self.assertRaises(ChunkReadError):
                            reader.read_chunk("matrix", 1, 1)
                    else:
                        self.assertEqual(counts["physical_bytes"], 65536)
                        for chunk in reader.layout("matrix").chunks():
                            decoded = decode_chunk(reader.layout("matrix"), chunk.index, 0,
                                                   reader.read_chunk("matrix", 0, chunk.index))
                            self.assertTrue(np.all(np.isfinite(decoded.scales)))

    def test_trial_plan_covers_caps_prefixes_failures_and_reverses_order(self):
        full = self.module["trial_plan"](False)
        smoke = self.module["trial_plan"](True)
        self.assertEqual(len(full), 195)
        self.assertEqual(len(smoke), 15)
        self.assertEqual([r[2] for r in full[:3]], [65536, 262144, 1048576])
        self.assertEqual([r[2] for r in full[39:42]], [1048576, 262144, 65536])
        self.assertEqual(sum(r[0].endswith("rollback") for r in full), 15)

    def test_evidence_requires_explicit_cuda_io_release_build(self):
        cache = "HARPQ_ENABLE_CUDA:STRING=ON\nHARPQ_ENABLE_IO_URING:STRING=ON\nCMAKE_BUILD_TYPE:STRING=Release\n"
        self.module["check_build"](cache)
        for invalid in (cache.replace("=ON", "=AUTO"), cache.replace("Release", "Debug"), ""):
            with self.assertRaises(ValueError):
                self.module["check_build"](invalid)


if __name__ == "__main__":
    unittest.main()
