from __future__ import annotations

import copy
from pathlib import Path
import runpy
import unittest


def fixture(smoke: bool = False) -> dict:
    sizes = [65536] if smoke else [65536, 262144, 1048576]
    rows = []
    for repeat in range(1 if smoke else 5):
        for size in sizes if repeat % 2 == 0 else reversed(sizes):
            for mode in (("fresh", "reuse") if repeat % 2 == 0 else ("reuse", "fresh")):
                iterations = 2 if smoke else 268435456 // size
                rows.append({"mode": mode, "repeat": repeat, "payload_bytes": size,
                             "iterations": iterations, "warmup": 1 if smoke else 16777216 // size,
                             "verified_bytes": 2 * size,
                             "timed_allocations": iterations if mode == "fresh" else 0,
                             "timed_frees": iterations if mode == "fresh" else 0,
                             "mean_transaction_us": 30.0 + repeat, "p50_transaction_us": 25.0,
                             "p95_transaction_us": 45.0, "mean_copy_wait_us": 10.0,
                             "mean_allocation_us": 8.0 if mode == "fresh" else 0.0,
                             "mean_free_us": 5.0 if mode == "fresh" else 0.0})
    return {"status": "ok", "acceptance_evidence": False, "smoke": smoke,
            "verified": True, "results": rows}


class DestinationBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                       "scripts/benchmark_destinations.py"))

    def test_complete_pairs_have_median_and_full_range(self) -> None:
        report = self.module["validate_and_summarize"](fixture(), smoke=False)
        self.assertEqual(len(report), 6)
        self.assertEqual(report["fresh-65536"]["mean_transaction_us"],
                         {"median": 32.0, "min": 30.0, "max": 34.0, "repeats": 5})
        self.assertEqual(len(self.module["validate_and_summarize"](fixture(True), smoke=True)), 2)

    def test_missing_duplicate_and_reordered_pairs_are_rejected(self) -> None:
        for mutation in (lambda rows: rows.pop(), lambda rows: rows.append(rows[0]),
                         lambda rows: rows.reverse()):
            data = fixture()
            mutation(data["results"])
            with self.assertRaises(ValueError):
                self.module["validate_and_summarize"](data, smoke=False)

    def test_false_verification_skips_and_acceptance_claims_are_rejected(self) -> None:
        for change in ({"status": "skipped"}, {"verified": False},
                       {"acceptance_evidence": True}, {"smoke": True}):
            with self.assertRaises(ValueError):
                self.module["validate_and_summarize"]({**fixture(), **change}, smoke=False)

    def test_wrong_work_counts_and_nonfinite_or_impossible_timings_are_rejected(self) -> None:
        for change in ({"iterations": 1}, {"warmup": 1}, {"verified_bytes": 1},
                       {"timed_frees": 0}, {"timed_allocations": True},
                       {"mean_transaction_us": float("nan")}, {"mean_free_us": -1},
                       {"mean_allocation_us": 100}, {"p95_transaction_us": 1}):
            data = copy.deepcopy(fixture())
            data["results"][0].update(change)
            with self.assertRaises(ValueError):
                self.module["validate_and_summarize"](data, smoke=False)

    def test_reuse_cannot_hide_timed_allocations_or_frees(self) -> None:
        for field in ("timed_allocations", "timed_frees", "mean_allocation_us", "mean_free_us"):
            data = fixture()
            data["results"][1][field] = 1
            with self.assertRaises(ValueError):
                self.module["validate_and_summarize"](data, smoke=False)


if __name__ == "__main__":
    unittest.main()
