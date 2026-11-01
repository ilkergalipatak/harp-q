from pathlib import Path
import runpy
import unittest


class CacheDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/profile_weight_cache.py"))

    def sample(self):
        phases = {name: dict(ns=0, count=0) for name in self.m["PHASES"]}
        for name, count in dict(other=1, workspace=1, stage_seed=4, policy_ownership=3,
                                compute_wait_finite=3, finalization=1).items():
            phases[name] = dict(ns=count*100, count=count)
        return dict(elapsed_ms=.01, counts=dict(requests=3, gpu_hits=3, ram_hits=0,
                    ssd_attempts=0, computed=3), ram_policy=dict(admissions=0),
            diagnostics=dict(schema_version=1, clock="steady-host-ns", available=True, valid=True,
                closed=True, exception=False, storage_bytes=1000, total_ns=1300,
                phase_sum_ns=1300, unattributed_ns=100, phases=phases))

    def test_exact_accounting_and_missing_off_data(self):
        sample = self.sample()
        result = self.m["validate_observation"](sample, True, 4)
        self.assertEqual(result["phase_ns"]["workspace"], 100)
        self.assertEqual(result["external_minus_observed_ns"], 8700)
        sample["diagnostics"] = None
        self.assertIsNone(self.m["validate_observation"](sample, False, 4))
        with self.assertRaises(ValueError): self.m["validate_observation"](sample, True, 4)

    def test_rejects_totals_missing_phases_intrusive_types_and_stale_hits(self):
        for field, value in (("available", False), ("valid", False), ("closed", False),
                             ("exception", True), ("schema_version", True), ("clock", "cuda"),
                             ("storage_bytes", 16385), ("total_ns", 1299), ("total_ns", True),
                             ("phase_sum_ns", 1301), ("unattributed_ns", 99), ("phases", {})):
            sample = self.sample(); sample["diagnostics"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.m["validate_observation"](sample, True, 4)
        for phase, field, value in (("host_validation", "count", 1), ("ssd_submit_wait", "ns", 1),
                                    ("compute_wait_finite", "count", 2), ("workspace", "ns", -1),
                                    ("workspace", "ns", float("nan")), ("workspace", "count", True)):
            sample = self.sample(); sample["diagnostics"]["phases"][phase][field] = value
            with self.subTest(phase=phase, field=field), self.assertRaises(ValueError):
                self.m["validate_observation"](sample, True, 4)
        sample = self.sample(); sample["elapsed_ms"] = .0001
        with self.assertRaises(ValueError): self.m["validate_observation"](sample, True, 4)
        with self.assertRaises(ValueError): self.m["validate_observation"](self.sample(), False, 4)

    def test_plan_is_paired_rotated_and_bounded(self):
        plan = self.m["paired_plan"](False)
        self.assertEqual(len(plan), 1260)
        self.assertEqual(len(set(plan)), 1260)
        self.assertEqual({p[1] for p in plan}, {1, 4})
        self.assertEqual(len(self.m["paired_plan"](True)), 84)
        self.assertEqual([p[-1] for p in plan[:2]], [False, True])
        self.assertEqual([p[-1] for p in plan[252:254]], [True, False])
        for a, b in zip(plan[::2], plan[1::2]): self.assertEqual(a[:-1], b[:-1])

    def test_build_gate_rejects_default_auto_and_mismatched_flag(self):
        cache = ("HARPQ_ENABLE_CUDA:STRING=ON\nHARPQ_ENABLE_IO_URING:STRING=ON\nCMAKE_BUILD_TYPE:STRING=Release\n"
                 "CMAKE_CUDA_ARCHITECTURES:STRING=89\nCMAKE_CUDA_HOST_COMPILER:STRING=g++-12\n"
                 "HARPQ_ENABLE_CACHE_DIAGNOSTICS:BOOL=ON\n")
        self.m["check_profile_build"](cache, True)
        for bad in (cache.replace("=ON", "=AUTO"), cache.replace("=89", "=86"),
                    cache.replace("DIAGNOSTICS:BOOL=ON", "DIAGNOSTICS:BOOL=OFF")):
            with self.assertRaises(ValueError): self.m["check_profile_build"](bad, True)

    def test_summary_pairs_before_aggregation_and_warns_above_five_percent(self):
        plan = [("tail", 4, "repeat", "gpu32", r, enabled) for r in range(5) for enabled in (False, True)]
        rows = [dict(case=c, prefix=p, trace=t, mode=m, repeat=r, enabled=e,
                    execution_ms=(10+r)*(1.06 if e else 1), phase_ms={n: .1 for n in self.m["PHASES"]} if e else None)
                for c, p, t, m, r, e in plan]
        result = self.m["summarize_pairs"](rows, plan)["tail/p4/repeat/gpu32"]
        self.assertAlmostEqual(result["observer_ratio"]["median"], 1.06)
        self.assertTrue(result["intrusive"])
        for bad in (rows[:-1], rows+rows[:1], rows[:-1]+rows[:1]):
            with self.assertRaises(ValueError): self.m["summarize_pairs"](bad, plan)


if __name__ == "__main__":
    unittest.main()
