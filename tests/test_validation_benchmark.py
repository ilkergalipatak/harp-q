import copy
from pathlib import Path
import runpy
import unittest


class ValidationBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/benchmark_validation.py"))

    def test_plan_has_all_shapes_prefixes_pairs_and_alternating_order(self):
        full, smoke = (self.m["paired_plan"](s) for s in (False, True))
        self.assertEqual(len(full), 2520)
        self.assertEqual(len(set(full)), 2520)
        self.assertEqual(len(smoke), 252)
        self.assertEqual({p[0] for p in smoke}, {"tail", "medium", "wide"})
        self.assertEqual({p[1] for p in full}, {1, 2, 3, 4})
        self.assertEqual({p[1] for p in smoke}, {1, 4})
        self.assertEqual([p[-1] for p in full[:2]], ["owning", "borrowed"])
        self.assertEqual([p[-1] for p in full[504:506]], ["borrowed", "owning"])
        for a, b in zip(full[::2], full[1::2]): self.assertEqual(a[:-1], b[:-1])

    def cache(self, path, borrowed):
        return ("HARPQ_ENABLE_CUDA:STRING=ON\nHARPQ_ENABLE_IO_URING:STRING=ON\nCMAKE_BUILD_TYPE:STRING=Release\n"
                "CMAKE_CUDA_ARCHITECTURES:STRING=89\nCMAKE_CUDA_HOST_COMPILER:STRING=/usr/bin/g++-12\n"
                "CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/g++-12\nHARPQ_ENABLE_CACHE_DIAGNOSTICS:BOOL=OFF\n"
                "HARPQ_ENABLE_BORROWED_VALIDATION:BOOL=" + borrowed + "\nCMAKE_CACHEFILE_DIR:INTERNAL=" + path + "\n"
                "CMAKE_HOME_DIRECTORY:INTERNAL=/repo\n")

    def test_build_pair_requires_same_settings_except_private_flag_and_build_path(self):
        check = self.m["check_build_pair"]
        off, on = self.cache("/a", "OFF"), self.cache("/b", "ON")
        check(off, on, Path("/a"), Path("/b"), Path("/repo"))
        for bad in (on.replace("=ON", "=AUTO"), on.replace("=89", "=86"),
                    on.replace("DIAGNOSTICS:BOOL=OFF", "DIAGNOSTICS:BOOL=ON"),
                    on.replace("VALIDATION:BOOL=ON", "VALIDATION:BOOL=OFF"),
                    on + "CMAKE_CXX_FLAGS:STRING=-ffast-math\n", on.replace("g++-12", "g++-13")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check(off, bad, Path("/a"), Path("/b"), Path("/repo"))

    def test_matching_builds_from_another_checkout_cannot_claim_current_source_hashes(self):
        off, on = (self.cache(path, flag).replace("=/repo", "=/elsewhere")
                   for path, flag in (("/a", "OFF"), ("/b", "ON")))
        with self.assertRaises(ValueError):
            self.m["check_build_pair"](off, on, Path("/a"), Path("/b"), Path("/repo"))

    def rows(self, gain=1.1):
        plan = [(case, 4, "repeat", mode, r, v) for case, mode in (("wide", "ram32"), ("tail", "serial"))
                for r in range(5) for v in ("owning", "borrowed")]
        rows = [dict(case=c, prefix=p, trace=t, mode=m, repeat=r, variant=v,
                     execution_ms=(10+r) / (gain if v == "borrowed" and m == "ram32" else 1),
                     weights_sha256="same", measured_counts={"computed": 2}) for c,p,t,m,r,v in plan]
        return rows, plan

    def test_predeclared_gate_retains_only_measured_primary_gain_without_other_regression(self):
        assess = self.m["assess"]
        rows, plan = self.rows()
        self.assertEqual(assess(rows, plan, False)["decision"], "retain_opt_in")
        self.assertEqual(assess(rows, plan, True)["decision"], "smoke_only")
        self.assertEqual(assess(*self.rows(1.02), False)["decision"], "reject")
        for i in (1, 11):  # One slower primary pair, then a regressing serial condition.
            bad = copy.deepcopy(rows)
            for r in bad[i:i+1] if i == 1 else bad[11::2]: r["execution_ms"] *= 2
            self.assertEqual(assess(bad, plan, False)["decision"], "reject")
        for bad in (rows[:-1], rows+rows[:1], rows[:-1]+rows[:1]):
            with self.assertRaises(ValueError): assess(bad, plan, False)
        for field, value in (("weights_sha256", "different"), ("measured_counts", {}),
                             ("execution_ms", float("nan")), ("repeat", True)):
            bad = copy.deepcopy(rows); bad[1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError): assess(bad, plan, False)


if __name__ == "__main__":
    unittest.main()
