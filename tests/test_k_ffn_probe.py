from pathlib import Path
import sys
import unittest
import os

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class BlockCaptureTests(unittest.TestCase):
    def test_dot_only_counterfactual_uses_paired_intertoken_intervals(self):
        from audit_k_ffn_graph import counterfactual
        v=counterfactual([120,100],[60,50],[61,45])
        self.assertAlmostEqual(v["unchanged_floor_ms"],57)
        self.assertAlmostEqual(v["required_fraction"],60.5/53)
        self.assertFalse(v["possible"])
        for g,c,t in (([5],[4],[6]),([5],[4,5],[1]),([5],[4],[0])):
            with self.assertRaises(ValueError):counterfactual(g,c,t)

    def test_zero_resident_packet_loads_and_exact_order_required(self):
        from audit_k_ffn_graph import check_sample
        sizes=[12,12,24]
        def e():return [[j,v,10,1] for j,v in enumerate(sizes)]
        def s(events):return {"loads":events, "io":sum(v[1] for v in events), "ns":100,
                              "dots":[2,3,4],"activation":1}
        r=dict(mode="demand", initial=s([]), steps=[s(e())]+[s([]) for _ in range(6)],
               auth={"bytes":48,"frames":7,"mode":"attested"})
        self.assertEqual(check_sample(r,sizes),0)
        r["steps"][0]["loads"].reverse()
        with self.assertRaises(ValueError):check_sample(r,sizes)
        r["steps"][0]["loads"].reverse()
        r["steps"][1]["loads"]=e()
        with self.assertRaises(ValueError):check_sample(r,sizes)

    def test_admission_modes_do_not_read_future_projections(self):
        from k_ffn_graph_bench import Admission
        for mode, expected in (("ready", 3), ("demand", 3), ("reread", 6), ("split", 3)):
            seen = []
            admit = Admission(mode, lambda k: seen.append(k) or k)
            self.assertEqual(len(seen), 3 if mode in ("ready", "split") else 0)
            for i in range(6):
                self.assertEqual(admit.take(i % 3), i % 3)
                if mode in ("demand", "reread"):
                    self.assertEqual(len(seen), min(i+1, expected))
            self.assertEqual(len(seen), expected)

    @unittest.skipUnless(os.getenv("HARPQ_K_FFN_GRAPH_LIB"), "requires WSL pinned b6000 FFN graph")
    def test_native_subgraphs_match_corrected_host_and_silu(self):
        from k_ffn_graph_bench import Graph
        from harpq.k_rows import RowDot
        from harpq.k_anchor import split, WIDTH
        rng = np.random.default_rng(472)
        op = RowDot(os.environ["HARPQ_K_ROWS_LIB"])
        x = rng.standard_normal(512, dtype="f")
        g = Graph(os.environ["HARPQ_K_FFN_GRAPH_LIB"])
        try:
            for kind in WIDTH:
                raw = rng.integers(256, size=(256, sum(WIDTH[kind])), dtype="u1")
                scale = slice(0, 4) if kind == "Q4_K" else slice(-2, None)
                raw[:, scale] = np.array([.001], dtype="<f2").view("u1").tolist() * (2 if kind=="Q4_K" else 1)
                parts = split(kind, raw)
                w = op.pack(kind, parts, 128, 512)
                actual = g.op(int(kind[1]), 128, x, w.raw)
                np.testing.assert_allclose(actual, op(kind, parts, 128, 512, x, "q8x2"), atol=.0001, rtol=.0001)
                with self.assertRaises(ValueError):
                    g.op(int(kind[1]), 128, x, raw[:-1])
            up = x[::-1].copy()
            np.testing.assert_allclose(g.op(0, len(x), x, up), x/(1+np.exp(-x))*up, atol=1e-6)
        finally:
            g.close()

    def test_one_unchanged_input_per_ordered_ffn(self):
        from k_ffn_probe import BlockCapture
        c = BlockCapture(2, 4, 1)
        a, b = np.ones(2, "f"), np.arange(4, dtype="f")
        c.add("gate", a, b)
        with self.assertRaises(ValueError):
            c.add("up", -a, b)
        c.add("up", a, b)
        with self.assertRaises(ValueError):
            c.arrays()
        c.add("down", b, a)
        a[:] = 8
        self.assertEqual(c.arrays()["x"].tolist(), [[1, 1]])
        with self.assertRaises(ValueError):
            c.add("gate", a, b)

    def test_bad_order_shape_or_nonfinite_rejected(self):
        from k_ffn_probe import BlockCapture
        c = BlockCapture(2, 4, 1)
        for role, x, y in (("down", [1]*4, [1]*2), ("gate", [1]*3, [1]*4),
                           ("gate", [1]*2, [1, 2, 3, np.inf])):
            with self.assertRaises(ValueError):
                c.add(role, np.array(x, "f"), np.array(y, "f"))
