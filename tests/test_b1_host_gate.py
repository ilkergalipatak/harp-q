import ctypes as ct
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from harpq.w2_first import encode, decode


class HostGateTest(unittest.TestCase):
    def test_optional_trace_keeps_each_role_and_depth(self):
        from harpq.v4_host_io import offsets
        from harpq.channel_bands import LEAF
        ru=list(range(112));rd=ru[::-1]
        got=offsets(ru,rd)
        self.assertEqual(len(got),80)
        self.assertEqual(sum(v[1] for v in got),92*LEAF)
        self.assertIn([(4*111+1)*LEAF,2*LEAF,2*LEAF,True],got)
        self.assertIn([(4*52+1)*LEAF,LEAF,LEAF,True],got)
        self.assertNotIn([4*20*LEAF,LEAF,LEAF,True],got)
        with self.assertRaises(ValueError):
            offsets(ru,rd[:-1]+[1])

    def test_gate_placement_uses_only_paid_cache(self):
        from harpq.host_gate_placement import gate_slots, BODY, OPERANDS
        names = [f'model.layers.{i}.mlp.gate_proj' for i in range(32)]
        costs = {k:(BODY+4096,BODY) for k in names}
        costs['att'] = (80,64)
        for cap, count in ((2,11),(4,32)):
            ram = count*BODY+OPERANDS+64
            slots, selected = gate_slots(costs,0,ram,cap)
            self.assertEqual(selected, names[:count])
            self.assertEqual(slots['att'], ('ram',count*BODY,64))
            self.assertEqual(slots[selected[-1]], ('ram',(count-1)*BODY,BODY))
            with self.assertRaises(ValueError):
                gate_slots(costs,0,count*BODY,cap)

    def test_packed_dot_two_stripes_and_rejected_lengths(self):
        compiler = shutil.which("c++")
        if not compiler:
            self.skipTest("native C++17 compiler not installed")
        source = Path(__file__).resolve().parents[1] / "native/src/b1_host_gate.cpp"
        rng = np.random.default_rng(329)
        with tempfile.TemporaryDirectory() as td:
            lib = Path(td) / "gate.so"
            subprocess.run([compiler, "-O2", "-ffp-contract=off", "-std=c++17",
                            "-shared", "-fPIC", str(source), "-o", str(lib)], check=True)
            f = ct.CDLL(str(lib)).hq_b1_host_gate
            f.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_void_p,
                          ct.c_int, ct.c_int, ct.c_int]
            for cols in (128, 384):
                x = rng.standard_normal(cols).astype("f4")
                base, child, outputs = [], [], []
                for i in range(2):
                    w = rng.standard_normal((128, cols)).astype("f4")
                    w[0] = 0
                    cb = np.array([[0, .2, .5, .8], [.1, .3, .7, 1]], "f4") / (1+i)
                    p = encode(w, "t", cb)[:2]
                    base.append(p[0]); child.append(p[1])
                    outputs.extend(decode(p, "t", cols) @ x)
                raw = np.frombuffer(b"".join(base + child), "u1")
                out = np.full(256, np.nan, "f4")
                args = (x.ctypes.data, out.ctypes.data, 256, cols, 1)
                self.assertNotEqual(f(raw.ctypes.data, raw.size-1, *args), 0)
                self.assertTrue(np.isnan(out).all())
                self.assertEqual(f(raw.ctypes.data, raw.size, *args), 0)
                np.testing.assert_allclose(out, outputs, atol=3e-5, rtol=3e-5)
