import unittest
import numpy as np
from harpq.anchor_packets import encode_stripe


class GateDevelopment(unittest.TestCase):
    def test_advancement_requires_both_comparators_and_nonpositive_full_delta(self):
        from harpq.gate_table_dev import compare
        x=np.ones((64,64))
        self.assertTrue(compare(x,x+.1,x+.02)['advance'])
        self.assertFalse(compare(x,x+.1,x)['advance'])
        high=x.copy();high[:,:16]+=1
        self.assertFalse(compare(high,x+.1,x+.1)['advance'])
        with self.assertRaises(ValueError): compare(x[1:],x,x)

    def test_full_scope_is_all_gates_and_never_changes_default_witness(self):
        from harpq.gate_table_dev import layers
        self.assertEqual(layers('witness'), (1,31))
        self.assertEqual(layers('development'), tuple(range(32)))
        with self.assertRaises(ValueError): layers('external')

    def test_compact_stripe_view_does_not_cross_stage_or_stripe(self):
        from harpq.gate_table_dev import stripes
        rng=np.random.default_rng(7)
        parts=[encode_stripe(rng.standard_normal((128,256),dtype='f4')) for j in range(2)]
        for d in (1,2,3,4):
            compact=b''.join(p[s] for s in range(d) for p in parts)
            self.assertEqual(list(stripes(compact,256,256,d)),[p[:d] for p in parts])
            with self.assertRaises(ValueError): list(stripes(compact[:-1],256,256,d))
