import unittest
from harpq.fallback_history import depth,extents

class CompactHistory(unittest.TestCase):
    def test_catalog_checks_complete_file_size(self):
        from harpq.fallback_history import leaf_size
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'weights'
            with p.open('xb') as f:f.truncate(12288+224*65536)
            self.assertEqual(leaf_size(p),14692352)
            with p.open('ab') as f:f.write(b'x')
            with self.assertRaises(ValueError):leaf_size(p)
    def test_parent_depth_and_gate_depth_are_not_the_older_gate_w4_plan(self):
        self.assertEqual(depth('model.layers.0.mlp.gate_proj'),3)
        self.assertEqual(depth('model.layers.0.mlp.down_proj'),2)
        self.assertEqual(depth('model.layers.24.mlp.down_proj'),3)
        self.assertEqual(depth('model.layers.31.self_attn.o_proj'),4)
        self.assertEqual(depth('model.layers.4.mlp.up_proj'),2)
        with self.assertRaises(ValueError):depth('model.layers.33.mlp.down_proj')

    def test_full_baseline_only_promotes_the_down_stage(self):
        self.assertEqual(depth('model.layers.24.mlp.down_proj',full=True),4)
        self.assertEqual(depth('model.layers.0.mlp.down_proj',full=True),3)
        self.assertEqual(depth('model.layers.24.mlp.gate_proj',full=True),3)

    def test_extents_require_exact_quota_and_never_charge_holes(self):
        ids=list(range(56))+list(range(112,168))
        self.assertEqual(extents(ids),[(0,12288),(12288,56*65536),(12288+112*65536,56*65536)])
        for bad in (ids[:-1],ids[:-1]+[0],ids[:-1]+[224]):
            with self.assertRaises(ValueError):extents(bad)

    def test_fidelity_checks_every_suffix_position_not_only_the_average(self):
        from harpq.fallback_history import fidelity
        import numpy as np
        x=np.ones(64);y=x.copy();y[0]+=.5
        self.assertTrue(fidelity(x,y)['passed'])
        y[37]+=.16
        r=fidelity(x,y);self.assertFalse(r['passed']);self.assertEqual(r['worst_position'],38)
        y[37]=np.nan
        with self.assertRaises(ValueError):fidelity(x,y)

    def test_fixed_mask_maps_back_to_logical_columns_and_rejects_duplicates(self):
        from harpq.fallback_history import logical_mask
        import numpy as np
        ids=np.array([[0,2],[2,1]],dtype='u2');p=np.array([3,2,4,7,6,1,0,5])
        m=logical_mask(ids,4,2,p)
        np.testing.assert_equal(np.flatnonzero(m[0]),[1,2,3,6])
        np.testing.assert_equal(np.flatnonzero(m[1]),[1,4,6,7])
        with self.assertRaises(ValueError):logical_mask(ids*0,4,2,p)
