import unittest
from harpq.fallback_history import depth,extents

class CompactHistory(unittest.TestCase):
    def test_union_dma_once_per_body_within_original_pinned_lane(self):
        from harpq.fallback_history import union_copies
        for n in (112,113,223,224):
            chunks=union_copies(n)
            self.assertEqual(chunks[0][0],0)
            self.assertEqual(sum(k for _,k in chunks),n*65536)
            self.assertTrue(all(0<k<=112*65536 and k%65536==0 for _,k in chunks))
            self.assertEqual([p+k for p,k in chunks[:-1]],[p for p,_ in chunks[1:]])
        for n in (0,111,225):
            with self.assertRaises(ValueError):union_copies(n)

    def test_conditional_logits_are_checked_at_each_position_including_last_four(self):
        from harpq.fallback_history import compare_logits
        import numpy as np
        x=np.zeros((6,4),dtype='f4');y=x.copy();y[0,1]=.001
        stats=compare_logits(x,y)
        self.assertTrue(stats['passed']);self.assertFalse(stats['top'][0])
        y[5,1]=.001
        self.assertFalse(compare_logits(x,y)['passed'])
        y[5]=0;y[0,2]=.08
        self.assertFalse(compare_logits(x,y)['passed'])
        for bad in (x[:4],np.full_like(x,np.nan)):
            with self.assertRaises(ValueError):compare_logits(x,bad)

    def test_prompt_union_reuses_bodies_not_the_row_mask(self):
        from harpq.fallback_history import prompt_union
        import numpy as np
        a=np.tile(np.arange(112,dtype='u2'),(16,32,1))
        a[1,0]+=112
        r=prompt_union(a)
        self.assertEqual(r['union_bands'],33*112)
        self.assertEqual(r['modeled_file'],32*12288+33*112*65536)
        self.assertEqual(r['modeled_h2d'],16*32*4096+33*112*65536)
        self.assertEqual(r['actual_separate_file'],16*32*(12288+112*65536))
        a[0,0]=0
        with self.assertRaises(ValueError):prompt_union(a)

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
