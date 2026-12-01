import unittest
import numpy as np


class CellCross(unittest.TestCase):
    def test_forced_rows_use_original_coordinates_and_distinguish_order(self):
        from harpq.mistral_cell_cross import original_mask,route_counts
        a=np.array([[0,1],[1,2],[3,0]]);b=np.array([[1,0],[1,3],[3,0]])
        p=np.roll(np.arange(128),17);mask=original_mask(b,p)
        for j,pair in enumerate(b):
            expected=np.sort(np.concatenate([p[32*k:32*(k+1)] for k in pair]))
            np.testing.assert_array_equal(np.flatnonzero(mask[j]),expected)
        self.assertEqual(route_counts(a,b,4),dict(sites=3,unchanged=1,order_only=1,set_changed=1,replaced=1))
        with self.assertRaises(ValueError):original_mask(np.array([[1,1]]),p)

    def test_interaction_and_symmetric_attribution_recover_joint_loss(self):
        from harpq.mistral_cell_cross import decompose
        base=np.ones(64)*3
        r=decompose(base,base+.25,base+.5,base+1.)
        self.assertEqual(r['interaction']['mean'],.25)
        self.assertEqual(r['weight_average']['mean'],.375)
        self.assertEqual(r['route_average']['mean'],.625)
        self.assertEqual(r['total']['ci95'],[1.,1.])
