import unittest
import numpy as np


class PhysicalDesignTests(unittest.TestCase):
    def test_all_offsets_are_included_without_turning_a_good_offset_into_a_cohort(self):
        from harpq.mistral_physical_design import design_cell
        d=np.zeros(512);d[::8]=0.04
        r=design_cell(d,64)
        self.assertEqual((r['offsets'],r['failing_offsets']),(8,1))
        self.assertAlmostEqual(r['worst_upper_pct_range'][1],100*np.expm1(.04))
        self.assertEqual(r['worst_upper_pct_range'][0],0)
        self.assertAlmostEqual(r['grand_mean_nll'],.005)
        for v,n in [(d[:-1],64),(d,32),(np.full(512,np.nan),128)]:
            with self.assertRaises(ValueError):design_cell(v,n)
