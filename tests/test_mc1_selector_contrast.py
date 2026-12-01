import unittest
import numpy as np


class SelectorContrast(unittest.TestCase):
    def test_paired_log_losses_have_dynamic_minus_fixed_direction(self):
        from harpq.mc1_selector_contrast import development
        f=np.linspace(2.,5.,64);a=development(f-.02,f)
        self.assertAlmostEqual(a['ppl_pct'],100*np.expm1(-.02))
        self.assertAlmostEqual(a['upper_pct'],a['ppl_pct'])
        self.assertEqual(a['wins_ties_losses'],[64,0,0])
        self.assertEqual(development(f,f)['wins_ties_losses'],[0,64,0])
        for x in (f[:-1],-f,f*np.nan):
            with self.assertRaises(ValueError):development(x,f)
