import unittest
import numpy as np


class SelectorContrast(unittest.TestCase):
    def test_exact_study_roster_prevents_redrawing_windows_or_controls(self):
        from harpq.mc1_selector_contrast import jobs,arms
        roster=jobs()
        self.assertEqual(len(set(roster)),20)
        for key in ('wiki','play'):
            self.assertEqual([i for k,i,t in roster if k==key and t=='fixed'],list(range(8)))
            self.assertEqual({(i,t) for k,i,t in roster if k==key and t!='fixed'},
                             {(0,'repeat'),(0,'dynamic')})
        self.assertEqual(arms('repeat',0),('staticmicro',))
        self.assertEqual(arms('dynamic',0),('micro',))
        with self.assertRaises(ValueError):arms('repeat',1)

    def test_static_selection_receipt_is_sensitive_to_band_order(self):
        from harpq.mc1_selector_contrast import fixed_receipt
        s=np.arange(924)
        a=fixed_receipt(s)
        self.assertEqual((a['pages'],a['ranges']),(4096*472,4096))
        self.assertNotEqual(a['hash'],fixed_receipt(s[::-1])['hash'])

    def test_external_gate_requires_dynamic_advantage_and_q4_noninferiority(self):
        from harpq.mc1_selector_contrast import external
        q=np.full(512,3.)
        self.assertTrue(external(q-.02,q,q)['passes'])
        self.assertFalse(external(q,q,q)['passes'])
        self.assertFalse(external(q+.02,q+.04,q)['passes'])
        with self.assertRaises(ValueError):external(q[:-1],q,q)

    def test_paired_log_losses_have_dynamic_minus_fixed_direction(self):
        from harpq.mc1_selector_contrast import development
        f=np.linspace(2.,5.,64);a=development(f-.02,f)
        self.assertAlmostEqual(a['ppl_pct'],100*np.expm1(-.02))
        self.assertAlmostEqual(a['upper_pct'],a['ppl_pct'])
        self.assertEqual(a['wins_ties_losses'],[64,0,0])
        self.assertEqual(development(f,f)['wins_ties_losses'],[0,64,0])
        for x in (f[:-1],-f,f*np.nan):
            with self.assertRaises(ValueError):development(x,f)
