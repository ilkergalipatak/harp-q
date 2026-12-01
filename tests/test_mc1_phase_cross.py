import unittest
import numpy as np


class PhaseCross(unittest.TestCase):
    def test_reverse_decides_first_sixteen_from_current_gate_only(self):
        from harpq.mc1_phase_policy import bands
        e=np.zeros((2,16,448));e[0,15,420]=9
        v=bands(np.arange(59),e,dynamic_prompt=True)
        self.assertEqual(v[0,15,0],420)
        self.assertTrue(np.all(v[:,16:]==np.arange(59)))
        with self.assertRaises(ValueError):bands(np.arange(59),np.zeros((1,48,448)),dynamic_prompt=True)

    def test_four_cell_interaction_uses_paired_suffix_losses(self):
        from harpq.mc1_phase_policy import factorial
        ff=np.full((64,64),3.);fd=ff.copy();df=ff.copy();dd=ff.copy()
        fd[:,16:]-=.01;df[:,16:]-=.02;dd[:,16:]-=.06
        df[:,:16]+=2;dd[:,:16]+=2
        a=factorial(ff,fd,df,dd)
        self.assertAlmostEqual(a['interaction']['mean_nll'],-.03)
        self.assertAlmostEqual(a['dynamic_suffix_given_dynamic_prompt']['mean_nll'],-.04)
        self.assertAlmostEqual(a['dynamic_prompt_given_fixed_suffix']['mean_nll'],-.02)
        with self.assertRaises(ValueError):factorial(ff,fd,df[:-1],dd)
