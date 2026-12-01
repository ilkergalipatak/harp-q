import unittest
import numpy as np


class PhasePolicy(unittest.TestCase):
    def test_position_15_is_fixed_position_16_follows_this_rows_live_energy(self):
        from harpq.mc1_phase_policy import bands
        fixed=np.arange(59);energy=np.zeros((2,48,448))
        energy[0,0,399]=7;energy[1,0,412]=8;energy[0,1,301]=5
        chosen=bands(fixed,energy)
        self.assertEqual(chosen.shape,(2,64,59))
        self.assertTrue(np.all(chosen[:,:16]==fixed))
        self.assertEqual(chosen[:,:,0][:,16:18].tolist(),[[399,301],[412,0]])
        with self.assertRaises(ValueError):bands(fixed,energy[:,:47])

    def test_paired_gate_requires_both_dynamic_margin_and_fixed_gain(self):
        from harpq.mc1_phase_policy import compare
        d=np.full((64,64),3.);f=d+.01
        h=d.copy();h[:,:16]=f[:,:16]
        out=compare(h,d,f)
        self.assertTrue(out['passed'])
        self.assertEqual(out['segments']['prompt']['vs_fixed']['delta_nll'],0)
        self.assertAlmostEqual(out['vs_dynamic']['ppl_pct'],100*np.expm1(.0025))
        self.assertFalse(compare(f,d,f)['passed'])
        with self.assertRaises(ValueError):compare(h[:,:63],d,f)

    def test_prefix_identity_requires_each_target_not_only_a_mean(self):
        from harpq.mc1_phase_policy import require_prompt
        f=np.arange(4096).reshape(64,64).astype('f8')
        h=f.copy();h[:,16:]+=1
        require_prompt(h,f)
        h[0,14:16]=f[0,14:16][::-1]
        with self.assertRaises(ValueError):require_prompt(h,f)
