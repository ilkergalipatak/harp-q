import unittest
import numpy as np


class Headroom(unittest.TestCase):
    def test_benefit_harm_and_inconclusive_respect_window_pairing(self):
        from harpq.gate_headroom import verdict
        ref=np.full((64,64),2.)
        w=ref.copy();w[:,:16]+=.2;w[:,16:]-=.1
        self.assertEqual(verdict(w,ref)['suffix']['decision'],'benefit')
        self.assertEqual(verdict(w,ref)['prefill']['decision'],'harm')
        w[::2,16:]+=.2
        self.assertEqual(verdict(w,ref)['suffix']['decision'],'unresolved')
        with self.assertRaises(ValueError):verdict(w[:,1:],ref)
