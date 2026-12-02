import unittest
import numpy as np
from harpq.block_codec_fit import fit_bits,use_bit


class BlockFit(unittest.TestCase):
    def test_halves_and_uncertainty_are_required_and_bits_address_complete_projections(self):
        x=np.ones((9,32))*4;x[1]-=.02;x[6]-=.03;x[2,:16]-=.3
        x[3,:]=4+np.tile(np.array([.8,-.801]),16)
        bits,rows=fit_bits(x)
        self.assertEqual(bits,0x21);self.assertEqual(len(rows),8)
        self.assertTrue(use_bit(bits,'model.layers.7.mlp.up_proj'))
        self.assertTrue(use_bit(bits,'model.layers.8.mlp.down_proj'))
        self.assertFalse(use_bit(bits,'model.layers.8.mlp.up_proj'))
        self.assertFalse(use_bit(bits,'model.layers.7.mlp.gate_proj'))
        self.assertEqual(fit_bits(np.ones((9,32)))[0],0)
        with self.assertRaises(ValueError):fit_bits(x[:,:31])
