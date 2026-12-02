import unittest
import numpy as np
from harpq.rotated_up import descriptor,open_descriptor,hadamard,signs


class RotatedUp(unittest.TestCase):
    def test_local_transform_preserves_dot_and_does_not_mix_tiles(self):
        h=hadamard();s=signs(1);r=np.random.default_rng(6);w=r.normal(size=(8,2,128));x=r.normal(size=(2,128))
        np.testing.assert_allclose(((w*s)@h).reshape(8,-1)@((x*s)@h).ravel(),w.reshape(8,-1)@x.ravel(),atol=1e-11)
        self.assertFalse(np.array_equal(s,signs(0)))

    def test_descriptor_rejects_foreign_signs_or_padding(self):
        b=descriptor();self.assertEqual(len(b),4096);np.testing.assert_array_equal(open_descriptor(b)[5],signs(5))
        for n in (0,90,4095):
            bad=bytearray(b);bad[n]^=1
            with self.assertRaises(ValueError):open_descriptor(bytes(bad))
