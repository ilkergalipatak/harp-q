import unittest
import numpy as np
from harpq.static_three import encode_role, code3


class StaticThree(unittest.TestCase):
    def test_preserves_native_meta_and_all_but_the_last_bit_in_vendor_order(self):
        rng=np.random.default_rng(6)
        z=rng.integers(0,256,size=(2048,144),dtype="u1")
        body=encode_role(z)
        self.assertEqual(len(body),229376)
        self.assertEqual(body[:32768],z[:,:16].tobytes())
        pairs=z[:,16:].reshape(2048,4,32)
        q=np.stack((pairs%16,pairs//16),axis=2).ravel()
        np.testing.assert_array_equal(code3(body),q//2)
        with self.assertRaises(ValueError):
            code3(body[:-1])

    def test_actual_cost_rounds_index_and_manifest_separately(self):
        from harpq.static_three import price
        self.assertEqual(price(245),(1644296437,1644302336))
        with self.assertRaises(ValueError):
            price(-2)
