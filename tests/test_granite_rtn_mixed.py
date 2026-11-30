import unittest
import numpy as np
from harpq.granite_rtn_mixed import midpoint
from harpq.granite_rtn_anchor import encode,decode


class RtnMixedTests(unittest.TestCase):
    def test_independent_oracle_at_every_prefix(self):
        x=np.random.default_rng(620420).normal(size=(128,256)).astype("f4")
        x[:2,:32]=-0.
        p=encode(x)
        for d in range(1,5):
            np.testing.assert_array_equal(midpoint(x,d).view("u4"),decode(p[:d],256).view("u4"))
        with self.assertRaises(ValueError):midpoint(x,5)
