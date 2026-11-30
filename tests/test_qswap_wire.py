import unittest
import numpy as np
from harpq.qswap import match_logits


class WireScores(unittest.TestCase):
    def test_an_argmax_change_fails_even_inside_absolute_tolerance(self):
        ref=np.ones((6,32000),dtype="f4");ref[:,3]+=.00001
        self.assertEqual(match_logits(ref,ref),0)
        altered=ref.copy();altered[-1,4]+=.00002
        with self.assertRaises(ValueError):match_logits(ref,altered)
        altered=ref.copy();altered[:,3]+=.01
        with self.assertRaises(ValueError):match_logits(ref,altered)
