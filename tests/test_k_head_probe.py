import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from measure_k_head import compare


class HeadProbeTest(unittest.TestCase):
    def test_every_vocab_entry_is_checked_even_when_winner_is_same(self):
        ref=np.zeros(32000,"f");ref[0]=1
        self.assertEqual(compare(ref,ref),0)
        for x in (ref[:-1], np.full_like(ref,np.nan)):
            with self.assertRaises(ValueError):compare(x,ref)
        got=ref.copy();got[-1]=.004
        with self.assertRaises(ValueError):compare(got,ref)
