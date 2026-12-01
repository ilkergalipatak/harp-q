import unittest
import numpy as np
from harpq.marian_sentence_band import counts


class FirstBandTest(unittest.TestCase):
    def test_resets_per_sentence_and_does_not_score_trivial_first_step(self):
        x=np.array([[0,1,1,2,2]]*6)
        rows=counts(x,[3,5],[1]*6)
        self.assertEqual(rows,[dict(positions=2,first=12,static=0,modal=0),
                               dict(positions=1,first=0,static=6,modal=0)])

    def test_unseen_static_band_is_allowed_but_no_bad_band_or_boundaries(self):
        x=np.zeros((6,4),int);self.assertEqual(counts(x,[4],[7]*6)[0]["static"],18)
        for rows,ends,fixed in ((x+8,[4],[0]*6),(x,[3],[0]*6),(x,[2,2,4],[0]*6),(x,[4],[8]*6)):
            with self.assertRaises(ValueError):counts(rows,ends,fixed)
