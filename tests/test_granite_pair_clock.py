import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from granite_pair_clock import sequence,orient,agree


class PairClockTests(unittest.TestCase):
    def test_abba_both_directions_each_layout_unscored_rows_fixed(self):
        self.assertEqual([sequence(i) for i in range(4)],[("extents",(0,1)),("paired",(1,0)),
                                                         ("paired",(0,1)),("extents",(1,0))])
        self.assertEqual(orient(1),[0,1,9,8,7,6,5,4,3,2])
        self.assertEqual(orient(2),list(range(10)))
        for i in (4,False):
            with self.assertRaises(ValueError):sequence(i)

    def test_every_request_including_warmups_must_match_in_temporal_order(self):
        old=np.arange(30,dtype="<f4").reshape(10,3);old[0,0]=-0.0
        new=old[orient(3)].copy()
        agree(old,new,3)
        new[0,0]=0.0
        with self.assertRaises(ValueError):agree(old,new,3)
        with self.assertRaises(ValueError):agree(old,new[2:],3)
