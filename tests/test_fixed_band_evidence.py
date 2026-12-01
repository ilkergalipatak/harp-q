import unittest
import numpy as np
from harpq.fixed_band_evidence import checked_receipt,ranks_from_votes,transitions


class FixedEvidence(unittest.TestCase):
    def test_zero_queue_receipts_only_for_identical_resident_bundles(self):
        c=np.tile(np.arange(472,dtype='u2'),(32,1))
        zero=[[i,0,0,0,0,0] for i in range(32)]
        cold=[[i,1,1,1,472*4096,1] for i in range(32)]
        self.assertEqual(checked_receipt(c,zero,c,'retain'),[0,0,0])
        for prev,policy in ((None,'retain'),(c+1,'retain'),(c,'reload')):
            with self.assertRaises(ValueError):checked_receipt(c,zero,prev,policy)
        with self.assertRaises(ValueError):checked_receipt(c,cold,c,'retain')
        self.assertEqual(checked_receipt(c,cold,None,'retain')[2],32)

    def test_independent_votes_and_complete_bundle_not_ranking(self):
        s=np.arange(924);np.testing.assert_array_equal(ranks_from_votes(s),np.arange(472))
        p=np.tile(np.arange(472,dtype='u2'),(3,2,1))
        p[1]=p[1,:,::-1];p[2,1]+=472
        self.assertEqual(transitions(p),dict(opportunities=4,whole_hits=3,shared_pages=3*472))
