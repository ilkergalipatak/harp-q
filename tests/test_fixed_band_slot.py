import unittest
import numpy as np
from harpq.fixed_band_slot import calibrated_pages, OneBundle, cases


class FixedBandSlot(unittest.TestCase):
    def test_calibration_uses_tail_votes_and_stable_physical_ties(self):
        rng=np.random.default_rng(551);s=rng.choice(3584,924,replace=False)
        votes={int(x):924-i for i,x in enumerate(s)}
        best=sorted(range(448),key=lambda j:-sum(votes.get(8*j+k,0) for k in range(8)))[:59]
        np.testing.assert_array_equal(calibrated_pages(s),[8*j+k for j in best for k in range(8)])
        for bad in (s[:472],np.zeros(924,dtype=int),s.astype(float),s+3584):
            with self.assertRaises(ValueError):calibrated_pages(bad)

    def test_invalidates_before_miss_and_only_commits_exact_receipt(self):
        slot=OneBundle();tag=('a',(b'parent',),b'pages')
        self.assertFalse(slot.lookup(tag));self.assertFalse(slot.lookup(tag))
        slot.publish(tag);self.assertTrue(slot.lookup(tag))
        for new in (('b',*tag[1:]),('a',(b'changed',),tag[2]),('a',tag[1],b'other')):
            self.assertFalse(slot.lookup(new));self.assertFalse(slot.lookup(tag))
            slot.publish(tag)
        slot.clear();self.assertFalse(slot.lookup(tag))
        with self.assertRaises(ValueError):slot.publish(new)

    def test_frozen_caps(self):
        self.assertEqual(len(cases('reload')),8);self.assertEqual({x[0] for x in cases('reload')},{4})
        self.assertEqual(len(cases('retain')),16)
        with self.assertRaises(ValueError):cases('static')
