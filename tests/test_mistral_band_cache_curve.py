import unittest
import numpy as np
from harpq.fixed_band_curve import band_curve


class BandCurve(unittest.TestCase):
    def test_simultaneous_request_keeps_its_hits_before_admitting_misses(self):
        # Layer zero: 01, 12, 03, 01. With three slots the least
        # recent non-request is evicted; equal-age ties evict lower ID.
        req=np.array([[[0,1]],[[1,2]],[[0,3]],[[0,1]]])
        self.assertEqual(band_curve(req,[2,3,4],4),[6,5,4])
        two=np.concatenate([req,req],axis=1)
        self.assertEqual(band_curve(two,[2,4],4),[12,8])
        for bad in (req*0,req+4,req.astype(float)):
            with self.assertRaises(ValueError):band_curve(bad,[2,4],4)
        with self.assertRaises(ValueError):band_curve(req,[1,4],4)

    def test_online_turns_change_residence_since_layers_cannot_alias(self):
        fixed=np.zeros((4,2,1),dtype='i4')
        self.assertEqual(band_curve(fixed,[1,2],1),[2,2])
        self.assertEqual(band_curve(fixed,[1,2],1,prompt=2),[6,2])
