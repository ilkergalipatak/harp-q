import unittest
import numpy as np
from harpq.mc1_long_positions import disclose, contrast
from harpq.mc1_deployment32 import ROWS


class LongPositions(unittest.TestCase):
    def test_disclosure_requires_exact_archived_means_and_geometry(self):
        a=np.arange(4096).reshape(64,64)
        np.testing.assert_array_equal(disclose(a,a.mean(1)),a)
        for x,means in ((a[:,:63],a.mean(1)),(a,a.mean(1)+1),(np.full(a.shape,np.inf),a.mean(1))):
            with self.assertRaises(ValueError):disclose(x,means)

    def test_sampling_position_and_precision_shape_bridge(self):
        q=np.full((512,64),4.);h=q.copy()
        h[:,:16]+=1;h[:,16:]+=3;h[list(ROWS)]+=2
        short_h=h[list(ROWS),:16].mean(1)+.25;short_q=np.full(32,3.5)
        r=contrast(h,q,short_h,short_q)
        self.assertEqual(r['all']['prefix'],1.125)
        self.assertEqual(r['selected']['suffix'],5.)
        self.assertEqual(r['selected']['full'],4.5)
        self.assertEqual(r['bridge'],dict(dense_prefix=3.,harp_shape=.25,q4_shape=.5,physical=3.75))
        with self.assertRaises(ValueError):contrast(h,q,short_h[:-1],short_q)
