import unittest

import numpy as np


class BalancedCaps(unittest.TestCase):
    def test_each_wave_sees_both_adjacent_orders(self):
        from harpq.granite_balanced_caps import jobs
        self.assertEqual([(w, b[0]) for w, b, _ in jobs()],
                         [(0,"w"),(0,"t"),(1,"t"),(1,"w"),(1,"w"),(1,"t"),(0,"t"),(0,"w")])
        self.assertEqual([arm for _, b, arm in jobs() if b=="tight"], ["ahead"]*4)

    def test_neither_fast_pooled_mean_nor_equal_host_peak_can_rescue_failed_pair(self):
        from harpq.granite_balanced_caps import assess, jobs
        jobs=list(jobs())
        t=np.array([np.full((8,16),80. if b=="tight" else 100.) for _,b,_ in jobs])
        h=np.array([224 if b=="tight" else 304 for _,b,_ in jobs])
        self.assertTrue(assess(t,h,h)["passes"])
        bad=t.copy();bad[2]=100.
        self.assertFalse(assess(bad,h,h)["passes"])
        tail=t.copy();tail[1,:,0:2]=101.
        self.assertFalse(assess(tail,h,h)["passes"])
        peak=h.copy();peak[1]=304
        self.assertFalse(assess(t,peak,h)["passes"])
        with self.assertRaises(ValueError):assess(t[:-1],h,h)
