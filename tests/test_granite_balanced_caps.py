import unittest

import numpy as np


class BalancedCaps(unittest.TestCase):
    def test_physical_replay_binds_every_read_and_accepts_new_timings_only(self):
        from harpq.granite_balanced_caps import replay_steps
        ref=[]; new=[]
        for i in range(320):
            q,p=divmod(i,32)
            for log,ns in ((ref,90),(new,80)):
                log.extend((f"GNCACHE {q} {p} 8192 4096 0 {ns}",f"GNRANGE {q} {p} 2 2 2 8192 0",
                            f"GNAHEAD {q} {p} 1 1"))
        t=replay_steps(new,ref,True)
        self.assertEqual(t.shape,(8,16));self.assertEqual(int(t.min()),80)
        with self.assertRaises(ValueError):replay_steps(new,ref,False)
        for n,bad in ((0,"GNCACHE 0 0 4096 4096 0 80"),(-1,"GNAHEAD 9 31 2 1"),
                      (1,"GNRANGE 0 0 2 2 2 8192 4096")):
            copy=new.copy();copy[n]=bad
            with self.assertRaises(ValueError):replay_steps(copy,ref,True)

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
