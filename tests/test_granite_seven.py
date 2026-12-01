import unittest
from harpq.granite_seven import pair_view, jobs


class SevenPairs(unittest.TestCase):
    def test_both_oracle_waves_skip_warmups_and_pilot(self):
        panel=list(range(16))
        self.assertEqual(pair_view(panel,1),([2,3],0,4))
        self.assertEqual(pair_view(panel,4),([8,9],1,2))
        self.assertEqual(pair_view(panel,7),([14,15],1,8))
        for bad in (0,8,True):
            with self.assertRaises(ValueError):pair_view(panel,bad)

    def test_no_qualification_in_clock_and_matched_orders_for_every_pair(self):
        q=list(jobs(False));c=list(jobs(True))
        self.assertEqual(len(q),14);self.assertEqual(len(set(c)),56)
        self.assertTrue(all(i is None and arm=="paired" for _,_,i,arm,_ in q))
        for h in range(1,8):
            for b in ("tight","wide"):
                self.assertEqual({(a,r) for n,cap,_,a,r in c if (n,cap)==(h,b)},
                                 {(a,r) for a in ("serial","paired") for r in (False,True)})

    def test_pool_time_not_unweighted_per_pair_ratios_and_retain_losing_pair(self):
        from harpq.granite_seven import summarize
        src={}
        for h in range(1,8):
            for a in ("serial","paired"):
                for rev in (False,True):
                    ns=(200 if a=="serial" else 100) if h!=7 else (100 if a=="serial" else 200)
                    src[h,a,rev]=dict(emitted=[2,2],timing=dict(makespan_ns=ns,ttft_ns=[10,20],
                        completion_ns=[ns-1,ns],itl_ns=[[ns-11],[ns-20]]),
                        reads_file_h2d_guest=[1,90 if a=="paired" else 100,70 if a=="paired" else 80,100])
        got=summarize(src)
        self.assertAlmostEqual(got["throughput_ratio"],13/8)
        self.assertEqual(got["pair_wins"],6);self.assertEqual(got["wins_both_orders"],6)
        self.assertEqual(got["pairs"]["7"]["ratio"],.5)
        self.assertEqual(got["arms"]["paired"]["tokens"],56)
        self.assertLess(got["lower95"],got["throughput_ratio"])
        del src[2,"serial",True]
        with self.assertRaises(ValueError):summarize(src)
