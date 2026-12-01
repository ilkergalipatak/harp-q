import unittest
from harpq.granite_seven import pair_view, jobs


class SevenPairs(unittest.TestCase):
    def test_pre_restart_forward_ratio_uses_all_elapsed_time(self):
        from granite_seven_forward import aggregate
        obs={(h,a):(2,100 if a=="paired" or h!=7 else 800) for h in range(1,8) for a in ("serial","paired")}
        self.assertEqual(aggregate(obs),dict(tokens=14,pooled_ratio=2.,pair_wins=1))
        obs[1,"paired"]=(1,100)
        with self.assertRaises(ValueError):aggregate(obs)

    def test_only_registered_epoch_cut_can_reset_monotonic_time(self):
        from audit_granite_seven import chronology
        order=[(7,10),(10,14),(2,5),(5,9)]
        chronology(order,6,cut=2)
        for cut in (None,1,3):
            with self.assertRaises(ValueError):chronology(order,6,cut=cut)
        with self.assertRaises(ValueError):chronology([(7,10),(8,9),(2,5)],6,cut=2)

    def test_ram_shares_w6_copy_not_file_and_both_w8_only_shares_suffix(self):
        from harpq.granite_seven_planes import stage_bills
        # Counts by W6 placement (disk/GPU/RAM), then both-W6 / mixed / both-W8.
        v=stage_bills([[1,2,3],[4,5,6],[7,8,9]],(100,80),(40,30))
        self.assertEqual(v["w6_file_h2d"],[6*100,30*80])
        self.assertEqual(v["w8_file_h2d"],[18*40,18*30])
        with self.assertRaises(ValueError):stage_bills([[0,0,0]],(100,80),(40,30))

    def test_plane_tally_excludes_trailing_solo_steps_and_uses_rank_per_lane(self):
        import numpy as np
        from harpq.granite_seven_planes import tally
        ranks=np.array([[[list(range(8))],[list(range(8))]],[[[3,0,2,1,4,5,6,7]],[list(range(8))]]])
        table=np.zeros((1,32),int);table[0,0]=1;table[0,3]=2
        self.assertEqual(tally(ranks,table,1).tolist(),[[5,1,0],[0,0,1],[0,1,0]])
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
