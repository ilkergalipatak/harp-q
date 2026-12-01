import unittest
from harpq.granite_live_ready import ticks,projection_rows


class FullLiveReady(unittest.TestCase):
    def test_lockstep_control_second_lane_can_hit_newly_filled_w6(self):
        rs={0:[2,1,3,4,5,6,7,8],1:[9,1,2,4,5,6,7,8]};table=[[0]*32];table[0][2]=1
        rows=list(projection_rows(0,0,rs,table,set(),separate=True))
        r=[x for x in rows if x[2:4]==(2,0)]
        self.assertEqual([x[4:8] for x in r],[(4,0,4,0),(0,3,3,1)])
        self.assertEqual(r[1][-2:],(0,0))
        choices=[[1]*32,[0]*32]
        self.assertEqual(list(ticks(choices,"paired")),list(ticks(choices,"separate")))
    def test_both_arms_see_each_order_after_qualification(self):
        from harpq.granite_live_ready import clock_job
        for budget in ("tight","wide"):
            jobs=[clock_job(budget,i) for i in range(4)]
            self.assertEqual(len(set(jobs)),4)
            self.assertEqual(jobs[0][0],jobs[-1][0])
            self.assertEqual(jobs[1][0],jobs[2][0])
        with self.assertRaises(ValueError):clock_job("wide",-1)
    def test_emit_eos_once_and_let_other_request_finish(self):
        choices=[[0]*32,[0]*15+[12]*17]
        paired=list(ticks(choices,"paired"))
        self.assertEqual(paired[15],[(0,15),(1,15)])
        self.assertEqual(paired[16:], [[(1,p)] for p in range(16,31)])
        serial=list(ticks(choices,"serial"))
        self.assertEqual(serial[15:17],[[(0,15)],[(1,0)]])

    def test_share_only_actual_union_and_keep_tiers_after_first_request(self):
        ranks={0:[1,2,3,4,5,6,7,8],1:[3,2,1,4,5,6,7,9]}
        seen=set();slots=[[0]*32];slots[0][1]=1
        both=list(projection_rows(0,0,ranks,slots,seen))
        self.assertEqual(len(both),18)
        self.assertEqual(both[0][:8],(0,0,1,0,4,3,4,0))
        only=list(projection_rows(1,0,{1:ranks[1]},slots,seen))
        self.assertEqual(only[0],(1,0,1,0,0,3,3,1,0,0))
        self.assertNotIn(8,[row[2] for row in only])
