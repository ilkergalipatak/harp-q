import unittest
from harpq.qsmall import jobs,warm_traffic


class SmallBudgetTests(unittest.TestCase):
    def test_actual_host_cap_changes_only_host_slots(self):
        from harpq.qsmall import admission_limits,admission_periods
        self.assertEqual(admission_periods(),((2,0),(4,0),(4,1),(2,1)))
        self.assertEqual(admission_limits(2),tuple(v<<20 for v in (1008,384,1728)))
        self.assertEqual(admission_limits(4),tuple(v<<20 for v in (1008,2048,1728)))
        for bad in (0,3,True,2.0):
            with self.assertRaises(ValueError):admission_limits(bad)

    def test_killed_worker_alone_is_not_proof_of_an_oom(self):
        from harpq.qsmall import attempt_status
        for rc,oom,kill,want in [(0,0,0,"finished"),(-9,1,1,"oom"),(-9,0,0,"failed"),
                                 (1,1,0,"failed"),(0,1,0,"failed")]:
            self.assertEqual(attempt_status(rc,dict(oom=oom,oom_kill=kill)),want)

    def test_measures_three_readers_in_reverse_order(self):
        plan=jobs()
        self.assertEqual(len(plan),6)
        self.assertEqual([p[0].split("-",2)[2] for p in plan[:3]],
                         [p[0].split("-",2)[2] for p in plan[3:]][::-1])
        self.assertEqual({p[1] for p in plan},{"small"})

    def test_requires_real_warm_base_misses_and_accounts_row(self):
        step=dict(base=[100,200],pages=[96,64,9],embedding=[8192,8192],
                  sources=dict(gpu=101,ram=87,disk=36))
        self.assertEqual(warm_traffic(step),(8388,8456))
        with self.assertRaises(ValueError):warm_traffic(dict(step,base=[0,200]))
        with self.assertRaises(ValueError):warm_traffic(dict(step,sources=dict(gpu=101,ram=123,disk=0)))

    def test_payload_bound_uses_capacity_not_file_padding(self):
        from harpq.qsmall import spill_floor
        self.assertEqual(spill_floor(100,20,50),30)
        self.assertEqual(spill_floor(100,50,80),0)
        with self.assertRaises(ValueError):spill_floor(100,20,-1)
