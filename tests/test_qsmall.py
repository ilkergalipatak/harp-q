import unittest
from harpq.qsmall import jobs,warm_traffic


class SmallBudgetTests(unittest.TestCase):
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
