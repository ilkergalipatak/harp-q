import unittest
import numpy as np
from harpq.granite_rtn_placement import replay,ordering


class PlacementTests(unittest.TestCase):
    def test_w6_residency_never_removes_w8_tail_from_replay_floor(self):
        from harpq.granite_rtn_placement import expert_transfer
        for part in ('input','output'):
            b=np.array(expert_transfer(part,3,0));h=np.array(expert_transfer(part,4,0))
            self.assertTrue((h>b).all())
            for prior in (1,2):
                self.assertEqual(expert_transfer(part,3,prior),(0,0 if prior==1 else b[1]))
                self.assertEqual(tuple(np.subtract(expert_transfer(part,4,prior),expert_transfer(part,3,prior))),tuple(h-b))
        with self.assertRaises(ValueError):expert_transfer('input',4,3)

    def test_cold_first_touch_window_reset_disjoint_tiers_and_unretained_suffix(self):
        x=np.array([[[[7,1,2,3,4,5,6,0]],[[0,1,2,3,4,5,6,7]]]]*2)
        priority=ordering(x)
        self.assertEqual(priority[0,:8].tolist(),list(range(8)))
        b=replay(x,priority,2,4)
        self.assertEqual((b["gpu_hits"],b["ram_hits"],b["requests"]),(4,8,32))
        self.assertEqual((b["file"],b["h2d"]),(4*291*(1<<20)//24-12*1474560,
                                                4*252*(1<<20)//24-4*1277952))
        self.assertEqual((b["gpu_peak"],b["ram_peak"]),(2*1277952,4*1277952))
        with self.assertRaises(ValueError):replay(x,np.zeros((1,32),int),2,4)
