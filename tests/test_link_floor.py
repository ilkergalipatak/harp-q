import unittest

from harpq.link_floor import cold_sweeps,link_budget,nonresident_codes,panel_floor


class LinkFloorTests(unittest.TestCase):
    def test_overlap_uses_max_not_sum_and_rounds_conservatively(self):
        r=link_budget(101,120,10_000_000_000,20_000_000_000,10)
        self.assertEqual((r['ssd_ns'],r['h2d_ns'],r['floor_ns']),(11,6,11))
        self.assertEqual((r['cut_ssd_bytes'],r['cut_h2d_bytes'],r['min_tokens_per_sweep']),(1,0,2))
        edge=link_budget(100,200,10_000_000_000,20_000_000_000,10)
        self.assertFalse(edge['excluded']);self.assertEqual(edge['min_tokens_per_sweep'],1)

    def test_retained_host_weights_do_not_cancel_gpu_transfers(self):
        # Four 2-bit planes for 1000 weights = 1000 B of raw codes.
        self.assertEqual(nonresident_codes(1000,4,200,300),(500,800))
        self.assertEqual(nonresident_codes(1000,4,200,2000),(0,800))
        self.assertEqual(nonresident_codes(1000,4,2000,0),(0,0))

    def test_invalid_geometry_and_impossible_measurements_fail_closed(self):
        for bad in (0,-1,False):
            with self.assertRaises(ValueError):link_budget(1,1,8,32,bad)
        for args in ((1024,0,0,0),(3,1,0,0),(1024,2,-1,0)):
            with self.assertRaises(ValueError):nonresident_codes(*args)

    def test_horizon_inside_verified_group_charges_whole_pass_but_not_its_successor(self):
        # 8+8 prefill produces token 1; one target pass emits 4, then another emits 2.
        self.assertEqual([cold_sweeps([4,2],7,n) for n in (1,2,5,6,7)],[2,3,3,4,4])
        self.assertEqual(cold_sweeps([],1,1),2)
        for bad in (([5],6,2),([2],4,1),([1],2,3)):
            with self.assertRaises(ValueError):cold_sweeps(*bad)

    def test_panel_does_not_drop_failures_or_overlap_separate_processes(self):
        out=panel_floor([{'floor_ns':100,'target_ns':10},{'floor_ns':10,'target_ns':80}]*3)
        self.assertEqual(out,dict(floor_ns=330,target_ns=270,excluded=True,individual_exclusions=3))
        self.assertIsNone(panel_floor([None]*6))
        with self.assertRaises(ValueError):panel_floor([{'floor_ns':10,'target_ns':20}])
