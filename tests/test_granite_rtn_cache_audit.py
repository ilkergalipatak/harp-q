import unittest
import numpy as np
from harpq.granite_cache_replay import expected_trace,clock_result


class CacheReplayTests(unittest.TestCase):
    def test_first_touch_is_not_a_hit_and_residual_charged_to_both_tiers(self):
        ids=np.array([[[0,2,1,3,4,5,6,7]]]*2)
        rows,per,retained=expected_trace(ids,np.arange(32)[None],2)
        records=rows[0][0]
        self.assertTrue(all(v[2]=="disk" for v in records[0]))
        self.assertEqual(records[1][0][1:3],[4,"gpu"])
        self.assertEqual(records[1][2][1:3],[4,"ram"])
        self.assertEqual(records[1][1][2:],["gpu",0,0])
        self.assertEqual(records[1][2][3],records[1][0][3])
        self.assertGreater(records[1][2][4],records[1][0][4])
        self.assertEqual(tuple(retained),(2*1277952,4*1277952))
        self.assertTrue(np.all(per[0]>per[1]))

    def test_gate_is_per_request_per_budget_and_excludes_prompt(self):
        ns=np.full((6,4,2,7),100_000_000)
        ns[1:5,:,:,4:]=80_000_000
        ns[2:4,:,1,4:]=91_000_000
        cells=clock_result(ns)
        self.assertTrue(cells["frequency2"][1]["pass"])
        self.assertFalse(cells["frequency4"][1]["pass"])
        self.assertEqual(cells["frequency2"][0]["mean_ms"],80.)
        self.assertEqual(cells["zero"][0]["n"],24)
