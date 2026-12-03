import unittest
import numpy as np


class LaneReplicationTest(unittest.TestCase):
    def test_panel_excludes_pilot_and_rejects_duplicate_histories_even_at_different_ids(self):
        from harpq.lane_replication import check_inputs, panel_rows
        ids=np.arange(64*64,dtype="<i8").reshape(64,64)%32000
        self.assertEqual([panel_rows(i) for i in range(4)],[(40,41),(42,43),(44,45),(46,47)])
        self.assertEqual(len(check_inputs(ids)),8)
        ids[42,:25]=ids[4,:25]
        with self.assertRaises(ValueError):check_inputs(ids)
        with self.assertRaises(ValueError):panel_rows(-1)

    def test_speed_gate_pairs_by_registered_prompt_and_fails_a_tail_regression(self):
        from harpq.lane_replication import compare
        baseline={i:(20.,[100.]*8) for i in range(40,48)}
        faster={i:(16.,[80.]*8) for i in reversed(range(40,48))}
        self.assertTrue(compare(faster,baseline,True)["pass"])
        self.assertFalse(compare(faster,baseline,False)["pass"])
        faster[43]=(16.,[130.]*8)
        v=compare(faster,baseline,True)
        self.assertEqual(v["wins"],8)
        self.assertFalse(v["pass"])
        del faster[46]
        with self.assertRaises(ValueError):compare(faster,baseline,True)

    def test_quality_bootstrap_resamples_paired_whole_requests(self):
        from harpq.replication_quality import quality_pair
        x=np.zeros((8,9));x[0,:]=1.
        v=quality_pair(2+x,np.ones_like(x)*2)
        self.assertAlmostEqual(v["ppl_pct"],100*np.expm1(1/8))
        self.assertAlmostEqual(v["ci95_pct"][0],0.)
        self.assertGreater(v["ci95_pct"][1],35.)
        self.assertEqual(v,quality_pair(2+x,np.ones_like(x)*2))
        with self.assertRaises(ValueError):quality_pair(np.zeros(72),np.zeros(72))
