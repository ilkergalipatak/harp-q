import unittest
import numpy as np
from harpq.funded_cost import partition, paired_staging, paired_clock
from harpq.funded_live import compare_logits


class CostTests(unittest.TestCase):
    def test_a_mean_win_alone_cannot_promote_a_slow_tail(self):
        baseline=[100]*11
        self.assertTrue(paired_clock(baseline,[80]*11)['passes'])
        self.assertFalse(paired_clock(baseline,[60]*9+[101,101])['passes'])
        with self.assertRaises(ValueError):paired_clock([100]*10,[80]*10)
    def test_up_and_down_cannot_alias_and_slack_is_bounded(self):
        total,offset=paired_staging(31<<20,16<<20,8<<20)
        self.assertEqual((total,offset),(32<<20,16<<20))
        self.assertEqual(paired_staging(40<<20,16<<20,0),(40<<20,16<<20))
        with self.assertRaises(ValueError):paired_staging(22<<20,16<<20,8<<20)
    def test_longer_self_fed_horizon_checks_last_prediction(self):
        z=np.tile(np.array([0,1],'f4'),(27,1))
        self.assertTrue(compare_logits(z,z,[0]*16+[1]*11,[1]*12)['pass'])
        bad=z.copy();bad[-1,0]=2
        self.assertFalse(compare_logits(z,bad,[0]*16+[1]*11,[1]*12)['pass'])
    def test_each_elapsed_nanosecond_is_charged_once(self):
        spans = dict(parent=50, parent_load=30, parent_read=12, parent_sha=14,
                     parent_h2d=10, child_read=10, child_check=8, child_h2d=7, project=20)
        bill = partition(100,spans)
        self.assertEqual(sum(bill.values()),100)
        self.assertEqual(bill['parent_host'],10)
        self.assertEqual(bill['parent_unpack_other'],4)
        self.assertEqual(bill['other'],5)
        for name, value in [('parent_read',18),('project',30),('child_check',-1)]:
            with self.assertRaises(ValueError):
                partition(100,{**spans,name:value})
