import unittest

from harpq.checkpoint_block import expert_names
from harpq.mixtral_e6_residual import expert_depths, recovery, trace_lanes


class ResidualTests(unittest.TestCase):
    def test_only_expert_six_gains_one_stage(self):
        control, upgraded = expert_depths(False), expert_depths(True)
        self.assertEqual(len(control), 24)
        self.assertEqual(set(control.values()), {2})
        self.assertEqual({n for n in control if upgraded[n] != control[n]}, set(expert_names(6)))
        self.assertTrue(all(upgraded[n] == 3 for n in expert_names(6)))

    def test_net_is_not_gross_or_oracle_overlap(self):
        gold = [[0,1]]*4
        bad, good = [0,2], [1,0]
        result = recovery(gold, [bad,bad,bad,good], [good,good,bad,good], [bad,good,good,bad])
        self.assertEqual((result['fixed'],result['broken'],result['net']), (2,1,1))
        self.assertEqual(result['oracle_fixes_kept'],1)
        self.assertEqual(result['net_retained'],0.5)
        self.assertIsNone(recovery(gold,gold,gold,gold)['net_retained'])

    def test_trace_counts_repeated_reads_and_excludes_after_lane(self):
        lines=['E6_BEGIN a b','harpq_extent 1 2 4096 4096','harpq_extent 1 2 4096 4096',
               'E6_END a b','harpq_extent 8 9 0 4096']
        key=(0,'matrix',2,0)
        lanes=trace_lanes(lines,{('harpq_extent',1,2,4096,4096):key},[('a','b')])
        self.assertEqual(lanes['a','b'][key],2)
        for bad in (lines[1:], lines[:-2], [lines[0],lines[4],lines[3]], [*lines,*lines]):
            with self.assertRaises(ValueError):
                trace_lanes(bad,{('harpq_extent',1,2,4096,4096):key},[('a','b')])
