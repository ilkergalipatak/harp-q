import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mistral_mlp_factor import ARMS, lane_prefix, first_recurrence


class MlpFactorTests(unittest.TestCase):
    def test_full_factorial_and_independent_original_control(self):
        self.assertEqual(len(set(ARMS)),11)
        for a in range(8):
            self.assertEqual(lane_prefix(ARMS[a],'q_proj',3),3)
            self.assertEqual([lane_prefix(ARMS[a],s,3) for s in ('gate_proj','up_proj','down_proj')],
                             [3 if a&(1<<i) else 0 for i in range(3)])
        self.assertEqual(lane_prefix('original','q_proj',2),0)

    def test_swap_only_when_third_stage_was_admitted(self):
        for arm in ('gate8_up4','gate4_up8'):
            self.assertEqual([lane_prefix(arm,s,2) for s in ('gate_proj','up_proj','down_proj')],[2,2,2])
            vals=[lane_prefix(arm,s,3) for s in ('gate_proj','up_proj','down_proj')]
            self.assertEqual((sum(vals),vals[2]),(9,3))
        self.assertEqual(lane_prefix('gate8_up4','gate_proj',3),4)
        self.assertEqual(lane_prefix('gate4_up8','up_proj',3),4)
        with self.assertRaises(ValueError):
            lane_prefix('unknown','gate_proj',3)

    def test_selects_first_severe_recurrence_only_after_two_distinct_windows(self):
        w=[{'tail':[[4,21984,1000,13,13],[5,21984,2000,13,13]]}]
        with self.assertRaises(ValueError):
            first_recurrence(w)
        self.assertEqual(first_recurrence(w+[{'tail':[[3,21984,1500,0,9]]}]),(0,4))
