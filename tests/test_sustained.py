import unittest
from harpq.memory_envelope import measured_intervals, sustained_stop, replay_sequence, check_sustained_logits
import numpy as np


class SustainedTests(unittest.TestCase):
    def test_stop_reason_keeps_eos_and_does_not_score_a_truncated_request(self):
        self.assertEqual(sustained_stop([8,2]),'eos')
        self.assertEqual(sustained_stop([7]*32),'limit')
        for bad in ([],[1,3],[2,4],[5]*33,[-1,2],[True,2]):
            with self.assertRaises(ValueError):sustained_stop(bad)

    def test_variable_length_does_not_weaken_the_original_four_token_contract(self):
        events=[[0,4,10,20,30],[1,2,10,20,50]]
        r=measured_intervals(events,[10,25,32],[0,2,0],10,sustained=True)
        self.assertEqual(r['decode_ns'],[20]);self.assertEqual(r['decode_read_bytes'],[7])
        with self.assertRaises(ValueError):measured_intervals(events,[10,25,32],[0,2,0],10)
        with self.assertRaises(ValueError):measured_intervals(events,[10,25],[0,2,0],10,sustained=True)

    def test_last_prediction_must_not_be_fed_to_dense_oracle_or_shifted_in_scoring(self):
        ids=[9]*16;tokens=[12,2]
        self.assertEqual(replay_sequence(ids,tokens),ids+[12])
        y=np.zeros((17,32000),'f4');y[15,12]=1;y[16,2]=1
        self.assertEqual(check_sustained_logits(y,y.copy(),ids,tokens)['greedy_matches'],2)
        with self.assertRaises(ValueError):check_sustained_logits(y,y,ids,[13,2])
        other=y.copy();other[0,42]=3
        with self.assertRaises(ValueError):check_sustained_logits(y,other,ids,tokens)
