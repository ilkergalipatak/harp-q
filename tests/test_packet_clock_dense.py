import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from replay_packet_clock import layer_spans,compare


class PacketClockDenseTests(unittest.TestCase):
    def test_layer_spans_keep_history_and_merge_only_adjacent_equal_prefixes(self):
        steps=[dict(columns=n,w6_layers=w) for n,w in [(8,[0]),(3,[1]),(1,[]),(1,[0])]]
        self.assertEqual(layer_spans(0,steps,13),[(0,8,3),(8,12,2),(12,13,3)])
        self.assertEqual(layer_spans(1,steps,13),[(0,8,2),(8,11,3),(11,13,2)])
        for bad in (steps[:-1],[dict(columns=13,w6_layers=[])],[dict(columns=8,w6_layers=[32]),*steps[1:]]):
            with self.assertRaises(ValueError):layer_spans(0,bad,13)

    def test_same_tokens_do_not_excuse_wrong_logits_or_changed_prompt_argmax(self):
        ref=np.zeros((3,32000),dtype=np.float32);ref[0,4]=1e-6
        actual=ref.copy();actual[1,0]=1e-5
        self.assertAlmostEqual(compare(ref,actual,2,[0,0]),1e-5)
        for bad in (np.full_like(ref,np.nan),ref+.02,actual[::-1].copy()):
            with self.assertRaises(ValueError):compare(ref,bad,2,[0,0])
