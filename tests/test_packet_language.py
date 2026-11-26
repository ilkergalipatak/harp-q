import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_packet_language import history_metrics,shared_decisions


class PacketLanguageTests(unittest.TestCase):
    def test_known_prompt_targets_exclude_bos_and_generated_ids(self):
        q=np.zeros((4,32000),dtype='f4');q[0,7]=5;q[1,8]=7;q[2,6]=3;q[3,2]=1
        orig=q.copy();orig[2,9]=5
        report=history_metrics([1,7,8],[6,2],q,orig,1)
        self.assertEqual(report['prompt_targets'],2)
        expected=np.log1p(31999*np.exp(-np.array([5.,7.]))).mean()
        self.assertAlmostEqual(report['native_prompt_nll'],expected)
        self.assertEqual(report['native_prompt_nll'],report['original_prompt_nll'])
        self.assertEqual(report['own']['matches'],1)
        self.assertEqual(report['shared']['matches'],0)
        for bad in ([6],[7,2],[2,6]):
            with self.assertRaises(ValueError):history_metrics([1,7,8],bad,q,orig,1)

    def test_first_different_choice_still_has_common_context_but_later_choices_do_not(self):
        a=np.zeros((4,32000),dtype='f4');b=a.copy();b[-1,0]=1.
        self.assertEqual(shared_decisions([1,3],[7,8,2],[7,9,2],a,b),2)
        self.assertEqual(shared_decisions([1,3],[7,8,2],[7,8,2],a,a),3)
        b[2,0]=1.
        with self.assertRaises(ValueError):shared_decisions([1,3],[7,8,2],[7,9,2],a,b)
