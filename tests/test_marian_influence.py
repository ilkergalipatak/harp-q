import unittest
import numpy as np
from harpq.marian_influence import influence
from harpq.wmt_chrf import stats


class InfluenceTests(unittest.TestCase):
    def test_drops_whole_documents_and_weights_tokens_not_segments(self):
        docs=["A","A","B","C"];good=stats("abcdef","abcdef");bad=stats("qwerty","abcdef")
        a=[good,good,bad,bad];b=[bad,bad,good,good]
        report=influence(docs,[1,9,5,5],[0,0,6,6],[2,18,5,5],a,b)
        self.assertEqual(report["documents"],3)
        self.assertAlmostEqual(report["delta_nll"][1],.2)
        self.assertAlmostEqual(report["delta_nll"][0],-19/15)
        self.assertLess(report["delta_chrf2"][0],0);self.assertGreater(report["delta_chrf2"][1],0)
        self.assertEqual(report["direction_wins"],2)
        self.assertLess(report["static_gate"],3)
        with self.assertRaises(ValueError):influence(["A"]*4,[1]*4,[1]*4,[2]*4,a,b)
