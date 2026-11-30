import unittest
import numpy as np
from harpq.wmt_chrf import stats, score, paired_chrf


class ChrFTests(unittest.TestCase):
    def test_hand_calculation_and_character_settings(self):
        self.assertAlmostEqual(score(stats("abc","abd")),100*(2/3+1/2)/3)
        # Recall = 1; precision is the unweighted mean of 3/6, 2/5, 1/4.
        self.assertAlmostEqual(score(stats("abcdef","abc")),11500/152)
        self.assertAlmostEqual(score(stats("ß\nÀ b","ßÀb")),100.)
        self.assertLess(score(stats("Äpfel","äpfel")),100.)
        self.assertEqual(score(stats("","abc")),0.)
        np.testing.assert_array_equal(stats("abcdef","ab")[2],[0,0,0])

    def test_document_pairing_and_corpus_not_mean_of_segments(self):
        a=[stats("foo","foo"),stats("abcdefgh","zzzzzzzz"),stats("xx","xx")]
        b=[stats("xxx","foo"),a[1],a[2]]
        docs=["x","x","y"]
        self.assertNotAlmostEqual(score(np.sum(a,0)),np.mean([score(x) for x in a]))
        x=paired_chrf(docs,a,b)
        self.assertEqual(x["lower95"],0.)
        self.assertAlmostEqual(x["difference"],score(np.sum(a,0))-score(np.sum(b,0)))
        self.assertEqual(x,paired_chrf(docs,a,b))
