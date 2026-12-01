import unittest
import numpy as np

class FinalBlockLanguage(unittest.TestCase):
    def test_improvement_and_absolute_language_margin_are_separate_gates(self):
        from harpq.granite_last_language import compare
        ref=np.full((64,64),3.0);base=ref+.02
        for shift,expected in ((.005,True),(.015,False),(.03,False)):
            v=compare(ref+shift,base,ref)
            self.assertEqual(v["passes"],expected)
            self.assertAlmostEqual(v["ppl"],np.exp(3+shift))
