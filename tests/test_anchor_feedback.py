import unittest
import numpy as np
from harpq.anchor_feedback import Feedback, comparable


class AnchorFeedback(unittest.TestCase):
    def test_own_token_is_consumed_and_original_ids_untouched(self):
        x=np.arange(64*64,dtype='<i8').reshape(64,64)
        f=Feedback(x,1)
        self.assertEqual(f.step(0,91),(None,91))
        self.assertEqual(f.ids[1,16],91);self.assertEqual(x[1,16],80)
        self.assertEqual(f.step(1,51),(91,51))
        f.ids[1,17]=11
        with self.assertRaises(ValueError):f.step(2,7)
    def test_identical_context_ends_after_first_different_prediction(self):
        self.assertEqual(comparable([1,2,3],[1,0,3]),(1,2))
        self.assertEqual(comparable([1,2],[1,2]),(2,2))
