import unittest
import numpy as np
from harpq.generation_quality import conditional_choices


class ConditionalChoiceTests(unittest.TestCase):
    def test_choices_after_first_difference_are_conditioned_on_native_history(self):
        q=np.array([[0,3,0,0],[0,0,0,4],[0,0,2,0]],dtype=np.float32)
        orig=np.array([[0,3,0,0],[3,3,0,3],[0,0,2,0]],dtype=np.float32)
        s=conditional_choices(q,orig,[1,3,2])
        self.assertEqual((s['matches'],s['first_different_token'],s['original_ranks']),(2,2,[1,3,1]))
        self.assertEqual(s['original_choices'],[1,0,2])
        self.assertGreater(s['mean_kl_original_to_quantized_nats'],0)
        self.assertIsNone(conditional_choices(q,q,[1,3,2])['first_different_token'])
        with self.assertRaises(ValueError):conditional_choices(q,orig,[1,0,2])
