import unittest
import numpy as np

PROMPT = [264,24610,13,3840,1023,562,3191,333,396,27407,28723,4315,281,504,459,4085]
NATURAL = np.array([446,1,82,3,185,0,174,151,183,142,223,306,169,87,372,359,380,411,132,2,338,
    165,310,379,171,336,439,91,108,284,406,365,355,330,293,20,299,387,327,227,42,128,233,401,
    261,79,280,55,408,376,202,33,95,57,264,366,243,107,81], dtype='i8')


class Layer20InterventionTest(unittest.TestCase):
    def test_same_hook_only_touches_last_band_once_and_keeps_natural_rank(self):
        from harpq.mc1_layer20_intervention import Boundary
        for arm, last in [('sham',81), ('exchange',172)]:
            hook=Boundary(arm,PROMPT,4)
            with self.assertRaises(ValueError): hook.receipt()
            applied=hook.apply(8,20,NATURAL)
            np.testing.assert_array_equal(applied[:-1],NATURAL[:-1])
            self.assertEqual((int(applied[-1]),int(NATURAL[-1])),(last,81))
            self.assertEqual(hook.receipt()['applied_last'],last)
            with self.assertRaises(ValueError): hook.apply(8,20,NATURAL)

    def test_no_other_prompt_position_layer_or_rank_is_eligible(self):
        from harpq.mc1_layer20_intervention import Boundary
        for arm,p,h in [('other',PROMPT,4),('exchange',PROMPT[::-1],4),('exchange',PROMPT,3)]:
            with self.assertRaises(ValueError): Boundary(arm,p,h)
        hook=Boundary('exchange',PROMPT,4)
        for t,i,r in [(7,20,NATURAL),(8,21,NATURAL),(8,20,np.roll(NATURAL,1)),(8,20,NATURAL+65536)]:
            with self.assertRaises(ValueError): hook.apply(t,i,r)
