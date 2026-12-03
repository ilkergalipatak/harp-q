import unittest
import numpy as np
from harpq.middle_language import table, spans, pair_effect


class MiddleLanguage(unittest.TestCase):
    def test_prefill_and_shared_history_keep_original_position_boundaries(self):
        states=[v for a,b,v in spans() for _ in range(a,b)]
        self.assertEqual(states,[False]*18+[True]*4+[False]*2)
        self.assertEqual(states[15:24],[False]*3+[True]*4+[False]*2)

    def test_fixed_ids_do_not_retarget_groups_and_prior_is_all_middle(self):
        self.assertEqual(np.flatnonzero(table("split",{"split":{"group_ids":[13,14]}})).tolist(),[13,14])
        self.assertTrue(table("prior",{})[1::2].all())
        self.assertFalse(table("prior",{})[::2].any())
        with self.assertRaises(ValueError): table("dual",{"dual":{"group_ids":[1,1]}})

    def test_no_effect_on_exactly_equal_histories(self):
        x=np.ones((64,9))
        self.assertEqual(pair_effect(x,x),[0.,0.,0.,0.])
