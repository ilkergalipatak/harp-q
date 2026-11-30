import unittest
import numpy as np
from harpq.qcompact import limits,clock_summary,page_equivalence

class PackedControls(unittest.TestCase):
    def test_static_cache_is_charged_to_the_same_gpu_budget(self):
        g,r=limits("small","sparse")
        a,b=limits("small","static")
        self.assertEqual((g-a,r-b),(32*472*4096,0))
        with self.assertRaises(ValueError):limits("zero","static")
    def test_order_only_is_not_a_different_page_request(self):
        self.assertEqual(page_equivalence([1,2,6],[6,2,1]),(True,False))
        self.assertEqual(page_equivalence([1,2,6],[3,2,1]),(False,False))
        with self.assertRaises(ValueError):page_equivalence([1,1,6],[6,2,1])
    def test_clock_excludes_prompt_and_prices_wall_not_sum_of_subtimers(self):
        a=np.tile(np.arange(12)*1000000,(2,1))
        self.assertEqual(clock_summary(a)["mean_ms"],7.5)
        self.assertEqual(clock_summary(a)["n"],16)
    def test_last_step_page_credit_never_shares_page_ids_between_layers(self):
        from harpq.qcompact import prior_step_hits
        a=np.array([[[0,1],[5,6]],[[5,6],[1,0]],[[6,3],[0,7]]])
        self.assertEqual(prior_step_hits(a),[0,0,2])
        with self.assertRaises(ValueError):prior_step_hits(np.array([[[0,0]]]))
    def test_gap_bound_buys_shortest_unselected_gaps_not_longest(self):
        from harpq.qcompact import extent_floor
        # 5 requested pages, 4 natural runs, spare 1 page under the 1.2x cap.
        self.assertEqual(extent_floor([3,0,1,6,8]),(4,3,6))
        self.assertEqual(extent_floor([3,2,1,0,4]),(1,1,5))
        with self.assertRaises(ValueError):extent_floor([0,0])
