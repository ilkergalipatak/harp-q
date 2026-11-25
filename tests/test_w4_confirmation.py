import unittest
import numpy as np
from harpq.w4_confirmation import nearest_start, occurs, confirmation_gate


class ConfirmationTests(unittest.TestCase):
    def test_exact_gap_both_sides_and_deterministic_tie(self):
        # midpoint start is 118; both legal nearest starts are 118 +/- 100.
        self.assertEqual(nearest_start(0,300,[(147,154)]),18)
        self.assertEqual(nearest_start(0,300,[(0,54)]),118)
        self.assertEqual(nearest_start(0,300,[(0,55)]),119)
        with self.assertRaises(ValueError):nearest_start(0,300,[(0,300)])

    def test_content_check_includes_last_possible_start_and_checks_interior(self):
        stream=np.arange(100)
        self.assertTrue(occurs(stream,stream[-65:]))
        copy=stream[-65:].copy();copy[38]+=1
        self.assertFalse(occurs(stream,copy))

    def test_cluster_bootstrap_preserves_text_order_and_strict_wins(self):
        a=np.full((128,64),2.)
        b=a.copy();b[:96]-=.2
        r=confirmation_gate(a,b)
        self.assertEqual(r['wins'],96);self.assertTrue(r['pass'])
        self.assertAlmostEqual(r['mean_delta'],-.15)
        self.assertEqual(len(r['blocks']),32)
        self.assertTrue(np.allclose(r['blocks'][:24],-.2))
        self.assertTrue(np.allclose(r['blocks'][24:],0.))
        b[95]=a[95]
        self.assertFalse(confirmation_gate(a,b)['pass'])
        with self.assertRaises(ValueError):confirmation_gate(a[:32],b[:32])
