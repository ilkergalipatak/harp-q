import unittest
import numpy as np
from harpq.funded_live import routing_slots, physical_exceptions, compare_logits


class LiveTests(unittest.TestCase):
    def test_teacher_forcing_does_not_hide_wrong_greedy_token(self):
        ref = np.tile(np.arange(12, dtype='f4'), (19, 1))
        ids = [0]*16 + [11]*3
        self.assertTrue(compare_logits(ref, ref, ids, [11]*4)['pass'])
        y = ref.copy()
        y[18, 0] = 100.
        self.assertFalse(compare_logits(y, ref, ids, [11]*3+[0])['pass'])
        with self.assertRaises(ValueError):
            compare_logits(ref, ref, [0]*19, [11]*4)
        y[0, 0] = np.nan
        with self.assertRaises(ValueError):
            compare_logits(y, ref, ids, [11]*4)

    def test_compact_routing_with_atomic_fallback(self):
        picked = list(range(2, 25))
        slots = routing_slots(picked, [2, 5, 24])
        self.assertEqual(slots.dtype, np.int16)
        self.assertEqual(slots[[2, 3, 5, 24]].tolist(), [0, -1, 1, 2])
        self.assertEqual(np.count_nonzero(slots >= 0), 3)
        self.assertTrue((routing_slots(picked, []) == -1).all())
        for bad, ok in [(picked[::-1], []), (picked[:-1], []), (picked, [25]), (picked, [2, 2])]:
            with self.assertRaises(ValueError):
                routing_slots(bad, ok)

    def test_exception_in_original_coordinates(self):
        p = np.array([1, 3, 0, 2])
        i, v = physical_exceptions(np.array([0, 1, 4, 7]), np.array([6, 7, 8, 9], '<u2'), p, 2)
        self.assertEqual(i.tolist(), [0, 2, 5, 6])
        self.assertEqual(v.tolist(), [7, 6, 9, 8])
        with self.assertRaises(ValueError):
            physical_exceptions(np.array([8]), np.array([9], '<u2'), p, 2)
