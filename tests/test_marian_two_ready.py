import unittest
from harpq.marian_two_ready import replay_pair
from harpq.marian_band_cache import FRAME_PAIR as F,CODE as H


class MarianTwoReady(unittest.TestCase):
    def test_duplicate_is_used_by_both_and_tail_only_by_survivor(self):
        a=bytes([0]*6+[1]*6);b=bytes([0]*6)
        row=replay_pair(a,b,"narrow")
        self.assertEqual((row["coactive"],row["shared"],row["solo"]),(6,6,6))
        self.assertEqual(row["paired"],[12*F,12*H])
        self.assertEqual(row["serial"],[12*F,18*H])  # second 0 survives in RAM, not GPU

    def test_overlap_absence_does_not_imply_no_cost(self):
        a=bytes([0]*18);b=bytes([1]*18)
        r=replay_pair(a,b,"narrow")
        self.assertEqual(r["serial"],[12*F,12*H])
        self.assertEqual(r["paired"],[12*F,36*H])
        self.assertEqual(r["shared"],0)
        with self.assertRaises(ValueError):replay_pair(a,b[:-1],"narrow")
