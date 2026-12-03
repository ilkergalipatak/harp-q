import unittest

from harpq.anchor_warm import admissions


class WarmAnchor(unittest.TestCase):
    def test_cold_reads_seed_only_purchased_frames_and_warm_cannot_exceed_cap(self):
        opts=[(0,1),(1,1),(0,1)]
        self.assertEqual(admissions(opts,[8192,4096]*3,8192,32768,24576),(1,3))
        with self.assertRaises(ValueError):admissions([(1,0)]*3,[8192,4096]*3,8192,32768,16384)
