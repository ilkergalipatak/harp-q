import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from extent_service import bind_extents, paired_ratios


class ExtentServiceTests(unittest.TestCase):
    def test_preserve_every_packet_even_when_totals_match(self):
        packets=[(0,0,20,4096,5),(0,4096,37,4096,6),(1,0,48,4096,7),(1,4096,50,4096,8)]
        groups=[(0,0,8192),(1,0,8192)]
        self.assertEqual(list(bind_extents(packets,groups)),[packets[:2],packets[2:]])
        for bad in (groups[::-1],groups[:1],[(0,0,12288),(1,4096,4096)],[(0,4096,8192),groups[1]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):list(bind_extents(packets,bad))

    def test_ratio_is_native_bandwidth_over_fio_and_every_pair_must_pass(self):
        # Native, fio / fio, native / native, fio / fio, native. Equal bytes per run.
        out=paired_ratios([100,80,75,100,100,74,82,100])
        self.assertEqual(out['ratios'],[.8,.75,.74,.82]); self.assertFalse(out['pass'])
        self.assertTrue(paired_ratios([100,75,75,100,100,75,75,100])['pass'])
        for bad in ([10], [0]*8, [float('nan')]*8):
            with self.assertRaises(ValueError):paired_ratios(bad)
