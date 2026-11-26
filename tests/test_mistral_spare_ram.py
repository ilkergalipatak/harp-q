import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mistral_spare_ram import estimate


class SpareRamTests(unittest.TestCase):
    def test_all_bases_first_then_only_verified_complete_second_packets(self):
        rows=[('a',0,96,96),('a',1,65,65),('b',0,62,62)]
        # One base in GPU, remaining bases cost 128+64 RAM bytes.
        self.assertEqual(estimate(rows,1,128)['residual_slots'],0)
        plan=estimate(rows,1,320)
        self.assertEqual((plan['ram_bases'],plan['base_ram_bytes'],plan['residual_slots'],
                          plan['residual_ram_bytes'],plan['aligned_read_credit']),(2,192,1,128,4096))
        self.assertEqual(plan,estimate(rows[::-1],1,320))
        self.assertEqual(estimate([('a',0,20,None)],1,256)['aligned_read_credit'],0)
        with self.assertRaises(ValueError):estimate(rows+rows[:1],1,320)
