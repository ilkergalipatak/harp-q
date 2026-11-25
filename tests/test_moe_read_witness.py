import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_mixtral_traffic import verify_trace


class MoEReadWitnessTests(unittest.TestCase):
    plan=[('harpq_moe_begin',3,3),('harpq_extent',17,203,0,4096),('harpq_moe_end',3,3)]
    ok=['harpq_moe_begin 3 3','harpq_extent 17 203 0 4096','harpq_moe_end 3 3']

    def test_exact_expert_packet_inside_decode_window(self):
        self.assertEqual(verify_trace(['library warning',*self.ok],iter(self.plan)),None)

    def test_same_length_wrong_expert_offset_or_window_is_not_parity(self):
        for text in ([self.ok[0],self.ok[1].replace('203','204'),self.ok[2]],
                     [self.ok[0],self.ok[1].replace(' 0 ',' 4096 '),self.ok[2]],
                     self.ok[1:],self.ok+[self.ok[1]],self.ok[:1]+self.ok[2:],
                     [self.ok[0].replace('3 3','3 0'),*self.ok[1:]],
                     [self.ok[0],'harpq_readv 17 203 0 4096',self.ok[2]]):
            with self.subTest(text=text),self.assertRaises(ValueError):verify_trace(text,iter(self.plan))
