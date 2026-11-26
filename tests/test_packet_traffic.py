import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_packet_traffic import account


class PacketTrafficTests(unittest.TestCase):
    def test_no_dropped_or_added_transfer_in_a_claimed_kernel_speedup(self):
        rows=[(139284,26624,140),(261140,2048,165),(226324,2048,190),(1048576,250,200),(16384,1,30)]
        report=account(rows)
        self.assertEqual(report['total_bytes'],4968783872)
        self.assertEqual(report['packet_copies'],30720)
        self.assertEqual(report['packet_h2d_ns'],495)
        for bad in [rows[:-1],rows+[rows[0]],[(139284,26623,140),*rows[1:]],
                    rows+[(4,1,1)],[*rows[:-1],(16384,1,0)]]:
            with self.assertRaises(ValueError):account(bad)
