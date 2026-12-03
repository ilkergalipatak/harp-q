from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_live_extents import check_calls, decision


class LiveAuditTest(unittest.TestCase):
    def test_equal_byte_total_with_gap_or_duplicate_is_not_proof(self):
        logical=[[-1,-1,0,4096],[0,0,0,4096],[1,0,4096,4096],[2,0,12288,4096]]
        ok=[[-1,0,4096],[0,0,8192],[0,12288,4096]]
        check_calls(logical,ok,"merged")
        for bad in ([*ok[:2],[0,8192,4096]],[ok[0],ok[1],ok[0]],list(reversed(ok))):
            with self.assertRaises(ValueError):
                check_calls(logical,bad,"merged")
        with self.assertRaises(ValueError):
            check_calls(logical,ok,"single")

    def test_opposite_order_pairs_must_both_pass(self):
        def times(values):
            return [[int(v*1e6)]*3 for v in values]
        r=decision(times([100,90,101,100]))
        self.assertFalse(r["keep_as_default"])
        self.assertEqual(r["gain_percent"],[10.0,-1.0])
        self.assertTrue(decision(times([100,94,95,100]))["keep_as_default"])
        with self.assertRaises(ValueError):
            decision([[1,2,3],[4,5,6],[7,8,9]])
