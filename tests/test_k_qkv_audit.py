from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_k_qkv import group_bill


class GroupLedgerTests(unittest.TestCase):
    def test_single_input_but_sum_of_all_outputs_and_no_missing_matrices(self):
        keys=["q","k","v"];idx={k:{"shape":[r,4096]} for k,r in zip(keys,[4096,1024,1024])}
        good=[keys,16384,24576,12,34,5]
        self.assertEqual(group_bill([good],[keys],idx),[1,16384,24576,12,34,5])
        for c in ([keys,49152,*good[2:]], [keys[::-1],*good[1:]], [keys,*good[1:3],0,4,5]):
            with self.assertRaises(ValueError):group_bill([c],[keys],idx)
        with self.assertRaises(ValueError):group_bill([], [keys],idx)
