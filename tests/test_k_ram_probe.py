import os
import unittest
import numpy as np


class RamProbeTest(unittest.TestCase):
    def test_balances_position_and_computes_promotion_from_paired_sweeps(self):
        from harpq.k_ram_probe import order,qualify
        runs=order()
        self.assertEqual(len(runs),8)
        for i in range(4):
            self.assertEqual(sorted(r[i] for r in runs),sorted(("read8","read16","dot8","dot16")*2))
        self.assertTrue(qualify([10]*8,[8]*8))
        self.assertFalse(qualify([10]*8,[7]*7+[11]))
        self.assertFalse(qualify([10]*8,[8.1]*8))

    @unittest.skipUnless(os.environ.get("HARPQ_K_SCAN_LIB"),"requires native Linux RAM probe")
    def test_every_byte_including_unaligned_last_word_is_observed(self):
        from harpq.k_ram_probe import scanner
        scan=scanner(os.environ["HARPQ_K_SCAN_LIB"])
        for n in (1,7,8,19,1025):
            data=np.arange(n+1,dtype="u1")[1:]
            padded=np.pad(data,(0,(-n)%8))
            want=int(np.bitwise_xor.reduce(padded.view("<u8")))
            for workers in (8,16):self.assertEqual(scan(data,workers),(want,workers))
