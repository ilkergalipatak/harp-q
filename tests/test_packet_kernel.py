import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from check_packet_kernel import check_kernels,paired


class PacketKernelTests(unittest.TestCase):
    def test_no_partial_dispatch_or_changed_launch_geometry(self):
        row=('CanonicalPacketKernel',128,1,1,256,1,1,1,2,9,400,800)
        self.assertEqual(check_kernels([row],True,400),800)
        for rows,n in [([row],399),([row[:2]+(2,)+row[3:]],400),
                       ([row,('ProgressiveGemvKernel',*row[1:])],800),
                       ([row,row[:7]+(0,2,9,400,800)],800)]:
            with self.assertRaises(ValueError):check_kernels(rows,True,n)
        with self.assertRaises(ValueError):check_kernels([row],False,400)

    def test_pair_reversal_and_no_averaging_away_a_regression(self):
        series=[('generic',10),('canonical',8),('canonical',11),('generic',10)]
        r=paired(series,.05)
        self.assertEqual(r['both_pass'],False)
        self.assertAlmostEqual(r['reductions'][0],.2)
        with self.assertRaises(ValueError):paired(series[::-1][:3],.05)
