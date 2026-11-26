import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from check_wide_trained import score


class WideTrainedTests(unittest.TestCase):
    def test_trained_trace_only_uses_wide_on_aligned_w4(self):
        from check_wide_trained import trace_kernels
        rows=[('ProgressiveGemvKernel',4096,1,1,256,1,1,0,1,2)]*8
        candidate=('WideResidentW4Kernel',1024,1,1,256,1,1,0,1,2)
        with self.assertRaises(ValueError):trace_kernels(rows,4096)
        rows[2]=candidate;self.assertIsNone(trace_kernels(rows,4096))
        for bad in (rows[:-1],rows[::-1],rows[:3]+[candidate]+rows[4:],
                    rows[:2]+[(candidate[0],2048,*candidate[2:])]+rows[3:]):
            with self.assertRaises(ValueError):trace_kernels(bad,4096)

    def test_all_prefixes_both_gpu_paths_and_real_w4_must_agree(self):
        gold=np.arange(12,dtype=np.float32).reshape(4,3)
        actual=np.repeat(gold[:,None,:],2,axis=1)
        self.assertEqual(score(actual,gold,gold[1])['dense_max_abs'],[0.]*4)
        for p in range(4):
            bad=actual.copy();bad[p,0,1]=np.nextafter(bad[p,0,1],np.float32(0))
            with self.assertRaises(ValueError):score(bad,gold,gold[1])
        for bad in (actual+.01,actual*np.float32(np.nan),actual[:-1]):
            with self.assertRaises(ValueError):score(bad,gold,gold[1])
        with self.assertRaises(ValueError):score(actual,gold,gold[1]+.01)
