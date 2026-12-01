import math
import unittest
import numpy as np


class Deployment32(unittest.TestCase):
    def test_separate_sentinel_and_complete_stratified_schedule(self):
        from harpq.mc1_deployment32 import cases
        self.assertEqual(cases('sentinel'),[('g2-check-play','play',64)])
        rows=cases('panel')
        self.assertEqual(len(set(t for t,*_ in rows)),64)
        for key in ('wiki','play'):
            self.assertEqual([i for _,k,i in rows if k==key],list(range(7,512,16)))
        with self.assertRaises(ValueError):cases('partial')

    def test_block_upper_bound_uses_eight_units_not_512_targets(self):
        from harpq.mc1_deployment32 import decision
        rows=np.repeat([-1.,1.],16)
        result=decision(rows)
        self.assertEqual(result['mean'],0)
        self.assertEqual(result['upper'],.5)
        self.assertFalse(result['pass'])
        self.assertTrue(decision(np.full(32,math.log1p(.009)))['pass'])
        for bad in (rows[:-1],np.full(32,np.nan)):
            with self.assertRaises(ValueError):decision(bad)

    def test_external_second_pass_reverses_all_requests_without_reassigning_targets(self):
        from harpq.mc1_deployment32 import groups
        batches=groups()
        self.assertEqual([v[0] for v in batches[:8]],[False]*8)
        first=[item for _,_,items in batches[:8] for item in items]
        second=[item for _,_,items in batches[8:] for item in items]
        self.assertEqual(len(set(first)),64)
        self.assertEqual(len(batches),16)
        self.assertTrue(all(len(items)==8 for _,_,items in batches))
        self.assertEqual(first[::-1],second)
