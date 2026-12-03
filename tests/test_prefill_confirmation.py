import unittest
import numpy as np


class PrefillConfirmationTest(unittest.TestCase):
    def test_freezes_all_rows_once_and_counterbalances_every_block_without_scores(self):
        from harpq.prefill_confirmation import freeze
        ids=np.arange(64*64,dtype='<i8').reshape(64,64)
        plan=freeze(ids);self.assertEqual([v[0] for v in plan['inputs']],list(range(48,64)))
        jobs=plan['jobs'];self.assertEqual(len(set(map(tuple,jobs))),48)
        for b in range(8):
            order=[[m for p,k,m in jobs if (p,k)==(period,b)] for period in (0,1)]
            self.assertEqual(set(order[0]),{'base','serial','early'})
            self.assertEqual(order[0],order[1][::-1])
        ids[50,:16]=ids[12,:16]
        with self.assertRaises(ValueError):freeze(ids)
