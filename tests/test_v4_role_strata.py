import unittest
import numpy as np
from harpq.v4_role_strata import endpoints, nominate


class StrataTest(unittest.TestCase):
    def test_partial_role_and_unrelated_weights(self):
        w=list(range(4))
        self.assertEqual(endpoints('down-unpaid','down',w,9),[9,1,2,3])
        self.assertEqual(endpoints('down-paid','down',w,9),[0,9,9,9])
        self.assertIs(endpoints('up-paid','down',w,9),w)
        self.assertEqual(endpoints('both','up',w[:2],9),[9,9])
        with self.assertRaises(ValueError):endpoints('other','up',w,9)

    def test_no_nomination_on_flat_or_one_sided_windows(self):
        keys=['up-unpaid','up-paid','down-unpaid','down-paid'];base=np.ones(64)
        d={k:base.copy() for k in keys}
        d['up-unpaid'][:32]-=.8
        self.assertIsNone(nominate(base,d)['choice'])
        d['down-paid']-=.02
        self.assertEqual(nominate(base,d)['choice'],'down-paid')
