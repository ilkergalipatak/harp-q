import unittest
import numpy as np
from harpq.v4_role_strata import endpoints, nominate,depth_role,DEPTH,concentration,up_transfer


class StrataTest(unittest.TestCase):
    def test_depth_purchase_conserves_real_w4_leaves(self):
        for arm in ('base','late','early'):
            q=np.array([up_transfer(arm,i)[0] for i in range(32)])
            self.assertEqual(q.sum(0).tolist(),[640,1920,384,0])
            self.assertEqual(set(q[:,0]),{20} if arm=='base' else {12,28})
        self.assertEqual(up_transfer('late',0),up_transfer('early',31))
        with self.assertRaises(ValueError):up_transfer('best',12)
    def test_depth_intervention_only_affects_assigned_layers(self):
        for j,arm in enumerate(DEPTH):
            self.assertEqual([i for i in range(32) if depth_role(arm,i)=='up-unpaid'],list(range(8*j,8*j+8)))
        with self.assertRaises(ValueError):depth_role('base',32)
        base=np.ones(64);whole=base-.04;loss={k:base.copy() for k in DEPTH}
        loss[DEPTH[1]]-=.021
        self.assertEqual(concentration(base,whole,loss)['choice'],DEPTH[1])
        loss[DEPTH[1]][:32]+=.02
        self.assertIsNone(concentration(base,whole,loss)['choice'])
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
