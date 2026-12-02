import unittest

import numpy as np

from harpq.pair_stripe import choose, hold, planes, rebuild, entry, open_pair, body_sizes


class PairStripeTest(unittest.TestCase):
    def test_frozen_choice_and_equal_count_negative_control(self):
        fit=np.full((32,2,112),8.);fit[:,1,0]=1
        mask=choose(fit);self.assertTrue(mask[:,0].all());self.assertEqual(mask.sum(),32)
        held=fit.copy();held[:,1,1:]=9
        x=hold(held,mask)
        self.assertLess(x['selected'],x['up_low'])
        self.assertGreater(x['rolled'],x['selected'])
        self.assertTrue(np.array_equal(mask,choose(fit)))

    def test_exact_residual_and_executable_missing_stage(self):
        rng=np.random.default_rng(2);q4=rng.integers(256,size=(11,144),dtype='u1')
        q2=rng.bytes(11*84)
        high,low=planes(q4);p=q2+high
        rec=entry(True,p,low)
        b,coarse,a=open_pair(rec,p,None)
        self.assertTrue(b);self.assertEqual(a,q2)
        self.assertTrue(np.array_equal(coarse[:,:16],q4[:,:16]))
        self.assertTrue(np.array_equal(coarse[:,16:],(q4[:,16:]&0xcc)|0x11))
        self.assertTrue(np.array_equal(open_pair(rec,p,low)[1],q4))
        with self.assertRaises(ValueError):open_pair(rec,p,bytes(len(low)))
        with self.assertRaises(ValueError):open_pair(rec,bytes(len(p)),low)
        with self.assertRaises(ValueError):rebuild(high,low[:-1])
        self.assertEqual(body_sizes(2048),(82*4096,32*4096))
