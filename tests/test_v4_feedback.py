import unittest
import numpy as np
from harpq.v4_feedback import encode_reference,screen,crossfit,remaining_stripes,confirm_assignment


class Feedback(unittest.TestCase):
    def test_compensates_conditional_minimum_with_same_dictionary_and_scales(self):
        # Four-coordinate words, strong cross-word correlation on coordinate zero.
        h=np.eye(8);h[0,4]=h[4,0]=.9
        w=np.array([[.40,0,0,0,.25,0,0,0]])
        cb=np.array([[0.,0,0,0],[1.,0,0,0]])
        sc=np.ones((1,2))
        a=encode_reference(w,sc,cb,h,True);b=encode_reference(w,sc,cb,h,False)
        self.assertEqual(a.tolist(),[[0,1]]);self.assertEqual(b.tolist(),[[0,0]])
        q=cb[a].reshape(1,8);self.assertLess(((w-q)@h@(w-q).T).item(),(w@h@w.T).item())
        np.testing.assert_array_equal(encode_reference(w,sc,cb,np.eye(8),True),b)
        with self.assertRaises(ValueError):encode_reference(w,sc,cb,-h,True)

    def test_w2_win_does_not_overrule_damaged_w4_or_a_bad_half(self):
        e=np.ones((32,32,2,3));e[:,:,0,2]=.9
        self.assertTrue(screen(e)['advance'])
        e[:,16:24,1,2]=1.03;self.assertFalse(screen(e)['advance'])
        e[:,16:24,1,2]=1.;e[:,24:,0,2]=.96;self.assertFalse(screen(e)['advance'])
        with self.assertRaises(ValueError):screen(e[:,:,:1])

    def test_reverse_fold_must_score_preceding_histories_and_use_same_stock(self):
        left=np.ones((32,32,2,3));left[:,:,0,2]=.9;right=left.copy();dense=left.copy();dense[:,:,0,2]=1.01
        self.assertTrue(crossfit(left,right,dense)['advance'])
        right[:,:8,0,2]=1.01
        self.assertFalse(crossfit(left,right,dense)['advance'])
        right[:,:8,0,0]=2
        with self.assertRaises(ValueError):crossfit(left,right,dense)

    def test_confirmation_excludes_every_explored_weight_stripe_and_checks_both_stages(self):
        bands=remaining_stripes();self.assertEqual(len(set(bands)),96)
        self.assertTrue(set(bands).isdisjoint([0,7,16,23,32,39,48,55,64,71,80,87,96,103,110,111]))
        a=np.ones((32,32,2,2));a[:,:,0,1]=.93
        self.assertTrue(confirm_assignment(a,a)['advance'])
        b=a.copy();b[:,:8,1,1]=1.03
        self.assertFalse(confirm_assignment(a,b)['advance'])
