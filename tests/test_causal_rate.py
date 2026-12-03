import unittest
import numpy as np
from harpq.causal_rate import buy


class LayerCausal(unittest.TestCase):
    def test_future_signal_cannot_change_earlier_purchase(self):
        p=np.array([[2,2],[3,3],[2,2]])
        v=np.array([[1.,2.],[3.,4.],[5.,6.]])
        obs=v.copy();obs[0]=[99,98]
        changed=obs.copy();changed[1:]=999
        a=buy(p,v,obs,7);b=buy(p,v,changed,7)
        np.testing.assert_array_equal(a[0],[True,True])
        np.testing.assert_array_equal(a[0],b[0]);self.assertLessEqual(p[b].sum(),7)

    def test_constant_signals_match_exact_value_and_last_price(self):
        p=np.array([[3,3],[2,2]]);v=np.array([[1.,5.],[7.,6.]])
        a=buy(p,v,v,5)
        self.assertEqual(v[a].sum(),13.)
        self.assertFalse(buy(p,v,v,1).any())
        with self.assertRaises(ValueError):buy(p,v,np.full_like(v,np.nan),5)
