import unittest
import numpy as np
from harpq.v4_quality_partition import partition


class PartitionTest(unittest.TestCase):
    def test_exhaustive_signed_loss_not_fraction_of_absolute_loss(self):
        a=np.array([1,2,0,9,0]);b=np.array([1,1,3,9,8]);y=np.array([1,2,3,1,1])
        r=partition(a,b,y,np.array([-3,2,-1,7,3.]))
        self.assertEqual([v['n'] for v in r.values()],[1]*5)
        self.assertEqual([v['sum'] for v in r.values()],[-3.,2.,-1.,7.,3.])
        with self.assertRaises(ValueError):partition(a,b,y[:3],np.zeros(5))
        with self.assertRaises(ValueError):partition(a,b,y,np.full(5,np.nan))
