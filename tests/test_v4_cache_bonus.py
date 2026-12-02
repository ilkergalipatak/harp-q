import unittest
import numpy as np
from harpq.v4_cache_bonus import choose


class BonusTest(unittest.TestCase):
    def test_only_prior_window_local_hits_and_current_ancestors(self):
        ranks=np.tile(np.arange(7,dtype='u1'),(2,3,1))
        ranks[0,1]=[4,5,2,3,0,1,6];ranks[0,2]=[6,1,0,4,2,3,5]
        hot=np.array([1,0,0,0,1,0,0],bool)
        allowed=np.ones_like(ranks,bool);allowed[0,2,0]=False
        active,miss,bonus=choose(ranks,2,hot,allowed,limit=1)
        self.assertTrue(bonus[0,1,0]);self.assertTrue(bonus[0,2,4])
        self.assertFalse(bonus[1].any());self.assertFalse(bonus[:,0].any())
        self.assertTrue(miss[0,0,0]);self.assertFalse(miss[0,1,0])
        self.assertEqual(active[0,2].sum(),3)
        with self.assertRaises(ValueError):choose(ranks[:,:,:3],2,hot,allowed)
