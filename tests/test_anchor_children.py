import itertools
import unittest
import numpy as np

from harpq.anchor_children import select


class AnchorChildren(unittest.TestCase):
    def test_base_catalog_and_different_child_sizes_constrain_optimum(self):
        costs=[(8192,4096),(8192,4096)]
        loss=np.array([[[8,4],[7,0]],[[5,7],[1,0]]],dtype=float)
        for pages in range(3,10):
            cap=pages*4096
            expected=min((sum(loss[i,p,q] for i,(p,q) in enumerate(ps)),bill,ps)
                         for ps in itertools.product(((0,0),(0,1),(1,0),(1,1)),repeat=2)
                         if (bill:=12288+sum(p*a+q*b for (p,q),(a,b) in zip(ps,costs)))<=cap)
            self.assertEqual(select(loss,costs,12288,cap),expected)
        with self.assertRaises(ValueError):select(loss,costs,12288,8192)
