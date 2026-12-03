import unittest
import numpy as np
from harpq.middle_demand import check_reads


class MiddleDemand(unittest.TestCase):
    def test_one_choice_per_two_groups_respects_source_ordinals(self):
        mask=np.array([[False,True],[True,False]])
        trace=[(0,0),(0,1),(1,0),(1,1),(1,2),(2,0),(3,0),(2,1)]
        self.assertEqual(check_reads(mask,trace),[4,3,1])
        for bad in (trace[:-1],trace[:-1]+[(3,1)],trace+[(0,2)],trace[1:]+trace[:1]):
            with self.assertRaises(ValueError): check_reads(mask,bad)
