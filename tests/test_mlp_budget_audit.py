import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_mlp_budget import recount


class BudgetAuditTests(unittest.TestCase):
    def test_real_labels_ties_and_non_sentinel_tail_are_distinct(self):
        teacher=np.array([[[5,5,0,0],[5,4,1,0],[5,4,1,0]]],dtype='f4')
        scores=np.array([[[0,1,0,0],[0,0,1,0],[0,0,0,1]]],dtype='f4')
        labels=np.array([[1,0,3]],dtype='i8')
        windows,matches,tail,extra,sentinel=recount(scores,teacher,labels,cutoff=3,marker=2)
        self.assertEqual((matches,tail,extra,sentinel),(0,2,1,1))
        self.assertAlmostEqual(windows[0],np.log(3+np.e)-2/3)
        with self.assertRaises(ValueError):recount(scores,teacher,labels-5,cutoff=3,marker=2)
