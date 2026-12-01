import itertools
import unittest
import numpy as np
from harpq.granite_prompt_slots import bill
from harpq.granite_retained_suffix import charge,suffix_bill


class RetainedSuffix(unittest.TestCase):
    def setUp(self):
        self.order=np.tile(np.arange(32),(24,1))
        self.ids=np.tile(np.arange(8),(64,24,1))

    def test_cold_reads_and_residual_dependency(self):
        self.assertEqual(charge(),(1277952,929791))
        x=self.ids.copy();x[0]=[6,7,0,1,2,3,4,5]
        old=bill(x,self.order,1,'fixed');new=suffix_bill(x,self.order,1)
        # First demand for 0/1 is W6 only: cannot serve either W8 suffix at step 1.
        np.testing.assert_array_equal(old[0],new[0]);np.testing.assert_array_equal(old[:,2],new[:,2])
        self.assertEqual(new[1,1]-old[1,1],24*1474560)
        self.assertEqual(new[2,1]-old[2,1],24*(1474560-2*458752))
        self.assertEqual(new[2,0]-old[2,0],-24)

    def test_absent_donor_can_make_tail_retention_help(self):
        x=self.ids.copy();x[:,:,2]=8
        old=bill(x,self.order,1,'fixed');new=suffix_bill(x,self.order,1)
        self.assertEqual(old[1,1]-new[1,1],24*2*458752)
        np.testing.assert_array_equal(old[:,2],new[:,2])
        y=x.copy();y[16:]=np.flip(y[16:],axis=2)
        np.testing.assert_array_equal(new[:16],suffix_bill(y,self.order,1)[:16])

    def test_oracle_floor_equals_best_feasible_static_pair_with_free_init(self):
        x=self.ids.copy()
        for t in range(16,64):x[t]=np.roll(np.arange(8),t%5)
        counts=np.bincount(x[16:,0,:2].ravel(),minlength=32)
        best=max(sum(counts[list(pair)]) for pair in itertools.combinations(range(5),2))
        # Wide: IDs 0..4 still have parents. Eight experts selected per step.
        no_tail=(8*1474560+2*458752-5*1474560)*48*24
        bound=suffix_bill(x,self.order,2,oracle=True)[16:,1].sum()
        self.assertEqual(bound,no_tail-best*458752*24)
        self.assertLessEqual(bound,suffix_bill(x,self.order,2)[16:,1].sum())
