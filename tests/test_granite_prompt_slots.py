import unittest
import sys
from pathlib import Path
import numpy as np

from harpq.granite_prompt_slots import bill, prompt_slots, passes
from harpq.granite_rtn_wire import projection_bill


class PromptSlotsTests(unittest.TestCase):
    def setUp(self):
        self.order=np.tile(np.arange(32),(24,1))
        self.routes=np.tile(np.arange(2,10),(64,24,1))
        self.f,self.h=np.sum([projection_bill(p,3) for p in ("input","output")],axis=0)
        high=np.sum([projection_bill(p,4) for p in ("input","output")],axis=0)
        self.cold=np.array([8,6*self.f+2*high[0],6*self.h+2*high[1]])*24

    def test_prefill_only_and_prior_breaks_count_ties(self):
        order=self.order[:,::-1]
        tiers=prompt_slots(self.routes[:16],order,1)
        self.assertTrue(np.all(tiers[:,9]==1))
        self.assertTrue(np.all(tiers[:,7:9]==2))
        self.assertEqual(np.count_nonzero(tiers),3*24)
        with self.assertRaises(ValueError):prompt_slots(self.routes,order,1)

    def test_changed_tier_loses_fill_and_optional_suffix_is_never_free(self):
        fixed=bill(self.routes,self.order,1,"fixed")
        actual=bill(self.routes,self.order,1,"prompt")
        optimistic=bill(self.routes,self.order,1,"optimistic")
        np.testing.assert_array_equal(fixed[:16],actual[:16])
        np.testing.assert_array_equal(actual[16],self.cold)
        # Expert 2 moved from RAM to GPU, 3 and 4 were cold. By the next
        # step all three prefixes hit, but both upgraded experts still read.
        expected=self.cold-np.array([1,3*self.f,self.h])*24
        np.testing.assert_array_equal(actual[17],expected)
        np.testing.assert_array_equal(optimistic[16],expected)
        # Fixed map: expert 2 held its RAM slot, so only file bytes drop.
        np.testing.assert_array_equal(fixed[16],self.cold-[0,24*self.f,0])

    def test_unchanged_occupied_tiers_survive_the_boundary(self):
        routes=np.tile(np.arange(8),(64,24,1))
        np.testing.assert_array_equal(bill(routes,self.order,2,"fixed"),bill(routes,self.order,2,"prompt"))

    def test_bad_expert_or_duplicate_rejected_before_indexing(self):
        for bad in (-1,32,3):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                x=self.routes.copy();x[63,23,0]=bad;bill(x,self.order,1,"prompt")

    def test_gate_requires_five_percent_h2d_nonincrease_and_six_wins(self):
        old=np.tile([10,100,90],(8,1)); new=old.copy();new[:,1]=95
        self.assertTrue(passes(old,new))
        new[0,2]+=1;self.assertFalse(passes(old,new))
        new=old.copy();new[:5,1]=75;self.assertFalse(passes(old,new))
        new[:,1]=96;self.assertFalse(passes(old,new))

    def test_measured_paired_calls_count_experts_not_projections(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
        from screen_granite_prompt_slots import measured
        a=np.zeros((2,8,2,8),dtype="i8")
        a[0,3,:,5:7]=[[10,5],[7,6]]
        a[1,4,0,6]=9
        np.testing.assert_array_equal(measured(a),[1,17,20])
