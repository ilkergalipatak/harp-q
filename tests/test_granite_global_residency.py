import itertools
import unittest
import numpy as np
from harpq.granite_global_residency import knapsack,hit_counts,fit,layout_steps


class GlobalResidency(unittest.TestCase):
    def test_hindsight_charges_first_demand_and_gives_no_free_prefix(self):
        from harpq.granite_global_residency import optimal_file
        x=np.tile(np.arange(8),(1,64,24,1));x[0,16:]=np.arange(8,16)
        order=np.tile(np.arange(32),(24,1));rows=optimal_file(x,order,1)
        # The first new suffix and prefix each need fetching even with perfect foresight.
        cold=24*48*(8*1474560+2*458752)
        total=cold-rows[0]
        self.assertGreater(total,0)
        self.assertEqual(total%47,0)
    def test_exact_multiple_choice_against_exhaustion_and_ties(self):
        items=[[(0,0),(3,5),(4,6)],[(0,0),(2,4),(3,7)],[(0,0),(1,3)]]
        for cap in range(11):
            best=max(sum(v for _,v in xs) for xs in itertools.product(*items) if sum(c for c,_ in xs)<=cap)
            chosen,score=knapsack(items,cap);cost=sum(row[i][0] for row,i in zip(items,chosen))
            self.assertLessEqual(cost,cap);self.assertEqual(score,best)
            self.assertEqual(score,sum(row[i][1] for row,i in zip(items,chosen)))
        self.assertEqual(knapsack([[(0,0),(2,4),(3,4)]],3)[0],[1])
    def test_count_after_prefill_not_all_selections(self):
        x=np.tile(np.arange(8),(1,64,24,1));x[0,16:]=[8,2,1,3,4,5,6,7]
        p,s=hit_counts(x)
        self.assertEqual(p[0,8],47);self.assertEqual(s[0,8],47)
        self.assertEqual(p[0,2],48);self.assertEqual(s[0,2],47)
        self.assertEqual(p[0,1],48);self.assertEqual(s[0,1],0)
    def test_global_layout_chooses_tails_only_with_a_parent_and_bounds_memory(self):
        x=np.tile(np.arange(8),(64,24,1));order=np.tile(np.arange(32),(24,1))
        p=np.zeros((24,32),dtype='i8');s=p.copy();p[0,:10]=50;s[0,:10]=40
        dest,tails,best,charged=fit(p,s,order,1,True)
        self.assertTrue(np.all(~tails | (dest>0)));self.assertLessEqual(charged,48*1277952)
        self.assertEqual(set(np.where(dest[0]==2)[0]),set(range(1,10)))
        self.assertTrue(tails[0,0]);self.assertGreater(best,0)
        raw=layout_steps(x,dest,tails)
        self.assertLess(raw[1,1],raw[0,1]);self.assertEqual(raw[1,2],raw[2,2])
