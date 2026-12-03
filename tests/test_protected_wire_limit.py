from itertools import combinations, product
import unittest

from harpq.protected_wire_limit import envelope, price_mask


class ProtectedWireLimitTest(unittest.TestCase):
    def test_observed_bill_is_exact_and_rejects_cross_family_subsidy(self):
        prices=[None,15,22,None]
        self.assertEqual(price_mask([True,False,True,False],prices,2,(1,1),100),(1,122))
        with self.assertRaises(ValueError):
            price_mask([True,True,False,False],prices,2,(1,1),100)
    def test_all_distances_and_thresholds_against_exhaustive_masks(self):
        fees=[[None,None,15,5],[None,None,23,4]]
        quotas=(2,2)
        result=envelope(100,92,fees,quotas)
        possible={}
        for a,b in product(combinations(range(4),2),repeat=2):
            extras=[row[k] for row,ids in zip(fees,(a,b)) for k in ids if row[k] is not None]
            possible.setdefault(len(extras),[]).append(92+sum(extras))
        self.assertEqual(result["seek_bytes_by_miss"],[[k,min(v),max(v)] for k,v in sorted(possible.items())])
        self.assertEqual(result["first_possible_misses"],{"1%":1,"5%":1})
    def test_unattainable_goal_and_infeasible_counts(self):
        res=envelope(104,100,[[None,4],[None,4]],(1,1))
        self.assertEqual(res["first_possible_misses"],{"1%":2,"5%":None})
        for fees,qs in (([[None,-1],[None,4]],(1,1)),([[None,3],[None,4]],(2,1))):
            with self.assertRaises(ValueError):
                envelope(100,101,fees,qs)
