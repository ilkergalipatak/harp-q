import unittest
from itertools import product
from fractions import Fraction
from harpq.online_middle_lease import acquire, edge_walk, savings_range
from random import Random


class LeaseTest(unittest.TestCase):
    def test_shrink_retains_intersection_and_fill_is_first_use_only(self):
        keep, missing = acquire({2, 3}, {3, 5})
        self.assertEqual((keep, missing), ({3}, {5}))
        self.assertEqual(acquire(keep | missing, set()), (set(), set()))

    def test_traversal_is_replayable_and_all_transitions_present(self):
        path = edge_walk(Random(19))
        self.assertEqual(path, edge_walk(Random(19)))
        self.assertEqual((len(path), path[0], path[-1]), (10, 0, 0))
        self.assertEqual(set(zip(path, path[1:])), set(product((0, 105, 210), repeat=2)))

    def test_all_sequences_compared_as_whole_ratios_with_cold_charge(self):
        prices={(a,b):(2+b, 8-a) for a,b in product((0,1),repeat=2)}
        paths=list(product((0,1),repeat=3))
        values=[]
        for p in paths:
            pairs=[prices[k] for k in zip((0,)+p,p)]
            values.append(1-Fraction(4+sum(a for a,b in pairs),4+sum(b for a,b in pairs)))
        lo,hi=savings_range(prices,(0,1),3,4)
        self.assertEqual((lo,hi),(min(values),max(values)))
