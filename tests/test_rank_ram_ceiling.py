import unittest
from fractions import Fraction
from itertools import combinations
from harpq.rank_ram_ceiling import fractional_savings


class RamCeiling(unittest.TestCase):
    def test_higher_frame_overhead_wins_even_if_only_fraction_fits(self):
        self.assertEqual(fractional_savings([(10, 15), (8, 16), (60, 60)], 12), 22)
        self.assertEqual(fractional_savings([(3, 4)], 2), Fraction(8, 3))
        self.assertEqual(fractional_savings([(8, 16)], 99), 16)
        self.assertEqual(fractional_savings([], 99), 0)

    def test_invalid_charges_are_not_savings(self):
        for rows, budget in [([(0, 1)], 4), ([(2,-1)], 3), ([(True, 2)], 3), ([], -2)]:
            with self.assertRaises(ValueError): fractional_savings(rows,budget)

    def test_cannot_understate_any_whole_matrix_placement(self):
        items=[(4,6),(5,8),(3,4),(8,8)]
        for cap in range(21):
            feasible=[sum(v for _,v in subset) for n in range(5) for subset in combinations(items,n)
                      if sum(size for size,_ in subset)<=cap]
            self.assertGreaterEqual(fractional_savings(items,cap),max(feasible))
