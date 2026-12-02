import itertools
import unittest
from harpq.v4_exact_host import host_ranges


class ExactPlacement(unittest.TestCase):
    def test_minimal_gpu_runs_against_exhaustive_search(self):
        n = 8
        def runs(ids):
            return sum(k-1 not in ids for k in ids)
        for paid in itertools.combinations(range(n), 3):
            unpaid = set(range(n)).difference(paid)
            for count in range(6):
                plan = host_ranges(n, paid, count)
                self.assertEqual(plan, host_ranges(n, paid[::-1], count))
                chosen = {i for lo, size in plan for i in range(lo, lo+size)}
                self.assertEqual(len(chosen), count)
                self.assertTrue(chosen <= unpaid)
                self.assertEqual(runs(set(range(n))-chosen),
                    min(runs(set(range(n))-set(s)) for s in itertools.combinations(unpaid, count)))

    def test_invalid_purchase_or_unfunded_count_is_not_accepted(self):
        for paid, count in [((3,3),1), ((0,8),2), ((1,2),7), ((),1), ((1.5,),1), ((1,),-1)]:
            with self.subTest(paid=paid, count=count), self.assertRaises(ValueError):
                host_ranges(8,paid,count)
