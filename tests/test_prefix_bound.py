import itertools
import unittest

from harpq.prefix_bound import best_prefixes


class PrefixBoundTest(unittest.TestCase):
    def test_exact_for_unequal_gains_and_nonmonotone_distortion(self):
        losses=[[12,6,2,1],[9,10,3,0],[3,1,2,4]]
        for cap in range(3,13):
            oracle=min((sum(r[p-1] for p,r in zip(ps,losses)),sum(ps),ps)
                       for ps in itertools.product(range(1,5),repeat=3) if sum(ps)<=cap)
            self.assertEqual(best_prefixes(losses,cap),oracle)

    def test_unfunded_base_or_nonfinite_loss_rejected(self):
        for losses,cap in [([[1,2,3,4]],0),([[1,2,float('nan'),4]],3),([],2)]:
            with self.assertRaises(ValueError):best_prefixes(losses,cap)
