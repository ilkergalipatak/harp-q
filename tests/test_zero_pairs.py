import itertools
import unittest

import numpy as np

from harpq.zero_pairs import allocate, bill, encode, decode


class ZeroPairsTests(unittest.TestCase):
    def test_optimum_and_deterministic_ties_against_exhaustive_search(self):
        rng=np.random.default_rng(42)
        for n in (1,3,5):
            for errors in (rng.integers(0,20,(4,n)),np.zeros((4,n))):
                for budget in range(2*n+1):
                    feasible=(m for m in itertools.product(range(4),repeat=n)
                              if sum(i.bit_count() for i in m)==budget)
                    best=min(feasible,key=lambda m:(sum(errors[k,j] for j,k in enumerate(m)),m[::-1]))
                    self.assertEqual(allocate(errors,budget).tolist(),list(best))

    def test_pair_format_missing_residual_full_identity_and_tamper(self):
        rng=np.random.default_rng(8);n=7
        for mask in range(4):
            data=[rng.integers(256,size=(n,144 if mask&bit else 84),dtype='u1') for bit in (1,2)]
            rec,base,child=encode(mask,*data)
            self.assertEqual((len(base),len(child)),bill(mask,n))
            for depth in (None,child):
                output=decode(rec,base,depth,n)
                for i,(a,b) in enumerate(zip(output,data,strict=True)):
                    if depth is None and mask&(1<<i):
                        np.testing.assert_array_equal(a[:,:16],b[:,:16])
                        np.testing.assert_array_equal(a[:,16:],(b[:,16:]&204)|17)
                    else:np.testing.assert_array_equal(a,b)
            with self.assertRaises(ValueError):decode(rec,bytes(len(base)),child,n)
            with self.assertRaises(ValueError):decode(rec,base,child+b'x',n)
            with self.assertRaises(ValueError):decode(rec[:-1]+bytes([rec[-1]^128]),base,child,n)

    def test_double_high_is_paid_for_exactly_by_double_low(self):
        for stage in (0,1):
            self.assertEqual(bill(0,2048)[stage]+bill(3,2048)[stage],2*bill(1,2048)[stage])
            self.assertEqual(bill(1,2048)[stage],bill(2,2048)[stage])
            for m in range(4):self.assertEqual(bill(m,2048)[stage]%4096,0)
