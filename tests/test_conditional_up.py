import unittest
import numpy as np
from harpq.conditional_up import accumulate, finish, encode_book, open_book, up_vectors


class ConditionalUpTests(unittest.TestCase):
    def test_weighted_shared_cell_is_shrunk_and_empty_cells_keep_prior(self):
        from hashlib import sha256
        prior=np.zeros((256,4),'f2');prior[3]=1
        idx=np.array([7,7],dtype='u1');child=np.array([3,3],dtype='u1');sc=np.array([1.,2.])
        target=np.ones((2,4))*np.array([[2.],[6.]])
        mass=np.zeros(65536);moment=np.zeros((65536,4))
        accumulate(mass,moment,idx,child,sc,target)
        table=finish(mass,moment,2,prior)
        np.testing.assert_array_equal(table[7,3],np.full(4,(14+80)/(5+80),'f2'))
        np.testing.assert_array_equal(table[6,3],prior[3])
        raw=encode_book(table);self.assertEqual(len(raw),528384)
        np.testing.assert_array_equal(open_book(raw,sha256(raw).hexdigest()),table)
        with self.assertRaises(ValueError):open_book(raw[:-1]+b'X',sha256(raw).hexdigest())

    def test_up_vectors_use_index_pairs_and_child_scale_only(self):
        b=np.ones(2,'<f2').tobytes()+bytes([2]*32)
        c=np.array([.5],'<f2').tobytes()+bytes(range(32))
        i,j,s=up_vectors(b,c,1,128)
        self.assertEqual(i.tolist(),[2]*32);self.assertEqual(j.tolist(),list(range(32)))
        np.testing.assert_array_equal(s,np.full(32,.5))
        with self.assertRaises(ValueError):up_vectors(b,c[1:],1,128)

    def test_advance_requires_beating_both_controls_and_both_halves(self):
        from harpq.conditional_up import language_decision
        scalar=np.full((64,64),3.);vector=scalar-.015
        self.assertTrue(language_decision(scalar,vector,vector-.01)['advance'])
        self.assertFalse(language_decision(scalar,vector,vector+.001)['advance'])
        mixed=vector-.08;mixed[32:]=scalar[32:]+.001
        self.assertFalse(language_decision(scalar,vector,mixed)['advance'])

    def test_internal_replication_does_not_imply_external_noninferiority(self):
        from harpq.conditional_up import replica_decision
        incumbent=np.full((64,64),3.);vector=incumbent-.02;q4=incumbent-.05
        result=replica_decision(incumbent,vector,q4)
        self.assertTrue(result['internal']);self.assertFalse(result['external'])
        self.assertTrue(replica_decision(incumbent,vector,vector-.002)['external'])

    def test_coverage_prices_all_and_only_purchased_up_down_leaves(self):
        from harpq.conditional_up import coverage_bill
        self.assertEqual(coverage_bill(30,2),422051840)
        self.assertEqual(coverage_bill(112,112),32*112*4*143360)
        for k,h in [(31,2),(60,61),(112,0)]:
            with self.assertRaises(ValueError):coverage_bill(k,h)
