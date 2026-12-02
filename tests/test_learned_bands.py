import unittest
import numpy as np
from harpq.learned_bands import orders, decode_map, encode_map


class LearnedBands(unittest.TestCase):
    def test_verify_sealed_order_allows_only_roundoff_ties(self):
        from harpq.learned_bands import verify_order
        counts=np.ones(16,'i4');sk=np.tile([[1,0],[0,2]],(8,1)).astype('i2')
        f,c=orders(counts,sk,width=4,pool=8)
        c[[1,2]]=c[[2,1]]
        verify_order(counts,sk,f,c,width=4,pool=8)
        for pair in ((2,6),(0,1),(3,8)):
            bad=c.copy();bad[list(pair)]=c[list(pair[::-1])]
            with self.assertRaises(ValueError):verify_order(counts,sk,f,bad,width=4,pool=8)
    def test_shuffle_up_rows_is_lossless_at_both_prefixes(self):
        from harpq.learned_bands import shuffle_up
        from harpq.w2_first import encode,decode,table
        a=np.random.default_rng(17).normal(size=(256,256)).astype('f4');cb=table(a[:128],'t')
        p=[encode(x,'t',cb) for x in np.split(a,2)];perm=np.random.default_rng(3).permutation(256)
        parts=[shuffle_up([z[i] for z in p],k,256,perm) for i,k in enumerate(('g0','t1'))]
        for depth in (1,2):
            old=np.concatenate([decode(z[:depth],'t',256) for z in p])
            new=np.concatenate([decode([x[j] for x in parts[:depth]],'t',256) for j in (0,1)])
            np.testing.assert_array_equal(new,old[perm])

    def test_coactive_channels_cluster_with_stable_frequency_ties(self):
        counts=np.ones(16,'i4');sk=np.tile([[1,0],[0,2]],(8,1)).astype('i2')
        f,c=orders(counts,sk,width=4,pool=8)
        np.testing.assert_array_equal(f,np.arange(16))
        self.assertEqual(c.tolist(),[0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15])
    def test_map_is_an_aligned_sealed_bijection(self):
        order=np.arange(14336,dtype='<u2')[::-1]
        blob=encode_map(order,2)
        self.assertEqual(len(blob),32768)
        np.testing.assert_array_equal(decode_map(blob,2),order)
        for corrupt,layer in ((blob,3),(blob[:-1]+b'x',2)):
            with self.assertRaises(ValueError):decode_map(corrupt,layer)
        with self.assertRaises(ValueError):encode_map(np.zeros(14336,'u2'),0)
