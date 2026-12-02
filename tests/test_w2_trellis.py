import itertools
import unittest
import numpy as np
from harpq.w2_trellis import books,path,decode


class Trellis(unittest.TestCase):
    def test_descriptor_is_separate_from_the_old_dictionary_and_checks_padding(self):
        from harpq.v4_prefix import table_frame,open_table
        from harpq.w2_trellis import descriptor,open_descriptor
        cb=np.ones((256,4),'<f2');old=table_frame(cb);new=descriptor(old)
        self.assertEqual(len(new),len(old));np.testing.assert_array_equal(open_descriptor(new),cb)
        for fn,blob in [(open_table,new),(open_descriptor,old),(open_descriptor,new[:-1]+b'!')]:
            with self.assertRaises(ValueError):fn(blob)

    def test_screen_rejects_degrading_residual_even_if_parent_beats_threshold(self):
        from harpq.w2_trellis import funded_screen
        good=dict(up=dict(wins=24,ratios=[.98,1.02]),down=dict(wins=32,ratios=[.97,1.,1.,1.]))
        self.assertTrue(funded_screen(good))
        good['down']['ratios'][3]=1.021
        self.assertFalse(funded_screen(good))

    def test_dynamic_path_matches_exhaustive_search_and_can_sacrifice_first_vector(self):
        local=np.array([[[[8.,7.],[0,0]],[[0,0],[0,20]]]])
        idx=np.broadcast_to(np.array([0,1],dtype='u1'),local.shape)
        self.assertEqual(path(local,idx).tolist(),[[1,1]])
        rng=np.random.default_rng(88);v=rng.normal(size=(4,6,2,2));labels=np.broadcast_to(idx[:,0],v.shape)
        for row,observed in zip(v,path(v,labels),strict=True):
            val=lambda seq:sum(row[i,0 if i==0 else seq[i-1],s] for i,s in enumerate(seq))
            self.assertAlmostEqual(val(observed),max(map(val,itertools.product(range(2),repeat=6))))

    def test_state_resets_per_scale_and_rotated_dictionary_rounds_once(self):
        src=np.zeros((256,4),'<f2');src[1]=[2,0,0,0];cb=books(src)
        ids=np.ones((2,16),'u1');raw=np.array([1,2],'<f2').tobytes()+ids.tobytes()
        w=decode(raw,1,128,cb).reshape(2,16,4)
        for i in range(2):
            np.testing.assert_array_equal(w[i,0],src[1]*(1+i))
            np.testing.assert_array_equal(w[i,1],np.ones(4)*(1+i))
        with self.assertRaises(ValueError):decode(raw[:-1],1,128,cb)
