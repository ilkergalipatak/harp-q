import unittest
import numpy as np
from harpq.row_refine import compare_rows, row_prices, decide


class RowRefineTests(unittest.TestCase):
    def test_four_token_read_union_counts_unique_groups_once(self):
        from harpq.row_refine import union_four
        ids=np.array([[[0,1],[1,2],[2,3],[3,0],[0,1],[1,0],[0,1],[1,0]]])
        np.testing.assert_array_equal(union_four(ids,4),[[4,2]])
        for bad in (ids[:,:5],np.array([[[0,0]]*4]),np.array([[[0,4]]*4])):
            with self.assertRaises(ValueError):union_four(bad,4)

    def test_side_information_and_static_order_are_fit_only_on_training_positions(self):
        train=np.array([[[8.,2.],[2.,8.]]])
        truth=np.array([[[1.,9.],[9.,1.]]]);pred=truth.copy()
        a=compare_rows(train,train,truth,pred,1)
        np.testing.assert_allclose(a['fixed'],[.5])
        np.testing.assert_allclose(a['adaptive'],[.1]);np.testing.assert_allclose(a['oracle'],[.1])
        self.assertEqual(a['fixed_rows'],[0])  # lower row wins a training tie
        b=compare_rows(train,train,truth[...,::-1].copy(),pred,1)
        self.assertEqual(b['fixed_rows'],a['fixed_rows']);self.assertEqual(b['map_sha'],a['map_sha'])
        self.assertGreater(b['adaptive'][0],a['adaptive'][0])
        with self.assertRaises(ValueError):compare_rows(train,train,truth,np.zeros_like(pred),1)

    def test_group_prices_cover_the_real_packet_partition_once(self):
        self.assertEqual(row_prices([(0,0,124),(1,1,4112),(0,1,4112),(1,0,124)],2),
                         dict(per_row_packets=2,per_row_logical=4236,per_row_aligned=12288))
        for records in ([(0,0,124),(0,0,124)],[(0,0,2),(1,0,3)],[(0,1,7),(1,1,7)]):
            with self.assertRaises(ValueError):row_prices(records,2)

    def test_advance_requires_mean_effect_and_layer_breadth_not_just_positive_sign(self):
        d=np.full((32,64),.02)
        self.assertTrue(decide(d)['advance']);self.assertFalse(decide(d*.4)['advance'])
        d[:9]=0;self.assertFalse(decide(d)['advance'])
