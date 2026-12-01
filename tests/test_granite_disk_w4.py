import unittest
import numpy as np
from harpq.granite_disk_w4 import depths,charge,decision


class DiskOnlyW4(unittest.TestCase):
    def test_bottom_rank_not_numeric_id_and_never_downgrade_a_future_cache_fill(self):
        ids=np.array([[[[2,5,0,3,1,7,6,4]],[[6,4,0,3,1,7,5,2]]]])
        slots=np.zeros((1,32),'u1');slots[0,6]=1;slots[0,2]=2
        d=depths(ids,slots)
        self.assertEqual(d.tolist(),[[[[4,4,3,3,3,3,3,2]],[[4,4,3,3,3,3,2,3]]]])
        bill=charge(ids,slots)
        self.assertEqual(bill['w4_pairs'].tolist(),[[1,1]])
        self.assertEqual((bill['control'][...,1]-bill['candidate'][...,1]).tolist(),[[393216,393216]])
        np.testing.assert_array_equal(bill['control'][...,0],bill['candidate'][...,0])
        np.testing.assert_array_equal(bill['candidate'][...,2],bill['control'][...,2]-393216)
        with self.assertRaises(ValueError):depths(ids*0,slots)

    def test_five_percent_is_inclusive_and_cannot_average_cells(self):
        self.assertTrue(decision(100,95,1,1))
        self.assertFalse(decision(1000,951,1,1))
        self.assertFalse(decision(100,90,2,1))

    def test_projection_witnesses_must_both_match_live_ranks(self):
        from harpq.granite_disk_w4 import verify_masks,language_decision
        ids=np.array([[[[7,3,4,1,6,0,5,2]]]])
        slots=np.zeros((1,32),'u1');slots[0,2]=2
        low=np.full((2,1,1,1),64,'u1');high=np.full_like(low,3)
        verify_masks(ids,slots,low,high)
        with self.assertRaises(ValueError):verify_masks(ids,slots,low[:1],high)
        low[1]=192
        with self.assertRaises(ValueError):verify_masks(ids,slots,low,high)
        a=np.ones((64,64))
        result=language_decision(a+.009,a,a-.002)
        self.assertTrue(result['dynamic']['pass_1pct'])
        self.assertFalse(result['bf16']['pass_1pct'])
        self.assertFalse(result['passes'])
