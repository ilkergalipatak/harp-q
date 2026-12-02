import unittest
import numpy as np
from harpq.v4_language_map import select,decision16,double_half,distinct_scores
from harpq.ffn_floor import recover


class LanguageMap(unittest.TestCase):
    def test_same_half_is_repeated_for_kernel_geometry_not_new_observations(self):
        ids=np.arange(16*64,dtype='<i8').reshape(16,64);ids2=double_half(ids)
        self.assertEqual(ids2.shape,(32,64))
        np.testing.assert_array_equal(distinct_scores(ids2),ids)
        ids2[19,4]+=1
        with self.assertRaises(ValueError):distinct_scores(ids2)
        with self.assertRaises(ValueError):double_half(ids[:8])
    def test_only_consistent_true_loss_gains_and_at_most_four(self):
        b=np.full(16,2.);v=np.tile(b,(32,1));v[:6]-=np.arange(1,7)[:,None]*.01;v[6,:8]-=.9
        self.assertEqual(select(b,v)['layers'],[2,3,4,5])
        self.assertEqual(select(b,np.tile(b,(32,1)))['layers'],[])
        self.assertFalse(decision16(np.r_[[-.04]*8,[.001]*8])['advance'])
        self.assertTrue(decision16(np.full(16,-.02))['advance'])

    def test_half_panel_recovers_blind_65th_id(self):
        ids=np.zeros((16,65),'i8');z=dict(known=np.zeros((16,63),'f4'),last=np.zeros((16,32000),'f4'),
            lz=np.full((16,64),3.),top=np.zeros((16,64),'u2'))
        z['last'][:,2]=1;ids[:,-1]=2
        np.testing.assert_array_equal(recover(z,ids,rows=16)[:,-1],np.full(16,2.))
