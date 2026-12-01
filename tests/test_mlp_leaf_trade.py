import unittest

import numpy as np

from harpq.mlp_leaf_trade import ARMS, bill, decision, select, separate


class LeafTrade(unittest.TestCase):
    def test_two_up_bodies_replace_one_down_with_unchanged_metadata(self):
        self.assertEqual(ARMS, {'center': (59,112), 'up': (75,104), 'down': (43,120)})
        self.assertEqual({bill(*v) for v in ARMS.values()},
                         {(283*32768+12288,283*32768+4096)})
        with self.assertRaises(ValueError):bill(59,111)

    def test_stable_selection_maps_physical_band_back_to_original_channel(self):
        x=np.array([[3.,4.,4.,3.,1.,1.,0.,0.]])
        p=np.array([4,5,2,3,0,1,6,7])
        ids,mask=select(x,2,1,p)
        self.assertEqual(ids.tolist(),[[1]])
        self.assertEqual(np.flatnonzero(mask).tolist(),[2,3])
        with self.assertRaises(ValueError):select(x,2,1,np.zeros(8,int))

    def test_windows_must_not_touch_development_text(self):
        separate([0,80],[150,215])
        with self.assertRaises(ValueError):separate([0,80],[144])

    def test_advance_requires_beating_both_and_not_just_center(self):
        x=np.ones((32,64))
        self.assertEqual(decision(dict(center=x,up=x-.01,down=x))['advance'],'up')
        self.assertIsNone(decision(dict(center=x,up=x-.01,down=x-.01))['advance'])
        with self.assertRaises(ValueError):decision(dict(center=x,up=x[:,:16],down=x))

    def test_physical_witness_rejects_extra_page_or_duplicate_band(self):
        from harpq.mlp_leaf_trade import request
        pages,down=request('up',list(range(1,76)),list(range(104)))
        self.assertEqual(pages,(np.arange(600)+8).tolist())
        self.assertEqual(down,list(range(104)))
        with self.assertRaises(ValueError):request('up',list(range(76)),down)
        with self.assertRaises(ValueError):request('up',[9]*75,down)

    def test_per_window_oracle_never_switches_inside_a_window(self):
        from harpq.mlp_leaf_trade import choice_ceiling
        x=np.ones((32,64));y=x.copy();y[:,16::2]-=.5;y[:,17::2]+=.5
        self.assertEqual(choice_ceiling(dict(center=x,up=y,down=x))['relative_ppl_pct'],0.)
        y[0,16:]=.5
        q=choice_ceiling(dict(center=x,up=y,down=x))
        self.assertEqual(q['windows_strictly_better'],1)
        self.assertAlmostEqual(q['relative_ppl_pct'],100*np.expm1(-.5/32))

    def test_transfer_replay_checks_each_direction_not_just_total(self):
        from harpq.mlp_leaf_trade import check_transfer, request
        pages,down=request('center',list(range(59)),list(range(112)))
        row=dict(file=[1933312,7352320],h2d=[1933312,7344128],up_extents=1,down_extents=1)
        check_transfer(row,pages,down)
        row['h2d']=[1933311,7344129]
        with self.assertRaises(ValueError):check_transfer(row,pages,down)
