import unittest
import numpy as np
from harpq.anchor_block_signal import best_pair, depth_groups, single, pair_plan


class BlockSignal(unittest.TestCase):
    def test_exact_pair_excludes_collisions_and_breaks_ties(self):
        base=np.arange(32.)/4
        down=np.tile(base,(32,1))+0.05; up=np.tile(base,(32,1))-0.02
        down[5]=base-.5; up[5]=base-.4; up[1]=base-.2; up[2]=base-.2
        d,r,p=best_pair(base,down,up)
        self.assertEqual((d,r),(5,1));self.assertAlmostEqual(p,-.7)
        with self.assertRaises(ValueError):best_pair(base,down[:31],up)

    def test_mixed_batch_indices_partition_each_window_without_mixing_policies(self):
        plans=[single(),single(8,2),single(4,4),single(8,4)]
        self.assertEqual(depth_groups(plans,8),{2:[1],3:[0,2],4:[3]})
        self.assertEqual(depth_groups(plans,4),{3:[0,1,3],4:[2]})
        self.assertEqual(pair_plan(2,9).count(3),30)
        self.assertEqual(pair_plan(2,9)[2:10:7],(2,4))
        with self.assertRaises(ValueError):pair_plan(2,2)
