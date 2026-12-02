import unittest
import numpy as np
from harpq.channel_bands import LEAF
from harpq.v4_role_auth import layout


class RoleAuthTest(unittest.TestCase):
    def test_slot_order_matches_paid_group_order_without_reading_cached_leaf(self):
        ids=list(range(59,-1,-1));valid=np.ones(10752,bool)
        # A partially resident depth two chain, and an uncached first stage.
        valid[3*59+2]=False;valid[1]=False
        offsets={(LEAF,LEAF):0,((4*59+2)*LEAF,LEAF):LEAF}
        keys,groups,depths,sources,physical=layout(0,False,ids,valid,offsets)
        self.assertEqual(physical.tolist(),[1,238])
        self.assertEqual((keys[0],groups[0],depths[0],sources[0]),(1,0,0,0))
        self.assertEqual(sources[-2:].tolist(),[-1,1])
        with self.assertRaises(ValueError):layout(0,False,ids,valid,{(LEAF,LEAF):0})
        with self.assertRaises(ValueError):layout(0,False,ids,valid,{k:LEAF-v for k,v in offsets.items()})
