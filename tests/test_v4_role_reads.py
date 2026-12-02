import unittest
import numpy as np
from harpq.channel_bands import LEAF
from harpq.v4_frame_store import FrameStore


class LiveRequestTests(unittest.TestCase):
    def test_reads_only_paid_missing_prefixes_in_physical_order(self):
        s=FrameStore(np.zeros(10752,bool),None,None,())
        ids=list(reversed(range(60)))
        # Hottest k=59 is paid down2; down1 is resident. k=58 has only down2.
        s.valid[59*3+1]=True;s.valid[58*3+2]=True
        v=s.request_ranges(0,False,ids)
        self.assertEqual(v[-1],((4*59+2)*LEAF,LEAF))
        self.assertEqual(v[-2],((4*58+1)*LEAF,LEAF))
        self.assertEqual(v[-3],((4*57+1)*LEAF,2*LEAF))
        self.assertEqual(v[0],(LEAF,LEAF))
        up=list(range(20));self.assertEqual(s.request_ranges(0,True,up)[0],(0,LEAF))
        s.valid[::3]=True;self.assertEqual(s.request_ranges(0,True,up),[])
        with self.assertRaises(ValueError):s.request_ranges(0,True,[0]*20)
