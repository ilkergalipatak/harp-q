import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from granite_long_boundary import boundary,route_differences


class LongBoundaryTest(unittest.TestCase):
    def test_separates_order_set_and_earliest_raw_bit(self):
        ref=np.array([[[0,1,2],[0,1,2]],[[0,1,2],[0,1,2]]])
        got=ref.copy();got[0,1]=[1,0,2];got[1,0]=[0,1,3]
        self.assertEqual(route_differences(ref,got),dict(order_only=1,different_set=1,first=[0,1]))
        a=np.zeros((2,2,6,3),dtype='<u2');b=a.copy();b[1,0,2,1]=0x8000
        self.assertIsNone(boundary(a,a))
        self.assertEqual(boundary(a,b),dict(pos=1,layer=0,op="context",channel=1,ref=0,native=32768,channels=1))
