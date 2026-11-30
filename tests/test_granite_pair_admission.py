from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_granite_pair import validate_pairs
from harpq.granite_extent import span


class PairAdmissionTests(unittest.TestCase):
    def test_projection_order_suffix_offset_and_physical_counters(self):
        x=np.zeros((1,1,1,2,8,8),dtype="i8")
        for p,name in enumerate(("input","output")):
            for e in range(8):
                tier=e%3;d=4 if e<2 else 3
                _,n,h,_=span(name,tier,d)
                x[0,0,0,p,e]=[0,e,p,d,d,n,h,tier]
        raw=x.swapaxes(3,4).copy()
        obs=np.array([[[0,0,2,4,4,x[...,5].sum(),1474560]]])
        result=validate_pairs(x,raw,obs)
        self.assertEqual(result.tolist(),[[[4,int(x[...,5].sum()),int(x[...,6].sum())]]])
        for j in (0,1,2,3,4,5,6):
            z=obs.copy();z[...,j]+=1
            with self.assertRaises(ValueError):validate_pairs(x,raw,z)
        with self.assertRaises(ValueError):validate_pairs(x,raw[:,:,:,:,::-1],obs)
