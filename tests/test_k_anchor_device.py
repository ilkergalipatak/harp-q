import importlib.util, sys, unittest
from pathlib import Path
import numpy as np
from harpq.k_anchor import split


@unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch required for K-block tensor oracle')
class DeviceBlocks(unittest.TestCase):
    def test_signed_six_and_affine_four_native_code_order(self):
        import torch
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        from k_anchor_device import expand
        def decoded(kind,x):
            parts=[torch.tensor(np.frombuffer(b,'u1').copy()).reshape(1,-1) for b in split(kind,x)]
            return expand(kind,parts).numpy().ravel()
        a=np.zeros((1,144),'u1')
        a[0,:4]=np.array([1,1],'<f2').view('u1')
        a[0,4:8]=3;a[0,8:12]=2;a[0,12:16]=0x23;a[0,16:]=0xa4
        np.testing.assert_array_equal(decoded('Q4_K',a),np.tile(np.repeat([10,28],32),4))
        b=np.zeros((1,210),'u1')
        b[0,:128]=0x43;b[0,128:192]=0xe4;b[0,192:208]=np.int8(-2).view('u1')
        b[0,-2:]=np.array([.5],'<f2').view('u1')
        np.testing.assert_array_equal(decoded('Q6_K',b),np.tile(np.repeat([29,13,-4,-20],32),2))
