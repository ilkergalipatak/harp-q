import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np


class FractionalDecode(unittest.TestCase):
    def test_mixed_paid_and_missing_stripes_against_two_vendor_endpoints(self):
        if importlib.util.find_spec("torch") is None:
            self.skipTest("requires study PyTorch and a CUDA device")
        import torch
        if not torch.cuda.is_available() or importlib.util.find_spec("gguf") is None:
            self.skipTest("requires CUDA and the independent GGUF decoder")
        from gguf.quants import Q4_K
        from harpq.pair_stripe import planes
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
        self.addCleanup(sys.path.pop,0)
        from recoverable_gpu_decode import decode
        rng = np.random.default_rng(426)
        data = rng.integers(256,size=(2,2048,144),dtype="u1")
        data[:,:,:4] = rng.uniform(-.02,.02,(2,2048,2)).astype("<f2").view("u1")
        packed = [planes(stripe) for stripe in data]
        dev = lambda b: torch.frombuffer(bytearray(b),dtype=torch.uint8).cuda()
        p,c = [dev(b"".join(parts)) for parts in zip(*packed)]
        # Interpolate codes 0 and 3 within each high cell by exactly 1/4.
        centers = torch.full((2,4),.75,device="cuda")
        def vendor(s):
            return Q4_K.dequantize_blocks(s.reshape(-1,144)).reshape(2,128,4096)
        low,high = data.copy(), data.copy()
        low[:,:,16:] &= 204
        high[:,:,16:] = low[:,:,16:] | 51
        coarse = vendor(low) + .25*(vendor(high)-vendor(low))
        with torch.inference_mode(), torch.jit.optimized_execution(False):
            for selected in ([True,False],[False,True],[True,True]):
                mask = np.array(selected)
                y = decode(p,c,centers,torch.from_numpy(mask).cuda()).cpu().numpy()
                np.testing.assert_array_equal(y[mask],vendor(data)[mask])
                np.testing.assert_allclose(y[~mask],coarse[~mask],rtol=2e-6,atol=3e-7)
