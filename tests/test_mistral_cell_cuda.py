import os
import unittest
import numpy as np
from harpq.mistral_cells import encode,decode


@unittest.skipUnless(os.environ.get('HARPQ_PAGE_CUDA_LIB'),'requires the explicitly enabled SM89 GPU 0 test environment')
class CellDevice(unittest.TestCase):
    def test_every_prefix_and_matvec_with_quantized_endpoint_groups(self):
        import torch
        from harpq import mixtral_wsl as wsl
        from harpq.mistral_cell_device import expand
        gpu=os.environ['CUDA_VISIBLE_DEVICES']
        with wsl.gpu_lock(gpu):
            wsl.verify_cuda_mask(gpu);rng=np.random.default_rng(620472)
            w=rng.normal(0,.07,(128,256)).astype('f4');w[0]=0;w[1,::5]=0
            parts=encode(w);x=rng.normal(size=256).astype('f4')
            for d in (1,2,3,4):
                actual=expand(parts[:d],256,torch.tensor([0,2,4,6],dtype=torch.uint8,device='cuda'))
                ref=decode(parts[:d],256)
                np.testing.assert_array_equal(actual.cpu().numpy(),ref)
                np.testing.assert_allclose((actual@torch.tensor(x,device='cuda')).cpu().numpy(),
                                           ref@x,rtol=1e-4,atol=3e-6)
