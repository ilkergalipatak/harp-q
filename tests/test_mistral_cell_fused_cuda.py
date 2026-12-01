import os
from pathlib import Path
import sys
import unittest

import numpy as np

from harpq.mistral_cells import decode, encode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))


@unittest.skipUnless(os.environ.get('HARPQ_PAGE_CUDA_LIB'),
                     'requires explicitly enabled SM89 GPU and MC1 projection library')
class PackedCellProjection(unittest.TestCase):
    def test_multistripe_prefixes_zero_edges_and_batch(self):
        import torch
        from anchor_device import CellFused
        from harpq.mixtral_wsl import gpu_lock, verify_cuda_mask

        gpu = os.environ['CUDA_VISIBLE_DEVICES']
        with gpu_lock(gpu), torch.inference_mode():
            verify_cuda_mask(gpu)
            op = CellFused(Path(os.environ['HARPQ_MC1_FUSED_LIB']))
            rng = np.random.default_rng(620475)
            w = rng.normal(0, .05, (256, 384)).astype('f4')
            w[0] = 0
            w[1] = np.resize(np.array([0, 7, -7, 1, -1], 'f4'), 384)
            stripes = [encode(w[k:k+128]) for k in (0, 128)]
            x = rng.normal(size=(4, 384)).astype('f4')
            x[1] = 0
            x[2] = 0
            x[2, [0, -1]] = [1, -1]
            device_x = torch.tensor(x[None], device='cuda')
            for d in range(1, 5):
                raw = b''.join(parts[j] for j in range(d) for parts in stripes)
                compact = torch.tensor(np.frombuffer(raw, 'u1').copy(), device='cuda')
                oracle = x.astype('f8') @ np.vstack([decode(p[:d], 384) for p in stripes]).astype('f8').T
                for k in (1, 4):
                    out = op(compact, device_x[:, :k], 256, 384, d)[0].cpu().numpy()
                    np.testing.assert_allclose(out, oracle[:k], atol=3e-5, rtol=2e-5)
                    if k == 4:
                        np.testing.assert_array_equal(out[1], np.zeros(256))
                with self.assertRaises(RuntimeError):
                    op(compact[:-1], device_x, 256, 384, d)
