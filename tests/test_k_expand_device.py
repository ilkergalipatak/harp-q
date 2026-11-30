"""Independent GGML oracle, actual progressive planes and nondefault GPU stream."""
import os
from pathlib import Path
import sys
import unittest
import numpy as np


@unittest.skipUnless(os.environ.get("HARPQ_K_EXPAND_LIB"),"requires HQKA native expansion library on physical GPU 0")
class KExpandTest(unittest.TestCase):
    def test_each_prefix_has_exact_matrix_and_preserves_stream(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
        import torch
        from k_expand_device import PackedExpand
        from run_k_aux_memory import GPU,wsl
        from test_k_fused_device import reference_weights
        from harpq.k_anchor import WIDTH,split
        rng=np.random.default_rng(86149);rows,cols=256,768;n=rows*cols//256
        with wsl.gpu_lock(GPU):
            wsl.verify_cuda_mask(GPU);op=PackedExpand(os.environ["HARPQ_K_EXPAND_LIB"])
            with torch.cuda.stream(torch.cuda.Stream()):
                for kind,widths in WIDTH.items():
                    raw=rng.integers(0,256,(n,sum(widths)),dtype="u1")
                    sl=slice(0,4) if kind=="Q4_K" else slice(-2,None)
                    raw[:,sl]=rng.uniform(-.03,.03,(n,2 if kind=="Q4_K" else 1)).astype("<f2").view("u1")
                    planes=[torch.tensor(np.frombuffer(b,"u1").copy(),device="cuda").view(n,w)
                            for b,w in zip(split(kind,raw),widths)]
                    for depth in range(1,len(widths)+1):
                        actual=op(kind,planes[:depth],rows,cols).cpu().numpy()
                        expected=reference_weights(kind,raw,depth).reshape(rows,cols)
                        np.testing.assert_array_equal(actual.view("u4"),expected.view("u4"))
                    with self.assertRaises(ValueError):op(kind,[planes[0][:-1]],rows,cols)
