"""Run the opt-in Python adapter on a nondefault CUDA stream and guard its shape boundary."""
import argparse
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from check_native_chunks import corrupt_chunk, fixture, progressive_matmul
from harpq.streamed_tinyllama import PacketLinear
from harpq.torch_projection import ProjectionSession


def run(lib):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)/'weights'
        matrices, _ = fixture(root)
        with torch.inference_mode(), ProjectionSession(lib, root, 0, 0) as session, torch.cuda.stream(torch.cuda.Stream()):
            state = SimpleNamespace(session=session, counts=Counter(), memory=Counter(), names=[], prefix=2)
            op = PacketLinear('a/İ', 129, 257, state)
            x = torch.arange(3*257, dtype=torch.float32, device='cuda').reshape(1,3,257)/1000
            try: op(x)
            except ValueError: pass
            else: raise AssertionError('batch-one default changed')
            state.prefill = True
            for p in range(1,5):
                state.prefix=p
                actual = op(x)
                gold = np.stack([progressive_matmul(v,matrices['a/İ'],prefix=p) for v in x[0].cpu().numpy()])
                np.testing.assert_allclose(actual[0].cpu().numpy(),gold,rtol=2e-4,atol=2e-4)
            for y in (x[0].cpu(), x[0].double(), x[0, :, ::2], x[0,:0], x[0].repeat(3,1), x, x[0,0]):
                try: session.project_rows('a/İ',y,129,2)
                except ValueError: pass
                else: raise AssertionError('invalid prompt view accepted')
        corrupt_chunk(root, 'a/İ', 2, 2)
        with torch.inference_mode(), ProjectionSession(lib, root, 0, 0) as repaired:
            state.session=repaired
            for z in (x,x[:,:1]):
                y=op(z)[0].cpu().numpy()
                expected=np.stack([progressive_matmul(v,matrices['a/İ'],prefix=2) for v in z[0].cpu().numpy()])
                np.testing.assert_allclose(y,expected,rtol=2e-4,atol=2e-4)
            assert state.counts['fallback_projections']==2 and state.counts['discarded_chunks']==4
    print('opt-in, four-prefix tensor bridge, late rollback and invalid views passed')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('library',type=Path)
    run(p.parse_args().library)
