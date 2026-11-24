"""Real CUDA tensor/stream crossing with a NumPy oracle; never skips on CPU."""
import argparse
from pathlib import Path
from threading import Thread
import numpy as np
import torch
from harpq.chunk_codec import reassemble_chunks
from harpq.chunk_container import ChunkedContainerReader
from harpq.quantization import progressive_matmul
from harpq.torch_projection import ProjectionSession


def run(lib, root):
    name='model.layers.0.self_attn.q_proj'
    torch.empty(1,device='cuda')
    with ChunkedContainerReader(root) as src, ProjectionSession(lib,root,0,0) as session:
        layout=src.layout(name)
        nr,nc=layout.original_shape
        data={(s,c):src.read_chunk(name,s,c) for s in range(4) for c in range(layout.chunk_count)}
        weights=reassemble_chunks(layout,data,prefix=4)
        stream=torch.cuda.Stream()
        with torch.inference_mode(), torch.cuda.stream(stream):
            x=torch.arange(nc+1,device='cuda',dtype=torch.float32)[1:]/nc
            for prefix in range(1,5):
                y,stats=session.project(name,x,nr,prefix)
                np.testing.assert_allclose(y.cpu().numpy(),progressive_matmul(x.cpu().numpy(),weights,prefix=prefix),
                                           atol=2e-4,rtol=2e-4)
                assert stats['effective']==prefix and stats['stop']==0
            for invalid in (x.cpu(),x.double(),x[::2],x.reshape(1,-1)):
                try: session.project(name,invalid,nr,1)
                except ValueError: pass
                else: raise AssertionError('accepted invalid input')
            errors=[]
            def wrong_thread():
                try: session.close()
                except RuntimeError as e: errors.append(str(e))
            t=Thread(target=wrong_thread); t.start(); t.join()
            assert errors
    print('CUDA caller-stream FP32 view and ownership checks passed at all four prefixes')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('library',type=Path); p.add_argument('container',type=Path)
    a=p.parse_args(); run(a.library,a.container)
