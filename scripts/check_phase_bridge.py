"""GPU-only check for diagnostic ownership, one-shot reads and release-library isolation."""
import ctypes as ct
from pathlib import Path
import sys
import tempfile
import numpy as np
import torch
from harpq.model_phases import decode_phases
from harpq.chunk_container import write_chunked_container
from harpq.quantization import quantize_progressive,dequantize_prefix
from phase_session import PhaseSession,ProjectionSession


def check(diag,normal):
    if getattr(ct.CDLL(str(normal.resolve())),'hq_take_phases_v1',None) is not None:
        raise ValueError('normal release unexpectedly exposes phase diagnostics')
    with tempfile.TemporaryDirectory() as tmp,torch.inference_mode():
        root=Path(tmp)/'pack';q=quantize_progressive(np.eye(128,dtype='f4'))
        write_chunked_container(root,{'q':q})
        with PhaseSession(diag,root,0,262144,selective_base=True,compact_ram=True) as s:
            def take(handle):return s.take(handle,s.buffer,len(s.buffer))
            assert take(s.handle)
            x=torch.arange(128,device='cuda',dtype=torch.float32)
            for p in (1,2,3,4):
                y,c=ProjectionSession._project(s,'q',x,128,p,False)
                assert take(None) and not take(s.handle) and take(s.handle)
                decode_phases(list(s.buffer),c,p)
                np.testing.assert_allclose(y.cpu().numpy(),dequantize_prefix(q,p)@x.cpu().numpy(),rtol=2e-4,atol=2e-4)
            ProjectionSession._project(s,'q',x,128,3,False)
            assert s.lib.hq_project(None,None,None,0,None,0,0,None,None,0) and take(s.handle)
            s.project_rows('q',x.repeat(2,1),128,3)
            assert len(s.finish_step(['q']))==1 and not s.rows
    print('all prefixes, single-use observations, failed call invalidation and OFF isolation passed')


if __name__=='__main__':
    if not torch.cuda.is_available():print('SKIP: actual CUDA required');sys.exit(77)
    check(*map(Path,sys.argv[1:]))
