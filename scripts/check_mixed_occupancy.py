"""The live policy must distinguish reserved from truly occupied packet-cache slots."""
from pathlib import Path
import sys
import tempfile
import numpy as np
import torch
from harpq.chunk_container import write_chunked_container
from harpq.quantization import quantize_progressive
from harpq.torch_projection import ProjectionSession


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as temp,torch.inference_mode():
        path=Path(temp)/'fixture';slot=256<<10
        write_chunked_container(path,{n:quantize_progressive(np.ones((128,w),'f4'))
                                      for n,w in [('gpu',256),('ram',128)]})
        with ProjectionSession(sys.argv[1],path,slot,slot,selective_base=True) as s:
            assert s.resident_bytes()==(0,0)
            s.project('gpu',torch.ones(256,device='cuda'),128,2)
            assert s.resident_bytes()==(slot,0)
            s.project('ram',torch.ones(128,device='cuda'),128,2)
            assert s.resident_bytes()==(slot,slot)
        try:s.resident_bytes()
        except RuntimeError:pass
        else:raise ValueError('closed session reported occupancy')
    print('native cache occupancy: empty, GPU, both, closed')
