"""Admission, not a live graph: first known decode activation and all four prefixes."""
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np
import torch
from harpq.torch_projection import ProjectionSession
from prefix_projection import NAME,PREP,DEMAND,verify_io


def H(p):return sha256(p.read_bytes()).hexdigest()


@torch.inference_mode()
def main():
    d=Path(os.environ['PKG']); ref=Path(os.environ['CONTROL'])
    assert H(d/'prepare.json')==PREP;prep=json.loads((d/'prepare.json').read_bytes())
    assert H(d/'weights/demand.sha256')==DEMAND and H(ref/'projection.jsonl')==prep['reference']
    x=ref/'1.x.f32';assert H(x)==json.loads((ref/'projection.jsonl').read_text().splitlines()[1])['input']
    vec=torch.from_numpy(np.fromfile(x,'<f4')).cuda()
    with ProjectionSession(os.environ['PROJ_LIB'],d/'weights',0,0,reuse_stage_source=True,extent_reads=True,
                           trusted_demand_sha256=DEMAND) as sess,open('cases.jsonl','x') as out:
        for p in (1,2,3,4):
            path=d/f'oracle.{p}.f32';assert H(path)==prep['oracle'][p]
            y,r=sess.project(NAME,vec,4096,p);raw=y.cpu().numpy()
            gold=np.fromfile(path,'<f4').reshape(24,4096)[16]
            result=dict(prefix=p,io=r,absmax=float(np.max(np.abs(raw-gold))),close=bool(np.allclose(raw,gold,atol=2e-4,rtol=2e-4)))
            print(json.dumps(result,sort_keys=True),file=out,flush=True)
            assert result['close'];verify_io(r,p)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    main()
