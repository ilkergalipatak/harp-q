"""Screen an unused terminal output digest; no change to authentication or the GPU worker."""
from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_granite_pair import ledger
from harpq.granite_digest_work import byte_work
from harpq.lazy_experts import bound_bytes


def replay(root):
    evidence=Path(__file__).resolve().parents[1]/'docs/evidence/granite-paired-native.sha256'
    pins=ledger(evidence)
    bound_bytes(root/'receipts.sha256',pins['receipts.sha256'],8192)
    out={}
    for budget in ('tight','wide'):
        waves=[]
        for w in (0,1):
            tag=f'{budget}/w{w}';d=root/tag
            r=json.loads(bound_bytes(d/'period.json',pins[tag+'/period.json'],1<<20))
            if r['layout']!='paired' or r['positions']!=32:raise ValueError('unexpected deployment')
            raw=np.loadtxt(BytesIO(bound_bytes(d/'io.txt',r['io'],16<<20)),dtype=np.int64)
            # Ten complete requests per wave; exclude two warm-ups and all prompt positions.
            waves.append(raw.reshape(10,32,384,8)[2:,16:].reshape(-1,8))
        out[budget]=byte_work(np.concatenate(waves))
    return out


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('paired_native_root',type=Path)
    print(json.dumps(replay(p.parse_args().paired_native_root),sort_keys=True))
