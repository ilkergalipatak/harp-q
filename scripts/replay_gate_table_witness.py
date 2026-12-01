"""Read back both real HQGT gate files independently of the encoder and its NumPy decoder."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from harpq.anchor_packets import frame_size,unframe
from harpq.gate_table_wire import TABLE,audit_pairs,open_sidecar,open_tail
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_history import FIT
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from screen_k_attest import CRC
from budget_scope import cgroup

WIRE='7748817699a0d9f234dc767939963d28d3d1705a330e165de75f4f360ae382c0'
EVAL='9ce2db6b6ac1a3a2e363813aba0d23e7bac469ab07440c4c02bb93837d4c72c5'


def run(model,pack,report,library):
    cgroup(4);torch.set_num_threads(1)
    man=json.loads(bound_bytes(pack/'manifest.json',WIRE,8192))
    source=json.loads(bound_bytes(report,EVAL,8192))
    if (man['format'],man['lower'],man['table'],sha256_file(library))!=('HQGT0001',FIT,TABLE,CRC):raise ValueError('protocol')
    table=open_sidecar(bound_bytes(pack/'table.page',man['page'],4096),TABLE).astype('f8')
    crc=native_checksum(library);result={}
    for filename,(size,pin) in SHARDS.items():
        path=model/filename
        if path.stat().st_size!=size or sha256_file(path)!=pin:raise ValueError('BF16 source')
        with safe_open(path,framework='pt',device='cpu') as z:
            for i in (1,31):
                name=f'model.layers.{i}.mlp.gate_proj';key=name+'.weight'
                if key not in z.keys():continue
                t=z.get_slice(key);meta=man['matrices'][name];rows,cols=meta['shape']
                sums=np.zeros(2,'f8');rejected=0
                with ExitStack() as stack:
                    files=[]
                    for d in range(4):
                        p=pack/f'{name}.{d}'
                        if sha256_file(p)!=meta['sha'][d] or p.stat().st_size!=meta['size'][d]:raise ValueError('stage pin')
                        files.append(stack.enter_context(p.open('rb')))
                    for r in range(0,rows,128):
                        b=[];parent=bytes(32)
                        for d,f in enumerate(files):
                            data=f.read(frame_size(cols,d))
                            if d<2:body=unframe(data,name,r,cols,d,parent,crc)
                            else:
                                body=open_tail(data,name,r,cols,d,parent,TABLE,crc)
                                try:unframe(data,name,r,cols,d,parent,crc)
                                except ValueError:rejected+=1
                                else:raise ValueError('ordinary HQRA accepted a new tail')
                            b.append(body);parent=sha256(data).digest()
                        hi=audit_pairs(b[0][cols*2:]);q=(hi%2)*4+audit_pairs(b[1])
                        scale=np.repeat(np.frombuffer(b[0],'<f2',cols).astype('f8'),128)
                        unit=np.where(hi>=2,-scale,scale);p=audit_pairs(b[2]);c=audit_pairs(b[3])
                        truth=t[r:r+128].float().numpy().ravel()
                        for j,ix in enumerate((p,4+4*p+c)):sums[j]+=np.square(truth-unit*table[q,ix]).sum()
                    if any(f.read(1) for f in files):raise ValueError('trailing bytes')
                if (rejected!=224 or not np.allclose(sums,source['rows'][str(i)]['table'],rtol=1e-11,atol=0)):
                    raise ValueError('re-encoded wire changed weights')
                result[str(i)]=dict(sse=sums.tolist(),old_tail_rejections=rejected,weights=rows*cols)
    if set(result)!={'1','31'}:raise ValueError('missing witness')
    return dict(manifest=WIRE,table=TABLE,heldout_receipt=EVAL,layers=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','pack','report','library','out'):p.add_argument(k,type=Path)
    a=p.parse_args();v=run(a.model,a.pack,a.report,a.library)
    with a.out.open('x') as f:json.dump(v,f,sort_keys=True,allow_nan=False)
