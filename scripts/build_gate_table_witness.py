"""Export the two registered full-size HQGT operator witnesses without any text or GPU."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import torch
from safetensors import safe_open
from budget_scope import cgroup
from harpq.anchor_packets import frame,read_matrix
from harpq.gate_table_wire import TABLE,make_tail,open_sidecar,open_tail,sidecar
from harpq.gate_table_dev import layers
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_history import catalog,FIT
from harpq.mistral_gate_tail_table import tails
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from qgroup_study import CRC,MANIFEST,write

EVAL='9ce2db6b6ac1a3a2e363813aba0d23e7bac469ab07440c4c02bb93837d4c72c5'


def build(model,fit,evidence,lib,out,scope='witness'):
    cgroup(4);torch.set_num_threads(1)
    indices=layers(scope)
    v=json.loads(bound_bytes(evidence/'verified.json',EVAL,8192))
    if not v['advance'] or v['table']!=TABLE or os.environ.get('CUDA_VISIBLE_DEVICES')!='' or sha256_file(lib)!=CRC:
        raise ValueError('unqualified table or CPU environment')
    raw=bound_bytes(evidence/'table.f16',TABLE,320);page=sidecar(raw)
    with (out/'table.page').open('xb') as f:f.write(page)
    table=open_sidecar((out/'table.page').read_bytes(),TABLE)
    original=catalog(fit/'manifest.json',MANIFEST);crc=native_checksum(lib);mats={}
    for k,(size,pin) in SHARDS.items():
        path=model/k
        if path.stat().st_size!=size or sha256_file(path)!=pin:raise ValueError('bad BF16 source')
        with safe_open(path,framework='pt',device='cpu') as z:
            for i in indices:
                n=f'model.layers.{i}.mlp.gate_proj';key=n+'.weight'
                if key not in z.keys():continue
                meta=original[n];t=z.get_slice(key);rows,cols=meta['shape']
                if n in mats or (rows,cols)!=(14336,4096) or t.get_dtype()!='BF16':raise ValueError('wrong gate')
                with ExitStack() as stack:
                    files=[stack.enter_context((out/f'{n}.{s}').open('xb')) for s in range(4)]
                    for row,b,_ in read_matrix(fit,n,meta,2,crc):
                        bits=(*b,*tails(t[row:row+128].float().numpy(),b,table))
                        parent=bytes(32)
                        for s,body in enumerate(bits):
                            if s<2:blob=frame(n,row,cols,s,parent,body,crc)
                            else:
                                blob=make_tail(n,row,cols,s,parent,body,TABLE,crc)
                                if open_tail(blob,n,row,cols,s,parent,TABLE,crc)!=body:raise ValueError('tail roundtrip')
                            files[s].write(blob);parent=sha256(blob).digest()
                paths=[out/f'{n}.{s}' for s in range(4)]
                hashes=[sha256_file(p) for p in paths];sizes=[p.stat().st_size for p in paths]
                if hashes[:2]!=meta['sha'][:2] or sizes!=meta['size']:raise ValueError('changed anchors or stage bill')
                mats[n]=dict(shape=[rows,cols],size=sizes,sha=hashes)
                if scope=='development':print('sealed gate',i,flush=True)
    if set(mats)!={f'model.layers.{i}.mlp.gate_proj' for i in indices}:raise ValueError('incomplete witness')
    write(out/'manifest.json',dict(format='HQGT0001',lower=FIT,table=TABLE,page=sha256_file(out/'table.page'),matrices=mats))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','fit','evidence','lib','out'):p.add_argument(k,type=Path)
    p.add_argument('--scope',choices=('witness','development'),default='witness')
    build(**vars(p.parse_args()))
