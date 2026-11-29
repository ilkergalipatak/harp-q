"""Untimed GPU replay: independently score each fixed or self-generated history from the wire smoke."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
import torch

from audit_anchor_confirmation import GPU,MANIFEST,check_table
from audit_anchor_decode import QUALITY
from harpq import mixtral_wsl as wsl
from harpq.anchor_allocation import load_table
from harpq.anchor_confirmation import EXECUTABLE
from harpq.anchor_wire import score_events,decode_request
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from run_anchor_allocation import Mapped,write,CAL
from score_llama_control import GGUF
from score_mistral_anchor import attach_model
from screen_mistral_gram import LIB


@torch.inference_mode()
def run(a):
    idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    quality=json.loads(bound_bytes(a.quality,QUALITY,65536))
    index=json.loads(bound_bytes(a.packs/'manifest.json',MANIFEST,1<<20))['matrices']
    t=bound_bytes(a.table,quality['tables']['chosen'],224)
    if (check_table(index,t,4,1)!=quality['bill'] or not quality['verdict']['advance']
            or sha256_file(a.crc)!=LIB or sha256_file(a.gguf)!=GGUF or sha256_file(a.control)!=EXECUTABLE):
        raise ValueError('model binding')
    a.out.mkdir(mode=0o700);files={}
    # Never keep HARP on the GPU while the conventional control is running.
    for arm in ('q4','harp'):
        if arm=='harp':
            e=Mapped(a.packs,index,native_checksum(a.crc))
            net,state,order,_,_=attach_model(a.model,index,e);state.prefix=load_table(index,t)
        for mode in ('own','common'):
            tag=f'{arm}-{mode}';record=json.loads((a.root/f'{tag}-2/raw.json').read_bytes())
            if (record['rc']!=0 or record['panel']!=CAL or record['mode']!=mode or record['row']!=0):
                raise ValueError('not the development smoke')
            raw=score_events(record['launch'],record['events'],record['request'],mode)
            _,prompt,_=decode_request(record['request'],mode)
            inputs=prompt+raw['last_inputs'][1:];n=len(raw['tokens'])
            dest=a.out/(tag+'.npy')
            if arm=='q4':
                with (a.out/(tag+'.stderr')).open('xb') as err:
                    b=subprocess.check_output([a.control,a.gguf,'14','quality-stream32'],
                                              input=' '.join(map(str,[n,*inputs])).encode(),stderr=err)
                rows=np.frombuffer(b,'<f4').reshape(n,32000)
            else:
                def forward(length):
                    state.names.clear();e.payload=e.read=e.proof_d2h=0
                    y=net(input_ids=torch.tensor([inputs[:length]],device='cuda'),use_cache=False)
                    if y.past_key_values is not None or state.names!=order or [e.read,e.payload]!=quality['bill']:
                        raise ValueError('incomplete independent no-KV replay')
                    return y.logits[0]
                if a.bulk:
                    # A causal full-history pass yields one next-token distribution per input.
                    rows=forward(len(inputs))[len(prompt)-1:].cpu().numpy().copy()
                else:
                    rows=np.stack([forward(len(prompt)+j)[-1].cpu().numpy().copy() for j in range(n)])
            if not np.isfinite(rows).all() or rows.argmax(1).tolist()!=raw['tokens']:
                raise ValueError(f'oracle choices differ: {tag}')
            np.save(dest,rows,allow_pickle=False);files[tag]=sha256_file(dest)
            print('verified',tag,rows.shape,flush=True)
    proof=dict(files=files,gpu=GPU,idle=idle,gguf=GGUF,control=EXECUTABLE,
               quality=QUALITY,table=quality['tables']['chosen'],manifest=MANIFEST,panel=CAL)
    if a.bulk:proof['harp_replay']='single full-history causal forward, no KV'
    write(a.out/'proof.json',proof)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','model','packs','quality','table','crc','gguf','control','out'):p.add_argument(k,type=Path)
    p.add_argument('--bulk',action='store_true')
    with wsl.gpu_lock(GPU):run(p.parse_args())
