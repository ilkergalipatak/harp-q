"""Unmodified production Q4_K_M control on the newly frozen IDs; retain raw scores on WSL."""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from audit_anchor_blocks import GPU
from audit_anchor_gguf_raw import window_losses
from harpq import mixtral_wsl as wsl
from harpq.anchor_confirmation import EXECUTABLE
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from read_budget_gguf import score_gguf
from run_anchor_allocation import panel,write
from score_llama_control import GGUF

SEAL='a339f702e53c69e7ca87b28715f5596e8cd321fc9586446447af9f2c45ac1264'


def run(a):
    idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    s=json.loads(bound_bytes(a.panels/'seal.json',SEAL,65536))
    if sha256_file(a.exe)!=EXECUTABLE or sha256_file(a.gguf)!=GGUF:raise ValueError('external version changed')
    a.out.mkdir(mode=0o700)
    for key in ('wiki','play'):
        ids=panel(a.panels/(key+'.npy'),s[key]['file'],64);reports=[];rows=[];other=[]
        for i,half in enumerate(np.array_split(ids,2)):
            p=a.out/f'{key}-{i}.npy';np.save(p,half,allow_pickle=False);dest=a.out/f'{key}-{i}'
            score_gguf(SimpleNamespace(mode='q4_k_m',gguf=a.gguf,exe=a.exe,out=dest),p,sha256_file(p))
            r=json.loads((dest/'report.json').read_bytes());raw=dest/'logits.f32'
            if sha256_file(raw)!=r['logits'] or sha256_file(dest/'stderr')!=r['stderr']:raise ValueError('raw changed')
            z=np.memmap(raw,mode='r',dtype='<f4',shape=(32,64,32000))
            win=window_losses(z,half);del z
            rows.extend(r['windows']);other.extend(win.tolist());reports.append(sha256_file(dest/'report.json'))
        if np.max(np.abs(np.array(rows)-other))>1e-11:raise ValueError('external raw replay mismatch')
        write(a.out/(key+'.json'),dict(idle=idle,gpu=GPU,gguf=GGUF,exe=EXECUTABLE,panel=s[key]['file'],
                                       windows=rows,replay=other,reports=reports))
        print('external',key,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('gguf','exe','panels','out'):p.add_argument(n,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
