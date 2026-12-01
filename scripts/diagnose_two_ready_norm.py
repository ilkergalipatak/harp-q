"""Replay only the first trained RMSNorm on the real paired inputs; no future model run."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from transformers.models.mistral.modeling_mistral import MistralRMSNorm
from harpq import mixtral_wsl as wsl
from harpq.anchor_shared import SHARED,verified_bf16
from harpq.lazy_experts import bound_bytes
from harpq.qresident import DirectRow,INDEX,NAME,ROWS
from qswap_wire import GPU


@torch.inference_mode()
def diagnose(study,shared,tag,pin):
    r=json.loads(bound_bytes(study/tag/'result.json',pin,3<<20))
    if r['policy']!='paired' or len(r['steps'])!=16:raise ValueError('expected original live pair')
    meta=json.loads(bound_bytes(shared/'shared.json',SHARED,65536));n='model.layers.0.input_layernorm.weight'
    w=verified_bf16(shared/n,[4096],meta['tensors'][n])
    norm=MistralRMSNorm(4096,eps=1e-5).cuda()
    norm.weight.copy_(torch.from_numpy(w).view(torch.bfloat16).float())
    rows=DirectRow(shared/NAME,bound_bytes(study/'rows.sha',INDEX,ROWS*32));report=[]
    try:
        for step in r['steps']:
            a,b=step['inputs']
            z=np.frombuffer(b''.join(rows.read(t) for t in a+b),dtype='<u2').copy()
            x=torch.from_numpy(z).view(torch.bfloat16).cuda().float().reshape(2,len(a),4096)
            def delta(y,f):return (y.view(torch.int32)!=torch.cat([f(t) for t in x.split(1)]).view(torch.int32)).sum().item()
            def variance(t):return t.square().mean(-1,keepdim=True)
            report.append(dict(count=len(a),variance=delta(variance(x),variance),norm=delta(norm(x),norm)))
    finally:rows.close()
    return dict(source=pin,gpu=GPU,rows=report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('shared',type=Path)
    p.add_argument('tag');p.add_argument('pin');a=p.parse_args()
    with wsl.gpu_lock(GPU):
        wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
        print(json.dumps(diagnose(**vars(a)),sort_keys=True,allow_nan=False))
