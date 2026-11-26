"""Independent causal dense replay of the repeat case; prior dense witness covers the plain control."""
import argparse
import os
from pathlib import Path

from audit_joint_history import CONTROL, PROMPTS, TRAFFIC, audit
from budget_scope import save
from embedding_row_pilot import WEIGHTS, require
from harpq.integrity import sha256_file
from harpq.repaired_envelope import PACKAGE
from mlp_stream_pilot import bound,read,write_scores
from packet_clock import check_builds,library
from second_ram_study import TEXT_GOLD


def deterministic_workspace():
    require(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8',
            'set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting the dense replay')


def replay(a):
    deterministic_workspace()
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from joint_history_trial import CASES
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build
    v=read(a.audit)
    require(v==audit(a.root,a.out,a.index) and v['prior']==CONTROL and v['traffic']==TRAFFIC,'trial audit mismatch')
    check_builds(a.matched);bound(WEIGHTS/'receipt.json',PACKAGE)
    prior=a.prior/'text'
    baseline=read(bound(prior/'text-proof.json',TEXT_GOLD));device_settings()
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','expected RTX 4090')
    tok=AutoTokenizer.from_pretrained(WEIGHTS,local_files_only=True,trust_remote_code=False)
    require(all(tok.encode(text)==PROMPTS[key] for key,(text,_) in CASES.items()),'prompt tokenization changed')
    a.new.mkdir(mode=0o700);proof={}
    with torch.inference_mode():
        net,state,order=build(WEIGHTS,True,None,library(a.matched,'canonical'))
        class Dense(torch.nn.Module):
            def __init__(self,name):super().__init__();self.name=name
            def forward(self,x):
                state.names.append(self.name);linear=state.one_matrix.linear
                p={'gate_proj':2,'down_proj':4}.get(self.name.rsplit('.',1)[-1],3)
                if host==2 or p==2:return linear(self.name,x,2)
                # First 8 prompt inputs are cold W4; all subsequent inputs follow the paid warm policy.
                return torch.cat([linear(self.name,x[:,:8],2),linear(self.name,x[:,8:],p)],dim=1)
        for n in order:
            owner,attr=n.rsplit('.',1);setattr(net.get_submodule(owner),attr,Dense(n))
        for host in (2,4):
            for key in CASES:
                case=v['cases'][f'h{host}-{key}'];ids=case['serial']['tokens'];prompt=PROMPTS[key]
                if key=='plain':
                    pin=baseline['cases'][str(host)]['dense_scores'];path=bound(prior/f'h{host}/gold.npy',pin)
                    scores=np.load(path,allow_pickle=False)
                else:
                    state.names.clear()
                    y=net(input_ids=torch.tensor([[*prompt,*ids[:-1]]],device='cuda'),use_cache=False)
                    require(state.names==order and len(order)==224 and y.past_key_values is None,'not a full causal replay')
                    scores=y.logits[0].cpu().numpy();pin=write_scores(a.new/f'h{host}.npy',scores)
                picks=scores[len(prompt)-1:].argmax(-1).tolist()
                require(scores.shape==(len(prompt)+len(ids)-1,32000) and np.isfinite(scores).all()
                        and picks==ids==case['verify']['tokens'],'dense causal decisions differ')
                proof[f'h{host}-{key}']=dict(scores=pin,tokens=picks,source='prior' if key=='plain' else 'new')
    save(a.new/'proof.json',dict(audit=sha256_file(a.audit),package=PACKAGE,prior=TEXT_GOLD,cases=proof))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','out','index','audit','prior','matched','new'):p.add_argument(k,type=Path)
    replay(p.parse_args())
