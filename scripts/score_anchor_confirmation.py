"""One genuine prefix-table runtime, three equal-cost policies; fixed external binary on identical IDs."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from harpq import mixtral_wsl as wsl
from harpq.anchor_allocation import table_bytes,load_table
from harpq.anchor_block_signal import single,pair_plan
from harpq.anchor_confirmation import SEAL,EXECUTABLE
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.mistral_quality import token_losses
from audit_anchor_blocks import MANIFEST
from freeze_anchor_confirmation import GATE,CHOICE
from run_anchor_allocation import Mapped,BUDGET,panel,write
from score_anchor_external import run as conventional
from score_mistral_anchor import attach_model
from screen_mistral_gram import GPU,LIB,check


@torch.inference_mode()
def run(a):
    training=json.loads(bound_bytes(a.audit,GATE,65536))
    check(training['choice']==CHOICE and training['gate']['pass'],'no eligible placement')
    if a.mode=='external':
        check(sha256_file(a.exe)==EXECUTABLE,'not the previously validated llama.cpp executable')
        return conventional(a,panel_seal=SEAL)
    idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    check(sha256_file(a.lib)==LIB,'wrong CRC engine')
    m=json.loads(bound_bytes(a.packs/'manifest.json',MANIFEST,1<<20))['matrices']
    meta=json.loads(bound_bytes(a.panels/'seal.json',SEAL,65536))
    engine=Mapped(a.packs,m,native_checksum(a.lib));net,state,order,_,_=attach_model(a.model,m,engine)
    d,u=training['donor'],training['receiver']
    policies=dict(w6=single(),chosen=pair_plan(d,u),rotated=pair_plan((d+13)%32,(u+13)%32))
    a.out.mkdir(mode=0o700);depths={}
    for arm,blocks in policies.items():
        t=a.out/(arm+'.bin');table=table_bytes({n:blocks[int(n.split('.')[2])] for n in order})
        with t.open('xb') as f:f.write(table)
        depths[arm]=load_table(order,t.read_bytes())
        check(len(table)==224 and sum(sum(m[n]['size'][:q]) for n,q in depths[arm].items())==BUDGET,'bill')
    for k in ('wiki','play'):
        sha=meta[k]['file'];ids=panel(a.panels/(k+'.npy'),sha,64)
        x=torch.from_numpy(ids[:,:-1].copy()).cuda()
        for arm,p in depths.items():
            state.prefix=p;state.names.clear();engine.read=engine.payload=engine.proof_d2h=0
            y=net(input_ids=x,use_cache=False);check(state.names==order and y.past_key_values is None and
                y.logits.shape==(64,64,32000) and [engine.read,engine.payload]==training['per_gate_forward'],'graph/budget')
            # Independent on-device label scoring, no acquisition of future tokens in the input.
            per=[];labels=torch.from_numpy(ids[:,1:].copy()).cuda()
            for j in range(0,64,4):
                z=y.logits[j:j+4].double()
                per.extend((torch.logsumexp(z,-1)-z.gather(-1,labels[j:j+4,:,None]).squeeze(-1)).mean(1).tolist())
            losses=token_losses(y.logits.cpu().numpy(),ids[:,1:]).mean(1);del y
            err=float(np.max(np.abs(losses-per)));check(err<1e-11,'GPU/CPU NLL disagreement')
            write(a.out/f'{k}-{arm}.json',dict(windows=losses.tolist(),independent=per,err=err,
                  ids=sha,seal=SEAL,choice=CHOICE,manifest=MANIFEST,table=sha256_file(a.out/(arm+'.bin')),
                  file=engine.read,h2d=engine.payload,calls=len(order),gpu=GPU,idle=idle,arm=arm))
            print('finished',k,arm,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    for mode,extra in [('harp',['model','packs','lib']),('external',['gguf','exe','old','archive'])]:
        q=sub.add_parser(mode)
        for k in ['audit','panels','out']+extra:q.add_argument(k,type=Path)
    with wsl.gpu_lock(GPU):run(p.parse_args())
