"""Train-split quality screen of two fixed MLP stage reallocations; no serving changes."""
import argparse
from collections import defaultdict
from pathlib import Path
import subprocess

import numpy as np

from audit_packet_clock import read
from budget_scope import save
from embedding_row_pilot import WEIGHTS, require
from harpq.chunk_container import ChunkedContainerReader
from harpq.group_balance import CAL_SHA
from harpq.integrity import sha256_file
from harpq.mistral_quality import token_losses
from harpq.repaired_envelope import DEMAND_TABLE, PACKAGE
from mistral_mlp_factor import MLP
from mistral_spike import projection_family
from mistral_tail import SENTINEL, bound, compare_window, summarize, tensor
from packet_clock import check_builds, library

TRAIN_AUDIT='0464412ae71c2a9e5d8fa7ba1b1758e7e760879ffa3418d1baf7a1ab6941070f'
POLICIES=('standard','down','up')


def route(policy,part):
    require(policy in POLICIES and part in (*MLP,'q_proj','k_proj','v_proj','o_proj'),'unexpected route')
    late=3
    if policy!='standard':
        if part=='gate_proj':late=2
        elif part==policy+'_proj':late=4
    return [(0,8,2),(8,64,late)]


def stage_bill(lengths):
    require(bool(lengths) and all(i>0 for i in lengths),'missing or empty stage')
    return len(lengths),sum(lengths),sum((i+4095)//4096*4096 for i in lengths)


def footprint():
    sizes=defaultdict(list)
    with ChunkedContainerReader(WEIGHTS/'weights',trusted_demand_sha256=DEMAND_TABLE) as rd:
        for r in rd.records:sizes[r.metadata['matrix_id'],r.stage].append(r.length)
    changes={k:[] for k in POLICIES[1:]}
    for layer in range(32):
        base=f'model.layers.{layer}.mlp.'
        removed=stage_bill(sizes[base+'gate_proj',2])
        for k in changes:
            added=stage_bill(sizes[base+k+'_proj',3])
            diff=[a-b for a,b in zip(added,removed,strict=True)]
            require(max(diff)<=0,'swap exceeds cold packet count or bytes')
            changes[k].append(diff)
    return changes


def decide(base,candidate,old_tail,new_tail):
    for a in (base,candidate):
        require(a.shape==(32,64) and np.isfinite(a).all() and a.min()>=0,'incomplete calibration panel')
    for n,other in (old_tail,new_tail):require(0<=other<=n<=2048,'invalid heavy ranks')
    delta=(candidate-base).mean(axis=1)
    idx=np.random.default_rng(20261126).integers(0,32,size=(10000,32))
    lo,hi=np.quantile(delta[idx].mean(axis=1),[.025,.975]).tolist()
    mean=float(delta.mean())
    return dict(mean=mean,interval=[lo,hi],wins=int((delta<0).sum()),
                advance=bool(mean<=0 and hi<.02 and new_tail[0]<old_tail[0] and new_tail[1]<=old_tail[1]))


def run(a):
    import torch
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build
    require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
            text=True).strip() and torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong or busy GPU')
    check_builds(a.matched);bound(WEIGHTS/'receipt.json',PACKAGE)
    train=read(bound(a.controls/'final-audit.json',TRAIN_AUDIT))
    require(train['ids']==CAL_SHA,'wrong split')
    def archived(name,report_hash):
        d=a.controls/name;row=read(bound(d/'report.json',report_hash))
        require(row['ids']==CAL_SHA and row['mode']==name,'wrong control')
        return tensor(d/'logits.npy',row['logits'],32)
    original=archived('original',train['posthoc_calibration_controls']['original']['report'])
    w4=archived('balanced',train['reports']['balanced'])
    ids=np.load(bound(a.ids,CAL_SHA),allow_pickle=False)
    require(ids.shape==(32,65) and ids.dtype==np.int64 and ids.min()>=0 and ids.max()<32000,'invalid IDs')
    diff=footprint();a.out.mkdir(mode=0o700);device_settings()
    losses={};counts={};arms={}
    with torch.inference_mode():
        net,state,order=build(WEIGHTS,True,None,library(a.matched,'generic'))
        class Routed(torch.nn.Module):
            def __init__(self,name):
                super().__init__();self.name=name;projection_family(name)
            def forward(self,x):
                state.names.append(self.name)
                return torch.cat([state.one_matrix.linear(self.name,x[:,lo:hi],p)
                                  for lo,hi,p in route(policy,self.name.split('.')[-1])],dim=1)
        for name in order:
            parent,key=name.rsplit('.',1);setattr(net.get_submodule(parent),key,Routed(name))
        x=torch.from_numpy(ids[:,:-1].copy()).cuda()
        for policy in POLICIES:
            state.names.clear();out=net(input_ids=x,use_cache=False)
            require(len(order)==len(set(order))==224 and state.names==order and out.past_key_values is None
                    and out.logits.dtype==torch.float32 and out.logits.is_cuda,'incomplete CUDA traversal')
            y=out.logits.cpu().numpy();del out
            require(y.shape==(32,64,32000) and np.isfinite(y).all(),'incomplete scores')
            first=y[:,:8];ref=w4[:,:8]
            require(np.allclose(first,ref,rtol=.002,atol=.002) and
                    np.array_equal(first.argmax(-1),ref.argmax(-1)),'changed shared W4 prefix')
            path=a.out/(policy+'.npy')
            with path.open('xb') as f:np.save(f,y,allow_pickle=False)
            loss=token_losses(y,ids[:,1:]);losses[policy]=loss
            stats=summarize([compare_window(t,z,labels) for t,z,labels in zip(original,y,ids[:,1:],strict=True)])
            counts[policy]=(stats['tail'],stats['tail']-stats['tail_tokens'].get(SENTINEL,0))
            arms[policy]=dict(scores=sha256_file(path),nll=float(loss.mean()),ppl=float(np.exp(loss.mean())),
                              windows=loss.mean(axis=1).tolist(),totals=stats,prefix_max_abs=float(abs(first-ref).max()))
            print(policy,'verified',flush=True)
    save(a.out/'summary.json',dict(package=PACKAGE,train=TRAIN_AUDIT,ids=CAL_SHA,primary='down',
         device=torch.cuda.get_device_name(),torch=str(torch.__version__),changes=diff,arms=arms,
         gate=decide(losses['standard'],losses['down'],counts['standard'],counts['down'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('ids','controls','matched','out'):p.add_argument(arg,type=Path)
    run(p.parse_args())
