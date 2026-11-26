"""Run the one sealed train-selected policy on unseen text, with original and ggml controls."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np

from audit_mlp_budget import recount
from audit_packet_clock import read
from budget_scope import save
from embedding_row_pilot import WEIGHTS, require
from freeze_mlp_holdout import CALIBRATION, PROOF, confirmation
from harpq.integrity import sha256_file
from harpq.mistral_quality import token_losses
from harpq.repaired_envelope import PACKAGE
from mistral_mlp_budget import footprint, route
from mistral_spike import projection_family
from mistral_tail import bound, tensor
from packet_clock import check_builds, library

PANEL='695f24cec5dfe914646f973e2b51948258c48762d2e360e0fb29e9a1c4a5f32c'


def shared_prefix(x,y):
    require(x.ndim==3 and x.shape==y.shape and x.shape[1]>=8 and x.shape[0]*x.shape[2]>0
            and x.dtype==y.dtype==np.float32,'missing first eight positions')
    a,b=x[:,:8],y[:,:8]
    require(np.isfinite(a).all() and np.isfinite(b).all() and np.allclose(a,b,atol=.002,rtol=.002)
            and np.array_equal(a.argmax(-1),b.argmax(-1)),'shared W4 prefix changed')
    return float(np.max(np.abs(a-b)))


def run(a):
    from read_budget_gguf import score_gguf
    from score_upper_holdout import EXE
    p=read(bound(a.inputs/'protocol.json',PANEL))
    require(p['proof']==PROOF and p['calibration']==CALIBRATION and p['model']==PACKAGE,'wrong calibration')
    ids=np.load(bound(a.inputs/'ids.npy',p['files']['ids']),allow_pickle=False)
    require(ids.shape==(64,65) and ids.dtype==np.int64 and 0<=ids.min()<=ids.max()<32000,'invalid corpus IDs')
    bound(WEIGHTS/'receipt.json',PACKAGE);check_builds(a.matched);bound(a.exe,EXE)
    require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
            text=True).strip(),'GPU busy')
    a.out.mkdir(mode=0o700);cost=footprint()
    # Run the conventional control in separate processes before creating our CUDA context.
    q4=[];q4_reports=[]
    for j in range(2):
        h=p['files'][f'half{j}'];f=bound(a.inputs/f'half{j}.npy',h)
        require(np.array_equal(np.load(f,allow_pickle=False),ids[32*j:32*j+32]),'split order changed')
        d=a.out/f'q4-{j}';score_gguf(SimpleNamespace(out=d,exe=a.exe,gguf=a.gguf,mode='q4_k_m'),f,h)
        report=d/'report.json';q4_reports.append(sha256_file(report))
        q4.append(tensor(d/'logits.f32',read(report)['logits'],32,raw=True))
    import torch
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build
    from run_mistral_quality import OriginalWeights
    device_settings()
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong host')
    scores={};hashes={}
    with torch.inference_mode(),ExitStack() as stack:
        net,state,order=build(WEIGHTS,True,None,library(a.matched,'generic'))
        packed=state.one_matrix.source;original=OriginalWeights(a.pilot/'assets',stack)
        class Project(torch.nn.Module):
            def __init__(self,name):
                super().__init__();self.name=name;projection_family(name)
            def forward(self,x):
                state.names.append(self.name)
                if arm=='original':return state.one_matrix.linear(self.name,x,0)
                return torch.cat([state.one_matrix.linear(self.name,x[:,lo:hi],n)
                                  for lo,hi,n in route(arm,self.name.split('.')[-1])],dim=1)
        for n in order:
            parent,key=n.rsplit('.',1);setattr(net.get_submodule(parent),key,Project(n))
        x=torch.from_numpy(ids[:,:-1].copy()).cuda()
        for arm in ('original','standard','down'):
            state.names.clear();state.one_matrix.source=original if arm=='original' else packed
            out=net(input_ids=x,use_cache=False)
            require(out.past_key_values is None and out.logits.is_cuda and out.logits.dtype==torch.float32
                    and out.logits.shape==(64,64,32000) and state.names==order and len(set(order))==224,
                    'incomplete forward')
            y=out.logits.cpu().numpy();del out
            require(np.isfinite(y).all(),'nonfinite scores');f=a.out/(arm+'.npy')
            with f.open('xb') as stream:np.save(stream,y,allow_pickle=False)
            del y
            hashes[arm]=sha256_file(f);scores[arm]=np.load(f,mmap_mode='r',allow_pickle=False)
            print(arm,'saved',flush=True)
    shared=shared_prefix(scores['standard'],scores['down'])
    arms={};windows={};tails={}
    for k in ('original','standard','down','q4_k_m'):
        parts=[]
        for j in range(2):
            sl=slice(32*j,32*j+32);v=q4[j] if k=='q4_k_m' else scores[k][sl]
            labels=ids[sl,1:];z=recount(v,scores['original'][sl],labels)
            require(np.allclose(z[0],token_losses(v,labels).mean(1),atol=1e-12,rtol=0),'loss replay differs')
            parts.append(z)
        loss=windows[k]=np.concatenate([q[0] for q in parts]);nll=float(loss.mean())
        match,n,extra,sent=(sum(q[i] for q in parts) for i in range(1,5));tails[k]=(n,extra)
        arms[k]=dict(nll=nll,ppl=float(np.exp(nll)),matches=match,tail=n,non_sentinel_tail=extra,
                     sentinel=sent,windows=loss.tolist())
    save(a.out/'summary.json',dict(panel=PANEL,calibration=CALIBRATION,files=hashes,package=PACKAGE,
         q4_reports=q4_reports,arms=arms,changes=cost,shared_error=shared,
         gate=confirmation(windows['down']-windows['standard'],tails['standard'],tails['down'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','pilot','matched','exe','gguf','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
