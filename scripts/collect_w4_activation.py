"""Training only. Store small Gram blocks, never prompt text or full FFN weights."""
import argparse
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from audit_rank_budget import MANIFEST,read
from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.ffn_floor import NAMES
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_spec import SHARDS
from harpq.w4_activation import FIT
from qgroup_study import GPU,write
from score_mistral_anchor import attach_model

@torch.inference_mode()
def collect(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    ids=np.load(BytesIO(bound_bytes(a.fit,FIT,65536)),allow_pickle=False)
    if ids.shape!=(32,65) or ids.dtype!='<i8':raise ValueError('wrong calibration IDs')
    ix=read(a.manifest,MANIFEST)['matrices'];meta={}
    with ExitStack() as st:
        handles=[st.enter_context(safe_open(a.model/n,framework='pt',device='cpu')) for n in SHARDS]
        refs={key:data for data in handles for key in data.keys()}
        class Teacher:
            def linear(self,n,x,_):
                if n in NAMES:
                    if n in meta or x.shape[:2]!=(32,64):raise ValueError('wrong calibration traversal')
                    c=x.shape[-1];v=x.reshape(-1,c//128,128).transpose(0,1).double()
                    gram=(v.transpose(-1,-2)@v)/2048
                    host=gram.cpu().float().numpy()
                    if host.shape!=(c//128,128,128) or not np.isfinite(host).all() or np.any(np.diagonal(host,axis1=1,axis2=2).mean(1)<=0):
                        raise ValueError('nonfinite or empty Gram')
                    f=a.out/(n+'.npy')
                    with f.open('xb') as stream:np.save(stream,host,allow_pickle=False)
                    meta[n]=sha256_file(f)
                key=n+'.weight';w=refs[key].get_tensor(key)
                if w.dtype!=torch.bfloat16 or list(w.shape)!=ix[n]['shape']:raise ValueError('teacher weights')
                return torch.nn.functional.linear(x,w.cuda().float())
        net,state,order,_,_=attach_model(a.model,ix,Teacher())
        net.model(input_ids=torch.from_numpy(ids[:,:64].copy()).cuda(),use_cache=False)
        if state.names!=order or set(meta)!=set(NAMES):raise ValueError('incomplete teacher')
    write(a.out/'result.json',dict(fit=FIT,inputs=2048,shards={k:h for k,(_,h) in SHARDS.items()},grams=meta,
        gpu=GPU,idle=idle,scope=cg.name,host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('fit','manifest','model','out'):p.add_argument(n,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):collect(a)
