"""No development inputs mounted. Record enough statistics to re-derive each map."""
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
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import SEED,encode_map,orders
from harpq.mistral_spec import SHARDS
from harpq.w4_activation import FIT
from qgroup_study import GPU,write
from score_mistral_anchor import attach_model


@torch.inference_mode()
def fit(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    ids=np.load(BytesIO(bound_bytes(a.fit,FIT,65536)),allow_pickle=False)
    if ids.shape!=(32,65) or ids.dtype!='<i8':raise ValueError('fit split')
    ix=read(a.manifest,MANIFEST)['matrices'];stats={};pins={}
    sketch=torch.from_numpy(np.random.default_rng(SEED).choice(np.array([-1,1],'f4'),size=(2048,64))).cuda()
    with ExitStack() as st:
        for n,(sz,h) in SHARDS.items():
            if (a.model/n).stat().st_size!=sz or sha256_file(a.model/n)!=h:raise ValueError('wrong BF16 checkpoint')
        hs=[st.enter_context(safe_open(a.model/n,framework='pt',device='cpu')) for n in SHARDS]
        refs={k:f for f in hs for k in f.keys()}
        class Teacher:
            def linear(self,n,x,_):
                if n.endswith('.down_proj'):
                    i=int(n.split('.')[2]);v=x.reshape(2048,14336)
                    hot=torch.zeros_like(v).scatter_(1,v.abs().argsort(dim=1,descending=True,stable=True)[:,:1024],1.)
                    counts=hot.sum(0).cpu().numpy().astype('<i4');proj=(hot.T@sketch).cpu().numpy().astype('<i2')
                    stats[f'L{i}_counts']=counts;stats[f'L{i}_sketch']=proj
                    for mode,o in zip(('freq','coact'),orders(counts,proj),strict=True):
                        f=a.out/f'L{i:02d}.{mode}'
                        with f.open('xb') as fp:fp.write(encode_map(o,i))
                        pins[f.name]=sha256_file(f)
                t=refs[n+'.weight'].get_tensor(n+'.weight')
                if t.dtype!=torch.bfloat16 or list(t.shape)!=ix[n]['shape']:raise ValueError('teacher projection')
                return torch.nn.functional.linear(x,t.cuda().float())
        net,state,order,_,_=attach_model(a.model,ix,Teacher())
        net.model(input_ids=torch.from_numpy(ids[:,:64].copy()).cuda(),use_cache=False)
        if state.names!=order or len(pins)!=64:raise ValueError('incomplete teacher traversal')
    f=a.out/'stats.npz'
    with f.open('xb') as stream:np.savez_compressed(stream,**stats)
    write(a.out/'manifest.json',dict(format='HQPM0001',maps=pins,fit=FIT,stats=sha256_file(f),seed=SEED,source=MANIFEST))
    write(a.out/'result.json',dict(manifest=sha256_file(a.out/'manifest.json'),gpu=GPU,idle=idle,
          scope=cg.name,host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('fit','manifest','model','out'):p.add_argument(n,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):fit(a)
