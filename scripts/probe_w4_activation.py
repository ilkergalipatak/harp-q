"""Blind to language losses; differentiate proxy mismatch from simple fit-set overfitting."""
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
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from harpq.w4_activation import CATALOG,FIT,distinct_windows
from qgroup_study import GPU,CRC,write
from score_mistral_anchor import attach_model
from score_w4_activation import layer,ALL

GATE='64608ec3204be40ebce8d2a46d2b06c22fdbf3bc573f08b1b94671d403e7a1c0'
@torch.inference_mode()
def probe(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    rows=[np.load(BytesIO(bound_bytes(p,pin,65536)),allow_pickle=False) for p,pin in [(a.train,FIT),(a.gate,GATE)]]
    distinct_windows(*rows)
    if [x.shape for x in rows]!=[(32,65),(64,65)] or sha256_file(a.lib)!=CRC:raise ValueError('inputs or kernel')
    ix=read(a.manifest,MANIFEST)['matrices'];fm=read(a.variants/'manifest.json',CATALOG)['matrices']
    reader=layer(a.bank,a.side,a.variants)();crc=native_checksum(a.lib);summary={}
    with ExitStack() as st:
        handles=[st.enter_context(safe_open(a.model/n,framework='pt',device='cpu')) for n in SHARDS]
        refs={key:data for data in handles for key in data.keys()}
        class Teacher:
            def linear(self,n,x,_):
                k=n+'.weight';w=refs[k].get_tensor(k).cuda().float()
                y=torch.nn.functional.linear(x,w)
                if n not in fm:return y
                reader.weights={};reader.load(n,ix[n],None,crc,fm);ws=reader.weights.pop(n)
                r,c=w.shape
                if n in summary or list(w.shape)!=ix[n]['shape'] or x.shape!=(96,64,c):raise ValueError('wrong calibration path')
                rec={}
                for name,sl in [('fit',slice(0,32)),('gate',slice(32,96))]:
                    xx=x[sl];yy=y[sl];gx=xx.reshape(-1,c//128,128).transpose(0,1).double()
                    h=((gx.transpose(1,2)@gx)/gx.shape[1]).float();del gx
                    rec[name]={'den':(yy.double().square().sum((1,2))/64).cpu().tolist()}
                    for arm in ALL:
                        full=((torch.nn.functional.linear(xx,ws[arm])-yy).double().square().sum((1,2))/64).cpu().tolist()
                        proxy=0.
                        for j in range(0,r,512):
                            e=(ws[arm][j:j+512]-w[j:j+512]).reshape(-1,c//128,128).transpose(0,1)
                            proxy+=((e@h)*e).sum(dtype=torch.float64).item()
                        rec[name][arm]=[proxy,full]
                summary[n]=rec
                if len(summary)%12==0:print('probed',len(summary),flush=True)
                return y
        net,state,order,_,_=attach_model(a.model,ix,Teacher())
        net.model(input_ids=torch.from_numpy(np.concatenate(rows)[:,:64].copy()).cuda(),use_cache=False)
        if state.names!=order or set(summary)!=set(NAMES):raise ValueError('incomplete teacher probe')
    write(a.out/'data.json',summary)
    write(a.out/'result.json',dict(data=sha256_file(a.out/'data.json'),files=reader.proof,fit=FIT,gate=GATE,catalog=CATALOG,
        gpu=GPU,idle=idle,scope=cg.name,host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('train','gate','manifest','model','bank','side','variants','lib','out'):p.add_argument(n,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):probe(a)
