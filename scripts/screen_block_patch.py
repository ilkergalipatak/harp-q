"""Calibration-only layerwise screen of a two-leaf affine patch; no corpus labels."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear,silu
from anchor_device import attach_shared
from attention_funded_bands import variant
from audit_ffn_floor import MANIFEST,read
from budget_scope import cgroup,save
from harpq import mixtral_wsl as wsl
from harpq.block_patch import fit_patch,frame,unframe
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import PACKED
from harpq.mistral_packing import native_checksum
from harpq.w4_activation import CATALOG,FIT
from qgroup_study import CRC,GPU

SENTINELS=(0,10,21,31)


def screen(a):
    class E(variant(a,('w6-23',))):
        def __init__(self):
            super().__init__();self.rows={};self.pages={}

        def linear(self,n,x,arm):
            i=int(n.split('.')[2]);w=self.weights[n];probe=a.all_layers or i in SENTINELS
            if '.self_attn.' in n:return linear(x,w[3])
            if n.endswith('gate_proj'):
                y=linear(x,w['diag'])
                if probe:self.gate=silu(y)
                return y
            if n.endswith('up_proj'):
                hi=linear(x,w['hi'])
                if probe:
                    lo=linear(x,w['lo']);perm=self.orders['coact']
                    g=(lo*self.gate).index_select(-1,perm).reshape(32,64,112,128).double().square().sum(-1)
                    r=g.argsort(dim=-1,descending=True,stable=True)
                    def mask(k):
                        p=torch.zeros_like(g,dtype=torch.bool).scatter_(-1,r[...,:k],True)
                        m=torch.empty_like(lo,dtype=torch.bool);m[...,perm]=p.repeat_interleave(128,-1);return m
                    self.m,self.deep=mask(30),mask(2);self.x=x
                    self.cheap=self.gate*torch.where(self.m,hi,lo)
                return hi
            teacher=linear(x,w['hi'])
            if not probe:return teacher
            y=linear(self.cheap,w['lo']);mid=w['mid6']-w['lo']
            donor=y+linear(self.cheap*self.m,mid)
            old=y+linear(self.cheap*(self.m&~self.deep),mid)+linear(self.cheap*self.deep,w['hi']-w['lo'])
            delta=teacher-donor;training=delta[:24].reshape(-1,4096).cpu().numpy()
            parts=fit_patch(self.x[:24].reshape(-1,4096).cpu().numpy(),training,16)
            path=a.out/f'L{i:02d}.patch';raw=frame(i,PACKED,*parts)
            with path.open('xb') as f:f.write(raw)
            self.pages[path.name]=sha256(raw).hexdigest()
            aa,bb,cc=(torch.from_numpy(v.copy()).cuda().float() for v in unframe(path.read_bytes(),i,PACKED))
            pred=(self.x[24:]@aa)@bb+cc
            bias=torch.from_numpy(training.mean(0,dtype='f8').astype('<f2')).cuda().float()
            def sse(v):return v.double().square().sum((1,2)).cpu().tolist()
            self.rows[str(i)]=dict(incumbent=sse(teacher[24:]-old[24:]),donor=sse(delta[24:]),
                                   bias=sse(delta[24:]-bias),patch=sse(delta[24:]-pred))
            del self.gate,self.m,self.deep,self.x,self.cheap
            return teacher
    return E()


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    ids=np.load(BytesIO(bound_bytes(a.inputs,FIT,65536)),allow_pickle=False)
    if ids.shape!=(32,65) or sha256_file(a.crc)!=CRC:raise ValueError('wrong fit inputs')
    a.ladder=True;a.isolate=False;a.refit_pin=PACKED;e=screen(a)
    ix=read(a.pack/'manifest.json',MANIFEST)['matrices'];fit=read(a.fit,CATALOG)['matrices']
    crc=native_checksum(a.crc);net,st,order,_,_=attach_shared(a.shared,ix,e)
    layers=list(net.model.layers);net.model.norm=torch.nn.Identity();net.model.config.num_hidden_layers=1
    x=net.model.embed_tokens(torch.from_numpy(ids[:,:64].copy()).cuda())
    for i,l in enumerate(layers):
        family=order[7*i:7*i+7];e.weights={}
        for n in family:e.load(n,ix[n],a.pack,crc,fit)
        net.model.layers=torch.nn.ModuleList([l]);l.self_attn.layer_idx=0;st.names.clear();st.prefix='teacher'
        x=net.model(inputs_embeds=x,use_cache=False).last_hidden_state
        if st.names!=family or not torch.isfinite(x).all():raise ValueError('incomplete calibration teacher')
        del e.weights;print('calibration layer',i,flush=True)
    save(a.out/'result.json',dict(rows=e.rows,pages=e.pages,fit=FIT,bank=PACKED,splits=[24,8],tokens=64,
         gpu=GPU,idle=idle,scope=cg.name,events=(cg/'memory.events').read_text(),host_peak=int((cg/'memory.peak').read_text())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','crc','fit','out','bank','side','maps','refit'):p.add_argument(n,type=Path)
    p.add_argument('--all-layers',action='store_true');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
