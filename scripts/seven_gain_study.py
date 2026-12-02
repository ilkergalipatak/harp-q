"""Fit only on disjoint calibration, or run a blind model scorer with frozen pages."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear,silu
from anchor_device import attach_shared
from audit_ffn_floor import INPUT,MANIFEST,read
from budget_scope import cgroup,save
from harpq import mixtral_wsl as wsl
from harpq.band_gains import ARMS,PAGE,fit_down,fit_up,gain_frame,read_gains
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import GATE_INPUT,MAPS,PACKED
from harpq.mistral_packing import native_checksum
from harpq.w4_activation import CATALOG,FIT
from qgroup_study import CRC,GPU
from score_ffn_floor import run
from score_learned_bands import engine


def selection(x,g,order,k):
    energy=(x*g).index_select(-1,order).reshape(*x.shape[:-1],112,128).double().square().sum(-1)
    ids=energy.argsort(dim=-1,descending=True,stable=True)[...,:k]
    sel=torch.zeros_like(energy,dtype=torch.bool).scatter_(-1,ids,True)
    mask=torch.empty_like(x,dtype=torch.bool);mask[...,order]=sel.repeat_interleave(128,-1)
    return mask,ids.sort(-1).values


def variant(a):
    fitting=a.phase=='fit'
    if not fitting:
        rec=read(a.tables/'manifest.json',a.table_pin)
        if (rec['format'],rec['bank'],rec['maps'],rec['fit'])!=('HQG70001',PACKED,MAPS,None if a.unit else FIT):raise ValueError('wrong gain source')
    class E(engine(a)):
        def __init__(self):
            super().__init__();self.routes={k:{} for k in ARMS};self.pages={};self.local={}
            self.extra_receipt['tables']=a.table_pin
        def load(self,n,m,root,crc,fit):
            super().load(n,m,root,crc,fit)
            if not fitting and n.endswith('down_proj'):
                i=int(n.split('.')[2]);name=f'L{i:02d}.gain'
                arr=read_gains(bound_bytes(a.tables/name,rec['pages'][name],PAGE),i,PACKED)
                if a.unit and not np.all(arr==1):raise ValueError('non-unit serialized control')
                self.up,self.down=torch.from_numpy(arr).cuda().unbind(0)
        def linear(self,n,x,arm):
            if arm=='new8':return super().linear(n,x,arm)
            w=self.weights[n];i=int(n.split('.')[2]);key=f'L{i:02d}_'
            if 'attn' in w:return linear(x,w['attn'])
            if n.endswith('gate_proj'):
                y=linear(x,w['diag']);self.gate=silu(y)
                if not fitting:self.routes[arm][n]='diag'
                return y
            if n.endswith('up_proj'):
                lo=linear(x,w['lo']);hi=linear(x,w['hi'])
                self.mask,ids=selection(lo,self.gate,self.orders['coact'],7)
                if fitting:
                    self.low=((~self.mask)*self.gate*lo).reshape(-1,14336)
                    self.high=((~self.mask)*self.gate*hi).reshape(-1,14336)
                    self.up=fit_up(self.low,self.high).half()
                    return hi
                self.routes[arm][n]=[7,sha256(ids.byte().cpu().numpy().tobytes()).hexdigest()]
                if arm in ('up7','both7'):lo=lo*self.up
                if arm=='identity7':lo=lo*(self.up if a.unit else torch.ones_like(self.up))
                y=torch.where(self.mask,hi,lo)
                if arm=='both7':
                    self.witness[key+'seven']=ids.byte().cpu().numpy()
                    for k,t in [('x7',x),('gate7',self.gate),('up7',y)]:self.witness[key+k]=t[0,16].cpu().numpy().copy()
                return y
            lo,hi=w['lo'],w['hi']
            if fitting:
                z=self.low*self.up;target=linear(self.high,hi);self.down=fit_down(z,lo,target).half()
                name=f'L{i:02d}.gain';raw=gain_frame(i,PACKED,self.up.cpu().numpy(),self.down.cpu().numpy())
                with (a.out/name).open('xb') as f:f.write(raw)
                self.pages[name]=sha256(raw).hexdigest()
                # Relative squared errors on actual unselected teacher contributions, before/after quantizing gains.
                def rel(v,ref):return float((v-ref).double().square().sum()/ref.double().square().sum())
                self.local[str(i)]=[rel(self.low,self.high),rel(z,self.high),rel(linear(self.low,lo),target),
                                    rel(linear(z,lo),target),rel(linear(z*self.down,lo),target)]
                return linear(x,hi)
            self.routes[arm][n]='paired-'+arm
            z=x
            if arm in ('down7','both7','identity7'):
                g=torch.ones_like(self.down) if arm=='identity7' and not a.unit else self.down
                z=torch.where(self.mask,x,x*g)
            y=linear(z,lo)+linear(x*self.mask,hi-lo)
            if arm=='both7':
                for k,t in [('dx7',x),('down7',y)]:self.witness[key+k]=t[0,16].cpu().numpy().copy()
            return y
    return E


@torch.inference_mode()
def fit(a,e):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ids=np.load(BytesIO(bound_bytes(a.inputs,FIT,65536)),allow_pickle=False)
    if ids.shape!=(32,65) or sha256_file(a.lib)!=CRC:raise ValueError('wrong fit data')
    ix=read(a.pack/'manifest.json',MANIFEST)['matrices'];donor=read(a.fit,CATALOG)['matrices']
    crc=native_checksum(a.lib);net,st,order,_,_=attach_shared(a.shared,ix,e)
    layers=list(net.model.layers);net.model.norm=torch.nn.Identity();net.model.config.num_hidden_layers=1
    x=net.model.embed_tokens(torch.from_numpy(ids[:,:64].copy()).cuda())
    for i,l in enumerate(layers):
        names=order[7*i:7*(i+1)];e.weights={}
        for n in names:e.load(n,ix[n],a.pack,crc,donor)
        net.model.layers=torch.nn.ModuleList([l]);l.self_attn.layer_idx=0;st.names.clear();st.prefix='teacher'
        x=net.model(inputs_embeds=x,use_cache=False).last_hidden_state
        if st.names!=names or not torch.isfinite(x).all():raise ValueError('invalid calibration history')
        del e.weights;print('fit layer',i,flush=True)
    save(a.out/'manifest.json',dict(format='HQG70001',bank=PACKED,maps=MAPS,fit=FIT,pages=e.pages))
    save(a.out/'result.json',dict(pages=sha256_file(a.out/'manifest.json'),local=e.local,gpu=GPU,idle=idle,
        scope=cg.name,host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text(),gpu_peak=torch.cuda.max_memory_reserved()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('fit','score','gate'));p.add_argument('--unit',action='store_true')
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','refit','tables'):p.add_argument(n,type=Path)
    p.add_argument('--table-pin');a=p.parse_args();a.pin=CATALOG;a.isolate=False;a.refit_pin=PACKED
    with wsl.gpu_lock(GPU):
        E=variant(a)
        if a.phase=='fit':fit(a,E())
        else:run(a,E,('identity7',) if a.unit else ARMS,lambda d:d['format']=='B1-T1-ACT-1',input_pin=GATE_INPUT if a.phase=='gate' else INPUT)
