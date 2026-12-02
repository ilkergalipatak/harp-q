"""Offline fit of representable same-midpoint G0 frames on sixteen calibration rows."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear,silu
from anchor_device import attach_shared
from attention_funded_bands import variant
from audit_ffn_floor import MANIFEST,read
from budget_scope import cgroup,save
from harpq import mixtral_wsl as wsl
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import PACKED
from harpq.midpoint_base import TRAIN,replace_words,shift_pair
from harpq.mistral_packing import native_checksum
from harpq.w2_first import _digits,wrap
from harpq.w2_sparse import unpage
from harpq.w4_activation import CATALOG
from native_w2_first import BANK,SIDE
from qgroup_study import CRC,GPU
from score_learned_bands import bases,dev


def fit_matrix(a,n,low,high,z,weights,pin,exceptions,crc):
    # All matrices and group directions are now in their on-disk physical order.
    rows,c=low.shape;ng=c//128;z=z.reshape(-1,c)
    parts,_=bases((a.refit/(n+'.g0')).read_bytes(),n,c,pin,crc)
    xs=z.reshape(-1,ng,128).transpose(0,1).contiguous();changed={'half':0,'full':0}
    error={};sums={k:torch.zeros((),device='cuda',dtype=torch.float64) for k in ('old','half','full')}
    with ExitStack() as stack:
        files={k:stack.enter_context((a.out/k/(n+'.g0')).open('xb')) for k in changed}
        for j,raw in enumerate(parts):
            sl=slice(j*128,(j+1)*128);aw,bw=np.frombuffer(raw,'<f2',count=2*c).reshape(2,c)
            aa,bb=[dev(v.astype('f4')).view(128,ng,1) for v in (aw,bw)]
            q=dev(_digits(raw[4*c:],c)).reshape(128,ng,128)
            sg=torch.where(q>=2,-1.,1.);big=(q&1)!=0
            recon=sg*torch.where(big,bb,aa);direction=sg*torch.where(big,1.,-1.)
            if exceptions is not None:
                coord=exceptions[(exceptions//c>=j*128)&(exceptions//c<(j+1)*128)]-j*128*c
                direction.view(-1)[coord]=0;recon.view(-1)[coord]=low[sl].flatten()[coord]
            if not torch.equal(recon.reshape(128,c),low[sl]):raise ValueError('physical G0 mismatch')
            rhs=z@(high[sl]-low[sl]).T
            design=torch.bmm(xs,direction.permute(1,2,0).contiguous()).permute(2,1,0).contiguous()
            if weights is not None:
                w=weights[:,sl];rhs*=w;design*=w.T.unsqueeze(-1)
            rhs=rhs.T.contiguous().unsqueeze(-1)
            gram=design.transpose(1,2)@design
            diag=gram.diagonal(dim1=1,dim2=2)
            diag.add_(.1*diag.clamp_min(1.e-12))
            sol=torch.linalg.solve(gram,design.transpose(1,2)@rhs).squeeze(-1).cpu().numpy().ravel()
            sums['old']+=rhs.double().square().sum()
            for key,strength in (('half',.5),('full',1.)):
                u,v=shift_pair(aw,bw,sol,strength)
                body=replace_words(raw,c,u,v);changed[key]+=int(np.count_nonzero(bw!=v))
                shift=dev(v.astype('f4')-bw.astype('f4')).reshape(128,ng,1)
                sums[key]+=(rhs-design@shift).double().square().sum()
                files[key].write(wrap(n,j*128,c,'g0',bytes(32),body,crc))
    original=(a.refit/(n+'.g0')).stat().st_size
    for key in changed:
        path=a.out/key/(n+'.g0')
        if path.stat().st_size!=original:raise ValueError('base size changed')
        error[key]=dict(sha=sha256_file(path),changed=changed[key],sse=float(sums[key]))
    return dict(groups=rows*ng,bytes=original,old_sse=float(sums['old']),arms=error)


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    ids=np.frombuffer(bound_bytes(a.inputs,TRAIN,8192),'<i8').reshape(16,64)
    if sha256_file(a.lib)!=CRC:raise ValueError('wrong CRC library')
    a.refit_pin=PACKED;a.isolate=False;a.ladder=True
    cat=read(a.refit/'catalog.json',PACKED,2<<20)['layers'];side=read(a.side/'manifest.json',SIDE)['matrices']
    ix=read(a.pack/'manifest.json',MANIFEST)['matrices'];fit=read(a.fit,CATALOG)['matrices'];crc=native_checksum(a.lib)
    stats={}
    for k in ('half','full'):(a.out/k).mkdir()
    class E(variant(a,('w6-23',))):
        def linear(self,n,x,arm):
            w=self.weights[n];i=n.split('.')[2]
            if '.self_attn.' in n:return linear(x,w[3])
            if n.endswith('gate_proj'):
                y=linear(x,w['diag']);self.g=silu(y);return y
            p=self.orders['coact'];low,high=w['lo'],w['hi']
            if n.endswith('up_proj'):
                power=(linear(x,low)*self.g).index_select(-1,p).reshape(16,64,112,128).double().square().sum(-1)
                rk=power.argsort(descending=True,stable=True)[...,:30]
                self.off=torch.ones_like(power,dtype=torch.bool).scatter_(-1,rk,False).repeat_interleave(128,-1)
                weights=(self.g.index_select(-1,p)*self.off).reshape(-1,14336)
                stats[n]=fit_matrix(a,n,low[p],high[p],x,weights,cat[i]['up'],None,crc)
            else:
                ix,_=unpage(bound_bytes(a.side/(n+'.top'),side[n]['top'],4096),n,BANK,4096*14336,'top')
                orig=dev(ix.astype('i8'));inv=p.argsort();ex=(orig//14336)*14336+inv[orig%14336]
                stats[n]=fit_matrix(a,n,low[:,p].contiguous(),high[:,p].contiguous(),x.index_select(-1,p)*self.off,
                                    None,cat[i]['down'],ex,crc)
            return linear(x,high)
    e=E();net,state,order,_,_=attach_shared(a.shared,ix,e);layers=list(net.model.layers)
    net.model.norm=torch.nn.Identity();net.model.config.num_hidden_layers=1;x=net.model.embed_tokens(dev(ids))
    for i,l in enumerate(layers):
        names=order[i*7:i*7+7];e.weights={}
        for n in names:e.load(n,ix[n],a.pack,crc,fit)
        net.model.layers=torch.nn.ModuleList([l]);l.self_attn.layer_idx=0;state.names.clear();state.prefix='teacher'
        x=net.model(inputs_embeds=x,use_cache=False).last_hidden_state
        if state.names!=names or not torch.isfinite(x).all():raise ValueError('incomplete teacher')
        del e.weights;print('midpoint layer',i,flush=True)
    save(a.out/'result.json',dict(train=TRAIN,bank=PACKED,matrices=stats,gpu=GPU,idle=idle,scope=cg.name,
        events=(cg/'memory.events').read_text(),host_peak=int((cg/'memory.peak').read_text())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','pack','shared','lib','fit','out','bank','side','maps','refit'):p.add_argument(n,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
