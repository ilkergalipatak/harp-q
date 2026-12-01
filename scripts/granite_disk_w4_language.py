"""Offline numerical GPU oracle: all expert banks resident, never benchmark this worker."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from audit_granite_dev import DEV,GROUP_DEV
from audit_granite_rtn_cache import SLOTS
from audit_granite_selected import data,read,require,GPU
from granite_progressive_run import create,score
from granite_refinement_capture import DYNAMIC
from granite_rtn_stream import open_reader,device_weight,MANIFEST
from granite_selected_cal import start
from granite_selected_run import Plan
from harpq.granite_disk_w4 import verify_masks
from harpq.granite_native_cache import slot_map
from harpq.granite_progressive import name_for
from harpq.granite_rtn_mixed import midpoint
from harpq.granite_rtn_wire import projection_bill
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import check_idle,gpu_lock,verify_cuda_mask
from prepare_marian_bands import save


class Live(Plan):
    def route(self,module,args,out):
        super().route(module,args,out)
        require(torch.equal(self.group_ids,torch.arange(32,device='cuda').repeat_interleave(
            torch.as_tensor(out[3],device='cuda'))),'dispatcher input does not follow expert order')
        self.w4=(self.order%8>=6)&(self.slots[self.group_ids]==0)

    def record_w4(self,mask,part):
        raw=torch.empty_like(mask);raw[self.order]=mask
        self.lows[part].append((raw.reshape(-1,8).long()*(1<<torch.arange(8,device='cuda'))).sum(1).byte().cpu().numpy())


class Banks(nn.Module):
    def __init__(self,ref,plan,part,reader,buf,layer):
        super().__init__()
        self.plan,self.part=plan,part
        self.register_buffer('w4',torch.empty_like(ref))
        self.register_buffer('w6',ref.detach())
        self.register_buffer('w8',torch.empty_like(ref))
        label=('input','output')[part]
        for e in range(32):
            n=name_for(layer,e,label);d,physical,used=reader.load(n,4,buf)
            require(d==4 and (physical,used)==projection_bill(label,4),'invalid packet')
            raw=torch.from_numpy(buf[:used]).cuda()[None]
            expected=torch.from_numpy(midpoint(ref[e].float().cpu().numpy(),2)).to(device='cuda',dtype=ref.dtype)
            for bit,bank in ((2,self.w4),(3,self.w6),(4,self.w8)):
                width=projection_bill(label,bit)[1]
                bank[e].copy_(device_weight(raw[:,:width],*ref[e].shape,bit)[0])
            require(torch.equal(self.w4[e],expected),'W4 differs from independent publisher-weight oracle')

    def forward(self,x,sizes):
        p=self.plan;lo=p.w4;hi=p.group_mask
        p.record_w4(lo,self.part);p.record(hi,self.part)
        out=[]
        for e,(v,l,h) in enumerate(zip(x.split(sizes),lo.split(sizes),hi.split(sizes),strict=True)):
            y=torch.where(h[:,None],F.linear(v,self.w8[e]),F.linear(v,self.w6[e]))
            if p.candidate:y=torch.where(l[:,None],F.linear(v,self.w4[e]),y)
            out.append(y)
        return torch.cat(out)


@torch.inference_mode()
def run(a):
    root=a.root;out=a.out
    samples=check_idle(GPU);verify_cuda_mask(GPU);start(a.assets)
    save(out/'admission.json',samples)
    model=create(SimpleNamespace(backend='dense',assets=a.assets),0)
    wire=root/'rtn-wire-v1';_,reader=open_reader(wire/'manifest.json',wire/'pack',a.lib)
    buf=np.empty(reader.max_payload,'u1');plans=[]
    for i,layer in enumerate(model.model.layers):
        block=layer.block_sparse_moe;p=Live('dynamic',[0]*32);plans.append(p)
        for part,k in enumerate(('input_linear','output_linear')):
            setattr(block,k,Banks(getattr(block,k).weight,p,part,reader,buf,i))
        block.router.register_forward_hook(p.route)
    require(len(plans)==24,'wrong model')
    print('Verified 1536 W4 projections',flush=True)
    ranks=read(root/'rtn-cache-v1/ranks.json',SLOTS)['frequency']
    for placement,width in (('control',0),('tight',1),('wide',2)):
        table=(np.frombuffer(slot_map(ranks,True,width=width),'u1').reshape(24,32) if width
               else np.ones((24,32),'u1'))
        for cohort,panel,pin,dyn in zip('AB',('dev','group-dev'),(DEV,GROUP_DEV),DYNAMIC,strict=True):
            dest=out/(placement+'-'+cohort);dest.mkdir()
            for i,p in enumerate(plans):
                p.routes=[];p.applied=[[],[]];p.lows=[[],[]];p.candidate=bool(width)
                p.slots=torch.as_tensor(table[i].copy(),device='cuda')
            q=score(model,root/panel/'panel.json',dest,pin,64)
            order=np.stack([np.concatenate(p.routes) for p in plans],1).reshape(64,64,24,8)
            def masks(k):
                return np.stack([[np.concatenate(v) for v in getattr(p,k)] for p in plans],-1).reshape(2,64,64,24)
            low,high=masks('lows'),masks('applied')
            verify_masks(order,table,low,high)
            with data(dest/'quality.npz',q) as f:require(np.array_equal(np.sort(order,-1),f['routes']),'wrong score routes')
            if not width:
                old=root/'rtn-mixed-v1'/('dynamic-'+cohort);r=read(old/'result.json',dyn)
                with data(old/'quality.npz',r['quality']) as b,data(dest/'quality.npz',q) as f:
                    require(all(np.array_equal(b[k],f[k]) for k in ('loss','pred','routes')),'dynamic scores diverged')
                with data(old/'witness.npz',r['witness']) as f:
                    require(np.array_equal(order,f['ordered'].reshape(order.shape)) and
                            np.array_equal(high,f['applied'].reshape(high.shape)),'dynamic witness diverged')
            path=dest/'witness.npz'
            with path.open('xb') as f:np.savez_compressed(f,ordered=order,low=low,high=high)
            save(dest/'receipt.json',dict(panel=pin,pack=MANIFEST,slots=SLOTS,dynamic=dyn,
                 gpu=GPU,placement=placement,quality=q,witness=sha256_file(path)))
            print(dest.name,'verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('root','assets','lib','out'):parser.add_argument(k,type=Path)
    with gpu_lock(GPU):run(parser.parse_args())
