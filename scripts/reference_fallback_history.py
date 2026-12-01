"""Post-run, route-conditioned FP32 replay of every matched and self-fed position."""
import argparse
from io import BytesIO
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear,silu
from anchor_device import attach_shared
from audit_micro_wire import MANIFEST,MAP
from budget_scope import cgroup,save
from harpq import mixtral_wsl as wsl
from harpq.anchor_packets import read_matrix
from harpq.down_fallback import fields,reconstruct,unwire
from harpq.down_generation import PACK,checked_down
from harpq.fallback_history import depth,logical_mask
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_cell_pack import wire_name
from harpq.mistral_cells import decode
from harpq.mistral_packing import native_checksum
from harpq.qlang import layout
from qlang_model import Engine
from qualify_down_fallback import GPU,TABLE
from score_mlp_leaf_trade import read
from screen_k_attest import CRC


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rec=read(a.run/'result.json',a.pin,8<<20);arm=rec['arm']
    with np.load(BytesIO(bound_bytes(a.run/'outputs.npz',rec['out'],32<<20)),allow_pickle=False) as z:
        phys=z['logits'];up=z['up'];down=z['down']
    if (sha256_file(a.crc)!=CRC or arm not in ('ordinary','learned') or phys.shape!=(68,32000) or
        up.shape!=(68,32,472) or down.shape!=(68,32,112)):raise ValueError('bad donor')
    tabs=unwire(bound_bytes(a.table,TABLE,4096))
    idx=read(a.packs/'manifest.json',MANIFEST)['matrices']
    dw=checked_down(idx,read(a.mc1/'manifest.json',PACK)['matrices'])
    with np.load(BytesIO(bound_bytes(a.maps,MAP,2<<20)),allow_pickle=False) as z:
        perm=z['p']
        for p,s in zip(perm,z['s'],strict=True):layout(p,s,14336,924)
    turnover={}
    class Fixed(Engine):
        def mask(self,i,k,x,ranked,bands,w,p):
            ids=ranked[:,i]
            m=logical_mask(ids,bands,w,p)
            v=x[0].double()
            if p is not None:v=v.index_select(-1,torch.from_numpy(p.astype('i8')).cuda())
            natural=v.square().reshape(68,bands,w).sum(-1).argsort(dim=-1,descending=True,stable=True)[:,:ids.shape[1]]
            proposed=logical_mask(natural.cpu().numpy(),bands,1)
            fixed=logical_mask(ids,bands,1)
            turnover[f'{i}-{k}']=int(np.count_nonzero(proposed & ~fixed))
            return torch.from_numpy(np.ascontiguousarray(m)).cuda()[None]
        def linear(self,n,x,arm):
            i=int(n.split('.')[2])
            if n.endswith('.gate_proj'):
                if self.gate is not None:raise ValueError('stale gate')
                y=self.apply(n,x,(3,))[3];self.gate=(i,silu(y));return y
            if n.endswith('.up_proj'):
                if self.gate is None or self.gate[0]!=i:raise ValueError('no gate')
                m=self.mask(i,'up',self.gate[1],up[:,:,::8]//8,448,32,perm[i])
                self.gate=None;v=self.apply(n,x,(2,3));return torch.where(m,v[3],v[2])
            if n not in dw:return self.apply(n,x,(4,))[4]
            m=self.mask(i,'down',x,down,224,64,None);d=depth(n)+1
            lo=x.new_empty((4096,14336));hi=torch.empty_like(lo);count=0
            for row,parts,cost in read_matrix(a.mc1,wire_name(n),dw[n],d,self.crc):
                if row!=128*count or len(parts)!=d:raise ValueError('short down')
                p=parts[:-1]
                lower=decode(p,14336) if arm=='ordinary' else reconstruct(*fields(p,14336),tabs[d-1])
                lo[row:row+128].copy_(torch.from_numpy(lower));hi[row:row+128].copy_(torch.from_numpy(decode(parts,14336)))
                self.read+=cost;count+=1
            if count!=32:raise ValueError('incomplete reference')
            return linear(x*~m,lo)+linear(x*m,hi)
    e=Fixed(a.packs,idx,native_checksum(a.crc));net,state,order,_,_=attach_shared(a.shared,idx,e)
    state.prefix=arm
    y=net(input_ids=torch.tensor([rec['inputs']],device='cuda'),use_cache=False)
    if (state.names!=order or len(order)!=224 or e.read!=5880938496 or len(turnover)!=64 or
        y.past_key_values is not None or e.gate is not None):raise ValueError('incomplete replay')
    out=y.logits[0].cpu().numpy()
    if out.shape!=phys.shape or not np.isfinite(out).all():raise ValueError('invalid reference logits')
    with (a.out/'logits.npy').open('xb') as f:np.save(f,out,allow_pickle=False)
    rms=np.sqrt(((out.astype('f8')-phys)**2).mean(1));agree=out.argmax(1)==phys.argmax(1)
    save(a.out/'result.json',dict(arm=arm,donor=a.pin,physical=rec['out'],ref=sha256_file(a.out/'logits.npy'),
        scope=cg.name,gpu=GPU,idle=idle,rms=rms.tolist(),top=agree.tolist(),turnover=turnover,bytes=e.read,
        passed=bool(rms.max()<=.01 and agree[64:].all())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','packs','mc1','shared','maps','crc','table','out'):p.add_argument(k,type=Path)
    p.add_argument('pin');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
